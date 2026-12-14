"""
invoiceflow/vim_rules.py
------------------------
OpenText VIM-Inspired Deterministic Business Rules, Indian GSTIN Audit & 2-Way / 3-Way Matching Engine.

Validates:
  1. Duplicate Invoice Guard (`vendor_gstin + normalized_invoice_number + fiscal_year` OR `sha256_hash`)
  2. Indian 15-character GSTIN format & official base-36 mod-36 checksum
  3. Intra-state (CGST+SGST, IGST=0) vs Inter-state (IGST>0, CGST=SGST=0) GST split
  4. Mathematical integrity: `sum(line_totals) + taxes + round_off == grand_total` (±0.05)
  5. Vendor Master active check + Bank Account / IFSC fraud guard (`VENDOR_BANK_MISMATCH`)
  6. 2-Way PO price/qty variance & 3-Way GRN received-qty matching within configurable tolerances
  7. Low OCR confidence flagging (`< min_confidence`, default 0.90)

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from invoiceflow.db import InvoiceFlowDB

_GSTIN_RE = re.compile(r"^[0-3][0-9][A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")
_GSTIN_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def compute_gstin_checksum_char(first_14: str) -> str:
    """Computes the official 15th GSTIN check character using Indian GST base-36 mod-36 algorithm."""
    s = (first_14 or "").strip().upper()
    if len(s) != 14:
        return ""
    total = 0
    for idx, ch in enumerate(s):
        pos = _GSTIN_CHARS.find(ch)
        if pos < 0:
            return ""
        factor = 1 if (idx % 2 == 0) else 2
        prod = pos * factor
        total += (prod // 36) + (prod % 36)
    rem = (36 - (total % 36)) % 36
    return _GSTIN_CHARS[rem]


def validate_indian_gstin(gstin: str) -> bool:
    """Returns True iff `gstin` matches 15-char GSTIN format AND passes official checksum."""
    s = (gstin or "").strip().upper()
    if not _GSTIN_RE.match(s):
        return False
    state_code = int(s[:2])
    if not (1 <= state_code <= 38):
        return False
    return s[14] == compute_gstin_checksum_char(s[:14])


def run_vim_validation(
    db: InvoiceFlowDB,
    invoice_id: str,
    *,
    tenant_id: str,
    price_tolerance_pct: float = 2.0,
    qty_tolerance_pct: float = 0.0,
    min_confidence: float = 0.90,
    auto_post_clean_invoices: bool = False,
) -> Dict[str, Any]:
    """
    Runs all deterministic VIM validation rules on `invoice_id`, persists exceptions,
    and routes status to `EXCEPTION_REQUIRED`, `READY_FOR_APPROVAL`, or `READY_FOR_ERP`.
    """
    inv = db.get_invoice(invoice_id, tenant_id=tenant_id)
    if inv is None:
        raise ValueError(f"Invoice '{invoice_id}' not found.")

    exceptions: List[Dict[str, Any]] = []

    # 1. Duplicate Invoice Guard
    dups = db.find_duplicate_invoices(
        tenant_id=tenant_id,
        exclude_invoice_id=invoice_id,
        vendor_gstin=str(inv.get("vendor_gstin") or ""),
        normalized_invoice_number=str(inv.get("normalized_invoice_number") or ""),
        fiscal_year=str(inv.get("fiscal_year") or ""),
        sha256_hash=str(inv.get("sha256_hash") or ""),
    )
    if dups:
        dup_ids = ", ".join(str(d["id"]) for d in dups[:3])
        exceptions.append({
            "reason_code": "DUPLICATE_INVOICE",
            "severity": "BLOCKER",
            "field_name": "invoice_number",
            "message": f"Duplicate invoice detected matching existing record(s): {dup_ids}.",
        })

    # 2. GSTIN Format & Checksum Audit
    v_gstin = str(inv.get("vendor_gstin") or "").strip().upper()
    b_gstin = str(inv.get("buyer_gstin") or "").strip().upper()
    if v_gstin and not validate_indian_gstin(v_gstin):
        exceptions.append({
            "reason_code": "GSTIN_INVALID",
            "severity": "BLOCKER",
            "field_name": "vendor_gstin",
            "message": f"Vendor GSTIN '{v_gstin}' failed 15-character format or mod-36 checksum validation.",
        })
    if b_gstin and not validate_indian_gstin(b_gstin):
        exceptions.append({
            "reason_code": "GSTIN_INVALID",
            "severity": "WARNING",
            "field_name": "buyer_gstin",
            "message": f"Buyer GSTIN '{b_gstin}' failed format or checksum validation.",
        })

    # 3. Intra-state (CGST+SGST) vs Inter-state (IGST) Split Audit
    cgst = float(inv.get("cgst_amount") or 0.0)
    sgst = float(inv.get("sgst_amount") or 0.0)
    igst = float(inv.get("igst_amount") or 0.0)
    cess = float(inv.get("cess_amount") or 0.0)
    if len(v_gstin) >= 2 and len(b_gstin) >= 2 and v_gstin[:2].isdigit() and b_gstin[:2].isdigit():
        same_state = (v_gstin[:2] == b_gstin[:2])
        if same_state and igst > 0.05:
            exceptions.append({
                "reason_code": "GST_SPLIT_MISMATCH",
                "severity": "BLOCKER",
                "field_name": "igst_amount",
                "message": f"Intra-state supply (state {v_gstin[:2]}) cannot charge IGST ({igst:.2f}); expected CGST + SGST.",
            })
        elif (not same_state) and (cgst > 0.05 or sgst > 0.05):
            exceptions.append({
                "reason_code": "GST_SPLIT_MISMATCH",
                "severity": "BLOCKER",
                "field_name": "cgst_amount",
                "message": f"Inter-state supply ({v_gstin[:2]} -> {b_gstin[:2]}) must charge IGST, not CGST/SGST.",
            })

    # 4. Mathematical Integrity Audit (±0.05 tolerance)
    lines = inv.get("line_items") or []
    subtotal = float(inv.get("subtotal") or 0.0)
    round_off = float(inv.get("round_off") or 0.0)
    grand_total = float(inv.get("grand_total") or 0.0)
    line_sum = round(sum(float(li.get("line_total") or 0.0) for li in lines), 2)
    base_for_total = line_sum if lines else subtotal
    expected_grand = round(base_for_total + cgst + sgst + igst + cess + round_off, 2)
    if abs(expected_grand - grand_total) > 0.05:
        exceptions.append({
            "reason_code": "TAX_MATH_MISMATCH",
            "severity": "BLOCKER",
            "field_name": "grand_total",
            "message": f"Math mismatch: lines/subtotal ({base_for_total:.2f}) + taxes ({cgst+sgst+igst+cess:.2f}) + round-off ({round_off:.2f}) = {expected_grand:.2f}, but Grand Total is {grand_total:.2f}.",
        })

    # 5. Vendor Master & Bank Fraud Guard
    vendor = db.find_vendor(tenant_id=tenant_id, gstin=v_gstin, vendor_name=str(inv.get("vendor_name") or ""))
    if vendor is not None:
        if not int(vendor.get("is_active", 1)):
            exceptions.append({
                "reason_code": "VENDOR_INACTIVE",
                "severity": "BLOCKER",
                "field_name": "vendor_name",
                "message": f"Vendor '{vendor['vendor_name']}' is marked INACTIVE in Vendor Master.",
            })
        inv_acct = str(inv.get("bank_account") or "").strip()
        vm_acct = str(vendor.get("bank_account") or "").strip()
        if inv_acct and vm_acct and inv_acct != vm_acct:
            exceptions.append({
                "reason_code": "VENDOR_BANK_MISMATCH",
                "severity": "BLOCKER",
                "field_name": "bank_account",
                "message": f"FRAUD ALERT: Invoice bank account ({inv_acct[-4:]}) differs from Vendor Master ({vm_acct[-4:]}).",
            })

    # 6. 2-Way PO & 3-Way GRN Matching
    po_no = str(inv.get("po_number") or "").strip()
    if po_no:
        po_lines = db.get_po_lines(tenant_id=tenant_id, po_number=po_no)
        if not po_lines:
            exceptions.append({
                "reason_code": "MISSING_PO",
                "severity": "BLOCKER",
                "field_name": "po_number",
                "message": f"PO '{po_no}' not found in Purchase Order Mirror.",
            })
        else:
            po_by_line = {int(p["line_number"]): p for p in po_lines}
            for li in lines:
                ln = int(li.get("line_number") or 1)
                po_l = po_by_line.get(ln) or (po_lines[0] if len(po_lines) == 1 else None)
                if po_l is None:
                    continue
                po_price = float(po_l.get("unit_price") or 0.0)
                inv_price = float(li.get("unit_price") or 0.0)
                if po_price > 0:
                    var_pct = abs(inv_price - po_price) / po_price * 100.0
                    if var_pct > float(price_tolerance_pct):
                        exceptions.append({
                            "reason_code": "PO_PRICE_VARIANCE",
                            "severity": "BLOCKER",
                            "field_name": f"line_{ln}_unit_price",
                            "message": f"Line {ln} price {inv_price:.2f} exceeds PO price {po_price:.2f} by {var_pct:.1f}% (tolerance ±{price_tolerance_pct:.1f}%).",
                        })
                grn_qty = float(po_l.get("grn_received_qty") or 0.0)
                inv_qty = float(li.get("quantity") or 0.0)
                if grn_qty > 0:
                    max_allowed_qty = grn_qty * (1.0 + float(qty_tolerance_pct) / 100.0)
                    if inv_qty > max_allowed_qty + 1e-6:
                        exceptions.append({
                            "reason_code": "PO_QTY_VARIANCE",
                            "severity": "BLOCKER",
                            "field_name": f"line_{ln}_quantity",
                            "message": f"3-Way Match fail: Line {ln} billed qty {inv_qty} exceeds GRN received qty {grn_qty}.",
                        })

    # 7. Low OCR Confidence Guard
    confs = inv.get("field_confidence") or {}
    low_fields = [k for k, v in confs.items() if isinstance(v, (int, float)) and float(v) < float(min_confidence)]
    if low_fields:
        exceptions.append({
            "reason_code": "LOW_OCR_CONFIDENCE",
            "severity": "WARNING",
            "field_name": low_fields[0],
            "message": f"Low OCR confidence (<{min_confidence:.2f}) on field(s): {', '.join(low_fields[:5])}.",
        })

    db.replace_exceptions(invoice_id, tenant_id=tenant_id, exceptions=exceptions)
    has_blockers = any(e["severity"] == "BLOCKER" for e in exceptions)
    has_low_conf = bool(low_fields)
    if has_blockers or has_low_conf:
        new_status = "EXCEPTION_REQUIRED"
    elif auto_post_clean_invoices:
        new_status = "READY_FOR_ERP"
    else:
        new_status = "READY_FOR_APPROVAL"

    updated = db.update_invoice_fields(invoice_id, tenant_id=tenant_id, updates={"status": new_status})
    return {
        "invoice": updated,
        "status": new_status,
        "exceptions": exceptions,
        "blocker_count": sum(1 for e in exceptions if e["severity"] == "BLOCKER"),
    }
