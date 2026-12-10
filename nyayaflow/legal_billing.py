"""
nyayaflow/legal_billing.py
--------------------------
Module 6: Indian Legal Billing, GST (RCM) & TDS Engine.
  - Supports Per-Appearance, Stage-Based, and Retainer billing modes
  - Separates non-GST recoverable disbursements (court fees, e-stamps, clerkage)
  - Auto-generates invoices with SAC Code `998212`
  - Individual / Small-Business GST exemption (Notification 12/2017-CT(R))
  - 18% Reverse Charge Mechanism (RCM) declaration for business entity clients (Notification 13/2017-CT(R))
  - 10% TDS tracking strictly on professional fees BEFORE GST (Income-tax Act, 2025 Section 393(1))
  - Strictly enforces Advocate-only RBAC (blocked for Clerk/Munshi)

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import html as html_lib
import json
from datetime import date
from typing import Any, Dict, List, Optional, Sequence

import pymupdf

from nyayaflow.advocate_db import NyayaFlowDB, _iso_now
from nyayaflow.mobile_clerk import require_advocate_permission

LEGAL_SAC_CODE = "998212"
GST_RCM_RATE_PCT = 18.0
TDS_RATE_PCT = 10.0


def compute_indian_legal_invoice(
    *,
    professional_fee_items: Sequence[Dict[str, Any]],
    disbursement_items: Sequence[Dict[str, Any]] = (),
    client_type: str = "individual",
    apply_tds: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Computes statutory Indian advocate invoice totals:
      - `client_type="individual"`            : Exempt under Notification 12/2017-CT(R), 0% GST, 0% TDS (default)
      - `client_type="small_business_exempt"` : Exempt (aggregate turnover below threshold), 0% GST
      - `client_type="business_rcm"`          : 18% GST payable by recipient under RCM (Notification 13/2017-CT(R));
                                                10% TDS deducted strictly on professional fees BEFORE GST
                                                under Income-tax Act, 2025 Section 393(1).
    Non-GST recoverable disbursements are NEVER subjected to GST or TDS.
    """
    prof_total = round(sum(max(0.0, float(i.get("amount", 0.0))) for i in professional_fee_items), 2)
    disb_total = round(sum(max(0.0, float(i.get("amount", 0.0))) for i in disbursement_items), 2)
    norm_type = (client_type or "individual").strip().lower()

    if norm_type == "business_rcm":
        gst_treatment = "rcm_18_recipient"
        gst_rcm_rate = GST_RCM_RATE_PCT
        gst_rcm_amount = round(prof_total * (GST_RCM_RATE_PCT / 100.0), 2)
        gst_declaration = (
            "GST @ 18% (Rs. {:.2f}) is payable directly by the Business Recipient under "
            "Reverse Charge Mechanism (RCM) pursuant to Notification No. 13/2017-Central Tax (Rate), "
            "SAC 998212. No GST is charged or collected by the Advocate on this invoice."
        ).format(gst_rcm_amount)
        default_tds = True
    elif norm_type == "small_business_exempt":
        gst_treatment = "exempt_small_business"
        gst_rcm_rate = 0.0
        gst_rcm_amount = 0.0
        gst_declaration = (
            "Exempt from GST under Notification No. 12/2017-Central Tax (Rate) (SAC 998212 — "
            "legal services to a business entity with aggregate turnover below the statutory threshold)."
        )
        default_tds = False
    else:
        gst_treatment = "exempt_individual"
        gst_rcm_rate = 0.0
        gst_rcm_amount = 0.0
        gst_declaration = (
            "Exempt from GST under Notification No. 12/2017-Central Tax (Rate) (SAC 998212 — "
            "legal services provided by an individual advocate to a non-business / individual client)."
        )
        default_tds = False

    tds_enabled = default_tds if apply_tds is None else bool(apply_tds)
    tds_rate = TDS_RATE_PCT if tds_enabled else 0.0
    # Income-tax Act, 2025 Section 393(1): 10% TDS strictly on professional fees BEFORE GST (excluding disbursements)
    tds_amount = round(prof_total * (tds_rate / 100.0), 2) if tds_enabled else 0.0
    gross_bill = round(prof_total + disb_total, 2)
    net_payable = round(gross_bill - tds_amount, 2)

    return {
        "sac_code": LEGAL_SAC_CODE,
        "client_type": norm_type,
        "professional_fee": prof_total,
        "disbursements_total": disb_total,
        "gross_invoice_total": gross_bill,
        "gst_treatment": gst_treatment,
        "gst_rcm_rate": gst_rcm_rate,
        "gst_rcm_amount": gst_rcm_amount,
        "gst_collected_by_advocate": 0.0,
        "gst_declaration": gst_declaration,
        "tds_rate": tds_rate,
        "tds_amount": tds_amount,
        "tds_section": "Income-tax Act, 2025 Section 393(1)" if tds_enabled else "Not Applicable",
        "net_payable_to_advocate": net_payable,
    }


def create_legal_invoice(
    db: NyayaFlowDB,
    *,
    tenant_id: str,
    actor_role: str,
    client_name: str,
    case_id: str = "",
    client_type: str = "individual",
    billing_mode: str = "appearance",
    professional_fee_items: Sequence[Dict[str, Any]] = (),
    disbursement_items: Sequence[Dict[str, Any]] = (),
    apply_tds: Optional[bool] = None,
    issued_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Creates and persists a compliant Indian Advocate invoice (Advocate-only RBAC)."""
    require_advocate_permission(actor_role, "can_view_fees_billing")
    calc = compute_indian_legal_invoice(
        professional_fee_items=professional_fee_items,
        disbursement_items=disbursement_items,
        client_type=client_type,
        apply_tds=apply_tds,
    )
    inv_id = db.new_id("inv")
    cnt_row = db.fetch_one("SELECT COUNT(*) AS c FROM nf_invoices WHERE tenant_id = ?", (tenant_id,))
    seq = int((cnt_row or {}).get("c", 0)) + 1
    iss_date = issued_date or date.today().isoformat()
    inv_no = f"ADV/{iss_date[:4]}/{seq:04d}"
    now = _iso_now()

    db.execute_write(
        """
        INSERT INTO nf_invoices (
            invoice_id, tenant_id, invoice_number, case_id, client_name, client_type,
            billing_mode, sac_code, professional_fee, disbursements_total, gst_treatment,
            gst_rcm_rate, gst_rcm_amount, tds_rate, tds_amount, net_payable,
            line_items_json, disbursements_json, status, issued_date, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'issued', ?, ?)
        """,
        (
            inv_id, tenant_id, inv_no, case_id.strip(), client_name.strip(), calc["client_type"],
            billing_mode, LEGAL_SAC_CODE, calc["professional_fee"], calc["disbursements_total"],
            calc["gst_treatment"], calc["gst_rcm_rate"], calc["gst_rcm_amount"],
            calc["tds_rate"], calc["tds_amount"], calc["net_payable_to_advocate"],
            json.dumps(list(professional_fee_items), ensure_ascii=False),
            json.dumps(list(disbursement_items), ensure_ascii=False),
            iss_date, now,
        ),
    )
    row = db.fetch_one("SELECT * FROM nf_invoices WHERE invoice_id=? AND tenant_id=?", (inv_id, tenant_id)) or {}
    row["gst_declaration"] = calc["gst_declaration"]
    row["tds_section"] = calc["tds_section"]
    return row


def list_invoices(db: NyayaFlowDB, *, tenant_id: str, actor_role: str) -> List[Dict[str, Any]]:
    require_advocate_permission(actor_role, "can_view_fees_billing")
    return db.fetch_all(
        "SELECT * FROM nf_invoices WHERE tenant_id=? ORDER BY issued_date DESC, created_at DESC",
        (tenant_id,),
    )


def generate_invoice_pdf(
    invoice: Dict[str, Any],
    *,
    advocate_name: str = "Advocate Chambers",
    advocate_pan: str = "",
) -> bytes:
    """Generates a printable Indian Advocate Bill of Supply / Memo of Fees PDF (SAC 998212)."""
    try:
        prof_items = json.loads(invoice.get("line_items_json") or "[]")
    except Exception:
        prof_items = []
    try:
        disb_items = json.loads(invoice.get("disbursements_json") or "[]")
    except Exception:
        disb_items = []

    calc = compute_indian_legal_invoice(
        professional_fee_items=prof_items or [{"description": "Professional Legal Services", "amount": invoice.get("professional_fee", 0.0)}],
        disbursement_items=disb_items,
        client_type=str(invoice.get("client_type") or "individual"),
        apply_tds=float(invoice.get("tds_rate", 0.0)) > 0,
    )

    fee_rows = "".join(
        f"<tr><td>{html_lib.escape(str(it.get('description', 'Legal Fee')))}</td>"
        f"<td>{LEGAL_SAC_CODE}</td>"
        f"<td style='text-align:right;'>Rs. {float(it.get('amount', 0.0)):,.2f}</td></tr>"
        for it in (prof_items or [{"description": "Professional Legal Services", "amount": invoice.get("professional_fee", 0.0)}])
    )
    disb_rows = "".join(
        f"<tr><td>{html_lib.escape(str(it.get('description', 'Disbursement')))} (Non-GST Reimbursable)</td>"
        f"<td>N/A</td>"
        f"<td style='text-align:right;'>Rs. {float(it.get('amount', 0.0)):,.2f}</td></tr>"
        for it in disb_items
    )

    pan_str = f" · PAN: {html_lib.escape(advocate_pan)}" if advocate_pan.strip() else ""
    markup = (
        "<div>"
        f"<h2 style='margin:0;color:#1e3a5f;'>MEMO OF PROFESSIONAL FEES / BILL OF SUPPLY</h2>"
        f"<p style='margin:2pt 0 10pt 0;font-size:9pt;color:#475569;'>"
        f"<b>{html_lib.escape(advocate_name)}</b>{pan_str} · SAC Code: <b>{LEGAL_SAC_CODE}</b></p>"
        f"<p style='font-size:9.5pt;'><b>Invoice No:</b> {html_lib.escape(str(invoice.get('invoice_number', '')))} &nbsp;|&nbsp; "
        f"<b>Date:</b> {html_lib.escape(str(invoice.get('issued_date', '')))} &nbsp;|&nbsp; "
        f"<b>Client:</b> {html_lib.escape(str(invoice.get('client_name', '')))}</p>"
        "<table style='width:100%;border-collapse:collapse;font-size:9pt;margin:8pt 0;'>"
        "<thead><tr style='background:#1e3a5f;color:#fff;'>"
        "<th style='padding:5pt;border:1px solid #cbd5e1;text-align:left;'>Description</th>"
        "<th style='padding:5pt;border:1px solid #cbd5e1;'>SAC</th>"
        "<th style='padding:5pt;border:1px solid #cbd5e1;text-align:right;'>Amount (INR)</th></tr></thead>"
        f"<tbody>{fee_rows}{disb_rows}</tbody></table>"
        "<table style='width:60%;margin-left:40%;border-collapse:collapse;font-size:9pt;'>"
        f"<tr><td>Professional Fees (SAC {LEGAL_SAC_CODE})</td><td style='text-align:right;'>Rs. {calc['professional_fee']:,.2f}</td></tr>"
        f"<tr><td>Recoverable Disbursements (Non-GST)</td><td style='text-align:right;'>Rs. {calc['disbursements_total']:,.2f}</td></tr>"
        f"<tr><td>GST Charged on Invoice</td><td style='text-align:right;'>Rs. 0.00</td></tr>"
        f"<tr><td>Less: TDS @ {calc['tds_rate']:.0f}% ({html_lib.escape(calc['tds_section'])})</td><td style='text-align:right;'>- Rs. {calc['tds_amount']:,.2f}</td></tr>"
        f"<tr style='font-weight:bold;background:#f1f5f9;'><td>Net Payable to Advocate</td><td style='text-align:right;'>Rs. {calc['net_payable_to_advocate']:,.2f}</td></tr>"
        "</table>"
        f"<div style='margin-top:12pt;padding:8pt;background:#f8fafc;border:1px solid #cbd5e1;font-size:8.5pt;'>"
        f"<b>Statutory Tax Declaration:</b> {html_lib.escape(calc['gst_declaration'])}</div></div>"
    )
    css = "body,div,table,td,th{font-family:sans-serif;color:#111827;}td{padding:4pt;border:1px solid #cbd5e1;}"
    doc = pymupdf.open()
    try:
        pg = doc.new_page(width=595.0, height=842.0)
        pg.insert_htmlbox(pymupdf.Rect(36, 36, 559, 806), markup, css=css, scale_low=0.55)
        return doc.tobytes(deflate=True)
    finally:
        doc.close()
