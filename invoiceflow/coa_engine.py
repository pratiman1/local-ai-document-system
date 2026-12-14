"""
invoiceflow/coa_engine.py
-------------------------
Stage 4 Chart of Authority (COA) Approval Matrix Engine for Klingua InvoiceFlow AI.

Routes invoices cleanly across amount/department/PO tiers (e.g., <= ₹50,000 AP Processor ->
₹50,001–₹5,00,000 Finance Manager -> > ₹5,00,000 CFO), enforces role authorization, and
maintains mandatory rejection reasons + audit trail.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

from typing import Any, Dict, List

from invoiceflow.db import InvoiceFlowDB

ROLE_AUTHORITY_RANK: Dict[str, int] = {
    "clerk": 1,
    "ap_processor": 2,
    "user": 2,
    "finance_manager": 3,
    "manager": 3,
    "cfo": 4,
    "admin": 5,
}


def ensure_default_coa_rules(db: InvoiceFlowDB, *, tenant_id: str) -> List[Dict[str, Any]]:
    """Seeds standard 3-tier Indian AP Chart of Authority if tenant has no rules yet."""
    existing = db.list_coa_rules(tenant_id=tenant_id)
    if existing:
        return existing
    defaults = [
        {"rule_name": "Tier 1 (<= ₹50,000)", "min_amount": 0.0, "max_amount": 50000.0, "department": "ANY", "invoice_type": "ANY", "approver_role": "ap_processor", "step_order": 1},
        {"rule_name": "Tier 2 (₹50,001 – ₹5,00,000)", "min_amount": 50000.01, "max_amount": 500000.0, "department": "ANY", "invoice_type": "ANY", "approver_role": "finance_manager", "step_order": 2},
        {"rule_name": "Tier 3 (> ₹5,00,000)", "min_amount": 500000.01, "max_amount": 999999999.0, "department": "ANY", "invoice_type": "ANY", "approver_role": "cfo", "step_order": 3},
    ]
    for r in defaults:
        db.upsert_coa_rule(tenant_id=tenant_id, rule=r)
    return db.list_coa_rules(tenant_id=tenant_id)


def determine_required_approver(db: InvoiceFlowDB, invoice: Dict[str, Any], *, tenant_id: str) -> Dict[str, Any]:
    """Resolves the matching COA rule and required approver role for an invoice."""
    rules = ensure_default_coa_rules(db, tenant_id=tenant_id)
    amount = float(invoice.get("grand_total") or 0.0)
    dept = str(invoice.get("department") or "General").strip().lower()
    inv_type = "PO" if str(invoice.get("po_number") or "").strip() else "NON_PO"

    for r in rules:
        r_dept = str(r.get("department") or "ANY").strip().lower()
        r_type = str(r.get("invoice_type") or "ANY").strip().upper()
        if r_dept not in ("any", "", dept):
            continue
        if r_type not in ("ANY", "", inv_type):
            continue
        if float(r["min_amount"]) <= amount <= float(r["max_amount"]):
            return {"rule_name": r["rule_name"], "approver_role": r["approver_role"], "step_order": int(r["step_order"])}
    return {"rule_name": "Fallback Executive Approval", "approver_role": "cfo", "step_order": 3}


def approve_invoice_via_coa(
    db: InvoiceFlowDB,
    invoice_id: str,
    *,
    tenant_id: str,
    actor_user_id: str,
    actor_role: str,
) -> Dict[str, Any]:
    """Enforces COA role authority and advances invoice cleanly to `READY_FOR_ERP`."""
    inv = db.get_invoice(invoice_id, tenant_id=tenant_id)
    if inv is None:
        return {"ok": False, "error": "Invoice not found."}
    if inv["status"] not in ("READY_FOR_APPROVAL", "APPROVED"):
        return {"ok": False, "error": f"Invoice status '{inv['status']}' is not awaiting approval."}

    req = determine_required_approver(db, inv, tenant_id=tenant_id)
    req_role = str(req["approver_role"]).lower()
    act_role = str(actor_role or "user").lower()
    if ROLE_AUTHORITY_RANK.get(act_role, 0) < ROLE_AUTHORITY_RANK.get(req_role, 2):
        return {
            "ok": False,
            "error": f"COA Authority Required: '{req['rule_name']}' requires role '{req_role}' (your role: '{act_role}').",
        }

    updated = db.update_invoice_fields(
        invoice_id,
        tenant_id=tenant_id,
        updates={
            "status": "READY_FOR_ERP",
            "required_approver_role": req_role,
            "approved_by": str(actor_user_id),
            "approval_step": int(req["step_order"]),
        },
    )
    return {"ok": True, "invoice": updated, "coa_rule": req}


def reject_invoice_via_coa(
    db: InvoiceFlowDB,
    invoice_id: str,
    *,
    tenant_id: str,
    actor_user_id: str,
    reason: str,
) -> Dict[str, Any]:
    """Rejects an invoice with mandatory reason."""
    clean_reason = (reason or "").strip()
    if len(clean_reason) < 3:
        return {"ok": False, "error": "A rejection reason is mandatory."}
    updated = db.update_invoice_fields(
        invoice_id,
        tenant_id=tenant_id,
        updates={
            "status": "REJECTED",
            "approved_by": str(actor_user_id),
            "rejection_reason": clean_reason,
        },
    )
    return {"ok": True, "invoice": updated}
