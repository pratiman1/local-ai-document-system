"""
nyayaflow/evidence_master.py
----------------------------
Proactive Evidence Master & Multi-Case Reminder Engine.

Maintains case-type mandatory Indian legal evidence checklists, auto-matches
uploaded / converted documents in the Fact Vault, and surfaces urgent reminders
across the firm's entire multi-case portfolio (missing evidence, NDOH, limitation
deadlines, and unapproved drafts).

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional, Tuple

from nyayaflow.db import NyayaFlowDB
from nyayaflow.models import ApprovalStatus
from nyayaflow.statutes import compute_limitation_audit, parse_iso_date


# Mandatory evidence matrix per Indian legal case category
EVIDENCE_REQUIREMENTS_BY_CATEGORY: Dict[str, Tuple[Dict[str, Any], ...]] = {
    "Civil / Commercial Recovery Suit": (
        {"key": "contract", "label": "Signed Contract / Purchase Order / Agreement", "keywords": ("contract", "agreement", "purchase order", "po ", "mou", "supply"), "critical": True},
        {"key": "invoices", "label": "GST Tax Invoices & Delivery Challans", "keywords": ("invoice", "challan", "gst", "delivery", "bill", "ledger"), "critical": True},
        {"key": "demand_notice", "label": "Legal Demand Notice & Postal/Email Proof", "keywords": ("legal notice", "demand notice", "notice", "speed post"), "critical": True},
        {"key": "sec12a", "label": "Sec. 12A Pre-Institution Mediation Non-Starter Report", "keywords": ("12a", "mediation", "non-starter", "dlsa"), "critical": True},
        {"key": "sec63_bsa", "label": "Sec. 63 BSA / Sec. 65B IEA Electronic Evidence Certificate", "keywords": ("63 bsa", "65b", "electronic", "certificate", "email", "whatsapp"), "critical": False},
    ),
    "Criminal Complaint / FIR & Bail": (
        {"key": "fir_copy", "label": "Certified / True Copy of FIR (BNS/IPC)", "keywords": ("fir", "first information", "police station", "173 bnss", "154 crpc"), "critical": True},
        {"key": "remand_order", "label": "Arrest Memo / Remand Order / Sessions Rejection Order", "keywords": ("remand", "arrest", "bail order", "rejection", "sessions"), "critical": True},
        {"key": "chargesheet", "label": "Charge Sheet / Case Diary / Seizure Memo", "keywords": ("charge sheet", "chargesheet", "seizure", "case diary"), "critical": False},
        {"key": "surety_id", "label": "Identity Proof, Surety & Clean Antecedents Affidavit", "keywords": ("surety", "aadhaar", "antecedent", "affidavit", "bail bond"), "critical": True},
        {"key": "sec63_bsa", "label": "Sec. 63 BSA / 65B IEA Certificate for Digital Alibi/Chats", "keywords": ("63 bsa", "65b", "cctv", "whatsapp", "call detail"), "critical": False},
    ),
    "Quashing Petition (Sec. 528 BNSS / 482 CrPC)": (
        {"key": "fir_copy", "label": "Certified Copy of Impugned FIR & Translated English Copy", "keywords": ("fir", "impugned", "translated", "hindi"), "critical": True},
        {"key": "civil_dispute_proof", "label": "Civil Contract / Settlement Deed Showing Civil Nature", "keywords": ("contract", "settlement", "compromise", "civil", "agreement"), "critical": True},
        {"key": "affidavit", "label": "Petitioner Supporting Affidavit & Vakalatnama", "keywords": ("affidavit", "vakalatnama", "memo"), "critical": True},
    ),
    "Writ Petition (Art. 226 / 32)": (
        {"key": "impugned_order", "label": "Certified Copy of Impugned Administrative / Tribunal Order", "keywords": ("impugned", "order", "notification", "authority"), "critical": True},
        {"key": "representation", "label": "Prior Representation / Legal Notice to Authority", "keywords": ("representation", "notice", "section 80", "demand"), "critical": True},
        {"key": "synopsis", "label": "Synopsis & List of Dates with Annexures P-1 onwards", "keywords": ("synopsis", "list of dates", "annexure"), "critical": False},
    ),
    "Supreme Court SLP (Art. 136)": (
        {"key": "hc_judgment", "label": "Certified Copy of Impugned High Court Judgment / Order", "keywords": ("high court", "impugned", "judgment", "order"), "critical": True},
        {"key": "lower_record", "label": "Complete Lower Court Pleadings & Orders", "keywords": ("trial court", "sessions", "district", "plaint", "written statement"), "critical": True},
        {"key": "aor_certificate", "label": "AoR Certificate & Application for Exemption from Official Translation", "keywords": ("aor", "translation", "exemption", "vakalatnama"), "critical": True},
    ),
    "Cheque Dishonour (Sec. 138 NI Act)": (
        {"key": "cheque_memo", "label": "Original Dishonoured Cheque & Bank Return Memo", "keywords": ("cheque", "return memo", "dishonour", "insufficient"), "critical": True},
        {"key": "ni_notice", "label": "Statutory 15-Day Demand Notice (u/s 138(b)) & Postal Receipt", "keywords": ("138", "demand notice", "postal", "tracking"), "critical": True},
        {"key": "debt_proof", "label": "Legally Enforceable Debt Proof (Invoice / Loan Agreement)", "keywords": ("invoice", "loan", "ledger", "agreement"), "critical": True},
    ),
}

DEFAULT_EVIDENCE_REQUIREMENTS: Tuple[Dict[str, Any], ...] = (
    {"key": "primary_doc", "label": "Primary Instrument / Contract / Impugned Order", "keywords": ("contract", "agreement", "order", "fir", "deed", "notice"), "critical": True},
    {"key": "correspondence", "label": "Supporting Correspondence / Legal Notice", "keywords": ("notice", "email", "letter", "whatsapp", "reply"), "critical": True},
    {"key": "identity_vakalat", "label": "Client KYC, Supporting Affidavit & Vakalatnama", "keywords": ("affidavit", "vakalatnama", "kyc", "board resolution"), "critical": False},
)


def audit_matter_evidence(
    matter: Dict[str, Any],
    evidence_docs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Evaluates uploaded/converted Fact Vault documents against mandatory case-type
    evidence checklists, returning submitted vs. missing items and completeness %.
    """
    cat = str(matter.get("case_category") or "")
    reqs = EVIDENCE_REQUIREMENTS_BY_CATEGORY.get(cat, DEFAULT_EVIDENCE_REQUIREMENTS)
    items_out: List[Dict[str, Any]] = []
    submitted_cnt = 0
    missing_critical: List[Dict[str, Any]] = []

    for req in reqs:
        matched_doc: Optional[Dict[str, Any]] = None
        for doc in evidence_docs:
            hay = f"{doc.get('title', '')} {doc.get('doc_role', '')} {doc.get('extracted_text', '')[:3000]}".lower()
            if any(kw in hay for kw in req["keywords"]):
                matched_doc = doc
                break
        if matched_doc is not None:
            submitted_cnt += 1
            items_out.append({
                "key": req["key"],
                "label": req["label"],
                "critical": bool(req["critical"]),
                "status": "submitted",
                "badge": f"✅ Submitted ({matched_doc.get('annexure_label') or matched_doc['doc_id']})",
                "linked_doc_id": matched_doc["doc_id"],
                "linked_doc_title": matched_doc["title"],
            })
        else:
            entry = {
                "key": req["key"],
                "label": req["label"],
                "critical": bool(req["critical"]),
                "status": "missing",
                "badge": "🔴 Missing (Critical)" if req["critical"] else "🟡 Recommended",
                "linked_doc_id": "",
                "linked_doc_title": "",
            }
            items_out.append(entry)
            if req["critical"]:
                missing_critical.append(entry)

    total = max(1, len(reqs))
    pct = round((submitted_cnt / float(total)) * 100.0, 1)
    return {
        "items": items_out,
        "submitted_count": submitted_cnt,
        "total_required": len(reqs),
        "completeness_pct": pct,
        "missing_critical": missing_critical,
        "missing_count": len(reqs) - submitted_cnt,
    }


def collect_firm_reminders(
    db: NyayaFlowDB,
    tenant_id: str,
    *,
    matters: Optional[List[Dict[str, Any]]] = None,
    reference_date: Optional[date] = None,
) -> List[Dict[str, Any]]:
    """
    Aggregates proactive reminders across ALL active matters in the firm:
    - Missing critical evidence items
    - Upcoming NDOH hearings (<= 14 days)
    - Statutory Limitation deadlines (<= 30 days or expired)
    - Drafts waiting for Senior Advocate / AoR Approval
    """
    ref = reference_date or date.today()
    all_matters = matters if matters is not None else db.list_matters(tenant_id)
    reminders: List[Dict[str, Any]] = []

    for m in all_matters:
        mid = m["matter_id"]
        m_title = m["title"]
        docs = db.list_evidence_documents(tenant_id, mid)
        ev_audit = audit_matter_evidence(m, docs)
        for miss in ev_audit["missing_critical"]:
            reminders.append({
                "severity": "HIGH",
                "badge": "🔴 Evidence Missing",
                "matter_id": mid,
                "matter_title": m_title,
                "category": "Evidence Submission",
                "message": f"Upload required: {miss['label']}",
            })

        # Limitation check
        lim = compute_limitation_audit(m["case_category"], m.get("cause_of_action_date"), reference_date=ref)
        if lim["is_time_barred"]:
            reminders.append({
                "severity": "HIGH",
                "badge": "🔴 Limitation Expired",
                "matter_id": mid,
                "matter_title": m_title,
                "category": "Limitation Act",
                "message": lim["status_label"],
            })
        elif lim["days_remaining"] is not None and lim["days_remaining"] <= 30:
            reminders.append({
                "severity": "MEDIUM",
                "badge": "🟠 Limitation Soon",
                "matter_id": mid,
                "matter_title": m_title,
                "category": "Limitation Act",
                "message": lim["status_label"],
            })

        # NDOH check
        active_proc = m.get("active_proceeding") or {}
        ndoh_str = active_proc.get("next_hearing_date") or ""
        ndoh_d = parse_iso_date(ndoh_str)
        if ndoh_d is not None:
            delta = (ndoh_d - ref).days
            if 0 <= delta <= 14:
                reminders.append({
                    "severity": "MEDIUM" if delta > 3 else "HIGH",
                    "badge": f"📅 NDOH in {delta}d",
                    "matter_id": mid,
                    "matter_title": m_title,
                    "category": "Court Hearing",
                    "message": f"Next Date of Hearing on {ndoh_d.isoformat()} in {active_proc.get('court_forum', '')}.",
                })

        # Unapproved drafts check
        drafts = db.list_drafts(tenant_id, mid)
        pending_drafts = [d for d in drafts if d.get("approval_status") != ApprovalStatus.APPROVED_BY_COUNSEL.value]
        if pending_drafts:
            reminders.append({
                "severity": "LOW",
                "badge": "🟡 Approval Pending",
                "matter_id": mid,
                "matter_title": m_title,
                "category": "Advocate Approval Gate",
                "message": f"{len(pending_drafts)} draft(s) awaiting Senior Advocate / AoR verification.",
            })

    sev_rank = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    reminders.sort(key=lambda r: (sev_rank.get(r["severity"], 3), r["matter_title"]))
    return reminders
