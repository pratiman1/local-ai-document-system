"""
nyayaflow/intelligence.py
-------------------------
AI Legal Intelligence Orchestration Layer for NyayaFlow AI:
1. Case Classification, Jurisdiction, Limitation & Statutory Cross-Mapping Engine.
2. Strategy Workspace: Legal Issue Framing, Reliefs/Prayers, Risk & Gap Analysis,
   and Precedent Assistant (with mandatory Citation Verification badges).
3. Post-Hearing Daily Order (Zimni) Delta Analyzer & Next-Filing Recommender.
4. Grounded Case-History RAG Q&A Synthesizer (works 100% offline deterministically
   and optionally upgrades via Local Ollama `127.0.0.1:11434/v1`).

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from nyayaflow.case_rag import CaseHistoryRAG
from nyayaflow.models import ApprovalStatus, CitationVerificationStatus
from nyayaflow.statutes import (
    compute_limitation_audit,
    determine_jurisdiction,
    map_statute_list,
)


# Structured Indian legal principle references — ALWAYS tagged Unverified until counsel confirms!
_PRECEDENT_PRINCIPLES_BY_CAT: Dict[str, List[Dict[str, str]]] = {
    "Civil / Commercial Recovery Suit": [
        {
            "case_name": "Patil Automation Pvt. Ltd. v. Rakheja Engineers Pvt. Ltd. (SC, 2022)",
            "principle": "Section 12A Commercial Courts Act pre-institution mediation is mandatory where no urgent interim relief is contemplated.",
            "verification_status": CitationVerificationStatus.UNVERIFIED.value,
        },
        {
            "case_name": "Arjun Panditrao Khotkar v. Kailash Kushanrao Gorantyal (SC, 2020)",
            "principle": "Mandatory certificate (now Sec. 63 BSA / earlier Sec. 65B(4) IEA) is required for secondary electronic evidence.",
            "verification_status": CitationVerificationStatus.UNVERIFIED.value,
        },
    ],
    "Criminal Complaint / FIR & Bail": [
        {
            "case_name": "Arnesh Kumar v. State of Bihar (SC, 2014)",
            "principle": "Mandatory notice of appearance (now Sec. 35 BNSS / earlier Sec. 41A CrPC) before arrest for offences punishable up to 7 years.",
            "verification_status": CitationVerificationStatus.UNVERIFIED.value,
        },
        {
            "case_name": "Satender Kumar Antil v. CBI (SC, 2022)",
            "principle": "Bail is the rule and jail is the exception; structured guidelines for grant of bail where accused cooperates.",
            "verification_status": CitationVerificationStatus.UNVERIFIED.value,
        },
    ],
    "Quashing Petition (Sec. 528 BNSS / 482 CrPC)": [
        {
            "case_name": "State of Haryana v. Bhajan Lal (SC, 1992)",
            "principle": "Seven illustrative categories where High Court may quash FIR/proceedings to prevent abuse of process (Sec. 528 BNSS / 482 CrPC).",
            "verification_status": CitationVerificationStatus.UNVERIFIED.value,
        },
        {
            "case_name": "Lalita Kumari v. Govt. of U.P. (SC, 2014)",
            "principle": "Preliminary inquiry permissible in commercial disputes before FIR registration to prevent criminalization of civil disputes.",
            "verification_status": CitationVerificationStatus.UNVERIFIED.value,
        },
    ],
    "Supreme Court SLP (Art. 136)": [
        {
            "case_name": "Pritam Singh v. The State (SC, 1950)",
            "principle": "Article 136 discretionary jurisdiction invoked where substantial question of law of general importance or grave miscarriage of justice arises.",
            "verification_status": CitationVerificationStatus.UNVERIFIED.value,
        },
    ],
}

_DEFAULT_PRECEDENTS: List[Dict[str, str]] = [
    {
        "case_name": "Dalpat Kumar v. Prahlad Singh (SC, 1992)",
        "principle": "Threefold test for temporary injunction: prima facie case, balance of convenience, and irreparable injury.",
        "verification_status": CitationVerificationStatus.UNVERIFIED.value,
    },
]


def run_case_intelligence_analysis(
    matter: Dict[str, Any],
    *,
    evidence_audit: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Computes full Stage 2 & 3 intelligence: jurisdiction, limitation, statutes, issues, prayers, precedents & risks."""
    cat = str(matter.get("case_category") or "Civil / Commercial Recovery Suit")
    jur = determine_jurisdiction(
        case_category=cat,
        suit_value_inr=float(matter.get("suit_value_inr") or 0.0),
        state=str(matter.get("state") or "Delhi"),
        city_district=str(matter.get("city_district") or ""),
        against_government=bool(matter.get("against_government")),
        urgent_interim_relief=bool(matter.get("urgent_interim_relief")),
        fir_date=str(matter.get("fir_date") or ""),
    )
    lim = compute_limitation_audit(cat, str(matter.get("cause_of_action_date") or ""))
    mapped_statutes = map_statute_list(
        list(matter.get("applicable_statutes") or []),
        fir_date=str(matter.get("fir_date") or ""),
    )

    # Frame triable legal issues & prayers
    client = matter.get("client_name") or "Petitioner / Plaintiff"
    opp = matter.get("opposite_party") or "Respondent / Defendant"
    if "Criminal" in cat or "Quashing" in cat:
        issues = [
            f"Whether the allegations against {client} disclose ingredients of the invoked BNS/IPC offences or represent a civil dispute.",
            "Whether mandatory procedural safeguards (Sec. 35 BNSS / 41A CrPC notice, grounds of arrest) were complied with.",
            "Whether custodial interrogation is warranted or bail/quashing relief is justified on parity and clean antecedents.",
        ]
        interim_prayers = [
            "Grant interim protection from arrest / stay of further coercive steps pending final disposal.",
            "Call for the Case Diary / Status Report from the Investigating Officer.",
        ]
        final_prayers = [
            "Allow the Petition and grant Regular/Anticipatory Bail or quash the impugned FIR and consequential proceedings.",
            "Pass any other order as this Hon'ble Court may deem fit in the interest of justice.",
        ]
    elif "SLP" in cat:
        issues = [
            "Whether the Hon'ble High Court erred in law in passing the impugned order without appreciating material documentary evidence.",
            "Whether a substantial question of law of general public importance arises under Article 136 of the Constitution.",
        ]
        interim_prayers = [
            "Grant ex-parte ad-interim stay of the operation and execution of the impugned High Court judgment/order.",
            "Grant exemption from filing certified copy / official translation of vernacular annexures.",
        ]
        final_prayers = [
            "Grant Special Leave to Appeal under Article 136 and set aside the impugned High Court judgment/order.",
        ]
    else:
        val = float(matter.get("suit_value_inr") or 0.0)
        val_txt = f"₹{val:,.0f}" if val > 0 else "the claimed sum"
        issues = [
            f"Whether {opp} committed breach of binding contractual/legal obligations owed to {client}.",
            f"Whether {client} is entitled to recovery of {val_txt} along with pendente lite and future interest.",
            "Whether the suit is within limitation and properly valued for territorial & pecuniary jurisdiction.",
        ]
        interim_prayers = [
            f"Grant ad-interim ex-parte injunction (Order XXXIX Rules 1 & 2 CPC) restraining {opp} from alienating assets/creating third-party rights.",
            "Direct furnishing of security pending disposal of the suit.",
        ]
        final_prayers = [
            f"Pass a Decree for {val_txt} with interest @ 18% p.a. and costs in favour of {client} against {opp}.",
            "Pass any other relief as this Hon'ble Court deems fit and proper.",
        ]

    risks: List[str] = []
    if lim.get("is_time_barred"):
        risks.append("CRITICAL: Limitation period appears expired — opposite party will raise Order VII Rule 11(d) / delay objection.")
    if evidence_audit and evidence_audit.get("missing_critical"):
        for m_ev in evidence_audit["missing_critical"]:
            risks.append(f"EVIDENCE GAP: Missing '{m_ev['label']}' — submit before next hearing.")
    if jur.get("mandatory_pre_litigation_steps"):
        risks.append(f"PROCEDURAL GATE: {jur['mandatory_pre_litigation_steps'][0]}")
    if not risks:
        risks.append("Standard contested-litigation risks: anticipate written-statement denial & document admissibility objections.")

    precedents = list(_PRECEDENT_PRINCIPLES_BY_CAT.get(cat, _DEFAULT_PRECEDENTS))

    return {
        "approval_status": ApprovalStatus.DRAFT_NEEDS_ADVOCATE_VERIFICATION.value,
        "case_category": cat,
        "jurisdiction": jur,
        "limitation": lim,
        "mapped_statutes": mapped_statutes,
        "legal_issues": issues,
        "interim_prayers": interim_prayers,
        "final_prayers": final_prayers,
        "risk_and_gap_analysis": risks,
        "precedents": precedents,
    }


def analyze_hearing_order(
    *,
    matter: Dict[str, Any],
    proceeding: Dict[str, Any],
    order_text: str,
    advocate_notes: str = "",
) -> Dict[str, Any]:
    """
    Post-Hearing Daily Order (Zimni) Delta Analyzer:
    Extracts court directions, NDOH, compliance deadlines, and recommends the exact next filing.
    """
    raw = f"{order_text or ''}\n{advocate_notes or ''}".strip()
    low = raw.lower()

    # Extract next date of hearing (NDOH)
    ndoh_m = re.search(
        r"(?:next date|ndoh|list on|listed on|adjourned to|put up on|re-notify on)\s*[:\-]?\s*(\d{1,2}[./-]\d{1,2}[./-](?:19|20)\d{2}|\d{4}-\d{2}-\d{2})",
        raw,
        re.IGNORECASE,
    )
    ndoh = ndoh_m.group(1) if ndoh_m else ""

    deadlines: List[str] = []
    if "written statement" in low or "reply" in low or "counter" in low:
        deadlines.append("File Reply / Rejoinder / Written Statement within court-stipulated weeks (check 30/120-day CPC commercial cap).")
    if "defect" in low or "objection" in low or "scrutiny" in low:
        deadlines.append("Cure Registry Scrutiny Defects & re-file before the next listing.")
    if "notice" in low or "summons" in low or "process fee" in low:
        deadlines.append("Deposit Process Fee (PF) & take steps for Dasti / Speed Post service within 7 days.")
    if "affidavit" in low or "evidence" in low or "63 bsa" in low or "65b" in low:
        deadlines.append("File Evidence Affidavit along with Sec. 63 BSA / 65B IEA Certificate and indexed annexures.")
    if not deadlines:
        deadlines.append("Prepare updated Hearing Brief, List of Dates, and Compilation of Judgments before NDOH.")

    adverse = any(k in low for k in ("dismissed", "rejected", "vacated", "refused", "adverse", "set aside"))
    if adverse:
        next_filing = (
            "Adverse Order Detected — Prepare Appeal Memo / Revision / High Court Writ or Supreme Court SLP (Art. 136) "
            "challenging specific impugned paragraphs, plus Stay Application."
        )
        recommend_escalation = True
    elif "written statement" in low or "counter affidavit" in low:
        next_filing = "Draft & File Replication / Rejoinder traversing opposing party's Written Statement."
        recommend_escalation = False
    elif "notice issued" in low or "interim" in low:
        next_filing = "Ensure timely service of Notice / Summons and file Compliance Affidavit."
        recommend_escalation = False
    else:
        next_filing = "File Written Submissions / Interlocutory Application aligned with Court directions."
        recommend_escalation = False

    summary = (
        f"Parsed order in {proceeding.get('court_forum', 'Court')} "
        + (f"(NDOH: {ndoh})" if ndoh else "(NDOH: verify manually)")
        + f" · {len(deadlines)} compliance task(s) identified."
    )

    return {
        "order_summary": summary,
        "next_hearing_date": ndoh,
        "compliance_deadlines": deadlines,
        "recommended_next_action": next_filing,
        "recommend_escalation": recommend_escalation,
    }


def answer_case_history_query(
    rag: CaseHistoryRAG,
    *,
    tenant_id: str,
    query: str,
    matter_id: Optional[str] = None,
    top_k: int = 5,
) -> Dict[str, Any]:
    """
    Executes Hybrid RRF Case-History RAG retrieval and synthesizes a strictly page-cited
    grounded response (100% offline-safe; never invents uncited facts).
    """
    search_res = rag.search_case_history(
        tenant_id=tenant_id,
        query=query,
        matter_id=matter_id,
        top_k=top_k,
    )
    hits = search_res["hits"]
    if not hits:
        answer = (
            "No matching excerpts found in the indexed Case History yet. "
            "Send converted documents from **📖 Translate & Convert** or upload pleadings/orders in **Stage 1: Fact Vault**."
        )
    else:
        bullets = []
        for h in hits:
            snippet = h["chunk_text"].replace("\n", " ").strip()[:280]
            bullets.append(f"- **{h['citation_tag']}** *({h['matched_via']})*: {snippet}")
        answer = (
            f"Found **{len(hits)} grounded excerpt(s)** in Case History (`{search_res['backend']}`, "
            f"`{search_res['latency_ms']} ms`):\n\n" + "\n".join(bullets)
        )

    return {
        "answer": answer,
        "hits": hits,
        "backend": search_res["backend"],
        "latency_ms": search_res["latency_ms"],
        "lexical_hits": search_res["lexical_hits"],
        "vector_hits": search_res["vector_hits"],
    }
