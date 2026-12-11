"""
nyayaflow/drafter.py
--------------------
Indian Court-Compliant Legal Document Drafting Engine (14 Templates).

Formats every document to Indian court filing standards:
- Formal Cause Title (`IN THE HON'BLE ...`)
- Memo of Parties, Numbered Paragraphs, Annexure Cross-References (`Annexure P-1`)
- Verification Clause & Advocate / AoR Signature Block
- Mandatory `DRAFT — NEEDS ADVOCATE VERIFICATION` banner until approved via RBAC Gate.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional, Tuple


LEGAL_DRAFT_TEMPLATES: Tuple[str, ...] = (
    "Vakalatnama / Memo of Appearance",
    "Legal Notice (Civil / Sec. 80 CPC / Sec. 138 NI Act)",
    "Plaint (Civil / Commercial Suit)",
    "Written Statement",
    "Replication / Rejoinder",
    "Interlocutory Application (IA — Stay / Injunction / Sec. 5 Condonation)",
    "Bail Application (Sec. 482 / 483 BNSS <-> Sec. 438 / 439 CrPC)",
    "Quashing Petition (Sec. 528 BNSS <-> Sec. 482 CrPC)",
    "Writ Petition (Article 226 / Article 32)",
    "Civil / Criminal Appeal Memo",
    "Special Leave Petition (SLP — Article 136)",
    "Supporting Affidavit & Verification",
    "Memo of Parties",
    "Index + Synopsis & List of Dates",
)


def polish_legal_draft_with_vault(
    draft_markdown: str,
    *,
    template_name: str = "Legal Pleading",
    transport_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Polishes an Indian court draft using the Admin Vault's `Default Legal / NyayaFlow Model`
    (`purpose='legal'`) via RuntimeSecretsService, preserving all dates, sections, and annexures.
    """
    from services.runtime_secrets import get_runtime_secrets_service

    rts = get_runtime_secrets_service()
    sys_prompt = (
        f"You are a senior Indian High Court / Supreme Court advocate refining a {template_name}. "
        "Keep formal Indian court pleading structure, preserve ALL case numbers, dates, statutory sections, "
        "party names, and Annexure labels strictly unchanged. Return ONLY the refined markdown draft."
    )
    res = rts.call_active_ai_polisher(
        system_prompt=sys_prompt,
        user_prompt=draft_markdown,
        purpose="legal",
        temperature=0.15,
        transport_fn=transport_fn,
    )
    if not res.get("used_fallback") and res.get("text"):
        return {
            "content_markdown": str(res["text"]).strip(),
            "ai_polished": True,
            "provider": res.get("provider", ""),
            "model": res.get("model", ""),
        }
    return {
        "content_markdown": draft_markdown,
        "ai_polished": False,
        "provider": "offline_template",
        "model": "",
    }


def generate_court_draft(
    *,
    template_name: str,
    matter: Dict[str, Any],
    proceeding: Optional[Dict[str, Any]] = None,
    chronology_events: Optional[List[Dict[str, Any]]] = None,
    evidence_docs: Optional[List[Dict[str, Any]]] = None,
    intelligence: Optional[Dict[str, Any]] = None,
    rag_context_hits: Optional[List[Dict[str, Any]]] = None,
    counsel_name: str = "Advocate for Petitioner / Plaintiff",
    enrollment_no: str = "D/____/20__",
    use_ai_legal_polish: bool = False,
    transport_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """Generates a structured Indian court-compliant legal draft grounded in matter records."""
    proc = proceeding or matter.get("active_proceeding") or {}
    court_forum = str(proc.get("court_forum") or "HON'BLE DISTRICT & SESSIONS COURT")
    case_no = str(proc.get("case_number") or "________ OF 2026")
    client = str(matter.get("client_name") or "PETITIONER / PLAINTIFF")
    opp = str(matter.get("opposite_party") or "RESPONDENT / DEFENDANT")
    state = str(matter.get("state") or "NEW DELHI")
    city = str(matter.get("city_district") or state)
    facts = str(matter.get("fact_summary") or "Detailed facts as per client instructions and annexed records.").strip()
    statutes = list(matter.get("applicable_statutes") or [])
    ev_docs = list(evidence_docs or [])
    chron = list(chronology_events or [])
    intel = intelligence or {}
    today_str = date.today().strftime("%d.%m.%Y")

    cause_title = (
        f"IN THE HON'BLE {court_forum.upper()}\n"
        f"AT {city.upper()}\n"
        f"CASE NO. {case_no}\n\n"
        f"IN THE MATTER OF:\n"
        f"{client.upper()}                                        ... PETITIONER / PLAINTIFF\n"
        f"VERSUS\n"
        f"{opp.upper()}                                           ... RESPONDENT / DEFENDANT\n"
    )

    annexure_lines = [
        f"- **{d.get('annexure_label') or f'Annexure P-{i}'}**: {d.get('title', 'Document')} ({d.get('page_count', 1)} page(s))"
        for i, d in enumerate(ev_docs, start=1)
    ] or ["- **Annexure P-1**: Primary Supporting Document (to be annexed)"]

    chron_lines = [
        f"| {e.get('event_date') or 'TBD'} | {e.get('title', '')} | Page {e.get('source_page', 1)} |"
        for e in chron[:15]
    ] or [f"| {today_str} | Filing of {template_name} | — |"]

    rag_lines = [
        f"- {h.get('citation_tag', '')}: {str(h.get('chunk_text', '')).replace(chr(10), ' ')[:200]}"
        for h in (rag_context_hits or [])[:4]
    ]

    issues = list(intel.get("legal_issues") or ["Triable issues arising out of the annexed documentary record."])
    prayers = list(intel.get("final_prayers") or ["Grant the reliefs prayed for in the interest of justice."])
    interim = list(intel.get("interim_prayers") or [])
    precedents = list(intel.get("precedents") or [])

    if "Vakalatnama" in template_name:
        body = (
            f"# VAKALATNAMA / MEMO OF APPEARANCE\n\n"
            f"```\n{cause_title}\n```\n\n"
            f"KNOW ALL to whom these presents shall come that I/We, **{client}**, the above-named Petitioner/Plaintiff, "
            f"do hereby appoint **{counsel_name}** (Enrollment No. `{enrollment_no}`), Advocate(s), to appear, act, "
            f"plead, file applications, withdraw monies, compromise, and conduct the above-noted proceeding on my/our behalf.\n\n"
            f"**Executed at {city} on {today_str}.**\n\n"
            f"Signature of Client: _______________________   Accepted by Counsel: **{counsel_name}**"
        )
    elif "Index" in template_name or "Synopsis" in template_name:
        body = (
            f"# INDEX, SYNOPSIS & LIST OF DATES\n\n"
            f"```\n{cause_title}\n```\n\n"
            f"## LIST OF DATES & EVENTS\n\n"
            f"| Date | Event / Particulars | Source Page |\n"
            f"| :--- | :--- | :---: |\n"
            + "\n".join(chron_lines)
            + "\n\n## INDEX OF ANNEXURES\n"
            + "\n".join(annexure_lines)
        )
    else:
        stat_str = ", ".join(statutes) if statutes else "Applicable provisions of Indian Law"
        body = (
            f"> **[DRAFT — NEEDS ADVOCATE VERIFICATION BEFORE FILING]**\n\n"
            f"# {template_name.upper()}\n\n"
            f"```\n{cause_title}\n```\n\n"
            f"**UNDER:** {stat_str}\n\n"
            f"**MOST RESPECTFULLY SHOWETH:**\n\n"
            f"1. That the Petitioner/Plaintiff, **{client}**, is constrained to approach this Hon'ble Court against **{opp}**.\n\n"
            f"2. **Brief Facts of the Case:** {facts}\n\n"
            f"3. **Jurisdiction & Maintainability:** "
            f"{(intel.get('jurisdiction') or {}).get('territorial_jurisdiction', f'This Honble Court has territorial and pecuniary jurisdiction at {city}.')} "
            f"{(intel.get('jurisdiction') or {}).get('pecuniary_jurisdiction', '')}\n\n"
            f"4. **Limitation:** {(intel.get('limitation') or {}).get('status_label', 'The present proceeding is filed within the prescribed period of limitation.')}\n\n"
            f"5. **Key Legal Issues & Grounds:**\n"
            + "\n".join(f"   {chr(97 + i)}) {iss}" for i, iss in enumerate(issues))
            + "\n\n6. **Relied-Upon Annexures & Case History Record:**\n"
            + "\n".join(annexure_lines)
            + (("\n\n**Grounded Excerpts from Case-History RAG:**\n" + "\n".join(rag_lines)) if rag_lines else "")
            + "\n\n## PRAYER\n\n"
            + "In view of the facts and circumstances stated above, it is most respectfully prayed that this Hon'ble Court may graciously be pleased to:\n"
            + "\n".join(f"- **({chr(97 + i)})** {pr}" for i, pr in enumerate(interim + prayers))
            + f"\n\n## VERIFICATION\n\n"
            f"Verified at **{city}** on this **{today_str}** that the contents of paragraphs 1 to 6 above are true and correct "
            f"to the best of my knowledge and belief based on records maintained in the ordinary course.\n\n"
            f"**DEPONENT / PETITIONER ({client})**\n\n"
            f"**FILED THROUGH:** {counsel_name} (`{enrollment_no}`)"
        )

    ai_meta = {"ai_polished": False, "provider": "offline_template", "model": ""}
    if use_ai_legal_polish:
        pol = polish_legal_draft_with_vault(body, template_name=template_name, transport_fn=transport_fn)
        body = pol["content_markdown"]
        ai_meta = {"ai_polished": pol["ai_polished"], "provider": pol["provider"], "model": pol["model"]}

    return {
        "title": f"{template_name} — {matter.get('title', 'Matter')}",
        "template_name": template_name,
        "content_markdown": body,
        "citations": precedents,
        **ai_meta,
    }
