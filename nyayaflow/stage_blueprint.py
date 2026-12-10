"""
nyayaflow/stage_blueprint.py
----------------------------
Declarative 7-Stage Guided Workflow Blueprint, Manual-Upload vs. Translator-Import
Matrix, Case Completeness Calculator, and "Next Best Action" Guided Co-Pilot Engine.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

BADGE_MANUAL = "[Manual Upload Required]"
BADGE_TRANSLATOR = "[Import from Translator]"
BADGE_AI_DRAFT = "[AI Draft — Review & Approve]"

STAGE_BLUEPRINTS: Tuple[Dict[str, Any], ...] = (
    {
        "stage_index": 0,
        "short_label": "0. Intake",
        "title": "Stage 0: Counsel Appointment & Intake",
        "purpose": "Client KYC, Conflict Check, Vakalatnama & Engagement",
        "slots": (
            {
                "slot_key": "kyc_id",
                "label": "Client ID / KYC Documents",
                "source_type": "manual_required",
                "badge": BADGE_MANUAL,
                "mandatory": True,
                "keywords": ("kyc", "aadhaar", "pan", "id proof", "passport", "board resolution"),
            },
            {
                "slot_key": "signed_vakalatnama",
                "label": "Signed & Stamped Vakalatnama",
                "source_type": "manual_required",
                "badge": BADGE_MANUAL,
                "mandatory": True,
                "keywords": ("vakalatnama", "memo of appearance", "authority letter"),
            },
            {
                "slot_key": "fee_agreement",
                "label": "Fee Agreement / Engagement Memo",
                "source_type": "manual_required",
                "badge": BADGE_MANUAL,
                "mandatory": False,
                "keywords": ("fee agreement", "engagement", "retainer"),
            },
            {
                "slot_key": "regional_poa",
                "label": "Regional Authorization / Power of Attorney",
                "source_type": "translator_import",
                "badge": BADGE_TRANSLATOR,
                "mandatory": False,
                "keywords": ("power of attorney", "poa", "mukhtarnama", "authorization"),
            },
            {
                "slot_key": "draft_vakalat_conflict",
                "label": "Conflict Check & Draft Vakalatnama",
                "source_type": "ai_draft",
                "badge": BADGE_AI_DRAFT,
                "mandatory": False,
                "keywords": ("conflict", "vakalatnama"),
            },
        ),
    },
    {
        "stage_index": 1,
        "short_label": "1. Fact Vault",
        "title": "Stage 1: Case Input & Fact Vault",
        "purpose": "Gather raw facts, notices, base evidence & vernacular records",
        "slots": (
            {
                "slot_key": "base_evidence",
                "label": "Original Contracts / Bank Proofs / Legal Notice & Postal Receipts",
                "source_type": "manual_required",
                "badge": BADGE_MANUAL,
                "mandatory": True,
                "keywords": ("contract", "agreement", "invoice", "bank", "cheque", "legal notice", "postal", "receipt", "evidence"),
            },
            {
                "slot_key": "vernacular_records",
                "label": "Vernacular FIR / Jamabandi / Land Records / Witness Statements",
                "source_type": "translator_import",
                "badge": BADGE_TRANSLATOR,
                "mandatory": False,
                "keywords": ("fir", "first information", "jamabandi", "khatauni", "7/12", "land record", "police report", "witness", "translated"),
            },
            {
                "slot_key": "chronology_lod",
                "label": "Master Chronology (List of Dates) & Missing Evidence Audit",
                "source_type": "ai_draft",
                "badge": BADGE_AI_DRAFT,
                "mandatory": False,
                "keywords": ("chronology", "list of dates"),
            },
        ),
    },
    {
        "stage_index": 2,
        "short_label": "2. Forum",
        "title": "Stage 2: Case Type & Jurisdiction",
        "purpose": "Classify matter, territorial/pecuniary forum & limitation audit",
        "slots": (
            {
                "slot_key": "prior_filings",
                "label": "Prior Court Filings / Statutory Notices (if limitation contested)",
                "source_type": "manual_required",
                "badge": BADGE_MANUAL,
                "mandatory": False,
                "keywords": ("prior filing", "section 80", "limitation", "mediation", "12a"),
            },
            {
                "slot_key": "regional_tribunal_order",
                "label": "Prior Regional Tribunal / Revenue Order",
                "source_type": "translator_import",
                "badge": BADGE_TRANSLATOR,
                "mandatory": False,
                "keywords": ("tribunal", "revenue order", "tehsildar", "collector", "sdm"),
            },
            {
                "slot_key": "forum_limitation_audit",
                "label": "Forum Classification, Jurisdiction & Limitation Audit",
                "source_type": "ai_draft",
                "badge": BADGE_AI_DRAFT,
                "mandatory": True,
                "keywords": ("jurisdiction", "limitation"),
            },
        ),
    },
    {
        "stage_index": 3,
        "short_label": "3. Strategy",
        "title": "Stage 3: Case Direction & Strategy",
        "purpose": "Frame legal issues, reliefs/prayers, defenses & citations",
        "slots": (
            {
                "slot_key": "advocate_notes",
                "label": "Advocate Handwritten Strategy Notes / Client Memo",
                "source_type": "manual_required",
                "badge": BADGE_MANUAL,
                "mandatory": False,
                "keywords": ("strategy", "memo", "handwritten", "instructions"),
            },
            {
                "slot_key": "vernacular_affidavit",
                "label": "Vernacular Supporting Affidavit / Local Bylaws",
                "source_type": "translator_import",
                "badge": BADGE_TRANSLATOR,
                "mandatory": False,
                "keywords": ("bylaw", "affidavit", "supporting"),
            },
            {
                "slot_key": "issue_prayer_matrix",
                "label": "Issue Matrix, Relief/Prayer Builder & Citation Verification",
                "source_type": "ai_draft",
                "badge": BADGE_AI_DRAFT,
                "mandatory": False,
                "keywords": ("issue", "prayer", "relief"),
            },
        ),
    },
    {
        "stage_index": 4,
        "short_label": "4. Filing Packet",
        "title": "Stage 4: Court Document Production",
        "purpose": "Draft pleadings, attach True Translated Copies & run eFiling 3.0 Preflight",
        "slots": (
            {
                "slot_key": "signed_affidavit",
                "label": "Signed Verification & Supporting Affidavits",
                "source_type": "manual_required",
                "badge": BADGE_MANUAL,
                "mandatory": True,
                "keywords": ("verification", "signed affidavit", "notarised", "oath"),
            },
            {
                "slot_key": "court_fee_receipt",
                "label": "Court Fee / e-Stamp & Advocate Welfare Stamp Receipt",
                "source_type": "manual_required",
                "badge": BADGE_MANUAL,
                "mandatory": True,
                "keywords": ("court fee", "e-stamp", "estamp", "welfare stamp", "challan"),
            },
            {
                "slot_key": "true_translated_annexures",
                "label": "Paired 'True Translated Copy' Annexures (Annexure P-1...)",
                "source_type": "translator_import",
                "badge": BADGE_TRANSLATOR,
                "mandatory": False,
                "keywords": ("true translated", "annexure", "translated copy"),
            },
            {
                "slot_key": "court_filing_packet",
                "label": "Court-Formatted Petition/Plaint + eFiling 3.0 Preflight",
                "source_type": "ai_draft",
                "badge": BADGE_AI_DRAFT,
                "mandatory": True,
                "keywords": ("plaint", "petition", "bail", "writ", "slp", "draft"),
            },
        ),
    },
    {
        "stage_index": 5,
        "short_label": "5. Hearing Loop",
        "title": "Stage 5: Filing & Hearing I/O Loop",
        "purpose": "Filing diary receipt, scrutiny defects, Zimni orders & replies (repeats per date)",
        "slots": (
            {
                "slot_key": "filing_diary_receipt",
                "label": "Filing Diary Receipt / Registry Defect Sheet",
                "source_type": "manual_required",
                "badge": BADGE_MANUAL,
                "mandatory": True,
                "keywords": ("diary", "filing receipt", "defect", "scrutiny", "talwana"),
            },
            {
                "slot_key": "opposing_pleadings_zimni",
                "label": "Opposing Pleadings (WS/Counter) / Scanned Zimni Orders",
                "source_type": "manual_required",
                "badge": BADGE_MANUAL,
                "mandatory": False,
                "keywords": ("written statement", "counter", "reply", "zimni", "order sheet"),
            },
            {
                "slot_key": "vernacular_orders",
                "label": "Vernacular Lower-Court Orders / Cross-Exam Depositions",
                "source_type": "translator_import",
                "badge": BADGE_TRANSLATOR,
                "mandatory": False,
                "keywords": ("deposition", "cross examination", "lower court order", "zimni"),
            },
            {
                "slot_key": "hearing_io_update",
                "label": "Order Summary, NDOH & Statutory Deadline Update",
                "source_type": "ai_draft",
                "badge": BADGE_AI_DRAFT,
                "mandatory": False,
                "keywords": ("hearing", "ndoh"),
            },
        ),
    },
    {
        "stage_index": 6,
        "short_label": "6. Judgment / Appeal",
        "title": "Stage 6: Final Judgment, Execution & Appeal",
        "purpose": "Certified Copy (Nakal) of Judgment, Execution or Escalation to HC / SC",
        "slots": (
            {
                "slot_key": "certified_nakal_judgment",
                "label": "Certified Copy (Nakal) of Final Judgment / Decree",
                "source_type": "manual_required",
                "badge": BADGE_MANUAL,
                "mandatory": True,
                "keywords": ("final judgment", "decree", "nakal", "certified copy", "impugned judgment"),
            },
            {
                "slot_key": "translated_trial_judgment",
                "label": "Regional Trial Court Judgment Translated to English (for HC Appeal)",
                "source_type": "translator_import",
                "badge": BADGE_TRANSLATOR,
                "mandatory": False,
                "keywords": ("trial court judgment", "translated judgment", "appeal"),
            },
            {
                "slot_key": "execution_or_escalation",
                "label": "Judgment Analysis, Execution Petition or HC/SC Escalation",
                "source_type": "ai_draft",
                "badge": BADGE_AI_DRAFT,
                "mandatory": False,
                "keywords": ("execution", "appeal", "slp"),
            },
        ),
    },
)


def get_stage_blueprint(stage_index: int) -> Dict[str, Any]:
    idx = max(0, min(len(STAGE_BLUEPRINTS) - 1, int(stage_index)))
    return STAGE_BLUEPRINTS[idx]


def _match_slot_against_records(
    slot: Dict[str, Any],
    stage_idx: int,
    evidence_docs: Sequence[Dict[str, Any]],
    drafts: Sequence[Dict[str, Any]],
    hearings: Sequence[Dict[str, Any]],
    has_jurisdiction_analysis: bool,
    has_chronology: bool,
) -> Tuple[bool, str, str]:
    """Returns `(satisfied, matched_id, matched_label)` for a single stage checklist slot."""
    skey = slot["slot_key"]
    stype = slot["source_type"]

    # 1. AI Draft / Analysis slots
    if stype == "ai_draft":
        if skey == "forum_limitation_audit" and has_jurisdiction_analysis:
            return True, "jurisdiction_audit", "Forum & Limitation Audit Saved"
        if skey == "chronology_lod" and has_chronology:
            return True, "chronology", "Chronology / List of Dates Built"
        if skey == "hearing_io_update" and len(hearings) > 0:
            return True, hearings[0].get("hearing_id", "hearing"), f"{len(hearings)} Hearing(s) Logged"
        if skey == "court_filing_packet" and len(drafts) > 0:
            return True, drafts[0].get("draft_id", "draft"), str(drafts[0].get("title") or "Draft Ready")
        if skey in ("draft_vakalat_conflict", "issue_prayer_matrix", "execution_or_escalation") and len(drafts) > 0:
            return True, drafts[0].get("draft_id", "draft"), str(drafts[0].get("title") or "AI Draft Ready")

    # 2. Direct slot_key match in nf_evidence_documents
    for doc in evidence_docs:
        if str(doc.get("slot_key") or "").strip() == skey:
            return True, str(doc.get("doc_id") or ""), str(doc.get("title") or doc.get("annexure_label") or "Uploaded")

    # 3. Keyword heuristic fallback against title / doc_role / extracted text
    kws = slot.get("keywords") or ()
    for doc in evidence_docs:
        hay = f"{doc.get('title', '')} {doc.get('doc_role', '')} {doc.get('source_filename', '')} {str(doc.get('extracted_text', ''))[:1500]}".lower()
        if any(kw in hay for kw in kws):
            # If slot is translator_import, prefer conversion docs or any matching translated doc
            if stype == "translator_import" and not (
                doc.get("from_conversion_pipeline") or doc.get("original_text") or "translat" in hay or any(kw in hay for kw in kws)
            ):
                continue
            return True, str(doc.get("doc_id") or ""), str(doc.get("title") or doc.get("annexure_label") or "Attached")

    return False, "", ""


def compute_case_completeness(
    matter: Dict[str, Any],
    *,
    evidence_docs: Sequence[Dict[str, Any]] = (),
    drafts: Sequence[Dict[str, Any]] = (),
    hearings: Sequence[Dict[str, Any]] = (),
    has_jurisdiction_analysis: bool = False,
    has_chronology: bool = False,
) -> Dict[str, Any]:
    """
    Computes stage-by-stage completion status, overall Case Completeness % (0–100),
    all missing items for the Case Library Audit Drawer, and the single clearest
    "Next Best Action" instruction for local counsel.
    """
    stages_out: List[Dict[str, Any]] = []
    missing_items: List[Dict[str, Any]] = []
    total_mandatory = 0
    satisfied_mandatory = 0
    first_incomplete_stage: Optional[int] = None

    for bp in STAGE_BLUEPRINTS:
        s_idx = bp["stage_index"]
        slot_results: List[Dict[str, Any]] = []
        stage_mand_total = 0
        stage_mand_done = 0
        stage_any_done = False

        for slot in bp["slots"]:
            ok, mid, mlabel = _match_slot_against_records(
                slot,
                s_idx,
                evidence_docs,
                drafts,
                hearings,
                has_jurisdiction_analysis,
                has_chronology,
            )
            if ok:
                stage_any_done = True
            if slot["mandatory"]:
                total_mandatory += 1
                stage_mand_total += 1
                if ok:
                    satisfied_mandatory += 1
                    stage_mand_done += 1
                else:
                    missing_items.append(
                        {
                            "stage_index": s_idx,
                            "stage_short": bp["short_label"],
                            "slot_key": slot["slot_key"],
                            "label": slot["label"],
                            "source_type": slot["source_type"],
                            "badge": slot["badge"],
                            "mandatory": True,
                        }
                    )
            slot_results.append(
                {
                    **slot,
                    "satisfied": ok,
                    "matched_id": mid,
                    "matched_label": mlabel,
                }
            )

        if stage_mand_total > 0 and stage_mand_done == stage_mand_total:
            st_status = "complete"
            dot = "🟢"
        elif stage_mand_total == 0 and stage_any_done:
            st_status = "complete"
            dot = "🟢"
        elif first_incomplete_stage is None:
            first_incomplete_stage = s_idx
            st_status = "gaps" if stage_any_done else "active"
            dot = "🟠" if stage_any_done else "🔵"
        else:
            st_status = "gaps" if stage_any_done else "upcoming"
            dot = "🟠" if stage_any_done else "⚪"

        stages_out.append(
            {
                "stage_index": s_idx,
                "short_label": bp["short_label"],
                "title": bp["title"],
                "purpose": bp["purpose"],
                "status": st_status,
                "dot": dot,
                "mandatory_done": stage_mand_done,
                "mandatory_total": stage_mand_total,
                "slots": slot_results,
            }
        )

    pct = int(round((satisfied_mandatory / float(max(1, total_mandatory))) * 100))
    missing_mandatory_count = max(0, total_mandatory - satisfied_mandatory)

    # Compute the single clearest "Next Best Action"
    active_idx = first_incomplete_stage if first_incomplete_stage is not None else 6
    active_stage = stages_out[active_idx]
    stage_missing = [s for s in active_stage["slots"] if s["mandatory"] and not s["satisfied"]]

    if stage_missing:
        top_slot = stage_missing[0]
        missing_names = " and ".join(s["label"] for s in stage_missing[:2])
        instruction = (
            f"You need {len(stage_missing)} mandatory item(s) in {active_stage['title']}: {missing_names}."
        )
        cta_label = (
            f"📥 Import {top_slot['label']}"
            if top_slot["source_type"] == "translator_import"
            else (f"🤖 Generate {top_slot['label']}" if top_slot["source_type"] == "ai_draft" else f"⬆️ Upload {top_slot['label']}")
        )
        next_action = {
            "stage_index": active_idx,
            "stage_title": active_stage["title"],
            "headline": f"Stage {active_idx} of 6 — {active_stage['short_label']}",
            "instruction": instruction,
            "cta_label": cta_label,
            "target_slot_key": top_slot["slot_key"],
            "action_type": top_slot["source_type"],
        }
    else:
        next_action = {
            "stage_index": 6,
            "stage_title": STAGE_BLUEPRINTS[6]["title"],
            "headline": "All Mandatory Filing & Lifecycle Items Complete",
            "instruction": "Your case file is 100% ready for court hearing, execution, or High Court / Supreme Court escalation.",
            "cta_label": "🏛️ Review Final Judgment & Escalation",
            "target_slot_key": "execution_or_escalation",
            "action_type": "ai_draft",
        }

    return {
        "completeness_pct": pct,
        "total_mandatory": total_mandatory,
        "satisfied_mandatory": satisfied_mandatory,
        "missing_mandatory_count": missing_mandatory_count,
        "active_stage_index": active_idx,
        "stages": stages_out,
        "missing_items": missing_items,
        "next_best_action": next_action,
    }
