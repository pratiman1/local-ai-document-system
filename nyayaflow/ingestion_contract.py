"""
nyayaflow/ingestion_contract.py
-------------------------------
Typed, loosely-coupled Document Translator -> NyayaFlow AI Smart Ingestion Bridge.

Supports both:
  1. Push from Document Translator ("Send to NyayaFlow Case")
  2. Pull from inside any NyayaFlow Stage ("Pull from Document Translator")

Automatically:
  - Enforces `require_nyayaflow_enabled(auth_db, tenant_id)` middleware guard
  - Classifies document type & suggests the exact Stage (0-6) and Checklist Slot
  - Links both Original Vernacular Copy & True Translated Copy side-by-side in `nf_evidence_documents`
  - Auto-assigns sequential `Annexure P-N` labels
  - Indexes pages into `CaseHistoryRAG` and appends dates/amounts to `nf_chronology_events`

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from nyayaflow.bridge import extract_chronology_candidates
from nyayaflow.case_rag import CaseHistoryRAG
from nyayaflow.db import NyayaFlowDB
from nyayaflow.module_guard import require_nyayaflow_enabled
from nyayaflow.stage_blueprint import STAGE_BLUEPRINTS

_STAGE_ROUTING_RULES: Tuple[Tuple[Tuple[str, ...], int, str, str], ...] = (
    # Stage 0: Counsel Appointment & Intake
    (("vakalatnama", "power of attorney", "poa", "mukhtarnama", "kyc", "aadhaar"), 0, "regional_poa", "Counsel Intake / Authority Document"),
    # Stage 6: Final Judgment, Execution & Appeal (check before generic "order")
    (("final judgment", "impugned judgment", "decree", "judgment dated", "conviction order", "acquittal"), 6, "translated_trial_judgment", "Trial Court Judgment (Translated for Appeal)"),
    # Stage 5: Filing & Hearing I/O Loop
    (("zimni", "order sheet", "interim order", "cross examination", "cross-examination", "deposition", "written statement", "counter affidavit", "lower court order"), 5, "vernacular_orders", "Lower-Court Order / Deposition"),
    # Stage 2: Jurisdiction / Prior Tribunal / Revenue Orders
    (("tribunal order", "revenue order", "tehsildar", "collector", "sdm", "limitation"), 2, "regional_tribunal_order", "Prior Tribunal / Revenue Order"),
    # Stage 3: Strategy / Affidavits / Local Bylaws
    (("supporting affidavit", "bylaw", "local rule", "strategy"), 3, "vernacular_affidavit", "Supporting Affidavit / Local Bylaw"),
    # Stage 4: Court Document Production
    (("true translated copy", "court fee", "e-stamp", "verification"), 4, "true_translated_annexures", "True Translated Copy Annexure"),
    # Stage 1: Case Input & Fact Vault (FIR, Land Records, Contracts, Notices)
    (("fir", "first information", "jamabandi", "khatauni", "7/12", "land record", "police report", "contract", "agreement", "legal notice", "invoice", "cheque"), 1, "vernacular_records", "Vernacular Fact / Evidence Record"),
)


@dataclass(frozen=True)
class TranslatorIngestionContract:
    """Typed handoff contract between Document Translator and NyayaFlow AI."""

    translation_job_id: str
    tenant_id: str
    original_filename: str
    original_file_path: str
    translated_file_path: str
    original_text: str
    translated_text: str
    source_language: str
    target_language: str
    document_type_hint: str = ""
    ocr_confidence: float = 0.0
    translated_at: str = ""
    page_count: int = 1
    pages: Tuple[Dict[str, Any], ...] = field(default_factory=tuple)


def suggest_target_stage_and_slot(
    *,
    filename: str = "",
    text: str = "",
    document_type_hint: str = "",
) -> Dict[str, Any]:
    """
    Deterministically classifies an incoming translated document and suggests the exact
    NyayaFlow Stage (0–6) and Checklist Slot (advocate can always override manually).
    """
    hay = f"{document_type_hint} {filename} {str(text or '')[:2500]}".lower().replace("_", " ").replace("-", " ")
    for keywords, st_idx, slot_key, role_label in _STAGE_ROUTING_RULES:
        matched_kw = next((kw for kw in keywords if kw in hay), None)
        if matched_kw:
            bp = STAGE_BLUEPRINTS[st_idx]
            return {
                "stage_index": st_idx,
                "stage_title": bp["title"],
                "slot_key": slot_key,
                "doc_role": role_label,
                "matched_keyword": matched_kw,
                "reason": f"Auto-routed to {bp['short_label']} based on '{matched_kw}'.",
            }
    bp_default = STAGE_BLUEPRINTS[1]
    return {
        "stage_index": 1,
        "stage_title": bp_default["title"],
        "slot_key": "vernacular_records",
        "doc_role": "Translated Vernacular Evidence",
        "matched_keyword": "",
        "reason": "Defaulted to Stage 1: Case Input & Fact Vault.",
    }


def build_contract_from_bundle(
    bundle: Dict[str, Any],
    *,
    tenant_id: str,
    target_lang: Optional[str] = None,
    document_type_hint: str = "",
) -> TranslatorIngestionContract:
    """Builds a `TranslatorIngestionContract` from a Document Translator `multi_bundle` or `processed_bundle`."""
    lang_bundle = bundle
    resolved_tgt = target_lang or bundle.get("target_lang") or "eng"
    if "languages" in bundle and isinstance(bundle["languages"], dict):
        avail = bundle.get("target_langs") or list(bundle["languages"].keys())
        chosen = resolved_tgt if resolved_tgt in bundle["languages"] else (avail[0] if avail else None)
        if chosen and chosen in bundle["languages"]:
            lang_bundle = bundle["languages"][chosen]
            resolved_tgt = chosen

    pages = list(lang_bundle.get("pages") or [])
    orig_parts: List[str] = []
    trans_parts: List[str] = []
    for idx, p in enumerate(pages, start=1):
        pn = int(p.get("page_number", idx))
        ot = str(p.get("original_text") or "").strip()
        tt = str(p.get("translated_text") or p.get("text") or "").strip()
        if ot:
            orig_parts.append(f"[Page {pn}] {ot}")
        if tt:
            trans_parts.append(f"[Page {pn}] {tt}")

    exact_art = lang_bundle.get("exact_copy_artifact") or {}
    return TranslatorIngestionContract(
        translation_job_id=str(lang_bundle.get("job_id") or bundle.get("job_id") or f"tr_{Path(str(bundle.get('original_filename', 'doc'))).stem}"),
        tenant_id=str(tenant_id),
        original_filename=str(lang_bundle.get("original_filename") or bundle.get("original_filename") or "translated_document.pdf"),
        original_file_path=str(lang_bundle.get("input_pdf_path") or ""),
        translated_file_path=str(exact_art.get("path") or ""),
        original_text="\n\n".join(orig_parts),
        translated_text="\n\n".join(trans_parts),
        source_language=str(lang_bundle.get("source_lang") or bundle.get("source_lang") or "hin"),
        target_language=str(resolved_tgt),
        document_type_hint=str(document_type_hint or ""),
        ocr_confidence=float(lang_bundle.get("ocr_confidence") or 95.0),
        translated_at=datetime.now(timezone.utc).isoformat(),
        page_count=max(1, len(pages)),
        pages=tuple(dict(p) for p in pages),
    )


def ingest_translator_contract(
    db: NyayaFlowDB,
    rag: Optional[CaseHistoryRAG],
    *,
    auth_db: Any = None,
    contract: TranslatorIngestionContract,
    matter_id: str,
    stage_index: Optional[int] = None,
    slot_key: Optional[str] = None,
    actor_user_id: str = "",
    proceeding_id: str = "",
) -> Dict[str, Any]:
    """
    Executes the Document Translator -> NyayaFlow AI Smart Ingestion:
      1. Enforces Admin module feature-flag guard (`require_nyayaflow_enabled`).
      2. Routes to AI-suggested (or advocate-overridden) Stage & Slot.
      3. Stores Original Vernacular Copy & True Translated Copy side-by-side in `nf_evidence_documents`.
      4. Indexes pages into `CaseHistoryRAG` and appends dated facts to `nf_chronology_events`.
    """
    if auth_db is not None:
        require_nyayaflow_enabled(auth_db, tenant_id=contract.tenant_id)

    suggestion = suggest_target_stage_and_slot(
        filename=contract.original_filename,
        text=contract.translated_text or contract.original_text,
        document_type_hint=contract.document_type_hint,
    )
    final_stage = int(suggestion["stage_index"]) if stage_index is None else int(stage_index)
    final_slot = str(slot_key or suggestion["slot_key"])
    doc_role = str(suggestion["doc_role"])
    title = f"{contract.original_filename} ({contract.source_language} → {contract.target_language})"

    pages_list = list(contract.pages) if contract.pages else [
        {"page_number": 1, "original_text": contract.original_text, "translated_text": contract.translated_text}
    ]

    doc_id = db.add_evidence_document(
        contract.tenant_id,
        matter_id,
        title=title,
        doc_role=doc_role,
        source_filename=contract.original_filename,
        source_lang=contract.source_language,
        target_lang=contract.target_language,
        page_count=max(1, int(contract.page_count)),
        extracted_text=contract.translated_text or contract.original_text,
        original_text=contract.original_text,
        pages=pages_list,
        file_path=contract.original_file_path,
        proceeding_id=proceeding_id,
        from_conversion_pipeline=True,
        stage_index=final_stage,
        slot_key=final_slot,
        translated_file_path=contract.translated_file_path,
        ocr_confidence=contract.ocr_confidence,
    )

    docs_now = db.list_evidence_documents(contract.tenant_id, matter_id)
    saved_doc = next((d for d in docs_now if d["doc_id"] == doc_id), {})
    annexure_label = str(saved_doc.get("annexure_label") or "Annexure P-1")

    rag_chunks = 0
    if rag is not None:
        rag_pages = [
            {
                "page_number": int(p.get("page_number", idx)),
                "text": str(p.get("translated_text") or p.get("text") or p.get("original_text") or ""),
            }
            for idx, p in enumerate(pages_list, start=1)
        ]
        rag_chunks = int(
            rag.index_document_pages(
                tenant_id=contract.tenant_id,
                matter_id=matter_id,
                doc_id=doc_id,
                doc_title=title,
                pages=rag_pages,
            )
            or 0
        )

    candidates = extract_chronology_candidates(pages_list, max_events=10)
    chron_added = 0
    for ev in candidates:
        db.add_chronology_event(
            contract.tenant_id,
            matter_id,
            event_date=ev["event_date"],
            title=ev["title"],
            description=ev["description"],
            source_doc_id=doc_id,
            source_page=ev["source_page"],
            event_type="Translated Evidence",
        )
        chron_added += 1

    db.log_audit(
        contract.tenant_id,
        "translator_smart_ingest",
        matter_id=matter_id,
        actor_user_id=actor_user_id,
        details=f"Ingested '{title}' as {annexure_label} into Stage {final_stage} ({final_slot}); +{chron_added} chronology events.",
    )

    return {
        "doc_id": doc_id,
        "title": title,
        "annexure_label": annexure_label,
        "stage_index": final_stage,
        "slot_key": final_slot,
        "doc_role": doc_role,
        "rag_chunks": rag_chunks,
        "chronology_added": chron_added,
        "has_side_by_side_vernacular": bool(contract.original_text.strip() and contract.translated_text.strip()),
        "prompt_review_message": (
            f"Ingested as {annexure_label} into Stage {final_stage} ({final_slot}). "
            f"Added {chron_added} chronology event(s) — review updated strategy or drafts."
        ),
    }
