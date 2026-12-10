"""
nyayaflow/case_library.py
-------------------------
Interactive Case Library Engine: Browse, Search, Filter, Case Health/Completeness
Meter, Audit & Quick-Fix Gap Ingestion, and Inline Record Updating.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

from nyayaflow.bridge import extract_chronology_candidates
from nyayaflow.case_rag import CaseHistoryRAG
from nyayaflow.db import NyayaFlowDB
from nyayaflow.stage_blueprint import STAGE_BLUEPRINTS, compute_case_completeness


def _normalize_tier_bucket(court_tier: str) -> str:
    low = (court_tier or "").strip().lower()
    if "supreme" in low:
        return "supreme_court"
    if "high" in low:
        return "high_court"
    return "lower_court"


def build_case_library_entries(
    db: NyayaFlowDB,
    *,
    tenant_id: str,
    search_query: str = "",
    filter_chip: str = "all",
    reference_date: Optional[date] = None,
    client_user_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Returns enriched Case Library entries with live Completeness %, Missing Items,
    Next Best Action, Court Tier, and NDOH — filtered by search query and filter chip.
    """
    ref = reference_date or date.today()
    today_iso = ref.isoformat()
    q = (search_query or "").strip().lower()
    chip = (filter_chip or "all").strip().lower()

    matters = db.list_matters(tenant_id, client_user_id=client_user_id)
    entries: List[Dict[str, Any]] = []

    for m in matters:
        mid = m["matter_id"]
        docs = db.list_evidence_documents(tenant_id, mid)
        drafts = db.list_drafts(tenant_id, mid)
        hearings = db.list_hearings(tenant_id, mid)
        chron = db.list_chronology_events(tenant_id, mid)
        j_audit = db.get_latest_jurisdiction_analysis(tenant_id, mid)

        comp = compute_case_completeness(
            m,
            evidence_docs=docs,
            drafts=drafts,
            hearings=hearings,
            has_jurisdiction_analysis=(j_audit is not None),
            has_chronology=(len(chron) > 0),
        )
        ap = m.get("active_proceeding") or {}
        tier_raw = str(ap.get("court_tier") or "District / Trial Court")
        tier_bucket = _normalize_tier_bucket(tier_raw)
        ndoh = str(ap.get("next_hearing_date") or "").strip()
        proc_status = str(ap.get("status") or "ACTIVE").upper()
        is_disposed = proc_status in ("DISPOSED", "CLOSED")

        entry = {
            "matter": m,
            "matter_id": mid,
            "title": str(m.get("title") or "Untitled Matter"),
            "cnr_number": str(m.get("cnr_number") or ""),
            "case_number": str(ap.get("case_number") or ""),
            "court_forum": str(ap.get("court_forum") or ""),
            "court_tier": tier_raw,
            "tier_bucket": tier_bucket,
            "client_name": str(m.get("client_name") or ""),
            "opposite_party": str(m.get("opposite_party") or ""),
            "case_category": str(m.get("case_category") or ""),
            "next_hearing_date": ndoh,
            "is_disposed": is_disposed,
            "status": proc_status,
            "completeness_pct": comp["completeness_pct"],
            "missing_mandatory_count": comp["missing_mandatory_count"],
            "active_stage_index": comp["active_stage_index"],
            "active_stage_label": STAGE_BLUEPRINTS[comp["active_stage_index"]]["short_label"],
            "next_best_action": comp["next_best_action"],
            "completeness": comp,
            "evidence_count": len(docs),
            "draft_count": len(drafts),
        }

        # Filter chip matching
        if chip == "missing_docs" and entry["missing_mandatory_count"] == 0:
            continue
        elif chip == "action_today" and not (ndoh == today_iso or entry["missing_mandatory_count"] > 0):
            continue
        elif chip == "lower_court" and tier_bucket != "lower_court":
            continue
        elif chip == "high_court" and tier_bucket != "high_court":
            continue
        elif chip == "supreme_court" and tier_bucket != "supreme_court":
            continue
        elif chip == "disposed" and not is_disposed:
            continue

        # Search query matching (Party, CNR, Case No., Court, Category, Statutes)
        if q:
            hay = " ".join([
                entry["title"],
                entry["cnr_number"],
                entry["case_number"],
                entry["court_forum"],
                entry["client_name"],
                entry["opposite_party"],
                entry["case_category"],
                " ".join(str(s) for s in (m.get("applicable_statutes") or [])),
            ]).lower()
            if q not in hay:
                continue

        entries.append(entry)

    return entries


def upload_manual_slot_document(
    db: NyayaFlowDB,
    rag: Optional[CaseHistoryRAG],
    *,
    tenant_id: str,
    matter_id: str,
    stage_index: int,
    slot_key: str,
    filename: str,
    file_bytes: bytes = b"",
    text_content: str = "",
    doc_role: str = "Manual Upload",
    actor_user_id: str = "",
    file_path: str = "",
) -> Dict[str, Any]:
    """
    Uploads a manual document directly into a specific stage slot (from the Guided Stage
    Workspace OR the Case Library Audit & Quick-Fix Drawer), extracts text if PDF/TXT,
    indexes into CaseHistoryRAG, and updates Chronology.
    """
    extracted = (text_content or "").strip()
    page_count = 1
    pages_list: List[Dict[str, Any]] = []

    if not extracted and file_bytes:
        ext = Path(filename or "upload.pdf").suffix.lower()
        if ext in (".txt", ".md"):
            extracted = file_bytes.decode("utf-8", errors="replace").strip()
        elif ext == ".pdf":
            try:
                import pymupdf
                with pymupdf.open(stream=file_bytes, filetype="pdf") as doc:
                    page_count = max(1, len(doc))
                    parts: List[str] = []
                    for i, pg in enumerate(doc, start=1):
                        pt = (pg.get_text("text") or "").strip()
                        if pt:
                            parts.append(f"[Page {i}] {pt}")
                            pages_list.append({"page_number": i, "translated_text": pt})
                    extracted = "\n\n".join(parts)
            except Exception:
                extracted = ""

    if not extracted:
        extracted = f"Manually uploaded file: {filename} (Stage {stage_index}, slot: {slot_key})."
    if not pages_list:
        pages_list = [{"page_number": 1, "translated_text": extracted}]

    doc_id = db.add_evidence_document(
        tenant_id,
        matter_id,
        title=filename or f"Manual Upload ({slot_key})",
        doc_role=doc_role,
        source_filename=filename,
        source_lang="eng",
        target_lang="eng",
        page_count=page_count,
        extracted_text=extracted,
        original_text="",
        pages=pages_list,
        file_path=file_path,
        from_conversion_pipeline=False,
        stage_index=int(stage_index),
        slot_key=str(slot_key),
    )

    if rag is not None:
        rag.index_document_pages(
            tenant_id=tenant_id,
            matter_id=matter_id,
            doc_id=doc_id,
            doc_title=filename or slot_key,
            pages=[{"page_number": p["page_number"], "text": p["translated_text"]} for p in pages_list],
        )

    chron_added = 0
    for ev in extract_chronology_candidates(pages_list, max_events=6):
        db.add_chronology_event(
            tenant_id,
            matter_id,
            event_date=ev["event_date"],
            title=ev["title"],
            description=ev["description"],
            source_doc_id=doc_id,
            source_page=ev["source_page"],
            event_type="Manual Upload",
        )
        chron_added += 1

    db.log_audit(
        tenant_id,
        "manual_slot_upload",
        matter_id=matter_id,
        actor_user_id=actor_user_id,
        details=f"Uploaded '{filename}' into Stage {stage_index} ({slot_key}); +{chron_added} chronology events.",
    )
    return {"doc_id": doc_id, "stage_index": int(stage_index), "slot_key": slot_key, "chronology_added": chron_added}
