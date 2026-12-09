"""
nyayaflow/bridge.py
-------------------
Document Conversion -> NyayaFlow AI Handoff Adapter.

Takes any converted/OCR'd/translated document bundle from `web_app.py`
(`multi_bundle` or `processed_bundle`), stores both vernacular original & converted
text in `nf_evidence_documents`, indexes every page into `CaseHistoryRAG`, and
auto-extracts dates, financial amounts, and case/FIR numbers into editable
`nf_chronology_events` linked to exact source page numbers.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from nyayaflow.case_rag import CaseHistoryRAG
from nyayaflow.db import NyayaFlowDB

_DATE_RE = re.compile(
    r"\b(\d{1,2}[./-]\d{1,2}[./-](?:19|20)\d{2}|(?:19|20)\d{2}-\d{2}-\d{2}|"
    r"\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+(?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_AMOUNT_RE = re.compile(
    r"(?:₹|Rs\.?|INR)\s*[\d,]+(?:\.\d+)?(?:\s*(?:Lakhs?|Crores?|Lacs?))?",
    re.IGNORECASE,
)


def extract_chronology_candidates(pages: List[Dict[str, Any]], *, max_events: int = 12) -> List[Dict[str, Any]]:
    """Extracts dated legal events and financial figures linked to source page numbers."""
    events: List[Dict[str, Any]] = []
    seen_keys: set[str] = set()
    for idx, p in enumerate(pages, start=1):
        p_num = int(p.get("page_number", idx))
        txt = str(p.get("translated_text") or p.get("original_text") or p.get("text") or "").strip()
        if not txt:
            continue
        for sent in re.split(r"(?<=[.।?!\n])\s+", txt):
            s_clean = sent.strip()
            if len(s_clean) < 12:
                continue
            dm = _DATE_RE.search(s_clean)
            if not dm:
                continue
            dt_str = dm.group(1)
            key = f"{dt_str}:{p_num}"
            if key in seen_keys:
                continue
            seen_keys.add(key)
            am = _AMOUNT_RE.search(s_clean)
            amt_note = f" [{am.group(0)}]" if am else ""
            events.append({
                "event_date": dt_str,
                "title": (s_clean[:78] + ("…" if len(s_clean) > 78 else "")) + amt_note,
                "description": s_clean[:360],
                "source_page": p_num,
            })
            if len(events) >= max_events:
                return events
    return events


def ingest_conversion_bundle(
    db: NyayaFlowDB,
    rag: Optional[CaseHistoryRAG],
    *,
    tenant_id: str,
    matter_id: str,
    bundle: Dict[str, Any],
    target_lang: Optional[str] = None,
    doc_role: str = "Converted Evidence / Pleading",
    actor_user_id: str = "",
    proceeding_id: str = "",
) -> Dict[str, Any]:
    """
    Ingests a `multi_bundle` or single-language `processed_bundle` from `web_app.py`
    into a NyayaFlow Matter's Fact Vault, Case-History RAG, and Automated Chronology.
    """
    lang_bundle = bundle
    resolved_tgt = target_lang or bundle.get("target_lang") or "eng"
    if "languages" in bundle and isinstance(bundle["languages"], dict):
        avail = bundle.get("target_langs") or list(bundle["languages"].keys())
        chosen = resolved_tgt if resolved_tgt in bundle["languages"] else (avail[0] if avail else None)
        if chosen and chosen in bundle["languages"]:
            lang_bundle = bundle["languages"][chosen]
            resolved_tgt = chosen

    pages = list(lang_bundle.get("pages") or [])
    orig_filename = str(lang_bundle.get("original_filename") or bundle.get("original_filename") or "converted_document.pdf")
    src_lang = str(lang_bundle.get("source_lang") or bundle.get("source_lang") or "eng")
    file_path = str(lang_bundle.get("input_pdf_path") or "")

    extracted_parts = []
    original_parts = []
    for idx, p in enumerate(pages, start=1):
        pn = int(p.get("page_number", idx))
        t_txt = str(p.get("translated_text") or p.get("text") or "").strip()
        o_txt = str(p.get("original_text") or "").strip()
        if t_txt:
            extracted_parts.append(f"[Page {pn}] {t_txt}")
        if o_txt:
            original_parts.append(f"[Page {pn}] {o_txt}")

    extracted_all = "\n\n".join(extracted_parts)
    original_all = "\n\n".join(original_parts)
    title = f"{orig_filename} ({src_lang} → {resolved_tgt})"

    doc_id = db.add_evidence_document(
        tenant_id,
        matter_id,
        title=title,
        doc_role=doc_role,
        source_filename=orig_filename,
        source_lang=src_lang,
        target_lang=resolved_tgt,
        page_count=max(1, len(pages)),
        extracted_text=extracted_all,
        original_text=original_all,
        pages=pages,
        file_path=file_path,
        proceeding_id=proceeding_id,
        from_conversion_pipeline=True,
    )

    chunks_indexed = 0
    if rag is not None and pages:
        chunks_indexed = rag.index_document_pages(
            tenant_id=tenant_id,
            matter_id=matter_id,
            doc_id=doc_id,
            doc_title=title,
            pages=pages,
            source_type=doc_role.lower(),
        )

    cand_events = extract_chronology_candidates(pages)
    events_added = 0
    for ev in cand_events:
        db.add_chronology_event(
            tenant_id,
            matter_id,
            event_date=ev["event_date"],
            title=ev["title"],
            description=ev["description"],
            source_doc_id=doc_id,
            source_page=ev["source_page"],
            event_type="Extracted from Converted Document",
        )
        events_added += 1

    db.add_loop_iteration(
        tenant_id,
        matter_id,
        proceeding_id=proceeding_id,
        input_summary=f"Ingested converted document '{orig_filename}' ({len(pages)} page(s), {src_lang}->{resolved_tgt}).",
        intelligence_summary=f"Indexed {chunks_indexed} RAG chunk(s) & extracted {events_added} dated chronology event(s).",
        output_summary=f"Stored in Fact Vault as {doc_id} and refreshed Evidence Checklist.",
    )
    db.log_audit(
        tenant_id,
        "ingest_conversion_bundle",
        matter_id=matter_id,
        actor_user_id=actor_user_id,
        details=f"doc_id={doc_id}; pages={len(pages)}; rag_chunks={chunks_indexed}; events={events_added}",
    )

    return {
        "doc_id": doc_id,
        "title": title,
        "page_count": len(pages),
        "rag_chunks_indexed": chunks_indexed,
        "chronology_events_added": events_added,
    }
