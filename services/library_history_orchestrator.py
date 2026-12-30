"""
services/library_history_orchestrator.py
----------------------------------------
Unified, Deterministic Read-Model, Capability Engine, Fresh Artifact Resolver,
and Atomic Delete/Sync Orchestrator for KLINGUA AI:
  - Book Library (`?tab=books`)
  - My History (`?tab=history`)
  - Step 4 Final Outcome Hub (`web/guided_outcome_workspace.py`)

Design invariants:
  1. Single authoritative capability contract (`available_actions`) derived from
     real DB + filesystem/Spaces state — buttons are never guessed in the UI.
  2. Unified 5-Step Journey status vocabulary (`RUNNING`, `QUEUED`, `PAUSED`,
     `ACTION_REQUIRED`, `NEEDS_REVIEW`, `OUTCOME_READY`, `CLOSED`, `SOURCE_ONLY`).
  3. On-demand fresh download resolution: local disk -> fresh `.prepared_exports/`
     -> on-demand conversion -> DigitalOcean Spaces fallback -> explicit error.
  4. Confirmed atomic delete purges `.prepared_exports/`, clears stale preview/
     download session tokens, syncs `BookLineageStore`, and bumps revision.
  5. 100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import logging
import mimetypes
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, MutableMapping, Optional, Sequence

logger = logging.getLogger(__name__)

_EXPORT_LOCKS_GUARD = threading.Lock()
_EXPORT_LOCKS: Dict[str, threading.Lock] = {}
_EXPORT_CONVERT_SEM = threading.Semaphore(1)
_EXPORT_JOBS_LOCK = threading.Lock()
_EXPORT_JOBS: Dict[str, Dict[str, Any]] = {}


def _get_export_lock(key: str) -> threading.Lock:
    with _EXPORT_LOCKS_GUARD:
        lock = _EXPORT_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _EXPORT_LOCKS[key] = lock
        return lock

from services.job_recovery import soft_delete_book_file
from services.local_document_loader import (
    build_book_library_tree,
    convert_saved_book_file,
)
from services.storage_manager import StorageManager, atomic_write_bytes
from services.tenant_context import TenantJobContext


def _mime_for_path(path: Path) -> str:
    ext = path.suffix.lower()
    explicit = {
        ".pdf": "application/pdf",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ".html": "text/html; charset=utf-8",
        ".htm": "text/html; charset=utf-8",
        ".txt": "text/plain; charset=utf-8",
        ".md": "text/markdown; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".epub": "application/epub+zip",
    }
    if ext in explicit:
        return explicit[ext]
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def canonicalize_job_status(
    raw_status: str,
    *,
    durable_row: Optional[Dict[str, Any]] = None,
    is_proofread: bool = False,
) -> str:
    """
    Maps legacy `auth_db` + `DurableJobStore` statuses into one canonical 5-Step code:
      RUNNING | QUEUED | PAUSED | ACTION_REQUIRED | NEEDS_REVIEW | OUTCOME_READY | CLOSED | SOURCE_ONLY
    """
    dur_st = str((durable_row or {}).get("status") or "").strip().upper()
    st = dur_st or str(raw_status or "").strip().upper()

    if st in ("CLOSED", "ARCHIVED"):
        return "CLOSED"
    if st in ("OUTCOME_READY",):
        return "OUTCOME_READY"
    if st in ("NEEDS_REVIEW",):
        return "OUTCOME_READY" if is_proofread else "NEEDS_REVIEW"
    if st in ("ACTION_REQUIRED", "FAILED", "INTERRUPTED", "CANCELLED", "STOPPED"):
        return "ACTION_REQUIRED"
    if st in ("PAUSED", "PAUSING"):
        return "PAUSED"
    if st in ("RUNNING", "RESUMING", "STOPPING", "TRANSLATING"):
        return "RUNNING"
    if st in ("QUEUED", "INPUT_READY"):
        return "QUEUED"
    if st in ("COMPLETED",):
        return "OUTCOME_READY" if is_proofread else "NEEDS_REVIEW"
    return "SOURCE_ONLY"


def compute_edition_capabilities(
    *,
    file_path: Optional[Path],
    status_label: str,
    durable_row: Optional[Dict[str, Any]] = None,
    allow_book_download: bool = False,
    nyayaflow_enabled: bool = False,
    spaces_available: bool = False,
    source_available: bool = True,
) -> Dict[str, Any]:
    """
    Backend-driven capability flags for a single Book Library edition/file row.
    Enforced identically in both Shelf/Tree View and Flat File List.
    """
    exists_disk = bool(file_path is not None and Path(file_path).is_file())
    exists_anywhere = exists_disk or bool(spaces_available)
    st_txt = str(status_label or "")
    is_proofread = "Proofread" in st_txt or "Final" in st_txt
    is_converting = "Converting" in st_txt

    dur_st = str((durable_row or {}).get("status") or "").strip().upper()
    if is_converting or dur_st in ("RUNNING", "RESUMING", "QUEUED", "PAUSED", "PAUSING"):
        canonical = "PAUSED" if dur_st in ("PAUSED", "PAUSING") else ("QUEUED" if dur_st == "QUEUED" else "RUNNING")
    elif dur_st in ("ACTION_REQUIRED", "FAILED", "INTERRUPTED", "STOPPED"):
        canonical = "ACTION_REQUIRED"
    elif dur_st == "CLOSED":
        canonical = "CLOSED"
    elif is_proofread or dur_st == "OUTCOME_READY":
        canonical = "OUTCOME_READY"
    elif exists_anywhere:
        canonical = "NEEDS_REVIEW"
    else:
        canonical = "SOURCE_ONLY"

    jid = str((durable_row or {}).get("id") or "")
    fc = (durable_row or {}).get("failure_checkpoint") or {}
    resume_pg = int(fc.get("failed_page") or (int((durable_row or {}).get("completed_units") or 0) + 1))

    can_download = exists_anywhere and canonical in ("OUTCOME_READY", "CLOSED") and (is_proofread or allow_book_download or dur_st in ("OUTCOME_READY", "CLOSED"))
    disabled_reason = ""
    if canonical in ("RUNNING", "QUEUED", "PAUSED"):
        primary_action = "open_live"
        primary_label = "🔄 Open Live Progress →"
        target_tab = "translate"
        disabled_reason = "Conversion is currently in progress. Wait for completion before downloading."
    elif canonical == "ACTION_REQUIRED":
        primary_action = "open_recovery"
        primary_label = f"⚠️ Recover & Resume (Pg {resume_pg}) →"
        target_tab = "translate"
        disabled_reason = f"Job requires recovery at Page {resume_pg}."
    elif canonical in ("OUTCOME_READY", "CLOSED") and can_download:
        primary_action = "view_download"
        primary_label = "⬇️ Download"
        target_tab = "books"
    elif exists_anywhere:
        primary_action = "complete_review"
        primary_label = "📝 Proofread & Finalize →"
        target_tab = "word"
        disabled_reason = "Complete proofreading & quality check in Page Editing Studio to unlock Download."
    else:
        primary_action = "start_translation"
        primary_label = "➡️ Translate This Book →"
        target_tab = "translate"
        disabled_reason = "No converted file exists yet on disk or cloud storage."

    return {
        "canonical_status": canonical,
        "primary_action": primary_action,
        "primary_label": primary_label,
        "target_tab": target_tab,
        "target_journey_job_id": jid,
        "can_open_live": canonical in ("RUNNING", "QUEUED", "PAUSED"),
        "can_recover": canonical == "ACTION_REQUIRED",
        "resume_from_page": resume_pg,
        "can_proofread": exists_disk and canonical not in ("RUNNING", "QUEUED"),
        "proofread_target_path": str(file_path) if exists_disk else "",
        "can_view_preview": exists_disk,
        "can_download_original": can_download,
        "can_download_pdf": can_download,
        "can_download_docx": can_download,
        "can_add_language": bool(source_available),
        "can_send_to_nyayaflow": bool(nyayaflow_enabled and exists_disk and canonical in ("OUTCOME_READY", "CLOSED", "NEEDS_REVIEW")),
        "can_delete": exists_disk,
        "disabled_reason": disabled_reason,
    }


def compute_history_row_capabilities(
    job: Dict[str, Any],
    *,
    nyayaflow_enabled: bool = False,
) -> Dict[str, Any]:
    """
    Backend-driven deterministic action contract for a single row in `🕘 My History`.
    Every job state maps to exactly one unmistakable primary action and destination.
    """
    dur = job.get("durable_row") if isinstance(job.get("durable_row"), dict) else None
    diag = job.get("diagnosis") if isinstance(job.get("diagnosis"), dict) else {}
    out_path_str = str(job.get("output_file_path") or (dur or {}).get("final_output_path") or "")
    out_exists = bool(out_path_str and Path(out_path_str).is_file())
    is_proofread = bool(
        job.get("is_proofread")
        or ("_edited" in out_path_str.lower())
        or ("_validated" in out_path_str.lower())
        or ("_final" in out_path_str.lower())
        or str((dur or {}).get("status") or "").upper() in ("OUTCOME_READY", "CLOSED")
    )

    canonical = canonicalize_job_status(
        str(job.get("status") or ""),
        durable_row=dur,
        is_proofread=is_proofread,
    )
    jid = str(job.get("id") or "")
    has_durable = dur is not None
    resume_pg = int(diag.get("resume_from_page") or (int((dur or {}).get("completed_units") or 0) + 1))
    preserved_cnt = int(job.get("preserved_pages_count") or diag.get("preserved_pages_count") or 0)
    book_slug = str(job.get("book_slug") or Path(str(job.get("original_filename") or "book")).stem)

    disabled_reason = ""
    if canonical in ("RUNNING", "QUEUED", "PAUSED"):
        primary_action = "open_live"
        primary_label = "▶️ Open & Resume Live →" if canonical == "PAUSED" else "🔄 Open Live Progress →"
        target_tab = "translate"
        disabled_reason = "Job is active on the server."
    elif canonical == "ACTION_REQUIRED":
        primary_action = "open_recovery"
        primary_label = f"⚠️ Recover & Resume (Pg {resume_pg}) →"
        target_tab = "translate"
        disabled_reason = str(diag.get("headline") or "Action required to resume.")
    elif canonical == "NEEDS_REVIEW":
        primary_action = "complete_review"
        primary_label = "📝 Complete Review & Sign-Off →"
        target_tab = "word" if out_exists else ("translate" if has_durable else "books")
        if not out_exists and not has_durable:
            disabled_reason = "Output file was moved or deleted; check Book Library."
    elif canonical in ("OUTCOME_READY", "CLOSED"):
        primary_action = "view_download"
        primary_label = "📚 View & Download in Library →"
        target_tab = "books"
    else:
        primary_action = "start_translation"
        primary_label = "📖 Open in Translate →"
        target_tab = "translate"

    return {
        "canonical_status": canonical,
        "primary_action": primary_action,
        "primary_label": primary_label,
        "target_tab": target_tab,
        "target_journey_job_id": jid if has_durable else "",
        "book_slug": book_slug,
        "can_open_live": canonical in ("RUNNING", "QUEUED", "PAUSED"),
        "can_recover": canonical == "ACTION_REQUIRED",
        "resume_from_page": resume_pg,
        "preserved_pages_count": preserved_cnt,
        "can_proofread": out_exists or preserved_cnt > 0,
        "proofread_target_path": out_path_str if out_exists else "",
        "can_open_step4_hub": has_durable and canonical in ("OUTCOME_READY", "CLOSED", "NEEDS_REVIEW"),
        "can_download_original": out_exists and canonical in ("OUTCOME_READY", "CLOSED"),
        "can_send_to_nyayaflow": bool(nyayaflow_enabled and out_exists),
        "disabled_reason": disabled_reason,
    }


def _match_durable_for_file(
    fpath: Path,
    book_name: str,
    durable_jobs: Sequence[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    f_low = fpath.name.lower()
    f_str = str(fpath)
    b_low = book_name.strip().lower()
    for d in durable_jobs:
        if str(d.get("final_output_path") or "") == f_str:
            return d
    for d in durable_jobs:
        orig = str(d.get("original_filename") or "").strip().lower()
        if orig and (orig == f_low or Path(orig).stem == b_low or b_low in orig):
            return d
    return None


def build_unified_book_shelf(
    grouped_books: Dict[str, List[Path]],
    *,
    source_books: Optional[Sequence[Dict[str, Any]]] = None,
    durable_jobs: Optional[Sequence[Dict[str, Any]]] = None,
    bg_jobs: Optional[Sequence[Dict[str, Any]]] = None,
    history_jobs: Optional[Sequence[Dict[str, Any]]] = None,
    nyayaflow_enabled: bool = False,
    spaces_available: bool = False,
    search_query: str = "",
    status_filter: str = "all",
    focus_book: str = "",
) -> Dict[str, Any]:
    """
    Merges `BookLineageStore` + disk `grouped_books` + `DurableJobStore` + `BackgroundJobRunner`
    into ONE canonical Book Library shelf grouped by Source Book, eliminating duplicate catalogs.
    """
    tree = build_book_library_tree(grouped_books, active_jobs=bg_jobs)
    dur_list = list(durable_jobs or [])
    hist_list = list(history_jobs or [])

    src_by_key: Dict[str, Dict[str, Any]] = {}
    for sb in (source_books or []):
        for k in (
            str(sb.get("book_context") or "").strip().lower(),
            Path(str(sb.get("original_filename") or "")).stem.strip().lower(),
            str(sb.get("title") or "").strip().lower(),
        ):
            if k and k not in src_by_key:
                src_by_key[k] = sb

    shelf_books: List[Dict[str, Any]] = []
    seen_slugs: set[str] = set()
    tot_editions = 0
    tot_ready = 0
    tot_review = 0

    for bnode in tree["books"]:
        bname = str(bnode["book_name"])
        slug_low = bname.strip().lower()
        seen_slugs.add(slug_low)
        sb = src_by_key.get(slug_low)
        if sb is None and bnode["sources"]:
            sb = src_by_key.get(Path(bnode["sources"][0]["name"]).stem.strip().lower())

        gate = bnode.get("pipeline_gate") or {}
        allow_book_dl = bool(gate.get("allow_download", False))

        matching_runs = [
            j for j in hist_list
            if Path(str(j.get("original_filename") or "")).stem.strip().lower() == slug_low
            or slug_low in str(j.get("original_filename") or "").strip().lower()
        ]
        matching_dur = [
            d for d in dur_list
            if Path(str(d.get("original_filename") or "")).stem.strip().lower() == slug_low
            or slug_low in str(d.get("original_filename") or "").strip().lower()
        ]

        src_path = ""
        if sb and sb.get("stored_path") and Path(str(sb["stored_path"])).is_file():
            src_path = str(sb["stored_path"])
        elif bnode["sources"]:
            src_path = str(bnode["sources"][0]["path"])
        source_avail = bool(src_path and Path(src_path).is_file())
        from services.pdf_splitter import check_pdf_health_cached as _chk_pdf_health
        src_health = _chk_pdf_health(src_path) if (source_avail and str(src_path).lower().endswith(".pdf")) else {"healthy": True, "reason": ""}

        editions: List[Dict[str, Any]] = []
        for c_item in bnode["converted"]:
            fp = Path(c_item["path"])
            dur_match = _match_durable_for_file(fp, bname, matching_dur or dur_list)
            caps = compute_edition_capabilities(
                file_path=fp,
                status_label=str(c_item.get("status") or ""),
                durable_row=dur_match,
                allow_book_download=allow_book_dl,
                nyayaflow_enabled=nyayaflow_enabled,
                spaces_available=spaces_available,
                source_available=source_avail,
            )
            ed_health = _chk_pdf_health(fp) if fp.suffix.lower() == ".pdf" else {"healthy": True, "reason": ""}
            item_status_lbl = str(c_item.get("status") or "")
            if not ed_health["healthy"]:
                item_status_lbl = "🚫 Corrupted / Blank — Not Fit for Translation"
                caps = {
                    **caps,
                    "canonical_status": "ACTION_REQUIRED",
                    "can_download_original": False,
                    "can_view_preview": False,
                    "disabled_reason": ed_health["reason"],
                }
            tot_editions += 1
            if caps["canonical_status"] in ("OUTCOME_READY", "CLOSED"):
                tot_ready += 1
            elif caps["canonical_status"] == "NEEDS_REVIEW":
                tot_review += 1
            editions.append({
                **c_item,
                "status": item_status_lbl,
                "is_corrupted": not ed_health["healthy"],
                "corruption_reason": ed_health["reason"],
                "durable_row": dur_match,
                "available_actions": caps,
            })

        # Compute overall book status bucket for filtering
        ed_statuses = {e["available_actions"]["canonical_status"] for e in editions}
        if "RUNNING" in ed_statuses or "QUEUED" in ed_statuses or "PAUSED" in ed_statuses:
            book_bucket = "converting"
        elif "ACTION_REQUIRED" in ed_statuses:
            book_bucket = "recovery"
        elif "OUTCOME_READY" in ed_statuses or "CLOSED" in ed_statuses:
            book_bucket = "ready"
        elif "NEEDS_REVIEW" in ed_statuses:
            book_bucket = "review"
        else:
            book_bucket = "source_only"

        title = str((sb or {}).get("title") or bname)
        author = str((sb or {}).get("author") or "")
        shelf_books.append({
            "book_name": bname,
            "book_slug": bname,
            "book_id": str((sb or {}).get("id") or ""),
            "title": title,
            "author": author,
            "doc_type": str((sb or {}).get("doc_type") or (bnode["sources"][0]["format"] if bnode["sources"] else "FILE")),
            "page_count": int((sb or {}).get("page_count") or 0),
            "word_count": int((sb or {}).get("word_count") or 0),
            "source_lang": str((sb or {}).get("source_lang") or "eng"),
            "updated_at": str((sb or {}).get("updated_at") or ""),
            "source_book": sb,
            "source_file_path": src_path,
            "source_available": source_avail,
            "is_corrupted": not src_health["healthy"],
            "corruption_reason": src_health["reason"],
            "sources": bnode["sources"],
            "editions": editions,
            "status": "🚫 Corrupted / Blank — Not Fit for Translation" if not src_health["healthy"] else bnode["status"],
            "status_bucket": "recovery" if not src_health["healthy"] else book_bucket,
            "pipeline_gate": gate,
            "total_files": bnode["total_files"],
            "run_count": max(len(matching_runs), len(matching_dur)),
        })

    # Include registered source books that don't yet have any files in grouped_books
    for sb in (source_books or []):
        bc = str(sb.get("book_context") or Path(str(sb.get("original_filename") or "book")).stem).strip()
        if bc.lower() in seen_slugs:
            continue
        sp = str(sb.get("stored_path") or "")
        s_avail = bool(sp and Path(sp).is_file())
        from services.pdf_splitter import check_pdf_health_cached as _chk_pdf_health_sb
        sb_health = _chk_pdf_health_sb(sp) if (s_avail and sp.lower().endswith(".pdf")) else {"healthy": True, "reason": ""}
        shelf_books.append({
            "book_name": bc,
            "book_slug": bc,
            "book_id": str(sb.get("id") or ""),
            "title": str(sb.get("title") or sb.get("original_filename") or bc),
            "author": str(sb.get("author") or ""),
            "doc_type": str(sb.get("doc_type") or "FILE"),
            "page_count": int(sb.get("page_count") or 0),
            "word_count": int(sb.get("word_count") or 0),
            "source_lang": str(sb.get("source_lang") or "eng"),
            "updated_at": str(sb.get("updated_at") or ""),
            "source_book": sb,
            "source_file_path": sp if s_avail else "",
            "source_available": s_avail,
            "is_corrupted": not sb_health["healthy"],
            "corruption_reason": sb_health["reason"],
            "sources": [],
            "editions": [],
            "status": "🚫 Corrupted / Blank — Not Fit for Translation" if not sb_health["healthy"] else "📄 Source Only",
            "status_bucket": "recovery" if not sb_health["healthy"] else "source_only",
            "pipeline_gate": {
                "stage_index": 1,
                "stage_label": "Step 1/4: Needs Translation",
                "next_action_label": "➡️ Next Action: Translate This Book",
                "next_action_type": "translate",
                "allow_download": False,
                "guide_text": "Source book is saved in Library. Click + Add Target Language to translate.",
            },
            "total_files": 1 if s_avail else 0,
            "run_count": 0,
        })

    # Apply deterministic search, status, and focus_book filters
    q_low = (search_query or "").strip().lower()
    st_f = (status_filter or "all").strip().lower()
    fb_low = (focus_book or "").strip().lower()

    filtered: List[Dict[str, Any]] = []
    for b in shelf_books:
        if fb_low and fb_low != b["book_slug"].lower() and fb_low not in b["title"].lower():
            continue
        if st_f != "all" and b["status_bucket"] != st_f:
            continue
        if q_low:
            hay = " ".join([
                b["book_name"],
                b["title"],
                b["author"],
                b["source_lang"],
                " ".join(str(e.get("name", "")) + " " + str(e.get("language", "")) for e in b["editions"]),
            ]).lower()
            if q_low not in hay:
                continue
        filtered.append(b)

    return {
        "books": filtered,
        "all_books_count": len(shelf_books),
        "summary": {
            "total_books": len(shelf_books),
            "total_editions": tot_editions,
            "ready_editions": tot_ready,
            "review_editions": tot_review,
            "source_files": tree["summary"]["source_files"],
            "converted_files": tree["summary"]["converted_files"],
            "proofread_files": tree["summary"]["proofread_files"],
        },
        "has_active_filters": bool(q_low or (st_f and st_f != "all") or fb_low),
    }


def resolve_fresh_download_artifact(
    fpath: Path,
    dl_fmt: str = "original",
    *,
    ctx: Optional[TenantJobContext] = None,
    storage_manager: Optional[StorageManager] = None,
    spaces_client: Any = None,
    book_slug: str = "",
) -> Dict[str, Any]:
    """
    Deterministic, on-demand download artifact resolver used across Book Library,
    My History, and Step 4 Final Outcome Hub.

    Order:
      1. Local disk original (or fresh `.prepared_exports/<stem>.<fmt>` cache).
      2. On-demand conversion via `convert_saved_book_file(...)` + atomic cache write.
      3. DigitalOcean Spaces fallback (`download_bytes`) if local file was pruned.
      4. Explicit structured error `{ok: False, error_message: ...}` (never silent).
    """
    p = Path(fpath)
    fmt = (dl_fmt or "original").strip().lower()

    if p.is_file():
        if fmt == "original":
            try:
                return {
                    "ok": True,
                    "bytes": p.read_bytes(),
                    "filename": p.name,
                    "mime": _mime_for_path(p),
                    "source": "local_disk",
                }
            except Exception as exc:
                return {"ok": False, "error_message": f"Could not read local file `{p.name}`: {exc}"}

        prep_dir = p.parent / ".prepared_exports"
        prep_file = prep_dir / f"{p.stem}.{fmt}"
        try:
            if prep_file.is_file() and prep_file.stat().st_mtime >= p.stat().st_mtime:
                return {
                    "ok": True,
                    "bytes": prep_file.read_bytes(),
                    "filename": prep_file.name,
                    "mime": _mime_for_path(prep_file),
                    "source": "prepared_cache",
                }
        except Exception as _cache_read_exc:
            logger.warning("Prepared export cache read skipped for %s: %s", prep_file, _cache_read_exc)

        export_key = f"{p.resolve()}|{fmt}"
        with _get_export_lock(export_key):
            # Double-check after acquiring single-flight lock so concurrent requests never duplicate conversion
            try:
                if prep_file.is_file() and prep_file.stat().st_mtime >= p.stat().st_mtime:
                    return {
                        "ok": True,
                        "bytes": prep_file.read_bytes(),
                        "filename": prep_file.name,
                        "mime": _mime_for_path(prep_file),
                        "source": "prepared_cache",
                    }
            except Exception as _cache_recheck_exc:
                logger.warning("Prepared export cache recheck skipped for %s: %s", prep_file, _cache_recheck_exc)

            with _EXPORT_CONVERT_SEM:
                try:
                    conv = convert_saved_book_file(p, fmt, ctx=ctx, storage_manager=storage_manager)
                    dl_bytes = conv["bytes"]
                    dl_name = conv["filename"]
                    dl_mime = conv["mime"]
                    try:
                        prep_dir.mkdir(parents=True, exist_ok=True)
                        atomic_write_bytes(prep_file, dl_bytes)
                    except Exception as _cache_write_exc:
                        logger.warning("Prepared export cache write skipped for %s: %s", prep_file, _cache_write_exc)
                    return {
                        "ok": True,
                        "bytes": dl_bytes,
                        "filename": dl_name,
                        "mime": dl_mime,
                        "source": "converted_on_demand",
                    }
                except Exception as exc:
                    return {"ok": False, "error_message": f"Could not convert `{p.name}` to {fmt.upper()}: {exc}"}

    # Local disk missing — try DigitalOcean Spaces fallback on demand
    if spaces_client is not None and ctx is not None:
        slug = book_slug or p.parent.name
        candidate_keys = [
            f"{ctx.tenant_id}/books/{slug}/{p.name}",
            f"{ctx.tenant_id}/books/{p.parent.name}/{p.name}",
        ]
        for key in dict.fromkeys(candidate_keys):
            try:
                data = spaces_client.download_bytes(key)
                if data:
                    return {
                        "ok": True,
                        "bytes": data,
                        "filename": p.name,
                        "mime": _mime_for_path(p),
                        "source": "digitalocean_spaces",
                    }
            except Exception as _sp_exc:
                from services.runtime_incident_store import record_runtime_incident
                record_runtime_incident("services.library_history_orchestrator", "spaces_download_bytes", _sp_exc, context=key, severity="warning")
                continue

    return {
        "ok": False,
        "error_message": f"File `{p.name}` is not present on local disk or cloud storage. Re-export from Page Editing Studio or restore from Trash.",
    }


def start_or_poll_prepared_export(
    fpath: Path,
    dl_fmt: str,
    *,
    ctx: Optional[TenantJobContext] = None,
    storage_manager: Optional[StorageManager] = None,
    trigger: bool = False,
) -> Dict[str, Any]:
    """
    Non-blocking single-flight background launcher & status poller for Book Library
    cross-format exports (`.prepared_exports/<stem>.<fmt>`).
    100% pure-Python — zero Streamlit imports.
    """
    p = Path(fpath)
    fmt = (dl_fmt or "original").strip().lower()
    if fmt == "original":
        return {"state": "ready", "path": str(p), "filename": p.name}

    prep_dir = p.parent / ".prepared_exports"
    prep_file = prep_dir / f"{p.stem}.{fmt}"
    try:
        resolved_key = str(p.resolve())
    except OSError:
        resolved_key = str(p)
    job_key = f"{resolved_key}|{fmt}"

    try:
        if p.is_file() and prep_file.is_file() and prep_file.stat().st_mtime >= p.stat().st_mtime:
            with _EXPORT_JOBS_LOCK:
                _EXPORT_JOBS.pop(job_key, None)
            return {"state": "ready", "path": str(prep_file), "filename": prep_file.name}
    except OSError as _stat_exc:
        logger.warning("Prepared export status check failed for %s: %s", prep_file, _stat_exc)

    with _EXPORT_JOBS_LOCK:
        entry = _EXPORT_JOBS.get(job_key)
        if entry and entry.get("state") == "running":
            return {
                "state": "running",
                "elapsed_s": round(max(0.0, time.monotonic() - float(entry.get("started_at") or time.monotonic())), 1),
            }
        if entry and entry.get("state") == "error" and not trigger:
            return {
                "state": "error",
                "error_message": str(entry.get("error_message") or "Export failed."),
            }
        if not trigger:
            return {"state": "idle"}

        _EXPORT_JOBS[job_key] = {
            "state": "running",
            "started_at": time.monotonic(),
            "error_message": "",
        }

    def _worker() -> None:
        try:
            res = resolve_fresh_download_artifact(
                p,
                fmt,
                ctx=ctx,
                storage_manager=storage_manager,
            )
            with _EXPORT_JOBS_LOCK:
                if res.get("ok"):
                    _EXPORT_JOBS[job_key] = {
                        "state": "ready",
                        "path": str(prep_file),
                        "filename": str(res.get("filename") or prep_file.name),
                        "error_message": "",
                    }
                else:
                    _EXPORT_JOBS[job_key] = {
                        "state": "error",
                        "error_message": str(res.get("error_message") or "Export failed."),
                    }
        except Exception as _wrk_exc:
            logger.warning("Background prepared export failed for %s: %s", job_key, _wrk_exc)
            with _EXPORT_JOBS_LOCK:
                _EXPORT_JOBS[job_key] = {
                    "state": "error",
                    "error_message": f"Export failed: {_wrk_exc}",
                }

    t = threading.Thread(target=_worker, name=f"prep-export-{fmt}", daemon=True)
    t.start()
    return {"state": "running", "elapsed_s": 0.0}


def resolve_job_download_bytes(
    job_record: Dict[str, Any],
    *,
    processed_bundle: Optional[Dict[str, Any]] = None,
    ctx: Optional[TenantJobContext] = None,
    storage_manager: Optional[StorageManager] = None,
    spaces_client: Any = None,
    selected_lang: str = "",
) -> Dict[str, Any]:
    """
    Resolves fresh `exact_bytes` (preserving exact input format like `.jpg`, `.png`, `.pptx`,
    `.xlsx`, `.epub`, `.docx`, `.pdf`), `pdf_bytes`, `docx_bytes`, and `original_image_bytes`
    for Step 4 Final Outcome Hub (`render_guided_outcome_workspace`).
    """
    pdf_bytes: Optional[bytes] = None
    docx_bytes: Optional[bytes] = None
    exact_bytes: Optional[bytes] = None
    exact_filename: str = ""
    exact_ext: str = ""
    exact_mime: str = ""
    original_image_bytes: Optional[bytes] = None

    _EXT_MIMES = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".pdf": "application/pdf",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ".html": "text/html",
        ".epub": "application/epub+zip",
    }

    _oa_dict = job_record.get("outcome_artifacts") if isinstance(job_record.get("outcome_artifacts"), dict) else {}
    _ck_dict = job_record.get("checkpoint_data") if isinstance(job_record.get("checkpoint_data"), dict) else {}
    _rel_map = _ck_dict.get("released_languages") if isinstance(_ck_dict.get("released_languages"), dict) else {}
    _ck_langs = [str(x).strip().lower() for x in (_ck_dict.get("target_langs") or []) if str(x).strip()]
    for _rk in _rel_map.keys():
        _rk_s = str(_rk).strip().lower()
        if _rk_s and _rk_s not in _ck_langs:
            _ck_langs.append(_rk_s)
    _req_lang = str(selected_lang or "").strip().lower()
    _eff_lang = _req_lang or str(job_record.get("target_lang") or (_ck_langs[0] if _ck_langs else "")).strip().lower()

    _rel_lang_path = ""
    if _rel_map:
        _rel_item = _rel_map.get(_eff_lang) if _eff_lang else None
        if _rel_item is None and not _req_lang:
            _rel_item = next(iter(_rel_map.values()), None)
        if isinstance(_rel_item, dict):
            _rel_lang_path = str(_rel_item.get("path") or "").strip()

    # If a specific language was requested on a multi-language job, resolve from released_languages
    # or `books/<book_context>/<selected_lang>/` first so Hindi final_output_path never masks Telugu!
    _disk_lang_path = ""
    if _eff_lang and ctx is not None and storage_manager is not None and not _rel_lang_path:
        try:
            from services.storage_manager import resolve_within, sanitize_stem
            _bctx_raw = str(_ck_dict.get("book_context") or Path(str(job_record.get("original_filename") or "book")).stem)
            _lg_dir = resolve_within(storage_manager.get_tenant_root(ctx), "books", sanitize_stem(_bctx_raw), _eff_lang)
            if _lg_dir.is_dir():
                _cands_lg = sorted(
                    (
                        p for p in _lg_dir.iterdir()
                        if p.is_file() and p.suffix.lower() in (".pdf", ".docx", ".epub", ".pptx", ".html")
                    ),
                    key=lambda p: (0 if p.suffix.lower() == ".pdf" else 1, -p.stat().st_mtime),
                )
                if _cands_lg:
                    _disk_lang_path = str(_cands_lg[0])
        except Exception:
            _disk_lang_path = ""

    if _req_lang and (_rel_lang_path or _disk_lang_path):
        final_p_str = _rel_lang_path or _disk_lang_path
    else:
        final_p_str = (
            str(job_record.get("final_output_path") or "").strip()
            or str(_oa_dict.get("final_output_path") or "").strip()
            or str(job_record.get("output_artifact_path") or "").strip()
            or str(_ck_dict.get("final_output_path") or "").strip()
            or _rel_lang_path
            or _disk_lang_path
        )
    if final_p_str:
        fp = Path(final_p_str)
        ext = fp.suffix.lower()
        r_orig = resolve_fresh_download_artifact(
            fp, "original", ctx=ctx, storage_manager=storage_manager, spaces_client=spaces_client
        )
        if r_orig.get("ok") and r_orig.get("bytes"):
            exact_bytes = r_orig["bytes"]
            exact_filename = fp.name
            exact_ext = ext
            exact_mime = _EXT_MIMES.get(ext, "application/octet-stream")
            if ext == ".pdf":
                pdf_bytes = exact_bytes
            elif ext == ".docx":
                docx_bytes = exact_bytes
        # Never trigger synchronous PDF<->DOCX conversion on page reruns:
        # read a fresh cached `.prepared_exports/<stem>.<fmt>` only if already built.
        if (pdf_bytes is None or docx_bytes is None) and ext not in (".jpg", ".jpeg", ".png"):
            prep_dir = fp.parent / ".prepared_exports"
            try:
                src_mtime = fp.stat().st_mtime if fp.is_file() else None
            except OSError:
                src_mtime = None
            if src_mtime is not None:
                if pdf_bytes is None:
                    prep_pdf = prep_dir / f"{fp.stem}.pdf"
                    try:
                        if prep_pdf.is_file() and prep_pdf.stat().st_mtime >= src_mtime:
                            pdf_bytes = prep_pdf.read_bytes()
                    except OSError as _pp_exc:
                        logger.warning("Prepared PDF cache read skipped for %s: %s", prep_pdf, _pp_exc)
                if docx_bytes is None:
                    prep_docx = prep_dir / f"{fp.stem}.docx"
                    try:
                        if prep_docx.is_file() and prep_docx.stat().st_mtime >= src_mtime:
                            docx_bytes = prep_docx.read_bytes()
                    except OSError as _pd_exc:
                        logger.warning("Prepared DOCX cache read skipped for %s: %s", prep_docx, _pd_exc)

    # Resolve original uploaded photo bytes for Side-by-Side Before/After preview
    in_p_str = str(job_record.get("input_payload_path") or "").strip()
    job_orig_ext = Path(str(job_record.get("original_filename") or "")).suffix.lower()
    if in_p_str and job_orig_ext in (".jpg", ".jpeg", ".png"):
        try:
            inp = Path(in_p_str)
            if inp.is_file():
                original_image_bytes = inp.read_bytes()
        except Exception:
            original_image_bytes = None

    # Safe fallback to volatile processed_bundle ONLY if filename matches this job
    if isinstance(processed_bundle, dict):
        pb_fn = str(processed_bundle.get("original_filename") or "").strip().lower()
        job_fn = str(job_record.get("original_filename") or "").strip().lower()
        if not pb_fn or not job_fn or pb_fn == job_fn:
            ec = processed_bundle.get("exact_copy_artifact") or processed_bundle.get("exact_copy")
            if isinstance(ec, dict) and ec.get("bytes"):
                ec_ext = str(ec.get("format_ext") or "").lower()
                if exact_bytes is None:
                    exact_bytes = ec["bytes"]
                    exact_filename = str(ec.get("filename") or f"{Path(job_fn or 'output').stem}{ec_ext}")
                    exact_ext = ec_ext
                    exact_mime = str(ec.get("mime") or _EXT_MIMES.get(ec_ext, "application/octet-stream"))
                if ec_ext == ".pdf" and pdf_bytes is None:
                    pdf_bytes = ec["bytes"]
                elif ec_ext == ".docx" and docx_bytes is None:
                    docx_bytes = ec["bytes"]

    # If the exact output IS a photo (.jpg/.png), also synthesize a photo-embedded PDF (never text-only!)
    if exact_bytes and exact_ext in (".jpg", ".jpeg", ".png") and pdf_bytes is None:
        try:
            import pymupdf
            with pymupdf.open(stream=exact_bytes, filetype="jpeg" if exact_ext in (".jpg", ".jpeg") else "png") as im_doc:
                pdf_bytes = im_doc.convert_to_pdf()
        except Exception:
            pass

    return {
        "pdf_bytes": pdf_bytes,
        "docx_bytes": docx_bytes,
        "exact_bytes": exact_bytes,
        "exact_filename": exact_filename,
        "exact_ext": exact_ext,
        "exact_mime": exact_mime,
        "original_image_bytes": original_image_bytes,
    }


def delete_book_artifact_atomically(
    fpath: Path,
    *,
    ctx: TenantJobContext,
    storage_manager: StorageManager,
    session_state: Optional[MutableMapping[str, Any]] = None,
    lineage_store: Any = None,
    soft_delete_fn: Callable[..., Any] = soft_delete_book_file,
) -> Dict[str, Any]:
    """
    Atomically moves a book artifact to 7-day recoverable Trash, purges stale
    `.prepared_exports/<stem>.*` cache files, clears stale preview/download tokens
    in `session_state`, syncs `BookLineageStore`, and increments `library_history_revision`.
    """
    p = Path(fpath)
    p_str = str(p)
    result = soft_delete_fn(p, ctx=ctx, storage_manager=storage_manager)

    # 1. Purge matching .prepared_exports cache files
    purged_cache = 0
    prep_dir = p.parent / ".prepared_exports"
    if prep_dir.is_dir():
        for cached in prep_dir.glob(f"{p.stem}.*"):
            try:
                cached.unlink()
                purged_cache += 1
            except Exception:
                pass

    # 2. Clear stale preview/download/confirm tokens in session_state & bump revision
    if session_state is not None:
        prev_tok = str(session_state.get("active_book_preview_token") or "")
        if prev_tok.startswith(f"{p_str}|"):
            session_state.pop("active_book_preview_token", None)
            session_state.pop("active_book_preview_override", None)
        prep_tok = str(session_state.get("prepared_book_dl_token") or "")
        if prep_tok.startswith(f"{p_str}|"):
            session_state.pop("prepared_book_dl_token", None)
        session_state.pop("_pending_delete_book_path", None)
        session_state["library_history_revision"] = int(session_state.get("library_history_revision") or 0) + 1

    # 3. Sync BookLineageStore so deleted translations never reappear as phantoms
    lineage_synced = 0
    if lineage_store is not None and hasattr(lineage_store, "mark_translation_deleted"):
        try:
            lineage_synced = int(lineage_store.mark_translation_deleted(ctx.tenant_id, p_str) or 0)
        except Exception:
            lineage_synced = 0

    return {
        "ok": True,
        "trash_result": result,
        "purged_cache_count": purged_cache,
        "lineage_synced_count": lineage_synced,
    }
