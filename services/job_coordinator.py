"""
services/job_coordinator.py
---------------------------
Phase 9: Single-Active-Job Admission Lock, Refresh-Safe Live State & Chunked Multi-Thread Page Merge.

1. Admission Control (`JobCoordinator`):
   - Enforces `LOCALAI_MAX_CONCURRENT_JOBS` (default 1) atomically so a second user or duplicate
     tab cannot OOM-crash the server while a conversion job is already active.
   - Privacy-safe: when User B is blocked by User A's active job, User B ONLY receives a generic
     busy status — never User A's username, tenant_id, filename, or page content.
   - Survives browser refreshes (`F5`) via process-wide singleton + SQLite `auth_db.update_job_progress`.
   - Supports tenant-verified cooperative cancellation (`request_cancel(job_id, tenant_id)`).
   - Always releases the admission slot in `finally:`.

2. Chunked Multi-Thread Page Processing (`run_chunked_processing_stages`):
   - Splits pages `1..N` into contiguous page chunks (e.g., 5 / 10 / 20 pages/chunk) across
     `2..4` worker threads for parallel OCR, grammar correction, and page alignment while
     serializing local IndicTrans2 inference through `indictrans2_inference_slot()`.
   - Strictly verifies every page `1..N` is present (zero missing, zero duplicates) and merges
     into ONE unified `processed_bundle` for single-file PDF/TXT export.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import copy
import hashlib
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pymupdf

from config.languages import SUPPORTED_LANGUAGES
from ocr.ocr_pipeline import process_single_page
from services.book_enhance_worker import run_book_enhancement_job
from services.keychain_manager import request_credentials_scope
from services.proofreading_suggester import generate_offline_suggestions
from services.storage_manager import StorageManager, atomic_write_bytes, sanitize_stem
from services.tenant_context import TenantJobContext, tenant_job_scope
from services.thread_manager import (
    ThreadMonitorRegistry,
    get_default_thread_registry,
    indictrans2_inference_slot,
    sanitize_error_message,
)
from translation.domain_profiles import DEFAULT_DOMAIN_PROFILE
from translation.translation_pipeline import run_translation_job


class JobBusyError(RuntimeError):
    """Raised when the server's concurrent job admission limit is already reached."""


class JobCancelledError(RuntimeError):
    """Raised when the job owner requests cooperative cancellation."""


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_max_concurrent_jobs() -> int:
    raw = os.environ.get("LOCALAI_MAX_CONCURRENT_JOBS", "1").strip()
    try:
        val = int(raw)
    except ValueError:
        val = 1
    return max(1, min(8, val))


def build_page_chunks(total_pages: int, chunk_size: int = 10) -> List[List[int]]:
    """Splits 1-based page numbers `1..total_pages` into contiguous chunks."""
    n = max(0, int(total_pages))
    size = max(1, min(50, int(chunk_size)))
    return [list(range(start, min(start + size, n + 1))) for start in range(1, n + 1, size)]


class JobCoordinator:
    """
    Process-wide thread-safe admission lock and refresh-safe live job state registry.
    """

    def __init__(self, max_history: int = 100) -> None:
        self._lock = threading.RLock()
        self._max_history = max(20, int(max_history))
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._order: List[str] = []

    def _active_job_ids_locked(self) -> List[str]:
        return [jid for jid in self._order if self._jobs.get(jid, {}).get("status") == "running"]

    def _prune_locked(self) -> None:
        if len(self._order) <= self._max_history:
            return
        excess = len(self._order) - self._max_history
        removed = 0
        keep: List[str] = []
        for jid in self._order:
            rec = self._jobs.get(jid)
            if removed < excess and rec and rec["status"] != "running":
                self._jobs.pop(jid, None)
                removed += 1
            else:
                keep.append(jid)
        self._order = keep

    def try_acquire_job_slot(
        self,
        *,
        tenant_id: str,
        user_id: str,
        job_id: str,
        original_filename: str,
        total_pages: int = 0,
        max_concurrent: Optional[int] = None,
        source_lang: str = "eng",
        target_lang: str = "hin",
        book_context: str = "my_book",
        chunk_specs: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Atomically acquires a server job slot if active running jobs < `max_concurrent`.
        Raises `JobBusyError` without revealing any other user's details if busy.
        """
        limit = max(1, int(max_concurrent if max_concurrent is not None else get_max_concurrent_jobs()))
        clean_tenant = str(tenant_id or "").strip()
        clean_job = str(job_id or "").strip()
        if not clean_tenant or not clean_job:
            raise ValueError("tenant_id and job_id are required to acquire a job slot.")

        with self._lock:
            active_ids = self._active_job_ids_locked()
            if len(active_ids) >= limit:
                raise JobBusyError(
                    "A conversion job is already running on this server. Please wait until it completes."
                )

            now_iso = _iso_now()
            rec: Dict[str, Any] = {
                "job_id": clean_job,
                "tenant_id": clean_tenant,
                "user_id": str(user_id or ""),
                "original_filename": str(original_filename or "document.pdf"),
                "source_lang": source_lang,
                "target_lang": target_lang,
                "book_context": book_context,
                "status": "running",
                "stage_num": 1,
                "stage_message": "Starting conversion job...",
                "completed_pages": 0,
                "total_pages": int(total_pages),
                "progress_pct": 0,
                "eta_seconds": None,
                "started_at": now_iso,
                "updated_at": now_iso,
                "finished_at": None,
                "elapsed_seconds": 0.0,
                "cancel_requested": False,
                "completed_page_previews": {},
                "chunk_statuses": copy.deepcopy(chunk_specs or []),
                "result_bundle": None,
                "error_message": None,
                "_started_mono": time.monotonic(),
                "_cancel_event": threading.Event(),
            }
            self._jobs[clean_job] = rec
            if clean_job not in self._order:
                self._order.append(clean_job)
            self._prune_locked()
            return self._public_copy(rec)

    def update_progress(
        self,
        job_id: str,
        tenant_id: str,
        *,
        stage_num: int,
        stage_message: str,
        completed_pages: int,
        total_pages: Optional[int] = None,
        progress_pct: int,
        page_preview: Optional[Dict[str, Any]] = None,
        chunk_index: Optional[int] = None,
        chunk_status: Optional[str] = None,
        auth_db: Optional[Any] = None,
    ) -> None:
        pct = max(0, min(100, int(progress_pct)))
        now_iso = _iso_now()
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None or rec["tenant_id"] != tenant_id:
                return
            elapsed = max(0.0, time.monotonic() - rec["_started_mono"])
            rec["stage_num"] = int(stage_num)
            rec["stage_message"] = str(stage_message or "")[:240]
            rec["completed_pages"] = int(completed_pages)
            if total_pages is not None and int(total_pages) > 0:
                rec["total_pages"] = int(total_pages)
            rec["progress_pct"] = pct
            rec["updated_at"] = now_iso
            rec["elapsed_seconds"] = round(elapsed, 2)
            if 2 < pct < 100:
                frac = pct / 100.0
                rec["eta_seconds"] = round(max(0.0, elapsed * (1.0 - frac) / frac), 1)
            elif pct >= 100:
                rec["eta_seconds"] = 0.0

            if page_preview and page_preview.get("page_number") is not None:
                pn = int(page_preview["page_number"])
                rec["completed_page_previews"][pn] = {
                    "page_number": pn,
                    "original_text": str(page_preview.get("original_text", ""))[:800],
                    "translated_text": str(page_preview.get("translated_text", ""))[:800],
                }

            if chunk_index is not None and chunk_status is not None:
                for ch in rec["chunk_statuses"]:
                    if ch.get("chunk_index") == int(chunk_index):
                        ch["status"] = str(chunk_status)
                        break

        if auth_db is not None:
            try:
                auth_db.update_job_progress(
                    job_id,
                    tenant_id,
                    stage_num=int(stage_num),
                    stage_message=str(stage_message or "")[:240],
                    completed_pages=int(completed_pages),
                    total_pages=total_pages,
                    progress_pct=pct,
                )
            except Exception:
                pass

    def request_cancel(self, job_id: str, tenant_id: str) -> bool:
        """Requests cooperative cancellation strictly if `tenant_id` owns `job_id`."""
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return False
            if rec["tenant_id"] != tenant_id:
                raise PermissionError("Cannot cancel a job owned by another tenant.")
            rec["cancel_requested"] = True
            rec["_cancel_event"].set()
            rec["stage_message"] = "Cancellation requested — stopping safely..."
            rec["updated_at"] = _iso_now()
            return True

    def get_cancel_event(self, job_id: str) -> Optional[threading.Event]:
        with self._lock:
            rec = self._jobs.get(job_id)
            return rec["_cancel_event"] if rec is not None else None

    def is_cancelled(self, job_id: str) -> bool:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return False
            return bool(rec["_cancel_event"].is_set())

    def release_job_slot(
        self,
        job_id: str,
        tenant_id: str,
        *,
        status: str = "completed",
        result_bundle: Optional[Dict[str, Any]] = None,
        error_message: Optional[str] = None,
        auth_db: Optional[Any] = None,
    ) -> None:
        """Releases the job slot in `finally:` on completion, cancellation, or error."""
        final_status = status if status in ("completed", "cancelled", "failed") else "failed"
        safe_err = sanitize_error_message(error_message) if error_message else None
        now_iso = _iso_now()
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None or rec["tenant_id"] != tenant_id:
                return
            rec["status"] = final_status
            rec["finished_at"] = now_iso
            rec["updated_at"] = now_iso
            rec["elapsed_seconds"] = round(max(0.0, time.monotonic() - rec["_started_mono"]), 2)
            if final_status == "completed":
                rec["progress_pct"] = 100
                rec["eta_seconds"] = 0.0
                rec["stage_message"] = "Completed!"
                rec["result_bundle"] = result_bundle
            elif final_status == "cancelled":
                rec["eta_seconds"] = None
                rec["stage_message"] = "Cancelled by user."
                rec["error_message"] = "Cancelled by user."
            else:
                rec["eta_seconds"] = None
                rec["stage_message"] = f"Failed: {safe_err or 'Unknown error'}"
                rec["error_message"] = safe_err or "Unknown error"

        if auth_db is not None and final_status in ("cancelled", "failed"):
            try:
                auth_db.fail_job(
                    job_id=job_id,
                    tenant_id=tenant_id,
                    error_message=safe_err or ("Cancelled by user." if final_status == "cancelled" else "Job failed."),
                )
            except Exception:
                pass

    def _public_copy(self, rec: Dict[str, Any]) -> Dict[str, Any]:
        out = {k: v for k, v in rec.items() if not k.startswith("_")}
        if rec["status"] == "running":
            out["elapsed_seconds"] = round(max(0.0, time.monotonic() - rec["_started_mono"]), 2)
        out["completed_page_previews"] = copy.deepcopy(rec["completed_page_previews"])
        out["chunk_statuses"] = copy.deepcopy(rec["chunk_statuses"])
        return out

    def get_active_job_for_tenant(self, tenant_id: str) -> Optional[Dict[str, Any]]:
        """Returns the live running job owned by `tenant_id`, or None."""
        clean_tenant = str(tenant_id or "").strip()
        if not clean_tenant:
            return None
        with self._lock:
            for jid in reversed(self._order):
                rec = self._jobs.get(jid)
                if rec and rec["tenant_id"] == clean_tenant and rec["status"] == "running":
                    return self._public_copy(rec)
            return None

    def get_recent_job_for_tenant(
        self,
        tenant_id: str,
        job_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Returns a specific or most-recent job owned by `tenant_id` (any status)."""
        clean_tenant = str(tenant_id or "").strip()
        if not clean_tenant:
            return None
        with self._lock:
            if job_id:
                rec = self._jobs.get(job_id)
                if rec and rec["tenant_id"] == clean_tenant:
                    return self._public_copy(rec)
                return None
            for jid in reversed(self._order):
                rec = self._jobs.get(jid)
                if rec and rec["tenant_id"] == clean_tenant:
                    return self._public_copy(rec)
            return None

    def get_server_admission_status(
        self,
        tenant_id: str,
        *,
        max_concurrent: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Privacy-safe server admission check:
        - Returns the caller's own active job (if any).
        - If blocked by another tenant's active job, returns ONLY a generic busy message
          with ZERO disclosure of the other tenant's ID, username, filename, or content.
        """
        limit = max(1, int(max_concurrent if max_concurrent is not None else get_max_concurrent_jobs()))
        clean_tenant = str(tenant_id or "").strip()
        with self._lock:
            active_ids = self._active_job_ids_locked()
            active_count = len(active_ids)
            own_active: Optional[Dict[str, Any]] = None
            for jid in reversed(active_ids):
                rec = self._jobs[jid]
                if rec["tenant_id"] == clean_tenant:
                    own_active = self._public_copy(rec)
                    break

            can_submit = active_count < limit
            busy_by_other = (not can_submit) and (own_active is None)
            busy_msg = ""
            if busy_by_other:
                busy_msg = (
                    "Server is currently busy processing another conversion job. "
                    "New submissions are paused until it finishes."
                )
            elif not can_submit and own_active is not None:
                busy_msg = "Your conversion job is currently running. Wait for it to finish or cancel it first."

            return {
                "can_submit": can_submit,
                "busy_by_other": busy_by_other,
                "own_active_job": own_active,
                "active_count": active_count,
                "max_concurrent": limit,
                "busy_message": busy_msg,
            }


_DEFAULT_COORDINATOR = JobCoordinator()


def get_default_job_coordinator() -> JobCoordinator:
    """Returns the process-wide JobCoordinator singleton."""
    return _DEFAULT_COORDINATOR


# ------------------------------------------------------------------
# Chunked Multi-Thread Page Processing -> Unified Single Output
# ------------------------------------------------------------------

def run_chunked_processing_stages(
    *,
    file_bytes: bytes,
    original_filename: str,
    source_lang: str,
    target_lang: str,
    mode: str = "offline",
    domain_profile: str = DEFAULT_DOMAIN_PROFILE,
    book_context: str = "",
    chunk_size: int = 10,
    chunk_workers: int = 2,
    provider_name: str = "openai",
    model_name: str = "",
    api_key: str = "",
    redaction_enabled: bool = True,
    ctx: TenantJobContext,
    storage_manager: StorageManager,
    auth_db: Optional[Any] = None,
    translator: Optional[Any] = None,
    custom_provider: Optional[Any] = None,
    coordinator: Optional[JobCoordinator] = None,
    thread_registry: Optional[ThreadMonitorRegistry] = None,
    max_concurrent: Optional[int] = None,
    ocr_dpi: int = 150,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """
    Splits a PDF into contiguous page chunks (`chunk_size` pages/chunk), processes chunks
    concurrently across `chunk_workers` threads (parallel OCR, grammar, alignment; serialized
    local IndicTrans2 via `indictrans2_inference_slot`), verifies all pages `1..N` are present,
    and merges them into ONE unified `processed_bundle` for single-file PDF/TXT export.
    """
    norm_mode = (mode or "offline").strip().lower()
    if norm_mode not in ("offline", "online"):
        raise ValueError("Mode must be 'offline' or 'online'.")
    if norm_mode == "online" and custom_provider is None and not (api_key or "").strip():
        raise ValueError("An API key is required for Online mode.")
    if source_lang not in SUPPORTED_LANGUAGES or target_lang not in SUPPORTED_LANGUAGES:
        raise ValueError("Unsupported source or target language.")

    coord = coordinator if coordinator is not None else get_default_job_coordinator()
    reg = thread_registry if thread_registry is not None else get_default_thread_registry()

    doc_stem = sanitize_stem(Path(original_filename or "document.pdf").stem)
    clean_book_ctx = sanitize_stem(book_context or doc_stem)
    job_id = ctx.job_id or f"chk_{hashlib.sha256(file_bytes[:64]).hexdigest()[:12]}"

    # Inspect total pages before acquiring slot
    with tenant_job_scope(ctx):
        input_pdf_path = storage_manager.allocate_upload_path(f"{doc_stem}.pdf", context=ctx)
        atomic_write_bytes(input_pdf_path, file_bytes)
        src_doc = pymupdf.open(str(input_pdf_path))
        try:
            total_pages = len(src_doc)
            page_dims: Dict[int, Tuple[float, float]] = {}
            for i in range(total_pages):
                r = src_doc[i].rect
                page_dims[i + 1] = (round(float(r.width), 1), round(float(r.height), 1))
        finally:
            src_doc.close()

    if total_pages <= 0:
        raise ValueError("Uploaded PDF has no pages.")

    chunks = build_page_chunks(total_pages, chunk_size=chunk_size)
    workers = max(1, min(4, int(chunk_workers), len(chunks)))
    chunk_specs = [
        {
            "chunk_index": idx + 1,
            "start_page": ch[0],
            "end_page": ch[-1],
            "page_count": len(ch),
            "status": "pending",
        }
        for idx, ch in enumerate(chunks)
    ]

    # Acquire global admission lock (raises JobBusyError if server is busy)
    coord.try_acquire_job_slot(
        tenant_id=ctx.tenant_id,
        user_id=ctx.user_id,
        job_id=job_id,
        original_filename=original_filename,
        total_pages=total_pages,
        max_concurrent=max_concurrent,
        source_lang=source_lang,
        target_lang=target_lang,
        book_context=clean_book_ctx,
        chunk_specs=chunk_specs,
    )

    rec_id = reg.register_thread(
        job_id=job_id,
        tenant_id=ctx.tenant_id,
        user_id=ctx.user_id,
        task_type=f"chunked_pipeline ({len(chunks)} chunks / {workers} workers)",
        stage=f"Starting {len(chunks)} parallel chunks",
        status="running",
        cancel_event=coord.get_cancel_event(job_id),
    )

    job_recorded = False
    document_id: Optional[str] = None
    if auth_db is not None:
        doc_sha = hashlib.sha256(file_bytes).hexdigest()
        document_id = auth_db.record_document(
            tenant_id=ctx.tenant_id,
            user_id=ctx.user_id,
            original_filename=original_filename,
            sha256=doc_sha,
            size_bytes=len(file_bytes),
            page_count=total_pages,
            storage_path=str(input_pdf_path),
        )
        auth_db.create_job(
            job_id=job_id,
            tenant_id=ctx.tenant_id,
            user_id=ctx.user_id,
            original_filename=original_filename,
            source_lang=source_lang,
            target_lang=target_lang,
            mode=norm_mode,
            domain_profile=domain_profile,
            document_id=document_id,
        )
        job_recorded = True

    def _is_cancelled() -> bool:
        return bool(coord.is_cancelled(job_id) or (cancel_check is not None and cancel_check()))

    progress_lock = threading.Lock()
    completed_pages_count = 0
    ocr_pages_total = 0
    direct_pages_total = 0
    creds = {(provider_name or "openai").strip().lower(): api_key.strip()} if (norm_mode == "online" and (api_key or "").strip()) else {}

    def _process_chunk(chunk_idx: int, page_nums: List[int]) -> List[Dict[str, Any]]:
        nonlocal completed_pages_count, ocr_pages_total, direct_pages_total
        if _is_cancelled():
            raise JobCancelledError("Cancelled by user.")

        coord.update_progress(
            job_id,
            ctx.tenant_id,
            stage_num=1,
            stage_message=f"Chunk {chunk_idx}/{len(chunks)} (p.{page_nums[0]}–{page_nums[-1]}): OCR & Extraction",
            completed_pages=completed_pages_count,
            total_pages=total_pages,
            progress_pct=max(5, int((completed_pages_count / max(1, total_pages)) * 90)),
            chunk_index=chunk_idx,
            chunk_status="running",
            auth_db=auth_db,
        )

        with tenant_job_scope(ctx):
            # Stage 1: OCR / Extraction for this chunk's exact pages (parallel across chunks)
            chunk_ocr_pages: List[Dict[str, Any]] = []
            c_ocr = 0
            c_direct = 0
            for pn in page_nums:
                if _is_cancelled():
                    raise JobCancelledError("Cancelled by user.")
                p_res = process_single_page(
                    pdf_path=str(input_pdf_path),
                    page_num=pn,
                    target_lang=source_lang,
                    dpi=ocr_dpi,
                    tenant_context=ctx,
                    storage_manager=storage_manager,
                )
                chunk_ocr_pages.append(p_res)
                if p_res.get("source") == "direct":
                    c_direct += 1
                else:
                    c_ocr += 1

            with progress_lock:
                ocr_pages_total += c_ocr
                direct_pages_total += c_direct

            # Stage 2: Local IndicTrans2 Translation (strictly serialized via INDICTRANS2_LOCK)
            with indictrans2_inference_slot(
                job_id=f"{job_id}_c{chunk_idx}",
                tenant_id=ctx.tenant_id,
                registry=reg,
                record_id=rec_id,
                stage_label=f"Chunk {chunk_idx}/{len(chunks)} (p.{page_nums[0]}–{page_nums[-1]}): Translating",
            ):
                if _is_cancelled():
                    raise JobCancelledError("Cancelled by user.")
                trans_res = run_translation_job(
                    pages=chunk_ocr_pages,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    translator=translator,
                    doc_id=f"{job_id}_c{chunk_idx}",
                    pdf_path=str(input_pdf_path),
                    domain_profile=domain_profile,
                    resume_from_recovery=False,
                    tenant_context=ctx,
                    storage_manager=storage_manager,
                    cancel_check=_is_cancelled,
                )
            translated_pages = trans_res.get("translated_pages", [])
            if _is_cancelled():
                raise JobCancelledError("Cancelled by user.")

            # Stage 3: Grammar Correction / Enhancement (parallel across chunks)
            if norm_mode == "online":
                clean_prov = (provider_name or "openai").strip().lower()
                with request_credentials_scope(creds):
                    enh_res = run_book_enhancement_job(
                        pages_data=translated_pages,
                        mode="online",
                        scope="all",
                        provider_name=clean_prov,
                        model_name=(model_name or "").strip(),
                        doc_stem=doc_stem,
                        source_lang=source_lang,
                        target_lang=target_lang,
                        redaction_enabled=bool(redaction_enabled),
                        allow_online_ai=True,
                        custom_provider=custom_provider,
                        tenant_context=ctx,
                        storage_manager=storage_manager,
                        cancel_check=_is_cancelled,
                    )
            else:
                enh_res = run_book_enhancement_job(
                    pages_data=translated_pages,
                    mode="offline",
                    scope="all",
                    strategy="rule_based",
                    doc_stem=doc_stem,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    allow_online_ai=False,
                    tenant_context=ctx,
                    storage_manager=storage_manager,
                    cancel_check=_is_cancelled,
                )

            enh_by_page = enh_res.get("pages", {})
            chunk_out: List[Dict[str, Any]] = []
            for tp in translated_pages:
                pn = int(tp["page_number"])
                ep = enh_by_page.get(pn) or {}
                final_txt = (
                    ep.get("enhanced_translation")
                    if ep.get("status") == "Done" and ep.get("enhanced_translation")
                    else tp.get("translated_text", "")
                )
                orig_txt = tp.get("original_text") or ep.get("source_text") or ""
                w_pt, h_pt = page_dims.get(pn, (595.0, 842.0))
                page_sugs = generate_offline_suggestions(pn, orig_txt, final_txt, target_lang=target_lang)
                chunk_out.append({
                    "page_number": pn,
                    "original_text": orig_txt,
                    "translated_text": final_txt,
                    "width_pt": w_pt,
                    "height_pt": h_pt,
                    "alignment": "right" if target_lang == "urd" else "left",
                    "font_family": "Noto Serif",
                    "font_size": 11.5,
                    "line_spacing": 1.5,
                    "paragraph_spacing": 6,
                    "margin_preset": "normal",
                    "aligned": True,
                    "_suggestions": page_sugs,
                })
                with progress_lock:
                    completed_pages_count += 1
                    cur_done = completed_pages_count
                coord.update_progress(
                    job_id,
                    ctx.tenant_id,
                    stage_num=4,
                    stage_message=f"Chunk {chunk_idx}/{len(chunks)} — page {pn} of {total_pages} aligned",
                    completed_pages=cur_done,
                    total_pages=total_pages,
                    progress_pct=min(98, int((cur_done / max(1, total_pages)) * 98)),
                    page_preview={"page_number": pn, "original_text": orig_txt, "translated_text": final_txt},
                    auth_db=auth_db,
                )

            coord.update_progress(
                job_id,
                ctx.tenant_id,
                stage_num=4,
                stage_message=f"Chunk {chunk_idx}/{len(chunks)} (p.{page_nums[0]}–{page_nums[-1]}) completed",
                completed_pages=completed_pages_count,
                total_pages=total_pages,
                progress_pct=min(99, int((completed_pages_count / max(1, total_pages)) * 99)),
                chunk_index=chunk_idx,
                chunk_status="done",
                auth_db=auth_db,
            )
            return chunk_out

    final_status = "failed"
    final_bundle: Optional[Dict[str, Any]] = None
    final_err: Optional[str] = None
    try:
        merged_by_page: Dict[int, Dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="chunk-worker") as pool:
            fut_map = {
                pool.submit(_process_chunk, idx + 1, ch): (idx + 1, ch)
                for idx, ch in enumerate(chunks)
            }
            for fut in as_completed(fut_map):
                c_idx, _ch = fut_map[fut]
                chunk_pages = fut.result()
                for p in chunk_pages:
                    pn = int(p["page_number"])
                    if pn in merged_by_page:
                        raise RuntimeError(f"Duplicate page {pn} detected during chunk merge.")
                    merged_by_page[pn] = p

        # Strict unified merge verification: exact 1..N with zero gaps
        expected_pages = list(range(1, total_pages + 1))
        actual_pages = sorted(merged_by_page.keys())
        if actual_pages != expected_pages:
            missing = sorted(set(expected_pages) - set(actual_pages))
            raise RuntimeError(f"Chunk merge verification failed; missing pages: {missing}")

        ordered_pages: List[Dict[str, Any]] = []
        export_pages_dict: Dict[str, Dict[str, Any]] = {}
        all_suggestions: List[Dict[str, Any]] = []
        for pn in expected_pages:
            p = merged_by_page[pn]
            all_suggestions.extend(p.pop("_suggestions", []))
            ordered_pages.append(p)
            export_pages_dict[str(pn)] = {
                "page_number": pn,
                "translated_text": p["translated_text"],
                "alignment": p["alignment"],
                "font_size": p["font_size"],
                "line_spacing": p["line_spacing"],
            }

        final_bundle = {
            "job_id": job_id,
            "tenant_id": ctx.tenant_id,
            "user_id": ctx.user_id,
            "document_id": document_id,
            "input_pdf_path": str(input_pdf_path),
            "original_filename": original_filename,
            "doc_stem": doc_stem,
            "book_context": clean_book_ctx,
            "source_lang": source_lang,
            "target_lang": target_lang,
            "mode": norm_mode,
            "page_count": total_pages,
            "ocr_pages": ocr_pages_total,
            "direct_pages": direct_pages_total,
            "export_pages_dict": export_pages_dict,
            "pages": ordered_pages,
            "suggestions": all_suggestions,
            "proofreading_complete": False,
            "chunk_summary": {
                "chunk_size": chunk_size,
                "chunk_workers": workers,
                "total_chunks": len(chunks),
            },
        }
        final_status = "completed"
        reg.complete_thread(rec_id, stage=f"Merged {total_pages} pages from {len(chunks)} chunks", auth_db=auth_db)
        return final_bundle
    except JobCancelledError as exc:
        final_status = "cancelled"
        final_err = str(exc)
        reg.mark_cancelled(rec_id, stage="Stopped by user", auth_db=auth_db)
        raise
    except Exception as exc:
        final_status = "failed"
        final_err = str(exc)
        reg.fail_thread(rec_id, exc, auth_db=auth_db)
        raise
    finally:
        coord.release_job_slot(
            job_id,
            ctx.tenant_id,
            status=final_status,
            result_bundle=final_bundle,
            error_message=final_err if (final_status != "completed") else None,
            auth_db=auth_db if job_recorded else None,
        )
