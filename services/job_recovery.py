"""
services/job_recovery.py
------------------------
Phase 12: Crash Recovery (Anti-Wedge Stale Job Reconciliation), Per-Page Partial-Failure
Isolation, Strict Atomic Writes (tmp -> flush -> fsync -> os.replace), and 7-Day
Recoverable Soft Delete (Trash) for tenant book files.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from services.storage_manager import PathTraversalError, StorageManager, resolve_within
from services.tenant_context import TenantJobContext, tenant_job_scope
from services.thread_manager import sanitize_error_message

logger = logging.getLogger(__name__)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso_now() -> str:
    return _utc_now().isoformat()


# ------------------------------------------------------------------
# 1. Startup Stale-Job Reconciliation (Anti-Wedge Lock)
# ------------------------------------------------------------------

def reconcile_stale_jobs(
    auth_db: Any,
    coordinator: Optional[Any] = None,
    *,
    stale_after_seconds: int = 60,
    reason: str = "Recovered after unexpected restart",
) -> List[Dict[str, Any]]:
    """
    Scans SQLite `jobs` for any `status = 'running'` row whose heartbeat is older than
    `stale_after_seconds` OR whose worker is no longer active in `coordinator`.
    Marks them `'interrupted'` and releases any wedged admission slot so the server
    never stays permanently locked after a crash/restart.
    """
    now_dt = _utc_now()
    cutoff_dt = now_dt - timedelta(seconds=max(1, int(stale_after_seconds)))
    reconciled: List[Dict[str, Any]] = []

    running_rows = auth_db.get_active_running_jobs()
    for row in running_rows:
        jid = row["id"]
        tid = row["tenant_id"]
        hb_str = row.get("heartbeat_at") or row.get("updated_at") or row.get("created_at") or ""
        is_stale = False
        try:
            hb_dt = datetime.fromisoformat(hb_str)
            if hb_dt.tzinfo is None:
                hb_dt = hb_dt.replace(tzinfo=timezone.utc)
            if hb_dt < cutoff_dt:
                is_stale = True
        except Exception:
            is_stale = True

        coord_alive = False
        if coordinator is not None:
            active_in_mem = coordinator.get_active_job_for_tenant(tid)
            if active_in_mem is not None and active_in_mem.get("job_id") == jid:
                coord_alive = True

        if is_stale or not coord_alive:
            auth_db.mark_job_interrupted(job_id=jid, tenant_id=tid, reason=reason)
            if coordinator is not None:
                try:
                    coordinator.release_job_slot(jid, tid, status="failed", error_message=reason)
                except Exception:
                    pass
            reconciled.append({"job_id": jid, "tenant_id": tid, "reason": reason})

    return reconciled


# ------------------------------------------------------------------
# 2. Per-Page Partial-Failure Isolation
# ------------------------------------------------------------------

def run_pages_with_partial_failure_isolation(
    pages: Sequence[Dict[str, Any]],
    process_page_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Runs `process_page_fn(page)` across every page in `pages` while isolating individual
    page failures so 1–2 corrupt/blurry pages NEVER abort or crash the entire book.
    """
    completed: List[Dict[str, Any]] = []
    failed: List[Dict[str, Any]] = []
    total = len(pages)

    for idx, page in enumerate(pages, start=1):
        pn = int(page.get("page_number", idx))
        try:
            res = process_page_fn(page)
            completed.append(res)
        except Exception as exc:
            safe_msg = sanitize_error_message(exc)
            failed.append({
                "page_number": pn,
                "error_type": type(exc).__name__,
                "error_message": safe_msg,
            })

    ok_cnt = len(completed)
    if failed:
        failed_nums = ", ".join(str(f["page_number"]) for f in failed)
        summary = f"{ok_cnt} of {total} pages completed — Pages {failed_nums} failed and can be retried."
    else:
        summary = f"All {ok_cnt} of {total} pages completed successfully."

    return {
        "total_pages": total,
        "completed_count": ok_cnt,
        "failed_count": len(failed),
        "completed_pages": completed,
        "failed_pages": failed,
        "partial_failure": bool(failed and completed),
        "summary": summary,
    }


# ------------------------------------------------------------------
# 3. Strict Atomic File Write (tmp -> flush + fsync -> os.replace)
# ------------------------------------------------------------------

def atomic_write_file_strict(
    dest_path: Union[str, Path],
    writer_fn: Callable[[Any], None],
) -> Path:
    """
    Writes to a sibling `.tmp` file via `writer_fn(file_obj)`, flushes and calls
    `os.fsync()`, and atomically replaces `dest_path` via `os.replace()`.
    If `writer_fn` raises mid-write, deletes the `.tmp` file and leaves any existing
    valid file at `dest_path` completely untouched.
    """
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with open(tmp, "wb") as f:
            writer_fn(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dest)
        return dest
    except BaseException:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


# ------------------------------------------------------------------
# 4. 7-Day Recoverable Soft Delete (Tenant-Scoped Trash)
# ------------------------------------------------------------------

TRASH_RETENTION_DAYS = 7


def soft_delete_book_file(
    file_path: Union[str, Path],
    *,
    ctx: TenantJobContext,
    storage_manager: StorageManager,
    retention_days: int = TRASH_RETENTION_DAYS,
) -> Dict[str, Any]:
    """
    Moves a tenant-verified file from `tenants/<tenant_id>/books/...` into
    `tenants/<tenant_id>/trash/<trash_id>/` with 7-day recovery metadata.
    """
    raw = str(file_path or "")
    if ".." in Path(raw).parts:
        raise PathTraversalError("Path traversal ('..') is forbidden.")

    with tenant_job_scope(ctx):
        verified = storage_manager.verify_path_ownership(raw, context=ctx, require_job=False)
        if not verified.is_file():
            raise FileNotFoundError(f"File not found: {verified.name}")

        tenant_root = storage_manager.get_tenant_root(ctx)
        books_root = resolve_within(tenant_root, "books")
        rel_inside_books = verified.relative_to(books_root).as_posix()

        trash_id = f"tr_{uuid.uuid4().hex[:12]}"
        trash_entry_dir = resolve_within(tenant_root, "trash", trash_id)
        trash_entry_dir.mkdir(parents=True, exist_ok=True)
        trashed_file = resolve_within(trash_entry_dir, verified.name)

        now_dt = _utc_now()
        exp_dt = now_dt + timedelta(days=max(1, int(retention_days)))
        meta = {
            "trash_id": trash_id,
            "tenant_id": ctx.tenant_id,
            "filename": verified.name,
            "original_rel_path": rel_inside_books,
            "size_bytes": verified.stat().st_size,
            "deleted_at": now_dt.isoformat(),
            "expires_at": exp_dt.isoformat(),
        }
        meta_path = resolve_within(trash_entry_dir, "metadata.json")
        shutil.move(str(verified), str(trashed_file))
        atomic_write_file_strict(meta_path, lambda f: f.write(json.dumps(meta, indent=2).encode("utf-8")))
        return meta


def list_trashed_book_files(
    ctx: TenantJobContext,
    storage_manager: StorageManager,
) -> List[Dict[str, Any]]:
    """Lists all recoverable soft-deleted book files strictly for `ctx.tenant_id`."""
    with tenant_job_scope(ctx):
        tenant_root = storage_manager.get_tenant_root(ctx)
        trash_root = resolve_within(tenant_root, "trash")
        if not trash_root.is_dir():
            return []
        items: List[Dict[str, Any]] = []
        for entry_dir in sorted(trash_root.iterdir(), reverse=True):
            if not entry_dir.is_dir():
                continue
            meta_file = entry_dir / "metadata.json"
            if not meta_file.is_file():
                continue
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                if meta.get("tenant_id") == ctx.tenant_id:
                    items.append(meta)
            except Exception:
                continue
        return items


def restore_trashed_book_file(
    trash_id: str,
    *,
    ctx: TenantJobContext,
    storage_manager: StorageManager,
) -> Path:
    """Restores a soft-deleted book file back into `tenants/<tenant_id>/books/...`."""
    if not trash_id or ".." in Path(trash_id).parts or "/" in trash_id:
        raise PathTraversalError("Invalid trash_id.")

    with tenant_job_scope(ctx):
        tenant_root = storage_manager.get_tenant_root(ctx)
        entry_dir = resolve_within(tenant_root, "trash", trash_id)
        meta_path = resolve_within(entry_dir, "metadata.json")
        if not meta_path.is_file():
            raise FileNotFoundError("Trashed item not found.")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("tenant_id") != ctx.tenant_id:
            raise PathTraversalError("Tenant ownership mismatch for trashed item.")

        trashed_file = resolve_within(entry_dir, meta["filename"])
        if not trashed_file.is_file():
            raise FileNotFoundError("Trashed file payload is missing.")

        dest_path = resolve_within(tenant_root, "books", meta["original_rel_path"])
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(trashed_file), str(dest_path))
        shutil.rmtree(entry_dir, ignore_errors=True)
        return dest_path


def permanently_delete_broken_job_and_artifacts(
    bundle: Dict[str, Any],
    *,
    tenant_id: str,
    user_id: str,
    durable_store: Optional[Any] = None,
    auth_db: Optional[Any] = None,
    lineage_store: Optional[Any] = None,
    bg_runner: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Atomically deletes a broken/empty translation job and its corrupted draft/output
    artifacts across DurableJobStore, AuthDatabase, BookLineageStore, and disk while
    STRICTLY PRESERVING the original Source Book PDF (`input_pdf_path` / `source_books/`).
    """
    job_id = str(bundle.get("job_id") or "").strip()
    source_pdf = str(bundle.get("input_pdf_path") or "").strip()
    source_resolved: Optional[Path] = None
    if source_pdf:
        try:
            source_resolved = Path(source_pdf).resolve()
        except Exception:
            source_resolved = None

    deleted_job = False
    if job_id:
        if bg_runner is not None:
            try:
                bg_runner.cancel_job(tenant_id, job_id, user_id=user_id)
            except Exception as exc:
                logger.warning("Could not cancel broken job %s: %s", job_id, exc)
        if durable_store is not None and hasattr(durable_store, "delete_job"):
            try:
                if durable_store.delete_job(job_id, user_id=user_id, tenant_id=tenant_id):
                    deleted_job = True
            except Exception as exc:
                logger.warning("DurableJobStore.delete_job failed for %s: %s", job_id, exc)
        if auth_db is not None and hasattr(auth_db, "delete_job_for_tenant"):
            try:
                if auth_db.delete_job_for_tenant(tenant_id, job_id):
                    deleted_job = True
            except Exception as exc:
                logger.warning("AuthDatabase.delete_job_for_tenant failed for %s: %s", job_id, exc)

    candidate_paths: List[str] = []
    for k in ("editable_draft_path", "source_file_path", "local_file_path"):
        v = str(bundle.get(k) or "").strip()
        if v:
            candidate_paths.append(v)
    art = bundle.get("exact_copy_artifact")
    if isinstance(art, dict) and str(art.get("path") or "").strip():
        candidate_paths.append(str(art["path"]).strip())

    deleted_files: List[str] = []
    seen_resolved: set[str] = set()
    for raw_p in candidate_paths:
        try:
            p_obj = Path(raw_p).resolve()
        except Exception:
            continue
        p_key = str(p_obj)
        if p_key in seen_resolved:
            continue
        seen_resolved.add(p_key)
        # NEVER delete the original Source Book PDF or anything inside source_books/ or uploads/
        if source_resolved is not None and p_obj == source_resolved:
            continue
        parts_lower = {part.lower() for part in p_obj.parts}
        if "source_books" in parts_lower or "uploads" in parts_lower:
            continue
        if p_obj.is_file():
            try:
                p_obj.unlink()
                deleted_files.append(p_key)
            except Exception as exc:
                logger.warning("Could not unlink broken artifact %s: %s", p_key, exc)
        if lineage_store is not None and hasattr(lineage_store, "mark_translation_deleted"):
            try:
                lineage_store.mark_translation_deleted(tenant_id, p_key)
            except Exception as exc:
                logger.warning("mark_translation_deleted failed for %s: %s", p_key, exc)

    if auth_db is not None and hasattr(auth_db, "clear_studio_draft"):
        doc_stem = str(bundle.get("doc_stem") or "").strip()
        tgt_lang = str(bundle.get("target_lang") or "").strip()
        if doc_stem and tgt_lang:
            try:
                auth_db.clear_studio_draft(tenant_id=tenant_id, doc_key=f"{doc_stem}_{tgt_lang}", page_number=None)
            except Exception as exc:
                logger.warning("clear_studio_draft failed for %s: %s", doc_stem, exc)

    return {
        "deleted_job": deleted_job,
        "deleted_files": deleted_files,
        "preserved_source_pdf": source_pdf,
    }
