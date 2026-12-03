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
import os
import shutil
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from services.storage_manager import PathTraversalError, StorageManager, resolve_within
from services.tenant_context import TenantJobContext, tenant_job_scope
from services.thread_manager import sanitize_error_message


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
