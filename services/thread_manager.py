"""
services/thread_manager.py
--------------------------
Phase 7: Safe Hybrid Multithreading & Strict Live Thread / Error Monitoring.

Capabilities:
1. Serialized IndicTrans2 Inference Lock (`INDICTRANS2_LOCK` + `indictrans2_inference_slot`):
   Prevents concurrent user threads from racing on local IndicTrans2 model loading/unloading
   or OOM-crashing the server.
2. Bounded Parallel Online AI Runner (`run_bounded_online_ai_tasks`):
   Runs safe I/O-bound online AI requests with bounded concurrency (default 2, configurable via
   `LOCALAI_ONLINE_AI_WORKERS`) while explicitly propagating `tenant_job_scope(ctx)` and
   `request_credentials_scope(creds)` into every worker thread.
3. Strict Thread & Error Registry (`ThreadMonitorRegistry`):
   Tracks active and recent worker threads (`queued`, `waiting_ml_lock`, `running`,
   `completed`, `failed`), captures and sanitizes every uncaught exception (never logging
   API keys, tokens, passwords, or raw customer text), writes metadata-only error events to
   SQLite `auth_db.log_event()`, and enforces strict tenant-scoped visibility.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import os
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, TypeVar

from services.auth_db import AuthError, AuthenticatedUser
from services.keychain_manager import request_credentials_scope
from services.tenant_context import TenantJobContext, tenant_job_scope

T = TypeVar("T")
R = TypeVar("R")

# Process-wide lock serializing local IndicTrans2 ML inference across concurrent web threads
INDICTRANS2_LOCK = threading.Lock()

VALID_THREAD_STATUSES = (
    "queued",
    "waiting_ml_lock",
    "running",
    "cancelling",
    "cancelled",
    "completed",
    "failed",
)

_SECRET_PATTERNS = (
    re.compile(r"\bdo[po]_v1_[A-Za-z0-9_\-]{12,}\b"),
    re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{6,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{12,}\b"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{8,}\b"),
    re.compile(r"(?i)(api[_\-]?key|secret|password|token|authorization)\s*[:=]\s*['\"]?[^\s,'\";]{4,}['\"]?"),
)


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sanitize_error_message(message: Any, max_len: int = 360) -> str:
    """
    Strips API keys, bearer tokens, passwords, and secrets from an error message
    before storing it in the thread monitor registry or SQLite audit logs.
    """
    text = str(message or "").replace("\r", " ").replace("\n", " ").strip()
    for pat in _SECRET_PATTERNS:
        text = pat.sub("[REDACTED]", text)
    if len(text) > max_len:
        text = text[: max_len - 1].rstrip() + "…"
    return text


def get_online_ai_max_workers() -> int:
    """Returns bounded concurrency for optional online AI calls (default 2, clamped 1..8)."""
    raw = os.environ.get("LOCALAI_ONLINE_AI_WORKERS", "2").strip()
    try:
        val = int(raw)
    except ValueError:
        val = 2
    return max(1, min(8, val))


class ThreadMonitorRegistry:
    """
    Thread-safe registry tracking active and recent background worker threads
    with strict exception capture, secret redaction, and tenant-scoped queries.
    """

    def __init__(self, max_records: int = 250) -> None:
        self._lock = threading.RLock()
        self._max_records = max(20, int(max_records))
        self._records: Dict[str, Dict[str, Any]] = {}
        self._order: List[str] = []

    def _prune_if_needed(self) -> None:
        if len(self._order) <= self._max_records:
            return
        # Prefer pruning oldest finished records first
        keep: List[str] = []
        excess = len(self._order) - self._max_records
        removed = 0
        for rec_id in self._order:
            rec = self._records.get(rec_id)
            if removed < excess and rec and rec["status"] in ("completed", "failed"):
                self._records.pop(rec_id, None)
                removed += 1
            else:
                keep.append(rec_id)
        self._order = keep

    def register_thread(
        self,
        *,
        job_id: str,
        tenant_id: str,
        task_type: str,
        user_id: Optional[str] = None,
        stage: str = "Queued",
        status: str = "queued",
        thread_name: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> str:
        clean_status = status if status in VALID_THREAD_STATUSES else "queued"
        record_id = f"thr_{uuid.uuid4().hex[:12]}"
        now_iso = _iso_now()
        now_mono = time.monotonic()
        cur_thread = threading.current_thread()

        rec: Dict[str, Any] = {
            "record_id": record_id,
            "thread_id": cur_thread.ident,
            "thread_name": thread_name or cur_thread.name,
            "job_id": str(job_id or ""),
            "tenant_id": str(tenant_id or ""),
            "user_id": str(user_id or ""),
            "task_type": str(task_type or "worker"),
            "stage": str(stage or "Queued")[:160],
            "status": clean_status,
            "cancel_requested": False,
            "started_at": now_iso,
            "updated_at": now_iso,
            "finished_at": None,
            "elapsed_seconds": 0.0,
            "error_type": None,
            "error_message": None,
            "_started_mono": now_mono,
            "_cancel_event": cancel_event if cancel_event is not None else threading.Event(),
        }
        with self._lock:
            self._records[record_id] = rec
            self._order.append(record_id)
            self._prune_if_needed()
        return record_id

    def get_cancel_event(self, record_id: str) -> Optional[threading.Event]:
        with self._lock:
            rec = self._records.get(record_id)
            return rec["_cancel_event"] if rec is not None else None

    def is_cancelled(self, record_id: str) -> bool:
        ev = self.get_cancel_event(record_id)
        return bool(ev.is_set()) if ev is not None else False

    def mark_cancelled(
        self,
        record_id: str,
        *,
        stage: str = "Cancelled by user",
        auth_db: Optional[Any] = None,
    ) -> Optional[Dict[str, Any]]:
        now_iso = _iso_now()
        snapshot: Optional[Dict[str, Any]] = None
        with self._lock:
            rec = self._records.get(record_id)
            if rec is None:
                return None
            rec["status"] = "cancelled"
            rec["stage"] = str(stage)[:160]
            rec["updated_at"] = now_iso
            rec["finished_at"] = now_iso
            rec["elapsed_seconds"] = round(max(0.0, time.monotonic() - rec["_started_mono"]), 2)
            snapshot = self._public_copy(rec)
        if auth_db is not None and snapshot is not None and snapshot["tenant_id"]:
            try:
                auth_db.log_event(
                    tenant_id=snapshot["tenant_id"],
                    user_id=snapshot["user_id"] or None,
                    job_id=snapshot["job_id"] or None,
                    event_type="thread.stopped",
                    outcome="cancelled",
                    details={"record_id": snapshot["record_id"], "task_type": snapshot["task_type"]},
                )
            except Exception:
                pass
        return snapshot

    def stop_thread(
        self,
        record_id: str,
        *,
        actor: AuthenticatedUser,
        auth_db: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Cooperatively stops a running/queued thread by setting its `threading.Event`.
        RBAC + Tenant Authorization: allowed ONLY if `actor.role == 'admin'` OR
        `record['tenant_id'] == actor.tenant_id`. Raises `AuthError` otherwise.
        """
        if actor is None:
            raise AuthError("Authentication required to stop a thread.")
        is_admin = (actor.role or "").strip().lower() == "admin"

        with self._lock:
            rec = self._records.get(record_id)
            if rec is None:
                raise ValueError(f"Thread record '{record_id}' not found.")
            if not is_admin and rec["tenant_id"] != actor.tenant_id:
                raise AuthError("Access denied: you can only stop threads belonging to your own workspace.")
            rec["cancel_requested"] = True
            rec["_cancel_event"].set()
            if rec["status"] in ("queued", "waiting_ml_lock", "running"):
                rec["status"] = "cancelling"
                rec["stage"] = "Stop requested — halting cleanly..."
            rec["updated_at"] = _iso_now()
            snapshot = self._public_copy(rec)

        if auth_db is not None:
            try:
                auth_db.log_event(
                    tenant_id=snapshot["tenant_id"] or actor.tenant_id,
                    user_id=actor.user_id,
                    job_id=snapshot["job_id"] or None,
                    event_type="thread.stopped",
                    outcome="requested",
                    details={
                        "record_id": snapshot["record_id"],
                        "task_type": snapshot["task_type"],
                        "stopped_by_role": actor.role,
                    },
                )
            except Exception:
                pass
        return snapshot

    def update_thread(
        self,
        record_id: str,
        *,
        status: Optional[str] = None,
        stage: Optional[str] = None,
        thread_id: Optional[int] = None,
        thread_name: Optional[str] = None,
    ) -> None:
        with self._lock:
            rec = self._records.get(record_id)
            if rec is None:
                return
            if status is not None and status in VALID_THREAD_STATUSES:
                rec["status"] = status
            if stage is not None:
                rec["stage"] = str(stage)[:160]
            if thread_id is not None:
                rec["thread_id"] = thread_id
            if thread_name is not None:
                rec["thread_name"] = thread_name
            rec["updated_at"] = _iso_now()
            rec["elapsed_seconds"] = round(max(0.0, time.monotonic() - rec["_started_mono"]), 2)

    def complete_thread(
        self,
        record_id: str,
        *,
        stage: str = "Completed",
        auth_db: Optional[Any] = None,
    ) -> Optional[Dict[str, Any]]:
        now_iso = _iso_now()
        snapshot: Optional[Dict[str, Any]] = None
        with self._lock:
            rec = self._records.get(record_id)
            if rec is None:
                return None
            rec["status"] = "completed"
            rec["stage"] = str(stage)[:160]
            rec["updated_at"] = now_iso
            rec["finished_at"] = now_iso
            rec["elapsed_seconds"] = round(max(0.0, time.monotonic() - rec["_started_mono"]), 2)
            snapshot = self._public_copy(rec)

        if auth_db is not None and snapshot is not None and snapshot["tenant_id"]:
            try:
                auth_db.log_event(
                    tenant_id=snapshot["tenant_id"],
                    user_id=snapshot["user_id"] or None,
                    job_id=snapshot["job_id"] or None,
                    event_type="worker.thread_completed",
                    outcome="success",
                    details={
                        "record_id": snapshot["record_id"],
                        "task_type": snapshot["task_type"],
                        "elapsed_seconds": snapshot["elapsed_seconds"],
                    },
                )
            except Exception:
                pass
        return snapshot

    def fail_thread(
        self,
        record_id: str,
        exc: BaseException,
        *,
        stage: Optional[str] = None,
        auth_db: Optional[Any] = None,
    ) -> Optional[Dict[str, Any]]:
        now_iso = _iso_now()
        err_type = type(exc).__name__
        safe_msg = sanitize_error_message(str(exc))
        snapshot: Optional[Dict[str, Any]] = None

        with self._lock:
            rec = self._records.get(record_id)
            if rec is None:
                return None
            rec["status"] = "failed"
            if stage is not None:
                rec["stage"] = str(stage)[:160]
            rec["updated_at"] = now_iso
            rec["finished_at"] = now_iso
            rec["elapsed_seconds"] = round(max(0.0, time.monotonic() - rec["_started_mono"]), 2)
            rec["error_type"] = err_type
            rec["error_message"] = safe_msg
            snapshot = self._public_copy(rec)

        if auth_db is not None and snapshot is not None and snapshot["tenant_id"]:
            try:
                auth_db.log_event(
                    tenant_id=snapshot["tenant_id"],
                    user_id=snapshot["user_id"] or None,
                    job_id=snapshot["job_id"] or None,
                    event_type="worker.thread_error",
                    outcome="failed",
                    details={
                        "record_id": snapshot["record_id"],
                        "task_type": snapshot["task_type"],
                        "stage": snapshot["stage"],
                        "error_type": err_type,
                        "error_summary": safe_msg,
                        "elapsed_seconds": snapshot["elapsed_seconds"],
                    },
                )
            except Exception:
                pass
        return snapshot

    def _public_copy(self, rec: Dict[str, Any]) -> Dict[str, Any]:
        out = {k: v for k, v in rec.items() if not k.startswith("_")}
        if rec["status"] in ("queued", "waiting_ml_lock", "running"):
            out["elapsed_seconds"] = round(max(0.0, time.monotonic() - rec["_started_mono"]), 2)
        return out

    def list_threads(
        self,
        *,
        tenant_id: Optional[str] = None,
        include_all: bool = False,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """
        Returns recent/active threads newest-first.
        - When `include_all=False` (default for normal users), strictly filters to `tenant_id`.
        - When `include_all=True` (admin view), returns across all tenants.
        """
        if not include_all and not (tenant_id or "").strip():
            return []
        max_n = max(1, min(500, int(limit)))
        with self._lock:
            results: List[Dict[str, Any]] = []
            for rec_id in reversed(self._order):
                rec = self._records.get(rec_id)
                if rec is None:
                    continue
                if not include_all and rec["tenant_id"] != tenant_id:
                    continue
                results.append(self._public_copy(rec))
                if len(results) >= max_n:
                    break
            return results

    def get_summary(
        self,
        *,
        tenant_id: Optional[str] = None,
        include_all: bool = False,
    ) -> Dict[str, int]:
        rows = self.list_threads(tenant_id=tenant_id, include_all=include_all, limit=500)
        active = sum(1 for r in rows if r["status"] in ("queued", "running"))
        waiting = sum(1 for r in rows if r["status"] == "waiting_ml_lock")
        completed = sum(1 for r in rows if r["status"] == "completed")
        failed = sum(1 for r in rows if r["status"] == "failed")
        return {
            "active": active,
            "waiting_ml_lock": waiting,
            "completed": completed,
            "failed": failed,
            "total": len(rows),
        }

    def run_monitored(
        self,
        record_id: str,
        fn: Callable[..., R],
        *args: Any,
        stage: str = "Running",
        auth_db: Optional[Any] = None,
        **kwargs: Any,
    ) -> R:
        """
        Executes `fn(*args, **kwargs)` inside the current thread while strictly updating
        the registry on start, completion, or failure (never swallowing exceptions).
        """
        cur = threading.current_thread()
        self.update_thread(
            record_id,
            status="running",
            stage=stage,
            thread_id=cur.ident,
            thread_name=cur.name,
        )
        try:
            res = fn(*args, **kwargs)
        except BaseException as exc:
            self.fail_thread(record_id, exc, auth_db=auth_db)
            raise
        self.complete_thread(record_id, auth_db=auth_db)
        return res


_DEFAULT_REGISTRY = ThreadMonitorRegistry()


def get_default_thread_registry() -> ThreadMonitorRegistry:
    """Returns the process-wide default ThreadMonitorRegistry singleton."""
    return _DEFAULT_REGISTRY


def stop_thread(
    thread_id: str,
    *,
    actor: AuthenticatedUser,
    registry: Optional[ThreadMonitorRegistry] = None,
    auth_db: Optional[Any] = None,
) -> Dict[str, Any]:
    """Convenience helper calling `registry.stop_thread(thread_id, actor=actor, auth_db=auth_db)`."""
    reg = registry if registry is not None else _DEFAULT_REGISTRY
    return reg.stop_thread(thread_id, actor=actor, auth_db=auth_db)


@contextmanager
def indictrans2_inference_slot(
    job_id: str,
    tenant_id: str,
    *,
    registry: Optional[ThreadMonitorRegistry] = None,
    record_id: Optional[str] = None,
    stage_label: str = "IndicTrans2 Translation",
    lock: Optional[threading.Lock] = None,
) -> Iterator[None]:
    """
    Serializes access to local IndicTrans2 inference across concurrent threads so
    simultaneous web users queue safely without racing on `unload_model()` or OOM-crashing.
    """
    active_lock = lock if lock is not None else INDICTRANS2_LOCK
    if registry is not None and record_id is not None:
        registry.update_thread(
            record_id,
            status="waiting_ml_lock",
            stage=f"Waiting for IndicTrans2 lock ({job_id})",
        )
    active_lock.acquire()
    try:
        if registry is not None and record_id is not None:
            registry.update_thread(
                record_id,
                status="running",
                stage=stage_label,
            )
        yield
    finally:
        active_lock.release()


def run_bounded_online_ai_tasks(
    items: Sequence[T],
    worker_fn: Callable[[T], R],
    *,
    ctx: TenantJobContext,
    creds: Optional[Dict[str, str]] = None,
    max_workers: Optional[int] = None,
    registry: Optional[ThreadMonitorRegistry] = None,
    task_type: str = "online_ai_polish",
    auth_db: Optional[Any] = None,
) -> List[R]:
    """
    Executes I/O-bound online AI tasks with bounded thread concurrency while explicitly
    propagating `tenant_job_scope(ctx)` and `request_credentials_scope(creds)` into every
    worker thread. Strictly records and re-raises any worker exception.
    """
    if not items:
        return []
    workers = max(1, min(8, int(max_workers if max_workers is not None else get_online_ai_max_workers())))
    workers = min(workers, len(items))
    scoped_creds = dict(creds or {})

    def _wrapped(idx_item: tuple[int, T]) -> R:
        idx, item = idx_item
        rec_id: Optional[str] = None
        if registry is not None:
            rec_id = registry.register_thread(
                job_id=ctx.job_id,
                tenant_id=ctx.tenant_id,
                user_id=ctx.user_id,
                task_type=task_type,
                stage=f"Online AI item {idx + 1}/{len(items)}",
                status="running",
                thread_name=threading.current_thread().name,
            )
        try:
            with tenant_job_scope(ctx):
                with request_credentials_scope(scoped_creds):
                    out = worker_fn(item)
            if registry is not None and rec_id is not None:
                registry.complete_thread(rec_id, stage=f"Online AI item {idx + 1} done", auth_db=auth_db)
            return out
        except BaseException as exc:
            if registry is not None and rec_id is not None:
                registry.fail_thread(rec_id, exc, auth_db=auth_db)
            raise

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="online-ai") as pool:
        futures = [pool.submit(_wrapped, (i, it)) for i, it in enumerate(items)]
        return [f.result() for f in futures]
