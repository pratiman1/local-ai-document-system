"""
services/background_job_runner.py
---------------------------------
Phase 8: Non-Blocking Background Job Manager for Live Proofreading During Conversion.

Runs document conversion pipelines (`run_processing_stages` or `run_multilang_processing_stages`)
in a daemon background thread decoupled from Streamlit's script rerun lifecycle:
- Tracks per-job progress (`status`, `fraction`, `stage_num`, `message`, `eta_seconds`)
  and incrementally accumulates `completed_pages` as each page finishes.
- Allows users to browse and proofread already-completed pages (or any local file from
  their Book Folder) in the Proofreading Studio while later pages are still converting.
- Enforces strict `(tenant_id, job_id)` isolation — Tenant A can never read Tenant B's jobs.
- Integrates with `ThreadMonitorRegistry` and `sanitize_error_message()` for strict error tracking.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import copy
import inspect
import os
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from services.ai_usage_ledger import set_ai_job_owner
from services.durable_job_store import DurableJobStore
from services.memory_hygiene import release_process_memory, without_bytes_saved_on_disk
from services.page_queue_store import PageQueueStore
from services.pipeline_controller import JobCancelledByUser, JobExecutionController
from services.thread_manager import (
    INDICTRANS2_LOCK,
    ThreadMonitorRegistry,
    get_default_thread_registry,
    sanitize_error_message,
)


# A step may be silent for a long time (a whole-book AI polish reports nothing until it ends),
# so the limit is generous. It exists to end jobs that would otherwise hang forever.
DEFAULT_STALL_MINUTES = 90.0
DEFAULT_MODEL_IDLE_MINUTES = 20.0
WATCHDOG_INTERVAL_SECONDS = 30.0
HEARTBEAT_SECONDS = 300.0
STOPPING_GRACE_SECONDS = 15.0
_WORKING_STATUSES = ("running", "resuming", "pausing")


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _minutes_from_env(name: str, default: float) -> float:
    """Reads a limit in minutes. 0 turns the limit off; an unreadable value means the default."""
    try:
        return max(0.0, float(os.environ.get(name, "").strip() or default))
    except ValueError:
        return default


def _untranslated_notice(bundle: Any) -> str:
    """What the job says at its end when pages stayed in the source language, or an empty text."""
    from services.book_quality_state import page_list, summarize_book_quality

    languages = bundle.get("languages") if isinstance(bundle, dict) else None
    if not languages and isinstance(bundle, dict):
        languages = {str(bundle.get("target_lang") or ""): bundle}  # a Studio job works on one language
    found = {
        lang: summarize_book_quality(one["pages"])["untranslated_pages"]
        for lang, one in (languages or {}).items()
        if isinstance(one, dict) and isinstance(one.get("pages"), list)
    }
    parts = [f"{page_list(numbers)} ({lang})" if len(found) > 1 else page_list(numbers) for lang, numbers in found.items() if numbers]
    return f"Translation finished, but not translated: {'; '.join(parts)}. Open the book to complete it." if parts else ""


def _studio_notice(bundle: Any) -> str:
    result = bundle.get("studio_ai_job_result") if isinstance(bundle, dict) else None
    return str(result.get("notice") or "") if isinstance(result, dict) else ""


class BackgroundJobRunner:
    """Thread-safe, tenant-isolated non-blocking background conversion runner."""

    def __init__(
        self,
        max_jobs: int = 100,
        page_cache_size: int = 8,
        store_dir: Optional[Path] = None,
        durable_store: Optional[DurableJobStore] = None,
    ) -> None:
        self._lock = threading.RLock()
        self._max_jobs = max(10, int(max_jobs))
        self._jobs: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._threads: Dict[Tuple[str, str], threading.Thread] = {}
        self._controllers: Dict[Tuple[str, str], JobExecutionController] = {}
        self._coordinators: Dict[Tuple[str, str], Any] = {}
        self._order: List[Tuple[str, str]] = []
        self._pending_queue: List[Dict[str, Any]] = []
        self._rehydrated_tenants: set[str] = set()
        self._page_store = PageQueueStore(base_dir=store_dir, max_cached_pages=page_cache_size)
        self._durable_store: Optional[DurableJobStore] = durable_store
        self._boot_healed: bool = False
        self._dispatching: set[Tuple[str, str]] = set()
        self._dispatch_lock = threading.Lock()
        self._access_check: Optional[Callable[[str, str, str], None]] = None
        self._watchdog_thread: Optional[threading.Thread] = None
        self._watchdog_stop = threading.Event()
        self._last_busy_mono = time.monotonic()

    @property
    def durable_store(self) -> Optional[DurableJobStore]:
        return self._durable_store

    def attach_durable_store(self, store: DurableJobStore, *, self_heal_on_boot: bool = True) -> int:
        """Attaches a persistent SQLite WAL DurableJobStore and optionally self-heals stale jobs once."""
        with self._lock:
            self._durable_store = store
            if self_heal_on_boot and not self._boot_healed:
                self._boot_healed = True
                try:
                    return int(store.self_heal_interrupted_jobs_on_boot())
                except Exception:
                    return 0
            return 0

    def create_resilient_executor(self, tenant_id: str, *, max_concurrent: int = 4) -> Any:
        """Creates a tenant-scoped Phase B ResilientPageExecutor backed by SerializedWALCheckpointStore."""
        from services.resilient_page_executor import ResilientPageExecutor, SerializedWALCheckpointStore
        clean_t = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(tenant_id or "default")).strip("._") or "default"
        db_p = self._manifest_root / clean_t / "resilient_page_checkpoints.db"
        return ResilientPageExecutor(
            checkpoint_store=SerializedWALCheckpointStore(db_p),
            max_concurrent=max_concurrent,
        )

    def create_streaming_pipeline(
        self,
        tenant_id: str,
        *,
        queue_maxsize: int = 8,
        max_concurrent_translate: int = 4,
    ) -> Any:
        """Creates a tenant-scoped Phase C StreamingBookPipeline (bounded Queue max=8 + WAL checkpoints)."""
        from services.resilient_page_executor import SerializedWALCheckpointStore
        from services.streaming_book_pipeline import StreamingBookPipeline
        clean_t = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(tenant_id or "default")).strip("._") or "default"
        db_p = self._manifest_root / clean_t / "resilient_page_checkpoints.db"
        return StreamingBookPipeline(
            checkpoint_store=SerializedWALCheckpointStore(db_p),
            queue_maxsize=queue_maxsize,
            max_concurrent_translate=max_concurrent_translate,
        )

    def _mirror_durable_progress(self, job_id: str, **kwargs: Any) -> None:
        store = self._durable_store
        if store is None:
            return
        try:
            store.update_job_progress(job_id, **kwargs)
        except Exception as _sil_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("services.background_job_runner", "_mirror_durable_progress_L166", _sil_exc, severity="debug")

    def _persist_manifest(self, rec: Dict[str, Any]) -> None:
        """Atomically writes lightweight job progress manifest to disk so progress survives restarts."""
        try:
            snap = self._public_snapshot(rec, include_page_bodies=False)
            snap.pop("result_bundle", None)
            self._page_store.save_job_manifest(
                str(rec.get("tenant_id") or ""),
                str(rec.get("job_id") or ""),
                snap,
            )
        except Exception as _sil_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("services.background_job_runner", "_persist_manifest_L179", _sil_exc, severity="debug")

    def rehydrate_tenant_jobs(self, tenant_id: str) -> int:
        """
        Rehydrates persisted job manifests from disk for `tenant_id` (e.g. after a server restart).
        Any job left in `running` from a dead process is marked `interrupted` with all completed
        pages preserved and viewable via `get_completed_page(...)`.
        """
        clean_tenant = str(tenant_id or "").strip()
        if not clean_tenant:
            return 0
        manifests = self._page_store.list_persisted_manifests(clean_tenant, limit=10)
        added = 0
        with self._lock:
            self._rehydrated_tenants.add(clean_tenant)
            for m in reversed(manifests):
                jid = str(m.get("job_id") or "").strip()
                if not jid:
                    continue
                key = (clean_tenant, jid)
                if key in self._jobs:
                    continue
                rec = dict(m)
                rec.setdefault("tenant_id", clean_tenant)
                rec.setdefault("job_id", jid)
                rec.setdefault("completed_pages", {})
                rec.setdefault("completed_pages_by_lang", {})
                # Normalize integer keys in page_states after JSON round-trip
                raw_ps = rec.get("page_states") or {}
                norm_ps: Dict[int, Dict[str, Any]] = {}
                for k_pn, v_ps in raw_ps.items():
                    try:
                        pn_i = int(k_pn)
                    except (TypeError, ValueError):
                        continue
                    if isinstance(v_ps, dict):
                        ss_raw = v_ps.get("stage_status") or {}
                        ss_int = {int(sk): sv for sk, sv in ss_raw.items() if str(sk).isdigit()}
                        ms_raw = v_ps.get("stage_ms") or {}
                        ms_int = {int(sk): sv for sk, sv in ms_raw.items() if str(sk).isdigit()}
                        norm_ps[pn_i] = {
                            **v_ps,
                            "page_number": pn_i,
                            "stage_status": ss_int,
                            "stage_ms": ms_int,
                        }
                rec["page_states"] = norm_ps
                disk_ready = self._page_store.list_ready_page_numbers(clean_tenant, jid)
                rec["_disk_ready_pages"] = disk_ready
                rec["_started_mono"] = time.monotonic()
                if rec.get("status") in ("running", "pausing", "paused", "resuming", "stopping"):
                    rec["status"] = "interrupted"
                    rec["is_paused"] = False
                    rec["message"] = (
                        f"Server restarted mid-conversion — {len(disk_ready)} completed page(s) "
                        "were preserved and can still be viewed or loaded into Studio."
                    )
                self._jobs[key] = rec
                self._order.append(key)
                added += 1
        return added

    def _prune_if_needed(self) -> None:
        if len(self._order) <= self._max_jobs:
            return
        keep: List[Tuple[str, str]] = []
        excess = len(self._order) - self._max_jobs
        removed = 0
        for key in self._order:
            job = self._jobs.get(key)
            if removed < excess and job and job["status"] in ("completed", "failed", "cancelled"):
                self._jobs.pop(key, None)
                self._threads.pop(key, None)
                self._controllers.pop(key, None)
                self._coordinators.pop(key, None)
                try:
                    self._page_store.evict_job(key[0], key[1], delete_files=True)
                except Exception as _sil_exc:
                    from services.runtime_incident_store import record_runtime_incident as _rec_inc
                    _rec_inc("services.background_job_runner", "_prune_if_needed_L257", _sil_exc, severity="debug")
                removed += 1
            else:
                keep.append(key)
        self._order = keep

    def set_access_check(self, check: Optional[Callable[[str, str, str], None]]) -> None:
        """`check(tenant_id, user_id, module)` raises when that user may not start or resume such a job."""
        self._access_check = check

    def may_run(self, tenant_id: str, user_id: str, module: str) -> bool:
        if self._access_check is None:
            return True
        try:
            self._access_check(tenant_id, user_id, module)
        except PermissionError:
            return False
        return True

    def cancel_jobs_of_user(self, tenant_id: str, user_id: str) -> int:
        """Stops every queued, running or paused job of one user; saved pages are kept."""
        with self._lock:
            job_ids = [
                key[1]
                for key, rec in self._jobs.items()
                if key[0] == tenant_id
                and rec.get("user_id") == user_id
                and rec.get("status") in ("queued", "running", "pausing", "paused", "resuming")
            ]
        return sum(1 for job_id in job_ids if self.cancel_job(tenant_id, job_id, user_id=user_id))

    def start_job(
        self,
        *,
        tenant_id: str,
        user_id: str = "",
        job_id: Optional[str] = None,
        original_filename: str = "document.pdf",
        source_lang: str = "eng",
        target_langs: Sequence[str] = ("hin",),
        book_context: str = "my_book",
        runner_fn: Callable[..., Dict[str, Any]],
        runner_kwargs: Optional[Dict[str, Any]] = None,
        thread_registry: Optional[ThreadMonitorRegistry] = None,
        auth_db: Optional[Any] = None,
        job_coordinator: Optional[Any] = None,
        module: str = "translator",
        job_type: str = "document_translation",
        client_request_id: str = "",
        input_bytes: Optional[bytes] = None,
        total_units: int = 0,
        dominant_alignment: Optional[str] = None,
        enable_core_indic_refinement: bool = False,
        grammar_model_name: str = "qwen2.5:3b-instruct",
        selected_model_id: str = "",
        model_mgr: Optional[Any] = None,
        queue_if_busy: bool = False,
        from_queue: bool = False,
    ) -> str:
        """
        Launches `runner_fn` in a background daemon thread and returns `job_id` immediately.
        `from_queue` is set only by the queue dispatcher: the job's durable row already exists as QUEUED,
        and the duplicate-submission guard would take that row for a job that is already running.
        """
        clean_tenant = str(tenant_id or "").strip()
        if not clean_tenant:
            raise ValueError("tenant_id is required to launch a background job.")
        clean_user = str(user_id or "").strip()
        clean_job_id = str(job_id or f"bg_{uuid.uuid4().hex[:12]}").strip()
        targets = [str(t) for t in (target_langs or ("hin",))]
        # Also covers a queued job whose owner lost access while it was waiting.
        if self._access_check is not None:
            self._access_check(clean_tenant, clean_user, module)

        # Auto-detect true page count from PDF input_bytes whenever total_units <= 0
        # so DurableJobStore never stores total_units=0 (which caused 'Page 1 of 1' on 11-page PDFs)
        eff_total_units = max(0, int(total_units or 0))
        if eff_total_units <= 0 and isinstance(input_bytes, (bytes, bytearray)) and input_bytes:
            if str(original_filename or "").lower().endswith(".pdf") or bytes(input_bytes[:5]) == b"%PDF-":
                try:
                    import pymupdf
                    with pymupdf.open(stream=bytes(input_bytes), filetype="pdf") as _pdoc_cnt:
                        eff_total_units = max(1, len(_pdoc_cnt))
                except Exception:
                    eff_total_units = 0
        total_units = eff_total_units

        # Durable ledger + idempotent duplicate submission guard (client_request_id)
        if self._durable_store is not None and clean_user and not from_queue:
            d_row, created = self._durable_store.create_or_get_job(
                user_id=clean_user,
                tenant_id=clean_tenant,
                module=module,
                job_type=job_type,
                original_filename=original_filename,
                job_id=clean_job_id,
                client_request_id=client_request_id,
                total_units=total_units,
                input_bytes=input_bytes,
                checkpoint_data={
                    "source_lang": source_lang,
                    "target_langs": targets,
                    "book_context": book_context,
                    **({"selected_model_id": str(selected_model_id).strip()} if str(selected_model_id or "").strip() else {}),
                },
            )
            if not created:
                return str(d_row["id"])
            clean_job_id = str(d_row["id"])

        key = (clean_tenant, clean_job_id)
        reg = thread_registry if thread_registry is not None else get_default_thread_registry()

        # Compute Work-Conserving Elastic Resource Allocation for this job
        from services.elastic_resource_scheduler import (
            apply_torch_thread_budget,
            compute_elastic_allocation,
        )
        with self._lock:
            _act_cnt = sum(1 for j in self._jobs.values() if j.get("status") in ("running", "pausing", "resuming"))
            _q_cnt = len(self._pending_queue)
        _elastic_alloc = compute_elastic_allocation(
            active_jobs_count=_act_cnt,
            queued_jobs_count=_q_cnt,
        )

        # Enforce admission control — or smoothly enqueue in privacy-safe FIFO Auto-Queue when `queue_if_busy=True`
        _was_enqueued = False
        if job_coordinator is not None:
            try:
                job_coordinator.try_acquire_job_slot(
                    tenant_id=clean_tenant,
                    user_id=clean_user,
                    job_id=clean_job_id,
                    original_filename=original_filename,
                    source_lang=source_lang,
                    target_lang=targets[0] if targets else "hin",
                    book_context=book_context,
                )
            except Exception as _adm_exc:
                if queue_if_busy and type(_adm_exc).__name__ == "JobBusyError":
                    _was_enqueued = True
                else:
                    if not from_queue:
                        # Left as QUEUED, this row would block every later retry of the same job.
                        self._mirror_durable_progress(
                            clean_job_id,
                            status="FAILED",
                            current_stage_label="Not started: the server was busy",
                            error_details=sanitize_error_message(_adm_exc),
                        )
                    raise

        if _was_enqueued:
            now_iso_q = _iso_now()
            with self._lock:
                q_pos = len(self._pending_queue) + 1
                q_state: Dict[str, Any] = {
                    "job_id": clean_job_id,
                    "tenant_id": clean_tenant,
                    "user_id": clean_user,
                    "original_filename": original_filename,
                    "source_lang": source_lang,
                    "target_langs": targets,
                    "book_context": book_context,
                    "module": module,
                    "job_type": job_type,
                    "status": "queued",
                    "queue_position": q_pos,
                    "elastic_mode": _elastic_alloc["mode_badge"],
                    "fraction": 0.0,
                    "stage_num": 0,
                    "message": (
                        f"⏳ You are #{q_pos} in the server queue — your conversion will start "
                        "automatically the moment resources free up."
                    ),
                    "current_lang": targets[0] if targets else "hin",
                    "language_status": {t: "pending" for t in targets},
                    "completed_pages": {},
                    "completed_pages_by_lang": {},
                    "page_states": {},
                    "grammar_summary": {"pages_checked": 0, "total_corrections": 0, "reverted_pages": 0},
                    "recent_events": [f"[{now_iso_q[11:19]}] ⏳ Queued at position #{q_pos} (auto-starts when free)"],
                    "started_at": now_iso_q,
                    "updated_at": now_iso_q,
                    "finished_at": None,
                    "elapsed_seconds": 0.0,
                    "eta_seconds": None,
                    "worker_count": _elastic_alloc["parallel_workers"],
                    "is_paused": False,
                    "is_cancelled": False,
                    "skip_grammar": False,
                    "translated_pages_count": 0,
                    "total_pages": total_units,
                    "error_message": None,
                    "result_bundle": None,
                    "_started_mono": time.monotonic(),
                }
                self._jobs[key] = q_state
                if key not in self._order:
                    self._order.append(key)
                self._pending_queue.append({
                    "key": key,
                    "kwargs": {
                        "tenant_id": clean_tenant,
                        "user_id": clean_user,
                        "job_id": clean_job_id,
                        "original_filename": original_filename,
                        "source_lang": source_lang,
                        "target_langs": targets,
                        "book_context": book_context,
                        "runner_fn": runner_fn,
                        "runner_kwargs": dict(runner_kwargs or {}),
                        "thread_registry": reg,
                        "auth_db": auth_db,
                        "job_coordinator": job_coordinator,
                        "module": module,
                        "job_type": job_type,
                        "client_request_id": "",
                        "input_bytes": None,
                        "total_units": total_units,
                        "dominant_alignment": dominant_alignment,
                        "enable_core_indic_refinement": enable_core_indic_refinement,
                        "grammar_model_name": grammar_model_name,
                        "model_mgr": model_mgr,
                    },
                })
                self._prune_if_needed()
            return clean_job_id

        # Apply elastic PyTorch thread budget & dynamic batch size before spawning worker
        apply_torch_thread_budget(_elastic_alloc["torch_threads"])
        if isinstance(runner_kwargs, dict):
            _tr_obj = runner_kwargs.get("translator")
            if _tr_obj is not None and hasattr(_tr_obj, "configure_decoding"):
                try:
                    _tr_obj.configure_decoding(batch_size=_elastic_alloc["indictrans_batch_size"])
                except Exception as _sil_exc:
                    from services.runtime_incident_store import record_runtime_incident as _rec_inc
                    _rec_inc("services.background_job_runner", "start_job_L495", _sil_exc, severity="debug")
            if "max_workers" in runner_kwargs:
                runner_kwargs["max_workers"] = max(
                    int(runner_kwargs.get("max_workers") or 1),
                    int(_elastic_alloc["parallel_workers"]),
                )

        now_iso = _iso_now()
        now_mono = time.monotonic()

        def _on_ctrl_state(new_st: str) -> None:
            with self._lock:
                rec_s = self._jobs.get(key)
                if rec_s is not state or rec_s.get("status") in ("stopping", "cancelled", "completed", "failed"):
                    return
                if new_st == "paused" and rec_s.get("status") in ("running", "pausing"):
                    rec_s["status"] = "paused"
                    rec_s["is_paused"] = True
                    rec_s["updated_at"] = _iso_now()
                    rec_s["message"] = "Paused — 0% active inference. Click Resume to continue from next page."
                    self._persist_manifest(rec_s)
                    self._mirror_durable_progress(
                        clean_job_id,
                        status="PAUSED",
                        current_stage_label=rec_s["message"],
                        event_type="status",
                        event_message=rec_s["message"],
                        event_payload={"status": "PAUSED"},
                    )
                elif new_st == "running" and rec_s.get("status") in ("paused", "resuming", "pausing"):
                    rec_s["status"] = "running"
                    rec_s["is_paused"] = False
                    rec_s["updated_at"] = _iso_now()
                    self._persist_manifest(rec_s)
                    self._mirror_durable_progress(
                        clean_job_id,
                        status="RUNNING",
                        current_stage_label=rec_s.get("message") or "Resumed",
                        event_type="status",
                        event_message="Worker resumed",
                        event_payload={"status": "RUNNING"},
                    )

        controller = JobExecutionController(on_state_change=_on_ctrl_state)

        rec_id = reg.register_thread(
            job_id=clean_job_id,
            tenant_id=clean_tenant,
            user_id=user_id,
            task_type="background_conversion",
            stage="Queued",
            status="queued",
            thread_name=f"bg-conv-{clean_job_id[:8]}",
            cancel_event=controller.cancel_event,
        )

        state: Dict[str, Any] = {
            "job_id": clean_job_id,
            "tenant_id": clean_tenant,
            "user_id": user_id,
            "original_filename": original_filename,
            "source_lang": source_lang,
            "target_langs": targets,
            "book_context": book_context,
            "module": module,
            "job_type": job_type,
            "status": "running",
            "is_paused": False,
            "is_cancelled": False,
            "skip_grammar": False,
            "worker_count": int((runner_kwargs or {}).get("max_workers") or 2),
            "fraction": 0.0,
            "stage_num": 1,
            "stage_total": 5 if len(targets) >= 1 else 4,
            "completed_count": 0,
            "total_count": 0,
            "translated_pages_count": 0,
            "current_lang": targets[0] if targets else "",
            "language_status": {t: ("running" if idx == 0 else "pending") for idx, t in enumerate(targets)},
            "recent_events": [f"[{now_iso[11:19]}] Started conversion for {', '.join(targets)}"],
            "message": "Starting background conversion...",
            "started_at": now_iso,
            "updated_at": now_iso,
            "finished_at": None,
            "elapsed_seconds": 0.0,
            "eta_seconds": None,
            "completed_pages": {},
            "completed_pages_by_lang": {},
            "page_states": {},
            "grammar_summary": {
                "pages_checked": 0,
                "total_corrections": 0,
                "reverted_pages": 0,
                "rules_counts": {},
            },
            "result_bundle": None,
            "error_message": None,
            "thread_record_id": rec_id,
            "_started_mono": now_mono,
            "_last_activity_mono": now_mono,
        }

        with self._lock:
            prev_rec = self._jobs.get(key)
            if isinstance(prev_rec, dict) and prev_rec.get("completed_pages"):
                state["completed_pages"] = dict(prev_rec.get("completed_pages") or {})
                state["completed_pages_by_lang"] = dict(prev_rec.get("completed_pages_by_lang") or {})
                state["page_states"] = dict(prev_rec.get("page_states") or {})
                state["fraction"] = float(prev_rec.get("fraction") or 0.0)
                state["completed_count"] = int(prev_rec.get("completed_count") or 0)
                state["total_count"] = int(prev_rec.get("total_count") or 0)
                state["translated_pages_count"] = int(prev_rec.get("translated_pages_count") or 0)
            self._jobs[key] = state
            self._controllers[key] = controller
            if job_coordinator is not None:
                self._coordinators[key] = job_coordinator
            if key not in self._order:
                self._order.append(key)
            self._prune_if_needed()
            self._persist_manifest(state)
            self._mirror_durable_progress(
                clean_job_id,
                status="RUNNING",
                progress_percent=round(float(state.get("fraction") or 0.0) * 100.0, 2),
                current_stage_label=state["message"],
                event_type="status",
                event_message=f"Started conversion for {', '.join(targets)}",
                event_payload={"status": "RUNNING"},
            )

        def _on_event(ev: Any) -> None:
            now_m = time.monotonic()
            with self._lock:
                st_rec = self._jobs.get(key)
                if st_rec is not state:
                    return
                st_rec["_last_activity_mono"] = now_m
                # Monotonic sync: never let a late progress event overwrite STOPPING / CANCELLED
                if st_rec.get("status") in ("stopping", "cancelled", "completed", "failed") or controller.is_cancelled:
                    return
                elapsed = max(0.0, now_m - st_rec["_started_mono"])
                st_rec["elapsed_seconds"] = round(elapsed, 2)
                st_rec["updated_at"] = _iso_now()
                kind = getattr(ev, "kind", "progress")
                if kind == "progress":
                    frac = float(getattr(ev, "fraction", st_rec["fraction"]))
                    msg = str(getattr(ev, "message", st_rec["message"]))
                    st_num = int(getattr(ev, "stage_num", st_rec["stage_num"]))
                    st_tot = int(getattr(ev, "stage_total", st_rec["stage_total"]))
                    st_rec["fraction"] = max(0.0, min(1.0, frac))
                    st_rec["message"] = msg
                    st_rec["stage_num"] = st_num
                    st_rec["stage_total"] = st_tot
                    comp_val = getattr(ev, "completed_pages", None)
                    if comp_val is None:
                        comp_val = getattr(ev, "completed", st_rec.get("completed_count", 0))
                    tot_val = getattr(ev, "total_pages", None)
                    if tot_val is None:
                        tot_val = getattr(ev, "total", st_rec.get("total_count", 0))
                    st_rec["completed_count"] = int(comp_val or 0)
                    st_rec["total_count"] = int(tot_val or 0)

                    # Track per-language progress from "Language X of Y: ..." stage messages
                    m_lang = re.search(r"Language\s+(\d+)\s+of\s+(\d+)", msg)
                    if m_lang and targets:
                        l_idx = max(0, min(len(targets) - 1, int(m_lang.group(1)) - 1))
                        st_rec["current_lang"] = targets[l_idx]
                        lang_st = st_rec.setdefault("language_status", {})
                        for i_t, t_code in enumerate(targets):
                            if i_t < l_idx:
                                lang_st[t_code] = "done"
                            elif i_t == l_idx:
                                lang_st[t_code] = "running"
                            else:
                                lang_st[t_code] = "pending"

                    ev_log = st_rec.setdefault("recent_events", [])
                    stamp = st_rec["updated_at"][11:19]
                    entry = f"[{stamp}] {msg}"
                    if not ev_log or ev_log[-1] != entry:
                        ev_log.append(entry)
                        if len(ev_log) > 8:
                            del ev_log[:-8]
                    if 0.02 < frac < 0.999:
                        st_rec["eta_seconds"] = round(max(0.0, elapsed * (1.0 - frac) / frac), 1)
                    else:
                        st_rec["eta_seconds"] = 0.0 if frac >= 0.999 else None

                    p_num = getattr(ev, "page_number", None)
                    if p_num is not None:
                        p_int = int(p_num)
                        cur_lg = st_rec.get("current_lang") or (targets[0] if targets else "tgt")
                        lang_bucket = st_rec.setdefault("completed_pages_by_lang", {}).setdefault(cur_lg, {})
                        page_defaults = {
                            "page_number": p_int,
                            "original_text": "",
                            "translated_text": "",
                            "stage": st_num,
                            "width_pt": 595.0,
                            "height_pt": 842.0,
                            "alignment": "right" if cur_lg in ("urd", "ara") else (dominant_alignment or "justify"),
                            "font_size": 11.5,
                            "line_spacing": 1.5,
                            "margin_preset": "normal",
                        }
                        existing = st_rec["completed_pages"].setdefault(p_int, dict(page_defaults))
                        existing_lg = lang_bucket.setdefault(p_int, dict(page_defaults))
                        orig_full = getattr(ev, "original_text_full", None)
                        trans_full = getattr(ev, "translated_text_full", None)
                        orig_t = orig_full if orig_full is not None else getattr(ev, "original_text", None)
                        trans_t = trans_full if trans_full is not None else getattr(ev, "translated_text", None)
                        if orig_t is not None:
                            existing["original_text"] = orig_t
                            existing_lg["original_text"] = orig_t
                        if trans_t is not None:
                            existing["translated_text"] = trans_t
                            existing_lg["translated_text"] = trans_t
                        existing["stage"] = st_num
                        existing_lg["stage"] = st_num
                        # Phase 21: Per-page stage ledger & live Grammar Check report
                        ps_map = st_rec.setdefault("page_states", {})
                        p_state = ps_map.setdefault(
                            p_int,
                            {
                                "page_number": p_int,
                                "stage_status": {1: "pending", 2: "pending", 3: "pending", 4: "pending", 5: "pending"},
                                "stage_ms": {},
                                "grammar_report": None,
                            },
                        )
                        for s_i in range(1, min(6, st_num + 1)):
                            p_state["stage_status"][s_i] = "done"
                        st_ms = getattr(ev, "stage_elapsed_ms", None)
                        if st_ms is not None:
                            p_state["stage_ms"][st_num] = round(float(st_ms), 1)
                        w_cnt = getattr(ev, "worker_count", None)
                        if w_cnt is not None:
                            st_rec["worker_count"] = int(w_cnt)
                        g_rep = getattr(ev, "grammar_report", None)
                        if isinstance(g_rep, dict):
                            prev_g = p_state.get("grammar_report")
                            p_state["grammar_report"] = dict(g_rep)
                            existing["grammar_report"] = dict(g_rep)
                            existing_lg["grammar_report"] = dict(g_rep)
                            if prev_g is None:
                                g_sum = st_rec.setdefault(
                                    "grammar_summary",
                                    {"pages_checked": 0, "total_corrections": 0, "reverted_pages": 0, "rules_counts": {}},
                                )
                                g_sum["pages_checked"] = int(g_sum.get("pages_checked", 0)) + 1
                                g_sum["total_corrections"] = int(g_sum.get("total_corrections", 0)) + int(
                                    g_rep.get("corrections_count", 0)
                                )
                                if g_rep.get("safety_status") == "reverted":
                                    g_sum["reverted_pages"] = int(g_sum.get("reverted_pages", 0)) + 1
                                r_counts = g_sum.setdefault("rules_counts", {})
                                for rk in (g_rep.get("applied_rules") or []):
                                    r_counts[rk] = int(r_counts.get(rk, 0)) + 1
                        st_rec["translated_pages_count"] = sum(
                            1
                            for _lg_pages in st_rec["completed_pages_by_lang"].values()
                            for _pg in _lg_pages.values()
                            if str(_pg.get("translated_text") or "").strip()
                        )
                        st_rec["completed_counts_by_lang"] = {
                            str(_lg_k): len(_lg_v)
                            for _lg_k, _lg_v in st_rec["completed_pages_by_lang"].items()
                        }
                        if int(st_rec.get("total_count") or 0) > 0:
                            st_rec["book_total_pages"] = max(
                                int(st_rec.get("book_total_pages") or 0),
                                int(st_rec.get("total_count") or 0),
                            )
                        try:
                            self._page_store.save_page(clean_tenant, clean_job_id, p_int, existing)
                            self._persist_manifest(st_rec)
                        except Exception as _sil_exc:
                            from services.runtime_incident_store import record_runtime_incident as _rec_inc
                            _rec_inc("services.background_job_runner", "_on_event_L772", _sil_exc, severity="debug")
                        self._mirror_durable_progress(
                            clean_job_id,
                            progress_percent=round(st_rec["fraction"] * 100.0, 2),
                            completed_units=int(st_rec.get("completed_count") or len(st_rec["completed_pages"])),
                            total_units=int(st_rec.get("total_count") or 0),
                            current_stage_label=msg,
                            eta_seconds=st_rec.get("eta_seconds"),
                            checkpoint_data={
                                "last_page": p_int,
                                "stage_num": st_num,
                                "completed_pages": sorted(int(k) for k in st_rec["completed_pages"].keys()),
                                "current_lang": cur_lg,
                            },
                            event_type="page_done",
                            event_message=msg,
                            event_payload={"page_number": p_int, "stage_num": st_num, "fraction": st_rec["fraction"]},
                        )
                    else:
                        self._mirror_durable_progress(
                            clean_job_id,
                            progress_percent=round(st_rec["fraction"] * 100.0, 2),
                            completed_units=int(st_rec.get("completed_count") or 0),
                            total_units=int(st_rec.get("total_count") or 0),
                            current_stage_label=msg,
                            eta_seconds=st_rec.get("eta_seconds"),
                            event_type="progress",
                            event_message=msg,
                            event_payload={"stage_num": st_num, "fraction": st_rec["fraction"]},
                        )
                    reg.update_thread(rec_id, status="running", stage=msg)

        call_kwargs = dict(runner_kwargs or {})
        try:
            sig = inspect.signature(runner_fn)
            if "controller" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                call_kwargs.setdefault("controller", controller)
        except Exception as _sil_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("services.background_job_runner", "start_job_L812", _sil_exc, severity="debug")

        def _owns_job() -> bool:
            """False once the job was taken away from this worker (stalled or force-stopped) or restarted."""
            return not state.get("_abandoned") and self._jobs.get(key) in (None, state)

        def _worker() -> None:
            cur_t = threading.current_thread()
            reg.update_thread(
                rec_id,
                status="running",
                stage="Running background conversion",
                thread_id=cur_t.ident,
                thread_name=cur_t.name,
            )
            slot_released = False
            try:
                set_ai_job_owner(clean_tenant, clean_user)
                bundle = runner_fn(
                    event_cb=_on_event,
                    thread_registry=reg,
                    thread_record_id=rec_id,
                    **call_kwargs,
                )
                # Core Indian-Language Phase B: Unload Translator RAM -> 100% Grammar + Alignment + Human SOV Polish
                # + Auto-Heal Quality Gate + Post-Refinement Exact Artifact Rebuild & Scorecard
                _core_ref_summary = ""
                _ref_warning = ""
                if enable_core_indic_refinement and isinstance(bundle, dict) and not controller.is_cancelled:
                    try:
                        from exporters.format_writers import render_structured_document
                        from services.first_time_right_gate import build_first_time_right_scorecard
                        from services.indic_model_orchestrator import run_indic_core_refinement_pass

                        def _on_ref_progress(frac: float, msg: str) -> None:
                            new_msg = f"🇮🇳 Final Quality Certification: {msg}"
                            with self._lock:
                                if not _owns_job():
                                    return
                                sr = self._jobs.get(key)
                                if sr is not None:
                                    sr["_last_activity_mono"] = time.monotonic()
                                    prev_frac = float(sr.get("fraction") or 0.96)
                                    # Monotonic progress: NEVER drop backward (e.g. 99.5% -> 96%)!
                                    sr["fraction"] = min(0.998, max(prev_frac, 0.96 + 0.038 * float(frac)))
                                    sr["message"] = new_msg
                                    sr["updated_at"] = _iso_now()
                                    cur_pct = round(float(sr["fraction"]) * 100.0, 2)
                                else:
                                    cur_pct = round(min(99.8, 96.0 + 3.8 * float(frac)), 2)
                            self._mirror_durable_progress(
                                clean_job_id,
                                status="RUNNING",
                                progress_percent=cur_pct,
                                current_stage_label=new_msg,
                            )

                        lang_bundles = (
                            [lb for lb in bundle["languages"].values() if isinstance(lb, dict)]
                            if isinstance(bundle.get("languages"), dict)
                            else ([bundle] if isinstance(bundle.get("pages"), list) else [])
                        )
                        _src_raw = call_kwargs.get("file_bytes") or call_kwargs.get("raw_bytes")
                        scores_ach: List[str] = []
                        for lb in lang_bundles:
                            _prev_art = lb.get("exact_copy_artifact")
                            _prev_is_exact = bool(
                                isinstance(_prev_art, dict)
                                and _prev_art.get("bytes")
                                and (
                                    _prev_art.get("preserved_original_format")
                                    or int(_prev_art.get("preserved_images") or 0) > 0
                                    or int(_prev_art.get("translated_images_count") or 0) > 0
                                    or str(_prev_art.get("format_ext") or "").lower()
                                    in (".jpg", ".jpeg", ".png", ".pptx", ".xlsx", ".epub", ".docx", ".pdf")
                                )
                            )
                            # When an exact-format deliverable (.docx/.pdf/.pptx/.xlsx/.epub/.png) was ALREADY
                            # built and released to Book Library in Stage 5, skip redundant post-release LLM
                            # re-generation passes (`skip_llm=True` -> <0.4s deterministic certification + RAM unload).
                            r_out = run_indic_core_refinement_pass(
                                lb,
                                model_mgr=model_mgr,
                                grammar_model_name=grammar_model_name,
                                dominant_alignment=dominant_alignment,
                                skip_llm=_prev_is_exact,
                                progress_cb=_on_ref_progress,
                                cancel_check=controller.is_cancelled_fn,
                            )
                            if r_out.get("cancelled") or controller.is_cancelled:
                                break
                            _changed_any = bool(
                                r_out.get("grammar_changed")
                                or r_out.get("humanized_pages")
                                or r_out.get("auto_healed_pages")
                            )
                            if _changed_any and not _prev_is_exact and isinstance(lb.get("pages"), list) and lb["pages"]:
                                try:
                                    _fmt_ext = str(
                                        (_prev_art or {}).get("format_ext")
                                        or Path(original_filename).suffix
                                        or ".pdf"
                                    ).lstrip(".").lower()
                                    if _fmt_ext in ("txt", "md", "html"):
                                        _rebuilt = render_structured_document(
                                            lb["pages"],
                                            output_format=_fmt_ext,
                                            target_lang=str(lb.get("target_lang") or "hin"),
                                            doc_stem=Path(original_filename).stem or "translated_book",
                                            source_pdf_path=lb.get("input_pdf_path"),
                                        )
                                        if isinstance(_rebuilt, dict) and _rebuilt.get("bytes"):
                                            lb["exact_copy_artifact"] = {
                                                **(_prev_art if isinstance(_prev_art, dict) else {}),
                                                **_rebuilt,
                                                "rebuilt_after_refinement": True,
                                            }
                                except Exception as _save_art_exc:
                                    from services.runtime_incident_store import record_runtime_incident
                                    record_runtime_incident("services.background_job_runner", "save_final_artifact", _save_art_exc, context=clean_job_id, severity="error")

                            # Attach First-Time-Right Publication Scorecard (Diagram parity + Unicode + Naturalness)
                            _cur_art = lb.get("exact_copy_artifact") if isinstance(lb.get("exact_copy_artifact"), dict) else {}
                            _sc_card = build_first_time_right_scorecard(
                                lb,
                                source_bytes=bytes(_src_raw) if isinstance(_src_raw, (bytes, bytearray)) else None,
                                output_bytes=bytes(_cur_art["bytes"]) if isinstance(_cur_art.get("bytes"), (bytes, bytearray)) else None,
                                ext=str(_cur_art.get("format_ext") or Path(original_filename).suffix or ".pdf"),
                                target_lang=str(lb.get("target_lang") or "hin"),
                            )
                            lb["first_time_right_scorecard"] = _sc_card
                            scores_ach.append(f"{_sc_card['overall_score']}/100 ({_sc_card['overall_grade']})")
                        if scores_ach:
                            _core_ref_summary = f" · First-Time-Right Score: {', '.join(scores_ach)}"
                    except Exception as _ref_exc:
                        from services.runtime_incident_store import record_runtime_incident
                        record_runtime_incident("services.background_job_runner", "phase_b_refinement", _ref_exc, context=original_filename, severity="warning")
                        _core_ref_summary = ""
                        _ref_warning = f"Refinement warning: {str(_ref_exc)[:160]}"

                now_m = time.monotonic()
                with self._lock:
                    st_rec = state if _owns_job() else None
                    if st_rec is not None:
                        st_rec["status"] = "completed"
                        st_rec["fraction"] = 1.0
                        st_rec["stage_num"] = 6
                        st_rec["eta_seconds"] = 0.0
                        st_rec["refinement_warning"] = _ref_warning
                        if _ref_warning:
                            st_rec["message"] = f"Translation complete (partial refinement notice: {_ref_warning})"
                        else:
                            st_rec["message"] = (
                                _untranslated_notice(bundle)
                                or _studio_notice(bundle)
                                or f"Translation complete — ready for your review{_core_ref_summary}."
                            )
                        st_rec["language_status"] = {t: "done" for t in targets}
                        st_rec["finished_at"] = _iso_now()
                        st_rec["updated_at"] = st_rec["finished_at"]
                        st_rec["elapsed_seconds"] = round(max(0.0, now_m - st_rec["_started_mono"]), 2)
                        st_rec["result_bundle"] = bundle
                        # Populate completed_pages from final bundle for full text fidelity
                        final_pages = []
                        if isinstance(bundle, dict):
                            if "pages" in bundle and isinstance(bundle["pages"], list):
                                final_pages = bundle["pages"]
                            elif "languages" in bundle and isinstance(bundle["languages"], dict) and targets:
                                first_lb = bundle["languages"].get(targets[0]) or next(iter(bundle["languages"].values()), None)
                                if isinstance(first_lb, dict):
                                    final_pages = first_lb.get("pages", [])
                                for _lg_code, _lb in bundle["languages"].items():
                                    if isinstance(_lb, dict):
                                        st_rec.setdefault("completed_pages_by_lang", {})[_lg_code] = {
                                            int(fp.get("page_number", idx + 1)): dict(fp)
                                            for idx, fp in enumerate(_lb.get("pages", []))
                                        }
                        for fp in final_pages:
                            pn = int(fp.get("page_number", 0))
                            if pn > 0:
                                prev_pg = st_rec["completed_pages"].get(pn)
                                merged_pg = {**(prev_pg if isinstance(prev_pg, dict) else {}), **dict(fp)}
                                st_rec["completed_pages"][pn] = merged_pg
                                try:
                                    self._page_store.save_page(clean_tenant, clean_job_id, pn, merged_pg)
                                except Exception as _save_art_exc:
                                    from services.runtime_incident_store import record_runtime_incident
                                    record_runtime_incident("services.background_job_runner", "save_final_artifact", _save_art_exc, context=clean_job_id, severity="error")
                        st_rec["translated_pages_count"] = max(
                            st_rec.get("translated_pages_count", 0),
                            len(final_pages),
                        )
                        self._persist_manifest(st_rec)
                        if self._durable_store is not None:
                            art = None
                            if isinstance(bundle, dict):
                                art = bundle.get("exact_copy_artifact")
                                if not isinstance(art, dict) and isinstance(bundle.get("languages"), dict):
                                    for _lb in bundle["languages"].values():
                                        if isinstance(_lb, dict) and isinstance(_lb.get("exact_copy_artifact"), dict):
                                            art = _lb["exact_copy_artifact"]
                                            break
                            if isinstance(art, dict) and isinstance(art.get("bytes"), (bytes, bytearray)) and art["bytes"]:
                                try:
                                    self._durable_store.save_final_artifact(
                                        clean_job_id,
                                        data=bytes(art["bytes"]),
                                        filename=str(art.get("filename") or f"translated_{original_filename}"),
                                        mime=str(art.get("mime") or "application/octet-stream"),
                                    )
                                except Exception as _save_art_exc:
                                    from services.runtime_incident_store import record_runtime_incident
                                    record_runtime_incident("services.background_job_runner", "save_final_artifact", _save_art_exc, context=clean_job_id, severity="error")
                        self._mirror_durable_progress(
                            clean_job_id,
                            status="COMPLETED",
                            progress_percent=100.0,
                            completed_units=max(int(st_rec.get("completed_count") or 0), len(final_pages)),
                            total_units=max(int(st_rec.get("total_count") or 0), len(final_pages)),
                            current_stage_label=st_rec["message"],
                            eta_seconds=0.0,
                            checkpoint_data={
                                "completed_pages": sorted(int(k) for k in st_rec["completed_pages"].keys()),
                                "finished": True,
                            },
                            event_type="completed",
                            event_message=st_rec["message"],
                            event_payload={"status": "COMPLETED", "pages": len(final_pages)},
                        )
                reg.complete_thread(rec_id, stage="Background conversion complete", auth_db=auth_db)
                if job_coordinator is not None and _owns_job():
                    try:
                        job_coordinator.release_job_slot(
                            clean_job_id,
                            clean_tenant,
                            status="completed",
                        )
                        slot_released = True
                    except Exception as _sil_exc:
                        from services.runtime_incident_store import record_runtime_incident as _rec_inc
                        _rec_inc("services.background_job_runner", "_worker_L1051", _sil_exc, severity="debug")
            except JobCancelledByUser:
                now_m = time.monotonic()
                with self._lock:
                    st_rec = state if _owns_job() else None
                    if st_rec is not None:
                        st_rec["status"] = "cancelled"
                        st_rec["is_paused"] = False
                        st_rec["is_cancelled"] = True
                        st_rec["eta_seconds"] = None
                        done_n = len(st_rec.get("completed_pages") or {})
                        st_rec["message"] = f"Stopped by user — preserved {done_n} completed page(s)."
                        st_rec["finished_at"] = _iso_now()
                        st_rec["updated_at"] = st_rec["finished_at"]
                        st_rec["elapsed_seconds"] = round(max(0.0, now_m - st_rec["_started_mono"]), 2)
                        self._persist_manifest(st_rec)
                        self._mirror_durable_progress(
                            clean_job_id,
                            status="STOPPED",
                            current_stage_label=st_rec["message"],
                            event_type="status",
                            event_message=st_rec["message"],
                            event_payload={"status": "STOPPED", "preserved_pages": done_n},
                        )
                reg.complete_thread(rec_id, stage="Cancelled by user (partial pages preserved)", auth_db=auth_db)
                if job_coordinator is not None and _owns_job():
                    try:
                        job_coordinator.release_job_slot(
                            clean_job_id,
                            clean_tenant,
                            status="cancelled",
                        )
                        slot_released = True
                    except Exception as _sil_exc:
                        from services.runtime_incident_store import record_runtime_incident as _rec_inc
                        _rec_inc("services.background_job_runner", "_worker_L1085", _sil_exc, severity="debug")
            except BaseException as exc:  # a SystemExit here would leave the job "running" forever
                safe_err = sanitize_error_message(exc)
                now_m = time.monotonic()
                with self._lock:
                    st_rec = state if _owns_job() else None
                    if st_rec is not None:
                        st_rec["status"] = "failed"
                        st_rec["eta_seconds"] = None
                        st_rec["message"] = f"Failed: {safe_err}"
                        st_rec["error_message"] = safe_err
                        st_rec["finished_at"] = _iso_now()
                        st_rec["updated_at"] = st_rec["finished_at"]
                        st_rec["elapsed_seconds"] = round(max(0.0, now_m - st_rec["_started_mono"]), 2)
                        self._persist_manifest(st_rec)
                        self._mirror_durable_progress(
                            clean_job_id,
                            status="FAILED",
                            current_stage_label=st_rec["message"],
                            error_details=safe_err,
                            event_type="error",
                            event_message=safe_err,
                            event_payload={"status": "FAILED"},
                        )
                reg.fail_thread(rec_id, exc, auth_db=auth_db)
                if job_coordinator is not None and _owns_job():
                    try:
                        job_coordinator.release_job_slot(
                            clean_job_id,
                            clean_tenant,
                            status="failed",
                            error_message=safe_err,
                        )
                        slot_released = True
                    except Exception as _sil_exc:
                        from services.runtime_incident_store import record_runtime_incident as _rec_inc
                        _rec_inc("services.background_job_runner", "_worker_L1120", _sil_exc, severity="debug")
            finally:
                if job_coordinator is not None and not slot_released and _owns_job():
                    try:
                        job_coordinator.release_job_slot(
                            clean_job_id,
                            clean_tenant,
                            status="failed",
                            error_message="Job terminated unexpectedly.",
                        )
                    except Exception as _sil_exc:
                        from services.runtime_incident_store import record_runtime_incident as _rec_inc
                        _rec_inc("services.background_job_runner", "_worker_L1131", _sil_exc, severity="debug")
                call_kwargs.clear()  # holds the uploaded file
                self._drop_saved_bytes_of_older_results()
                release_process_memory()
                self._dispatch_next_queued_job()

        thread = threading.Thread(target=_worker, name=f"bg-conv-{clean_job_id[:8]}", daemon=True)
        with self._lock:
            self._threads[key] = thread
        try:
            thread.start()
        except RuntimeError as exc:  # the system is out of threads
            self._fail_unstarted_job(key, exc, job_coordinator)
            raise
        return clean_job_id

    def _fail_unstarted_job(self, key: Tuple[str, str], exc: BaseException, job_coordinator: Optional[Any]) -> None:
        """Records why a job could not start and frees the server slot it may already hold."""
        safe_err = sanitize_error_message(exc)
        with self._lock:
            rec = self._jobs.get(key)
            if rec is not None:
                rec["status"] = "failed"
                rec["message"] = f"Failed: {safe_err}"
                rec["error_message"] = safe_err
                rec["finished_at"] = rec["updated_at"] = _iso_now()
                self._persist_manifest(rec)
            self._mirror_durable_progress(
                key[1],
                status="FAILED",
                current_stage_label=f"Could not start: {safe_err}",
                error_details=safe_err,
                event_type="error",
                event_message=safe_err,
                event_payload={"status": "FAILED"},
            )
        if job_coordinator is not None:
            job_coordinator.release_job_slot(key[1], key[0], status="failed", error_message=safe_err)

    def _drop_saved_bytes_of_older_results(self) -> None:
        """Keeps the newest finished book fully in memory; older ones are read back from disk when opened."""
        with self._lock:
            finished = [
                rec
                for rec in (self._jobs.get(key) for key in reversed(self._order))
                if rec is not None and rec.get("result_bundle") is not None
            ]
            finished.sort(key=lambda rec: str(rec.get("finished_at") or ""), reverse=True)
            for rec in finished[1:]:
                rec["result_bundle"] = without_bytes_saved_on_disk(rec["result_bundle"])

    def _renumber_queue_locked(self) -> None:
        for idx, item in enumerate(self._pending_queue, start=1):
            rec = self._jobs.get(item["key"])
            if rec is not None and rec.get("status") == "queued":
                rec["queue_position"] = idx
                rec["message"] = (
                    f"⏳ You are #{idx} in the server queue — your conversion will start "
                    "automatically the moment resources free up."
                )
                rec["updated_at"] = _iso_now()

    def _dispatch_next_queued_job(self) -> Optional[str]:
        """Starts the longest-waiting job if a slot is free. A job that cannot start is failed, not retried."""
        with self._dispatch_lock:
            while True:
                with self._lock:
                    if not self._pending_queue:
                        return None
                    next_item = self._pending_queue.pop(0)
                    key = next_item["key"]
                    self._dispatching.add(key)
                try:
                    started = self.start_job(**next_item["kwargs"], from_queue=True)
                    with self._lock:
                        self._renumber_queue_locked()
                    return started
                except Exception as exc:
                    if type(exc).__name__ == "JobBusyError":
                        with self._lock:
                            self._pending_queue.insert(0, next_item)
                        return None
                    self._fail_unstarted_job(key, exc, next_item["kwargs"].get("job_coordinator"))
                finally:
                    with self._lock:
                        self._dispatching.discard(key)

    # ------------------------------------------------------------------
    # Watchdog: ends hung jobs, keeps the queue moving, frees an idle model
    # ------------------------------------------------------------------

    def start_watchdog(
        self,
        *,
        model_mgr: Optional[Any] = None,
        interval_seconds: float = WATCHDOG_INTERVAL_SECONDS,
    ) -> bool:
        """Starts the background sweep once per process. Returns False if it is already running."""
        with self._lock:
            if self._watchdog_thread is not None and self._watchdog_thread.is_alive():
                return False
            self._watchdog_stop.clear()

            def _loop() -> None:
                while not self._watchdog_stop.wait(interval_seconds):
                    try:
                        self.sweep_stalled_work(model_mgr=model_mgr)
                    except Exception as exc:
                        from services.runtime_incident_store import record_runtime_incident
                        record_runtime_incident("services.background_job_runner", "watchdog_sweep", exc, severity="error")

            self._watchdog_thread = threading.Thread(target=_loop, name="bg-job-watchdog", daemon=True)
            self._watchdog_thread.start()
            return True

    def stop_watchdog(self) -> None:
        self._watchdog_stop.set()

    def sweep_stalled_work(self, *, model_mgr: Optional[Any] = None) -> Dict[str, Any]:
        """One watchdog pass, needed because nothing else runs when no browser is open."""
        now = time.monotonic()
        stall_minutes = _minutes_from_env("LOCALAI_JOB_STALL_MINUTES", DEFAULT_STALL_MINUTES)
        stalled: List[Tuple[str, str]] = []
        stuck_stopping: List[Tuple[str, str]] = []
        working: List[str] = []
        with self._lock:
            for key, rec in self._jobs.items():
                thread = self._threads.get(key)
                if thread is None or not thread.is_alive():
                    continue
                if rec.get("status") == "stopping":
                    if now - float(rec.get("stopping_since_mono") or now) >= STOPPING_GRACE_SECONDS:
                        stuck_stopping.append(key)
                elif rec.get("status") in _WORKING_STATUSES:
                    if stall_minutes > 0 and now - self._last_sign_of_life(key, rec) >= stall_minutes * 60.0:
                        stalled.append(key)
                    elif now - rec.get("_heartbeat_mono", float("-inf")) >= HEARTBEAT_SECONDS:
                        rec["_heartbeat_mono"] = now
                        working.append(key[1])
        # Building a PDF reports nothing for a long time. Without this, a deployment takes the job for a leftover
        # of an earlier crash and restarts the app in the middle of it.
        for job_id in working:
            self._mirror_durable_progress(job_id)
        for key in stuck_stopping:
            self.force_release_stopping_job(key[0], key[1], model_mgr=model_mgr)
        for key in stalled:
            self._fail_stalled_job(key, stall_minutes)
        started = self._dispatch_next_queued_job()
        return {
            "stalled": [job_id for _tenant, job_id in stalled],
            "released": [job_id for _tenant, job_id in stuck_stopping],
            "started": started,
            "model_unloaded": self._unload_idle_model(model_mgr),
        }

    def _last_sign_of_life(self, key: Tuple[str, str], rec: Dict[str, Any]) -> float:
        """Latest progress report, or latest time the worker checked for Pause/Stop between two units of work."""
        controller = self._controllers.get(key)
        return max(
            float(rec.get("_last_activity_mono") or 0.0),
            controller.last_checked_mono if controller is not None else 0.0,
        )

    def _fail_stalled_job(self, key: Tuple[str, str], stall_minutes: float) -> None:
        reason = (
            f"Stopped automatically: no progress for {stall_minutes:g} minutes. "
            "Completed pages are saved. Press Retry to continue."
        )
        with self._lock:
            rec = self._jobs.get(key)
            if rec is None or rec.get("status") not in _WORKING_STATUSES:
                return
            rec["_abandoned"] = True
            rec["status"] = "failed"
            rec["eta_seconds"] = None
            rec["message"] = reason
            rec["error_message"] = reason
            rec["finished_at"] = rec["updated_at"] = _iso_now()
            controller = self._controllers.get(key)
            coordinator = self._coordinators.pop(key, None)
            self._persist_manifest(rec)
            self._mirror_durable_progress(
                key[1],
                status="FAILED",
                current_stage_label=reason,
                error_details=reason,
                event_type="error",
                event_message=reason,
                event_payload={"status": "FAILED", "stalled": True},
            )
        # A thread cannot be killed, but this stops its subprocesses, and a paid GPU server
        # shuts down as soon as the worker next checks for cancellation.
        if controller is not None:
            controller.cancel()
        if coordinator is not None:
            coordinator.release_job_slot(key[1], key[0], status="failed", error_message=reason)
        from services.runtime_incident_store import record_runtime_incident
        record_runtime_incident(
            "services.background_job_runner", "stalled_job", TimeoutError(reason), context=key[1], severity="error"
        )

    def _unload_idle_model(self, model_mgr: Optional[Any]) -> bool:
        """Frees the translation model once nothing has needed it for a while. The next job loads it again."""
        now = time.monotonic()
        if self.list_live_job_ids():
            self._last_busy_mono = now
            return False
        idle_minutes = _minutes_from_env("LOCALAI_MODEL_IDLE_UNLOAD_MINUTES", DEFAULT_MODEL_IDLE_MINUTES)
        if model_mgr is None or idle_minutes <= 0 or model_mgr.active_translator is None:
            return False
        if now - max(self._last_busy_mono, model_mgr.last_used_mono) < idle_minutes * 60.0:
            return False
        if not INDICTRANS2_LOCK.acquire(blocking=False):
            return False  # a translation outside the job queue is using it
        try:
            model_mgr.unload_active_model()
        finally:
            INDICTRANS2_LOCK.release()
        release_process_memory()
        return True

    def get_live_job_ids(self) -> set[str]:
        """Returns the job_ids that have a live worker thread or are waiting in the queue."""
        return set(self.list_live_job_ids())

    def get_queue_summary(self) -> Dict[str, Any]:
        """Privacy-safe live summary of active/queued jobs and elastic resource allocation."""
        from services.elastic_resource_scheduler import compute_elastic_allocation

        with self._lock:
            active_n = sum(1 for j in self._jobs.values() if j.get("status") in ("running", "pausing", "resuming"))
            queued_n = len(self._pending_queue)
        alloc = compute_elastic_allocation(active_jobs_count=active_n, queued_jobs_count=queued_n)
        return {
            "active_count": active_n,
            "queued_count": queued_n,
            "allocation": alloc,
        }

    def _public_snapshot(
        self,
        rec: Dict[str, Any],
        *,
        include_page_bodies: bool = True,
    ) -> Dict[str, Any]:
        snap = {
            k: v
            for k, v in rec.items()
            if not k.startswith("_")
            and (include_page_bodies or k not in ("completed_pages", "completed_pages_by_lang"))
        }
        if rec["status"] in ("running", "pausing", "resuming", "stopping"):
            snap["elapsed_seconds"] = round(max(0.0, time.monotonic() - rec["_started_mono"]), 2)
        comp_keys_set = {int(k) for k in (rec.get("completed_pages") or {}).keys()}
        for dpn in (rec.get("_disk_ready_pages") or []):
            comp_keys_set.add(int(dpn))
        comp_keys = sorted(comp_keys_set)
        snap["completed_page_numbers"] = comp_keys
        snap["completed_pages_count"] = len(comp_keys)
        _by_lang_raw = rec.get("completed_pages_by_lang") or {}
        snap["completed_counts_by_lang"] = {
            str(_lk): len(_lv) for _lk, _lv in _by_lang_raw.items() if isinstance(_lv, dict)
        }
        snap["book_total_pages"] = max(
            int(rec.get("book_total_pages") or 0),
            int(rec.get("total_count") or 0),
            max(snap["completed_counts_by_lang"].values(), default=0),
        )
        snap["released_languages"] = copy.deepcopy(rec.get("released_languages") or {})
        if include_page_bodies:
            snap["completed_pages"] = copy.deepcopy(rec["completed_pages"])
            snap["completed_pages_by_lang"] = copy.deepcopy(_by_lang_raw)
            snap["page_states"] = copy.deepcopy(rec.get("page_states") or {})
        else:
            snap["completed_pages"] = {}
            # Lightweight page_states: strip heavy HTML diff blobs from 2s polling snapshots
            light_ps: Dict[int, Dict[str, Any]] = {}
            for pn, ps in (rec.get("page_states") or {}).items():
                gp = ps.get("grammar_report")
                light_gp = None
                if isinstance(gp, dict):
                    light_gp = {
                        "corrections_count": int(gp.get("corrections_count", 0)),
                        "safety_status": gp.get("safety_status", "passed"),
                        "applied_rules": list(gp.get("applied_rules") or [])[:6],
                        "rule_family": gp.get("rule_family", ""),
                        "elapsed_ms": gp.get("elapsed_ms", 0),
                        "has_diff": bool(gp.get("diff_html")),
                    }
                light_ps[int(pn)] = {
                    "page_number": int(ps.get("page_number", pn)),
                    "stage_status": dict(ps.get("stage_status") or {}),
                    "stage_ms": dict(ps.get("stage_ms") or {}),
                    "grammar_report": light_gp,
                }
            snap["page_states"] = light_ps
        snap["grammar_summary"] = copy.deepcopy(rec.get("grammar_summary") or {})
        return snap

    @staticmethod
    def _matches_user(rec: Dict[str, Any], user_id: Optional[str]) -> bool:
        if user_id is None or not str(user_id).strip():
            return True
        return str(rec.get("user_id") or "").strip() == str(user_id).strip()

    def has_live_worker(self, tenant_id: str, job_id: str) -> bool:
        """Returns True iff a live worker thread or active in-memory queue slot exists for `(tenant_id, job_id)`."""
        key = (str(tenant_id or "").strip(), str(job_id or "").strip())
        if not key[0] or not key[1]:
            return False
        with self._lock:
            t = self._threads.get(key)
            if t is not None and t.is_alive():
                return True
            return key in self._dispatching or any(item.get("key") == key for item in self._pending_queue)

    def list_live_job_ids(self, tenant_id: Optional[str] = None) -> List[str]:
        """Returns all job_ids that currently have an alive worker thread or active FIFO queue slot."""
        clean_tenant = str(tenant_id or "").strip()
        live: List[str] = []
        with self._lock:
            for (t_id, j_id), thr in self._threads.items():
                if clean_tenant and t_id != clean_tenant:
                    continue
                if thr is not None and thr.is_alive():
                    live.append(j_id)
            for t_id, j_id in [*self._dispatching, *(item["key"] for item in self._pending_queue)]:
                if clean_tenant and t_id != clean_tenant:
                    continue
                if j_id and j_id not in live:
                    live.append(j_id)
        return live

    def pause_job(self, tenant_id: str, job_id: str, *, user_id: Optional[str] = None) -> bool:
        """Immediately transitions an active job to PAUSING and signals worker to halt cleanly."""
        key = (str(tenant_id or "").strip(), str(job_id or "").strip())
        with self._lock:
            ctrl = self._controllers.get(key)
            rec = self._jobs.get(key)
            if ctrl is None or rec is None or not self._matches_user(rec, user_id):
                return False
            if rec.get("status") not in ("running", "resuming"):
                return False
            changed = ctrl.pause()
            if changed:
                rec["status"] = "pausing"
                rec["is_paused"] = True
                rec["updated_at"] = _iso_now()
                rec["message"] = "Pausing at active page boundary..."
                rec.setdefault("recent_events", []).append(f"[{rec['updated_at'][11:19]}] ⏸️ Pause requested by user")
                self._persist_manifest(rec)
                self._mirror_durable_progress(
                    key[1],
                    status="PAUSING",
                    current_stage_label=rec["message"],
                    event_type="status",
                    event_message="Pause requested by user",
                    event_payload={"status": "PAUSING"},
                )
            return changed

    def resume_job(self, tenant_id: str, job_id: str, *, user_id: Optional[str] = None) -> bool:
        """Immediately transitions a PAUSING/PAUSED job to RESUMING and unblocks the worker."""
        key = (str(tenant_id or "").strip(), str(job_id or "").strip())
        with self._lock:
            known = self._jobs.get(key)
            owner = (str(known.get("user_id") or ""), str(known.get("module") or "translator")) if known else None
        if owner is not None and not self.may_run(key[0], *owner):
            return False
        with self._lock:
            ctrl = self._controllers.get(key)
            rec = self._jobs.get(key)
            if ctrl is None or rec is None or not self._matches_user(rec, user_id):
                return False
            if rec.get("status") not in ("pausing", "paused"):
                return False
            changed = ctrl.resume()
            if changed:
                rec["status"] = "resuming"
                rec["is_paused"] = False
                rec["updated_at"] = _iso_now()
                rec["message"] = "Resuming from saved page cursor..."
                rec.setdefault("recent_events", []).append(f"[{rec['updated_at'][11:19]}] ▶️ Resumed by user")
                self._persist_manifest(rec)
                self._mirror_durable_progress(
                    key[1],
                    status="RUNNING",
                    current_stage_label=rec["message"],
                    event_type="status",
                    event_message="Resumed by user",
                    event_payload={"status": "RUNNING"},
                )
            return changed

    def cancel_job(self, tenant_id: str, job_id: str, *, user_id: Optional[str] = None) -> bool:
        """
        Immediately transitions job to STOPPING, triggers cooperative + mid-token abort,
        terminates active child subprocesses, and signals JobCoordinator.
        """
        key = (str(tenant_id or "").strip(), str(job_id or "").strip())
        coord_ref = None
        with self._lock:
            ctrl = self._controllers.get(key)
            rec = self._jobs.get(key)
            if rec is None or not self._matches_user(rec, user_id):
                return False
            # Fast-path: cancel a job still waiting in the FIFO Auto-Queue
            if rec.get("status") == "queued" and any(item["key"] == key for item in self._pending_queue):
                self._pending_queue = [item for item in self._pending_queue if item["key"] != key]
                self._renumber_queue_locked()
                rec["status"] = "cancelled"
                rec["is_cancelled"] = True
                rec["queue_position"] = None
                rec["finished_at"] = _iso_now()
                rec["updated_at"] = rec["finished_at"]
                rec["message"] = "Removed from server queue by user."
                self._persist_manifest(rec)
                self._mirror_durable_progress(
                    key[1],
                    status="STOPPED",
                    current_stage_label=rec["message"],
                    event_type="status",
                    event_message="Removed from queue by user",
                    event_payload={"status": "STOPPED"},
                )
                return True
            if ctrl is None:
                return False
            if rec.get("status") not in ("queued", "running", "pausing", "paused", "resuming"):
                return False
            rec["status"] = "stopping"
            rec["stopping_since_mono"] = time.monotonic()
            rec["is_paused"] = False
            rec["is_cancelled"] = True
            rec["updated_at"] = _iso_now()
            rec["message"] = "Stopping conversion & releasing compute resources..."
            rec.setdefault("recent_events", []).append(f"[{rec['updated_at'][11:19]}] ⏹️ Stop requested — aborting active inference")
            coord_ref = self._coordinators.get(key)
            self._persist_manifest(rec)
            self._mirror_durable_progress(
                key[1],
                status="STOPPING",
                current_stage_label=rec["message"],
                event_type="status",
                event_message="Stop requested by user",
                event_payload={"status": "STOPPING"},
            )
        changed = ctrl.cancel()
        if coord_ref is not None:
            try:
                coord_ref.request_cancel(key[1], key[0])
            except Exception as _sil_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                _rec_inc("services.background_job_runner", "cancel_job_L1583", _sil_exc, severity="debug")
        return changed

    def force_release_stopping_job(
        self,
        tenant_id: str,
        job_id: str,
        *,
        user_id: Optional[str] = None,
        model_mgr: Optional[Any] = None,
    ) -> bool:
        """
        Immediately escalates a stuck `stopping` job to `cancelled` (`STOPPED`),
        releases the JobCoordinator slot, and unloads any heavy ML model weights
        so the user is never locked out while a C++ thread unwinds.
        """
        key = (str(tenant_id or "").strip(), str(job_id or "").strip())
        coord_ref = None
        with self._lock:
            rec = self._jobs.get(key)
            if rec is None or not self._matches_user(rec, user_id):
                return False
            rec["_abandoned"] = True
            rec["status"] = "cancelled"
            rec["is_cancelled"] = True
            rec["is_paused"] = False
            rec["finished_at"] = _iso_now()
            rec["updated_at"] = rec["finished_at"]
            rec["message"] = "Stopped & slot released by user."
            coord_ref = self._coordinators.pop(key, None)
            self._persist_manifest(rec)
            self._mirror_durable_progress(
                key[1],
                status="STOPPED",
                current_stage_label=rec["message"],
                event_type="status",
                event_message="Force-released stuck STOPPING slot",
                event_payload={"status": "STOPPED", "force_released": True},
            )
        if coord_ref is not None:
            try:
                coord_ref.release_job_slot(key[1], key[0])
            except Exception as _sil_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                _rec_inc("services.background_job_runner", "force_release_stopping_job_L1626", _sil_exc, severity="debug")
        if model_mgr is not None:
            try:
                if hasattr(model_mgr, "unload_active_model"):
                    model_mgr.unload_active_model()
                elif hasattr(model_mgr, "unload_active"):
                    model_mgr.unload_active()
            except Exception as _sil_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                _rec_inc("services.background_job_runner", "force_release_stopping_job_L1634", _sil_exc, severity="debug")
        release_process_memory()
        self._dispatch_next_queued_job()
        return True

    def set_skip_grammar(self, tenant_id: str, job_id: str, skip: bool) -> bool:
        """Toggles skipping optional Stage 3 enhancement on an active job."""
        key = (str(tenant_id or "").strip(), str(job_id or "").strip())
        with self._lock:
            ctrl = self._controllers.get(key)
            rec = self._jobs.get(key)
            if ctrl is None or rec is None or rec.get("status") not in ("running", "pausing", "paused", "resuming"):
                return False
            ctrl.set_skip_grammar(bool(skip))
            rec["skip_grammar"] = bool(skip)
            rec["updated_at"] = _iso_now()
            return True

    def get_job(
        self,
        tenant_id: str,
        job_id: str,
        *,
        include_page_bodies: bool = True,
        user_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Returns a tenant- and user-isolated snapshot of a single background job, or None."""
        clean_tenant = str(tenant_id or "").strip()
        clean_job = str(job_id or "").strip()
        if clean_tenant and clean_tenant not in self._rehydrated_tenants:
            self.rehydrate_tenant_jobs(clean_tenant)
        key = (clean_tenant, clean_job)
        should_auto_release = False
        with self._lock:
            rec = self._jobs.get(key)
            if rec is None or not self._matches_user(rec, user_id):
                return None
            if rec.get("status") == "stopping":
                st_mono = float(rec.get("stopping_since_mono") or 0.0)
                if st_mono > 0.0 and (time.monotonic() - st_mono) >= STOPPING_GRACE_SECONDS:
                    should_auto_release = True
        if should_auto_release:
            self.force_release_stopping_job(clean_tenant, clean_job, user_id=user_id)
        with self._lock:
            rec = self._jobs.get(key)
            if rec is None or not self._matches_user(rec, user_id):
                return None
            return self._public_snapshot(rec, include_page_bodies=include_page_bodies)

    def get_completed_page(
        self,
        tenant_id: str,
        job_id: str,
        page_number: int,
        *,
        user_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Tenant- and user-isolated, memory-managed lazy loader for a SINGLE completed page.
        Reads from the bounded-LRU disk spillover store (or in-memory fallback) without
        copying other pages in the book.
        """
        clean_tenant = str(tenant_id or "").strip()
        clean_job = str(job_id or "").strip()
        if not clean_tenant or not clean_job:
            return None
        if clean_tenant not in self._rehydrated_tenants:
            self.rehydrate_tenant_jobs(clean_tenant)
        pn = int(page_number)
        with self._lock:
            rec = self._jobs.get((clean_tenant, clean_job))
            if rec is None or not self._matches_user(rec, user_id):
                return None
            in_mem = (rec.get("completed_pages") or {}).get(pn)
            mem_copy = copy.deepcopy(in_mem) if isinstance(in_mem, dict) else None
        disk_page = self._page_store.load_page(clean_tenant, clean_job, pn)
        return disk_page if disk_page is not None else mem_copy

    def update_completed_page(
        self,
        tenant_id: str,
        job_id: str,
        page_number: int,
        *,
        translated_text: Optional[str] = None,
        alignment: Optional[str] = None,
        grammar_report: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Thread-safe update of a completed page's text, alignment, or grammar report (RAM + disk store)."""
        clean_tenant = str(tenant_id or "").strip()
        clean_job = str(job_id or "").strip()
        pn = int(page_number)
        if not clean_tenant or not clean_job:
            return False
        existing = self.get_completed_page(clean_tenant, clean_job, pn) or {"page_number": pn}
        if translated_text is not None:
            existing["translated_text"] = translated_text
        if alignment is not None:
            existing["alignment"] = alignment
        if grammar_report is not None:
            existing["grammar_report"] = dict(grammar_report)
        with self._lock:
            rec = self._jobs.get((clean_tenant, clean_job))
            if rec is not None:
                rec.setdefault("completed_pages", {})[pn] = dict(existing)
                for _lg_map in (rec.get("completed_pages_by_lang") or {}).values():
                    if isinstance(_lg_map, dict) and pn in _lg_map:
                        _lg_map[pn].update(existing)
        try:
            self._page_store.save_page(clean_tenant, clean_job, pn, existing)
        except Exception as _sil_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("services.background_job_runner", "update_completed_page_L1745", _sil_exc, severity="debug")
        return True

    def list_jobs(
        self,
        tenant_id: str,
        *,
        active_only: bool = False,
        include_page_bodies: bool = True,
        user_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Lists background jobs newest-first strictly scoped to `tenant_id` (and `user_id` if given)."""
        clean_tenant = str(tenant_id or "").strip()
        if not clean_tenant:
            return []
        if clean_tenant not in self._rehydrated_tenants:
            self.rehydrate_tenant_jobs(clean_tenant)
        with self._lock:
            out: List[Dict[str, Any]] = []
            for key in reversed(self._order):
                if key[0] != clean_tenant:
                    continue
                rec = self._jobs.get(key)
                if rec is None or not self._matches_user(rec, user_id):
                    continue
                if active_only and rec["status"] not in ("queued", "running", "pausing", "paused", "resuming", "stopping"):
                    continue
                out.append(self._public_snapshot(rec, include_page_bodies=include_page_bodies))
            return out

    def get_active_and_recent_for_user(
        self,
        *,
        user_id: str,
        tenant_id: str,
        limit: int = 15,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Authoritative login-bootstrap snapshot from the persistent DurableJobStore."""
        if self._durable_store is None:
            return {"active_jobs": [], "completed_unviewed": [], "resumable_jobs": [], "recent_jobs": []}
        return self._durable_store.get_active_and_recent_jobs(
            user_id=user_id,
            tenant_id=tenant_id,
            limit=limit,
        )

    def get_job_events_since(
        self,
        *,
        user_id: str,
        tenant_id: str,
        job_id: str,
        last_seq_id: int = 0,
    ) -> Dict[str, Any]:
        """Ordered, duplicate-free event replay strictly scoped to `(user_id, tenant_id, job_id)`."""
        if self._durable_store is None:
            return {"events": [], "latest_seq_id": int(last_seq_id)}
        return self._durable_store.get_events_since(
            user_id=user_id,
            tenant_id=tenant_id,
            job_id=job_id,
            last_seq_id=last_seq_id,
        )

    def mark_job_viewed(self, *, user_id: str, tenant_id: str, job_id: str) -> bool:
        if self._durable_store is None:
            return False
        return self._durable_store.mark_job_viewed(user_id=user_id, tenant_id=tenant_id, job_id=job_id)

    def read_final_artifact_bytes(
        self,
        *,
        user_id: str,
        tenant_id: str,
        job_id: str,
    ) -> Optional[Tuple[bytes, str, str]]:
        if self._durable_store is None:
            return None
        return self._durable_store.read_final_artifact_bytes(
            user_id=user_id,
            tenant_id=tenant_id,
            job_id=job_id,
        )

    def resume_job_from_checkpoint(
        self,
        *,
        user_id: str,
        tenant_id: str,
        job_id: str,
        runner_fn: Callable[..., Dict[str, Any]],
        runner_kwargs: Optional[Dict[str, Any]] = None,
        thread_registry: Optional[ThreadMonitorRegistry] = None,
        auth_db: Optional[Any] = None,
        job_coordinator: Optional[Any] = None,
    ) -> Optional[str]:
        """
        Resumes a PAUSED/FAILED/STOPPED durable job from its persisted input & checkpoint
        strictly for the owning `(user_id, tenant_id)`.
        """
        if self._durable_store is None:
            return None
        row = self._durable_store.get_job(user_id=user_id, tenant_id=tenant_id, job_id=job_id)
        if row is None or row["status"] not in ("PAUSED", "FAILED", "STOPPED", "ACTION_REQUIRED", "RESUMING", "INTERRUPTED"):
            return None
        ckpt = row.get("checkpoint_data") or {}
        in_bytes: Optional[bytes] = None
        if row.get("input_payload_path"):
            p = Path(row["input_payload_path"]).resolve()
            if self._durable_store.artifacts_root.resolve() in p.parents and p.is_file():
                in_bytes = p.read_bytes()
        kw = dict(runner_kwargs or {})
        try:
            sig = inspect.signature(runner_fn)
            if "resume_checkpoint" in sig.parameters or any(
                param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
            ):
                kw.setdefault("resume_checkpoint", ckpt)
            if in_bytes is not None and (
                "file_bytes" in sig.parameters
                or any(param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values())
            ):
                kw.setdefault("file_bytes", in_bytes)
        except Exception as _sil_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("services.background_job_runner", "resume_job_from_checkpoint_L1869", _sil_exc, severity="debug")
        new_id = self.start_job(
            tenant_id=tenant_id,
            user_id=user_id,
            original_filename=row.get("original_filename") or "document.pdf",
            source_lang=str(ckpt.get("source_lang") or "eng"),
            target_langs=ckpt.get("target_langs") or ("hin",),
            book_context=str(ckpt.get("book_context") or "my_book"),
            runner_fn=runner_fn,
            runner_kwargs=kw,
            thread_registry=thread_registry,
            auth_db=auth_db,
            job_coordinator=job_coordinator,
            module=row.get("module") or "translator",
            job_type=row.get("job_type") or "document_translation",
            input_bytes=in_bytes,
            total_units=int(row.get("total_units") or 0),
        )
        return new_id

    def get_partial_editor_bundle(
        self,
        tenant_id: str,
        job_id: str,
        *,
        target_lang: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Builds a Proofreading Studio-compatible bundle from the pages completed so far
        (while the job is still running) OR returns the completed language bundle once finished.
        """
        snap = self.get_job(tenant_id, job_id, user_id=user_id)
        if snap is None:
            return None

        # If complete and has a full result bundle, return the requested language bundle
        res = snap.get("result_bundle")
        if snap["status"] == "completed" and isinstance(res, dict):
            if "languages" in res and isinstance(res["languages"], dict):
                chosen = target_lang if (target_lang and target_lang in res["languages"]) else (
                    res.get("target_langs", [None])[0]
                )
                if chosen and chosen in res["languages"]:
                    return res["languages"][chosen]
            if "pages" in res:
                return res

        # Otherwise build a live partial bundle STRICTLY scoped to the requested target_lang
        # so multi-language jobs NEVER leak Hindi pages into Tamil / Bengali / Telugu!
        norm_req_lang = str(target_lang or "").strip().lower()
        job_langs = [str(x).strip().lower() for x in (snap.get("target_langs") or []) if str(x).strip()]
        by_lang_map = snap.get("completed_pages_by_lang") or {}
        if norm_req_lang:
            comp_pages = dict(by_lang_map.get(norm_req_lang) or {})
            # Only fall back to flat completed_pages if this is a single-language job matching norm_req_lang
            if not comp_pages and (len(job_langs) <= 1 and (not job_langs or job_langs[0] == norm_req_lang)):
                comp_pages = dict(snap.get("completed_pages") or {})
                if not comp_pages:
                    for pn in (snap.get("completed_page_numbers") or []):
                        loaded_p = self.get_completed_page(tenant_id, job_id, int(pn))
                        if loaded_p:
                            comp_pages[int(pn)] = loaded_p
        else:
            comp_pages = dict(snap.get("completed_pages") or {})
            if not comp_pages:
                for pn in (snap.get("completed_page_numbers") or []):
                    loaded_p = self.get_completed_page(tenant_id, job_id, int(pn))
                    if loaded_p:
                        comp_pages[int(pn)] = loaded_p
        if not comp_pages:
            return None

        ordered_nums = sorted(int(k) for k in comp_pages.keys())
        pages_list: List[Dict[str, Any]] = []
        export_dict: Dict[str, Dict[str, Any]] = {}
        for pn in ordered_nums:
            p = dict(comp_pages[pn])
            pages_list.append(p)
            export_dict[str(pn)] = {
                "page_number": pn,
                "translated_text": p.get("translated_text", ""),
                "alignment": p.get("alignment", "left"),
                "font_size": p.get("font_size", 11.5),
                "line_spacing": p.get("line_spacing", 1.5),
            }

        active_tgt = target_lang or (snap["target_langs"][0] if snap.get("target_langs") else "hin")
        return {
            "job_id": snap["job_id"],
            "tenant_id": snap["tenant_id"],
            "user_id": snap.get("user_id", ""),
            "original_filename": snap["original_filename"],
            "doc_stem": snap.get("book_context") or "my_book",
            "book_context": snap.get("book_context") or "my_book",
            "source_lang": snap["source_lang"],
            "target_lang": active_tgt,
            "mode": "offline",
            "page_count": len(pages_list),
            "pages": pages_list,
            "export_pages_dict": export_dict,
            "suggestions": [],
            "is_partial_live": True,
            "background_status": snap["status"],
            "started_at": snap.get("started_at") or "",
        }

    def record_released_language(
        self,
        tenant_id: str,
        job_id: str,
        target_lang: str,
        artifact_info: Dict[str, Any],
    ) -> None:
        """
        Records a completed language edition immediately inside a multi-language job so the
        user can open, review, or download it right away without waiting for remaining languages.
        """
        key = (str(tenant_id or "").strip(), str(job_id or "").strip())
        norm_lg = str(target_lang or "").strip().lower()
        if not key[0] or not key[1] or not norm_lg:
            return
        with self._lock:
            rec = self._jobs.get(key)
            if rec is None:
                return
            rel = rec.setdefault("released_languages", {})
            rel[norm_lg] = dict(artifact_info or {})
            try:
                self._persist_manifest(rec)
            except Exception as _sil_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                _rec_inc("services.background_job_runner", "record_released_language_L2000", _sil_exc, severity="debug")
            released_copy = copy.deepcopy(rel)
        self._mirror_durable_progress(
            key[1],
            checkpoint_data={"released_languages": released_copy},
            event_type="language_released",
            event_message=f"Released completed {norm_lg.upper()} edition: {artifact_info.get('filename', '')}",
        )

    def wait_for_job(self, tenant_id: str, job_id: str, timeout: float = 10.0) -> bool:
        """Waits for a background job's thread to finish (primarily for tests)."""
        key = (str(tenant_id or "").strip(), str(job_id or "").strip())
        with self._lock:
            thread = self._threads.get(key)
        if thread is None:
            return True
        thread.join(timeout=timeout)
        return not thread.is_alive()


_DEFAULT_BG_RUNNER = BackgroundJobRunner()


def get_default_background_job_runner() -> BackgroundJobRunner:
    """Returns the process-wide BackgroundJobRunner singleton."""
    return _DEFAULT_BG_RUNNER
