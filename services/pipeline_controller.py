"""
services/pipeline_controller.py
-------------------------------
Phase 21: Thread-Safe Job Execution Controller (Pause / Resume / Cancel / Skip)
& VPS-Safe Deterministic Parallel Page Stage Runner.

Guarantees:
- 100% pure-Python stdlib — zero PySide6, zero `ui/` imports, zero new dependencies.
- Local PyTorch IndicTrans2 stage (`stage="local_indictrans2"`) is strictly capped at
  `1` worker to prevent CPU thrashing and OOM on modest VPS hosts (4 GB swap).
- Parallelizable stages (`ocr`, `grammar`, `suggestions`, `online_ai`, `cpu_light`)
  use a bounded `ThreadPoolExecutor` (1..4 workers) and ALWAYS reassemble results
  strictly in ascending `page_number` order for 100% deterministic accuracy.
- Pause/Resume uses `threading.Event` (zero busy-waiting); Cancel stops submitting
  new pages and cleanly returns all pages already completed.
"""

from __future__ import annotations

import contextlib
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

try:
    import psutil as _psutil
except Exception:  # pragma: no cover
    _psutil = None

_THREAD_LOCAL = threading.local()


def get_active_cancel_check() -> Optional[Callable[[], bool]]:
    """Returns the current worker thread's active cooperative cancel check, if any."""
    return getattr(_THREAD_LOCAL, "cancel_check", None)


@contextlib.contextmanager
def active_cancel_check_scope(cancel_check: Optional[Callable[[], bool]]) -> Iterator[None]:
    """Binds `cancel_check` to the current worker thread so deep ML loops abort mid-token."""
    prev = getattr(_THREAD_LOCAL, "cancel_check", None)
    _THREAD_LOCAL.cancel_check = cancel_check
    try:
        yield
    finally:
        _THREAD_LOCAL.cancel_check = prev


class JobCancelledByUser(RuntimeError):
    """Raised internally when a user cancels an active job cleanly."""


class JobExecutionController:
    """Thread-safe runtime control handle for an active document conversion job."""

    def __init__(
        self,
        *,
        skip_grammar: bool = False,
        on_state_change: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._lock = threading.RLock()
        self._run_gate = threading.Event()
        self._run_gate.set()  # set == running; cleared == paused
        self._cancel_event = threading.Event()
        self._skip_grammar = bool(skip_grammar)
        self._pause_count = 0
        self._paused_at: Optional[float] = None
        self._total_paused_seconds = 0.0
        self._on_state_change = on_state_change
        self._worker_actually_paused = False
        self._subprocesses: List[Any] = []
        # Workers check for Pause/Stop between units of work, so this tells a slow job from a hung one.
        self.last_checked_mono = time.monotonic()

    @property
    def cancel_event(self) -> threading.Event:
        """Exposes the underlying cancel `threading.Event` for unified cross-tab Stop."""
        return self._cancel_event

    @property
    def is_paused(self) -> bool:
        return (not self._run_gate.is_set()) and (not self._cancel_event.is_set())

    @property
    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def is_cancelled_fn(self) -> bool:
        self.last_checked_mono = time.monotonic()
        return self._cancel_event.is_set()

    def is_paused_fn(self) -> bool:
        return self.is_paused

    def register_subprocess(self, proc: Any) -> None:
        with self._lock:
            self._subprocesses.append(proc)

    def unregister_subprocess(self, proc: Any) -> None:
        with self._lock:
            self._subprocesses = [p for p in self._subprocesses if p is not proc]

    def terminate_subprocesses(self) -> int:
        """Immediately terminates any registered child subprocesses (e.g., Tesseract OCR)."""
        with self._lock:
            procs = list(self._subprocesses)
            self._subprocesses.clear()
        killed = 0
        for p in procs:
            try:
                if p is not None and p.poll() is None:
                    p.terminate()
                    try:
                        p.wait(timeout=1.0)
                    except Exception:
                        p.kill()
                    killed += 1
            except Exception:
                pass
        return killed

    @property
    def skip_grammar(self) -> bool:
        with self._lock:
            return self._skip_grammar

    def set_skip_grammar(self, skip: bool) -> None:
        with self._lock:
            self._skip_grammar = bool(skip)

    def pause(self) -> bool:
        with self._lock:
            if self._cancel_event.is_set() or not self._run_gate.is_set():
                return False
            self._run_gate.clear()
            self._pause_count += 1
            self._paused_at = time.monotonic()
            return True

    def resume(self) -> bool:
        with self._lock:
            if self._run_gate.is_set():
                return False
            if self._paused_at is not None:
                self._total_paused_seconds += max(0.0, time.monotonic() - self._paused_at)
                self._paused_at = None
            self.last_checked_mono = time.monotonic()
            self._run_gate.set()
            return True

    def cancel(self) -> bool:
        with self._lock:
            already = self._cancel_event.is_set()
            self._cancel_event.set()
            # Unblock any thread waiting on pause so it exits immediately
            if self._paused_at is not None:
                self._total_paused_seconds += max(0.0, time.monotonic() - self._paused_at)
                self._paused_at = None
            self._run_gate.set()
        self.terminate_subprocesses()
        return not already

    def wait_if_paused_or_cancelled(self, poll_interval: float = 0.1) -> bool:
        """
        Blocks cleanly while paused (0% CPU, fires `on_state_change("paused")` on entry
        and `on_state_change("running")` on resume); returns `False` immediately if cancelled.
        """
        self.last_checked_mono = time.monotonic()
        if self._cancel_event.is_set():
            return False
        if not self._run_gate.is_set():
            with self._lock:
                self._worker_actually_paused = True
            if self._on_state_change is not None:
                try:
                    self._on_state_change("paused")
                except Exception:
                    pass
            while not self._run_gate.is_set():
                if self._cancel_event.is_set():
                    with self._lock:
                        self._worker_actually_paused = False
                    return False
                self._run_gate.wait(timeout=max(0.02, float(poll_interval)))
            with self._lock:
                self._worker_actually_paused = False
            self.last_checked_mono = time.monotonic()
            if self._cancel_event.is_set():
                return False
            if self._on_state_change is not None:
                try:
                    self._on_state_change("running")
                except Exception:
                    pass
        return not self._cancel_event.is_set()

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "is_paused": self.is_paused,
                "is_cancelled": self.is_cancelled,
                "skip_grammar": self._skip_grammar,
                "pause_count": self._pause_count,
                "total_paused_seconds": round(self._total_paused_seconds, 2),
            }


def compute_safe_worker_count(
    requested: Optional[int] = None,
    *,
    stage: str = "cpu_light",
    cpu_count: Optional[int] = None,
    available_ram_mb: Optional[float] = None,
) -> int:
    """
    Computes a VPS-safe worker thread count for a given pipeline stage:
    - `local_indictrans2`: ALWAYS `1` (PyTorch CPU inference must stay serialized).
    - `ocr`, `grammar`, `suggestions`, `online_ai`, `cpu_light`: bounded `1..4`,
      automatically scaled down when CPU cores or available RAM are low.
    """
    norm_stage = (stage or "cpu_light").strip().lower()
    if norm_stage in ("local_indictrans2", "indictrans2", "pytorch_local"):
        return 1

    cores = int(cpu_count if cpu_count is not None else (os.cpu_count() or 2))
    hard_cap = 4

    # Check RAM budget to protect modest VPS hosts
    avail_mb = available_ram_mb
    if avail_mb is None and _psutil is not None:
        try:
            avail_mb = float(_psutil.virtual_memory().available) / (1024.0 * 1024.0)
        except Exception:
            avail_mb = None

    if avail_mb is None:
        try:
            from services.elastic_resource_scheduler import probe_live_infra_metrics
            avail_mb = float(probe_live_infra_metrics()["available_ram_gb"]) * 1024.0
        except Exception:
            avail_mb = None

    if avail_mb is not None:
        if avail_mb < 600.0:
            hard_cap = 1
        elif avail_mb < 1400.0:
            hard_cap = 2
        elif avail_mb < 2800.0:
            hard_cap = 3
        elif avail_mb >= 32000.0 and cores >= 12:
            hard_cap = min(16, max(6, cores - 2))
        elif avail_mb >= 6000.0 and cores >= 4:
            hard_cap = min(6, cores)

    if norm_stage == "ocr":
        # Scale OCR workers elastically with available cores & RAM headroom
        auto_default = max(1, min(cores, hard_cap))
    elif norm_stage == "online_ai":
        auto_default = max(1, min(6, hard_cap))
    elif avail_mb is not None and avail_mb >= 32000.0 and cores >= 12:
        auto_default = max(1, min(12, cores, hard_cap))
    else:
        auto_default = max(1, min(2, cores, hard_cap))

    if requested is None:
        return auto_default
    try:
        req_int = int(requested)
    except (TypeError, ValueError):
        return auto_default
    return max(1, min(req_int, hard_cap))


def run_parallel_page_stage(
    items: Sequence[Dict[str, Any]],
    worker_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
    *,
    max_workers: int = 2,
    stage: str = "cpu_light",
    controller: Optional[JobExecutionController] = None,
    on_item_done: Optional[Callable[[int, Dict[str, Any], float], None]] = None,
    page_number_key: str = "page_number",
) -> Tuple[List[Dict[str, Any]], bool]:
    """
    Executes `worker_fn(item_copy)` across `items` using a bounded thread pool while
    guaranteeing:
    1. Exact deterministic ordering by `page_number` (`1..N`) in the returned list.
    2. Immutable shallow copy per worker to eliminate shared mutable dict races.
    3. Live `on_item_done(page_number, result, elapsed_ms)` callback as each page completes.
    4. Clean Pause/Resume/Cancel handling via `controller`.

    Returns `(ordered_results, was_cancelled)`.
    """
    if not items:
        return [], False

    safe_workers = compute_safe_worker_count(max_workers, stage=stage)
    if len(items) == 1:
        safe_workers = 1

    results_by_order: Dict[int, Dict[str, Any]] = {}
    was_cancelled = False

    def _run_one(order_idx: int, raw_item: Dict[str, Any]) -> Tuple[int, int, Dict[str, Any], float]:
        if controller is not None and not controller.wait_if_paused_or_cancelled():
            raise JobCancelledByUser("Job cancelled by user.")
        item_copy = dict(raw_item)
        p_num = int(item_copy.get(page_number_key, order_idx + 1))
        t0 = time.perf_counter()
        out = worker_fn(item_copy)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return order_idx, p_num, out, elapsed_ms

    if safe_workers <= 1:
        for idx, raw in enumerate(items):
            if controller is not None and not controller.wait_if_paused_or_cancelled():
                was_cancelled = True
                break
            try:
                o_idx, p_num, out, ms = _run_one(idx, raw)
            except JobCancelledByUser:
                was_cancelled = True
                break
            results_by_order[o_idx] = out
            if on_item_done is not None:
                on_item_done(p_num, out, ms)
    else:
        # Submit in bounded waves so pause/cancel takes effect promptly without queuing 500 tasks
        wave_size = max(safe_workers * 2, 4)
        with ThreadPoolExecutor(max_workers=safe_workers, thread_name_prefix=f"localai-{stage}") as pool:
            cursor = 0
            total = len(items)
            while cursor < total:
                if controller is not None and not controller.wait_if_paused_or_cancelled():
                    was_cancelled = True
                    break
                wave = list(enumerate(items[cursor : cursor + wave_size], start=cursor))
                cursor += len(wave)
                fut_map: Dict[Future[Tuple[int, int, Dict[str, Any], float]], int] = {
                    pool.submit(_run_one, idx, raw): idx for idx, raw in wave
                }
                for fut in as_completed(fut_map):
                    try:
                        o_idx, p_num, out, ms = fut.result()
                    except JobCancelledByUser:
                        was_cancelled = True
                        continue
                    results_by_order[o_idx] = out
                    if on_item_done is not None:
                        on_item_done(p_num, out, ms)
                if was_cancelled or (controller is not None and controller.is_cancelled):
                    was_cancelled = True
                    break

    ordered = [results_by_order[i] for i in sorted(results_by_order.keys())]
    return ordered, was_cancelled
