"""
services/gpu_stage_profiler.py
------------------------------
Per-stage wall-clock timer + background `nvidia-smi` telemetry sampler for
book translation jobs (`ocr`, `translate`, `retries`, `polish`, `pdf_build`).

Design invariants:
  - 100% pure-Python stdlib — zero PySide6 and zero `ui/` imports.
  - Zero behavior change to translation/OCR/polish/export outputs.
  - Nested stage stack (e.g. `retries` nested inside `translate` or `pdf_build`)
    computes exact exclusive wall-clock seconds per stage without double-counting,
    while attributing background `nvidia-smi` samples to the innermost active stage.
  - Safe no-op on CPU-only / macOS hosts without `nvidia-smi`.
  - Never uses silent `except: pass`; logs unexpected persistence errors via
    `record_runtime_incident`.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

CANONICAL_STAGE_ORDER: Tuple[str, ...] = (
    "ocr",
    "translate",
    "retries",
    "polish",
    "pdf_build",
)

_ACTIVE_PROFILER: contextvars.ContextVar[Optional["GpuStageProfiler"]] = contextvars.ContextVar(
    "klingua_active_gpu_stage_profiler",
    default=None,
)


def parse_nvidia_smi_csv_line(line: str) -> Optional[Dict[str, float]]:
    """
    Parses one CSV row from:
      `nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu --format=csv,noheader,nounits`
    Returns None if malformed or empty.
    """
    raw = (line or "").strip()
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) < 3:
        return None

    def _flt(val: str) -> float:
        if not val or val in ("[N/A]", "N/A", "[Not Supported]"):
            return 0.0
        return float(val)

    try:
        gpu_util = _flt(parts[0])
        mem_util = _flt(parts[1])
        vram_mib = _flt(parts[2])
        power_w = _flt(parts[3]) if len(parts) >= 4 else 0.0
        temperature = {"temp_c": _flt(parts[4])} if len(parts) >= 5 else {}
    except ValueError:
        return None
    return {
        "gpu_util_pct": gpu_util,
        "mem_util_pct": mem_util,
        "vram_used_mib": vram_mib,
        "power_w": power_w,
        **temperature,
    }


def _sample_host_cpu_pct() -> float:
    """Samples host CPU utilization percentage (stdlib fallback when psutil is absent)."""
    try:
        import psutil
        return round(float(psutil.cpu_percent(interval=None)), 1)
    except Exception as _ps_exc:
        logger.debug("psutil unavailable for CPU sampling (%s); using loadavg.", _ps_exc)
    try:
        load1 = float(os.getloadavg()[0])
        cpus = max(1, int(os.cpu_count() or 1))
        return round(min(100.0, (load1 / float(cpus)) * 100.0), 1)
    except (OSError, AttributeError):
        return 0.0


def _default_query_nvidia_smi() -> Optional[Dict[str, float]]:
    smi_bin = shutil.which("nvidia-smi")
    if not smi_bin:
        return None
    try:
        proc = subprocess.run(
            [
                smi_bin,
                "--query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 or not proc.stdout:
        return None
    first_line = proc.stdout.strip().splitlines()[0] if proc.stdout.strip() else ""
    return parse_nvidia_smi_csv_line(first_line)


class GpuStageProfiler:
    """
    Thread-safe stage wall-clock & GPU telemetry profiler for a single job.
    """

    def __init__(
        self,
        *,
        job_id: str = "",
        sample_interval_s: float = 0.5,
        smi_sampler_fn: Optional[Callable[[], Optional[Dict[str, float]]]] = None,
        clock_fn: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.job_id = str(job_id or "")
        self.sample_interval_s = max(0.05, float(sample_interval_s))
        self._smi_sampler_fn = smi_sampler_fn or _default_query_nvidia_smi
        self._clock = clock_fn
        self._lock = threading.RLock()
        self._started_at: Optional[float] = None
        self._stopped_at: Optional[float] = None

        # Stack of `(stage_name, last_resumed_timestamp)` on the main pipeline thread;
        # when entering a nested stage (e.g. `retries` inside `translate`), the parent's
        # exclusive timer pauses and resumes cleanly when the child exits.
        self._stage_stack: List[List[Any]] = []
        self._exclusive_s: Dict[str, float] = {s: 0.0 for s in CANONICAL_STAGE_ORDER}
        self._inclusive_s: Dict[str, float] = {s: 0.0 for s in CANONICAL_STAGE_ORDER}
        self._entry_counts: Dict[str, int] = {s: 0 for s in CANONICAL_STAGE_ORDER}
        self._counters: Dict[str, int] = {}
        self._samples: List[Dict[str, Any]] = []

        self._stop_ev = threading.Event()
        self._sampler_thread: Optional[threading.Thread] = None
        self._ctx_token: Optional[contextvars.Token[Optional["GpuStageProfiler"]]] = None

    def start(self) -> "GpuStageProfiler":
        with self._lock:
            if self._started_at is not None:
                return self
            self._started_at = self._clock()
            self._stop_ev.clear()
        self._ctx_token = _ACTIVE_PROFILER.set(self)
        # Take one immediate sample on start so fast runs still record >= 1 sample if GPU exists
        self._collect_one_sample()
        t = threading.Thread(
            target=self._sampler_loop,
            name=f"gpu-stage-sampler-{self.job_id[:12] or 'job'}",
            daemon=True,
        )
        self._sampler_thread = t
        t.start()
        return self

    def stop(self) -> Dict[str, Any]:
        self._stop_ev.set()
        t = self._sampler_thread
        if t is not None and t.is_alive():
            t.join(timeout=2.5)
        self._collect_one_sample()
        with self._lock:
            now = self._clock()
            # Drain any unclosed stages defensively
            while self._stage_stack:
                top_stage, resumed_t, entered_t = self._stage_stack.pop()
                self._exclusive_s[top_stage] = self._exclusive_s.get(top_stage, 0.0) + max(0.0, now - resumed_t)
                self._inclusive_s[top_stage] = self._inclusive_s.get(top_stage, 0.0) + max(0.0, now - entered_t)
                if self._stage_stack:
                    self._stage_stack[-1][1] = now
            if self._stopped_at is None:
                self._stopped_at = now
        if self._ctx_token is not None:
            try:
                _ACTIVE_PROFILER.reset(self._ctx_token)
            except ValueError:
                _ACTIVE_PROFILER.set(None)
            self._ctx_token = None
        return self.summary()

    def __enter__(self) -> "GpuStageProfiler":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def current_stage(self) -> str:
        with self._lock:
            if self._stage_stack:
                return str(self._stage_stack[-1][0])
            return "other"

    def increment_counter(self, name: str, delta: int = 1) -> None:
        key = str(name or "").strip()
        if not key:
            return
        with self._lock:
            self._counters[key] = int(self._counters.get(key, 0)) + int(delta)

    def set_counter(self, name: str, value: int) -> None:
        key = str(name or "").strip()
        if not key:
            return
        with self._lock:
            self._counters[key] = int(value)

    def switch_stage(self, stage_name: Optional[str]) -> None:
        """
        Transitions the top-level active stage without requiring block re-indentation,
        while preserving support for nested `with profiler.stage("retries"):` blocks.
        Pass `None` to close all active stages cleanly.
        """
        with self._lock:
            now = self._clock()
            while self._stage_stack:
                top_name, resumed_t, entered_t = self._stage_stack.pop()
                self._exclusive_s[top_name] = self._exclusive_s.get(top_name, 0.0) + max(0.0, now - float(resumed_t))
                self._inclusive_s[top_name] = self._inclusive_s.get(top_name, 0.0) + max(0.0, now - float(entered_t))
                if self._stage_stack:
                    self._stage_stack[-1][1] = now
            if stage_name:
                name = str(stage_name).strip()
                if name:
                    self._exclusive_s.setdefault(name, 0.0)
                    self._inclusive_s.setdefault(name, 0.0)
                    self._entry_counts[name] = int(self._entry_counts.get(name, 0)) + 1
                    self._stage_stack.append([name, now, now])

    @contextlib.contextmanager
    def stage(self, stage_name: str) -> Iterator[None]:
        name = str(stage_name or "other").strip() or "other"
        with self._lock:
            now = self._clock()
            if self._stage_stack:
                parent_name, parent_resumed_t, _ = self._stage_stack[-1]
                self._exclusive_s[parent_name] = self._exclusive_s.get(parent_name, 0.0) + max(
                    0.0, now - float(parent_resumed_t)
                )
            self._exclusive_s.setdefault(name, 0.0)
            self._inclusive_s.setdefault(name, 0.0)
            self._entry_counts[name] = int(self._entry_counts.get(name, 0)) + 1
            self._stage_stack.append([name, now, now])
        try:
            yield
        finally:
            with self._lock:
                end_t = self._clock()
                if self._stage_stack and self._stage_stack[-1][0] == name:
                    _, resumed_t, entered_t = self._stage_stack.pop()
                    self._exclusive_s[name] = self._exclusive_s.get(name, 0.0) + max(0.0, end_t - float(resumed_t))
                    self._inclusive_s[name] = self._inclusive_s.get(name, 0.0) + max(0.0, end_t - float(entered_t))
                    if self._stage_stack:
                        self._stage_stack[-1][1] = end_t

    def _collect_one_sample(self) -> None:
        reading = self._smi_sampler_fn()
        cpu_pct = _sample_host_cpu_pct()
        if reading is None:
            reading = {
                "gpu_util_pct": 0.0,
                "mem_util_pct": 0.0,
                "vram_used_mib": 0.0,
                "power_w": 0.0,
            }
        with self._lock:
            t0 = self._started_at if self._started_at is not None else self._clock()
            rel_t = round(max(0.0, self._clock() - t0), 3)
            st_name = str(self._stage_stack[-1][0]) if self._stage_stack else "other"
            self._samples.append({"t_s": rel_t, "stage": st_name, "cpu_util_pct": cpu_pct, **reading})

    def _sampler_loop(self) -> None:
        while not self._stop_ev.wait(self.sample_interval_s):
            self._collect_one_sample()

    @staticmethod
    def _aggregate_samples(samples: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(samples)
        if n == 0:
            return {
                "sample_count": 0,
                "gpu_util_avg_pct": 0.0,
                "gpu_util_peak_pct": 0.0,
                "mem_util_avg_pct": 0.0,
                "vram_avg_mib": 0.0,
                "vram_peak_mib": 0.0,
                "gpu_idle_share_pct": 0.0,
                "gpu_busy_share_pct": 0.0,
                "gpu_temp_peak_c": 0.0,
                "power_avg_w": 0.0,
                "power_peak_w": 0.0,
                "cpu_util_avg_pct": 0.0,
                "cpu_util_peak_pct": 0.0,
                "cpu_count": int(os.cpu_count() or 1),
            }
        gu = [float(s.get("gpu_util_pct", 0.0)) for s in samples]
        mu = [float(s.get("mem_util_pct", 0.0)) for s in samples]
        vr = [float(s.get("vram_used_mib", 0.0)) for s in samples]
        pw = [float(s.get("power_w", 0.0)) for s in samples]
        cp = [float(s.get("cpu_util_pct", 0.0)) for s in samples]
        return {
            "sample_count": n,
            "gpu_util_avg_pct": round(sum(gu) / n, 1),
            "gpu_util_peak_pct": round(max(gu), 1),
            "mem_util_avg_pct": round(sum(mu) / n, 1),
            "vram_avg_mib": round(sum(vr) / n, 1),
            "vram_peak_mib": round(max(vr), 1),
            "gpu_idle_share_pct": round(100.0 * sum(u < 5.0 for u in gu) / n, 1),
            "gpu_busy_share_pct": round(100.0 * sum(u > 80.0 for u in gu) / n, 1),
            "gpu_temp_peak_c": max(float(s.get("temp_c", 0.0)) for s in samples),
            "power_avg_w": round(sum(pw) / n, 1),
            "power_peak_w": round(max(pw), 1),
            "cpu_util_avg_pct": round(sum(cp) / n, 1),
            "cpu_util_peak_pct": round(max(cp), 1),
            "cpu_count": int(os.cpu_count() or 1),
        }

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            t0 = self._started_at
            t1 = self._stopped_at if self._stopped_at is not None else (self._clock() if t0 is not None else 0.0)
            total_wall_s = max(0.0, (t1 - t0) if t0 is not None else 0.0)
            all_names: List[str] = list(CANONICAL_STAGE_ORDER)
            for k in self._exclusive_s:
                if k not in all_names:
                    all_names.append(k)
            samples_copy = list(self._samples)
            excl_copy = dict(self._exclusive_s)
            incl_copy = dict(self._inclusive_s)
            cnt_copy = dict(self._entry_counts)
            counters_copy = dict(self._counters)

        tracked_sum = sum(excl_copy.get(k, 0.0) for k in all_names)
        untracked_s = max(0.0, total_wall_s - tracked_sum)
        denom = max(0.0001, total_wall_s)

        stages_out: Dict[str, Dict[str, Any]] = {}
        for name in all_names:
            ex_s = float(excl_copy.get(name, 0.0))
            in_s = float(incl_copy.get(name, 0.0))
            st_samples = [s for s in samples_copy if s.get("stage") == name]
            stages_out[name] = {
                "wall_seconds": round(ex_s, 3),
                "inclusive_seconds": round(in_s, 3),
                "share_pct": round((ex_s / denom) * 100.0, 1) if total_wall_s > 0 else 0.0,
                "entries": int(cnt_copy.get(name, 0)),
                **self._aggregate_samples(st_samples),
            }

        return {
            "job_id": self.job_id,
            "total_wall_seconds": round(total_wall_s, 3),
            "untracked_overhead_seconds": round(untracked_s, 3),
            "sample_interval_seconds": self.sample_interval_s,
            "overall_gpu": self._aggregate_samples(samples_copy),
            "stages": stages_out,
            "counters": counters_copy,
        }

    def format_table(self) -> str:
        rep = self.summary()
        lines = [
            f"GPU & Stage Telemetry (job={rep['job_id'] or 'n/a'}, total={rep['total_wall_seconds']:.2f}s, "
            f"samples={rep['overall_gpu']['sample_count']})",
            f"{'Stage':<14} {'Wall (s)':>10} {'Share %':>9} {'Entries':>8} "
            f"{'GPU Avg %':>10} {'GPU Peak %':>11} {'VRAM Peak MiB':>14} {'Power Avg W':>12}",
            "-" * 95,
        ]
        for st_name, st in rep["stages"].items():
            lines.append(
                f"{st_name:<14} {st['wall_seconds']:>10.2f} {st['share_pct']:>8.1f}% {st['entries']:>8d} "
                f"{st['gpu_util_avg_pct']:>9.1f}% {st['gpu_util_peak_pct']:>10.1f}% "
                f"{st['vram_peak_mib']:>14.0f} {st['power_avg_w']:>12.1f}"
            )
        lines.append("-" * 95)
        ov = rep["overall_gpu"]
        lines.append(
            f"{'TOTAL':<14} {rep['total_wall_seconds']:>10.2f} {'100.0%':>9} {'':>8} "
            f"{ov['gpu_util_avg_pct']:>9.1f}% {ov['gpu_util_peak_pct']:>10.1f}% "
            f"{ov['vram_peak_mib']:>14.0f} {ov['power_avg_w']:>12.1f}"
        )
        if rep["counters"]:
            kv = ", ".join(f"{k}={v}" for k, v in sorted(rep["counters"].items()))
            lines.append(f"Counters: {kv}")
        return "\n".join(lines)

    def write_to_job_log(
        self,
        *,
        storage_manager: Optional[Any] = None,
        ctx: Optional[Any] = None,
        explicit_dir: Optional[Path] = None,
    ) -> Optional[Path]:
        """
        Persists `gpu_stage_profile.json` and `gpu_stage_profile.txt` into the job audit/log folder
        and emits the formatted table to the application logger.
        """
        from services.runtime_incident_store import record_runtime_incident
        from services.storage_manager import atomic_write_bytes, atomic_write_json, resolve_within

        table_txt = self.format_table()
        logger.info("\n%s", table_txt)
        payload = self.summary()

        target_dir: Optional[Path] = explicit_dir
        if target_dir is None and storage_manager is not None and ctx is not None:
            try:
                if getattr(ctx, "job_id", None):
                    target_dir = storage_manager.get_audit_dir(context=ctx, create=True)
            except Exception as exc:
                record_runtime_incident(
                    "services.gpu_stage_profiler",
                    "resolve_audit_dir",
                    exc,
                    context=f"job_id={self.job_id}",
                    severity="debug",
                )
                return None

        if target_dir is None:
            return None

        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            json_path = resolve_within(target_dir, "gpu_stage_profile.json")
            txt_path = resolve_within(target_dir, "gpu_stage_profile.txt")
            atomic_write_json(json_path, payload, indent=2)
            atomic_write_bytes(txt_path, (table_txt + "\n").encode("utf-8"))
            return json_path
        except Exception as exc:
            record_runtime_incident(
                "services.gpu_stage_profiler",
                "write_to_job_log",
                exc,
                context=f"job_id={self.job_id}",
                severity="warning",
            )
            return None


def get_active_stage_profiler() -> Optional[GpuStageProfiler]:
    return _ACTIVE_PROFILER.get()


@contextlib.contextmanager
def active_profiler_stage(stage_name: str) -> Iterator[None]:
    """Enters `stage_name` on the active thread-local/contextvar profiler if one is running."""
    prof = _ACTIVE_PROFILER.get()
    if prof is None:
        yield
        return
    with prof.stage(stage_name):
        yield


def record_profiler_counter(name: str, delta: int = 1) -> None:
    """Increments a counter on the active profiler if one is running (zero-cost no-op otherwise)."""
    prof = _ACTIVE_PROFILER.get()
    if prof is not None:
        prof.increment_counter(name, delta)
