"""
services/elastic_resource_scheduler.py
--------------------------------------
Work-Conserving Elastic Infrastructure Scheduler & Watermark Admission Controller
for KLINGUA AI.

System Design Principles:
  1. Work-Conserving Allocation: When only 1 user is active and RAM headroom is abundant,
     scales PyTorch CPU threads (`max(2, vCPU - 1)`), batch size (`4-6`), and OCR/Grammar
     workers up to utilize 75-85% of server infrastructure (3-4x faster conversions).
  2. Multi-User Fair-Share Rebalancing: When additional users submit tasks and RAM headroom
     is safe (`available_ram_gb >= 4.5` & `ram_usage_pct <= watermark`), dynamically rebalances
     threads per job so multiple users run smoothly without thrashing.
  3. Watermark Backpressure & Privacy-Safe FIFO Queue: When RAM headroom is below watermark
     or concurrent slots are full, routes new users into a zero-click FIFO Auto-Queue instead
     of rejecting them with an error.

100% pure-Python stdlib — zero extra dependencies, zero PySide6, zero `ui/` imports.
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_RAM_WATERMARK_PCT = 78.0
MIN_FREE_RAM_FOR_CONCURRENT_GB = 4.5

_POLICY_LOCK = threading.RLock()
_ELASTIC_POLICY: Dict[str, Any] = {
    "elastic_enabled": True,
    "ram_watermark_pct": DEFAULT_RAM_WATERMARK_PCT,
    "max_concurrent_override": 0,  # 0 = auto-detect from host CPU & RAM
}


def get_elastic_policy() -> Dict[str, Any]:
    with _POLICY_LOCK:
        return dict(_ELASTIC_POLICY)


def set_elastic_policy(
    actor: Any,
    *,
    elastic_enabled: Optional[bool] = None,
    ram_watermark_pct: Optional[float] = None,
    max_concurrent_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Admin-only runtime override for elastic scheduling policy."""
    role = str(getattr(actor, "role", "") or "").strip().lower()
    if role != "admin":
        raise PermissionError("403 Forbidden: Admin privileges required to update elastic scheduler policy.")
    with _POLICY_LOCK:
        if elastic_enabled is not None:
            _ELASTIC_POLICY["elastic_enabled"] = bool(elastic_enabled)
        if ram_watermark_pct is not None:
            _ELASTIC_POLICY["ram_watermark_pct"] = max(50.0, min(92.0, float(ram_watermark_pct)))
        if max_concurrent_override is not None:
            _ELASTIC_POLICY["max_concurrent_override"] = max(0, min(8, int(max_concurrent_override)))
        return dict(_ELASTIC_POLICY)


def probe_live_infra_metrics() -> Dict[str, Any]:
    """
    Fast, 100% stdlib live host CPU, RAM, and Swap telemetry.
    Reads Linux `/proc/meminfo` & `/proc/loadavg` on Ubuntu servers, with clean macOS fallback.
    """
    cpu_cores = max(1, int(os.cpu_count() or 2))
    cpu_usage_pct = 0.0
    total_ram_gb = 4.0
    avail_ram_gb = 2.0
    swap_total_gb = 0.0
    swap_used_gb = 0.0

    # 1. CPU utilization estimate from 1-min load average normalized by logical cores
    try:
        load1, _, _ = os.getloadavg()
        cpu_usage_pct = round(min(100.0, (float(load1) / float(cpu_cores)) * 100.0), 1)
    except (AttributeError, OSError):
        cpu_usage_pct = 15.0

    # 2. RAM & Swap from /proc/meminfo (Linux) or os.sysconf (macOS)
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            kv: Dict[str, int] = {}
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split(":")
                if len(parts) == 2:
                    tok = parts[1].strip().split()[0]
                    if tok.isdigit():
                        kv[parts[0].strip()] = int(tok)
            if "MemTotal" in kv:
                total_ram_gb = round(kv["MemTotal"] / (1024.0 * 1024.0), 2)
            if "MemAvailable" in kv:
                avail_ram_gb = round(kv["MemAvailable"] / (1024.0 * 1024.0), 2)
            elif "MemFree" in kv:
                avail_ram_gb = round(kv["MemFree"] / (1024.0 * 1024.0), 2)
            if "SwapTotal" in kv:
                swap_total_gb = round(kv["SwapTotal"] / (1024.0 * 1024.0), 2)
            if "SwapTotal" in kv and "SwapFree" in kv:
                swap_used_gb = round(max(0, kv["SwapTotal"] - kv["SwapFree"]) / (1024.0 * 1024.0), 2)
        except Exception:
            pass
    else:
        try:
            ps = os.sysconf("SC_PAGE_SIZE")
            pp = os.sysconf("SC_PHYS_PAGES")
            if ps > 0 and pp > 0:
                total_ram_gb = round((ps * pp) / (1024.0 ** 3), 2)
                avail_ram_gb = round(total_ram_gb * 0.65, 2)
        except Exception:
            pass

    used_ram_gb = round(max(0.0, total_ram_gb - avail_ram_gb), 2)
    ram_usage_pct = round((used_ram_gb / max(0.1, total_ram_gb)) * 100.0, 1)

    if ram_usage_pct <= 55.0 and avail_ram_gb >= 4.0:
        headroom = "abundant"
    elif ram_usage_pct <= 75.0 and avail_ram_gb >= 2.0:
        headroom = "balanced"
    else:
        headroom = "tight"

    cuda_available = False
    gpu_rec_bs = 0
    gpu_name = ""
    gpu_util_pct = 0.0
    gpu_mem_util_pct = 0.0
    vram_used_gb = 0.0
    vram_total_gb = 0.0
    gpu_power_w = 0.0
    try:
        from services.hardware_accelerator import detect_hardware_profile
        _hp = detect_hardware_profile()
        gpu_name = str(_hp.get("gpu_name") or "")
        vram_total_gb = round(float(_hp.get("vram_total_gb") or 0.0), 2)
        if _hp.get("device") == "cuda" and _hp.get("cuda_available"):
            cuda_available = True
            gpu_rec_bs = int(_hp.get("recommended_batch_size") or 64)
        if cuda_available or vram_total_gb > 0.0:
            from services.gpu_stage_profiler import _default_query_nvidia_smi
            _smi = _default_query_nvidia_smi()
            if isinstance(_smi, dict):
                gpu_util_pct = round(float(_smi.get("gpu_util_pct") or 0.0), 1)
                gpu_mem_util_pct = round(float(_smi.get("mem_util_pct") or 0.0), 1)
                vram_used_gb = round(float(_smi.get("vram_used_mib") or 0.0) / 1024.0, 2)
                gpu_power_w = round(float(_smi.get("power_w") or 0.0), 1)
    except Exception as _sup_exc:
        from services.runtime_incident_store import record_runtime_incident as _rec_inc
        _rec_inc("services.elastic_resource_scheduler", "probe_gpu_profile", _sup_exc, severity="debug")

    return {
        "cpu_cores": cpu_cores,
        "cpu_usage_pct": cpu_usage_pct,
        "total_ram_gb": total_ram_gb,
        "used_ram_gb": used_ram_gb,
        "available_ram_gb": avail_ram_gb,
        "ram_usage_pct": ram_usage_pct,
        "swap_total_gb": swap_total_gb,
        "swap_used_gb": swap_used_gb,
        "headroom_status": headroom,
        "cuda_available": cuda_available,
        "recommended_gpu_batch_size": gpu_rec_bs,
        "gpu_name": gpu_name,
        "gpu_util_pct": gpu_util_pct,
        "gpu_mem_util_pct": gpu_mem_util_pct,
        "vram_used_gb": vram_used_gb,
        "vram_total_gb": vram_total_gb,
        "gpu_power_w": gpu_power_w,
    }


def compute_elastic_allocation(
    *,
    active_jobs_count: int = 0,
    queued_jobs_count: int = 0,
    metrics: Optional[Dict[str, Any]] = None,
    policy: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Work-Conserving Elastic Resource Allocator:
      - Solo user (`active_jobs_count <= 1` and `queued_jobs_count == 0`):
        Unlocks full infrastructure (`vCPU - 1` PyTorch threads, batch_size 4–6, full OCR/Grammar workers).
      - Multi-user (`active_jobs_count >= 1` with incoming job):
        Checks RAM watermark (`<= 78%` & `>= 4.5 GB free`) and CPU (`>= 4 cores`) to decide whether
        to admit concurrently in Fair-Share mode OR route smoothly to the FIFO Auto-Queue.
    """
    m = metrics if isinstance(metrics, dict) else probe_live_infra_metrics()
    pol = policy if isinstance(policy, dict) else get_elastic_policy()

    cores = max(1, int(m.get("cpu_cores", 2)))
    total_ram = float(m.get("total_ram_gb", 4.0))
    avail_ram = float(m.get("available_ram_gb", 2.0))
    ram_pct = float(m.get("ram_usage_pct", 50.0))
    watermark = float(pol.get("ram_watermark_pct", DEFAULT_RAM_WATERMARK_PCT))
    override_slots = int(pol.get("max_concurrent_override", 0))
    elastic_on = bool(pol.get("elastic_enabled", True))

    # Determine dynamic safe concurrent job slots
    if override_slots > 0:
        max_slots = override_slots
    elif not elastic_on:
        max_slots = 1
    elif total_ram >= 24.0 and cores >= 8:
        max_slots = 3
    elif total_ram >= 12.0 and cores >= 4:
        max_slots = 2
    else:
        max_slots = 1

    # Can a NEW incoming job be admitted immediately without risking OOM?
    ram_ok_for_new = (ram_pct <= watermark) and (active_jobs_count == 0 or avail_ram >= MIN_FREE_RAM_FOR_CONCURRENT_GB)
    can_admit_now = (active_jobs_count < max_slots) and ram_ok_for_new

    eff_active = max(1, active_jobs_count)
    if not elastic_on:
        mode = "static_conservative"
        mode_badge = "🛡️ Static Conservative (1-Slot)"
        torch_threads = max(1, min(2, cores))
        batch_size = 2
        parallel_workers = min(2, cores)
    elif eff_active == 1 and queued_jobs_count == 0:
        # Work-Conserving Solo Turbo Mode: utilize 75-85% of host CPU & RAM!
        mode = "solo_turbo"
        mode_badge = "🚀 Solo Full-Capacity Turbo"
        torch_threads = max(2, cores - 1) if cores >= 3 else cores
        if avail_ram >= 8.0:
            batch_size = 6
        elif avail_ram >= 4.0:
            batch_size = 4
        else:
            batch_size = 2
        if avail_ram >= 32.0 and cores >= 12:
            parallel_workers = max(2, min(16, cores - 2))
        else:
            parallel_workers = max(2, min(8, cores))
    elif can_admit_now or active_jobs_count > 1:
        # Multi-user Fair-Share Mode: evenly divide cores across active jobs
        mode = "multi_user_fair_share"
        mode_badge = "⚖️ Multi-User Fair-Share"
        share_divisor = max(2, eff_active)
        torch_threads = max(1, (cores - 1) // share_divisor) if cores >= 3 else 1
        batch_size = 2 if avail_ram < 8.0 else 4
        parallel_workers = max(1, min(4, cores // share_divisor))
    else:
        # RAM tight or slot full -> Backpressure FIFO Auto-Queue
        mode = "queued_backpressure"
        mode_badge = "⏳ FIFO Auto-Queue Active"
        torch_threads = max(1, cores - 1) if cores >= 3 else 1
        batch_size = 2 if avail_ram < 4.0 else 4
        parallel_workers = max(1, min(4, cores))

    if bool(m.get("cuda_available")):
        batch_size = max(batch_size, int(m.get("recommended_gpu_batch_size") or 64))

    return {
        "mode": mode,
        "mode_badge": mode_badge,
        "torch_threads": int(torch_threads),
        "indictrans_batch_size": int(batch_size),
        "parallel_workers": int(parallel_workers),
        "max_concurrent_jobs": int(max_slots),
        "can_admit_now": bool(can_admit_now),
        "ram_watermark_pct": watermark,
        "active_jobs_count": int(active_jobs_count),
        "queued_jobs_count": int(queued_jobs_count),
        "metrics": m,
    }


def apply_torch_thread_budget(torch_threads: int) -> bool:
    """
    Dynamically applies PyTorch intra-op CPU thread budget ONLY if `torch` is already imported
    (preserves zero-RAM startup guarantee). Returns True if applied.
    """
    t = max(1, min(16, int(torch_threads or 1)))
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    try:
        torch_mod.set_num_threads(t)
        return True
    except Exception:
        return False
