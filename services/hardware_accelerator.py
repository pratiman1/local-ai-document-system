"""
services/hardware_accelerator.py
--------------------------------
Phase 22: Seamless CPU -> GPU Auto-Scaling & Safe Device Memory Manager.

Features:
- Auto-detects `cuda` (NVIDIA GPU + VRAM GB + BF16/FP16), `mps` (Apple Silicon), or `cpu`
  without eagerly importing PyTorch unless needed or explicitly probed.
- Respects `LOCALAI_DEVICE` (`auto` | `cpu` | `cuda` | `mps`) and `LOCALAI_TORCH_THREADS`.
- Computes optimal precision (`float32` on CPU; `bfloat16`/`float16` on GPU), VRAM-scaled
  `batch_size` (`1` on CPU VPS -> `8..32` on GPU), and `num_beams` (`1..2` on CPU -> `4` on
  GPU for human-grade translation fluency).
- Provides `safe_empty_device_cache()` guarding `torch.mps.empty_cache()` with
  `current_allocated_memory() > 0` to eliminate macOS MPS segfaults.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import gc
import os
import sys
from typing import Any, Dict, Optional

try:
    import psutil as _psutil
except Exception:  # pragma: no cover
    _psutil = None

VALID_DEVICE_MODES = ("auto", "cpu", "cuda", "mps")


def _probe_torch_hardware(torch_mod: Optional[Any] = None) -> Dict[str, Any]:
    """Safely inspects PyTorch CUDA/MPS capabilities without crashing if torch is absent."""
    tm = torch_mod
    if tm is None:
        try:
            import torch as _torch
            tm = _torch
        except Exception:
            return {
                "torch_available": False,
                "cuda_available": False,
                "mps_available": False,
                "gpu_name": "",
                "vram_total_gb": 0.0,
                "vram_free_gb": 0.0,
                "bf16_supported": False,
            }

    cuda_ok = False
    gpu_name = ""
    vram_total_gb = 0.0
    vram_free_gb = 0.0
    bf16_ok = False
    try:
        if hasattr(tm, "cuda") and tm.cuda.is_available():
            cuda_ok = True
            try:
                gpu_name = str(tm.cuda.get_device_name(0))
            except Exception:
                gpu_name = "NVIDIA CUDA GPU"
            try:
                free_b, total_b = tm.cuda.mem_get_info(0)
                vram_free_gb = round(float(free_b) / (1024.0 ** 3), 2)
                vram_total_gb = round(float(total_b) / (1024.0 ** 3), 2)
            except Exception:
                try:
                    props = tm.cuda.get_device_properties(0)
                    vram_total_gb = round(float(getattr(props, "total_memory", 0)) / (1024.0 ** 3), 2)
                    vram_free_gb = vram_total_gb
                except Exception:
                    pass
            try:
                bf16_ok = bool(getattr(tm.cuda, "is_bf16_supported", lambda: False)())
            except Exception:
                bf16_ok = False
    except Exception:
        cuda_ok = False

    mps_ok = False
    try:
        backends = getattr(tm, "backends", None)
        mps_mod = getattr(backends, "mps", None)
        if mps_mod is not None and callable(getattr(mps_mod, "is_available", None)):
            mps_ok = bool(mps_mod.is_available())
    except Exception:
        mps_ok = False

    return {
        "torch_available": True,
        "cuda_available": cuda_ok,
        "mps_available": mps_ok,
        "gpu_name": gpu_name if cuda_ok else ("Apple Silicon GPU (MPS)" if mps_ok else ""),
        "vram_total_gb": vram_total_gb,
        "vram_free_gb": vram_free_gb,
        "bf16_supported": bf16_ok,
    }


def detect_hardware_profile(
    *,
    device_override: Optional[str] = None,
    torch_mod: Optional[Any] = None,
    ram_total_gb: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Detects active compute hardware and returns optimal precision, batch size, and beam width
    for seamless CPU -> GPU scaling.
    """
    req = (device_override or os.environ.get("LOCALAI_DEVICE") or "auto").strip().lower()
    if req not in VALID_DEVICE_MODES:
        req = "auto"

    hw = _probe_torch_hardware(torch_mod=torch_mod)
    sys_ram_gb = ram_total_gb
    if sys_ram_gb is None and _psutil is not None:
        try:
            sys_ram_gb = round(float(_psutil.virtual_memory().total) / (1024.0 ** 3), 2)
        except Exception:
            sys_ram_gb = 4.0
    if sys_ram_gb is None:
        sys_ram_gb = 4.0

    # Resolve target device
    if req == "cuda":
        device = "cuda" if hw["cuda_available"] else "cpu"
    elif req == "mps":
        device = "mps" if hw["mps_available"] else "cpu"
    elif req == "cpu":
        device = "cpu"
    else:
        if hw["cuda_available"]:
            device = "cuda"
        elif hw["mps_available"]:
            device = "mps"
        else:
            device = "cpu"

    if device == "cuda":
        vram = float(hw["vram_total_gb"] or 0.0)
        dtype_name = "bfloat16" if hw["bf16_supported"] else "float16"
        if vram >= 20.0:
            batch_size, num_beams = 32, 4
        elif vram >= 10.0:
            batch_size, num_beams = 16, 4
        elif vram >= 6.0:
            batch_size, num_beams = 8, 4
        else:
            batch_size, num_beams = 4, 3
        badge = f"🟢 NVIDIA GPU ({hw['gpu_name'] or 'CUDA'} · {vram:.1f} GB VRAM · {dtype_name.upper()})"
        tier = "gpu_cuda"
    elif device == "mps":
        dtype_name = "float16"
        batch_size = 8 if sys_ram_gb >= 16.0 else 4
        num_beams = 3 if sys_ram_gb >= 16.0 else 2
        badge = f"🟢 Apple GPU (MPS · {dtype_name.upper()})"
        tier = "gpu_mps"
    else:
        dtype_name = "float32"
        # Respect VPS low-RAM discipline on <= 6 GB hosts
        if sys_ram_gb <= 6.0:
            batch_size, num_beams = 1, 1
        elif sys_ram_gb <= 12.0:
            batch_size, num_beams = 2, 2
        else:
            batch_size, num_beams = 4, 2
        badge = f"🖥️ CPU Mode ({os.cpu_count() or 1} cores · {sys_ram_gb:.1f} GB RAM · FP32)"
        tier = "cpu"

    return {
        "requested_mode": req,
        "device": device,
        "tier": tier,
        "dtype_name": dtype_name,
        "recommended_batch_size": batch_size,
        "recommended_num_beams": num_beams,
        "max_concurrent_ml_slots": 1,
        "gpu_available": bool(hw["cuda_available"] or hw["mps_available"]),
        "cuda_available": bool(hw["cuda_available"]),
        "mps_available": bool(hw["mps_available"]),
        "gpu_name": hw["gpu_name"],
        "vram_total_gb": hw["vram_total_gb"],
        "vram_free_gb": hw["vram_free_gb"],
        "bf16_supported": bool(hw["bf16_supported"]),
        "system_ram_gb": round(float(sys_ram_gb), 2),
        "cpu_cores": int(os.cpu_count() or 1),
        "status_badge": badge,
    }


def resolve_torch_dtype(dtype_name: str, torch_mod: Optional[Any] = None) -> Any:
    """Resolves `'bfloat16' | 'float16' | 'float32'` to the actual `torch.dtype` object."""
    tm = torch_mod
    if tm is None:
        if "torch" not in sys.modules:
            try:
                import torch as _torch
                tm = _torch
            except Exception:
                return None
        else:
            tm = sys.modules["torch"]
    return getattr(tm, dtype_name, getattr(tm, "float32", None))


def safe_empty_device_cache() -> None:
    """
    Safely frees GPU/MPS caches without crashing on CPU-only machines or uninitialized
    macOS MPS allocators (`current_allocated_memory() > 0` guard prevents segfaults).
    """
    gc.collect()
    tm = sys.modules.get("torch")
    if tm is None:
        return
    try:
        if hasattr(tm, "cuda") and tm.cuda.is_available():
            tm.cuda.empty_cache()
    except Exception:
        pass
    try:
        backends = getattr(tm, "backends", None)
        mps_b = getattr(backends, "mps", None)
        mps_mod = getattr(tm, "mps", None)
        if (
            mps_b is not None
            and mps_b.is_available()
            and mps_mod is not None
            and hasattr(mps_mod, "empty_cache")
            and hasattr(mps_mod, "current_allocated_memory")
            and mps_mod.current_allocated_memory() > 0
        ):
            mps_mod.empty_cache()
    except Exception:
        pass
