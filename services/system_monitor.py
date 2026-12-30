"""
services/system_monitor.py
--------------------------
OS CPU/Memory/Disk performance monitor, task ETA estimator, and preflight
dependency checker/auto-installer for the Local AI Document System web UI.

- Zero PySide6 or UI dependencies (100% headless-safe on macOS and Linux).
- Uses `psutil` when available with automatic stdlib fallbacks so monitoring
  never fails even on minimal environments.
- Only allows installing an explicit allowlist of required Python packages.
"""

from __future__ import annotations

import importlib.util
import os
import platform
try:
    import resource
except ImportError:  # Windows has no POSIX `resource` module
    resource = None  # type: ignore[assignment]
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from config.settings import INDICTRANS2_MODELS_DIR
from ocr.language_mapping import map_app_lang_to_tesseract
from translation.indictrans2_mapping import get_model_direction, normalize_language_code

try:
    import psutil
    _HAS_PSUTIL = True
except ImportError:
    psutil = None
    _HAS_PSUTIL = False

# Allowlisted core Python dependencies: (import_name, pip_package_name)
REQUIRED_PYTHON_DEPS: Dict[str, str] = {
    "pymupdf": "pymupdf",
    "PIL": "Pillow",
    "reportlab": "reportlab",
    "pypdf": "pypdf",
    "streamlit": "streamlit",
    "psutil": "psutil",
    "torch": "torch",
    "transformers": "transformers",
    "sentencepiece": "sentencepiece",
}

_ALLOWED_PIP_PACKAGES = frozenset(REQUIRED_PYTHON_DEPS.values())


def format_duration(seconds: float) -> str:
    """Formats seconds into a compact human-readable duration string (e.g. '42s', '2m 15s')."""
    secs = max(0, int(round(float(seconds))))
    if secs < 60:
        return f"{secs}s"
    mins, rem = divmod(secs, 60)
    if mins < 60:
        return f"{mins}m {rem}s" if rem else f"{mins}m"
    hrs, rem_m = divmod(mins, 60)
    return f"{hrs}h {rem_m}m" if rem_m else f"{hrs}h"


def get_os_performance_metrics(storage_path: Optional[Path] = None) -> Dict[str, Any]:
    """
    Collects current OS CPU, memory, disk, and process RSS metrics safely.
    Works with `psutil` when installed and falls back cleanly to Python stdlib.
    """
    cpu_count = os.cpu_count() or 1
    try:
        load_1m = round(os.getloadavg()[0], 2)
    except (AttributeError, OSError):
        load_1m = 0.0

    # Process RSS
    if resource is not None:
        ru = resource.getrusage(resource.RUSAGE_SELF)
        if sys.platform == "darwin":
            process_rss_mb = round(ru.ru_maxrss / (1024 * 1024), 1)
        else:
            process_rss_mb = round(ru.ru_maxrss / 1024.0, 1)
    elif _HAS_PSUTIL and psutil is not None:
        try:
            process_rss_mb = round(psutil.Process().memory_info().rss / (1024 * 1024), 1)
        except Exception:
            process_rss_mb = 0.0
    else:
        process_rss_mb = 0.0

    cpu_percent = 0.0
    ram_total_gb = 0.0
    ram_used_gb = 0.0
    ram_avail_gb = 0.0
    ram_percent = 0.0

    if _HAS_PSUTIL and psutil is not None:
        try:
            cpu_percent = round(float(psutil.cpu_percent(interval=None)), 1)
            vm = psutil.virtual_memory()
            ram_total_gb = round(vm.total / (1024**3), 2)
            ram_used_gb = round((vm.total - vm.available) / (1024**3), 2)
            ram_avail_gb = round(vm.available / (1024**3), 2)
            ram_percent = round(float(vm.percent), 1)
            proc = psutil.Process(os.getpid())
            process_rss_mb = round(proc.memory_info().rss / (1024 * 1024), 1)
        except Exception:
            pass
    else:
        cpu_percent = round(min(100.0, (load_1m / max(1, cpu_count)) * 100.0), 1)
        # Linux /proc/meminfo fallback
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            try:
                vals: Dict[str, int] = {}
                for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                    parts = line.split()
                    if len(parts) >= 2 and parts[0].endswith(":"):
                        vals[parts[0][:-1]] = int(parts[1])
                tot_kb = vals.get("MemTotal", 0)
                avail_kb = vals.get("MemAvailable", vals.get("MemFree", 0))
                if tot_kb > 0:
                    ram_total_gb = round(tot_kb / (1024 * 1024), 2)
                    ram_avail_gb = round(avail_kb / (1024 * 1024), 2)
                    ram_used_gb = round((tot_kb - avail_kb) / (1024 * 1024), 2)
                    ram_percent = round(((tot_kb - avail_kb) / tot_kb) * 100.0, 1)
            except Exception:
                pass

    target_disk = Path(storage_path).resolve() if storage_path else Path.cwd()
    if not target_disk.exists():
        target_disk = target_disk.parent if target_disk.parent.exists() else Path.cwd()
    du = shutil.disk_usage(str(target_disk))
    disk_total_gb = round(du.total / (1024**3), 2)
    disk_free_gb = round(du.free / (1024**3), 2)
    disk_percent = round(((du.total - du.free) / max(1, du.total)) * 100.0, 1)

    return {
        "os_name": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "python_version": sys.version.split()[0],
        "cpu_count": cpu_count,
        "cpu_percent": cpu_percent,
        "load_avg_1m": load_1m,
        "ram_total_gb": ram_total_gb,
        "ram_used_gb": ram_used_gb,
        "ram_available_gb": ram_avail_gb,
        "ram_percent": ram_percent,
        "process_rss_mb": process_rss_mb,
        "disk_total_gb": disk_total_gb,
        "disk_free_gb": disk_free_gb,
        "disk_percent": disk_percent,
        "psutil_active": _HAS_PSUTIL,
    }


def estimate_task_duration_seconds(
    page_count: int,
    *,
    mode: str = "offline",
    cpu_count: Optional[int] = None,
    scanned_ocr: bool = False,
) -> Dict[str, Any]:
    """
    Provides an honest pre-run completion time estimate based on page count,
    CPU core count, OCR likelihood, and offline/online grammar mode.
    """
    pages = max(1, int(page_count))
    cores = max(1, int(cpu_count or os.cpu_count() or 2))
    core_factor = max(0.55, min(1.5, 4.0 / cores))

    # Approximate per-page CPU times (seconds)
    ocr_per_page = 1.8 if scanned_ocr else 0.15
    trans_per_page = 2.4 * core_factor
    grammar_per_page = 1.6 if (mode or "offline").lower() == "online" else 0.15
    align_export_per_page = 0.25

    expected = round(pages * (ocr_per_page + trans_per_page + grammar_per_page + align_export_per_page), 1)
    low = max(1.0, round(expected * 0.65, 1))
    high = max(low + 1.0, round(expected * 1.45, 1))

    return {
        "page_count": pages,
        "min_seconds": low,
        "expected_seconds": expected,
        "max_seconds": high,
        "human_expected": format_duration(expected),
        "human_range": f"{format_duration(low)} – {format_duration(high)}",
    }


def _get_installed_tesseract_langs() -> List[str]:
    if not shutil.which("tesseract"):
        return []
    try:
        proc = subprocess.run(
            ["tesseract", "--list-langs"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return []
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        return [ln for ln in lines if not ln.lower().startswith("list of available")]
    except Exception:
        return []


def check_runtime_dependencies(
    *,
    source_lang: str = "eng",
    target_lang: str = "hin",
    models_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Performs a read-only preflight check of:
      1. Required Python packages
      2. Tesseract binary & language pack for `source_lang`
      3. Local IndicTrans2 model weights for `(source_lang, target_lang)`
    """
    checks: List[Dict[str, Any]] = []
    missing_py: List[str] = []

    for mod_name, pip_name in REQUIRED_PYTHON_DEPS.items():
        installed = importlib.util.find_spec(mod_name) is not None
        if not installed:
            missing_py.append(pip_name)
        checks.append({
            "name": pip_name,
            "kind": "python_package",
            "ok": installed,
            "detail": "Installed" if installed else f"Missing (`pip install {pip_name}`)",
        })

    # Tesseract binary + language pack
    tess_bin = shutil.which("tesseract")
    tess_ok = tess_bin is not None
    tess_lang = map_app_lang_to_tesseract(source_lang)
    tess_langs = _get_installed_tesseract_langs() if tess_ok else []
    tess_lang_ok = tess_lang in tess_langs

    checks.append({
        "name": "tesseract-ocr",
        "kind": "system_binary",
        "ok": tess_ok,
        "detail": f"Found at {tess_bin}" if tess_ok else "Missing (`sudo apt-get install -y tesseract-ocr`)",
    })
    checks.append({
        "name": f"tesseract-ocr-{tess_lang}",
        "kind": "tesseract_lang",
        "ok": tess_lang_ok,
        "detail": (
            f"Language pack '{tess_lang}' available"
            if tess_lang_ok
            else f"Missing (`sudo apt-get install -y tesseract-ocr-{tess_lang}`)"
        ),
    })

    # IndicTrans2 local model check
    norm_src = normalize_language_code(source_lang) or source_lang
    norm_tgt = normalize_language_code(target_lang) or target_lang
    direction = None if norm_src == norm_tgt else get_model_direction(norm_src, norm_tgt)
    m_root = Path(models_root or INDICTRANS2_MODELS_DIR)
    model_ok = True
    model_detail = "Same-language bypass (no model needed)"
    if direction:
        d_dir = m_root / direction
        files = [f.name.lower() for f in d_dir.iterdir() if f.is_file()] if d_dir.is_dir() else []
        has_w = any(f.endswith((".safetensors", ".bin", ".pt", ".onnx")) for f in files)
        has_t = any(("tokenizer" in f or "spm" in f or "config.json" in f) for f in files)
        model_ok = has_w and has_t
        model_detail = (
            f"Local weights ready in `models/indictrans2/{direction}`"
            if model_ok
            else f"Missing local weights in `models/indictrans2/{direction}`"
        )
    checks.append({
        "name": f"indictrans2 ({direction or 'none'})",
        "kind": "ml_model",
        "ok": model_ok,
        "detail": model_detail,
    })

    all_ready = (len(missing_py) == 0) and tess_ok and model_ok
    return {
        "ready": all_ready,
        "missing_python_packages": missing_py,
        "tesseract_available": tess_ok,
        "tesseract_lang_code": tess_lang,
        "tesseract_lang_installed": tess_lang_ok,
        "indictrans2_direction": direction,
        "indictrans2_model_installed": model_ok,
        "checks": checks,
    }


def install_missing_python_dependencies(
    packages: Sequence[str],
    *,
    timeout_seconds: int = 300,
) -> Dict[str, Any]:
    """
    Safely installs only allowlisted missing Python packages via `python -m pip install`.
    Never executes arbitrary shell commands and never crashes on offline environments.
    """
    to_install = [p for p in packages if p in _ALLOWED_PIP_PACKAGES]
    rejected = [p for p in packages if p not in _ALLOWED_PIP_PACKAGES]
    if rejected:
        return {
            "success": False,
            "installed": [],
            "error": f"Rejected non-allowlisted package(s): {', '.join(rejected)}",
        }
    if not to_install:
        return {"success": True, "installed": [], "error": None}

    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", *to_install],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        if proc.returncode == 0:
            return {"success": True, "installed": list(to_install), "error": None}
        err_tail = (proc.stderr or proc.stdout or "").strip()[-400:]
        return {
            "success": False,
            "installed": [],
            "error": f"pip exited with code {proc.returncode}: {err_tail}",
        }
    except Exception as exc:
        return {
            "success": False,
            "installed": [],
            "error": f"Dependency installation failed: {exc}",
        }
