"""
services/ollama_manager.py
--------------------------
Admin-managed Local Ubuntu Ollama Subsystem Controller (`127.0.0.1:11434`).
Provides:
  - Live status check (binary installed, daemon running, PID, installed models, host RAM).
  - Admin-only `start_ollama`, `stop_ollama`, `restart_ollama` bound strictly to loopback.
  - Automatic best-installed-model selector for human-grade Indic/English polishing.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from services.safe_http import urlopen_no_redirect
from typing import Any, Dict, List, Optional, Sequence, Tuple

from services.admin_vault import assert_vault_admin

_ALLOWED_LOOPBACK = frozenset({"127.0.0.1", "localhost", "::1"})

# Best-to-lightest preference order for Human-Grade Indic/English polishing & alignment
PREFERRED_OLLAMA_POLISH_MODELS: Tuple[str, ...] = (
    "qwen2.5:7b-instruct",
    "qwen2.5:3b-instruct",
    "qwen2.5:1.5b-instruct",
    "gemma2:2b",
    "llama3.2:3b",
    "qwen2.5:0.5b",
)

_MANAGED_PROC: Optional[subprocess.Popen] = None


def normalize_ollama_host(raw_url: str = "http://127.0.0.1:11434") -> str:
    """Validates loopback-only Ollama host (strips trailing `/v1` if provided)."""
    url = (raw_url or "http://127.0.0.1:11434").strip().rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3].rstrip("/")
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() != "http":
        raise ValueError("Ollama host must use http:// loopback URL.")
    host = (parsed.hostname or "").strip().lower()
    if host not in _ALLOWED_LOOPBACK:
        raise ValueError(f"SSRF Guard: Ollama host '{host}' must be loopback (127.0.0.1 / localhost / ::1).")
    return url


def select_best_installed_ollama_model(
    installed_models: Sequence[str],
    requested_model: str = "",
) -> str:
    """
    Picks the requested model if installed; otherwise auto-selects the strongest
    installed model for Indic/English literary polishing.
    """
    clean_installed = [str(m).strip() for m in (installed_models or []) if str(m).strip()]
    if not clean_installed:
        return (requested_model or "qwen2.5:1.5b-instruct").strip()
    if requested_model and requested_model.strip() in clean_installed:
        return requested_model.strip()
    for pref in PREFERRED_OLLAMA_POLISH_MODELS:
        if pref in clean_installed:
            return pref
    return clean_installed[0]


def _read_host_ram_gb() -> Tuple[Optional[float], Optional[float]]:
    """Returns `(total_gb, available_gb)` using psutil or Linux `/proc/meminfo`."""
    try:
        import psutil
        vm = psutil.virtual_memory()
        return round(vm.total / (1024 ** 3), 2), round(vm.available / (1024 ** 3), 2)
    except Exception:
        pass
    try:
        if os.path.isfile("/proc/meminfo"):
            info: Dict[str, int] = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        info[parts[0].rstrip(":")] = int(parts[1])
            tot = info.get("MemTotal")
            avail = info.get("MemAvailable", info.get("MemFree"))
            if tot:
                return round(tot / (1024 ** 2), 2), round((avail or 0) / (1024 ** 2), 2)
    except Exception:
        pass
    return None, None


def _read_host_gpu_info(
    subprocess_runner: Optional[Any] = None,
) -> Dict[str, Any]:
    """Queries `nvidia-smi` (shell=False, 2s timeout) for GPU name and VRAM telemetry."""
    if subprocess_runner is None and shutil.which("nvidia-smi") is None:
        return {"gpu_available": False, "gpu_name": "", "gpu_vram_total_gb": None, "gpu_vram_free_gb": None}
    runner = subprocess_runner if subprocess_runner is not None else subprocess.run
    try:
        proc = runner(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
            shell=False,
        )
        if getattr(proc, "returncode", 1) == 0:
            first_line = (getattr(proc, "stdout", "") or "").strip().splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            if len(parts) >= 3:
                tot_mb = float(parts[1])
                free_mb = float(parts[2])
                return {
                    "gpu_available": True,
                    "gpu_name": parts[0],
                    "gpu_vram_total_gb": round(tot_mb / 1024.0, 2),
                    "gpu_vram_free_gb": round(free_mb / 1024.0, 2),
                }
    except Exception:
        pass
    return {"gpu_available": False, "gpu_name": "", "gpu_vram_total_gb": None, "gpu_vram_free_gb": None}


_OLLAMA_STATUS_CACHE_LOCK = threading.Lock()
_OLLAMA_STATUS_CACHE: Dict[Tuple[str, int, int], Tuple[float, Dict[str, Any]]] = {}
_OLLAMA_STATUS_CACHE_TTL_SEC = 15.0


def invalidate_ollama_status_cache() -> None:
    """Clears cached Ollama status probes immediately (and `translation_models` probe cache if loaded)."""
    with _OLLAMA_STATUS_CACHE_LOCK:
        _OLLAMA_STATUS_CACHE.clear()
    tm_mod = sys.modules.get("services.translation_models")
    inv_fn = getattr(tm_mod, "invalidate_ollama_models_cache", None)
    if callable(inv_fn):
        inv_fn()


def get_ollama_status(
    host_url: str = "http://127.0.0.1:11434",
    *,
    timeout: float = 1.5,
    gpu_runner: Optional[Any] = None,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """Probes local loopback Ollama daemon, installed models, binary presence, RAM & GPU VRAM readiness."""
    clean_host = normalize_ollama_host(host_url)
    can_cache = bool(use_cache and gpu_runner is None)
    cache_key = (clean_host, id(urlopen_no_redirect), id(shutil.which))
    if can_cache:
        now_m = time.monotonic()
        with _OLLAMA_STATUS_CACHE_LOCK:
            hit = _OLLAMA_STATUS_CACHE.get(cache_key)
            if hit is not None and (now_m - hit[0]) < _OLLAMA_STATUS_CACHE_TTL_SEC:
                return dict(hit[1], models=list(hit[1].get("models") or []))
    binary = shutil.which("ollama")
    total_gb, avail_gb = _read_host_ram_gb()
    gpu_info = _read_host_gpu_info(subprocess_runner=gpu_runner)
    running = False
    models: List[str] = []
    latency_ms: Optional[int] = None
    t0 = time.monotonic()
    try:
        req = urllib.request.Request(f"{clean_host}/api/tags", method="GET")
        with urlopen_no_redirect(req, timeout=max(0.3, float(timeout))) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            payload = json.loads(body) if body.strip() else {}
            models = [
                str(m.get("name") or m.get("model") or "")
                for m in (payload.get("models") or [])
                if isinstance(m, dict) and (m.get("name") or m.get("model"))
            ]
            running = True
            latency_ms = int(round((time.monotonic() - t0) * 1000))
    except Exception:
        running = False

    if not binary and not running:
        readiness = "Ollama binary not installed on this server"
    elif running:
        readiness = f"Running ({len(models)} model(s) ready)"
    else:
        readiness = "Stopped (0 MB RAM used)"

    res = {
        "host_url": clean_host,
        "binary_installed": bool(binary),
        "binary_path": binary or "",
        "running": running,
        "models": models,
        "recommended_model": select_best_installed_ollama_model(models),
        "latency_ms": latency_ms,
        "ram_total_gb": total_gb,
        "ram_available_gb": avail_gb,
        "gpu_available": gpu_info["gpu_available"],
        "gpu_name": gpu_info["gpu_name"],
        "gpu_vram_total_gb": gpu_info["gpu_vram_total_gb"],
        "gpu_vram_free_gb": gpu_info["gpu_vram_free_gb"],
        "readiness_label": readiness,
    }
    if can_cache:
        with _OLLAMA_STATUS_CACHE_LOCK:
            _OLLAMA_STATUS_CACHE[cache_key] = (time.monotonic(), dict(res, models=list(models)))
    return res


def start_ollama(actor: Any, host_url: str = "http://127.0.0.1:11434") -> Dict[str, Any]:
    """Starts `ollama serve` bound to loopback (Admin-only)."""
    global _MANAGED_PROC
    assert_vault_admin(actor)
    clean_host = normalize_ollama_host(host_url)
    invalidate_ollama_status_cache()
    st = get_ollama_status(clean_host, timeout=1.0, use_cache=False)
    if st["running"]:
        return {"ok": True, "message": "Local Ollama is already running.", "status": st}
    if not st["binary_installed"]:
        return {
            "ok": False,
            "message": "Ollama binary is not installed on this server. Use DigitalOcean Serverless Inference instead, or install Ollama.",
            "status": st,
        }
    parsed = urllib.parse.urlparse(clean_host)
    bind_addr = f"{parsed.hostname or '127.0.0.1'}:{parsed.port or 11434}"
    env = dict(os.environ)
    if not (env.get("HOME") or "").strip():
        try:
            import pwd as _pwd
            env["HOME"] = _pwd.getpwuid(os.getuid()).pw_dir
        except Exception:
            env["HOME"] = "/root" if (hasattr(os, "geteuid") and os.geteuid() == 0) else "/tmp"
    env["OLLAMA_HOST"] = bind_addr
    env.setdefault("OLLAMA_KEEP_ALIVE", "-1")
    env.setdefault("OLLAMA_NUM_PARALLEL", os.environ.get("LOCALAI_OLLAMA_PARALLEL", "16"))
    env.setdefault("OLLAMA_CONTEXT_LENGTH", os.environ.get("LOCALAI_OLLAMA_NUM_CTX", "4096"))
    env.setdefault("OLLAMA_FLASH_ATTENTION", "1")
    _MANAGED_PROC = subprocess.Popen(
        [st["binary_path"], "serve"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
        start_new_session=True,
    )
    for _ in range(10):
        time.sleep(0.3)
        st_now = get_ollama_status(clean_host, timeout=0.8, use_cache=False)
        if st_now["running"]:
            invalidate_ollama_status_cache()
            return {"ok": True, "message": f"Started Local Ollama on {bind_addr}.", "status": st_now}
    return {
        "ok": False,
        "message": "Ollama process launched but did not respond on loopback within 3s.",
        "status": get_ollama_status(clean_host, timeout=0.8, use_cache=False),
    }


def stop_ollama(actor: Any, host_url: str = "http://127.0.0.1:11434") -> Dict[str, Any]:
    """Stops the local Ollama daemon to immediately reclaim server RAM (Admin-only)."""
    global _MANAGED_PROC
    assert_vault_admin(actor)
    clean_host = normalize_ollama_host(host_url)
    if _MANAGED_PROC is not None and _MANAGED_PROC.poll() is None:
        try:
            os.killpg(os.getpgid(_MANAGED_PROC.pid), signal.SIGTERM)
            _MANAGED_PROC.wait(timeout=3.0)
        except Exception:
            try:
                _MANAGED_PROC.kill()
            except Exception:
                pass
        _MANAGED_PROC = None
    # Also stop systemd/user-launched `ollama serve` if still listening
    if get_ollama_status(clean_host, timeout=0.6, use_cache=False)["running"]:
        try:
            subprocess.run(["pkill", "-f", "ollama serve"], check=False, timeout=3)
            time.sleep(0.5)
        except Exception:
            pass
    invalidate_ollama_status_cache()
    st_after = get_ollama_status(clean_host, timeout=0.8, use_cache=False)
    return {
        "ok": not st_after["running"],
        "message": "Local Ollama stopped (RAM freed)." if not st_after["running"] else "Ollama is managed by systemd; stop via `systemctl stop ollama`.",
        "status": st_after,
    }


def restart_ollama(actor: Any, host_url: str = "http://127.0.0.1:11434") -> Dict[str, Any]:
    """Restarts Local Ollama cleanly (Admin-only)."""
    assert_vault_admin(actor)
    stop_ollama(actor, host_url=host_url)
    time.sleep(0.4)
    return start_ollama(actor, host_url=host_url)


def pull_ollama_model(actor: Any, model_tag: str, host_url: str = "http://127.0.0.1:11434") -> Dict[str, Any]:
    """Pulls an official Ollama model tag (e.g. `qwen2.5:1.5b-instruct`) with safe $HOME & ANSI-cleaned output (Admin-only)."""
    import re as _re
    assert_vault_admin(actor)
    tag = (model_tag or "").strip()
    if not tag or any(c in tag for c in (";", "&", "|", "`", "$", " ", "\n", "\r")):
        return {"ok": False, "message": f"Invalid Ollama model tag: '{tag}'."}
    binary = shutil.which("ollama")
    if not binary:
        return {"ok": False, "message": "Ollama binary is not installed on this server."}
    env = dict(os.environ)
    if not (env.get("HOME") or "").strip():
        try:
            import pwd as _pwd
            env["HOME"] = _pwd.getpwuid(os.getuid()).pw_dir
        except Exception:
            env["HOME"] = "/root" if (hasattr(os, "geteuid") and os.geteuid() == 0) else "/tmp"
    parsed = urllib.parse.urlparse(normalize_ollama_host(host_url))
    env["OLLAMA_HOST"] = f"{parsed.hostname or '127.0.0.1'}:{parsed.port or 11434}"
    proc = subprocess.run([binary, "pull", tag], capture_output=True, text=True, timeout=600, check=False, env=env)
    if proc.returncode == 0:
        invalidate_ollama_status_cache()
        return {"ok": True, "message": f"✅ Pulled Ollama model `{tag}` successfully!"}
    raw = (proc.stderr or proc.stdout or f"exit {proc.returncode}")
    clean = _re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", raw)
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip() and not ln.strip().startswith("pulling manifest")]
    detail = (lines[-1] if lines else clean.strip()[-200:])[:260]
    return {"ok": False, "message": f"Failed to pull `{tag}`: {detail}"}
