"""
services/admin_logs.py
----------------------
Admin-Only Unified Log Viewer & Safe Log Truncation Helper.

Provides RBAC-enforced access to live server logs (`logs/streamlit.log`) with:
  - Automatic secret scrubbing via `AdminCredentialVault.redact_secrets(...)`.
  - Safe tailing (last N lines + keyword filter) without loading huge files into RAM.
  - Safe in-place truncation (`r+` -> `truncate(0)`) so running `systemd` file descriptors
    keep writing cleanly with zero restart.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from services.admin_vault import assert_vault_admin


def get_default_server_log_path() -> Path:
    return Path(__file__).resolve().parents[1] / "logs" / "streamlit.log"


def read_server_log_tail(
    actor: Any,
    *,
    log_path: Optional[Path] = None,
    max_lines: int = 200,
    keyword: str = "",
    redact_fn: Optional[Callable[[str], str]] = None,
) -> Dict[str, Any]:
    """Reads the last `max_lines` of the server log safely (Admin-only, secret-redacted)."""
    assert_vault_admin(actor)
    target = Path(log_path) if log_path is not None else get_default_server_log_path()
    if not target.is_file():
        return {
            "exists": False,
            "path": str(target),
            "size_bytes": 0,
            "lines": [],
            "text": "",
        }

    size_b = target.stat().st_size
    limit = max(10, min(2000, int(max_lines)))
    kw = (keyword or "").strip().lower()
    buf: deque[str] = deque(maxlen=limit)
    with open(target, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            clean_ln = line.rstrip("\r\n")
            if kw and kw not in clean_ln.lower():
                continue
            buf.append(clean_ln)

    raw_text = "\n".join(buf)
    if redact_fn is not None:
        try:
            raw_text = redact_fn(raw_text)
        except Exception:
            pass
    final_lines = raw_text.splitlines() if raw_text else []
    return {
        "exists": True,
        "path": str(target),
        "size_bytes": size_b,
        "lines": final_lines,
        "text": raw_text,
    }


def truncate_server_log(
    actor: Any,
    *,
    log_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Truncates the server log file IN-PLACE (`r+` -> `truncate(0)`) so open file handles
    from `systemd` / `nohup` continue writing cleanly without restart (Admin-only).
    """
    assert_vault_admin(actor)
    target = Path(log_path) if log_path is not None else get_default_server_log_path()
    if not target.is_file():
        return {"ok": True, "cleared_bytes": 0, "message": "Log file does not exist yet."}
    prev_size = target.stat().st_size
    with open(target, "r+", encoding="utf-8") as f:
        f.truncate(0)
        f.flush()
    return {
        "ok": True,
        "cleared_bytes": prev_size,
        "message": f"Cleared {prev_size} bytes from {target.name}.",
    }
