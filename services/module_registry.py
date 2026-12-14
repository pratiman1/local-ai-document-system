"""
services/module_registry.py
---------------------------
Centralized feature-flag registry & TTL cache for admin-toggleable modules
(such as `nyayaflow_ai`). Guarantees zero coupling between Document Translator
and optional modules.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, Optional, Tuple

NYAYAFLOW_MODULE_KEY = "nyayaflow_ai"
INVOICEFLOW_MODULE_KEY = "invoiceflow_ai"
AI_CORRECTION_STUDIO_MODULE_KEY = "ai_correction_studio"

_CACHE_LOCK = threading.Lock()
_FLAG_CACHE: Dict[Tuple[str, str, str], Tuple[float, bool]] = {}
_CACHE_TTL_SEC = 5.0


def invalidate_module_cache(module_key: Optional[str] = None) -> None:
    """Clears cached module flags immediately after an Admin toggle."""
    with _CACHE_LOCK:
        if module_key is None:
            _FLAG_CACHE.clear()
        else:
            clean = str(module_key).strip().lower()
            for k in [key for key in _FLAG_CACHE if key[1] == clean]:
                _FLAG_CACHE.pop(k, None)


def is_module_enabled(
    auth_db: Any,
    module_key: str = NYAYAFLOW_MODULE_KEY,
    *,
    tenant_id: Optional[str] = None,
    default_enabled: bool = True,
) -> bool:
    """Cached, fail-safe feature-flag lookup backed by `AuthDatabase.is_module_enabled`."""
    if auth_db is None or not hasattr(auth_db, "is_module_enabled"):
        return bool(default_enabled)
    db_id = str(getattr(auth_db, "db_path", id(auth_db)))
    clean_key = str(module_key or "").strip().lower()
    clean_tid = str(tenant_id or "").strip()
    cache_key = (db_id, clean_key, clean_tid)
    now = time.monotonic()

    with _CACHE_LOCK:
        hit = _FLAG_CACHE.get(cache_key)
        if hit is not None and (now - hit[0]) < _CACHE_TTL_SEC:
            return hit[1]

    val = bool(auth_db.is_module_enabled(clean_key, tenant_id=clean_tid or None, default_enabled=default_enabled))
    with _CACHE_LOCK:
        _FLAG_CACHE[cache_key] = (now, val)
    return val


def set_module_enabled(
    auth_db: Any,
    actor: Any,
    module_key: str,
    enabled: bool,
) -> Dict[str, Any]:
    """Admin-only module toggle that persists to SQLite and invalidates cache immediately."""
    res = auth_db.set_module_enabled(actor, module_key, bool(enabled))
    invalidate_module_cache(module_key)
    return res


def set_tenant_module_override(
    auth_db: Any,
    actor: Any,
    tenant_id: str,
    module_key: str,
    enabled: Optional[bool],
) -> None:
    """Admin-only per-workspace override that invalidates cache immediately."""
    auth_db.set_tenant_module_override(actor, tenant_id, module_key, enabled)
    invalidate_module_cache(module_key)
