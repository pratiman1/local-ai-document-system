"""
nyayaflow/module_guard.py
-------------------------
Route & service middleware guard for the decoupled `nyayaflow_ai` module.
When an Administrator switches `nyayaflow_ai` OFF, all NyayaFlow services and UI
entry points fail cleanly with `ModuleDisabledError` while preserving 100% of data.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

from typing import Any, Optional

from services.module_registry import NYAYAFLOW_MODULE_KEY, is_module_enabled


class ModuleDisabledError(PermissionError):
    """Raised when a caller invokes a NyayaFlow AI endpoint while the module is OFF."""


def require_nyayaflow_enabled(
    auth_db: Any,
    *,
    tenant_id: Optional[str] = None,
) -> None:
    """Middleware guard: raises `ModuleDisabledError` if `nyayaflow_ai` is disabled."""
    if not is_module_enabled(auth_db, NYAYAFLOW_MODULE_KEY, tenant_id=tenant_id):
        raise ModuleDisabledError(
            "NyayaFlow AI module is currently disabled by your Administrator. "
            "Ask an Admin to enable it under Admin Governance -> Module Controls."
        )


def render_module_disabled_fallback(st: Any) -> None:
    """Clean UI fallback card if a disabled NyayaFlow view is ever rendered directly."""
    st.info(
        "🔒 **NyayaFlow AI — Module Disabled by Administrator**\n\n"
        "Your Administrator has switched the NyayaFlow AI legal module OFF. "
        "All existing cases, documents, and audit logs are safely preserved and will "
        "reappear automatically once re-enabled."
    )
