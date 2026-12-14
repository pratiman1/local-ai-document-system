"""
invoiceflow/module_guard.py
---------------------------
Route & service middleware guard for the decoupled `invoiceflow_ai` module.
When an Administrator switches `invoiceflow_ai` OFF, all InvoiceFlow services and UI
entry points fail cleanly with `InvoiceFlowDisabledError` while preserving 100% of stored
invoices, master data, and ERP configurations.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

from typing import Any, Optional

from services.module_registry import INVOICEFLOW_MODULE_KEY, is_module_enabled


class InvoiceFlowDisabledError(PermissionError):
    """Raised when a caller invokes an InvoiceFlow AI endpoint while the module is OFF."""


def require_invoiceflow_enabled(
    auth_db: Any,
    *,
    tenant_id: Optional[str] = None,
) -> None:
    """Middleware guard: raises `InvoiceFlowDisabledError` if `invoiceflow_ai` is disabled."""
    if not is_module_enabled(auth_db, INVOICEFLOW_MODULE_KEY, tenant_id=tenant_id):
        raise InvoiceFlowDisabledError(
            "Klingua InvoiceFlow AI module is currently disabled by your Administrator. "
            "Ask an Admin to enable it under Admin & Governance -> Module Controls."
        )


def render_invoiceflow_disabled_fallback(st: Any) -> None:
    """Clean UI fallback card if a disabled InvoiceFlow view is ever rendered directly."""
    st.info(
        "🔒 **Klingua InvoiceFlow AI — Module Disabled by Administrator**\n\n"
        "Your Administrator has switched the InvoiceFlow AI (VIM & ERP) module OFF. "
        "All existing invoices, vendor/PO mirrors, approval histories, and ERP profiles are safely preserved "
        "and will reappear automatically once re-enabled."
    )
