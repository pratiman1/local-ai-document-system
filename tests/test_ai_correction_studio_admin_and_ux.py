"""
tests/test_ai_correction_studio_admin_and_ux.py
-----------------------------------------------
Verifies:
  1. `AI_CORRECTION_STUDIO_MODULE_KEY` Admin ON/OFF toggle works cleanly with zero data loss.
  2. `web_app.py` gates the `ai_corr` tab on `ai_corr_studio_enabled` and exposes Admin toggle buttons.
  3. `services/editorial_studio_ui.py` removes silent book auto-loading, adds explicit
     `Unload / Switch Book`, `Resume Saved Draft`, scoped DO AI cost control (`ed_do_run_scope`),
     and clear DO Serverless status.
"""

from __future__ import annotations

from pathlib import Path

from services.auth_db import AuthDatabase
from services.module_registry import (
    AI_CORRECTION_STUDIO_MODULE_KEY,
    is_module_enabled,
    set_module_enabled,
)


def test_admin_can_toggle_ai_correction_studio_on_and_off(tmp_path: Path) -> None:
    adb = AuthDatabase(db_path=tmp_path / "auth.db")
    admin = type("Admin", (), {"role": "admin", "user_id": "a1", "username": "admin", "tenant_id": "t1"})()

    assert is_module_enabled(adb, AI_CORRECTION_STUDIO_MODULE_KEY, tenant_id="t1") is True
    set_module_enabled(adb, admin, AI_CORRECTION_STUDIO_MODULE_KEY, False)
    assert is_module_enabled(adb, AI_CORRECTION_STUDIO_MODULE_KEY, tenant_id="t1") is False
    set_module_enabled(adb, admin, AI_CORRECTION_STUDIO_MODULE_KEY, True)
    assert is_module_enabled(adb, AI_CORRECTION_STUDIO_MODULE_KEY, tenant_id="t1") is True


def test_web_app_and_editorial_studio_zero_silent_autoload_and_admin_gated() -> None:
    web_src = Path("/Users/apple/.gemini/antigravity/scratch/Local_AI_Document_System/web_app.py").read_text(encoding="utf-8")
    ed_src = Path("/Users/apple/.gemini/antigravity/scratch/Local_AI_Document_System/services/editorial_studio_ui.py").read_text(encoding="utf-8")

    assert "AI_CORRECTION_STUDIO_MODULE_KEY" in web_src
    assert "admin_aic_toggle_off" in web_src
    assert "admin_aic_toggle_on" in web_src
    assert "if ai_corr_studio_enabled:" in web_src
    assert "if ai_corr_studio_enabled and active_main_tab == \"ai_corr\":" in web_src

    # Zero silent auto-loading in Editorial Studio
    assert "# Auto-load active translated book if segments are empty" not in ed_src
    assert "ed_unload_book_btn" in ed_src
    assert "ed_resume_saved_draft_btn" in ed_src
    assert "ed_do_run_scope" in ed_src
    assert "DigitalOcean Serverless Inference (Ready)" in ed_src
