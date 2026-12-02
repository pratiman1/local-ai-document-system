"""
tests/test_web_app.py
---------------------
Verifies `web_app.py` Streamlit interface:
1. Imports cleanly with PySide6 completely blocked and zero `ui.*` modules loaded.
2. Reads server settings from environment variables.
3. Isolates each user session & job via `TenantJobContext` + `StorageManager`.
4. Handles both PDF and PNG image uploads through `run_web_pipeline()`.
5. Keeps online API keys strictly in-memory via `request_credentials_scope()` and never
   writes them to disk or audit logs.
"""

from __future__ import annotations

import io
import subprocess
import sys
from pathlib import Path
from typing import List

import pymupdf
import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import web_app
from services.storage_manager import StorageManager
from translation.base_translator import TranslationOutput, Translator


class _MockTranslator(Translator):
    def get_name(self) -> str:
        return "MockWebTranslator"

    def is_available(self) -> bool:
        return True

    def supported_pairs(self):
        return [("eng", "hin")]

    def is_pair_supported(self, source: str, target: str) -> bool:
        return True

    def get_installation_instructions(self, pair=None) -> str:
        return ""

    def translate(self, text: str, source_lang: str, target_lang: str) -> TranslationOutput:
        return TranslationOutput(
            translated_text=f"अनुवाद: {text}",
            source_language=source_lang,
            target_language=target_lang,
            engine_name=self.get_name(),
        )


class _MockOnlineProvider:
    model_name = "mock-model"
    is_local = False

    def __init__(self):
        self.seen_key = None

    def name(self) -> str:
        return "OpenAI"

    def enhance(self, text: str, **kwargs) -> str:
        from services.keychain_manager import get_api_key
        self.seen_key = get_api_key("openai")
        return text


def _make_pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_textbox(pymupdf.Rect(50, 60, 540, 200), text, fontsize=11)
    raw = doc.tobytes(deflate=True)
    doc.close()
    return raw


def _make_png_bytes() -> bytes:
    img = Image.new("RGB", (200, 120), (255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_web_app_imports_without_pyside6_or_ui():
    probe = r"""
import importlib.abc, sys

class _BlockPySide6(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "PySide6" or fullname.startswith("PySide6."):
            raise ModuleNotFoundError("PySide6 blocked")
        return None

sys.meta_path.insert(0, _BlockPySide6())
import web_app

ui_mods = [m for m in sys.modules if m == "ui" or m.startswith("ui.")]
qt_mods = [m for m in sys.modules if m == "PySide6" or m.startswith("PySide6.")]
assert ui_mods == [], f"Unexpected ui imports: {ui_mods}"
assert qt_mods == [], f"Unexpected PySide6 imports: {qt_mods}"
assert callable(web_app.run_web_pipeline)
print("WEB_HEADLESS_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "WEB_HEADLESS_OK" in proc.stdout


def test_web_app_env_settings_and_tenant_isolated_pdf_pipeline(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    monkeypatch.setenv("LOCALAI_STORAGE_ROOT", str(tmp_path / "storage"))
    monkeypatch.setenv("LOCALAI_MAX_UPLOAD_MB", "25")
    monkeypatch.setenv("LOCALAI_OCR_DPI", "150")

    settings = web_app.load_server_settings()
    assert settings.execution_mode == "server"
    assert settings.max_upload_mb == 25
    assert settings.ocr_dpi == 150
    assert settings.storage_root == (tmp_path / "storage").resolve()

    sm = StorageManager(base_dir=settings.storage_root)
    ctx_a = web_app.mint_job_context("sess_tenant_a", "usr_a", "job_a1")
    ctx_b = web_app.mint_job_context("sess_tenant_b", "usr_b", "job_b1")

    stages: List[float] = []
    res_a = web_app.run_web_pipeline(
        file_bytes=_make_pdf_bytes("This is a sample English document for tenant A."),
        original_filename="report_a.pdf",
        source_lang="eng",
        target_lang="hin",
        mode="offline",
        ctx=ctx_a,
        storage_manager=sm,
        settings=settings,
        translator=_MockTranslator(),
        stage_cb=lambda frac, msg: stages.append(frac),
    )
    assert res_a["export_pdf_bytes"].startswith(b"%PDF-")
    assert res_a["page_count"] == 1
    assert stages[-1] == 1.0

    # Verify tenant A files live strictly under tenants/sess_tenant_a/jobs/job_a1
    tenant_a_dir = settings.storage_root / "tenants" / "sess_tenant_a" / "jobs" / "job_a1"
    tenant_b_dir = settings.storage_root / "tenants" / "sess_tenant_b" / "jobs" / "job_b1"
    assert tenant_a_dir.is_dir()
    assert not tenant_b_dir.exists()

    # Verify image upload works too (wrapped to single-page PDF in tenant B's isolated folder)
    img_pdf_path = web_app.prepare_uploaded_pdf(
        _make_png_bytes(),
        "scan_page.png",
        ctx=ctx_b,
        storage_manager=sm,
        max_upload_mb=25,
    )
    assert img_pdf_path.is_file()
    assert str(img_pdf_path).startswith(str(tenant_b_dir))


def test_web_app_online_api_key_never_written_to_disk(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    sm = StorageManager(base_dir=tmp_path / "storage")
    ctx = web_app.mint_job_context("sess_secret_check", "usr_s", "job_s1")
    secret_key = "sk-test-super-secret-never-persist-9999"
    provider = _MockOnlineProvider()

    res = web_app.run_web_pipeline(
        file_bytes=_make_pdf_bytes("Confidential contract text for online enhancement."),
        original_filename="contract.pdf",
        source_lang="eng",
        target_lang="hin",
        mode="online",
        provider_name="openai",
        api_key=secret_key,
        ctx=ctx,
        storage_manager=sm,
        translator=_MockTranslator(),
        custom_provider=provider,
    )
    assert res["export_pdf_bytes"].startswith(b"%PDF-")
    assert provider.seen_key == secret_key

    # Scan every file written under storage to prove secret_key was NEVER written to disk
    for fpath in (tmp_path / "storage").rglob("*"):
        if fpath.is_file():
            raw = fpath.read_bytes()
            assert secret_key.encode("utf-8") not in raw, f"API key leaked to disk in {fpath}"
