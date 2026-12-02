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

    def translate(self, text: str, source: str = "eng", target: str = "hin") -> TranslationOutput:
        return TranslationOutput(
            translated_text=f"अनुवाद: {text}",
            source_language=source,
            target_language=target,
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


def test_web_app_live_progress_queue_main_thread_heartbeat_and_side_by_side(tmp_path: Path, monkeypatch):
    """
    Verifies queue-backed live progress streaming:
    - All events are yielded on the caller's main thread (safe for Streamlit placeholders).
    - All 4 stages emit per-page progress strings ("Stage N of 4: ...").
    - Original and translated text arrive per page for the 2-column live feed.
    - Heartbeat events fire during slow pages to keep the WebSocket alive.
    - API keys never appear in any streamed event.
    """
    import threading
    import time

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    sm = StorageManager(base_dir=tmp_path / "storage")
    ctx = web_app.mint_job_context("sess_live_feed", "usr_live", "job_live_1")
    secret_key = "sk-live-stream-secret-8888"

    class _SlowMockTranslator(_MockTranslator):
        def translate(self, text: str, source: str = "eng", target: str = "hin") -> TranslationOutput:
            import re
            time.sleep(0.14)
            placeholders = " ".join(re.findall(r"__[A-Z0-9_]+__", text))
            return TranslationOutput(
                translated_text=f"यह अनुवादित हिन्दी पाठ {placeholders} है जो अनुवाद कार्यप्रवाह को स्पष्ट रूप से समझाता है।",
                source_language=source,
                target_language=target,
            )

        def translate_batch(self, texts, source="eng", target="hin", max_length=256):
            return [self.translate(t, source, target) for t in texts]

    # Create a 3-page PDF with body paragraphs in the main content area (not top header zone)
    doc = pymupdf.open()
    for i in range(1, 4):
        p = doc.new_page(width=595, height=842)
        p.insert_textbox(
            pymupdf.Rect(50, 160, 540, 320),
            f"Live source paragraph on page {i}. This document explains the translation workflow clearly.",
            fontsize=11,
        )
    pdf_bytes = doc.tobytes(deflate=True)
    doc.close()

    main_tid = threading.get_ident()
    events = []
    for ev in web_app.stream_web_pipeline_events(
        poll_interval=0.05,
        file_bytes=pdf_bytes,
        original_filename="three_pages.pdf",
        source_lang="eng",
        target_lang="hin",
        mode="online",
        provider_name="openai",
        api_key=secret_key,
        ctx=ctx,
        storage_manager=sm,
        translator=_SlowMockTranslator(),
        custom_provider=_MockOnlineProvider(),
    ):
        assert threading.get_ident() == main_tid, "Events must be yielded on caller/Streamlit main thread!"
        assert secret_key not in (ev.message or "")
        assert secret_key not in (ev.original_text or "")
        assert secret_key not in (ev.translated_text or "")
        events.append(ev)

    kinds = [e.kind for e in events]
    assert "progress" in kinds
    assert "heartbeat" in kinds, "Expected heartbeat keepalive ticks during slow translation pages"
    assert kinds[-1] == "done"

    progress_msgs = [e.message for e in events if e.kind == "progress"]
    assert any("Stage 1 of 4: OCR page 3 of 3" in m for m in progress_msgs)
    assert any("Stage 2 of 4: Translating page 3 of 3" in m for m in progress_msgs)
    assert any("Stage 3 of 4: Enhancing page 3 of 3" in m for m in progress_msgs)
    assert any("Stage 4 of 4: Exporting PDF page" in m for m in progress_msgs)

    # Verify per-page original + translated previews were delivered for all 3 pages
    trans_previews = {
        e.page_number: (e.original_text, e.translated_text)
        for e in events
        if e.kind == "progress" and e.stage_num == 2 and e.page_number is not None
    }
    assert set(trans_previews.keys()) == {1, 2, 3}
    for p_num, (orig, trans) in trans_previews.items():
        assert f"page {p_num}" in (orig or "")
        assert "अनुवादित" in (trans or "")

    final_res = events[-1].result
    assert final_res is not None
    assert final_res["export_pdf_bytes"].startswith(b"%PDF-")
    assert final_res["page_count"] == 3


def test_web_app_sequential_4_stages_then_export_format_and_book_folder(tmp_path: Path, monkeypatch):
    """
    Verifies the intuitive 2-phase interactive flow:
    1. `stream_processing_events` runs Stages 1->2->3->4 in strict sequence
       (OCR -> Language Conversion -> Grammar Correction -> Page Alignment).
    2. `export_processed_document` exports PDF + TXT ('both') without re-translating
       and stores files inside the tenant's sanitized local book folder.
    """
    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    sm = StorageManager(base_dir=tmp_path / "storage")
    ctx_a = web_app.mint_job_context("sess_book_a", "usr_a", "job_book_1")
    ctx_b = web_app.mint_job_context("sess_book_b", "usr_b", "job_book_2")

    class _HindiTranslator(_MockTranslator):
        def translate(self, text: str, source: str = "eng", target: str = "hin") -> TranslationOutput:
            return TranslationOutput(
                translated_text="यह अनुवादित और व्याकरण सुधारित हिन्दी पृष्ठ है।",
                source_language=source,
                target_language=target,
            )

        def translate_batch(self, texts, source="eng", target="hin", max_length=256):
            return [self.translate(t, source, target) for t in texts]

    doc = pymupdf.open()
    for i in range(1, 3):
        p = doc.new_page(width=595, height=842)
        p.insert_textbox(pymupdf.Rect(50, 160, 540, 300), f"Book chapter {i} source paragraph.", fontsize=11)
    pdf_bytes = doc.tobytes(deflate=True)
    doc.close()

    events = list(
        web_app.stream_processing_events(
            poll_interval=0.1,
            file_bytes=pdf_bytes,
            original_filename="chapter_one.pdf",
            source_lang="eng",
            target_lang="hin",
            mode="offline",
            book_context="My Hospitality Book",
            ctx=ctx_a,
            storage_manager=sm,
            translator=_HindiTranslator(),
        )
    )
    assert events[-1].kind == "done"
    stage_seq = [e.stage_num for e in events if e.kind == "progress" and e.stage_num > 0]
    assert stage_seq == sorted(stage_seq), f"Stages must progress sequentially: {stage_seq}"
    assert set(stage_seq) == {1, 2, 3, 4}

    bundle = events[-1].result
    assert bundle is not None
    assert bundle["page_count"] == 2
    assert all(p["aligned"] is True for p in bundle["pages"])

    # Path traversal in book_context MUST be rejected fail-closed
    from services.storage_manager import PathTraversalError
    with pytest.raises(PathTraversalError):
        web_app.export_processed_document(
            bundle,
            export_format="both",
            save_to_book_folder=True,
            book_context="../../Hotel Management Vol 1",
            ctx=ctx_a,
            storage_manager=sm,
        )

    # Valid book context exports BOTH (PDF + TXT) and saves cleanly into tenant's local book folder
    exp = web_app.export_processed_document(
        bundle,
        export_format="both",
        save_to_book_folder=True,
        book_context="Hotel Management Vol 1",
        ctx=ctx_a,
        storage_manager=sm,
    )
    assert set(exp["artifacts"].keys()) == {"pdf", "txt"}
    assert exp["artifacts"]["pdf"]["bytes"].startswith(b"%PDF-")
    assert "=== Page 1 ===" in exp["artifacts"]["txt"]["bytes"].decode("utf-8")
    assert len(exp["saved_book_paths"]) == 2
    for sp in exp["saved_book_paths"]:
        assert str(sp).startswith(str(sm.get_tenant_root(ctx_a) / "books"))

    # Tenant A sees its saved book folder; Tenant B sees an empty library
    books_a = web_app.list_saved_book_files(ctx_a, sm)
    books_b = web_app.list_saved_book_files(ctx_b, sm)
    assert len(books_a) == 1
    assert len(next(iter(books_a.values()))) == 2
    assert books_b == {}


def test_system_monitor_eta_and_dependency_preflight(tmp_path: Path):
    from services.system_monitor import (
        check_runtime_dependencies,
        estimate_task_duration_seconds,
        format_duration,
        get_os_performance_metrics,
        install_missing_python_dependencies,
    )

    metrics = get_os_performance_metrics(storage_path=tmp_path)
    assert metrics["cpu_count"] >= 1
    assert 0.0 <= metrics["cpu_percent"] <= 100.0
    assert metrics["ram_total_gb"] > 0.0
    assert metrics["process_rss_mb"] > 0.0
    assert metrics["disk_free_gb"] > 0.0

    eta_small = estimate_task_duration_seconds(5, mode="offline", cpu_count=4)
    eta_large = estimate_task_duration_seconds(50, mode="offline", cpu_count=4)
    assert eta_small["min_seconds"] <= eta_small["expected_seconds"] <= eta_small["max_seconds"]
    assert eta_large["expected_seconds"] > eta_small["expected_seconds"]
    assert format_duration(45) == "45s"
    assert format_duration(135) == "2m 15s"

    dep = check_runtime_dependencies(source_lang="eng", target_lang="hin")
    assert dep["missing_python_packages"] == []
    assert isinstance(dep["checks"], list) and len(dep["checks"]) >= 9

    # Allowlist security check: non-allowlisted package must be rejected cleanly without executing pip
    rej = install_missing_python_dependencies(["nonexistent-malicious-pkg"])
    assert rej["success"] is False
    assert "Rejected" in (rej["error"] or "")

    # Empty missing list is a clean zero-network no-op
    noop = install_missing_python_dependencies([])
    assert noop["success"] is True
    assert noop["installed"] == []


def test_word_editor_alignment_corrections_and_ai_document_enhancement(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    sm = StorageManager(base_dir=tmp_path / "storage")
    ctx = web_app.mint_job_context("sess_word_studio", "usr_w", "job_word_1")

    assert {"anthropic", "openai", "gemini", "deepseek"}.issubset(set(web_app.SUGGESTED_AI_MODELS.keys()))

    bundle = {
        "job_id": ctx.job_id,
        "tenant_id": ctx.tenant_id,
        "doc_stem": "sample_book",
        "source_lang": "eng",
        "target_lang": "hin",
        "pages": [
            {"page_number": 1, "original_text": "Chapter 1 intro.", "translated_text": "अध्याय 1 परिचय।"},
            {"page_number": 2, "original_text": "Chapter 2 details.", "translated_text": "अध्याय 2 विवरण।"},
        ],
        "export_pages_dict": {
            "1": {"page_number": 1, "translated_text": "अध्याय 1 परिचय।"},
            "2": {"page_number": 2, "translated_text": "अध्याय 2 विवरण।"},
        },
    }

    # 1. Manual Word-editor text edit + alignment applied to all pages
    updated = web_app.apply_page_editor_changes(
        bundle,
        1,
        translated_text="अध्याय 1 — संशोधित परिचय।",
        alignment="justify",
        font_size=12.5,
        line_spacing=1.6,
        margin_preset="wide",
        apply_layout_to_all=True,
    )
    assert updated["edited"] is True
    assert updated["alignment"] == "justify"
    assert bundle["pages"][1]["alignment"] == "justify"
    assert bundle["export_pages_dict"]["1"]["translated_text"] == "अध्याय 1 — संशोधित परिचय।"
    assert bundle["export_pages_dict"]["2"]["font_size"] == 12.5

    # 2. Suggested AI model enhancement (Claude / Anthropic) across entire document with secret key check
    secret_claude_key = "sk-ant-test-word-studio-secret-7777"

    class _MockClaudeProvider:
        model_name = "claude-sonnet-4-20250514"
        is_local = False

        def __init__(self):
            self.seen_keys = []

        def name(self) -> str:
            return "Anthropic Claude"

        def enhance(self, text: str, **kwargs) -> str:
            from services.keychain_manager import get_api_key
            self.seen_keys.append(get_api_key("anthropic"))
            return f"{text} (उन्नत)"

    mock_claude = _MockClaudeProvider()
    res_ai = web_app.enhance_bundle_with_ai(
        bundle,
        provider_name="anthropic",
        model_name="claude-sonnet-4-20250514",
        api_key=secret_claude_key,
        scope="all",
        redaction_enabled=True,
        ctx=ctx,
        storage_manager=sm,
        custom_provider=mock_claude,
    )
    assert res_ai["updated_pages"] == 2
    assert mock_claude.seen_keys == [secret_claude_key, secret_claude_key]
    assert "(उन्नत)" in bundle["pages"][0]["translated_text"]
    assert "(उन्नत)" in bundle["export_pages_dict"]["2"]["translated_text"]
    assert bundle["pages"][0]["ai_enhanced"] is True

    # Confirm API key never leaked to disk
    for fpath in (tmp_path / "storage").rglob("*"):
        if fpath.is_file():
            assert secret_claude_key.encode("utf-8") not in fpath.read_bytes()
