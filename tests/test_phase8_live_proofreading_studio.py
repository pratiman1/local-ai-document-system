"""
Phase 8 Tests:
1. Headless imports with PySide6 blocked and zero `ui/` imports.
2. `BackgroundJobRunner` non-blocking multi-page conversion with live partial page reads
   while running + strict tenant isolation.
3. `local_document_loader` loading `.pdf` and `.txt` from tenant `books/`, rejecting `../`
   traversal and cross-tenant paths fail-closed, and saving edited/formatted outputs cleanly.
4. `local_ai_formatter` SSRF loopback guard, automatic offline rules fallback when Ollama is
   unreachable/disabled, safety-checked mock Local LLM grammar/formatting/suggestions.
"""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pymupdf
import pytest

from services.auth_db import AuthDatabase
from services.background_job_runner import BackgroundJobRunner
from services.local_ai_formatter import (
    check_local_llm_health,
    fix_indic_punctuation_and_spacing,
    format_bullet_lists,
    join_broken_lines,
    local_ai_auto_format_page,
    local_ai_fix_grammar,
    local_ai_suggest_word_improvements,
    validate_local_llm_url,
)
from services.local_document_loader import (
    list_tenant_editable_files,
    load_local_file_into_editor_bundle,
    save_editor_bundle_to_book_folder,
)
from services.storage_manager import PathTraversalError, StorageManager, atomic_write_bytes, resolve_within
from services.tenant_context import TenantIsolationError
import web_app


def _make_pdf_bytes(pages: List[str]) -> bytes:
    doc = pymupdf.open()
    for txt in pages:
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 100), txt, fontsize=12)
    raw = doc.tobytes()
    doc.close()
    return raw


def test_phase8_headless_imports_zero_pyside6_and_ui() -> None:
    """Verify Phase 8 modules and web_app import cleanly with PySide6 blocked."""
    project_root = Path(__file__).resolve().parents[1]
    script = (
        "import sys\n"
        "class _BlockPySide6:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'PySide6' or fullname.startswith('PySide6.'):\n"
        "            raise ImportError('PySide6 blocked in headless test')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockPySide6())\n"
        "import services.background_job_runner\n"
        "import services.local_document_loader\n"
        "import services.local_ai_formatter\n"
        "import web_app\n"
        "bad = [m for m in sys.modules if m == 'PySide6' or m.startswith('PySide6.') or m == 'ui' or m.startswith('ui.')]\n"
        "assert not bad, f'Forbidden UI modules loaded: {bad}'\n"
        "print('HEADLESS_PHASE8_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert "HEADLESS_PHASE8_OK" in proc.stdout


def test_background_job_runner_live_partial_pages_and_tenant_isolation() -> None:
    """BackgroundJobRunner streams completed pages while still running and isolates tenants."""
    runner = BackgroundJobRunner()
    page1_done = threading.Event()
    allow_finish = threading.Event()

    def _fake_runner(
        *,
        event_cb: Callable[[Any], None],
        thread_registry: Any = None,
        thread_record_id: Any = None,
    ) -> Dict[str, Any]:
        event_cb(
            web_app.PipelineProgressEvent(
                kind="progress",
                fraction=0.33,
                message="Stage 2 of 5: Page 1 of 3",
                stage_num=2,
                stage_total=5,
                page_number=1,
                original_text="Original Page 1",
                translated_text="अनुवादित पृष्ठ 1।",
            )
        )
        page1_done.set()
        allow_finish.wait(timeout=5.0)
        for pn in (2, 3):
            event_cb(
                web_app.PipelineProgressEvent(
                    kind="progress",
                    fraction=pn / 3.0,
                    message=f"Stage 2 of 5: Page {pn} of 3",
                    stage_num=2,
                    stage_total=5,
                    page_number=pn,
                    original_text=f"Original Page {pn}",
                    translated_text=f"अनुवादित पृष्ठ {pn}।",
                )
            )
        return {
            "job_id": "bg_test_1",
            "original_filename": "book.pdf",
            "book_context": "book",
            "source_lang": "eng",
            "target_lang": "hin",
            "page_count": 3,
            "pages": [
                {"page_number": i, "original_text": f"Original Page {i}", "translated_text": f"अनुवादित पृष्ठ {i}।"}
                for i in (1, 2, 3)
            ],
        }

    job_id = runner.start_job(
        tenant_id="ten_alpha",
        user_id="usr_alpha",
        job_id="bg_test_1",
        original_filename="book.pdf",
        source_lang="eng",
        target_langs=["hin"],
        book_context="book",
        runner_fn=_fake_runner,
    )

    assert page1_done.wait(timeout=3.0), "Background job did not emit page 1 in time"

    # While still running: Tenant A can already proofread Page 1
    live_snap = runner.get_job("ten_alpha", job_id)
    assert live_snap is not None
    assert live_snap["status"] == "running"
    assert 1 in live_snap["completed_pages"]

    partial_bundle = runner.get_partial_editor_bundle("ten_alpha", job_id)
    assert partial_bundle is not None
    assert partial_bundle["is_partial_live"] is True
    assert len(partial_bundle["pages"]) == 1
    assert partial_bundle["pages"][0]["translated_text"] == "अनुवादित पृष्ठ 1।"

    # Strict tenant isolation: Tenant B sees nothing
    assert runner.get_job("ten_beta", job_id) is None
    assert runner.list_jobs("ten_beta") == []
    assert runner.get_partial_editor_bundle("ten_beta", job_id) is None

    # Allow remaining pages to finish
    allow_finish.set()
    assert runner.wait_for_job("ten_alpha", job_id, timeout=5.0)

    final_snap = runner.get_job("ten_alpha", job_id)
    assert final_snap is not None
    assert final_snap["status"] == "completed"
    assert len(final_snap["completed_pages"]) == 3


def test_local_document_loader_load_edit_save_and_security(tmp_path: Path) -> None:
    """Loads .pdf and .txt from tenant books/, saves edits back, and blocks traversal/cross-tenant access."""
    storage_root = tmp_path / "storage"
    auth_db = AuthDatabase(tmp_path / "auth.db")
    storage_manager = StorageManager(base_dir=storage_root)

    user_a = auth_db.register_user(
        username="alice_p8",
        email="alice_p8@example.com",
        password="StrongPass123!",
        full_name="Alice P8",
    )
    tok_a = auth_db.create_session(user_a)
    ctx_a = auth_db.mint_verified_context_for_session(tok_a)

    user_b = auth_db.register_user(
        username="bob_p8",
        email="bob_p8@example.com",
        password="StrongPass456!",
        full_name="Bob P8",
    )
    tok_b = auth_db.create_session(user_b)
    ctx_b = auth_db.mint_verified_context_for_session(tok_b)

    # Seed Tenant A's local books folder with a .pdf and a 2-page .txt
    book_dir = resolve_within(storage_manager.get_tenant_root(ctx_a), "books", "My_Novel")
    book_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = resolve_within(book_dir, "novel_sample.pdf")
    txt_path = resolve_within(book_dir, "novel_draft.txt")
    atomic_write_bytes(pdf_path, _make_pdf_bytes(["Chapter 1 English text.", "Chapter 2 English text."]))
    atomic_write_bytes(
        txt_path,
        "=== Page 1 ===\nयह पहला पृष्ठ है।\n\n=== Page 2 ===\nयह दूसरा पृष्ठ है।".encode("utf-8"),
    )

    # List editable files: Tenant A sees both; Tenant B sees none
    files_a = list_tenant_editable_files(ctx_a, storage_manager)
    assert len(files_a) == 2
    assert list_tenant_editable_files(ctx_b, storage_manager) == []

    # Load PDF into editor bundle
    pdf_bundle = load_local_file_into_editor_bundle(pdf_path, ctx=ctx_a, storage_manager=storage_manager)
    assert pdf_bundle["page_count"] == 2
    assert "Chapter 1" in pdf_bundle["pages"][0]["translated_text"]

    # Load TXT into editor bundle, edit Page 1, and save in txt, md, and pdf
    txt_bundle = load_local_file_into_editor_bundle(txt_path, ctx=ctx_a, storage_manager=storage_manager)
    assert txt_bundle["page_count"] == 2
    assert txt_bundle["target_lang"] == "hin"

    web_app.apply_page_editor_changes(
        txt_bundle,
        1,
        translated_text="यह संशोधित पहला पृष्ठ है।",
        alignment="justify",
        font_family="Noto Sans",
        font_size=12.5,
        paragraph_spacing=10,
    )
    for fmt in ("txt", "md", "pdf"):
        saved = save_editor_bundle_to_book_folder(
            txt_bundle,
            book_context="My_Novel",
            export_format=fmt,
            ctx=ctx_a,
            storage_manager=storage_manager,
        )
        assert Path(saved["saved_path"]).is_file()
        assert len(saved["bytes"]) > 10

    # Fail-closed security checks: path traversal & cross-tenant access
    with pytest.raises(PathTraversalError):
        load_local_file_into_editor_bundle(str(book_dir / ".." / "escape.txt"), ctx=ctx_a, storage_manager=storage_manager)

    with pytest.raises(TenantIsolationError):
        load_local_file_into_editor_bundle(pdf_path, ctx=ctx_b, storage_manager=storage_manager)

    with pytest.raises(PathTraversalError):
        save_editor_bundle_to_book_folder(
            txt_bundle,
            book_context="../evil_folder",
            export_format="txt",
            ctx=ctx_a,
            storage_manager=storage_manager,
        )


def test_local_ai_formatter_ssrf_guard_offline_fallback_and_mock_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies SSRF loopback validation, offline rules fallback, safety check, and mock local LLM."""
    # 1. SSRF Guard: non-loopback hosts, HTTPS external URLs, and credentials in URL must fail closed
    for bad_url in (
        "http://169.254.169.254/latest/meta-data",
        "http://evil.example.com:11434/v1",
        "https://127.0.0.1:11434/v1",
        "http://user:pass@127.0.0.1:11434/v1",
    ):
        with pytest.raises(ValueError):
            validate_local_llm_url(bad_url)

    assert validate_local_llm_url("http://127.0.0.1:11434/v1/") == "http://127.0.0.1:11434/v1"
    assert validate_local_llm_url("http://localhost:11434/v1") == "http://localhost:11434/v1"

    # 2. Offline fallback when disabled
    monkeypatch.setenv("LOCALAI_ENABLE_LOCAL_LLM", "false")
    health = check_local_llm_health()
    assert health["available"] is False

    res_fb = local_ai_fix_grammar("यह  एक  परीक्षण  है .", target_lang="hin")
    assert res_fb["used_fallback"] is True
    assert res_fb["engine"] == "offline_rules"
    assert "  " not in res_fb["text"]

    # Deterministic offline formatting helpers
    assert join_broken_lines("Hello world\nthis is wrapped.\n\n- item one\n- item two") == (
        "Hello world this is wrapped.\n\n- item one\n- item two"
    )
    assert format_bullet_lists("- first\n* second") == "• first\n• second"

    # 3. Mock Local LLM: valid grammar response accepted
    res_ok = local_ai_fix_grammar(
        "यह 2025 की अच्छी पुस्तक है।",
        target_lang="hin",
        transport_fn=lambda _payload: "यह 2025 की उत्कृष्ट पुस्तक है।",
    )
    assert res_ok["engine"] == "local_llm"
    assert res_ok["used_fallback"] is False
    assert res_ok["safety_ok"] is True
    assert "2025" in res_ok["text"]

    # 4. Mock Local LLM: number-corrupting output rejected by EnhanceSafetyChecker -> safe fallback
    res_bad = local_ai_fix_grammar(
        "यह 2025 की अच्छी पुस्तक है।",
        target_lang="hin",
        transport_fn=lambda _payload: "यह 1999 की पुस्तक है।",
    )
    assert res_bad["used_fallback"] is True
    assert res_bad["safety_ok"] is False
    assert "2025" in res_bad["text"]

    # 5. Mock Local LLM: auto-format & better-word suggestions
    res_fmt = local_ai_auto_format_page(
        "Line one\nline two.",
        target_lang="eng",
        transport_fn=lambda _payload: "Line one line two.",
    )
    assert res_fmt["engine"] == "local_llm"
    assert res_fmt["text"] == "Line one line two."

    res_sug = local_ai_suggest_word_improvements(
        "यह इस्तेमाल करने योग्य पुस्तक है।",
        target_lang="hin",
        page_number=2,
        transport_fn=lambda _payload: (
            '[{"original_phrase": "इस्तेमाल", "suggested_phrase": "उपयोग", "reason": "More formal prose"}]'
        ),
    )
    assert res_sug["engine"] == "local_llm"
    assert len(res_sug["suggestions"]) == 1
    assert res_sug["suggestions"][0]["source"] == "local_ai"
    assert res_sug["suggestions"][0]["page_number"] == 2
