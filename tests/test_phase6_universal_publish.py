"""
Phase 6 Tests:
- Universal Multi-Format Intake & Auto-Detection (PDF, DOCX, HTML, PNG)
- Multi-Language Sequential 5-Stage Pipeline (Stage 1 -> 2 -> 3 -> 4 -> 5)
- Editing Suggestions (Accept / Reject / Optional AI Suggestions with session-only API key)
- Proofreading Complete Gate & Multi-Format Save & Publish (PDF, DOCX, TXT, MD, ZIP)
- Tenant Isolation, Path Traversal Guard, SQLite Recording & Headless PySide6-Free Imports
"""

from __future__ import annotations

import io
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pymupdf
import pytest
from PIL import Image

from extractors.universal_parser import (
    analyze_uploaded_document,
    parse_document_to_pages,
)
from services.auth_db import AuthDatabase
from services.proofreading_suggester import (
    apply_suggestion_action,
    generate_ai_suggestions,
    generate_offline_suggestions,
)
from services.keychain_manager import _REQUEST_CREDENTIALS, get_api_key
from services.storage_manager import PathTraversalError, StorageManager
from services.tenant_context import TenantIsolationError
from translation.base_translator import TranslationOutput, Translator
import web_app


def _make_sample_pdf_bytes(pages: List[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 100), text, fontsize=12)
    raw = doc.tobytes()
    doc.close()
    return raw


def _make_sample_docx_bytes(paragraphs: List[str]) -> bytes:
    body_parts = []
    for para in paragraphs:
        body_parts.append(f"<w:p><w:r><w:t>{para}</w:t></w:r></w:p>")
    body_parts.append(
        "<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Cell A</w:t></w:r></w:p></w:tc>"
        "<w:tc><w:p><w:r><w:t>Cell B</w:t></w:r></w:p></w:tc></w:tr></w:tbl>"
    )
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{''.join(body_parts)}</w:body></w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", xml.encode("utf-8"))
    return buf.getvalue()


def _make_sample_png_bytes() -> bytes:
    img = Image.new("RGB", (120, 60), color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class _MockMultiLangTranslator(Translator):
    """Fast deterministic mock translator implementing the Translator interface."""

    def is_available(self) -> bool:
        return True

    def is_pair_supported(self, source: str, target: str) -> bool:
        return True

    def get_name(self) -> str:
        return "mock_indictrans2"

    def supported_pairs(self) -> List[tuple]:
        return [("eng", "hin"), ("eng", "tam")]

    def get_installation_instructions(self, pair: Any = None) -> str:
        return ""

    def translate(self, text: str, source: str = "eng", target: str = "hin") -> TranslationOutput:
        if target == "hin":
            # Include formal-prose Hindi word ("इस्तेमाल") so Stage 5 generates an offline suggestion,
            # without echoing English text that would trigger script_guard leftover_english rejection.
            out = "यह भारतीय शास्त्रीय संगीत और साहित्य का इस्तेमाल करने योग्य हिन्दी अनुवाद है।"
        elif target == "tam":
            out = "இது இந்திய பாரம்பரிய இசை மற்றும் இலக்கியத்தின் தமிழ் மொழிபெயர்ப்பு ஆகும்."
        else:
            out = f"[{target}] {text}"
        return TranslationOutput(
            translated_text=out,
            source_language=source,
            target_language=target,
        )

    def translate_batch(
        self, texts: List[str], source: str = "eng", target: str = "hin", max_length: int = 256
    ) -> List[TranslationOutput]:
        return [self.translate(t, source=source, target=target) for t in texts]


def test_phase6_headless_imports_zero_pyside6_and_ui() -> None:
    """Verify universal_parser, proofreading_suggester, and web_app import cleanly with PySide6 blocked."""
    project_root = Path(__file__).resolve().parents[1]
    script = (
        "import sys\n"
        "class _BlockPySide6:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'PySide6' or fullname.startswith('PySide6.'):\n"
        "            raise ImportError('PySide6 blocked in headless test')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockPySide6())\n"
        "import extractors.universal_parser\n"
        "import services.proofreading_suggester\n"
        "import web_app\n"
        "bad = [m for m in sys.modules if m == 'PySide6' or m.startswith('PySide6.') or m == 'ui' or m.startswith('ui.')]\n"
        "assert not bad, f'Forbidden UI modules loaded: {bad}'\n"
        "print('HEADLESS_PHASE6_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert "HEADLESS_PHASE6_OK" in proc.stdout


def test_universal_document_auto_detection_multi_format() -> None:
    """Auto-detection works across PDF, DOCX, HTML, and PNG without Docling installed."""
    # 1. Digital 2-page PDF
    pdf_bytes = _make_sample_pdf_bytes([
        "Chapter One. This is an English book about Indian history and culture.",
        "Chapter Two. Technology helps preserve manuscripts across languages.",
    ])
    pdf_profile = analyze_uploaded_document(pdf_bytes, "History_Book_Vol1.pdf", mode="offline")
    assert pdf_profile["file_format"] == "pdf"
    assert pdf_profile["page_count"] == 2
    assert pdf_profile["needs_ocr"] is False
    assert pdf_profile["detected_source_lang"] == "eng"
    assert pdf_profile["suggested_book_context"] == "History_Book_Vol1"
    assert "expected_seconds" in pdf_profile["estimated_time_per_language"]

    # 2. DOCX with paragraph + table
    docx_bytes = _make_sample_docx_bytes(["Welcome to the Universal Document Translator in English."])
    docx_profile = analyze_uploaded_document(docx_bytes, "Sample_Report.docx", mode="offline")
    assert docx_profile["file_format"] == "docx"
    assert docx_profile["page_count"] >= 1
    assert docx_profile["table_count"] >= 1
    docx_parsed = parse_document_to_pages(docx_bytes, "Sample_Report.docx")
    assert "Universal Document Translator" in docx_parsed["pages"][0]["text"]

    # 3. HTML with table + image
    html_bytes = (
        b"<html><body><h1>Annual Summary</h1>"
        b"<p>This document contains structured English text.</p>"
        b"<table><tr><td>Item</td><td>Value</td></tr></table>"
        b"<img src='chart.png'/></body></html>"
    )
    html_profile = analyze_uploaded_document(html_bytes, "summary.html", mode="offline")
    assert html_profile["file_format"] == "html"
    assert html_profile["table_count"] == 1
    assert html_profile["image_count"] == 1

    # 4. PNG image (needs OCR)
    png_bytes = _make_sample_png_bytes()
    png_profile = analyze_uploaded_document(png_bytes, "scan_page.png", mode="offline")
    assert png_profile["file_format"] == "png"
    assert png_profile["needs_ocr"] is True
    assert png_profile["image_count"] == 1


def test_multilang_sequential_pipeline_and_proofreading_publish(tmp_path: Path) -> None:
    """
    End-to-end Phase 6 test:
    1. Streams 5-stage sequential pipeline for 2 target languages (hin + tam).
    2. Verifies offline editing suggestions & Accept/Reject actions.
    3. Verifies Proofreading Complete gate blocks premature publishing.
    4. Publishes PDF + TXT + MD + DOCX (graceful warning if python-docx absent) + ZIP into
       tenant-isolated `books/<book_context>/<target_lang>/` and records SQLite completion.
    5. Verifies cross-tenant isolation & path traversal blocking.
    """
    storage_root = tmp_path / "storage"
    auth_db = AuthDatabase(tmp_path / "auth.db")
    storage_manager = StorageManager(base_dir=storage_root)
    settings = web_app.WebServerSettings(
        execution_mode="server",
        storage_root=storage_root,
        auth_db_path=tmp_path / "auth.db",
        allow_registration=True,
        max_upload_mb=50,
        ocr_dpi=150,
        ocr_max_workers=1,
        default_source_lang="eng",
        default_target_lang="hin",
    )

    user_a = auth_db.register_user(
        username="alice",
        email="alice@example.com",
        password="StrongPass123!",
        full_name="Alice",
    )
    tok_a = auth_db.create_session(user_a)
    ctx_a = auth_db.mint_verified_context_for_session(tok_a)

    user_b = auth_db.register_user(
        username="bob",
        email="bob@example.com",
        password="StrongPass456!",
        full_name="Bob",
    )
    tok_b = auth_db.create_session(user_b)
    ctx_b = auth_db.mint_verified_context_for_session(tok_b)

    pdf_bytes = _make_sample_pdf_bytes([
        "Page one discusses Indian classical music and literature.",
        "Page two describes regional languages and grammar preservation.",
    ])

    events: List[web_app.PipelineProgressEvent] = []
    multi_bundle: Dict[str, Any] | None = None
    for ev in web_app.stream_multilang_processing_events(
        poll_interval=0.05,
        file_bytes=pdf_bytes,
        original_filename="classical_book.pdf",
        source_lang="eng",
        target_langs=["hin", "tam"],
        mode="offline",
        domain_profile="general",
        book_context="Indian_Classics",
        ctx=ctx_a,
        storage_manager=storage_manager,
        settings=settings,
        auth_db=auth_db,
        translator=_MockMultiLangTranslator(),
    ):
        events.append(ev)
        if ev.kind == "error":
            raise ev.error or RuntimeError(ev.message)
        if ev.kind == "done":
            multi_bundle = ev.result

    assert multi_bundle is not None
    assert multi_bundle["target_langs"] == ["hin", "tam"]
    assert multi_bundle["page_count"] == 2

    # Verify all 5 stages emitted progress events
    seen_stages = {ev.stage_num for ev in events if ev.kind == "progress"}
    assert {1, 2, 3, 4, 5}.issubset(seen_stages), f"Missing stages: {seen_stages}"

    # Verify Stage 5 generated offline editing suggestions for Hindi
    hin_bundle = multi_bundle["languages"]["hin"]
    tam_bundle = multi_bundle["languages"]["tam"]
    assert hin_bundle["proofreading_complete"] is False
    assert tam_bundle["proofreading_complete"] is False

    hin_p1_sugs = [s for s in hin_bundle["suggestions"] if int(s["page_number"]) == 1]
    assert len(hin_p1_sugs) >= 1, "Expected at least one offline suggestion for Hindi page 1"

    # Accept the first suggestion and verify page text + export_pages_dict updated
    first_sug = hin_p1_sugs[0]
    res_acc = apply_suggestion_action(hin_bundle, first_sug["suggestion_id"], "accept")
    assert res_acc["status"] == "accepted"
    assert hin_bundle["pages"][0]["translated_text"] == hin_bundle["export_pages_dict"]["1"]["translated_text"]

    # Reject a synthetic suggestion and verify text is untouched
    tam_bundle["suggestions"].append({
        "suggestion_id": "test_rej_1",
        "page_number": 1,
        "original_phrase": "தமிழ்",
        "suggested_phrase": "செந்தமிழ்",
        "reason": "Test choice",
        "source": "offline",
        "status": "pending",
    })
    before_tam = tam_bundle["pages"][0]["translated_text"]
    res_rej = apply_suggestion_action(tam_bundle, "test_rej_1", "reject")
    assert res_rej["status"] == "rejected"
    assert tam_bundle["pages"][0]["translated_text"] == before_tam

    # Proofreading Complete Gate: publishing before sign-off must fail closed
    with pytest.raises(ValueError, match="Proofreading is not yet marked complete"):
        web_app.publish_multilang_documents(
            multi_bundle,
            export_formats=["pdf", "txt"],
            save_to_book_folder=True,
            book_context="Indian_Classics",
            ctx=ctx_a,
            storage_manager=storage_manager,
            auth_db=auth_db,
        )

    # Mark both languages proofreading complete
    web_app.mark_language_proofreading_complete(multi_bundle, "hin", complete=True)
    web_app.mark_language_proofreading_complete(multi_bundle, "tam", complete=True)

    # Path traversal in book_context must fail closed
    with pytest.raises(PathTraversalError):
        web_app.publish_multilang_documents(
            multi_bundle,
            export_formats=["txt"],
            save_to_book_folder=True,
            book_context="../escape_dir",
            ctx=ctx_a,
            storage_manager=storage_manager,
            auth_db=auth_db,
        )

    # Publish all formats (PDF, DOCX, TXT, MD, ZIP) with live progress_cb
    progress_ticks = []
    pub = web_app.publish_multilang_documents(
        multi_bundle,
        export_formats=["pdf", "docx", "txt", "md", "zip"],
        save_to_book_folder=True,
        book_context="Indian_Classics",
        ctx=ctx_a,
        storage_manager=storage_manager,
        auth_db=auth_db,
        progress_cb=lambda c, t, eta: progress_ticks.append((c, t)),
    )
    assert len(progress_ticks) >= 2
    assert progress_ticks[-1][0] == progress_ticks[-1][1] and progress_ticks[-1][1] >= 2
    assert pub["book_context"] == "Indian_Classics"
    assert set(pub["per_language"].keys()) == {"hin", "tam"}
    for lg in ("hin", "tam"):
        assert "pdf" in pub["per_language"][lg]
        assert "txt" in pub["per_language"][lg]
        assert "md" in pub["per_language"][lg]
        assert len(pub["per_language"][lg]["pdf"]["bytes"]) > 100
        assert len(pub["per_language"][lg]["txt"]["bytes"]) > 10
        assert len(pub["per_language"][lg]["md"]["bytes"]) > 10

    # ZIP bundle contains both language folders
    assert pub["zip_artifact"] is not None
    with zipfile.ZipFile(io.BytesIO(pub["zip_artifact"]["bytes"]), "r") as zf:
        names = zf.namelist()
        assert any(n.startswith("Indian_Classics/hin/") for n in names)
        assert any(n.startswith("Indian_Classics/tam/") for n in names)

    # Saved files are strictly inside tenant A's books/Indian_Classics/<lang>/ directory
    assert len(pub["saved_paths"]) >= 7
    tenant_a_root = storage_manager.get_tenant_root(ctx_a).resolve()
    for sp in pub["saved_paths"]:
        p = Path(sp).resolve()
        assert p.is_file()
        assert str(p).startswith(str(tenant_a_root))
        # Tenant B cannot access Tenant A's published file
        with pytest.raises(TenantIsolationError):
            storage_manager.verify_path_ownership(p, context=ctx_b)

    # Book library lists saved files under Indian_Classics
    grouped = web_app.list_saved_book_files(ctx_a, storage_manager)
    assert "Indian_Classics" in grouped
    assert len(grouped["Indian_Classics"]) >= 7

    # SQLite records completed jobs for both languages
    jobs_a = auth_db.list_jobs_for_tenant(user_a.tenant_id, limit=10)
    completed_langs = {j["target_lang"] for j in jobs_a if j["status"] == "completed"}
    assert {"hin", "tam"}.issubset(completed_langs)


def test_ai_suggestions_session_only_api_key_no_leakage(tmp_path: Path) -> None:
    """Verify AI better-word suggestions bind API key only inside request_credentials_scope() and never persist it."""
    storage_root = tmp_path / "storage"
    auth_db = AuthDatabase(tmp_path / "auth.db")
    storage_manager = StorageManager(base_dir=storage_root)
    user = auth_db.register_user(
        username="carol",
        email="carol@example.com",
        password="StrongPass789!",
        full_name="Carol",
    )
    tok = auth_db.create_session(user)
    ctx = auth_db.mint_verified_context_for_session(tok)

    secret_key = "sk-ant-phase6-ephemeral-secret-999"
    observed_key_inside: List[str] = []

    class _MockSuggestionProvider:
        def name(self) -> str:
            return "anthropic"

        def enhance(self, **kwargs: Any) -> str:
            observed_key_inside.append(get_api_key("anthropic") or "")
            return (
                '[{"original_phrase": "अच्छा", "suggested_phrase": "उत्कृष्ट", '
                '"reason": "More natural literary word choice"}]'
            )

    sugs = generate_ai_suggestions(
        original_text="This is a good book.",
        translated_text="यह अच्छा पुस्तक है।",
        source_lang="eng",
        target_lang="hin",
        page_number=1,
        provider_name="anthropic",
        model_name="claude-sonnet-4-20250514",
        api_key=secret_key,
        ctx=ctx,
        storage_manager=storage_manager,
        custom_provider=_MockSuggestionProvider(),
    )

    assert len(sugs) >= 1
    assert sugs[0]["source"] == "ai_model"
    assert sugs[0]["suggested_phrase"] == "उत्कृष्ट"
    # API key was available inside the request scope and cleared immediately after
    assert observed_key_inside == [secret_key]
    assert _REQUEST_CREDENTIALS.get() is None

    # Ensure API key was never written to SQLite or any file in storage_root
    db_bytes = (tmp_path / "auth.db").read_bytes()
    assert secret_key.encode("utf-8") not in db_bytes
    for f in storage_root.rglob("*"):
        if f.is_file():
            assert secret_key.encode("utf-8") not in f.read_bytes()
