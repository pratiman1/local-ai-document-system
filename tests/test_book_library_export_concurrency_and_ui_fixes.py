from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from unittest.mock import patch

import pymupdf

from extractors.universal_parser import _parse_any_bytes
from services.library_history_orchestrator import (
    _EXPORT_JOBS,
    _EXPORT_JOBS_LOCK,
    resolve_fresh_download_artifact,
    start_or_poll_prepared_export,
)
from services.local_document_loader import convert_saved_book_file
from services.storage_manager import StorageManager
from services.tenant_context import create_verified_context_issuer


def _make_minimal_pdf(path: Path, text: str = "Hello world") -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=600)
    page.insert_text((50, 72), text)
    data = doc.tobytes()
    doc.close()
    path.write_bytes(data)
    return data


def test_single_flight_dedup_concurrent_exports(tmp_path: Path) -> None:
    pdf_path = tmp_path / "book_hin_seamless.pdf"
    _make_minimal_pdf(pdf_path)

    call_count = 0
    count_lock = threading.Lock()
    barrier = threading.Barrier(5)

    def _slow_convert(p, fmt, **_kw):
        nonlocal call_count
        time.sleep(0.15)
        with count_lock:
            call_count += 1
        return {
            "bytes": b"DOCX_PAYLOAD_123",
            "filename": f"{Path(p).stem}.{fmt}",
            "mime": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        }

    results = []
    errors = []

    def _run():
        try:
            barrier.wait(timeout=5)
            results.append(resolve_fresh_download_artifact(pdf_path, "docx"))
        except Exception as exc:
            errors.append(exc)

    with patch("services.library_history_orchestrator.convert_saved_book_file", side_effect=_slow_convert):
        threads = [threading.Thread(target=_run) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

    assert not errors
    assert len(results) == 5
    assert call_count == 1
    assert all(r.get("ok") and r.get("bytes") == b"DOCX_PAYLOAD_123" for r in results)
    assert results[0]["source"] in ("converted_on_demand", "prepared_cache")
    assert sum(1 for r in results if r["source"] == "converted_on_demand") == 1
    assert sum(1 for r in results if r["source"] == "prepared_cache") == 4


def test_start_or_poll_prepared_export_non_blocking(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample_book_hin_seamless.pdf"
    _make_minimal_pdf(pdf_path)
    job_key = f"{pdf_path.resolve()}|txt"
    with _EXPORT_JOBS_LOCK:
        _EXPORT_JOBS.pop(job_key, None)

    started = threading.Event()
    release = threading.Event()
    call_count = 0

    def _controlled_convert(p, fmt, **_kw):
        nonlocal call_count
        call_count += 1
        started.set()
        release.wait(timeout=5)
        return {
            "bytes": "नमस्ते दुनिया".encode("utf-8"),
            "filename": f"{Path(p).stem}.{fmt}",
            "mime": "text/plain; charset=utf-8",
        }

    with patch("services.library_history_orchestrator.convert_saved_book_file", side_effect=_controlled_convert):
        assert start_or_poll_prepared_export(pdf_path, "txt", trigger=False)["state"] == "idle"
        st1 = start_or_poll_prepared_export(pdf_path, "txt", trigger=True)
        assert st1["state"] == "running"
        assert started.wait(timeout=5)
        # Second trigger while running must NOT launch a second conversion
        st2 = start_or_poll_prepared_export(pdf_path, "txt", trigger=True)
        assert st2["state"] == "running"
        release.set()

        deadline = time.monotonic() + 5.0
        final_st = {"state": "running"}
        while time.monotonic() < deadline:
            final_st = start_or_poll_prepared_export(pdf_path, "txt", trigger=False)
            if final_st["state"] == "ready":
                break
            time.sleep(0.05)

    assert final_st["state"] == "ready"
    assert call_count == 1
    assert (pdf_path.parent / ".prepared_exports" / f"{pdf_path.stem}.txt").is_file()


def test_convert_saved_book_file_uses_sibling_editable_json(tmp_path: Path) -> None:
    storage = StorageManager(base_dir=tmp_path / "storage")
    issuer = create_verified_context_issuer("test_export_fast_path")
    ctx = issuer.issue(tenant_id="ten_test123", user_id="usr_test123", job_id="job_test123")

    book_dir = storage.base_dir / "tenants" / ctx.tenant_id / "books" / "SampleBook" / "hin"
    book_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = book_dir / "sample_hin_seamless.pdf"
    _make_minimal_pdf(pdf_path, "PDF fallback text")

    sib_json = book_dir / "sample_hin_editable.json"
    sib_json.write_text(
        json.dumps(
            {
                "target_lang": "hin",
                "pages": [
                    {
                        "page_number": 1,
                        "original_text": "Hello page one",
                        "translated_text": "नमस्ते पृष्ठ एक",
                        "indent_em": 1.2,
                        "justify": True,
                        "width_pt": 400.0,
                        "height_pt": 600.0,
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    with patch(
        "services.local_document_loader.extract_pdf_pages_structured",
        side_effect=AssertionError("extract_pdf_pages_structured must NOT run when sibling _editable.json exists"),
    ):
        res_txt = convert_saved_book_file(pdf_path, "txt", ctx=ctx, storage_manager=storage)
        res_docx = convert_saved_book_file(pdf_path, "docx", ctx=ctx, storage_manager=storage)

    assert "नमस्ते पृष्ठ एक" in res_txt["bytes"].decode("utf-8")
    assert res_docx["bytes"][:2] == b"PK"


def test_studio_jump_to_page_does_not_mutate_widget_key() -> None:
    web_src = Path("web_app.py").read_text(encoding="utf-8")
    idx = web_src.index("def _jump_to_page(target_pn: int) -> None:")
    block = web_src[idx : idx + 220]
    assert 'st.session_state["word_active_page"] = int(target_pn)' in block
    assert 'word_page_select_{lang_key}' not in block


def test_multibook_display_suffix_filename_handling(tmp_path: Path) -> None:
    pdf_bytes = _make_minimal_pdf(tmp_path / "mini.pdf", "Sample page")
    fmt, parsed = _parse_any_bytes(pdf_bytes, "Book (8x6).pdf (+1 more book(s))", prefer_docling=False)
    assert fmt == "pdf"
    assert parsed["pages"]

    web_src = Path("web_app.py").read_text(encoding="utf-8")
    start_idx = web_src.index("bg_job_id = bg_runner.start_job(")
    call_block = web_src[start_idx : start_idx + 400]
    assert "original_filename=uploaded_file.name" in call_block
    assert "original_filename=_job_display_name" not in call_block


def test_start_new_translation_callback_wired_to_clear_studio_state() -> None:
    web_src = Path("web_app.py").read_text(encoding="utf-8")
    assert "def _reset_active_translation_workspace() -> None:" in web_src
    fn_idx = web_src.index("def _reset_active_translation_workspace() -> None:")
    fn_block = web_src[fn_idx : fn_idx + 650]
    for key in (
        "_hide_journey_card_jid",
        "active_journey_job_id",
        "processed_bundle",
        "multi_bundle",
        "studio_local_bundle",
    ):
        assert key in fn_block
    ws_idx = web_src.index("render_guided_outcome_workspace(")
    ws_block = web_src[ws_idx : ws_idx + 900]
    assert "on_start_new_translation=_reset_active_translation_workspace" in ws_block
