"""
tests/test_multilang_isolation_release_and_pdf_compact.py
---------------------------------------------------------
Offline regression tests for the 6-part production fix:
1. Per-language isolation in BackgroundJobRunner.get_partial_editor_bundle (never leaks Hindi into Tamil).
2. Unicode target-script verification guard (_text_matches_target_script).
3. Immediate per-language release (record_released_language) & accurate completed_counts_by_lang.
4. Compact PDF serialization (finalize_pdf_bytes_compact + compress_existing_pdf_file) with searchable Indic text.
5. HMAC-signed tenant-isolated streaming download tokens (mint_download_token / verify_download_token).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pymupdf

from exporters.layout_math import compress_existing_pdf_file, finalize_pdf_bytes_compact
from services.background_job_runner import BackgroundJobRunner
from services.health_api import mint_download_token, verify_download_token


def test_partial_editor_bundle_never_leaks_hindi_into_tamil(tmp_path: Path):
    runner = BackgroundJobRunner()
    runner._page_store._base_dir = tmp_path / "page_store"

    # Simulate a 4-language job where ONLY Hindi has completed pages 1..2
    key = ("ten_iso", "job_iso_4lang")
    runner._jobs[key] = {
        "job_id": "job_iso_4lang",
        "tenant_id": "ten_iso",
        "user_id": "admin",
        "original_filename": "Strategic.pdf",
        "source_lang": "eng",
        "target_langs": ["hin", "tam", "ben", "tel"],
        "book_context": "strategic",
        "status": "running",
        "fraction": 0.30,
        "message": "Language 2 of 4: Tamil — Stage 2",
        "total_count": 274,
        "book_total_pages": 274,
        "completed_pages": {
            1: {"page_number": 1, "translated_text": "भारत के रणनीतिक हित अध्याय एक।"},
            2: {"page_number": 2, "translated_text": "भारत के रणनीतिक हित अध्याय दो।"},
        },
        "completed_pages_by_lang": {
            "hin": {
                1: {"page_number": 1, "translated_text": "भारत के रणनीतिक हित अध्याय एक।"},
                2: {"page_number": 2, "translated_text": "भारत के रणनीतिक हित अध्याय दो।"},
            }
        },
        "released_languages": {},
        "_started_mono": 0.0,
    }

    # Requesting Hindi returns Hindi pages
    hin_bundle = runner.get_partial_editor_bundle("ten_iso", "job_iso_4lang", target_lang="hin", user_id="admin")
    assert hin_bundle is not None
    assert len(hin_bundle["pages"]) == 2
    assert "भारत" in hin_bundle["pages"][0]["translated_text"]

    # Requesting Tamil MUST return None — NEVER Hindi pages!
    tam_bundle = runner.get_partial_editor_bundle("ten_iso", "job_iso_4lang", target_lang="tam", user_id="admin")
    assert tam_bundle is None

    # Record released Hindi edition while Tamil is still running
    runner.record_released_language(
        "ten_iso",
        "job_iso_4lang",
        "hin",
        {"lang_name": "Hindi", "filename": "Strategic_HI.pdf", "path": "/tmp/Strategic_HI.pdf", "size_bytes": 12_000_000},
    )
    snap = runner.get_job("ten_iso", "job_iso_4lang", user_id="admin", include_page_bodies=False)
    assert snap is not None
    assert snap["book_total_pages"] == 274
    assert snap["completed_counts_by_lang"]["hin"] == 2
    assert "hin" in snap["released_languages"]
    assert snap["released_languages"]["hin"]["filename"] == "Strategic_HI.pdf"


def test_target_script_guard_blocks_hindi_for_tamil_bengali_telugu():
    import web_app

    hindi_text = "भारत के रणनीतिक हित और विदेश नीति का विस्तृत विश्लेषण।"
    tamil_text = "இந்தியாவின் மூலோபாய நலன்கள் மற்றும் வெளியுறவுக் கொள்கை."
    bengali_text = "ভারতের কৌশলগত স্বার্থ এবং পররাষ্ট্র নীতির বিশ্লেষণ।"
    telugu_text = "భారతదేశం యొక్క వ్యూహాత్మక ప్రయోజనాలు మరియు విదేశాంగ విధానం."

    assert web_app._text_matches_target_script(hindi_text, "hin") is True
    assert web_app._text_matches_target_script(hindi_text, "tam") is False
    assert web_app._text_matches_target_script(hindi_text, "ben") is False
    assert web_app._text_matches_target_script(hindi_text, "tel") is False
    assert web_app._text_matches_target_script(tamil_text, "tam") is True
    assert web_app._text_matches_target_script(bengali_text, "ben") is True
    assert web_app._text_matches_target_script(telugu_text, "tel") is True


def test_compact_pdf_serialization_and_existing_file_compression(tmp_path: Path):
    doc = pymupdf.open()
    for i in range(1, 6):
        page = doc.new_page()
        page.insert_htmlbox(
            pymupdf.Rect(50, 50, 520, 200),
            f"<p>अध्याय {i}: भारत के रणनीतिक हित और सुरक्षा नीति।</p>",
        )
    raw_uncompressed = doc.tobytes(deflate=False)
    compact_bytes = finalize_pdf_bytes_compact(doc)
    doc.close()

    assert len(compact_bytes) < len(raw_uncompressed)

    # Verify searchable Devanagari Unicode survived font subsetting + garbage=4
    chk = pymupdf.open(stream=compact_bytes, filetype="pdf")
    try:
        assert len(chk) == 5
        extracted = chk[0].get_text("text")
        assert "भारत" in extracted
    finally:
        chk.close()

    # Verify in-place compression of an existing legacy PDF file
    legacy_path = tmp_path / "legacy_big.pdf"
    legacy_path.write_bytes(raw_uncompressed)
    res = compress_existing_pdf_file(legacy_path)
    assert res["ok"] is True
    assert res["after_bytes"] < res["before_bytes"]


def test_download_token_hmac_and_tenant_isolation(tmp_path: Path):
    storage_root = tmp_path / "storage"
    t1_dir = storage_root / "tenants" / "ten_alpha" / "books"
    t1_dir.mkdir(parents=True, exist_ok=True)
    pdf_file = t1_dir / "book_hi.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 sample")

    tok = mint_download_token(
        file_path=pdf_file,
        tenant_id="ten_alpha",
        filename="book_hi.pdf",
        ttl_seconds=300,
        secret="test-secret-key",
    )
    ok, resolved, fname, err = verify_download_token(
        tok,
        storage_root=storage_root,
        secret="test-secret-key",
    )
    assert ok is True
    assert resolved == pdf_file.resolve()
    assert fname == "book_hi.pdf"
    assert err == ""

    # Wrong secret must fail
    ok_bad, _, _, _ = verify_download_token(tok, storage_root=storage_root, secret="wrong-secret")
    assert ok_bad is False

    # Wrong tenant must fail
    tok_wrong_tenant = mint_download_token(
        file_path=pdf_file,
        tenant_id="ten_other",
        filename="book_hi.pdf",
        ttl_seconds=300,
        secret="test-secret-key",
    )
    ok_wt, _, _, err_wt = verify_download_token(
        tok_wrong_tenant,
        storage_root=storage_root,
        secret="test-secret-key",
    )
    assert ok_wt is False
    assert "tenant" in err_wt.lower()
