"""
tests/test_pdf_splitter_and_slice_pipeline.py
---------------------------------------------
Offline verification suite for the Smart PDF Split-and-Process Engine:
1. Flexible page parser & validator (`45-46`, `12, 87`, inverted/out-of-bounds rejection).
2. Lossless PDF splitting preserving vector text, embedded images, MediaBox, SHA-256,
   and exact complementary remainder PDF (10 pages -> 2-page slice + 8-page remainder).
3. Short document edge case (`total_pages <= 2` -> `full_short_doc`, no redundant split).
4. Smart Auto-Pick 2 Best Sample Pages (skips cover/blank/copyright/TOC; picks 1 prose + 1 visual page).
5. DurableJobStore zero-regression slice column persistence (`record_split_metadata`).
6. End-to-end `run_multilang_processing_stages` processes ONLY the 2-page slice while
   preserving `original_book_page` mapping (`{1: 5, 2: 8}`).
"""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest
from PIL import Image

from services.durable_job_store import DurableJobStore
from services.pdf_splitter import (
    PdfSplitError,
    auto_select_sample_pages,
    build_range_slug,
    detect_blank_pdf,
    parse_page_selection,
    render_page_thumbnails,
    split_pdf_lossless,
)


def _make_sample_png_bytes(color=(30, 120, 200)) -> bytes:
    img = Image.new("RGB", (120, 80), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _build_realistic_book_pdf(num_pages: int = 12) -> bytes:
    """
    Page 1: Cover (short title)
    Page 2: Copyright boilerplate
    Page 3: Table of Contents (dot leaders)
    Page 4: Blank page
    Pages 5..11: Dense body prose; Page 8 also contains an embedded PNG diagram!
    Page 12: Sparse trailing colophon
    """
    doc = pymupdf.open()
    png_bytes = _make_sample_png_bytes()
    for p in range(1, num_pages + 1):
        pg = doc.new_page(width=595, height=842)
        if p == 1:
            pg.insert_text((100, 200), "INDIA'S STRATEGIC INTERESTS\nA Study")
        elif p == 2:
            pg.insert_text(
                (72, 100),
                "Copyright 2026 All rights reserved.\nISBN 978-81-17403-60-0\nPublished by Example Press.\nPrinted in India.",
            )
        elif p == 3:
            toc = "Table of Contents\n" + "\n".join(f"Chapter {i} Strategy Overview .......... {i * 12}" for i in range(1, 10))
            pg.insert_textbox(pymupdf.Rect(72, 72, 520, 700), toc)
        elif p == 4:
            pass  # Blank page
        elif p == num_pages:
            pg.insert_text((72, 100), "End of volume.")
        else:
            body = (
                f"Chapter {p}: Strategic Analysis of Regional Security and Maritime Trade. "
                + ("The geopolitical architecture of South Asia evolved significantly across decades of diplomatic engagement, economic corridors, and multilateral treaties. " * 14)
            )
            pg.insert_textbox(pymupdf.Rect(72, 72, 520, 500), body)
            if p == 8:
                pg.insert_image(pymupdf.Rect(100, 520, 340, 680), stream=png_bytes)
    raw = doc.tobytes(deflate=True)
    doc.close()
    return raw


def test_parse_page_selection_ranges_lists_and_validation():
    assert parse_page_selection("45-46", total_pages=200) == [45, 46]
    assert parse_page_selection("87, 12, 12", total_pages=200) == [12, 87]
    assert parse_page_selection("10, 45-46", total_pages=200) == [10, 45, 46]
    assert parse_page_selection("", total_pages=200, from_page=5, to_page=7) == [5, 6, 7]
    assert build_range_slug([45, 46]) == "45-46"
    assert build_range_slug([12, 87]) == "12_87"

    with pytest.raises(PdfSplitError, match="Inverted"):
        parse_page_selection("50-40", total_pages=200)
    with pytest.raises(PdfSplitError, match="out of bounds"):
        parse_page_selection("201", total_pages=200)
    with pytest.raises(PdfSplitError, match="Invalid"):
        parse_page_selection("abc", total_pages=200)


def test_auto_select_sample_pages_skips_boilerplate_and_picks_prose_plus_visual():
    pdf_bytes = _build_realistic_book_pdf(12)
    res = auto_select_sample_pages(pdf_bytes, target_count=2)
    assert res["total_pages"] == 12
    assert res["is_scanned"] is False
    sel = res["selected_pages"]
    assert len(sel) == 2
    # Must skip cover (1), copyright (2), TOC (3), blank (4), trailing sparse (12)
    for p in sel:
        assert p not in (1, 2, 3, 4, 12)
    # Must include Page 8 (embedded diagram) as the visual pick!
    assert 8 in sel
    thumbs = render_page_thumbnails(pdf_bytes, sel, width_px=200)
    assert set(thumbs.keys()) == set(sel)
    assert all(len(b) > 100 for b in thumbs.values())


def test_split_pdf_lossless_master_slice_remainder_and_short_doc(tmp_path: Path):
    pdf_bytes = _build_realistic_book_pdf(12)
    res = split_pdf_lossless(
        pdf_bytes=pdf_bytes,
        original_filename="Strategic_Book.pdf",
        tenant_root=tmp_path / "ten_1",
        book_id="bk_123",
        job_id="job_abc",
        page_spec="5, 8",
        save_remainder_part=True,
        slice_mode="manual_slice",
    )
    assert res["ok"] is True
    assert res["verified"] is True
    assert res["selected_pages"] == [5, 8]
    assert res["page_number_map"] == {1: 5, 2: 8}
    assert Path(res["master_pdf_path"]).is_file()
    assert Path(res["slice_pdf_path"]).is_file()
    assert Path(res["remainder_pdf_path"]).is_file()

    # Verify master untouched (12 pg), slice exact (2 pg + embedded image on slice pg 2), remainder exact (10 pg)
    m_doc = pymupdf.open(res["master_pdf_path"])
    s_doc = pymupdf.open(res["slice_pdf_path"])
    r_doc = pymupdf.open(res["remainder_pdf_path"])
    try:
        assert len(m_doc) == 12
        assert len(s_doc) == 2
        assert len(r_doc) == 10
        assert "Chapter 5" in s_doc[0].get_text("text")
        assert "Chapter 8" in s_doc[1].get_text("text")
        assert len(s_doc[1].get_images(full=True)) >= 1
    finally:
        m_doc.close()
        s_doc.close()
        r_doc.close()

    # Short doc (<= 2 pages) skips redundant split
    short_doc = pymupdf.open()
    short_doc.new_page().insert_text((72, 72), "Short page 1")
    short_doc.new_page().insert_text((72, 72), "Short page 2")
    short_bytes = short_doc.tobytes()
    short_doc.close()
    res_short = split_pdf_lossless(
        pdf_bytes=short_bytes,
        original_filename="TwoPager.pdf",
        tenant_root=tmp_path / "ten_1",
        book_id="bk_short",
        job_id="job_short",
    )
    assert res_short["slice_mode"] == "full_short_doc"
    assert res_short["remainder_pdf_path"] == ""
    assert res_short["selected_pages"] == [1, 2]


def test_durable_job_store_records_split_metadata_and_pipeline_maps_original_pages(tmp_path: Path):
    import web_app
    from services.storage_manager import StorageManager
    from services.tenant_context import TenantJobContext

    # 1. Verify DurableJobStore migration & record_split_metadata
    store = DurableJobStore(db_path=tmp_path / "jobs.db", artifacts_root=tmp_path / "artifacts")
    job, _ = store.create_or_get_job(
        user_id="admin",
        tenant_id="ten_slice",
        original_filename="Strategic_Book.pdf",
        job_id="job_slice_db_1",
        total_units=2,
    )
    store.record_split_metadata(
        "job_slice_db_1",
        master_pdf_path="/tmp/master.pdf",
        slice_pdf_path="/tmp/slice_5_8.pdf",
        remainder_pdf_path="/tmp/rem.pdf",
        selected_pages=[5, 8],
        page_number_map={1: 5, 2: 8},
        slice_mode="manual_slice",
    )
    fetched = store.get_job(job_id="job_slice_db_1", user_id="admin", tenant_id="ten_slice")
    assert fetched is not None
    assert fetched["slice_mode"] == "manual_slice"
    assert fetched["selected_pages"] == [5, 8]
    assert fetched["page_number_map"] == {"1": 5, "2": 8}

    # 2. Split 12-page book to 2 pages (5, 8) and run pipeline strictly on the 2-page slice
    pdf_bytes = _build_realistic_book_pdf(12)
    split_res = split_pdf_lossless(
        pdf_bytes=pdf_bytes,
        original_filename="Strategic_Book.pdf",
        tenant_root=tmp_path / "tenants" / "ten_slice",
        book_id="bk_pipe",
        job_id="job_pipe_1",
        selected_pages=[5, 8],
        save_remainder_part=True,
    )

    class _MockHindiTranslator:
        def get_name(self):
            return "MockHindiTranslator"

        def is_available(self):
            return True

        def is_pair_supported(self, source_lang, target_lang):
            return True

        def translate(self, text, source=None, target=None, **kwargs):
            return SimpleNamespace(translated_text="भारत के रणनीतिक हित और सुरक्षा नीति का विश्लेषण।")

        def translate_batch(self, texts, source=None, target=None, **kwargs):
            return [SimpleNamespace(translated_text="भारत के रणनीतिक हित और सुरक्षा नीति का विश्लेषण।") for _ in texts]

    ctx = TenantJobContext.from_verified_auth(
        tenant_id="ten_slice",
        user_id="admin",
        job_id="job_pipe_1",
    )
    sm = StorageManager(base_dir=tmp_path / "tenants")
    res = web_app.run_multilang_processing_stages(
        file_bytes=split_res["slice_bytes"],
        original_filename="Strategic_Book.pdf",
        source_lang="eng",
        target_langs=["hin"],
        mode="offline",
        book_context="strategic_slice",
        translator=_MockHindiTranslator(),
        ctx=ctx,
        storage_manager=sm,
        literary_polish_mode="off",
        page_number_map=split_res["page_number_map"],
    )
    hin_pages = res["languages"]["hin"]["pages"]
    # Strictly 2 pages processed (NOT 12!), with original_book_page preserved as 5 and 8!
    assert len(hin_pages) == 2
    assert hin_pages[0]["original_book_page"] == 5
    assert hin_pages[1]["original_book_page"] == 8
    assert res["languages"]["hin"]["page_number_map"] == {1: 5, 2: 8}


def test_detect_blank_pdf_flags_blank_and_accepts_content():
    blank_doc = pymupdf.open()
    for _ in range(5):
        blank_doc.new_page(width=595, height=842)
    blank_bytes = blank_doc.tobytes()
    blank_doc.close()

    res_blank = detect_blank_pdf(blank_bytes)
    assert res_blank["is_blank"] is True
    assert res_blank["total_words"] == 0

    # Visually blank PDF with white/invisible text layer MUST also be flagged as blank!
    invis_doc = pymupdf.open()
    for i in range(5):
        pg = invis_doc.new_page(width=595, height=842)
        pg.insert_text((72, 72), f"Invisible white text page {i + 1} should still be caught as blank", color=(1, 1, 1))
    invis_bytes = invis_doc.tobytes()
    invis_doc.close()
    res_invis = detect_blank_pdf(invis_bytes)
    assert res_invis["total_words"] > 0
    assert res_invis["is_blank"] is True

    real_bytes = _build_realistic_book_pdf(12)
    res_real = detect_blank_pdf(real_bytes)
    assert res_real["is_blank"] is False
    assert res_real["total_words"] > 50


def test_check_pdf_health_cached_and_book_library_marks_corrupted_blank_pdfs(tmp_path: Path):
    from services.library_history_orchestrator import build_unified_book_shelf
    from services.pdf_splitter import check_pdf_health_cached

    blank_pdf = tmp_path / "blank_book.pdf"
    bdoc = pymupdf.open()
    bdoc.new_page(width=595, height=842)
    blank_pdf.write_bytes(bdoc.tobytes())
    bdoc.close()

    corrupt_pdf = tmp_path / "corrupt_book.pdf"
    corrupt_pdf.write_bytes(b"NOT_A_VALID_PDF_STREAM_" * 10)

    good_pdf = tmp_path / "good_book.pdf"
    good_pdf.write_bytes(_build_realistic_book_pdf(6))

    assert check_pdf_health_cached(blank_pdf)["healthy"] is False
    assert check_pdf_health_cached(corrupt_pdf)["healthy"] is False
    assert check_pdf_health_cached(good_pdf)["healthy"] is True

    shelf = build_unified_book_shelf(
        grouped_books={},
        source_books=[
            {
                "id": "src_blank_1",
                "book_context": "blank_book",
                "original_filename": "blank_book.pdf",
                "title": "Blank Book",
                "stored_path": str(blank_pdf),
                "page_count": 1,
            },
            {
                "id": "src_good_1",
                "book_context": "good_book",
                "original_filename": "good_book.pdf",
                "title": "Good Book",
                "stored_path": str(good_pdf),
                "page_count": 6,
            },
        ],
    )
    by_slug = {b["book_slug"]: b for b in shelf["books"]}
    assert by_slug["blank_book"]["is_corrupted"] is True
    assert "Corrupted / Blank" in by_slug["blank_book"]["status"]
    assert by_slug["good_book"]["is_corrupted"] is False
