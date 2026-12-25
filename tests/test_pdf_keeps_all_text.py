"""A finished PDF must hold all of the saved translation, or the book must count as not ready."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pymupdf
import pytest

from exporters.layout_math import _htmlbox_font, reconstruct_pdf_deterministic
from exporters.universal_exact_exporter import export_exact_pdf_copy, find_pages_missing_text
from services.book_quality_state import mark_pdf_problems, summarize_book_quality

SOURCE = "The person who seeks truth must first learn patience, because every answer arrives late. "
SENTENCE = "जो व्यक्ति सत्य की खोज करता है उसे पहले धैर्य सीखना चाहिए, क्योंकि प्रत्येक उत्तर देर से आता है।"
HEADER = "The Search For Truth"
HEADER_HI = "सत्य की खोज"
PARAGRAPH = " ".join([SENTENCE] * 3)


def _book(pages: int = 3, paragraphs: int = 4, margin: int = 0) -> bytes:
    doc = pymupdf.open()
    for number in range(pages):
        page = doc.new_page(width=420, height=595 + 2 * margin)
        page.insert_text((150, 38 + margin), HEADER, fontsize=9)
        for i in range(paragraphs):
            top = 60 + margin + i * 110
            page.insert_textbox(pymupdf.Rect(50, top, 370, top + 100), SOURCE * 3, fontsize=11, fontname="tiro")
        page.insert_text((205, 580 + margin), str(number + 7), fontsize=9)
    return doc.tobytes()


def _export(page_text: str, margin: int = 0, **page_fields):
    return export_exact_pdf_copy(
        _book(margin=margin),
        translated_pages=[{"page_number": n, "translated_text": page_text, **page_fields} for n in (1, 2, 3)],
        target_lang="hin",
    )


def _page(result, clip=None) -> str:
    with pymupdf.open(stream=result["bytes"], filetype="pdf") as doc:
        return " ".join(doc[1].get_text("text", clip=clip).split())


HEADER_BOX = pymupdf.Rect(0, 0, 420, 50)


@pytest.mark.parametrize(
    "page_text",
    [
        pytest.param("\n\n".join([PARAGRAPH] * 4), id="header-left-out"),
        pytest.param("\n\n".join([PARAGRAPH] * 5), id="as-many-paragraphs-as-boxes"),
        pytest.param(" ".join([PARAGRAPH] * 4), id="one-merged-paragraph"),
        pytest.param("\n\n".join([PARAGRAPH] * 4 + ["8"]), id="with-page-number"),
    ],
)
def test_page_text_without_the_running_header_stays_out_of_the_header_box(page_text):
    result = _export(page_text)
    assert _page(result).count("व्यक्ति") == page_text.count("व्यक्ति")
    assert _page(result, HEADER_BOX) == HEADER
    assert result["missing_text_pages"] == []
    assert result["very_small_type_pages"] == []


def test_header_is_found_on_a_page_with_wide_margins():
    result = _export("\n\n".join([PARAGRAPH] * 4), margin=100)
    assert _page(result, pymupdf.Rect(0, 0, 420, 150)) == HEADER
    assert _page(result).count("व्यक्ति") == 12
    assert result["very_small_type_pages"] == []


def test_translated_header_in_the_page_text_goes_into_the_header_box():
    result = _export("\n\n".join([HEADER_HI] + [PARAGRAPH] * 3))
    assert _page(result, HEADER_BOX) == HEADER_HI


def test_saved_running_header_is_used_when_the_page_text_leaves_it_out():
    result = _export("\n\n".join([PARAGRAPH] * 4), running_headers={HEADER: HEADER_HI})
    assert _page(result, HEADER_BOX) == HEADER_HI
    assert _page(result).count("व्यक्ति") == 12


def test_text_far_too_long_for_its_box_is_shrunk_and_reported_instead_of_cut():
    doc = pymupdf.open()
    page = doc.new_page(width=420, height=595)
    page.insert_text((50, 100), "Short heading", fontsize=11)
    page.insert_textbox(pymupdf.Rect(50, 112, 370, 300), SOURCE * 3, fontsize=11)
    regions = [
        {"region_id": "a", "bbox": [50, 90, 125, 104], "text": "Short heading", "font_size": 11.0},
        {"region_id": "b", "bbox": [50, 112, 370, 160], "text": SOURCE, "font_size": 11.0},
    ]
    result = reconstruct_pdf_deterministic(
        doc.tobytes(),
        [{"page_number": 1, "width": 420, "height": 595, "graphics": [], "text_regions": regions}],
        {"a": PARAGRAPH, "b": SENTENCE},
        target_lang="hin",
    )
    with pymupdf.open(stream=result["pdf_bytes"], filetype="pdf") as out:
        assert out[0].get_text("text").count("व्यक्ति") == 4
    assert result["very_small_type_pages"] == [1]


def test_missing_text_is_found_by_reading_the_finished_pdf():
    complete = _export("\n\n".join([PARAGRAPH] * 4))["bytes"]
    saved = "\n\n".join([PARAGRAPH] * 4)
    assert find_pages_missing_text(complete, {2: saved}, "hin") == []
    assert find_pages_missing_text(complete, {2: saved + PARAGRAPH}, "hin") == [2]
    assert find_pages_missing_text(complete, {2: saved + PARAGRAPH}, "hin", skip_pages={2}) == []


def test_book_with_an_incomplete_pdf_is_not_ready_until_the_pdf_is_repaired():
    pages = [{"page_number": 1}, {"page_number": 2, "review_approved": True}, {"page_number": 3}]
    assert mark_pdf_problems(pages, {"missing_text_pages": [2], "very_small_type_pages": [3]})
    summary = summarize_book_quality(pages)
    assert summary["open_pages"] == [2, 3]
    assert not summary["is_ready"]
    assert summary["review_reasons"] == {"pdf_missing_text": 1, "pdf_very_small_type": 1}
    assert not mark_pdf_problems(pages, {"missing_text_pages": [], "very_small_type_pages": []})
    assert summarize_book_quality(pages)["is_ready"]


def test_saved_book_records_the_state_of_its_pdf(tmp_path):
    source = (Path(__file__).resolve().parent.parent / "web_app.py").read_text(encoding="utf-8")
    function = next(
        n for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name == "_record_pdf_state_in_draft"
    )
    from typing import Any, Dict

    from services.book_quality_state import open_page_numbers
    from services.storage_manager import atomic_write_bytes

    scope = {
        "Any": Any, "Dict": Dict, "Path": Path, "atomic_write_bytes": atomic_write_bytes,
        "mark_pdf_problems": mark_pdf_problems, "open_page_numbers": open_page_numbers,
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), "web_app.py", "exec"), scope)
    draft = tmp_path / "book_hin_editable.json"
    draft.write_text(json.dumps({"step_human_polished": True, "pages": [{"page_number": 1}]}), encoding="utf-8")

    scope["_record_pdf_state_in_draft"](draft, {"missing_text_pages": [1]})
    assert json.loads(draft.read_text(encoding="utf-8"))["step_human_polished"] is False
    scope["_record_pdf_state_in_draft"](draft, {"missing_text_pages": []})
    assert json.loads(draft.read_text(encoding="utf-8")) == {"step_human_polished": True, "pages": [{"page_number": 1}]}


URDU = "سچ کی تلاش کرنے والے کو پہلے صبر سیکھنا چاہیے، کیونکہ ہر جواب دیر سے آتا ہے۔"
HAS_NASTALIQ = _htmlbox_font("urd")[2] is not None


@pytest.mark.skipif(not HAS_NASTALIQ, reason="the Nastaliq font is not installed")
@pytest.mark.parametrize("height, too_small", [(200, []), (40, []), (25, [1])])
def test_urdu_shrunk_until_hardly_readable_is_reported(height, too_small):
    doc = pymupdf.open()
    doc.new_page(width=420, height=595)
    regions = [
        {"region_id": "a", "bbox": [50, 112, 370, 112 + height], "text": SOURCE, "font_size": 11.0},
        {"region_id": "b", "bbox": [50, 113 + height, 370, 160 + height], "text": SOURCE, "font_size": 11.0},
    ]
    result = reconstruct_pdf_deterministic(
        doc.tobytes(),
        [{"page_number": 1, "width": 420, "height": 595, "graphics": [], "text_regions": regions}],
        {"a": " ".join([URDU] * 4), "b": URDU},
        target_lang="urd",
    )
    assert result["very_small_type_pages"] == too_small


def test_a_formula_of_loose_signs_stays_as_printed():
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_textbox(pymupdf.Rect(118, 321, 478, 345), SOURCE[:60], fontsize=11, fontname="tiro")
    pieces = [(89, 437, "=———")] + [(x, 437, "+") for x in (120, 138, 164, 183, 209, 252, 290)]
    pieces += [(x, 431, "1") for x in (113, 146, 191, 231, 269)] + [(83, 438, "1")]
    pieces += [(x, 438, "—") for x in (127, 153, 172, 198, 217, 241)]
    pieces += [(x, 445, text) for x, text in ((113, "2"), (146, "4"), (191, "8"), (229, "16"), (267, "32"))]
    writer = pymupdf.TextWriter(page.rect)
    for x, y, piece in pieces:
        writer.append((x, y), piece, fontsize=10, font=pymupdf.Font("tiro"))
    writer.write_text(page)
    band = pymupdf.Rect(0, 415, 612, 450)
    printed = [(word[4], round(word[0]), round(word[1])) for word in page.get_text("words", clip=band)]
    # The saved translation of a page holds the formula's pieces as paragraphs of their own.
    saved = [SENTENCE, "=———\n+\n+\n+\n+\n+\n+", "+", "1", "1", "1", "1", "1", "1", "— 1", "— —\n— — —"]
    saved += ["2", "4", "8", "16", "32"]
    result = export_exact_pdf_copy(
        doc.tobytes(), translated_pages=[{"page_number": 1, "translated_text": "\n\n".join(saved)}], target_lang="hin"
    )
    with pymupdf.open(stream=result["bytes"], filetype="pdf") as out:
        assert "व्यक्ति" in out[0].get_text()
        kept = [(word[4], round(word[0]), round(word[1])) for word in out[0].get_text("words", clip=band)]
    assert kept == printed
