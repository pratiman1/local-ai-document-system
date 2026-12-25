"""A page whose translated table does not match the printed one is marked, and its text stays on its page."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import pymupdf
import pytest

from exporters.text_sharing import share_table_rows, table_differs
from exporters.universal_exact_exporter import export_exact_pdf_copy
from extractors.table_cells import TABLE_ROW
from services.book_quality_state import mark_pdf_problems, summarize_book_quality
from services.page_defect_map import build_defect_map

INTRO = "This page lists the towns of the province, and what was paid in each of them in those days."
HINDI_INTRO = "इस पृष्ठ पर प्रांत के नगरों की सूची है, और यह भी कि उन दिनों हर नगर में कितना भुगतान हुआ।"
TOWNS = [["Delhi", "4200", "880"], ["Agra", "3890", "975"], ["Jhansi", "3580", "1070"], ["Pune", "3270", "1165"]]
HINDI = ["दिल्ली", "आगरा", "झाँसी", "पुणे"]
ROWS = [f"{name} | {row[1]} | {row[2]}" for name, row in zip(HINDI, TOWNS)]


@pytest.fixture(autouse=True)
def desktop_mode(monkeypatch, tmp_path):
    monkeypatch.setenv("APP_EXECUTION_MODE", "desktop")
    monkeypatch.chdir(tmp_path)


def _regions(rows: Sequence[Sequence[str]] = TOWNS) -> List[Dict[str, Any]]:
    return [{"region_id": "intro", "text": INTRO, "bbox": [60, 50, 400, 90]}] + [
        {"region_id": f"{i}-{j}", "text": cell, "bbox": [70 + 110 * j, 130 + 20 * i, 150 + 110 * j, 140 + 20 * i], TABLE_ROW: i}
        for i, row in enumerate(rows)
        for j, cell in enumerate(row)
    ]  # fmt: skip


MARKDOWN = ["| " + row + " |" for row in ROWS]
TEXTS = {
    "one line for each row": (ROWS, False),
    "as Markdown": ([MARKDOWN[0], "|---|---|---|", *MARKDOWN[1:]], False),
    "figures in Hindi digits": ([ROWS[0].replace("4200", "४२००"), *ROWS[1:]], False),
    "rows without signs": ([row.replace(" | ", " ") for row in ROWS], False),
    "a row is missing": (ROWS[1:], True),
    "rows are there twice": ([*ROWS, *ROWS], True),
    "a cell is missing": ([ROWS[0], ROWS[1].replace(" | 975", ""), *ROWS[2:]], True),
    "all in one line": ([" ".join(MARKDOWN)], True),
    "figures of two rows exchanged": ([ROWS[0].replace("4200", "3890"), ROWS[1].replace("3890", "4200"), *ROWS[2:]], True),
    "twice without signs": ([row.replace(" | ", " ") for row in [*ROWS, *ROWS]], True),
    "other order without signs": ([ROWS[i].replace(" | ", " ") for i in (3, 2, 1, 0)], True),
}  # fmt: skip


@pytest.mark.parametrize("kind", TEXTS)
def test_table_with_other_rows_cells_or_figures_is_found(kind):
    lines, differs = TEXTS[kind]
    assert table_differs("\n\n".join([HINDI_INTRO, *lines]), _regions()) is differs


def test_table_signs_on_a_page_without_a_table_are_found():
    regions = _regions()[:1]
    assert table_differs("\n".join([HINDI_INTRO, *MARKDOWN]), regions)
    assert not table_differs(HINDI_INTRO, regions)
    assert not table_differs("\n".join(MARKDOWN), [{**regions[0], "text": "a | b"}])


def test_cells_of_a_markdown_table_go_into_their_places():
    cells = _regions()[1:]
    rows = [cells[i : i + 3] for i in range(0, len(cells), 3)]
    shares, left = share_table_rows([[HINDI_INTRO], [MARKDOWN[0], "| --- | --- | --- |", *MARKDOWN[1:]]], rows)
    assert [shares[f"{i}-0"] for i in range(4)] == HINDI
    assert left == [[HINDI_INTRO]]


def _export(lines: Sequence[str], with_table: bool = True) -> Dict[str, Any]:
    doc = pymupdf.open()
    page = doc.new_page(width=460, height=640)
    page.insert_textbox(pymupdf.Rect(60, 50, 400, 90), INTRO, fontsize=11)
    if with_table:
        for region in _regions()[1:]:
            page.insert_text((region["bbox"][0], region["bbox"][3]), region["text"], fontsize=9)
    text = "\n\n".join([HINDI_INTRO, *lines])
    return export_exact_pdf_copy(
        doc.tobytes(), translated_pages=[{"page_number": 1, "translated_text": text}], target_lang="hin"
    )


def test_export_names_the_page_and_keeps_its_text_on_it():
    good = _export(ROWS)
    assert good["table_mismatch_pages"] == [] and "table on page" not in good["truncation_warning"]
    twice = _export([*ROWS, *ROWS])
    assert twice["table_mismatch_pages"] == [1]
    assert "The table on page(s) 1 " in twice["truncation_warning"]
    assert twice["page_count"] == 1


def test_long_table_without_a_place_on_the_page_adds_no_page():
    result = _export(["\n".join(MARKDOWN * 40)], with_table=False)
    assert result["table_mismatch_pages"] == [1]
    assert result["page_count"] == 1


def test_marked_page_stays_open_until_a_person_approves_it():
    pages: List[Dict[str, Any]] = [{"page_number": 1}, {"page_number": 2}]
    mark_pdf_problems(pages, {"table_mismatch_pages": [2]})
    summary = summarize_book_quality(pages)
    assert summary["open_pages"] == [2] and summary["review_reasons"] == {"table_mismatch": 1}
    assert [(row["page_number"], row["tag"]) for row in build_defect_map(pages)] == [(2, "Table Mismatch")]
    pages[1]["review_approved"] = True
    assert summarize_book_quality(pages)["is_ready"] and build_defect_map(pages) == []
    del pages[1]["review_approved"]
    mark_pdf_problems(pages, {"table_mismatch_pages": []})
    assert summarize_book_quality(pages)["is_ready"]
