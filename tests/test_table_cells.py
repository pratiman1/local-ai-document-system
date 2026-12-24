"""The cells of a table are translated one by one and return to their own places in the finished PDF."""

from __future__ import annotations

from typing import Any, Dict, List

import pymupdf
import pytest

from exporters.universal_exact_exporter import export_exact_pdf_copy
from extractors.block_preparer import build_document_translation_units_from_path
from ocr.hybrid_page_router import _align_single_lines_with_peers, extract_digital_page_layout
from tests.test_paragraph_over_page_break import _Translator, _words
from translation.page_joins import page_text_from_units
from translation.translation_pipeline import run_translation_job

INTRO = "This page lists the rulers and their years, and what each of them is remembered for today."
AFTER = "The years follow the older calendar, and they may differ by one year from other books."
COLUMNS = (60, 140, 215, 300)
ROWS = [
    ["Name", "Year", "Capital", "Known for"],
    ["Ashoka", "1268", "Pataliputra", "Edicts on stone\npillars"],
    ["Akbar", "1556", "Agra", "Reform of the\nrevenue system"],
    ["Shivaji", "1674", "Raigad", "Forts in the hills"],
    ["Lakshmibai", "", "Jhansi", "Her courage"],
]
HINDI = {
    "Name": "नाम", "Year": "वर्ष", "Capital": "राजधानी", "Known for": "प्रसिद्धि",
    "Ashoka": "अशोक", "Pataliputra": "पाटलिपुत्र", "Edicts on stone pillars": "शिलालेख",
    "Akbar": "अकबर", "Agra": "आगरा", "Reform of the revenue system": "राजस्व सुधार",
    "Shivaji": "शिवाजी", "Raigad": "रायगढ़", "Forts in the hills": "पहाड़ी किले",
    "Lakshmibai": "लक्ष्मीबाई", "Jhansi": "झाँसी", "Her courage": "साहस",
}  # fmt: skip


def _page(rows: List[List[str]], starts=COLUMNS) -> pymupdf.Document:
    """Each row is one text block, as word processors write tables without vertical rules."""
    doc = pymupdf.open()
    page = doc.new_page(width=460, height=600)
    page.insert_textbox(pymupdf.Rect(60, 50, 400, 90), INTRO, fontsize=11)
    writer_y = 130
    for row in rows:
        for x, cell in zip(starts, row):
            for i, line in enumerate(cell.split("\n")):
                page.insert_text((x, writer_y + i * 9.6), line, fontsize=8)
        writer_y += 24
    page.insert_textbox(pymupdf.Rect(60, writer_y + 30, 400, writer_y + 80), AFTER, fontsize=11)
    return doc


@pytest.fixture(autouse=True)
def desktop_mode(monkeypatch, tmp_path):
    monkeypatch.setenv("APP_EXECUTION_MODE", "desktop")
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def table(tmp_path):
    path = tmp_path / "table.pdf"
    _page(ROWS).save(path)
    return path


def _units(path) -> List[Dict[str, Any]]:
    return build_document_translation_units_from_path(str(path))["pages"]["1"]


def _flat(cell: str) -> str:
    return " ".join(cell.split())


def test_each_cell_is_one_unit_in_reading_order(table):
    units = _units(table)
    cells = [u["english_text"] for u in units if u["block_type"] == "table_cell"]
    assert cells == [_flat(cell) for row in ROWS for cell in row if cell]
    assert [u["english_text"] for u in units if u["block_type"] != "table_cell"] == [INTRO, AFTER]
    assert all(u["is_translatable"] == any(c.isalpha() for c in u["english_text"]) for u in units)


def test_layout_has_the_same_cells_as_the_units(table):
    with pymupdf.open(table) as doc:
        regions = extract_digital_page_layout(doc[0], 1)["text_regions"]
    cells = [u["english_text"] for u in _units(table) if u["block_type"] == "table_cell"]
    assert [_flat(r["text"]) for r in regions if "table_row" in r] == cells


def test_page_text_has_one_line_for_each_row(table):
    page = run_translation_job(
        pages=[{"page_number": 1, "text": INTRO}],
        source_lang="eng",
        target_lang="hin",
        translator=_Translator(),
        pdf_path=str(table),
        resume_from_recovery=False,
    )["translated_pages"][0]
    rows = [p for p in page["translated_text"].split("\n\n") if " | " in p]
    assert [len(r.split(" | ")) for r in rows] == [sum(1 for cell in row if cell) for row in ROWS]
    assert "1556" in rows[2]
    assert _words(rows[1]) == 6


def _translated_text(table) -> str:
    units = _units(table)
    for u in units:
        u["translated_text"] = HINDI.get(u["english_text"], u["english_text"] if not u["is_translatable"] else "")
    units[0]["translated_text"] = "इस पृष्ठ पर शासकों और उनके वर्षों की सूची है।"
    units[-1]["translated_text"] = "वर्ष पुराने पंचांग के अनुसार हैं।"
    return page_text_from_units(units)


def _drawn(table, text: str) -> List[List[str]]:
    result = export_exact_pdf_copy(
        table.read_bytes(), translated_pages=[{"page_number": 1, "translated_text": text}], target_lang="hin"
    )
    assert result["missing_text_pages"] == []
    ends = [*COLUMNS[1:], 440]
    with pymupdf.open(stream=result["bytes"], filetype="pdf") as doc:
        return [
            [
                " ".join(doc[0].get_text("text", clip=pymupdf.Rect(x - 1, 118 + i * 24, end - 1, 141 + i * 24)).split())
                for x, end in zip(COLUMNS, ends)
            ]
            for i in range(len(ROWS))
        ]


def test_every_translated_cell_is_drawn_in_its_own_cell(table):
    # Whether the text layer reports the gap between two words as a space depends on the installed fonts.
    def compact(rows: List[List[str]]) -> List[List[str]]:
        return [["".join(cell.split()) for cell in row] for row in rows]

    expected = [[HINDI.get(_flat(cell), cell) for cell in row] for row in ROWS]
    assert compact(_drawn(table, _translated_text(table))) == compact(expected)


def test_edited_table_that_no_longer_matches_loses_no_text(table):
    text = _translated_text(table).replace("अकबर | ", "अकबर ")
    drawn = " ".join(cell for row in _drawn(table, text) for cell in row)
    assert "|" not in drawn
    assert all(word in drawn for word in ("अशोक", "अकबर", "साहस"))


def test_row_saved_as_one_paragraph_stays_in_its_row(table):
    text = _translated_text(table).replace(" | ", " ")
    drawn = [" ".join(row) for row in _drawn(table, text)]
    assert all(HINDI[_flat(row[0])] in line for row, line in zip(ROWS, drawn))


def _tight_page(rows: List[Dict[int, str]], title: str = "") -> pymupdf.Document:
    """A page that holds nothing but a header and table rows, each given as {column: cell}."""
    doc = pymupdf.open()
    page = doc.new_page(width=460, height=600)
    page.insert_text((240, 80), "A Book Of Kings", fontsize=8)
    if title:
        page.insert_text((COLUMNS[0], 108), title, fontsize=8)
    for i, row in enumerate(rows):
        for column, cell in row.items():
            page.insert_text((COLUMNS[column], 130 + i * 13), cell, fontsize=8)
    return doc


FULL_ROWS = [dict(enumerate(["Akbar", "1556", "Agra", "Reform"])) for _ in range(4)]


def test_short_rows_at_both_ends_belong_to_the_table(tmp_path):
    rows = [{3: "the older kings"}, *FULL_ROWS, {0: "Shivaji", 3: "Forts"}]
    path = tmp_path / "book.pdf"
    _tight_page(rows).save(path)
    cells = [u["english_text"] for u in _units(path) if u["block_type"] == "table_cell"]
    assert cells == [cell for row in rows for cell in row.values()]


def test_title_above_the_table_stays_out_of_it(tmp_path):
    path = tmp_path / "book.pdf"
    _tight_page(FULL_ROWS, title="Kings of the north").save(path)
    assert [u["block_type"] for u in _units(path) if "north" in u["english_text"]] != ["table_cell"]


def test_cells_keep_their_left_alignment():
    cell = {"bbox": [300, 100, 440, 110], "alignment": "left", "line_count": 1}
    neighbour = {"bbox": [60, 50, 440, 90], "alignment": "justify", "line_count": 3}
    regions = [{**cell, "table_row": 1}, dict(cell), neighbour]
    _align_single_lines_with_peers(regions)
    assert [r["alignment"] for r in regions] == ["left", "right", "justify"]


def test_header_is_found_on_a_page_that_is_all_table(tmp_path):
    doc = _tight_page(FULL_ROWS)
    for _ in range(3):
        doc.insert_pdf(_tight_page(FULL_ROWS))
    path = tmp_path / "book.pdf"
    doc.save(path)
    pages = build_document_translation_units_from_path(str(path))["pages"]
    assert all([u["english_text"] for u in p if u["block_type"] == "header"] == ["A Book Of Kings"] for p in pages.values())


def test_contents_page_is_not_a_table(tmp_path):
    rows = [[f"{n}.", f"The long story of chapter {n}", "", f"{n * 12}"] for n in range(1, 7)]
    path = tmp_path / "contents.pdf"
    _page(rows, (60, 90, 250, 380)).save(path)
    assert not any(u["block_type"] == "table_cell" for u in _units(path))
