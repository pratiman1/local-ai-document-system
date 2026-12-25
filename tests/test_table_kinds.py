"""Tables of every common kind keep each cell in its place, and pages that only look like tables stay whole."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import pymupdf
import pytest

from exporters.universal_exact_exporter import export_exact_pdf_copy
from extractors.block_preparer import build_document_translation_units_from_path
from extractors.table_cells import CELL_SEPARATOR, TABLE_ROW, split_table_rows
from translation.page_joins import page_text_from_units

INTRO = "This page lists the towns of the province, and what each of them was known for in those days."
AFTER = "The figures follow the older census, and they may differ a little from those in other books."
NAMES = ["Delhi", "Agra", "Jhansi", "Raigad", "Pune", "Nagpur"]
TRADES = ["Paper", "Marble", "Iron", "Timber", "Silk", "Oranges"]
RIVERS = ["Yamuna", "Chambal", "Betwa", "Savitri", "Mutha", "Nag"]
HINDI = dict(zip(
    [*NAMES, *TRADES, *RIVERS, "Town", "Trade", "River", "Year"],
    "दिल्ली आगरा झाँसी रायगढ़ पुणे नागपुर कागज़ संगमरमर लोहा लकड़ी रेशम संतरे यमुना चंबल बेतवा सावित्री मुठा नाग नगर व्यापार नदी वर्ष".split(),
))  # fmt: skip

Row = Sequence[str]


@pytest.fixture(autouse=True)
def desktop_mode(monkeypatch, tmp_path):
    monkeypatch.setenv("APP_EXECUTION_MODE", "desktop")
    monkeypatch.chdir(tmp_path)


def _x(place: float, alignment: str, text: str) -> float:
    width = pymupdf.get_text_length(text, fontsize=9)
    return place - {"left": 0, "right": width, "center": width / 2}[alignment]


def _page(rows: Sequence[Row], columns: Sequence[Tuple[float, str]], *, height: float = 20, ruled: bool = False) -> Any:
    doc = pymupdf.open()
    page = doc.new_page(width=460, height=640)
    page.insert_textbox(pymupdf.Rect(60, 50, 400, 90), INTRO, fontsize=11)
    y = 130.0
    for row in rows:
        for (place, alignment), text in zip(columns, row):
            for i, line in enumerate(text.split("\n")):
                page.insert_text((_x(place, alignment, line), y + 11 * i), line, fontsize=9)
        if ruled:
            page.draw_line((55, y + 7), (405, y + 7), width=0.5)
        y += height
    page.insert_textbox(pymupdf.Rect(60, y + 24, 400, y + 70), AFTER, fontsize=11)
    return doc


def _units(doc: Any, tmp_path) -> List[Dict[str, Any]]:
    path = tmp_path / "page.pdf"
    doc.save(path)
    return build_document_translation_units_from_path(str(path))["pages"]["1"]


def _table_cells(units: Sequence[Dict[str, Any]]) -> List[str]:
    return [u["english_text"] for u in units if u["block_type"] == "table_cell"]


def _ink(page: Any, area: pymupdf.Rect) -> Optional[Tuple[float, float]]:
    """The left and right edge of what is printed in an area. Text layers do not tell shaped text apart."""
    pix = page.get_pixmap(dpi=144, clip=area, colorspace=pymupdf.csGRAY)
    dark = [x for y in range(pix.height) for x in range(pix.width) if pix.samples[y * pix.stride + x] < 128]
    return (area.x0 + min(dark) / 2, area.x0 + max(dark) / 2) if dark else None


TOWNS = [["Town", "Trade", "River"], *map(list, zip(NAMES, TRADES, RIVERS))]
KINDS = {
    "two columns": ([row[:2] for row in TOWNS], [(70, "left"), (230, "left")], {}),
    "two ruled columns": ([row[:2] for row in TOWNS], [(70, "left"), (230, "left")], {"ruled": True}),
    "centred": (TOWNS, [(100, "center"), (220, "center"), (340, "center")], {}),
    "right-aligned": (TOWNS, [(70, "left"), (250, "right"), (380, "right")], {}),
    "close rows": (TOWNS, [(70, "left"), (180, "left"), (300, "left")], {"height": 11.5}),
    "figures": (
        [["Town", "Year", "Year"], *([n, str(4200 - 310 * i), str(880 + 95 * i)] for i, n in enumerate(NAMES))],
        [(70, "left"), (250, "right"), (380, "right")],
        {"height": 11.5},
    ),
    "figures in overlapping rows": (
        [["Town", "Trade", "Year"], *([n, t, str(880 + 95 * i)] for i, (n, t) in enumerate(zip(NAMES, TRADES)))],
        [(70, "left"), (180, "left"), (380, "right")],
        {"height": 9.6},
    ),
    "only figures": (
        [["1951", "4200", "880"], ["1961", "3890", "975"], ["1971", "3580", "1070"], ["1981", "3270", "1165"]],
        [(110, "right"), (250, "right"), (380, "right")],
        {"height": 11.5},
    ),
    "one figure": (
        [["Town", "Year"], *([n, str(4200 - 310 * i)] for i, n in enumerate(NAMES))],
        [(70, "left"), (250, "right")],
        {},
    ),
}


@pytest.mark.parametrize("kind", KINDS)
def test_each_cell_is_translated_alone_and_drawn_in_its_place(kind, tmp_path):
    rows, columns, options = KINDS[kind]
    doc = _page(rows, columns, **options)
    source = doc.tobytes()
    units = _units(doc, tmp_path)
    assert _table_cells(units) == [cell for row in rows for cell in row]

    for unit in units:
        text = unit["english_text"]
        unit["translated_text"] = HINDI.get(text, text if text.isdigit() else "यह इस प्रांत के नगरों की सूची है।")
    text = page_text_from_units(units)
    assert text.count("\n\n") >= len(rows) and text.count(CELL_SEPARATOR) == len(rows) * (len(columns) - 1)
    result = export_exact_pdf_copy(source, translated_pages=[{"page_number": 1, "translated_text": text}], target_lang="hin")
    assert result["missing_text_pages"] == []

    with pymupdf.open(stream=result["bytes"], filetype="pdf") as out:
        for r, row in enumerate(rows):
            baseline = 130 + r * options.get("height", 20)
            # Nothing of the source is left behind or missing.
            source_words = out[0].get_text("text", clip=pymupdf.Rect(50, baseline - 5, 420, baseline - 1)).split()
            assert [w for w in source_words if w.isascii()] == [cell for cell in row if cell.isdigit()]
            for c, (place, alignment) in enumerate(columns):
                ink = _ink(out[0], pymupdf.Rect(place - 60, baseline - 6, place + 60, baseline))
                assert ink is not None, (r, c)
                drawn = {"left": ink[0], "right": ink[1], "center": sum(ink) / 2}[alignment]
                assert abs(drawn - place) <= 3.5, (r, c, row[c])


def test_first_row_in_one_block_with_the_paragraph_above_belongs_to_the_table():
    def line(text: str, x: float, y: float) -> Dict[str, Any]:
        return {"bbox": (x, y, x + 5.0 * len(text), y + 11), "spans": [{"text": text, "size": 9.0}]}

    blocks = [
        {"type": 0, "bbox": (60, 60, 400, 111), "lines": [
            line("The towns of the province and what each of them made", 60, 60), line("in those days.", 60, 73),
            line("Town", 60, 100), line("Trade", 260, 100),
        ]},
        *({"type": 0, "bbox": (60, 118 + 18 * i, 330, 129 + 18 * i),
           "lines": [line(name, 60, 118 + 18 * i), line(trade, 260, 118 + 18 * i)]}
          for i, (name, trade) in enumerate(zip(NAMES, TRADES))),
    ]  # fmt: skip
    out = split_table_rows(blocks)
    assert TABLE_ROW not in out[0] and len(out[0]["lines"]) == 2
    assert [b["lines"][0]["spans"][0]["text"] for b in out[1:3]] == ["Town", "Trade"]
    assert sum(TABLE_ROW in b for b in out) == 14


def test_two_tables_on_a_page_have_rows_of_their_own(tmp_path):
    doc = _page([row[:2] for row in TOWNS], [(70, "left"), (230, "left")])
    page = doc[0]
    for i, row in enumerate(TOWNS):
        for x, cell in zip((90, 200, 330), row):
            page.insert_text((x, 400 + 20 * i), cell, fontsize=9)
    units = [u for u in _units(doc, tmp_path) if u["block_type"] == "table_cell"]
    rows: Dict[int, List[str]] = {}
    for unit in units:
        rows.setdefault(unit["meta"][TABLE_ROW], []).append(unit["english_text"])
    assert list(rows.values()) == [*(row[:2] for row in TOWNS), *TOWNS]


LEFT = "The caravan left the city before dawn and took\nthe old road along the river until it reached\nthe ford where the merchants used to wait for\nthe boats that carried their salt and cloth to\nthe markets in the hills beyond the plain".split("\n")
RIGHT = "when the rains had passed and the fields were\ndry enough to cross with loaded carts and the\nguards who had been hired in the last village\ncould see the towers of the fort rising above\nthe mango groves that lined the royal road".split("\n")
NOT_TABLES = {
    "text in two columns": ([list(pair) for pair in zip(LEFT, RIGHT)], [(40, "left"), (250, "left")]),
    "numbered list": ([[f"{i}.", f"The {t.lower()} trade of {n}"] for i, (n, t) in enumerate(zip(NAMES, TRADES), 1)], [(70, "left"), (100, "left")]),
    "lettered list": ([[f"({'abcdef'[i]})", f"The trade of {n}"] for i, n in enumerate(NAMES)], [(70, "left"), (100, "left")]),
    "contents": ([[f"The trade of {n}", str(3 + 14 * i)] for i, n in enumerate(NAMES)], [(70, "left"), (380, "right")]),
    "contents with Roman numbers": ([["Preface", "ix"], ["Thanks", "xi"], *([n, str(3 + 14 * i)] for i, n in enumerate(NAMES))], [(70, "left"), (380, "right")]),
    "numbered contents": ([[f"{i}.", f"The trade of {n}", str(3 + 14 * i)] for i, n in enumerate(NAMES, 1)], [(60, "left"), (90, "left"), (380, "right")]),
    "contents with numbered sections": ([[f"{i}", f"{i}.1", f"The trade of {n}", str(3 + 14 * i)] for i, n in enumerate(NAMES, 1)], [(60, "left"), (80, "left"), (110, "left"), (380, "right")]),
    "index in two columns": ([[f"{a}, {12 + i}", f"{b}, {7 * i + 3}, {90 - i}"] for i, (a, b) in enumerate(zip(NAMES, RIVERS))], [(60, "left"), (250, "left")]),
}  # fmt: skip


@pytest.mark.parametrize("kind", NOT_TABLES)
@pytest.mark.parametrize("height", [20, 11.5])
def test_other_pages_are_no_tables(kind, height, tmp_path):
    rows, columns = NOT_TABLES[kind]
    assert _table_cells(_units(_page(rows, columns, height=height), tmp_path)) == []


def test_table_with_serial_numbers_and_wrapped_labels_is_found(tmp_path):
    rows = [["No.", "Town", "Trade", "River"]]
    rows += [[str(i + 1), name, trade, river] for i, (name, trade, river) in enumerate(zip(NAMES, TRADES, RIVERS))]
    doc = _page(rows, [(60, "left"), (90, "left"), (200, "left"), (310, "left")])
    cells = _table_cells(_units(doc, tmp_path))
    assert cells[:4] == rows[0] and cells[4:8] == rows[1]


@pytest.mark.parametrize("own_block", [False, True])
def test_label_in_two_lines_is_one_cell(own_block):
    def line(text, x, y):
        return {"bbox": (x, y, x + 5 * len(text), y + 10), "spans": [{"text": text}]}

    lines = []
    for i, (name, trade) in enumerate(zip(NAMES, TRADES)):
        lines += [line(name, 60, 100 + 30 * i), line(trade, 200, 100 + 30 * i)]
    label = line("and around", 60, 111)
    blocks = [{"type": 0, "bbox": (60, 100, 260, 270), "lines": lines if own_block else [*lines, label]}]
    if own_block:
        blocks.append({"type": 0, "bbox": label["bbox"], "lines": [label]})
    cells = [" ".join(ln["spans"][0]["text"] for ln in b["lines"]) for b in split_table_rows(blocks) if TABLE_ROW in b]
    assert cells[:4] == ["Delhi and around", "Paper", "Agra", "Marble"]
    assert len(cells) == 2 * len(NAMES)


def test_page_header_above_a_table_is_no_row(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page(width=460, height=640)
    page.insert_text((70, 80), "Towns of the Province", fontsize=9)
    page.insert_text((230, 80), "217", fontsize=9)
    for i, (name, trade, _) in enumerate(TOWNS):
        page.insert_text((70, 110 + 16 * i), name, fontsize=9)
        page.insert_text((230, 110 + 16 * i), trade, fontsize=9)
    page.insert_textbox(pymupdf.Rect(60, 260, 400, 320), AFTER, fontsize=11)
    assert _table_cells(_units(doc, tmp_path))[:4] == ["Town", "Trade", "Delhi", "Paper"]


def test_figures_beside_the_second_line_of_a_label_belong_to_the_same_row():
    def row_block(y, *cells):
        lines = [{"bbox": (x, y, x + 5 * len(t), y + 10), "spans": [{"text": t}]} for x, t in cells]
        return {"type": 0, "bbox": (cells[0][0], y, lines[-1]["bbox"][2], y + 10), "lines": lines}

    # All lines stand at one distance, and a word of the heading reaches over the names.
    blocks = [row_block(85, (40, "No"), (70, "Name"), (150, "Page where"), (260, "Year"))]
    y = 100
    for i, name in enumerate(NAMES):
        figures = [(185, str(311 + i)), (260, str(2 + i))]
        if i == 2:
            blocks += [row_block(y, (40, "3"), (70, name)), row_block(y + 16, (70, "and other places"), *figures)]
            y += 32
        else:
            blocks.append(row_block(y, (40, str(i + 1)), (70, f"{name} and villages"), *figures))
            y += 16
    rows = {}
    for block in split_table_rows(blocks):
        rows.setdefault(block.get(TABLE_ROW), []).append(" ".join(ln["spans"][0]["text"] for ln in block["lines"]))
    assert ["3", "Jhansi and other places", "313", "4"] in rows.values() and len(rows) == len(NAMES) + 1
