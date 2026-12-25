"""Text in two cells that a printed line parts must not become one region."""

import sys
from pathlib import Path

import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ocr.hybrid_page_router import _split_at_table_rules, _table_rules, extract_digital_page_layout


def _line(text, x0, y0, x1):
    return {"bbox": (x0, y0, x1, y0 + 12), "spans": [{"text": text, "size": 10, "bbox": (x0, y0, x1, y0 + 12)}]}


def _split(lines, *, upright=((257, 210, 258, 262),), level=()):
    box = (min(l["bbox"][0] for l in lines), min(l["bbox"][1] for l in lines),
           max(l["bbox"][2] for l in lines), max(l["bbox"][3] for l in lines))  # fmt: skip
    parts = _split_at_table_rules(
        {"type": 0, "bbox": box, "lines": lines}, [pymupdf.Rect(v) for v in upright], [pymupdf.Rect(h) for h in level]
    )
    return [([ln["spans"][0]["text"] for ln in part["lines"]], part["bbox"]) for part in parts]


CELLS = [_line("AB12.N2", 89, 214, 140), _line("XY 650.A1", 259, 214, 336), _line("This number says", 89, 227, 240)]


def test_each_side_of_the_line_becomes_its_own_region():
    assert _split(CELLS) == [
        (["AB12.N2", "This number says"], (89, 214, 240, 239)),
        (["XY 650.A1"], (259, 214, 336, 226)),
    ]
    rows = _split(CELLS, level=[(70, 226, 430, 226.5)])
    assert [texts for texts, _box in rows] == [["AB12.N2"], ["XY 650.A1"], ["This number says"]]


def test_an_empty_line_does_not_stretch_a_cell_over_its_neighbour():
    assert _split([_line("Right cell", 262, 214, 380), _line("  ", 71, 230, 74)]) == [(["Right cell"], (262, 214, 380, 226))]


def test_text_that_runs_across_the_line_or_stands_beside_it_stays_together():
    heading = [_line("A heading over both", 89, 214, 400), _line("XY", 259, 230, 336)]
    assert len(_split(heading)) == 1
    assert len(_split(CELLS, upright=[(257, 300, 258, 400)])) == 1


def test_a_page_with_a_ruled_table_keeps_its_cells_apart():
    doc = pymupdf.open()
    page = doc.new_page(width=504, height=648)
    page.draw_line(pymupdf.Point(257, 200), pymupdf.Point(257, 260))
    page.insert_text((89, 215), "Call number one says this", fontsize=10)
    page.insert_text((262, 215), "Call number two says that", fontsize=10)
    assert len(_table_rules(page)[0]) == 1
    regions = extract_digital_page_layout(page, 1)["text_regions"]
    assert all(r["bbox"][2] < 257 or r["bbox"][0] > 257 for r in regions)
