"""Tables with numbered rows of wrapped text, and tables printed sideways on a page. All text is made up."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List

import pymupdf
import pytest

from exporters.universal_exact_exporter import export_exact_pdf_copy
from extractors.table_cells import TABLE_ROW
from ocr.hybrid_page_router import extract_digital_page_layout
from ocr.page_paragraphs import page_text_in_paragraphs

COLUMNS = (60, 100, 230, 280)
HEADING = ["", "Maker", "Year", "What was done"]
TIMELINE = [
    ["1.", "Asha Verma", "1801", ["Built a water wheel", "beside the old river", "and ran it all year."]],
    ["2.", "Bimal Kumar", "1807", ["Drew the first map", "of the eastern hills."]],
    ["3.", ["Charu Sen and", "her students"], "1815", ["Counted every well", "in the district and", "wrote down its depth."]],
    ["4.", "Dev Anand Rao", "1822", ["Planted a long row", "of shade trees."]],
    ["5.", "Esha Nair", "1830", ["Opened a school for", "the children of the", "weavers in the town."]],
]
SIDEWAYS = [
    ["Tool", "Use", "Place"],
    ["Hammer", "Drives the nails", "Workshop shelf"],
    ["Sickle", "Cuts the grass", "Barn wall"],
    ["Spindle", "Twists the thread", "Front room"],
    ["Ladle", "Stirs the pot", "Kitchen"],
]


def _lines(cell: Any) -> List[str]:
    return cell if isinstance(cell, list) else [cell]


def _flat(cell: Any) -> str:
    return " ".join(_lines(cell))


def _timeline(path) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=460, height=640)
    page.insert_text((60, 50), "contd.....", fontsize=9)
    y = 80
    for row in [HEADING, *TIMELINE]:
        for x, cell in zip(COLUMNS, row):
            for i, line in enumerate(_lines(cell)):
                if line:
                    page.insert_text((x, y + i * 11), line, fontsize=9)
        y += 11 * max(len(_lines(cell)) for cell in row) + 1
    doc.save(path)


def _sideways(path, rotate: int = 90, page_rotation: int = 0) -> None:
    """A table that reads from the bottom of the page to its top, under an upright running header."""
    doc = pymupdf.open()
    page = doc.new_page(width=420, height=600)
    page.insert_text((60, 40), "Household tools", fontsize=10)
    for r, row in enumerate(SIDEWAYS):
        for start, cell in zip((0, 120, 280), row):
            x = 90 + r * 30 if rotate == 90 else 210 - r * 30
            page.insert_text((x, 520 - start) if rotate == 90 else (x, 80 + start), cell, fontsize=9, rotate=rotate)
    for x in (100, 250):
        page.draw_line((x, 70), (x, 540))
    page.set_rotation(page_rotation)
    doc.save(path)


def _rows(path) -> List[List[str]]:
    with pymupdf.open(path) as doc:
        regions = extract_digital_page_layout(doc[0], 1)["text_regions"]
    rows: Dict[int, List[str]] = {}
    for region in regions:
        if TABLE_ROW in region:
            rows.setdefault(region[TABLE_ROW], []).append(" ".join(region["text"].split()))
    return [rows[number] for number in sorted(rows)]


def _translated(text: str) -> str:
    """A made up Hindi word for every word, so each cell can be told apart afterwards."""
    consonants = "कखगचजटडतदनपबमयरलवसह"

    def word(source: str) -> str:
        if not any(map(str.isalpha, source)):
            return source
        seed = sum((i + 1) * ord(c) for i, c in enumerate(source))
        return consonants[seed % len(consonants)] + consonants[(seed // 7) % len(consonants)] + "ा"

    return "\n".join(" ".join(w if w == "|" else word(w) for w in line.split()) for line in text.split("\n"))


def _export(path, tmp_path) -> Dict[str, Any]:
    with pymupdf.open(path) as doc:
        source = page_text_in_paragraphs(doc[0], doc[0].get_text())
    result = export_exact_pdf_copy(
        path.read_bytes(),
        translated_pages=[{"page_number": 1, "original_text": source, "translated_text": _translated(source)}],
        target_lang="hin",
    )
    out = tmp_path / "out.pdf"
    out.write_bytes(result["bytes"])
    return {**result, "path": out}


def _english(path) -> List[str]:
    with pymupdf.open(path) as doc:
        return [w[4] for w in doc[0].get_text("words") if sum(c.isascii() and c.isalpha() for c in w[4]) > 1]


@pytest.fixture(autouse=True)
def desktop_mode(monkeypatch, tmp_path):
    monkeypatch.setenv("APP_EXECUTION_MODE", "desktop")
    monkeypatch.chdir(tmp_path)


def test_numbered_rows_with_wrapped_cells_are_table_rows(tmp_path):
    path = tmp_path / "timeline.pdf"
    _timeline(path)
    assert _rows(path) == [HEADING[1:], *([_flat(cell) for cell in row] for row in TIMELINE)]


def test_page_text_of_numbered_rows_has_the_signs_between_cells(tmp_path):
    path = tmp_path / "timeline.pdf"
    _timeline(path)
    with pymupdf.open(path) as doc:
        text = page_text_in_paragraphs(doc[0], doc[0].get_text())
    assert "1. | Asha Verma | 1801 | Built a water wheel beside the old river and ran it all year." in text
    assert "3. | Charu Sen and her students | 1815 |" in text


def test_numbered_table_is_exported_without_signs_english_or_overlap(tmp_path):
    path = tmp_path / "timeline.pdf"
    _timeline(path)
    result = _export(path, tmp_path)
    assert result["table_mismatch_pages"] == []
    assert _english(result["path"]) == []
    with pymupdf.open(result["path"]) as doc:
        assert "|" not in doc[0].get_text()
        # Between the columns nothing is printed: no cell reaches into its neighbour.
        for left, right in ((90, 98), (220, 228), (270, 278)):
            gutter = doc[0].get_pixmap(clip=pymupdf.Rect(left, 75, right, 300), dpi=100)
            assert set(gutter.samples) == {255}, (left, right)


def test_number_and_name_in_one_line_still_begin_a_row(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page(width=460, height=640)
    y = 80
    for number, name, year, what in TIMELINE:
        first, *rest = _lines(name)
        page.insert_text((60, y), f"{number} {first}", fontsize=9)
        page.insert_text((230, y), year, fontsize=9)
        for i, line in enumerate(rest):
            page.insert_text((76, y + (i + 1) * 11), line, fontsize=9)
        for i, line in enumerate(what):
            page.insert_text((280, y + i * 11), line, fontsize=9)
        y += 11 * max(len(_lines(name)), len(what)) + 1
    path = tmp_path / "fused.pdf"
    doc.save(path)
    assert _rows(path) == [[f"{number} {_flat(name)}", year, _flat(what)] for number, name, year, what in TIMELINE]


def test_line_that_runs_over_two_columns_leaves_no_english(tmp_path):
    path = tmp_path / "timeline.pdf"
    _timeline(path)
    with pymupdf.open(path) as doc:
        # The text of the last row runs on from the column of the makers, as badly set books have it.
        doc[0].insert_text((100, 250), "and also the dyers of cloth who live close to the market", fontsize=9)
        data = doc.tobytes()
    path.write_bytes(data)
    result = _export(path, tmp_path)
    assert result["table_mismatch_pages"] == []
    assert _english(result["path"]) == []


@pytest.mark.parametrize("rotate, page_rotation", [(90, 0), (270, 0), (90, 180)])
def test_sideways_table_keeps_its_rows_and_direction(tmp_path, rotate, page_rotation):
    path = tmp_path / "sideways.pdf"
    _sideways(path, rotate, page_rotation)
    assert _rows(path) == SIDEWAYS

    result = _export(path, tmp_path)
    assert result["table_mismatch_pages"] == []
    assert _english(result["path"]) == []
    with pymupdf.open(path) as doc:
        expected = Counter(
            tuple(round(v) for v in line["dir"]) for b in doc[0].get_text("dict")["blocks"] for line in b["lines"]
        )
    with pymupdf.open(result["path"]) as doc:
        page = doc[0]
        assert "|" not in page.get_text()
        lines = [ln for b in page.get_text("dict")["blocks"] if b["type"] == 0 for ln in b["lines"]]
        hindi = [ln for ln in lines if any("ऀ" <= c <= "ॿ" for s in ln["spans"] for c in s["text"])]
        sideways = next(direction for direction in expected if direction[0] == 0)
        turned = [ln for ln in hindi if tuple(round(v) for v in ln["dir"]) == sideways]
        assert len(turned) >= len(SIDEWAYS) * 3
        # Every cell stays in the column of its row: the rows stand side by side across the page.
        assert all(79 <= ln["bbox"][0] and ln["bbox"][2] <= 241 for ln in turned)


# Number and name, year, what was done, second line of the name. The name of the fourth row runs so close to its year
# that both are read as one cell, so that the rows of one year cannot be told apart by their numbers of cells.
RUNNING_ON = [
    ["1. Asha Verma and", "1801", ["Built a water wheel", "beside the old river."], "her whole family of nine"],
    ["2. Bimal Kumar and", "1807", ["Drew the first map", "of the eastern hills."], "Chandra Lal of the hills"],
    ["3. Dev Anand Rao", "1815", ["Counted every well", "in the district."], ""],
    ["4. Esha Nair with Gopal Iyer 1822", "", ["Planted a long row", "of shade trees."], ""],
    ["5. Farid Khan", "1822", ["Opened a school for", "the weavers in town."], ""],
    ["6. Hema Joshi and", "1822", ["Dug a pond near", "the market road."], "many other people"],
]


def _saved_row_by_row(row: List[Any]) -> str:
    """The text of one row as older releases read it: the second line of a name is a paragraph below its row."""
    name, year, what, rest = row
    if not year:
        name, year = name.rsplit(" ", 1)
    line = " | ".join((name, year, " ".join(what)))
    return "\n".join(filter(None, (line, rest)))


def test_text_saved_with_name_lines_below_their_rows_stays_in_the_table(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page(width=460, height=640)
    y = 80
    for name, year, what, rest in RUNNING_ON:
        page.insert_text((60, y), name, fontsize=9)
        page.insert_text((76, y + 11), rest, fontsize=9)
        page.insert_text((230, y), year, fontsize=9)
        for i, line in enumerate(what):
            page.insert_text((280, y + i * 11), line, fontsize=9)
        y += 24
    path = tmp_path / "running_on.pdf"
    doc.save(path)
    assert [len(row) for row in _rows(path)] == [3, 3, 3, 2, 3, 3]

    source = "\n\n".join(map(_saved_row_by_row, RUNNING_ON))
    result = export_exact_pdf_copy(
        path.read_bytes(),
        translated_pages=[{"page_number": 1, "original_text": source, "translated_text": _translated(source)}],
        target_lang="hin",
    )
    assert result["very_small_type_pages"] == []
    with pymupdf.open(stream=result["bytes"], filetype="pdf") as out:
        page = out[0]
        assert "|" not in page.get_text()
        for at, (name, year, what, rest) in enumerate(RUNNING_ON):
            row = pymupdf.Rect(0, 80 + at * 24 - 10, 460, 80 + at * 24 + 22)
            left = page.get_text(clip=pymupdf.Rect(row.x0, row.y0, 228, row.y1))
            right = page.get_text(clip=pymupdf.Rect(278, row.y0, row.x1, row.y1))
            for word in _translated(f"{name} {rest}").split():
                assert word in left + page.get_text(clip=pymupdf.Rect(228, row.y0, 278, row.y1)), (at, word)
            for word in _translated(" ".join(what)).split():
                assert word in right, (at, word)
