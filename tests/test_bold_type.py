"""Some PDFs name their fonts "F1" and do not mark the bold ones. The drawn letters show which they are."""

import pymupdf
import pytest

from ocr.bold_type import mark_bold_spans

TEXT = "The history of public libraries still holds"


def _blocks_without_flags(page):
    blocks = page.get_text("dict")["blocks"]
    for span in (s for b in blocks for line in b["lines"] for s in line["spans"]):
        span["flags"] &= ~16
    return blocks


@pytest.mark.parametrize("text", [TEXT, "THE BIBLE HELD FIELD"])
@pytest.mark.parametrize("size", [6, 11, 24])
@pytest.mark.parametrize("font, bold", [
    ("helv", False), ("tiro", False), ("tiit", False), ("cour", False), ("hebo", True), ("tibo", True),
])  # fmt: skip
def test_bold_type_is_known_by_its_strokes(monkeypatch, font, bold, size, text):
    monkeypatch.setattr("ocr.bold_type.is_bold_span", lambda span: False)
    page = pymupdf.open().new_page()
    page.insert_text((40, 100), text, fontname=font, fontsize=size)
    blocks = _blocks_without_flags(page)
    mark_bold_spans(page, blocks)
    assert {bool(s["flags"] & 16) for b in blocks for line in b["lines"] for s in line["spans"]} == {bold}


def test_white_letters_on_black_and_mixed_fonts(monkeypatch):
    monkeypatch.setattr("ocr.bold_type.is_bold_span", lambda span: False)
    page = pymupdf.open().new_page()
    page.draw_rect(pymupdf.Rect(0, 0, 600, 120), fill=(0, 0, 0))
    page.insert_text((40, 100), TEXT, fontname="hebo", color=(1, 1, 1))
    page.insert_text((40, 200), TEXT, fontname="helv")
    blocks = _blocks_without_flags(page)
    mark_bold_spans(page, blocks)
    assert [bool(b["lines"][0]["spans"][0]["flags"] & 16) for b in blocks] == [True, False]
