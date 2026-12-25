"""Some PDFs name their fonts "F1" and do not mark the bold ones. The drawn letters show which they are."""

import pymupdf
import pytest

from exporters.layout_math import _bold_font_file, _render_region_as_html_paragraphs, _with_bold_label
from ocr.bold_type import mark_bold_spans
from ocr.paragraph_structure import extract_paragraphs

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


def _lines(*parts):
    """One printed line of (text, is bold) parts."""
    spans = [{"text": text, "font": "Bold" if bold else "F1", "size": 11.0, "flags": 0} for text, bold in parts]
    return [{"bbox": (40, 40, 300, 52), "spans": spans}]


@pytest.mark.parametrize("parts, expected", [
    ([("Readers:", True), (" they come early", False)], True),
    ([("Readers", True), (": they come early", False)], True),
    ([("Readers", True), (" they come early: always", False)], False),
    ([("Readers: they come early", True)], False),
    ([("Readers: they come early", False)], False),
])  # fmt: skip
def test_a_bold_label_is_known(parts, expected):
    assert extract_paragraphs(_lines(*parts))[0]["bold_label"] is expected


def test_only_the_label_is_bold():
    for text, label in (("पाठक: वे रोज आते हैं।", "पाठक:"), ("పాఠకులుః వారు రోజూ వస్తారు.", "పాఠకులుః")):
        markup = _with_bold_label(text, "hin", "serif")
        head, tail = markup.split("</span>")[-2:] if "sans-serif" not in markup else (markup, "")
        assert head.endswith(label) and tail == text[len(label) :]
    assert _with_bold_label("वे रोज आते हैं।", "hin", "serif") == "वे रोज आते हैं।"


@pytest.mark.skipif(_bold_font_file("hin") is None, reason="Noto fonts are not installed")
def test_a_bold_label_is_printed_and_the_text_stays():
    def ink(label):
        page = pymupdf.open().new_page(width=300, height=80)
        text = "पाठक: वे रोज आते हैं।"
        _render_region_as_html_paragraphs(
            page, (10, 10, 290, 70), text, source_paragraphs=[{"text": "x", "bold_label": label}], font_size=16,
            bold=False, color_rgb=(0, 0, 0), target_lang="hin", alignment="left",
        )  # fmt: skip
        assert text in page.get_text()
        return sum(255 - v for v in page.get_pixmap(colorspace=pymupdf.csGRAY).samples)

    assert ink(True) > 1.05 * ink(False)


def test_without_a_bold_font_nothing_turns_bold(monkeypatch):
    monkeypatch.setattr("exporters.layout_math._bold_font_file", lambda language: None)

    def picture(bold):
        page = pymupdf.open().new_page(width=300, height=80)
        _render_region_as_html_paragraphs(
            page, (10, 10, 290, 70), "OPAC और पाठक 12", source_paragraphs=None, font_size=16, bold=bold,
            color_rgb=(0, 0, 0), target_lang="hin", alignment="left",
        )  # fmt: skip
        return page.get_pixmap().samples

    assert picture(True) == picture(False)
