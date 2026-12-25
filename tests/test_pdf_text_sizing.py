"""Translated text keeps its size when there is room, and never runs into what is below."""

import pymupdf
import pytest

from exporters.layout_math import _bold_font_file, _free_bottom, _render_region_as_html_paragraphs
from exporters.universal_exact_exporter import export_exact_pdf_copy

SOURCE = "Students slowly learn Sanskrit and science. This book is useful for every reader."
LONGER = SOURCE + " " + SOURCE[:40]


def _ink_rows(page, dpi=144):
    pix = page.get_pixmap(colorspace=pymupdf.csGRAY, alpha=False, dpi=dpi)
    rows = [y for y in range(pix.height) if any(pix.pixel(x, y)[0] < 128 for x in range(pix.width))]
    return [y * 72.0 / dpi for y in rows]


def _export(rule_y=None):
    doc = pymupdf.open()
    page = doc.new_page(width=420, height=300)
    page.insert_textbox(pymupdf.Rect(30, 40, 200, 110), SOURCE, fontsize=12)
    if rule_y:
        page.draw_line(pymupdf.Point(30, rule_y), pymupdf.Point(200, rule_y))
    result = export_exact_pdf_copy(
        doc.tobytes(), translate_texts_fn=lambda texts: [LONGER for _ in texts], target_lang="eng"
    )
    data = result.get("bytes") or result.get("pdf_bytes") or result.get("data")
    return pymupdf.open(stream=data, filetype="pdf")[0]


def test_longer_translation_keeps_its_size_when_space_below_is_empty():
    sizes = {
        round(s["size"], 1)
        for b in _export().get_text("dict")["blocks"]
        for line in b["lines"]
        for s in line["spans"]
    }
    assert sizes == {12.0}


@pytest.mark.parametrize("rule_y", [96, 110])
def test_text_does_not_cross_a_rule_below_it(rule_y):
    page = _export(rule_y=rule_y)
    below = [y for y in _ink_rows(page) if y > rule_y + 1.5]
    assert not below


def test_free_bottom_stops_at_a_block_that_overlaps_slightly():
    page = pymupdf.open().new_page(width=400, height=600)
    upper = {"bbox": [30, 40, 200, 72]}
    lower = {"bbox": [30, 70, 200, 100]}
    assert _free_bottom(page, upper, [upper, lower], [], []) == 72


def test_large_heading_is_not_capped_at_24_points():
    heights = []
    for size in (24, 48):
        page = pymupdf.open().new_page(width=600, height=200)
        _render_region_as_html_paragraphs(
            page, (20, 20, 580, 120), "Heading", source_paragraphs=None, font_size=size,
            bold=False, color_rgb=(0, 0, 0), target_lang="eng", alignment="left",
        )
        rows = _ink_rows(page)
        heights.append(rows[-1] - rows[0])
    assert heights[1] > 1.8 * heights[0]


@pytest.mark.skipif(_bold_font_file("hin") is None, reason="Noto fonts are not installed")
def test_a_bold_heading_stays_bold_in_an_indian_script_and_one_bold_word_changes_nothing():
    def ink(font, page_text, second_font=None):
        doc = pymupdf.open()
        page = doc.new_page(width=420, height=200)
        page.insert_text((40, 60), page_text, fontname=font, fontsize=14)
        if second_font:
            page.insert_text((40 + pymupdf.get_text_length(page_text, font, 14), 60), " lamps", fontname=second_font, fontsize=14)
        page.insert_textbox(pymupdf.Rect(40, 100, 380, 160), SOURCE, fontsize=11)
        text = "दीपकों के प्रकार और वाचनालय\n\nयह एक वाक्य है। यह दूसरा वाक्य है।"
        result = export_exact_pdf_copy(
            doc.tobytes(), translated_pages=[{"page_number": 1, "translated_text": text}], target_lang="hin"
        )
        with pymupdf.open(stream=result["bytes"], filetype="pdf") as out:
            pix = out[0].get_pixmap(dpi=144, colorspace=pymupdf.csGRAY, clip=pymupdf.Rect(0, 30, 420, 85))
        return sum(255 - value for value in pix.samples)

    regular = ink("helv", "Kinds of reading rooms and lamps")
    assert ink("hebo", "Kinds of reading rooms and lamps") > 1.15 * regular
    assert ink("helv", "Kinds of reading rooms and", "hebo") < 1.05 * regular


@pytest.mark.parametrize("language, letter", [("hin", "क"), ("ben", "ক"), ("pan", "ਕ"), ("ori", "କ")])
def test_full_stop_after_a_latin_word_is_printed(language, letter):
    def ink(text):
        page = pymupdf.open().new_page(width=300, height=60)
        _render_region_as_html_paragraphs(
            page, (10, 10, 290, 50), text, source_paragraphs=None, font_size=20, bold=False, color_rgb=(0, 0, 0),
            target_lang=language, alignment="left",
        )  # fmt: skip
        assert text in page.get_text()
        return sum(255 - v for v in page.get_pixmap(colorspace=pymupdf.csGRAY).samples)

    sign = ink(f"{letter}।") - ink(letter)
    assert sign > 1000
    assert ink("2014।") - ink("2014") > 0.5 * sign  # may be the sign of another Indian font
    for word in ("PMEST", "[F96]", "p. 1)"):
        assert abs(ink(f"{letter} {word}।") - ink(f"{letter} {word}") - sign) < 0.2 * sign
