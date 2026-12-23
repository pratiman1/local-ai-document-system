"""Translated text keeps its size when there is room, and never runs into what is below."""

import pymupdf
import pytest

from exporters.layout_math import _free_bottom, _render_region_as_html_paragraphs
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
    assert _free_bottom(page, upper, [upper, lower], []) == 72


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
