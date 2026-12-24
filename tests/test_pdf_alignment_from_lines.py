"""PDF alignment comes from the line edges, not from where a block sits on the page."""

import pymupdf
import pytest

from exporters.layout_math import _render_region_as_html_paragraphs
from ocr.hybrid_page_router import HybridPageRouter, _align_single_lines_with_peers

TEXT = (
    "Students slowly learn Sanskrit and science and many other useful subjects. "
    "Every reader in the town library will find something worth keeping here, "
    "whether it is a short poem, a long history or a plain recipe."
)


def _alignments(text, x0, x1, align):
    doc = pymupdf.open()
    page = doc.new_page(width=420, height=600)
    page.insert_textbox(pymupdf.Rect(x0, 80, x1, 580), text, fontsize=12, align=align)
    regions = HybridPageRouter().route_pdf(doc.tobytes())["pages"][0]["text_regions"]
    return [r["alignment"] for r in regions]


@pytest.mark.parametrize("x0,x1", [(30, 390), (30, 200), (220, 390)])
def test_left_aligned_columns_stay_left(x0, x1):
    assert _alignments(TEXT, x0, x1, pymupdf.TEXT_ALIGN_LEFT) == ["left"]


@pytest.mark.parametrize("x0,x1", [(30, 390), (30, 200), (220, 390)])
def test_justified_columns_stay_justified(x0, x1):
    assert _alignments(TEXT, x0, x1, pymupdf.TEXT_ALIGN_JUSTIFY) == ["justify"]


@pytest.mark.parametrize("x0,x1", [(30, 390), (30, 200), (220, 390)])
@pytest.mark.parametrize(
    "align,name", [(pymupdf.TEXT_ALIGN_CENTER, "center"), (pymupdf.TEXT_ALIGN_RIGHT, "right")]
)
def test_centred_and_right_aligned_columns(x0, x1, align, name):
    assert set(_alignments(TEXT, x0, x1, align)) == {name}


@pytest.mark.parametrize("alignment,side", [("right", "right"), ("left", "right"), ("center", "center")])
def test_urdu_paragraph_lands_on_the_reading_side(alignment, side):
    """Right-to-left text must sit on the right even when the source block was left-aligned."""
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=100)
    assert _render_region_as_html_paragraphs(
        page, (0, 10, 400, 90), "طلبہ آہستہ سیکھتے ہیں", source_paragraphs=None, font_size=14,
        bold=False, color_rgb=(0, 0, 0), target_lang="urd", alignment=alignment,
    )
    # Glyphs are drawn as vector shapes, so measure the ink rather than the text layer.
    pix = page.get_pixmap(colorspace=pymupdf.csGRAY, alpha=False)
    inked = [x for x in range(pix.width) if any(pix.pixel(x, y)[0] < 128 for y in range(pix.height))]
    assert inked, "nothing was drawn"
    left_gap, right_gap = inked[0], pix.width - 1 - inked[-1]
    if side == "right":
        assert right_gap < 20 < left_gap
    else:
        assert abs(left_gap - right_gap) < 20


def test_first_line_of_a_paragraph_that_goes_on_overleaf_and_a_wide_title():
    regions = [
        {"bbox": [240, 80, 264, 100], "font_size": 20.0, "text": "7", "line_count": 1, "alignment": "center"},
        {"bbox": [36, 130, 468, 150], "font_size": 20.0, "text": "A title of full width", "line_count": 1, "alignment": "left"},
        {"bbox": [36, 200, 468, 300], "font_size": 11.0, "text": TEXT, "line_count": 6, "alignment": "justify"},
        {"bbox": [54, 602, 468, 613], "font_size": 11.0, "text": "The headings of", "line_count": 1, "alignment": "left"},
    ]
    _align_single_lines_with_peers(regions)
    assert [r["alignment"] for r in regions] == ["center", "center", "justify", "justify"]
