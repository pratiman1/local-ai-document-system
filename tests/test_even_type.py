"""Paragraphs below each other have one type size, also when some of them are much longer in the translation."""

import pymupdf

from exporters import layout_math

SENTENCE = "बाग़ के माली शाम को काम पूरा करके धीरे धीरे अपने घर लौट आए। "
HEIGHTS = [(60, 130), (142, 212), (224, 294), (306, 376)]


def _printed(counts):
    doc = pymupdf.open()
    page = doc.new_page(width=420, height=400)
    page.draw_line((40, 380), (380, 380))
    regions = [
        {
            "region_id": f"r{i}", "bbox": [50, top, 370, bottom], "text": "The gardeners went home.", "font_size": 11.0,
            "bold": False, "alignment": "justify", "color_rgb": [0, 0, 0], "paragraphs": [{"first_line_indent_em": 1.0}],
        }
        for i, (top, bottom) in enumerate(HEIGHTS)
    ]  # fmt: skip
    texts = {f"r{i}": (SENTENCE * n).strip() for i, n in enumerate(counts)}
    result = layout_math._reconstruct_pages_on_doc(
        doc, {1: {"page_number": 1, "text_regions": regions, "graphics": []}}, texts, target_lang="hin"
    )
    return result["printed_sizes"], doc[0].get_text(), texts


def test_paragraphs_share_their_space():
    sizes, printed, texts = _printed([3, 7, 3, 3])
    assert max(s for s, _ in sizes) - min(s for s, _ in sizes) < 0.4
    assert min(s for s, _ in sizes) > 9.0
    letters = sum(map(str.isalpha, "".join(texts.values())))
    assert sum(n for _, n in sizes) == letters
    assert abs(sum(map(str.isalpha, printed)) - letters) <= 0.02 * letters


def test_paragraphs_that_fit_stay_where_they_are():
    sizes, _, _ = _printed([3, 3, 3, 3])
    assert len(sizes) == 4 and all(abs(s - 11.0) < 0.05 for s, _ in sizes)
