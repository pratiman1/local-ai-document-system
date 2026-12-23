"""Urdu is drawn in Nastaliq when the font is installed, and still drawn when it is not."""

import pymupdf
import pytest

import exporters.layout_math as lm

TEXT = "طلبہ آہستہ سیکھتے ہیں"
needs_font = pytest.mark.skipif(
    lm._htmlbox_font("urd")[2] is None, reason="Noto Nastaliq Urdu is not installed"
)


def _ink(page):
    pix = page.get_pixmap(colorspace=pymupdf.csGRAY, alpha=False, dpi=144)
    rows = [y for y in range(pix.height) if any(pix.pixel(x, y)[0] < 128 for x in range(pix.width))]
    assert rows, "nothing was drawn"
    return pix.samples, (rows[-1] - rows[0]) / 2.0


def _paragraph(bold=False):
    page = pymupdf.open().new_page(width=400, height=100)
    assert lm._render_region_as_html_paragraphs(
        page, (0, 10, 400, 90), TEXT, source_paragraphs=None, font_size=18, bold=bold,
        color_rgb=(0, 0, 0), target_lang="urd", alignment="right",
    )
    return _ink(page)


def _single_line():
    page = pymupdf.open().new_page(width=400, height=100)
    lm._draw_line_safe(
        page, TEXT, 20, 40, 18, (0, 0, 0), target_lang="urd",
        line_bbox=(20, 20, 380, 42), alignment="right",
    )
    return _ink(page)


@needs_font
@pytest.mark.parametrize("draw", [_paragraph, _single_line])
def test_urdu_uses_nastaliq_not_the_builtin_naskh(draw, monkeypatch):
    nastaliq, height = draw()
    monkeypatch.setattr(lm, "_htmlbox_font", lambda lang: ("", "sans-serif", None))
    naskh, naskh_height = draw()
    assert nastaliq != naskh
    assert height > naskh_height  # Nastaliq slopes, so a line is taller and was not shrunk


@needs_font
def test_bold_urdu_is_heavier():
    dark = lambda samples: sum(1 for v in samples if v < 128)
    assert dark(_paragraph(bold=True)[0]) > dark(_paragraph()[0])


def test_urdu_is_still_drawn_without_the_font(monkeypatch):
    monkeypatch.setattr(lm, "resolve_script_font_path", lambda lang: None)
    assert lm._htmlbox_font("urd") == ("", "sans-serif", None)
    _paragraph()


@pytest.mark.parametrize("lang", ["hin", "tam", "eng"])
def test_other_languages_keep_their_font_choice(lang):
    assert lm._htmlbox_font(lang) == ("", "sans-serif", None)
