"""Outlined text stores each letter shape once, and looks exactly like the version that repeated the curves."""

import re

import numpy as np
import pymupdf
import pytest

from exporters import layout_math, shared_glyphs
from exporters.print_ready import build_print_file

TEXTS = {
    "hin": "इस क्षेत्र का इतिहास <b>व्यापार मार्गों</b> और <u>मैदानों</u> में 1995 (AD) से आकार लेता रहा। ",
    "urd": "اس علاقے کی تاریخ تجارتی راستوں، <b>علم اور میدانوں</b> میں طویل ہجرتوں سے بنتی رہی۔ ",
}


def _stamp(page, rect, lang, turn=0):
    faces, family, archive = layout_math._htmlbox_font(lang)
    css = f"{faces}div{{font-family:{family};font-size:11pt;color:#0a5ab4;text-align:justify}}"
    html = f"{turn} " + (TEXTS[lang] * 3)[TEXTS[lang].index(" ", turn % 12) :]
    direction = "rtl" if lang == "urd" else "ltr"
    assert layout_math._stamp_htmlbox_with_exact_unicode(
        page, rect, f'<div dir="{direction}">{html}</div>', css, re.sub("<.*?>", "", html),
        scale_low=0.3, target_lang=lang, archive=archive,
    )


def _book(lang, pages=8, rotation=0):
    document = pymupdf.open()
    for number in range(pages):
        page = document.new_page(width=420, height=420)
        page.set_rotation(rotation)
        for k in range(3):
            _stamp(page, pymupdf.Rect(40, 20 + 130 * k, 380, 140 + 130 * k), lang, 7 * number + k)
    return document


def _bytes_drawn(document):
    """Size of the drawings alone. The font of the invisible text layer depends on the machine."""
    return sum(
        len(document.xref_stream_raw(xref))
        for xref in range(1, document.xref_length())
        if document.xref_get_key(xref, "Subtype")[1] == "/Form"
    )


def _pixels(page):
    return np.frombuffer(page.get_pixmap(dpi=150).samples, np.uint8).astype(int)


@pytest.mark.parametrize("lang, rotation", [("hin", 0), ("urd", 0), ("hin", 90)])
def test_pages_look_the_same_and_the_file_is_much_smaller(monkeypatch, lang, rotation):
    small = layout_math.finalize_pdf_bytes_compact(_book(lang, rotation=rotation))
    monkeypatch.setattr(layout_math, "place_svg_with_shared_letters", lambda *_a: False)
    large = layout_math.finalize_pdf_bytes_compact(_book(lang, rotation=rotation))
    with pymupdf.open("pdf", small) as new, pymupdf.open("pdf", large) as old:
        assert _bytes_drawn(new) * 3 < _bytes_drawn(old)
        for page, before in zip(new, old, strict=True):
            assert page.get_text() == before.get_text()
            assert (_pixels(before) < 128).any()
            lighter = _pixels(page) - _pixels(before)
            assert lighter.max() < 60, "nothing that was drawn before is missing"
            # The plain way still cuts off what rises out of a text box, as the letters of Nastaliq do.
            assert lang == "urd" or lighter.min() > -60
            assert (lighter <= -60).mean() < 0.01


def test_a_cleaning_save_between_two_pages_does_not_mix_up_letters():
    document = _book("hin", pages=1)
    expected = _pixels(document[0])
    document.new_page()
    document.delete_page(1)
    document.tobytes(garbage=4)
    page = document.new_page(width=420, height=420)
    for k in range(3):
        _stamp(page, pymupdf.Rect(40, 20 + 130 * k, 380, 140 + 130 * k), "hin", k)
    with pymupdf.open("pdf", document.tobytes(garbage=4)) as saved:
        for page in saved:
            assert abs(_pixels(page) - expected).max() < 60


@pytest.mark.parametrize(
    "body",
    [
        '<image href="x"/>',
        '<path d="M0 0A1 1 0 0 1 2 2" fill="#000000"/>',
        '<path d="M0 0L5 5" fill="#000000" opacity=".5"/>',
        '<use href="#missing"/>',
    ],
)
def test_an_unknown_drawing_is_left_to_the_older_way(body):
    document = pymupdf.open()
    page = document.new_page()
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10">{body}</svg>'
    assert shared_glyphs.place_svg_with_shared_letters(page, page.rect, svg) is False
    assert not page.get_xobjects()


def test_text_that_was_shrunk_to_fit_also_shares_its_letters(monkeypatch):
    results = []
    monkeypatch.setattr(
        layout_math, "place_svg_with_shared_letters",
        lambda *args: results.append(shared_glyphs.place_svg_with_shared_letters(*args)) or results[-1],
    )
    small, large = pymupdf.open(), pymupdf.open()
    new, before = small.new_page(width=420, height=420), large.new_page(width=420, height=420)
    _stamp(new, pymupdf.Rect(40, 20, 200, 80), "hin")
    assert results == [True]
    monkeypatch.setattr(layout_math, "place_svg_with_shared_letters", lambda *_a: False)
    _stamp(before, pymupdf.Rect(40, 20, 200, 80), "hin")
    assert abs(_pixels(new) - _pixels(before)).max() < 60


def test_a_clip_that_cuts_something_off_is_left_to_the_older_way():
    page = pymupdf.open().new_page()
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><defs><clipPath id="c"><path d="M0 0H5V10H0Z"/>'
        '</clipPath></defs><g clip-path="url(#c)"><path d="M0 0L5 5L5 0Z" fill="#000000"/></g></svg>'
    )
    assert shared_glyphs.place_svg_with_shared_letters(page, page.rect, svg) is False


def test_numbers_keep_their_zeros():
    assert [shared_glyphs._num(v, d) for v, d in ((150, 0), (-0.2, 0), (1.5, 3), (0, 3), (100, 3))] == [
        "150", "0", "1.5", "0", "100",
    ]


def test_the_print_file_keeps_the_letters_and_turns_their_color_to_ink():
    source = layout_math.finalize_pdf_bytes_compact(_book("hin", pages=2))
    result = build_print_file(source, title="Test", marks=False)
    with pymupdf.open("pdf", result.pdf_bytes) as printed:
        assert (_pixels(printed[0]) < 128).any()
        for xref in range(1, printed.xref_length()):
            if printed.xref_is_stream(xref):
                assert not re.search(rb"[\d.]+ [\d.]+ [\d.]+ rg\b", printed.xref_stream(xref) or b"")


@pytest.mark.parametrize("lang", ["hin", "urd"])
def test_the_text_reads_the_same_without_the_drawn_letters(lang):
    book = layout_math.finalize_pdf_bytes_compact(_book(lang, pages=2))
    readable = shared_glyphs.without_letter_shapes(book)
    with pymupdf.open("pdf", book) as full, pymupdf.open("pdf", readable) as light:
        assert full[0].get_cdrawings() and not light[0].get_cdrawings()
        assert [p.get_text() for p in light] == [p.get_text() for p in full]
        assert all(p.get_text().strip() for p in light)
