"""Drawing a page reads and lists only what is new on it, and the page looks as before."""

from __future__ import annotations

import pymupdf
import pytest

from exporters import shared_glyphs
from exporters.layout_math import _DrawingBoxes, finalize_pdf_bytes_compact


def _letters(text: str = "Lamps and books") -> str:
    with pymupdf.open() as doc:
        page = doc.new_page(width=200, height=40)
        page.insert_text((5, 25), text, fontsize=14)
        return page.get_svg_image(text_as_path=True)


def _page(doc, *, rotation=0, cropped=False):
    page = doc.new_page()
    page.draw_rect(pymupdf.Rect(50, 50, 400, 120))
    page.insert_text((60, 300), "Source text", fontsize=11)
    if cropped:
        page.set_cropbox(pymupdf.Rect(20, 30, 560, 800))
    page.set_rotation(rotation)
    return page


def _boxes_on(page):
    return sorted(tuple(d["rect"]) for d in page.get_cdrawings())


def _same_boxes(found, expected):
    numbers = [[v for box in sorted(boxes) for v in box] for boxes in (found, expected)]
    return numbers[0] == pytest.approx(numbers[1], abs=0.001)


def test_boxes_are_those_of_a_full_scan_after_each_addition():
    with pymupdf.open() as doc:
        page = _page(doc)
        boxes = _DrawingBoxes(page)
        assert sorted(boxes.now()) == _boxes_on(page)
        for i in range(3):
            assert shared_glyphs.place_svg_with_shared_letters(page, pymupdf.Rect(60, 200 + 50 * i, 260, 240 + 50 * i), _letters())
            page.insert_text((60, 500 + 20 * i), "text", render_mode=3)
            page.draw_line((50, 600 + i), (300, 600 + i))
            contents = page.get_contents()
            assert _same_boxes(boxes.now(), _boxes_on(page))
            assert page.get_contents() == contents, "the page keeps all its content"
        assert len(boxes.now()) > 30


def test_a_page_that_was_written_anew_is_read_in_full():
    with pymupdf.open() as doc:
        page = _page(doc)
        boxes = _DrawingBoxes(page)
        boxes.now()
        page.draw_line((50, 600), (300, 600))
        boxes.now()
        page.clean_contents()
        page.draw_line((50, 700), (300, 700))
        assert _same_boxes(boxes.now(), _boxes_on(page))


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
@pytest.mark.parametrize("cropped", [False, True])
@pytest.mark.parametrize("rect", [(60, 200, 260, 240), (60, 200, 360, 230), (100, 300, 180, 500)])
def test_letters_stand_where_show_pdf_page_puts_them(monkeypatch, rotation, cropped, rect):
    looks = []
    for own in (True, False):
        with pymupdf.open() as doc:
            page = _page(doc, rotation=rotation, cropped=cropped)
            if not own:
                monkeypatch.setattr(shared_glyphs, "_place_form", lambda *_args: False)
            assert shared_glyphs.place_svg_with_shared_letters(page, pymupdf.Rect(*rect), _letters())
            looks.append((_boxes_on(page), page.get_text()))
    (own_boxes, own_text), (boxes, text) = looks
    assert own_text == text and len(own_boxes) == len(boxes) > 10
    for mine, theirs in zip(own_boxes, boxes):
        assert mine == pytest.approx(theirs, abs=0.02)


def test_a_page_without_resources_still_gets_its_letters():
    with pymupdf.open() as doc:
        page = doc.new_page()
        doc.xref_set_key(page.xref, "Resources", "null")
        assert shared_glyphs.place_svg_with_shared_letters(page, pymupdf.Rect(60, 200, 260, 240), _letters())
        assert len(_boxes_on(page)) > 10


def test_pages_cleaned_before_need_no_second_cleaning():
    with pymupdf.open() as doc:
        for _ in range(3):
            shared_glyphs.place_svg_with_shared_letters(_page(doc), pymupdf.Rect(60, 200, 260, 240), _letters())
        cleaned = doc.tobytes(garbage=1, clean=True)
        whole = finalize_pdf_bytes_compact(doc)
    with pymupdf.open(stream=cleaned, filetype="pdf") as doc:
        merged = finalize_pdf_bytes_compact(doc, clean=False)
    assert len(merged) <= 1.05 * len(whole)
    with pymupdf.open(stream=merged, filetype="pdf") as a, pymupdf.open(stream=whole, filetype="pdf") as b:
        assert [p.get_text() for p in a] == [p.get_text() for p in b]
        assert [len(_boxes_on(p)) for p in a] == [len(_boxes_on(p)) for p in b]


def test_letters_that_rise_out_of_their_box_are_drawn_in_full():
    def ink_above(page, top):
        strip = page.get_pixmap(clip=pymupdf.Rect(50, top - 30, 300, top), colorspace=pymupdf.csGRAY)
        return sum(value < 128 for value in strip.samples)

    with pymupdf.open() as scratch, pymupdf.open() as doc:
        # As a line of Nastaliq, whose letters are higher than the line.
        page = scratch.new_page(width=200, height=40)
        page.insert_htmlbox(page.rect, "<p style='font-size:20px;line-height:0.3;margin:0'>Äpfel</p>")
        target = doc.new_page()
        assert shared_glyphs.place_svg_with_shared_letters(
            target, pymupdf.Rect(60, 200, 260, 240), page.get_svg_image(text_as_path=True)
        )
        assert ink_above(target, 199) > 20
        assert ink_above(target, 160) == 0
