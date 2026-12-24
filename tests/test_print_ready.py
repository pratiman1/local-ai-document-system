"""The print file: inks, boxes, crop marks, fonts and identification."""

import io
import re

import numpy as np
import pymupdf
import pytest
from PIL import Image

from exporters.print_ready import PDF_X1A, PDF_X4, build_print_file

BLEED = 3 * 72 / 25.4


def _picture(pixels: np.ndarray, kind: str = "PNG") -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, kind)
    return buffer.getvalue()


@pytest.fixture(scope="module")
def book() -> bytes:
    doc = pymupdf.open()
    color = np.zeros((700, 500, 3), np.uint8)
    color[..., 0], color[..., 2] = 220, 60
    cover = doc.new_page(width=420, height=595)
    cover.insert_image(cover.rect, stream=_picture(color, "JPEG"), keep_proportion=False)
    page = doc.new_page(width=420, height=595)
    page.insert_text((60, 80), "Dark text", color=(0.07, 0.09, 0.15))
    page.insert_text((60, 110), "Blue heading", color=(0, 0, 0.7))
    page.draw_rect((60, 130, 120, 160), fill=(0.5, 0.5, 0.5), color=None)
    gray = np.repeat(np.full((300, 300, 1), 120, np.uint8), 3, axis=2)
    page.insert_image((60, 200, 160, 300), stream=_picture(gray))
    see_through = np.dstack([color[:200, :200], np.full((200, 200), 120, np.uint8)])
    page.insert_image((200, 200, 300, 300), stream=_picture(see_through))
    page.insert_link({"kind": pymupdf.LINK_URI, "from": pymupdf.Rect(60, 60, 200, 90), "uri": "https://example.org"})
    return doc.tobytes()


@pytest.fixture(scope="module")
def printed(book):
    return build_print_file(book, title="A & B")


def _all_content(doc: pymupdf.Document, number: int) -> bytes:
    return b"\n".join(doc.xref_stream(x) for x in doc[number].get_contents())


def test_only_print_colors_are_left(printed):
    assert printed.problems == []
    with pymupdf.open(stream=printed.pdf_bytes) as doc:
        assert not re.search(rb"\s(rg|RG)\s", _all_content(doc, 1))
        spaces = {image[5] for page in doc for image in page.get_images(full=True)}
        assert spaces <= {"DeviceCMYK", "DeviceGray"}
        assert "DeviceGray" in {image[5] for image in doc[1].get_images(full=True)}


def test_dark_text_uses_black_ink_only(printed):
    with pymupdf.open(stream=printed.pdf_bytes) as proof:
        # With a printing condition, MuPDF shows the inks of another device.
        proof.xref_set_key(proof.pdf_catalog(), "OutputIntents", "null")
        separations = proof.tobytes()
    with pymupdf.open(stream=separations) as doc:
        dark = doc[1].search_for("Dark text")[0]
        inks = doc[1].get_pixmap(clip=dark, colorspace=pymupdf.csCMYK, dpi=200)
        pixels = np.frombuffer(inks.samples, np.uint8).reshape(-1, 4)
        assert pixels[:, :3].max() <= 2
        assert pixels[:, 3].max() > 200


def test_a_color_picture_keeps_its_look(book, printed):
    with pymupdf.open(stream=book) as before, pymupdf.open(stream=printed.pdf_bytes) as after:
        old = np.array(before[0].get_pixmap().pixel(200, 300))
        edge = after[0].trimbox.x0 - after[0].mediabox.x0
        new = np.array(after[0].get_pixmap().pixel(int(edge + 200), int(edge + 300)))
        assert np.abs(old - new).max() < 60


def test_boxes_bleed_and_crop_marks(printed):
    assert printed.trim_mm == (148.2, 209.9)
    with pymupdf.open(stream=printed.pdf_bytes) as doc:
        page = doc[0]
        assert page.trimbox.width == pytest.approx(420) and page.trimbox.height == pytest.approx(595)
        assert page.bleedbox.width == pytest.approx(420 + 2 * BLEED, abs=0.01)
        assert page.mediabox.width > page.bleedbox.width
        picture = page.get_pixmap(dpi=72, colorspace=pymupdf.csGRAY)
        # The picture runs on into the bleed, and beyond it there is only white paper.
        assert picture.pixel(int(page.trimbox.x0 - page.mediabox.x0 - 4), 300)[0] < 200
        assert picture.pixel(2, 300)[0] == 255
        assert not page.get_links()
        assert b"1 1 1 1 K" in _all_content(doc, 1)
    assert any("1 print up to the edge" in note for note in printed.notes)


def test_no_bleed_is_made_up_for_a_page_with_white_edges(printed):
    assert not any("2" in note.split("print up")[0] for note in printed.notes if "print up" in note)


def test_fonts_are_embedded(printed):
    with pymupdf.open(stream=printed.pdf_bytes) as doc:
        assert all(font[1] != "n/a" for font in doc[1].get_fonts(full=True))
        assert "Dark text" in doc[1].get_text()


def test_identification(printed):
    assert printed.pdf_bytes.startswith(b"%PDF-1.6")
    with pymupdf.open(stream=printed.pdf_bytes) as doc:
        assert PDF_X4 in doc.get_xml_metadata()
        assert "A &amp; B" in doc.get_xml_metadata()
        assert "GTS_PDFX" in doc.xref_get_key(doc.pdf_catalog(), "OutputIntents")[1]
        info = int(doc.xref_get_key(-1, "Info")[1].split()[0])
        assert doc.xref_get_key(info, "Trapped")[1] == "/False"


def test_the_older_standard_reports_transparency(book):
    made = build_print_file(book, title="Book", standard=PDF_X1A, paper="coated")
    assert any("transparency" in p and "2" in p for p in made.problems)
    opaque = build_print_file(book, title="Book", standard=PDF_X1A, leave_out=(2,))
    assert opaque.problems == [] and opaque.page_count == 1
    assert opaque.pdf_bytes.startswith(b"%PDF-1.4")


def test_coarse_pictures_and_text_at_the_edge_are_reported():
    doc = pymupdf.open()
    page = doc.new_page(width=420, height=595)
    page.insert_text((4, 300), "Edge")
    page.insert_image((100, 100, 300, 300), stream=_picture(np.full((100, 100, 3), 90, np.uint8)))
    notes = " ".join(build_print_file(doc.tobytes(), title="Book").notes)
    assert "dots per inch" in notes and "5 mm from the cut" in notes


def test_turned_pages_and_gradients():
    doc = pymupdf.open()
    page = doc.new_page(width=420, height=595)
    page.insert_text((100, 100), "Turned", color=(1, 0, 0))
    page.set_rotation(90)
    made = build_print_file(doc.tobytes(), title="Book")
    assert made.trim_mm == (209.9, 148.2) and made.problems == []


def test_pages_of_another_size_are_scaled_to_the_size_of_the_book():
    doc = pymupdf.open()
    for width, height in ((612, 792), (504, 648), (504, 648), (504, 648), (900, 648)):
        page = doc.new_page(width=width, height=height)
        page.draw_rect(pymupdf.Rect(width / 2 - 50, height / 2 - 50, width / 2 + 50, height / 2 + 50), fill=(0, 0, 0))
        page.insert_text((width / 4, height / 4), "Word")
    doc[0].set_cropbox(pymupdf.Rect(6, 6, 606, 786))
    doc.xref_set_key(doc[0].xref, "TrimBox", "[6 6 606 786]")  # as large as the page: no bleed is set up
    made = build_print_file(doc.tobytes(), title="Book", marks=False)
    notes = " ".join(made.notes)
    assert "Page(s) 1 had another size" in notes and "178 x 229 mm" in notes and not made.problems
    with pymupdf.open(stream=made.pdf_bytes) as out:
        trims = [tuple(float(v) for v in out.xref_get_key(p.xref, "TrimBox")[1].strip("[]").split()) for p in out]
        assert trims[0] == trims[1] == (0, 0, 504, 648) and trims[4][2] == 900
        black = out[0].get_pixmap(colorspace=pymupdf.csGRAY)
        rows = [y for y in range(black.height) if black.pixel(black.width // 2, y)[0] < 50]
        assert abs((rows[0] + rows[-1]) / 2 - black.height / 2) < 2 and abs(len(rows) - 84) <= 2
        assert "Word" in out[0].get_text()
