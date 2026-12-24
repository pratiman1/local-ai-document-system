"""Title pages often hold no text: their letters are shapes, or their title stands in several lines of large type."""

import sys
from pathlib import Path

import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from exporters.universal_exact_exporter import _share_page_text, export_exact_pdf_copy

BODY = "The keeper of the lamps walked slowly along the shelves every evening and closed the doors."
BODY_HI = "दीपकों का रखवाला हर शाम अलमारियों के साथ धीरे धीरे चलता था और दरवाजे बंद करता था।"


def _book_with_drawn_title() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    for top, half in ((335, 75), (363, 40), (398, 85)):
        shape = page.new_shape()
        x = 306 - half
        while x < 306 + half - 9:
            shape.draw_polyline([(x, top + 18), (x + 4, top), (x + 8, top + 18), (x, top + 18)])
            x += 11
        shape.finish(fill=(0, 0, 0), color=None)
        shape.commit()
    doc.new_page(width=612, height=792).insert_textbox(pymupdf.Rect(60, 90, 500, 200), BODY, fontsize=11)
    return doc.tobytes()


def test_title_drawn_as_shapes_is_replaced_in_its_place_and_size():
    title = "दीपकों का रखवाला और पुरानी मीनार"
    pages = [{"page_number": 1, "translated_text": title}, {"page_number": 2, "translated_text": BODY_HI}]
    result = export_exact_pdf_copy(_book_with_drawn_title(), translated_pages=pages, target_lang="hin")
    with pymupdf.open(stream=result["bytes"], filetype="pdf") as doc:
        image = doc[0].get_pixmap(dpi=72, colorspace=pymupdf.csGRAY)
        rows = [y for y in range(image.height) if min(image.samples_mv[y * image.stride : (y + 1) * image.stride]) < 128]
        dark = [x for y in rows for x in range(image.width) if image.samples_mv[y * image.stride + x] < 128]
    assert 325 <= min(rows) and max(rows) <= 430
    assert abs((min(dark) + max(dark)) / 2 - 306) < 12 and max(dark) - min(dark) > 150


def test_drawn_title_beside_printed_text_is_reported():
    doc = pymupdf.open(stream=_book_with_drawn_title(), filetype="pdf")
    doc[0].insert_text((280, 500), "Volume One", fontsize=15)
    pages = [{"page_number": 1, "translated_text": "खंड एक"}, {"page_number": 2, "translated_text": BODY_HI}]
    result = export_exact_pdf_copy(doc.tobytes(), translated_pages=pages, target_lang="hin")
    assert "Page(s) 1 have words that are drawn as shapes" in str(result)


def test_header_above_the_chapter_number_is_not_taken_for_the_title():
    layout = {"page_number": 9, "text_regions": [
        {"region_id": "n", "text": "6", "bbox": [246, 132, 258, 154], "font_size": 22.0},
        {"region_id": "t", "text": "The Kinds of Lamps", "bbox": [85, 178, 419, 198], "font_size": 20.0},
        *({"region_id": f"b{i}", "text": f"{BODY} {BODY}", "bbox": [36, 247 + 60 * i, 468, 300 + 60 * i], "font_size": 11.0}
          for i in range(3)),
    ]}  # fmt: skip
    text = "\n\n".join(["दीपक प्रकार", "171", "6", "दीपकों के प्रकार", *[f"{BODY_HI} {BODY_HI}"] * 3])
    shares = _share_page_text(text, layout, {}, {}, {})
    assert shares["t"] == "दीपकों के प्रकार" and shares["b0"] == f"{BODY_HI} {BODY_HI}"


def test_dots_at_a_page_break_are_no_cut_off_text():
    doc = pymupdf.open()
    source = f"{BODY} The door was left"
    doc.new_page(width=612, height=792).insert_textbox(pymupdf.Rect(60, 90, 500, 200), source, fontsize=11)
    pages = [{"page_number": 1, "original_text": source, "translated_text": f"{BODY_HI} दरवाजा खुला ..."}]
    result = export_exact_pdf_copy(doc.tobytes(), translated_pages=pages, target_lang="hin")
    assert "cut off" not in str(result)
