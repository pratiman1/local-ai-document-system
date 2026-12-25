"""Print that OCR did not read is found; pictures, rules and specks are not taken for print."""

import random

from PIL import Image, ImageDraw

from ocr.unread_print import unread_share
from services.book_quality_state import mark_ocr_problems
from services.page_defect_map import build_defect_map

LINES = [(100, top, 1000, 30) for top in range(100, 700, 60)]


def _page(boxes=LINES):
    """A page whose lines of print are drawn as rows of small black letters."""
    page = Image.new("L", (1200, 1600), 255)
    draw = ImageDraw.Draw(page)
    for left, top, width, height in boxes:
        for x in range(left, left + width, 24):
            draw.rectangle((x, top, x + 16, top + height), fill=0)
    return page


def test_a_fully_read_page_has_nothing_unread():
    assert unread_share(_page(), LINES) == 0.0


def test_a_skipped_line_is_found():
    share = unread_share(_page(), LINES[:4] + LINES[5:])

    assert 0.07 < share < 0.13


def test_pictures_rules_and_specks_are_not_print():
    page = _page()
    draw = ImageDraw.Draw(page)
    draw.rectangle((200, 900, 1000, 1300), fill=40)
    draw.line((100, 1400, 1100, 1400), fill=0, width=4)
    speckled = random.Random(1)
    for _ in range(4000):
        page.putpixel((speckled.randrange(1200), speckled.randrange(1600)), 0)

    assert unread_share(page, LINES) < 0.01


def test_a_confident_page_with_a_lost_line_is_open():
    pages = [{"page_number": 1, "original_text": "Source.", "translated_text": "Translation."}]
    mark_ocr_problems(pages, [{
        "page_number": 1, "text": "Read.", "source": "ocr", "ocr_confidence": 96.0, "unread_share": 0.23,
    }])

    [row] = build_defect_map(pages)

    assert (row["tag"], row["blocking"]) == ("OCR Lines Missed", True)
    assert "23%" in row["detail"]
