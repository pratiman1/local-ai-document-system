"""
ocr/unread_print.py
-------------------
Finds print on a page image that OCR did not read. Tesseract can leave out whole lines of a blurred scan and
still report high confidence, which covers only the words it did read.

The read words are taken off the image. What is left and has the height of a line of text counts as unread.
Pictures (too tall) and rules (too flat) do not count.

100% pure-Python: zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import statistics
from typing import Sequence, Tuple

from PIL import Image, ImageDraw, ImageFilter

Box = Tuple[int, int, int, int]  # left, top, width, height

_INK_BELOW = 160
# A page is looked at in upright strips, so that a slight tilt or a second column does not blur the lines.
_STRIPS = 8
# A row of a strip with less ink than this share is empty.
_EMPTY_ROW = 0.02


def _line_ink(mask: Image.Image, line_height: float) -> float:
    """Ink (in pixels) of the rows that stand together like a line of text."""
    found = 0.0
    width = max(1, mask.width // _STRIPS)
    for left in range(0, mask.width, width):
        strip = mask.crop((left, 0, min(mask.width, left + width), mask.height))
        rows = strip.resize((1, strip.height), Image.BOX).tobytes()
        start = None
        for y in range(len(rows) + 1):
            if y < len(rows) and rows[y] > 255 * _EMPTY_ROW:
                start = y if start is None else start
                continue
            if start is not None and 0.5 * line_height <= y - start <= 2.5 * line_height:
                found += sum(rows[start:y]) * strip.width / 255
            start = None
    return found


def unread_share(image: Image.Image, boxes: Sequence[Box]) -> float:
    """Share (0 to 1) of the printed text on `image` that no box of a read word covers."""
    if not boxes:
        return 0.0
    # The median filter removes specks, which would otherwise count as print.
    gray = image.convert("L").filter(ImageFilter.MedianFilter(3))
    mask = gray.point(lambda value: 255 if value < _INK_BELOW else 0)
    all_ink = mask.histogram()[255]
    line_height = statistics.median(height for _, _, _, height in boxes)
    pad = max(2, int(0.3 * line_height))
    draw = ImageDraw.Draw(mask)
    for left, top, width, height in boxes:
        draw.rectangle((left - pad, top - pad, left + width + pad, top + height + pad), fill=0)
    read = all_ink - mask.histogram()[255]
    unread = _line_ink(mask, line_height)
    return unread / max(1.0, read + unread)
