"""
ocr/bold_type.py
----------------
Finds bold type in PDFs whose fonts do not say that they are bold, by the thickness of the drawn letters.
"""

from __future__ import annotations

from statistics import median
from typing import Any, Dict, List, Sequence

import pymupdf

_STRAIGHT = frozenset("lIiHhdbkLTFEPDB1nrmpu")  # letters with an upright stroke at a quarter of their height
_BOLD_STROKE = 0.115  # of the type size; small letters have 0.05 to 0.10 in normal type, 0.12 to 0.17 in bold
_CAPITAL = 1.2  # capitals have thicker strokes than the small letters of the same font
_SAMPLES = 7
_PIXELS_PER_EM = 200.0


def is_bold_span(span: Dict[str, Any]) -> bool:
    return bool(int(span.get("flags", 0)) & 16) or "bold" in str(span.get("font", "")).lower()


def mark_bold_spans(page: pymupdf.Page, blocks: Sequence[Dict[str, Any]]) -> None:
    """Sets the bold flag of the spans whose letters are drawn in bold type."""
    unsaid: Dict[str, List[Dict[str, Any]]] = {}
    for block in blocks:
        for line in block.get("lines") or []:
            for span in line.get("spans") or []:
                if not is_bold_span(span):
                    unsaid.setdefault(str(span.get("font", "")), []).append(span)
    if not unsaid:
        return
    strokes = _stroke_widths(page, set(unsaid))
    for font, spans in unsaid.items():
        if len(strokes.get(font, [])) >= 2 and median(strokes[font]) >= _BOLD_STROKE:
            for span in spans:
                span["flags"] = int(span.get("flags", 0)) | 16


def _stroke_widths(page: pymupdf.Page, fonts: set[str]) -> Dict[str, List[float]]:
    """The width of upright strokes, as a part of the type size, for some letters of each font."""
    found: Dict[str, List[float]] = {}
    drawn = None
    for block in page.get_text("rawdict", flags=pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_IMAGES)["blocks"]:
        for line in block.get("lines") or []:
            if abs(line["dir"][1]) > 0.01:
                continue
            for span in line["spans"]:
                widths = found.setdefault(span["font"], [])
                size = float(span["size"])
                if span["font"] not in fonts or size < 4:
                    continue
                for char in span["chars"]:
                    if len(widths) >= _SAMPLES:
                        break
                    if char["c"] in _STRAIGHT:
                        drawn = drawn or page.get_displaylist()
                        width = _stroke_width(drawn, char, size)
                        if width:
                            widths.append(width if char["c"].islower() else width / _CAPITAL)
    return found


def _stroke_width(drawn: pymupdf.DisplayList, char: Dict[str, Any], size: float) -> float:
    x0, _, x1, _ = char["bbox"]
    height = char["origin"][1] - 0.25 * size
    zoom = _PIXELS_PER_EM / size
    strip = pymupdf.Rect(x0, height, x1, height + 1.5 / zoom)
    pixels = drawn.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csGRAY, alpha=False, clip=strip)
    row = pixels.samples[: pixels.width]
    if not row or max(row) - min(row) < 60:
        return 0.0
    ink_is_dark = row[0] + row[-1] > min(row) + max(row)
    middle = (min(row) + max(row)) / 2
    runs, length = [], 0
    for value in (*row, None):
        if value is not None and (value < middle) == ink_is_dark:
            length += 1
        elif length:
            runs.append(length)
            length = 0
    strokes = [run / _PIXELS_PER_EM for run in runs if run >= 0.03 * _PIXELS_PER_EM]
    # The thin strokes of a serif face say nothing about its weight.
    return min((s for s in strokes if s >= 0.06), default=min(strokes, default=0.0))
