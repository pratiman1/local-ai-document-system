"""
ocr/hybrid_page_router.py
-------------------------
Phase 13: Hybrid Fast-Path Page Router & Content-Addressed Per-Page Layout Cache.

1. Computes native text quality score `rho_text` in [0.0, 1.0] from PyMuPDF vector spans,
   rejecting garbled / PUA-only (`U+E000..U+F8FF`) / replacement-char (`U+FFFD`) CMaps.
2. Digital Fast Path (< 15 ms/page): extracts exact text block/line bounding boxes
   `(x0, y0, x1, y1)`, font size, bold weight, RGB color, alignment, and graphic obstacle
   boxes (images + vector drawings) directly from PyMuPDF — skipping OCR completely.
3. Scanned / Hybrid Path: invokes OCR only on image-only or garbled-CMap pages.
4. Content-Addressed Cache: caches per-page layout JSON keyed by
   `SHA256(page_fingerprint + ocr_quality)` so multi-language runs reuse the exact layout
   graph with zero re-OCR.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import unicodedata
from pathlib import Path
from statistics import median
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pymupdf

from extractors.formulas import split_formulas, with_readable_signs, words_of
from extractors.hidden_text import visible_text
from extractors.table_cells import CELL_ALIGNMENT, ERASE, ONE_TEXT, ROW_CELLS, TABLE_ROW, TURN, split_table_rows, turn_box, turn_lines
from ocr.bold_type import mark_bold_spans
from ocr.paragraph_structure import extract_paragraphs, is_mostly_bold

_MATH_FONT_TOKENS: Tuple[str, ...] = (
    "cmmi",
    "cmsy",
    "cmex",
    "cambriamath",
    "cambria math",
    "stix",
    "mtextra",
    "symbol",
    "asana-math",
    "latinmodernmath",
    "lmmath",
    "mathjax",
    "texgyre",
    "xitsmath",
    "dejavumath",
)

_UNICODE_MATH_CHARS = set(
    "∑∫∬∭∮√∛∜≤≥≠≈≡≢∞∂∇±∓×÷∈∉∋∀∃∄∅∏∐⊂⊃⊆⊇∪∩∧∨¬⇒⇔→←↔↦∝∠⊥∥⋅∘⊗⊕"
    "αβγδεζηθικλμνξοπρστυφχψωΓΔΘΛΞΠΣΥΦΨΩ"
)

_DISPLAY_LATEX_RE = re.compile(r"(\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\))")
_EQUATION_LINE_RE = re.compile(
    r"^\s*(?:[A-Za-zα-ωΑ-Ω][A-Za-z0-9_'\(\),\s]{0,18})\s*[=≈≠≤≥<>]\s*[^\n]{1,120}$"
)
_MATH_OP_RE = re.compile(r"[+\-*/^=±×÷∑∫√≤≥≠≈∞∂∈∀∃]")


def is_formula_span_or_block(blk: Dict[str, Any]) -> bool:
    """
    Phase 19: Detects mathematical equations / formula blocks from PyMuPDF block dicts using:
      1. Math font families (`CMMI`, `CMSY`, `CMEX`, `CambriaMath`, `STIX`, `MTExtra`,
         `Symbol`, `Asana-Math`, `LatinModernMath`).
      2. High density of Unicode math operators/symbols & Greek math letters.
      3. Display equation patterns (`$$...$$`, `\\[...\\]`, standalone `f(x) = ...` / `E = mc^2`).
    """
    lines = blk.get("lines") or []
    all_text_parts: List[str] = []
    math_font_chars = 0
    total_non_space = 0

    for ln in lines:
        for sp in ln.get("spans") or []:
            stxt = str(sp.get("text") or "")
            if not stxt:
                continue
            all_text_parts.append(stxt)
            font_low = str(sp.get("font") or "").lower()
            is_mfont = any(tok in font_low for tok in _MATH_FONT_TOKENS)
            ns = sum(1 for ch in stxt if not ch.isspace())
            total_non_space += ns
            if is_mfont:
                math_font_chars += ns

    block_text = " ".join(all_text_parts).strip()
    if not block_text or total_non_space == 0:
        return False

    # A sentence with an equation in it has to be translated.
    if len(words_of(block_text)) >= 2:
        return False

    # 1. Math font family dominance (>= 35% of non-space characters)
    if (math_font_chars / float(total_non_space)) >= 0.35 and total_non_space >= 2:
        return True

    # 2. Explicit LaTeX display/inline equation blocks
    if _DISPLAY_LATEX_RE.search(block_text):
        return True

    # 3. Unicode math operator / Greek symbol density
    uni_math_count = sum(1 for ch in block_text if ch in _UNICODE_MATH_CHARS)
    if uni_math_count >= 2 and (uni_math_count / float(total_non_space)) >= 0.12:
        return True
    if uni_math_count >= 1 and "=" in block_text and total_non_space <= 80:
        return True

    # 4. Compact standalone algebraic equation (e.g. `E = mc^2`, `f(x) = ax^2 + bx + c`)
    # Guard against normal prose sentences by requiring low long-English-word count
    words = re.findall(r"[A-Za-z]{4,}", block_text)
    if len(words) <= 1 and len(lines) <= 3 and _EQUATION_LINE_RE.match(block_text):
        ops = _MATH_OP_RE.findall(block_text)
        if len(ops) >= 2 or ("^" in block_text or "_" in block_text or "(" in block_text):
            return True

    return False


def compute_native_text_quality(text: str) -> Tuple[float, int]:
    """
    Computes native text quality score `rho_text` in [0.0, 1.0] and valid character count.
    Rejects Private Use Area (U+E000..U+F8FF), replacement chars (U+FFFD), and control garbage.
    """
    raw = (text or "").strip()
    if not raw:
        return 0.0, 0

    non_space = [ch for ch in raw if not ch.isspace()]
    if not non_space:
        return 0.0, 0

    valid_chars = 0
    for ch in non_space:
        cp = ord(ch)
        if cp == 0xFFFD or (0xE000 <= cp <= 0xF8FF):
            continue
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "N", "P", "S", "M"):
            valid_chars += 1

    rho = valid_chars / float(len(non_space))
    return round(rho, 4), valid_chars


def _int_color_to_rgb(color_int: int) -> Tuple[float, float, float]:
    r = ((color_int >> 16) & 0xFF) / 255.0
    g = ((color_int >> 8) & 0xFF) / 255.0
    b = (color_int & 0xFF) / 255.0
    return (round(r, 4), round(g, 4), round(b, 4))


def _alignment_from_lines(
    line_boxes: Sequence[Sequence[float]], *, rtl: bool = False, tol: float = 1.5
) -> Optional[str]:
    """Alignment shown by the line edges, or None when they do not settle it."""

    def _spread(values: Sequence[float]) -> float:
        return max(values) - min(values)

    starts = [float(lb[0]) for lb in line_boxes]
    ends = [float(lb[2]) for lb in line_boxes]
    # The first line may be indented and the last line may stop short.
    start_spread = _spread(starts)
    if len(starts) > 2:
        start_spread = min(start_spread, _spread(starts[1:]))
    # Justified lines end exactly on the edge; ragged lines only come close.
    if len(ends) > 2 and start_spread <= 1.0 and _spread(ends[:-1]) <= 1.0:
        return "justify"
    # Two full lines, the first one perhaps indented: a paragraph that goes on overleaf.
    if len(ends) == 2 and not rtl and _spread(ends) <= 0.3 and ends[1] - starts[1] >= 200.0:
        indent = starts[0] - starts[1]
        if abs(indent) <= 0.1 or 6.0 <= indent <= 0.15 * (ends[1] - starts[1]):
            return "justify"
    # Otherwise the steadiest of left edge, right edge and centre wins (ties: reading side).
    mids = [(a + b) / 2.0 for a, b in zip(starts, ends)]
    spreads = {"left": start_spread, "right": _spread(ends), "center": _spread(mids)}
    order = ("right", "left", "center") if rtl else ("left", "right", "center")
    best = min(order, key=lambda name: round(spreads[name], 1))
    return best if spreads[best] <= tol else None


def _align_single_lines_with_peers(regions: Sequence[Dict[str, Any]], tol: float = 1.5) -> None:
    """
    PyMuPDF often returns each line of right-aligned or centred text as its own block.
    A one-line block that shares an edge with its neighbours takes that alignment.
    """
    boxes = [r["bbox"] for r in regions]
    sizes = [float(r.get("font_size") or 11.0) for r in regions for _ in range(len(str(r.get("text") or "")))]
    body_size = median(sizes) if sizes else 11.0
    paragraphs = [r["bbox"] for r in regions if r.get("line_count", 0) >= 3]
    for region in regions:
        if region.pop("line_count", 0) != 1 or TABLE_ROW in region:
            continue
        x0, _y0, x1, _y1 = region["bbox"]
        # A neighbour with the very same extent says nothing about which edge is aligned.
        others = [b for b in boxes if abs(b[0] - x0) > tol or abs(b[2] - x1) > tol]
        # A line in large type that shares its middle with others is a title, also if it is as wide as the text.
        centred = any(abs((b[0] + b[2]) - (x0 + x1)) <= 2 * tol for b in others)
        widest = max((b for b in paragraphs if abs(b[2] - x1) <= 0.3), key=lambda b: b[2] - b[0], default=None)
        if centred and float(region.get("font_size") or 0.0) >= 1.3 * body_size:
            region["alignment"] = "center"
        elif widest and 6.0 <= x0 - widest[0] <= 0.12 * (widest[2] - widest[0]):
            region["alignment"] = "justify"  # the first line of a paragraph that goes on overleaf
        elif any(abs(b[0] - x0) <= tol for b in others):
            region["alignment"] = "left"
        elif any(abs(b[2] - x1) <= tol for b in others):
            region["alignment"] = "right"
        elif centred:
            region["alignment"] = "center"


def infer_block_alignment(
    bbox: Tuple[float, float, float, float],
    page_w: float,
    *,
    line_boxes: Optional[Sequence[Tuple[float, float, float, float]]] = None,
    rtl: bool = False,
) -> str:
    """
    Infers exact horizontal alignment (`left`, `center`, `right`, `justify`) from a
    block's bounding box and optional per-line bounding boxes relative to `page_w`.
    """
    x0, _y0, x1, _y1 = [float(v) for v in bbox[:4]]
    pw = max(1.0, float(page_w))
    left_margin = max(0.0, x0)
    right_margin = max(0.0, pw - x1)
    block_w = max(1.0, x1 - x0)
    width_ratio = block_w / pw

    # 1. Two or more lines: the line edges show the alignment directly, wherever
    # the block sits on the page (a right-hand column is usually left-aligned).
    if line_boxes and len(line_boxes) >= 2:
        from_lines = _alignment_from_lines(line_boxes, rtl=rtl)
        if from_lines:
            return from_lines

    # 2. Centered block: symmetric margins on a narrower-than-full-width block
    if width_ratio < 0.78 and abs(left_margin - right_margin) <= max(18.0, pw * 0.04):
        return "center"

    # 3. Right-aligned block: pushed toward right margin with wide left margin
    if left_margin > pw * 0.42 and right_margin < max(72.0, pw * 0.14):
        return "right"

    return "right" if rtl else "left"


def _infer_alignment(
    bbox: Tuple[float, float, float, float],
    page_w: float,
    line_boxes: Optional[Sequence[Sequence[float]]] = None,
) -> str:
    return infer_block_alignment(bbox, page_w, line_boxes=line_boxes)


def _extract_graphic_obstacles(page: pymupdf.Page) -> List[Dict[str, Any]]:
    """Extracts embedded raster image bboxes and substantial vector drawing/figure boxes."""
    obstacles: List[Dict[str, Any]] = []
    page_area = max(1.0, float(page.rect.width * page.rect.height))

    # 1. Embedded raster images
    try:
        for img_info in page.get_image_info(xrefs=True):
            bb = img_info.get("bbox")
            if not bb or len(bb) != 4:
                continue
            x0, y0, x1, y1 = (round(float(v), 2) for v in bb)
            w, h = x1 - x0, y1 - y0
            if w >= 12.0 and h >= 12.0 and (w * h) < 0.92 * page_area:
                obstacles.append({
                    "kind": "image",
                    "bbox": [x0, y0, x1, y1],
                })
    except Exception:
        pass

    # 2. Vector drawings / charts / shaded figure boxes (exclude full-page backgrounds & hairlines)
    try:
        for drw in page.get_drawings():
            rect = drw.get("rect")
            if rect is None:
                continue
            x0, y0, x1, y1 = round(float(rect.x0), 2), round(float(rect.y0), 2), round(float(rect.x1), 2), round(float(rect.y1), 2)
            w, h = x1 - x0, y1 - y0
            if w >= 24.0 and h >= 24.0 and (w * h) < 0.85 * page_area:
                obstacles.append({
                    "kind": "vector_graphic",
                    "bbox": [x0, y0, x1, y1],
                })
    except Exception:
        pass

    # Deterministic sort by (y0, x0, y1, x1)
    obstacles.sort(key=lambda g: (g["bbox"][1], g["bbox"][0], g["bbox"][3], g["bbox"][2]))
    return obstacles


# A page number or list marker ("vii", "101", "2."). Deliberately not just "short text": a quotation's last
# word often sits beside its verse reference, and splitting there would cut the sentence.
_CELL_MARKER_RE = re.compile(r"[\[(]?(?:\d{1,4}|[ivxl]{1,7}|[IVXL]{1,7})[\])]?\.?")


def _table_rules(page: pymupdf.Page) -> Tuple[List[pymupdf.Rect], List[pymupdf.Rect]]:
    """The printed vertical and horizontal lines of the page, which part the cells of a table."""
    upright: List[pymupdf.Rect] = []
    level: List[pymupdf.Rect] = []
    try:
        drawings = page.get_drawings()
    except Exception:
        return [], []
    for drawing in drawings:
        for item in drawing.get("items", ()):
            if item[0] == "l":
                box = pymupdf.Rect(item[1], item[2])
                box.normalize()
            elif item[0] == "re":
                box = pymupdf.Rect(item[1])
            else:
                continue
            if box.width <= 2.5 and box.height >= 8.0:
                upright.append(box)
            elif box.height <= 2.5 and box.width >= 20.0:
                level.append(box)
    return upright, level


def _split_at_table_rules(
    block: Dict[str, Any], upright: Sequence[pymupdf.Rect], level: Sequence[pymupdf.Rect]
) -> List[Dict[str, Any]]:
    """
    A block that holds text on both sides of a printed vertical line covers several cells of a table. Each cell
    becomes a block of its own, or its translation would be drawn over the neighbouring cell.
    """
    lines = [ln for ln in block.get("lines", []) if any(str(sp.get("text", "")).strip() for sp in ln.get("spans", []))]
    x0, y0, x1, y1 = block["bbox"]
    near = [v for v in upright if x0 < v.x0 < x1 and v.y0 < y1 and v.y1 > y0]
    if not near or not lines:
        return [block]

    def cell(line: Dict[str, Any]) -> Optional[Tuple[int, int]]:
        a, top, b, bottom = line["bbox"]
        middle, centre = 0.5 * (top + bottom), 0.5 * (a + b)
        beside = {round(v.x0) for v in near if v.y0 - 2 <= middle <= v.y1 + 2}
        if any(a + 3 < x < b - 3 for x in beside):
            return None  # the text itself runs across the line
        above = {round(h.y0) for h in level if h.x0 - 2 <= centre <= h.x1 + 2 and y0 < h.y0 < middle}
        return sum(x <= centre for x in beside), len(above)

    places = [cell(ln) for ln in lines]
    if None in places or len({p[0] for p in places if p}) < 2 and len(lines) == len(block["lines"]):
        return [block]
    if len({p[0] for p in places if p}) < 2:
        places = [(0, 0)] * len(lines)  # one cell, but an empty line makes the box reach over the next one
    parts: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
    for line, place in zip(lines, places):
        parts.setdefault(place, []).append(line)
    return [
        {
            **block,
            "lines": own,
            "bbox": (
                min(ln["bbox"][0] for ln in own), min(ln["bbox"][1] for ln in own),
                max(ln["bbox"][2] for ln in own), max(ln["bbox"][3] for ln in own),
            ),
        }
        for own in parts.values()
    ]


def _split_side_by_side_cells(block: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    A contents row ("2.  God Almighty  33") or running header ("7    Who is Almighty?") arrives as one
    block. Translated and redrawn as one block its pieces stack up, so each becomes its own block.
    """
    lines = [ln for ln in block.get("lines", []) if "".join(s.get("text", "") for s in ln.get("spans", [])).strip()]

    def _is_cell_break(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
        ax0, ay0, ax1, ay1 = a["bbox"]
        bx0, by0, bx1, by1 = b["bbox"]
        same_row = min(ay1, by1) - max(ay0, by0) > 0.5 * min(ay1 - ay0, by1 - by0)
        size = max(float(s.get("size", 11.0)) for s in a["spans"] + b["spans"])
        marker = any(_CELL_MARKER_RE.fullmatch("".join(s.get("text", "") for s in ln["spans"]).strip()) for ln in (a, b))
        return same_row and max(bx0 - ax1, ax0 - bx1) >= size and marker

    cells: set = set()
    for i in range(len(lines) - 1):
        if _is_cell_break(lines[i], lines[i + 1]):
            cells.update((i, i + 1))
    if not cells:
        return [block]

    groups: List[List[Dict[str, Any]]] = []
    for i, ln in enumerate(lines):
        if i in cells or i - 1 in cells or not groups:
            groups.append([ln])
        else:
            groups[-1].append(ln)
    return [
        {
            **block,
            "lines": group,
            "bbox": (
                min(ln["bbox"][0] for ln in group), min(ln["bbox"][1] for ln in group),
                max(ln["bbox"][2] for ln in group), max(ln["bbox"][3] for ln in group),
            ),
        }
        for group in groups
    ]


def extract_digital_page_layout(page: pymupdf.Page, page_number: int) -> Dict[str, Any]:
    """Fast-path (< 15 ms/page) deterministic extraction of text blocks + graphic obstacles."""
    page_w = round(float(page.rect.width), 2)
    page_h = round(float(page.rect.height), 2)
    raw_dict = visible_text(page)
    mark_bold_spans(page, raw_dict.get("blocks", []))
    # Before tables are looked for, because the pieces of a formula stand in rows and columns too.
    text_blocks, formula_obstacles = split_formulas(raw_dict.get("blocks", []))
    raw_dict["blocks"] = split_table_rows(with_readable_signs(text_blocks))
    text_regions: List[Dict[str, Any]] = []

    _all_sizes = [
        float(sp.get("size", 11.0))
        for _b in raw_dict.get("blocks", [])
        if _b.get("type", 0) == 0
        for _ln in _b.get("lines", [])
        for sp in _ln.get("spans", [])
        if sp.get("text", "").strip()
    ]
    page_median_font = sorted(_all_sizes)[len(_all_sizes) // 2] if _all_sizes else 11.0

    rules = _table_rules(page)
    blocks: List[Tuple[str, Dict[str, Any]]] = []
    for b_no, raw_blk in enumerate(raw_dict.get("blocks", [])):
        if TABLE_ROW in raw_blk or TURN in raw_blk or raw_blk.get("type", 0) != 0 or is_formula_span_or_block(raw_blk):
            blocks.append((str(b_no), raw_blk))
            continue
        parts = [part for cell in _split_at_table_rules(raw_blk, *rules) for part in _split_side_by_side_cells(cell)]
        blocks.extend((str(b_no) if len(parts) == 1 else f"{b_no}_{k}", part) for k, part in enumerate(parts))

    for b_idx, blk in blocks:
        if blk.get("type", 0) != 0:
            continue
        lines = blk.get("lines", [])
        if not lines:
            continue

        line_texts: List[str] = []
        font_sizes: List[float] = []
        colors: List[Tuple[float, float, float]] = []

        for ln in lines:
            span_parts: List[str] = []
            for sp in ln.get("spans", []):
                stxt = sp.get("text", "")
                if stxt:
                    span_parts.append(stxt)
                    font_sizes.append(float(sp.get("size", 11.0)))
                    colors.append(_int_color_to_rgb(int(sp.get("color", 0))))
            joined_line = "".join(span_parts).strip()
            if joined_line:
                line_texts.append(joined_line)

        block_text = "\n".join(line_texts).strip()
        if not block_text:
            continue

        bb = blk.get("bbox", (0.0, 0.0, page_w, page_h))
        bbox = [round(float(v), 2) for v in bb]

        # Phase 19: Protect formula/math blocks as non-redacted obstacles (pixel-preserved!)
        if blk.get(ROW_CELLS, 0) < 2 and is_formula_span_or_block(blk):
            formula_obstacles.append({
                "kind": "formula",
                "bbox": bbox,
                "text": block_text,
            })
            continue

        avg_fs = round(sum(font_sizes) / max(1, len(font_sizes)), 2) if font_sizes else 11.0
        primary_color = colors[0] if colors else (0.0, 0.0, 0.0)
        line_boxes = [ln["bbox"] for ln in lines if any(sp.get("text", "").strip() for sp in ln.get("spans", []))]
        turn = blk.get(TURN, 0)
        reading_box, reading_w = bbox, page_w
        if turn:
            # Paragraphs and alignment are those of the page turned until this text reads from left to right.
            lines = turn_lines(lines, turn)
            line_boxes = [ln["bbox"] for ln in lines if any(sp.get("text", "").strip() for sp in ln.get("spans", []))]
            reading_box = turn_box(bbox, turn)
            reading_w = page_h if turn in (90, 270) else page_w
            reading_box = [round(float(v), 2) for v in turn_box(bbox, turn, page_w, page_h)]
        align = _infer_alignment(tuple(reading_box), reading_w, line_boxes)

        # Paragraph-aware structure: unwrap visual line wraps, keep first-line indents & spacing
        try:
            paragraphs = extract_paragraphs(lines, page_median_font=page_median_font)
        except Exception:
            paragraphs = []
        region_text = block_text
        if paragraphs and blk.get(ONE_TEXT):
            joined = " ".join(str(p.get("text") or "") for p in paragraphs)
            paragraphs = [{**paragraphs[0], "text": joined, "first_line_indent_pt": 0.0, "first_line_indent_em": 0.0,
                           "line_count": len(line_boxes), "alignment": "left", "list_marker": "", "is_heading": False}]
        if paragraphs:
            for _p in paragraphs:
                _p["text"] = re.sub(r"(^|\n)([•●▪◦■◆–—\-])\s*\n\s*", r"\1\2 ", str(_p.get("text") or ""))
            region_text = "\n".join(p["text"] for p in paragraphs).strip() or block_text
            just_cnt = sum(1 for p in paragraphs if p["alignment"] == "justify")
            if just_cnt and just_cnt >= max(1, len([p for p in paragraphs if p["line_count"] >= 2])) * 0.6:
                align = "justify"
        region_text = re.sub(r"(^|\n)([•●▪◦■◆–—\-])\s*\n\s*", r"\1\2 ", region_text)
        # Item 5: Unwrap visual line breaks inside bullet blocks so each bullet translates as ONE sentence
        if re.match(r"^\s*[•●▪◦■◆–—\-]\s+", region_text):
            region_text = re.sub(r"\n(?![•●▪◦■◆–—\-]\s)", " ", region_text)
            region_text = re.sub(r"[ \t]{2,}", " ", region_text)
        # Join wrapped lines with unclosed parentheses ("(cure and\ntherapy)") before translation
        if "\n" in region_text and "(" in region_text:
            _joined_lns: List[str] = []
            for _ln in region_text.split("\n"):
                if _joined_lns and _joined_lns[-1].count("(") > _joined_lns[-1].count(")"):
                    _joined_lns[-1] = f"{_joined_lns[-1].rstrip()} {_ln.lstrip()}".strip()
                else:
                    _joined_lns.append(_ln)
            region_text = "\n".join(_joined_lns)

        text_regions.append({
            "region_id": f"p{page_number}_t{b_idx}",
            "page_number": page_number,
            "bbox": bbox,
            "text": region_text,
            "paragraphs": paragraphs,
            "font_size": avg_fs,
            "bold": is_mostly_bold(lines),
            "color_rgb": list(primary_color),
            "alignment": align,
            "line_count": len(line_boxes),
            # Rows with one cell are handled like any other paragraph.
            **({TABLE_ROW: blk[TABLE_ROW], "alignment": blk[CELL_ALIGNMENT]} if blk.get(ROW_CELLS, 0) >= 2 else {}),
            **({ERASE: [[round(float(v), 2) for v in b] for b in blk[ERASE]]} if blk.get(ERASE) else {}),
            # `reading_box` places it among the other text of its direction.
            **({TURN: turn, "reading_box": list(turn_box(bbox, turn))} if turn else {}),
        })

    _align_single_lines_with_peers([r for r in text_regions if TURN not in r])
    for region in text_regions:
        region.pop("line_count", None) if TURN in region else None

    # Step 4 (Bullet-Block Integrity): merge detached bullet-only glyphs (`•`, `●`, `▪`, `–`, `-`)
    # with the immediately adjacent text block on the same baseline so bullets NEVER detach!
    _BULLET_GLYPHS = frozenset({"•", "●", "▪", "◦", "■", "◆", "–", "—", "-", "*", "▪"})
    merged_regions: List[Dict[str, Any]] = []
    consumed: set = set()
    for i, reg in enumerate(text_regions):
        if i in consumed:
            continue
        rtxt = (reg.get("text") or "").strip()
        if rtxt in _BULLET_GLYPHS:
            rb = reg["bbox"]
            best_j = -1
            best_dx = 9999.0
            for j, cand in enumerate(text_regions):
                if j == i or j in consumed:
                    continue
                cb = cand["bbox"]
                rb_ymid = 0.5 * (float(rb[1]) + float(rb[3]))
                cb_y_top = float(cb[1])
                cb_first_line_bot = min(float(cb[3]), cb_y_top + max(14.0, float(cand.get("font_size", 11.0)) * 1.6))
                same_line = (abs(cb_y_top - float(rb[1])) <= 12.0) or (cb_y_top - 4.0 <= rb_ymid <= cb_first_line_bot + 4.0)
                if same_line and float(cb[0]) >= float(rb[0]) - 2.0:
                    dx = float(cb[0]) - float(rb[2])
                    if -6.0 <= dx <= 42.0 and dx < best_dx:
                        best_dx = dx
                        best_j = j
            if best_j >= 0:
                consumed.add(best_j)
                target = dict(text_regions[best_j])
                tb = target["bbox"]
                target["bbox"] = [
                    round(min(float(rb[0]), float(tb[0])), 2),
                    round(min(float(rb[1]), float(tb[1])), 2),
                    round(max(float(rb[2]), float(tb[2])), 2),
                    round(max(float(rb[3]), float(tb[3])), 2),
                ]
                t_clean = (target.get("text") or "").lstrip()
                if not t_clean.startswith(rtxt):
                    target["text"] = f"{rtxt} {t_clean}".strip()
                merged_regions.append(target)
                continue
        merged_regions.append(reg)
    text_regions = merged_regions

    graphics = _extract_graphic_obstacles(page) + formula_obstacles
    graphics.sort(key=lambda g: (g["bbox"][1], g["bbox"][0], g["bbox"][3], g["bbox"][2]))
    return {
        "page_number": page_number,
        "width": page_w,
        "height": page_h,
        "route": "digital_fast_path",
        "text_regions": text_regions,
        "graphics": graphics,
    }


def _page_cache_key(page: pymupdf.Page, page_number: int, ocr_quality: str) -> str:
    h = hashlib.sha256()
    h.update(f"v=5|p={page_number}|q={ocr_quality}|w={page.rect.width:.2f}|h={page.rect.height:.2f}|".encode("utf-8"))
    h.update((page.get_text("text") or "").encode("utf-8", errors="ignore"))
    try:
        h.update(str(len(page.get_images(full=True))).encode("ascii"))
        h.update(str(len(page.get_drawings())).encode("ascii"))
    except Exception:
        pass
    return h.hexdigest()


class HybridPageRouter:
    """
    Routes each PDF page deterministically to either the Digital Fast Path (<15ms/page)
    or the OCR Path, with content-addressed layout caching across multi-language runs.
    """

    def __init__(
        self,
        *,
        rho_threshold: float = 0.75,
        min_valid_chars: int = 12,
        cache_dir: Optional[Path] = None,
    ) -> None:
        self.rho_threshold = float(rho_threshold)
        self.min_valid_chars = int(min_valid_chars)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._mem_cache: Dict[str, Dict[str, Any]] = {}

    def route_pdf(
        self,
        pdf_bytes_or_path: Any,
        *,
        ocr_quality: str = "balanced",
        ocr_fn: Optional[Callable[[pymupdf.Page, int], Dict[str, Any]]] = None,
        enable_fft_cleanup: bool = False,
        fft_enhancer: Optional[Callable[..., Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Inspects and extracts all pages of a PDF, returning deterministic per-page
        layout graphs + speed telemetry (`digital_pages`, `ocr_pages`, `cache_hits`, `ms_per_page`).
        When `enable_fft_cleanup=True`, runs 2D FFT spectral scan cleanup ONLY on `ocr_path`
        pages (0 calls on `digital_fast_path`).
        """
        t0 = time.perf_counter()
        if isinstance(pdf_bytes_or_path, (bytes, bytearray)):
            doc = pymupdf.open(stream=bytes(pdf_bytes_or_path), filetype="pdf")
        else:
            doc = pymupdf.open(str(pdf_bytes_or_path))

        pages_out: List[Dict[str, Any]] = []
        digital_count = 0
        ocr_count = 0
        cache_hits = 0
        fft_pages_enhanced = 0

        try:
            total = len(doc)
            for idx in range(total):
                p_num = idx + 1
                page = doc[idx]
                ckey = _page_cache_key(page, p_num, ocr_quality)

                cached = self._load_cache(ckey)
                if cached is not None:
                    cache_hits += 1
                    if cached.get("route") == "digital_fast_path":
                        digital_count += 1
                    else:
                        ocr_count += 1
                    pages_out.append(cached)
                    continue

                raw_text = page.get_text("text") or ""
                rho, valid_chars = compute_native_text_quality(raw_text)

                if rho >= self.rho_threshold and valid_chars >= self.min_valid_chars:
                    layout = extract_digital_page_layout(page, p_num)
                    layout["rho_text"] = rho
                    digital_count += 1
                else:
                    ocr_count += 1
                    fft_meta: Optional[Dict[str, Any]] = None
                    if enable_fft_cleanup:
                        try:
                            from PIL import Image
                            from ocr.fft_image_enhancer import enhance_scanned_page_fft

                            pix = page.get_pixmap(dpi=150, alpha=False)
                            pil_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                            enh_fn = fft_enhancer if fft_enhancer is not None else enhance_scanned_page_fft
                            enh = enh_fn(pil_img)
                            fft_meta = {
                                "skew_deg": enh.get("skew_deg", 0.0),
                                "sharpness_score": enh.get("sharpness_score", 0.0),
                                "is_blurry": bool(enh.get("is_blurry", False)),
                                "is_photo": bool(enh.get("is_photo", False)),
                                "applied_steps": list(enh.get("applied_steps", [])),
                                "elapsed_ms": enh.get("elapsed_ms", 0.0),
                            }
                            fft_pages_enhanced += 1
                        except Exception:
                            fft_meta = None

                    if ocr_fn is not None:
                        layout = ocr_fn(page, p_num)
                        layout.setdefault("page_number", p_num)
                        layout.setdefault("width", round(float(page.rect.width), 2))
                        layout.setdefault("height", round(float(page.rect.height), 2))
                        layout["route"] = "ocr_path"
                        layout.setdefault("graphics", _extract_graphic_obstacles(page))
                    else:
                        layout = {
                            "page_number": p_num,
                            "width": round(float(page.rect.width), 2),
                            "height": round(float(page.rect.height), 2),
                            "route": "ocr_path",
                            "rho_text": rho,
                            "text_regions": [],
                            "graphics": _extract_graphic_obstacles(page),
                        }
                    if fft_meta is not None:
                        layout["fft_telemetry"] = fft_meta

                self._save_cache(ckey, layout)
                pages_out.append(layout)
        finally:
            doc.close()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "page_count": len(pages_out),
            "pages": pages_out,
            "telemetry": {
                "digital_pages": digital_count,
                "ocr_pages": ocr_count,
                "cache_hits": cache_hits,
                "fft_pages_enhanced": fft_pages_enhanced,
                "elapsed_ms": round(elapsed_ms, 2),
                "ms_per_page": round(elapsed_ms / max(1, len(pages_out)), 2),
            },
        }

    def _load_cache(self, key: str) -> Optional[Dict[str, Any]]:
        if key in self._mem_cache:
            return json.loads(json.dumps(self._mem_cache[key]))
        if self.cache_dir is not None:
            fp = self.cache_dir / f"{key}.json"
            if fp.is_file():
                try:
                    data = json.loads(fp.read_text(encoding="utf-8"))
                    self._mem_cache[key] = data
                    return json.loads(json.dumps(data))
                except Exception:
                    return None
        return None

    def _save_cache(self, key: str, layout: Dict[str, Any]) -> None:
        self._mem_cache[key] = json.loads(json.dumps(layout))
        if self.cache_dir is not None:
            fp = self.cache_dir / f"{key}.json"
            try:
                fp.write_text(json.dumps(layout), encoding="utf-8")
            except OSError:
                pass
