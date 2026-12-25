"""
ocr/paragraph_structure.py
--------------------------
Paragraph-aware structure extraction for digital PDF text blocks.

Turns the visual lines of a PyMuPDF text block into real paragraphs by detecting:
  - first-line indents (line starts to the right of the block's left edge),
  - vertical paragraph gaps,
  - bullet / numbered list markers,
  - hyphenated line ends (dehyphenated while unwrapping),
  - justified blocks (most full lines reach the right edge),
  - headings (single short line with a noticeably larger font).

Each paragraph carries `first_line_indent_pt`, `space_before_pt`, `alignment`, `list_marker`
and `is_heading`, so layout and writers can reproduce indentation instead of flattening it.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import re
import statistics
from typing import Any, Dict, List, Optional, Sequence

from ocr.bold_type import is_bold_span

_LIST_MARKER_RE = re.compile(r"^\s*((?:[•●▪◦‣·]|[-–*])|(?:\d{1,3}[.)])|(?:[A-Za-z][.)])|(?:[ivxIVX]{1,5}[.)]))\s+")
_SENTENCE_END_RE = re.compile(r"[.!?।॥۔؟:”\"')]\s*$")


def _line_text(line: Dict[str, Any]) -> str:
    return "".join(str(sp.get("text", "")) for sp in (line.get("spans") or [])).strip()


def _line_font_size(line: Dict[str, Any], default: float = 11.0) -> float:
    sizes = [float(sp.get("size", default)) for sp in (line.get("spans") or []) if sp.get("text")]
    return sum(sizes) / len(sizes) if sizes else default


def is_mostly_bold(lines: Sequence[Dict[str, Any]]) -> bool:
    """Whether at least half of the letters are bold. One bold word does not make a paragraph bold."""
    bold = total = 0
    for sp in (sp for line in lines for sp in line.get("spans") or []):
        length = len("".join(str(sp.get("text", "")).split()))
        total += length
        if is_bold_span(sp):
            bold += length
    return total > 0 and bold >= 0.5 * total


def has_bold_label(lines: Sequence[Dict[str, Any]]) -> bool:
    """Whether the paragraph starts with some bold words and a colon, followed by normal type."""
    label = rest = ""
    for span in (sp for line in lines for sp in line.get("spans") or []):
        text = str(span.get("text", ""))
        if rest or (text.strip() and not is_bold_span(span)):
            rest += text
        else:
            label += text
    label = label.strip()
    if rest.lstrip().startswith(":"):
        label, rest = f"{label}:", rest.lstrip()[1:]
    return 3 <= len(label) <= 80 and label.endswith(":") and ":" not in label[:-1] and bool(rest.strip())


def _join_lines(parts: Sequence[str]) -> str:
    """Joins wrapped lines into one paragraph string, removing soft hyphenation."""
    out = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if not out:
            out = part
        elif out.endswith("-") and len(out) > 2 and out[-2].isalpha() and part[:1].islower():
            # "intellect-in-" at the end of a line: a word that has a hyphen already keeps this one too.
            out = (out if "-" in out.split()[-1][:-1] else out[:-1]) + part
        else:
            out = f"{out} {part}"
    return out


def extract_paragraphs(
    lines: Sequence[Dict[str, Any]],
    *,
    page_median_font: Optional[float] = None,
    rtl: bool = False,
) -> List[Dict[str, Any]]:
    """
    Groups the lines of one PyMuPDF text block into paragraphs with indent/spacing metadata.
    Each `lines` item is a PyMuPDF line dict (`bbox`, `spans`).
    """
    infos: List[Dict[str, Any]] = []
    for ln in lines:
        txt = _line_text(ln)
        if not txt:
            continue
        bb = ln.get("bbox") or (0.0, 0.0, 0.0, 0.0)
        infos.append({
            "text": txt,
            "x0": float(bb[0]),
            "y0": float(bb[1]),
            "x1": float(bb[2]),
            "y1": float(bb[3]),
            "size": _line_font_size(ln),
            "bold": is_mostly_bold([ln]),
            "line": ln,
        })
    if not infos:
        return []

    left = min(i["x0"] for i in infos)
    right = max(i["x1"] for i in infos)
    base_fs = statistics.median(i["size"] for i in infos) or 11.0
    page_fs = float(page_median_font or base_fs)

    # Reference edge for indent measurement: left edge for LTR, right edge for RTL
    def indent_of(info: Dict[str, Any]) -> float:
        return (right - info["x1"]) if rtl else (info["x0"] - left)

    groups: List[List[Dict[str, Any]]] = [[infos[0]]]
    gaps: List[float] = [0.0]
    for prev, cur in zip(infos, infos[1:]):
        fs = max(6.0, cur["size"])
        line_h = max(1.0, cur["y1"] - cur["y0"])
        gap = cur["y0"] - prev["y1"]
        indent_cur = indent_of(cur)
        prev_short = (right - prev["x1"] if not rtl else prev["x0"] - left) > 2.5 * fs
        starts_marker = bool(_LIST_MARKER_RE.match(cur["text"]))
        new_para = (
            gap > 0.55 * line_h
            or indent_cur > 0.6 * fs
            or starts_marker
            or (prev_short and bool(_SENTENCE_END_RE.search(prev["text"])))
            or abs(cur["size"] - prev["size"]) > 0.18 * max(prev["size"], 1.0)
        )
        if new_para:
            groups.append([cur])
            gaps.append(max(0.0, gap))
        else:
            groups[-1].append(cur)

    # Block-level justification: most non-last lines of multi-line paragraphs reach the right edge
    full_lines = 0
    total_inner = 0
    for g in groups:
        for info in g[:-1]:
            total_inner += 1
            edge_gap = (info["x0"] - left) if rtl else (right - info["x1"])
            if edge_gap <= 1.0:  # justified lines end exactly on the edge; ragged ones do not
                full_lines += 1
    block_justified = total_inner >= 2 and (full_lines / float(total_inner)) >= 0.65

    paragraphs: List[Dict[str, Any]] = []
    for g, gap in zip(groups, gaps):
        first = g[0]
        text = _join_lines([i["text"] for i in g])
        fs = statistics.median(i["size"] for i in g)
        first_indent = max(0.0, indent_of(first))
        # Hanging list indents or hairline offsets are not paragraph indents
        if first_indent < 0.35 * fs:
            first_indent = 0.0
        marker_match = _LIST_MARKER_RE.match(text)
        single_line = len(g) == 1
        is_heading = bool(
            single_line
            and not marker_match
            and (fs >= 1.2 * page_fs or (all(i["bold"] for i in g) and len(text) <= 90 and fs >= 1.05 * page_fs))
        )
        if is_heading:
            para_align = "center" if abs((first["x0"] - left) - (right - first["x1"])) <= 0.8 * fs and (right - left) > 0 and (first["x1"] - first["x0"]) < 0.8 * (right - left) else ("right" if rtl else "left")
        elif block_justified and len(g) >= 2:
            para_align = "justify"
        else:
            para_align = "right" if rtl else "left"
        paragraphs.append({
            "text": text,
            "first_line_indent_pt": round(first_indent, 2),
            "first_line_indent_em": round(first_indent / max(fs, 1.0), 3),
            "space_before_pt": round(gap, 2),
            "alignment": para_align,
            "list_marker": marker_match.group(1) if marker_match else "",
            "is_heading": is_heading,
            "font_size": round(fs, 2),
            "line_count": len(g),
            "bold": all(i["bold"] for i in g),
            "bold_label": has_bold_label([i["line"] for i in g]),
        })
    return paragraphs
