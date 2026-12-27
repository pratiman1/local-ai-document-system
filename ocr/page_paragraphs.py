"""
ocr/page_paragraphs.py
----------------------
The text of a digital page with an empty line between its paragraphs, headings and table rows.

PyMuPDF returns the printed lines of a page without any sign of where a paragraph ends. A translation of that text
comes back as one block, and the export can no longer tell a heading from the paragraph below it. The paragraphs
here are the regions that the PDF export fills, in the same order apart from running headers and footers.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import pymupdf

from extractors.hidden_text import visible_text
from extractors.table_cells import CELL_SEPARATOR, TABLE_ROW
from ocr.hybrid_page_router import extract_digital_page_layout


def _letters(text: str) -> int:
    return sum(char.isalnum() for char in text)


def _formulas(layout: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [g for g in layout.get("graphics", []) if g.get("kind") == "formula" and str(g.get("text") or "").strip()]


def _header_first(regions: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    The regions in their order, but the line above all others first and the line below all others last. Many PDFs
    store the running header at the end, and the export looks for its translation at the top of the text.
    """
    order = list(regions)
    for edge, sign in ((1, 1.0), (3, -1.0)):
        outermost = min(order, key=lambda r: sign * r["bbox"][edge], default=None)
        # Text printed sideways is no running header, although it may reach higher or lower than all other text.
        if outermost is None or TABLE_ROW in outermost or outermost.get("turn") in (90, 270):
            continue
        top, bottom = outermost["bbox"][1], outermost["bbox"][3]
        # The page number may stand beside the header, as a region of its own.
        band = [r for r in order if top <= (r["bbox"][1] + r["bbox"][3]) / 2.0 <= bottom]
        rest = [r for r in order if all(r is not b for b in band)]
        apart = all(r["bbox"][1] >= bottom - 1.0 if sign > 0 else r["bbox"][3] <= top + 1.0 for r in rest)
        if apart and all(len(str(r["text"]).split("\n")) == 1 and TABLE_ROW not in r for r in band):
            order = [*band, *rest] if sign > 0 else [*rest, *band]
    return order


def page_text_in_paragraphs(page: pymupdf.Page, printed_lines: str) -> str:
    """`printed_lines` is what PyMuPDF returns. It is kept when the regions of the page do not hold all of its text."""
    try:
        layout = extract_digital_page_layout(page, page.number + 1)
        visible = "".join(
            span["text"] for block in visible_text(page)["blocks"] for line in block.get("lines", []) for span in line["spans"]
        )
    except Exception:
        return printed_lines
    parts: List[str] = []
    formulas = sorted(_formulas(layout), key=lambda f: f["bbox"][1])
    row = None
    for region in _header_first(layout["text_regions"]):
        while formulas and formulas[0]["bbox"][1] < region["bbox"][1]:
            parts.append(str(formulas.pop(0)["text"]).strip())
            row = None
        text = "\n".join(line.strip() for line in str(region["text"]).splitlines() if line.strip())
        previous, row = row, region.get(TABLE_ROW)
        if row is not None:
            text = " ".join(text.replace("|", "/").split())
        if row is not None and row == previous:
            parts[-1] += CELL_SEPARATOR + text
        elif text:
            parts.append(text)
    parts.extend(str(formula["text"]).strip() for formula in formulas)
    text = "\n\n".join(parts)
    return text if _letters(text) >= 0.98 * _letters(visible) else printed_lines
