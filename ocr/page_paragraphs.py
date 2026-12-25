"""
ocr/page_paragraphs.py
----------------------
The text of a digital page with an empty line between its paragraphs, headings and table rows.

PyMuPDF returns the printed lines of a page without any sign of where a paragraph ends. A translation of that text
comes back as one block, and the export can no longer tell a heading from the paragraph below it. The paragraphs
here are the regions that the PDF export fills, in the same order.
"""

from __future__ import annotations

from typing import Any, Dict, List

import pymupdf

from extractors.hidden_text import visible_text
from extractors.table_cells import CELL_SEPARATOR, TABLE_ROW
from ocr.hybrid_page_router import extract_digital_page_layout


def _letters(text: str) -> int:
    return sum(char.isalnum() for char in text)


def _formulas(layout: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [g for g in layout.get("graphics", []) if g.get("kind") == "formula" and str(g.get("text") or "").strip()]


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
    for region in layout["text_regions"]:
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
