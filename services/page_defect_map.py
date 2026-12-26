"""
services/page_defect_map.py
---------------------------
One list of what is wrong with a translated book, page by page: what was read badly, what was not
translated or checked, and what the finished PDF cuts, leaves out or prints too small.

A blocking defect keeps the book from being ready. The others are there for the person who reviews it.

100% pure-Python: zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import csv
import io
from typing import Any, Dict, List, Optional, Sequence

from services.book_quality_state import LEFTOVER_REASONS

FIELDS = ("page_number", "tag", "blocking", "detail")

_OCR = {
    "ocr_failed": ("OCR Failed", "The scan could not be read."),
    "ocr_no_text": ("OCR No Text", "The page is not blank, but no text was read from it."),
    "ocr_lines_missed": ("OCR Lines Missed", "Some print on the scan was not read. Compare the text with the source."),
    "ocr_low_confidence": ("Low OCR Confidence", "The scan is hard to read. Compare the text with the source."),
}
_PDF = {
    "missing_text": ("Missing Text", "The PDF leaves out part of the translation."),
    "cut": ("Layout Overflow", "The translation does not fit its place on the page."),
    "tiny": ("Very Small Type", "Some text only fits in very small type."),
}


def build_defect_map(
    pages: Sequence[Dict[str, Any]], pdf_result: Optional[Dict[str, Any]] = None
) -> List[Dict[str, Any]]:
    """
    The defects of one book in one language, in page order. `pages` carry what OCR, translation and
    proofreading recorded on them; `pdf_result` is what the PDF export returned. A person's approval
    settles what was found in the text, but not what is wrong with the PDF.
    """
    pdf = pdf_result or {}
    missing = {int(n) for n in pdf.get("missing_text_pages") or ()}
    cut = {int(n) for n in pdf.get("truncated_pages") or ()} - missing
    tables = {int(n) for n in pdf.get("table_mismatch_pages") or ()}
    tiny = {int(n) for n in pdf.get("very_small_type_pages") or ()}
    rows: List[Dict[str, Any]] = []
    for i, page in enumerate(pages, start=1):
        number = int(page.get("page_number") or i)

        def add(tag: str, detail: str, blocking: bool = True) -> None:
            rows.append({"page_number": number, "tag": tag, "blocking": blocking, "detail": detail})

        saved = str(page.get("pdf_problem") or "")
        if number in missing or (saved == "pdf_missing_text" and number not in cut):
            add(*_PDF["missing_text"])
        if number in cut:
            add(*_PDF["cut"])
        if number in tiny or saved == "pdf_very_small_type":
            add(*_PDF["tiny"])

        if page.get("is_human_locked") or page.get("review_approved"):
            continue
        if page.get("ocr_problem") in _OCR:
            tag, detail = _OCR[page["ocr_problem"]]
            if "ocr_confidence" in page and page["ocr_problem"] == "ocr_low_confidence":
                detail = f"{detail} Confidence {float(page['ocr_confidence']):.0f} of 100."
            if "ocr_unread_share" in page:
                detail = f"{detail} About {100 * float(page['ocr_unread_share']):.0f}% of the print was not read."
            add(tag, detail)
        if str(page.get("original_text") or "").strip() and not str(page.get("translated_text") or "").strip():
            add("Not Translated", "The page has text but no translation.")
        if number in tables or page.get("table_problem"):
            add("Table Mismatch", "The rows or cells of the table could not be matched with the original. Compare them.")
        if page.get("needs_manual_review"):
            detail = str(page.get("manual_review_reason") or "No reason was recorded.")
            if detail in LEFTOVER_REASONS and page.get("leftover_words"):
                detail = f"{detail}: {', '.join(page['leftover_words'])}"
            add("Needs Review", detail)
        if page.get("polish_status") == "not_polished" and not page.get("needs_manual_review"):
            add("Not Polished", "The AI polish was due but did not run.")
        if page.get("proofread_status") == "not_proofread":
            add("Not Proofread", "The proofreader did not answer.")
        if page.get("missing_line_warning"):
            add("Missing Line", "A source line may be missing from the translation.", False)
    return sorted(rows, key=lambda row: row["page_number"])


def blocking_pages(defects: Sequence[Dict[str, Any]]) -> List[int]:
    return sorted({int(row["page_number"]) for row in defects if row["blocking"]})


def defect_map_csv(rows: Sequence[Dict[str, Any]], extra_fields: Sequence[str] = ()) -> bytes:
    table = io.StringIO()
    writer = csv.DictWriter(table, fieldnames=[*extra_fields, *FIELDS])
    writer.writeheader()
    writer.writerows(rows)
    return table.getvalue().encode("utf-8-sig")
