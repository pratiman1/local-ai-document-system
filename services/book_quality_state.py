"""
services/book_quality_state.py
------------------------------
One answer to "is this book ready?", computed from what happened to each page.

The per-page readability score only looks at the surface of the text (stray Latin words, repeated
lines, length). A page can score 100 there although its polish failed or was rejected, so the book
score must also take the page's polish and review state into account.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence

if TYPE_CHECKING:
    from services.book_proofreader import ProofreadResult

OK = "ok"
NEEDS_REVIEW = "needs_review"
NOT_POLISHED = "not_polished"
NOT_PROOFREAD = "not_proofread"

# What the AI passes record on a page. Copy these when a page is rebuilt, or its state is lost.
PAGE_STATE_KEYS = (
    "literary_polished", "polish_status", "needs_manual_review", "manual_review_reason", "proofread_status",
    "proofread_corrections", "proofread_missing_text", "naturalness", "proofread_problem", "number_problem", "pdf_problem",
    "table_problem",
    "foreign_words", "leftover_words", "ocr_problem", "ocr_confidence", "ocr_unread_share",
    "readability_score", "readability_grade", "readability_flags",
)

# The most an open page can contribute to the book score, whatever its text looks like.
_PAGE_SCORE_LIMIT = {NEEDS_REVIEW: 60, NOT_POLISHED: 75, NOT_PROOFREAD: 84}
# "Publish-Ready" starts at 85, so a book with even one open page stays below it.
OPEN_BOOK_SCORE_LIMIT = 84
# The proofreader rates how natural a page reads, from 1 to 5. Up to this it is not fit to print.
STIFF_NATURALNESS = 2


def page_state(page: Dict[str, Any]) -> str:
    """
    `ok`, `needs_review` (polish failed or was rejected), `not_polished` (polish was due, never ran)
    or `not_proofread` (polished, but the proofreader that was due did not answer).
    """
    # A review of the text says nothing about a PDF that was made from it.
    if page.get("pdf_problem"):
        return NEEDS_REVIEW
    # `approved` is not evidence of a review: the AI pipelines set it on every page.
    if page.get("is_human_locked") or page.get("review_approved"):
        return OK
    if page.get("ocr_problem") or is_untranslated(page):
        return NEEDS_REVIEW
    if page.get("needs_manual_review") or page.get("table_problem"):
        return NEEDS_REVIEW
    if page.get("polish_status") == NOT_POLISHED:
        return NOT_POLISHED
    if page.get("proofread_status") == NOT_PROOFREAD:
        return NOT_PROOFREAD
    return OK


def only_pdf_is_open(page: Dict[str, Any]) -> bool:
    """The text needs nobody any more, but the PDF that was made from it is faulty or out of date."""
    return bool(page.get("pdf_problem")) and page_state({**page, "pdf_problem": None}) == OK


def mark_polished(page: Dict[str, Any]) -> None:
    """Records an accepted AI polish of the whole page, which settles an earlier failed one."""
    page["polish_status"] = "polished"
    page.pop("needs_manual_review", None)
    page.pop("manual_review_reason", None)
    page.pop("leftover_words", None)
    for key in ("proofread_status", "proofread_corrections", "proofread_missing_text", "naturalness", "proofread_problem", "number_problem"):
        page.pop(key, None)


def mark_proofread(page: Dict[str, Any], result: "ProofreadResult") -> None:
    """Records the proofreading of a page that was just polished."""
    page["proofread_status"] = "proofread" if result.done else NOT_PROOFREAD
    if not result.done and result.reason:
        page["proofread_problem"] = result.reason
    if result.corrections:
        page["proofread_corrections"] = result.corrections
    if result.naturalness is not None:
        page["naturalness"] = result.naturalness
        if result.naturalness <= STIFF_NATURALNESS:
            page["needs_manual_review"] = True
            page["manual_review_reason"] = "reads_like_a_translation"
    if result.missing_text:
        page["proofread_missing_text"] = result.missing_text
        page["needs_manual_review"] = True
        page["manual_review_reason"] = "proofreader_missing_text"


LEFTOVER_REASONS = ("leftover_letters", "leftover_english")


def mark_script_leftovers(
    page: Dict[str, Any], foreign_chars: Sequence[Dict[str, str]], latin_words: Sequence[str]
) -> None:
    """
    Keeps a page open whose text still has letters of another script or English words, with the words. An
    earlier mark of this check is settled when nothing is left; a mark that another check made stays.
    """
    # Exports before 26 Dec 2026 set this mark without a reason, and nothing else does.
    earlier = page.get("manual_review_reason")
    if page.get("needs_manual_review") and (not earlier or earlier in LEFTOVER_REASONS):
        page.pop("needs_manual_review")
        page.pop("manual_review_reason", None)
    page.pop("leftover_words", None)
    if not foreign_chars and not latin_words:
        return
    page["leftover_words"] = list(dict.fromkeys([*(hit["char"] for hit in foreign_chars), *latin_words]))[:10]
    if not page.get("needs_manual_review"):
        page["needs_manual_review"] = True
        page["manual_review_reason"] = LEFTOVER_REASONS[0] if foreign_chars else LEFTOVER_REASONS[1]


PDF_REASONS = ("pdf_missing_text", "pdf_very_small_type")
TABLE_MISMATCH = "table_mismatch"


def mark_pdf_problems(pages: Sequence[Dict[str, Any]], pdf_result: Dict[str, Any]) -> bool:
    """
    Keeps pages open whose finished PDF leaves out text or prints it too small, and clears repaired ones.
    True when a page is affected. A table with other rows or cells than the original keeps its page open only until
    a person approves the page, because that is a fault of the text.
    """
    missing = set(pdf_result.get("missing_text_pages") or ())
    tiny = set(pdf_result.get("very_small_type_pages") or ())
    tables = set(pdf_result.get("table_mismatch_pages") or ())
    for i, page in enumerate(pages, start=1):
        number = int(page.get("page_number") or i)
        page.pop("pdf_problem", None)
        page.pop("table_problem", None)
        if number in tables:
            page["table_problem"] = TABLE_MISMATCH
        if number in missing:
            page["pdf_problem"] = PDF_REASONS[0]
        elif number in tiny:
            page["pdf_problem"] = PDF_REASONS[1]
    return any(page.get("pdf_problem") for page in pages)


# Below this average word confidence a scan is too unreliable to publish without a look at it.
MIN_OCR_CONFIDENCE = 65.0
# With more of its print left unread than this, a scan has probably lost a line, however high its confidence.
MAX_UNREAD_SHARE = 0.02

_OCR_FAILED_SOURCES = ("error", "ocr_unavailable", "ocr_lang_missing")


def _ocr_problem(source: Dict[str, Any]) -> Optional[str]:
    text = str(source.get("cleaned_text") or source.get("text") or "").strip()
    if source.get("source") in _OCR_FAILED_SOURCES or text.startswith("[OCR Error"):
        return "ocr_failed"
    if source.get("source") != "ocr":
        return None
    if not text:
        return None if source.get("blank_page") else "ocr_no_text"
    if float(source.get("ocr_confidence", 100.0)) < MIN_OCR_CONFIDENCE:
        return "ocr_low_confidence"
    if float(source.get("unread_share", 0.0)) > MAX_UNREAD_SHARE:
        return "ocr_lines_missed"
    return None


def mark_ocr_problems(pages: Sequence[Dict[str, Any]], source_pages: Sequence[Dict[str, Any]]) -> None:
    """Keeps pages open whose scan could not be read reliably. `source_pages` are the pages as they were read."""
    sources = {int(s.get("page_number") or i): s for i, s in enumerate(source_pages, start=1)}
    for i, page in enumerate(pages, start=1):
        source = sources.get(int(page.get("page_number") or i))
        if source is None:
            continue
        page.pop("ocr_problem", None)
        page.pop("ocr_confidence", None)
        page.pop("ocr_unread_share", None)
        problem = _ocr_problem(source)
        if problem:
            page["ocr_problem"] = problem
            if "ocr_confidence" in source:
                page["ocr_confidence"] = float(source["ocr_confidence"])
            if problem == "ocr_lines_missed":
                page["ocr_unread_share"] = float(source["unread_share"])


def mark_local_draft(page: Dict[str, Any]) -> None:
    """Cloud AI gave no text that passed the checks, so the page holds an unpolished draft of the small model."""
    page["needs_manual_review"] = True
    page["manual_review_reason"] = "local_draft"
    page["polish_status"] = NOT_POLISHED
    page["literary_polished"] = False


def mark_kept_with_wrong_number(page: Dict[str, Any]) -> None:
    """No attempt passed the number check. A page in the target language with one wrong number beats an empty one."""
    page["needs_manual_review"] = True
    page["manual_review_reason"] = "kept_with_wrong_number"
    page["polish_status"] = NOT_POLISHED
    page["literary_polished"] = False


def is_untranslated(page: Dict[str, Any]) -> bool:
    """The page has words to translate, but no translation, so the finished book shows it in the source language."""
    if page.get("keep_original"):
        return False
    source = str(page.get("original_text") or "")
    return any(ch.isalpha() for ch in source) and not str(page.get("translated_text") or "").strip()


def holds_only_source_text(page: Dict[str, Any], source_lang: str, target_lang: str) -> bool:
    """The saved translation is the original once more, so the page looks finished, but nobody translated it."""
    from translation.script_guard import verify_target_script

    source, text = str(page.get("original_text") or ""), str(page.get("translated_text") or "")
    if page.get("keep_original") or not text.strip():
        return False
    if verify_target_script(source, text, source_lang, target_lang, min_ratio=0.1)["ok"]:
        return False
    words, known = re.findall(r"[^\W\d_]{2,}", text.lower()), set(re.findall(r"[^\W\d_]{2,}", source.lower()))
    return len(words) >= 3 and sum(w in known for w in words) >= 0.8 * len(words)


def mark_not_translated(page: Dict[str, Any]) -> None:
    page["needs_manual_review"] = True
    page["manual_review_reason"] = "page_not_translated"
    page["approved"] = False


def mark_not_polished(page: Dict[str, Any]) -> None:
    page["polish_status"] = NOT_POLISHED


def open_page_numbers(pages: Sequence[Dict[str, Any]]) -> List[int]:
    return sorted(int(p.get("page_number") or i) for i, p in enumerate(pages, start=1) if page_state(p) != OK)


_REASON_TEXT = (
    ("ocr_", "the scan could not be read reliably or completely"),
    ("page_not_translated", "the translation model gave no usable text for the page"),
    ("pdf_missing_text", "the finished PDF leaves out part of the saved translation"),
    ("pdf_very_small_type", "some text only fits into the PDF in very small type"),
    (TABLE_MISMATCH, "the rows or cells of a table could not be matched with the original"),
    ("proofreader_missing_text", "the proofreader found source sentences that the translation leaves out"),
    ("reads_like_a_translation", "the text is correct but reads like a word-for-word translation"),
    ("foreign_letters", "some words are written in the letters of another language"),
    ("local_draft", "the text is an unpolished draft from the server's small model"),
    ("leftover_letters", "some letters of another script are left in the translation"),
    ("leftover_english", "some English words are left in the translation"),
    ("formula_code", "formulas were written as program code instead of mathematical signs"),
    ("invented_table", "the AI wrote a table in another form than the original, so its rows may not match"),
    ("cut off", "the AI reply was cut off before the end of the page, so the draft was kept"),
    ("kept_with_wrong_number", "a number in the translation does not match the source"),
    ("number_mismatch", "the polished text changed or lost a number, so the draft was kept"),
    ("sentence_parity_drop", "the polished text lost a sentence, so the draft was kept"),
    ("coverage_ratio", "the polished text was much shorter or longer, so the draft was kept"),
    ("safety", "the polished text failed a safety check, so the draft was kept"),
    ("cost limit", "the cost limit for this book was reached"),
    ("monthly ai budget", "the monthly AI budget was used up"),
    ("http 402", "the AI service refused the request because its balance is empty"),
    ("", "the AI service did not give a usable answer"),
)


def why_open(page: Dict[str, Any]) -> str:
    """Why a page still says Needs Review and what settles it, or "" for a page that does not."""
    state = page_state(page)
    if state == OK:
        return ""
    if page.get("pdf_problem"):
        token, action = str(page["pdf_problem"]), "Approving does not clear this. Make the PDF again. If the warning comes back, shorten the text or change its layout."
    else:
        action = "Check the page against the original, then approve it."
        if page.get("ocr_problem"):
            token = "ocr_"
        elif is_untranslated(page):
            token = "page_not_translated"
        elif page.get("needs_manual_review"):
            token = str(page.get("manual_review_reason") or "").lower()
        elif page.get("table_problem"):
            token = str(page["table_problem"])
        elif state == NOT_POLISHED:
            return f"The AI polish that was due did not run on this page. {action}"
        else:
            return f"The page was polished but not proofread. {action}"
    text = next(t for key, t in _REASON_TEXT if key in token)
    return f"{text[0].upper()}{text[1:]}. {action}"


def page_list(numbers: Sequence[int], limit: int = 12) -> str:
    """`page 4`, or `pages 4, 5 and 198`, or the first few and how many more."""
    shown = [str(n) for n in numbers[:limit]]
    if len(numbers) > limit:
        return f"pages {', '.join(shown)} and {len(numbers) - limit} more"
    if len(shown) == 1:
        return f"page {shown[0]}"
    return f"pages {', '.join(shown[:-1])} and {shown[-1]}"


def describe_open_pages(summary: Dict[str, Any]) -> str:
    """One plain sentence or two for the person who has to decide whether to publish."""
    total, review, waiting = summary["total_pages"], summary["needs_review_pages"], summary["not_polished_pages"]
    parts = [f"This book is not ready to publish. {len(summary['open_pages'])} of {total} pages are still open."]
    empty = summary.get("untranslated_pages") or []
    if empty:
        parts.append(f"Not translated yet: {page_list(empty)}.")
    if review:
        reason = next(iter(summary["review_reasons"])).lower()
        text = next(t for token, t in _REASON_TEXT if token in reason)
        parts.append(f"{review} need a manual review, mostly because {text}.")
    if waiting:
        parts.append(f"{waiting} were due for AI polish but it did not run.")
    if summary["not_proofread_pages"]:
        parts.append(f"{summary['not_proofread_pages']} were polished but not proofread.")
    return " ".join(parts)


def summarize_book_quality(
    pages: Sequence[Dict[str, Any]],
    page_scores: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """
    Book score and counts. `page_scores` are the text scores of the pages; without them the saved
    `readability_score` of each page is used.
    """
    if page_scores is None:
        page_scores = [float(p.get("readability_score", 100)) for p in pages]
    states = [page_state(p) for p in pages]
    total = len(pages)
    open_pages = open_page_numbers(pages)
    limited = [min(float(score), _PAGE_SCORE_LIMIT.get(state, 100)) for score, state in zip(page_scores, states)]
    score = round(sum(limited) / max(1, total), 1)
    if open_pages:
        score = min(score, float(OPEN_BOOK_SCORE_LIMIT))
    return {
        "book_score": score,
        "text_score": round(sum(float(s) for s in page_scores) / max(1, total), 1),
        "total_pages": total,
        "polished_pages": sum(1 for p in pages if p.get("literary_polished")),
        "needs_review_pages": states.count(NEEDS_REVIEW),
        "not_polished_pages": states.count(NOT_POLISHED),
        "not_proofread_pages": states.count(NOT_PROOFREAD),
        "open_pages": open_pages,
        "untranslated_pages": [
            int(p.get("page_number") or i)
            for i, p in enumerate(pages, start=1)
            if (is_untranslated(p) or (p.get("needs_manual_review") and p.get("manual_review_reason") == "page_not_translated"))
            and not (p.get("is_human_locked") or p.get("review_approved"))
        ],
        "review_reasons": dict(
            Counter(
                str(p.get("ocr_problem") or p.get("pdf_problem") or p.get("manual_review_reason") or p.get("table_problem") or "unknown") for p, s in zip(pages, states) if s == NEEDS_REVIEW
            ).most_common(5)
        ),
        "is_ready": total > 0 and not open_pages,
    }
