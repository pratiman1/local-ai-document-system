"""
services/book_quality_state.py
------------------------------
One answer to "is this book ready?", computed from what happened to each page.

The per-page readability score only looks at the surface of the text (stray Latin words, repeated
lines, length). A page can score 100 there although its polish failed or was rejected, so the book
score must also take the page's polish and review state into account.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

OK = "ok"
NEEDS_REVIEW = "needs_review"
NOT_POLISHED = "not_polished"

# The most an open page can contribute to the book score, whatever its text looks like.
_PAGE_SCORE_LIMIT = {NEEDS_REVIEW: 60, NOT_POLISHED: 75}
# "Publish-Ready" starts at 85, so a book with even one open page stays below it.
OPEN_BOOK_SCORE_LIMIT = 84


def page_state(page: Dict[str, Any]) -> str:
    """`ok`, `needs_review` (polish failed or was rejected) or `not_polished` (polish was due, never ran)."""
    # `approved` is not evidence of a review: the AI pipelines set it on every page.
    if page.get("is_human_locked") or page.get("review_approved"):
        return OK
    if page.get("needs_manual_review"):
        return NEEDS_REVIEW
    if page.get("polish_status") == NOT_POLISHED:
        return NOT_POLISHED
    return OK


def mark_polished(page: Dict[str, Any]) -> None:
    """Records an accepted AI polish of the whole page, which settles an earlier failed one."""
    page["polish_status"] = "polished"
    page.pop("needs_manual_review", None)
    page.pop("manual_review_reason", None)


def mark_not_polished(page: Dict[str, Any]) -> None:
    page["polish_status"] = NOT_POLISHED


def open_page_numbers(pages: Sequence[Dict[str, Any]]) -> List[int]:
    return sorted(int(p.get("page_number") or i) for i, p in enumerate(pages, start=1) if page_state(p) != OK)


_REASON_TEXT = (
    ("number_mismatch", "the polished text changed or lost a number, so the draft was kept"),
    ("sentence_parity_drop", "the polished text lost a sentence, so the draft was kept"),
    ("coverage_ratio", "the polished text was much shorter or longer, so the draft was kept"),
    ("safety", "the polished text failed a safety check, so the draft was kept"),
    ("http 402", "the AI service refused the request because its balance is empty"),
    ("", "the AI service did not give a usable answer"),
)


def describe_open_pages(summary: Dict[str, Any]) -> str:
    """One plain sentence or two for the person who has to decide whether to publish."""
    total, review, waiting = summary["total_pages"], summary["needs_review_pages"], summary["not_polished_pages"]
    parts = [f"This book is not ready to publish. {len(summary['open_pages'])} of {total} pages are still open."]
    if review:
        reason = next(iter(summary["review_reasons"])).lower()
        text = next(t for token, t in _REASON_TEXT if token in reason)
        parts.append(f"{review} need a manual review, mostly because {text}.")
    if waiting:
        parts.append(f"{waiting} were due for AI polish but it did not run.")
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
        "open_pages": open_pages,
        "review_reasons": dict(
            Counter(
                str(p.get("manual_review_reason") or "unknown") for p, s in zip(pages, states) if s == NEEDS_REVIEW
            ).most_common(5)
        ),
        "is_ready": total > 0 and not open_pages,
    }
