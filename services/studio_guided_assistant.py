"""
services/studio_guided_assistant.py
-----------------------------------
Pure, deterministic helper logic powering the Photoshop/Figma-inspired
Page Editing Studio:
  - 1-click Typography Style Presets (`STYLE_PRESETS`)
  - Per-page guided recommendation & issue detector (`analyze_page_editing_recommendations`)
  - Whole-Book Publish readiness & scope summary (`build_book_publish_summary`)

Headless & framework-agnostic (zero Streamlit / PySide6 imports).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from services.book_quality_state import only_pdf_is_open, page_state


STYLE_PRESETS: Dict[str, Dict[str, Any]] = {
    "novel_book": {
        "label": "📖 Book / Novel",
        "description": "Classic serif typography, justified paragraphs, comfortable 1.5x line height.",
        "layout": {
            "alignment": "justify",
            "font_family": "Noto Serif",
            "font_size": 11.5,
            "line_spacing": 1.5,
            "paragraph_spacing": 6,
            "first_line_indent_em": 1.25,
            "margin_preset": "normal",
        },
    },
    "legal_formal": {
        "label": "⚖️ Legal / Formal",
        "description": "Left-aligned serif layout, crisp 1.4x spacing, clear paragraph separation.",
        "layout": {
            "alignment": "left",
            "font_family": "Noto Serif",
            "font_size": 11.0,
            "line_spacing": 1.4,
            "paragraph_spacing": 8,
            "first_line_indent_em": 0.0,
            "margin_preset": "wide",
        },
    },
    "compact_modern": {
        "label": "📄 Compact / Modern",
        "description": "Clean sans-serif, compact 1.25x spacing, ideal for manuals & guides.",
        "layout": {
            "alignment": "left",
            "font_family": "Noto Sans",
            "font_size": 10.5,
            "line_spacing": 1.25,
            "paragraph_spacing": 4,
            "first_line_indent_em": 0.0,
            "margin_preset": "narrow",
        },
    },
}

_SENTENCE_END_RE = re.compile(r"[.!?।॥:;\-\u2014\"'\)\]]\s*$")
_RAW_BULLET_RE = re.compile(r"^\s*[-*]\s+\S", re.MULTILINE)
_MULTI_SPACE_RE = re.compile(r"[^\n\S]{2,}")


def _count_broken_line_wraps(text: str) -> int:
    """Count likely mid-sentence hard line breaks inside paragraphs."""
    if not text:
        return 0
    broken = 0
    for para in text.split("\n\n"):
        lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        for idx in range(len(lines) - 1):
            ln = lines[idx]
            nxt = lines[idx + 1]
            # Ignore short headings, numbered list items, or bullets
            if len(ln) < 28 or re.match(r"^(\d+[\.\)]|[•\-*])\s+", ln) or re.match(r"^(\d+[\.\)]|[•\-*])\s+", nxt):
                continue
            if not _SENTENCE_END_RE.search(ln):
                broken += 1
    return broken


def _find_next_in_cycle(ordered_pages: List[int], current_page: int) -> Optional[int]:
    """Return the next page number in `ordered_pages` after `current_page` (wrapping around)."""
    if not ordered_pages:
        return None
    for pn in ordered_pages:
        if pn > current_page:
            return pn
    for pn in ordered_pages:
        if pn != current_page:
            return pn
    return ordered_pages[0] if ordered_pages[0] != current_page else None


def analyze_page_editing_recommendations(
    page_dict: Dict[str, Any],
    all_pages: List[Dict[str, Any]],
    *,
    target_lang: str = "hin",
    flagged_threshold: int = 85,
) -> Dict[str, Any]:
    """
    Inspect the active page and book state to produce calm, actionable
    editing recommendations and next-page guidance.
    """
    cur_pn = int(page_dict.get("page_number", 1))
    text = str(page_dict.get("translated_text") or "")
    approved = bool(page_dict.get("approved", False))
    raw_score = page_dict.get("readability_score")
    readability_score: Optional[int] = int(raw_score) if raw_score is not None else None

    broken_lines = _count_broken_line_wraps(text)
    spacing_issues = len(_MULTI_SPACE_RE.findall(text))
    raw_bullets = len(_RAW_BULLET_RE.findall(text))

    flagged_pages: List[int] = []
    unapproved_pages: List[int] = []
    pdf_pages = [int(p.get("page_number", 0)) for p in all_pages or [] if only_pdf_is_open(p)]
    for p in all_pages or []:
        pn = int(p.get("page_number", 0))
        if not p.get("approved"):
            unapproved_pages.append(pn)
        sc = p.get("readability_score")
        if (page_state(p) != "ok" and not only_pdf_is_open(p)) or (sc is not None and int(sc) < flagged_threshold and not p.get("approved")):
            flagged_pages.append(pn)

    flagged_pages.sort()
    unapproved_pages.sort()

    next_flagged = _find_next_in_cycle(flagged_pages, cur_pn)
    next_unapproved = _find_next_in_cycle(unapproved_pages, cur_pn)

    quick_fixes: List[Dict[str, str]] = []
    if broken_lines > 0:
        quick_fixes.append({
            "id": "join_lines",
            "label": f"🔗 Join {broken_lines} Broken Line(s)",
            "reason": "Mid-sentence line wraps detected that break paragraph flow.",
            "action": "join_lines",
        })
    if spacing_issues > 0:
        quick_fixes.append({
            "id": "fix_punctuation",
            "label": f"✨ Clean {spacing_issues} Spacing Glitch(es)",
            "reason": "Extra spaces or punctuation spacing inconsistencies detected.",
            "action": "fix_punctuation",
        })
    if raw_bullets > 0:
        quick_fixes.append({
            "id": "format_bullets",
            "label": f"• Format {raw_bullets} Bullet Item(s)",
            "reason": "Raw '-' or '*' list markers can be standardized to clean bullets.",
            "action": "format_bullets",
        })
    if readability_score is not None and readability_score < flagged_threshold:
        quick_fixes.append({
            "id": "ai_fix_grammar",
            "label": f"🪄 AI Polish Grammar (Score {readability_score}/100)",
            "reason": f"Page readability is below {flagged_threshold}/100 — quick AI grammar polish recommended.",
            "action": "ai_fix_grammar",
        })

    if not text.strip():
        severity = "attention"
        headline = f"⚠️ Page {cur_pn} has no translated text yet — check Original view or run Whole-Book AI."
    elif quick_fixes:
        severity = "attention" if (readability_score is not None and readability_score < flagged_threshold) else "info"
        top_fix = quick_fixes[0]["label"]
        headline = f"💡 Recommended on Page {cur_pn}: {top_fix} (or click ✓ Approve & Next)."
    elif not approved:
        severity = "good"
        headline = f"✅ Page {cur_pn} looks clean — review briefly and click **✓ Approve & Next**."
    elif next_flagged is not None:
        severity = "info"
        headline = f"✅ Page {cur_pn} approved! Next flagged page to inspect: **Page {next_flagged}**."
    elif next_unapproved is not None:
        severity = "good"
        headline = f"✅ Page {cur_pn} approved! {len(unapproved_pages)} page(s) remaining — jump to **Page {next_unapproved}**."
    else:
        severity = "good"
        headline = "🎉 All pages in this book are clean & approved — ready to **Publish Entire Book to Library** below!"

    return {
        "page_number": cur_pn,
        "target_lang": target_lang,
        "approved": approved,
        "readability_score": readability_score,
        "broken_lines": broken_lines,
        "spacing_issues": spacing_issues,
        "raw_bullets": raw_bullets,
        "quick_fixes": quick_fixes,
        "flagged_pages": flagged_pages,
        "unapproved_pages": unapproved_pages,
        "pdf_pages": pdf_pages,
        "next_flagged_page": next_flagged,
        "next_unapproved_page": next_unapproved,
        "severity": severity,
        "headline": headline,
    }


def build_book_publish_summary(bundle: Dict[str, Any]) -> Dict[str, Any]:
    """
    Compute unambiguous Whole-Book publish metrics so the user always knows
    that publishing saves ALL pages of the book, never just the active page.
    """
    pages = list(bundle.get("pages") or [])
    total = len(pages)
    edited = sum(1 for p in pages if p.get("edited"))
    ai_polished = sum(1 for p in pages if p.get("ai_enhanced") or p.get("literary_polished"))
    approved = sum(1 for p in pages if p.get("approved"))
    flagged = sum(
        1
        for p in pages
        if page_state(p) != "ok"
        or (
            p.get("readability_score") is not None
            and int(p.get("readability_score", 100)) < 85
            and not p.get("approved")
        )
    )
    unapproved = max(0, total - approved)
    ready_for_final = (total > 0 and flagged == 0 and unapproved == 0)

    if total == 0:
        readiness_badge = "⚠️ Empty Book"
    elif ready_for_final:
        readiness_badge = "✅ Ready for Final Publication"
    elif flagged > 0:
        readiness_badge = f"⚠️ {flagged} Flagged Page(s) Need Review"
    else:
        readiness_badge = f"📝 Draft Ready ({approved}/{total} Approved)"

    scope_text = (
        f"All {total} Pages · {edited} Manually Edited · "
        f"{ai_polished} AI Polished · {approved}/{total} Approved"
    )

    return {
        "total_pages": total,
        "edited_pages": edited,
        "ai_polished_pages": ai_polished,
        "approved_pages": approved,
        "flagged_pages": flagged,
        "unapproved_pages": unapproved,
        "ready_for_final": ready_for_final,
        "readiness_badge": readiness_badge,
        "scope_text": scope_text,
    }
