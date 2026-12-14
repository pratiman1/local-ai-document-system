"""
services/studio_ribbon_actions.py
---------------------------------
Immediate Page-by-Page & Full-Book Ribbon Engine + Instant Live WYSIWYG Paper Preview
for the Page Editing Studio (`word` tab).

Guarantees:
  1. Changing Alignment, Font, Line Spacing, Margins, Font Family, Para Spacing, Indent,
     Header, Footer, or Page # persists IMMEDIATELY into `bundle` (zero silent loss on Next ▶).
  2. One-click Full-Book actions (`Apply Layout to All Pages`, `Approve All Pages`, and
     `Join Broken Lines` / `Fix Punctuation` / `Format Bullets` scoped to Current Page OR Entire Book).
  3. Instant XSS-safe Live WYSIWYG Paper Preview reflecting every single Ribbon setting in real time.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import html as html_lib
from typing import Any, Dict, List, Optional, Tuple

from services.local_ai_formatter import (
    format_bullet_lists,
    fix_indic_punctuation_and_spacing,
    join_broken_lines,
)

_MARGIN_PADDING_PX: Dict[str, Tuple[int, int]] = {
    "narrow": (14, 18),
    "normal": (24, 30),
    "wide": (34, 46),
}

_LAYOUT_KEYS: Tuple[str, ...] = (
    "alignment",
    "font_size",
    "line_spacing",
    "margin_preset",
    "font_family",
    "paragraph_spacing",
    "first_line_indent_em",
    "show_header",
    "header_text",
    "show_footer",
    "footer_text",
    "show_page_numbers",
)


def sync_ribbon_layout_live(
    bundle: Dict[str, Any],
    page_number: int,
    *,
    layout: Dict[str, Any],
    apply_to_all: bool = False,
) -> int:
    """
    Immediately applies `layout` fields into `page_number` (or all pages when `apply_to_all=True`)
    inside `bundle`. Returns the number of pages updated.
    """
    pages = bundle.get("pages") or []
    clean_layout = {k: layout[k] for k in _LAYOUT_KEYS if k in layout}
    if not clean_layout:
        return 0
    updated = 0
    for pg in pages:
        pn = int(pg.get("page_number", 0))
        if apply_to_all or pn == int(page_number):
            changed = False
            for k, v in clean_layout.items():
                if pg.get(k) != v:
                    pg[k] = v
                    changed = True
            if changed or apply_to_all:
                updated += 1
    return updated


def apply_bulk_cleanup_action(
    bundle: Dict[str, Any],
    *,
    action: str,
    target_lang: str = "hin",
    scope: str = "page",
    page_number: int = 1,
) -> Dict[str, Any]:
    """
    Applies a Ribbon cleanup or approval action to either the current page (`scope='page'`)
    or the entire book (`scope='all'`).
    Supported actions: `join_lines`, `fix_punctuation`, `format_bullets`, `approve_all`.
    """
    pages = bundle.get("pages") or []
    clean_act = (action or "").strip().lower()
    all_scope = (scope or "page").strip().lower() == "all"
    modified_page_nums: List[int] = []
    chars_delta = 0

    for pg in pages:
        pn = int(pg.get("page_number", 0))
        if not all_scope and pn != int(page_number):
            continue
        if clean_act == "approve_all":
            if not pg.get("approved"):
                pg["approved"] = True
                modified_page_nums.append(pn)
            continue

        before = str(pg.get("translated_text") or "")
        if clean_act == "join_lines":
            after = join_broken_lines(before)
        elif clean_act == "fix_punctuation":
            after = fix_indic_punctuation_and_spacing(before, target_lang=target_lang)
        elif clean_act == "format_bullets":
            after = format_bullet_lists(before)
        else:
            raise ValueError(f"Unsupported cleanup action: {action}")

        if after != before:
            pg["translated_text"] = after
            pg["edited"] = True
            modified_page_nums.append(pn)
            chars_delta += abs(len(after) - len(before))

    scope_label = f"entire book ({len(pages)} pages)" if all_scope else f"Page {page_number}"
    return {
        "action": clean_act,
        "scope": "all" if all_scope else "page",
        "pages_modified": len(modified_page_nums),
        "modified_page_numbers": modified_page_nums,
        "chars_delta": chars_delta,
        "summary": (
            f"Applied `{clean_act}` across {len(modified_page_nums)} page(s) in {scope_label}."
            if modified_page_nums
            else f"Checked {scope_label} — text was already clean (0 changes needed)."
        ),
    }


def build_live_wysiwyg_page_html(
    text: str,
    *,
    alignment: str = "left",
    font_size: float = 11.5,
    line_spacing: float = 1.5,
    margin_preset: str = "normal",
    font_family: str = "Noto Serif",
    paragraph_spacing: int = 6,
    first_line_indent_em: float = 0.0,
    show_header: bool = False,
    header_text: str = "",
    show_footer: bool = False,
    footer_text: str = "",
    show_page_numbers: bool = True,
    page_number: int = 1,
    is_rtl: bool = False,
) -> str:
    """
    Renders an instant, XSS-safe WYSIWYG paper preview reflecting every Ribbon control
    in real time (alignment, font size, line spacing, margins, font family, paragraph
    spacing, first-line indent, header, footer, page number, and RTL direction).
    """
    align_css = alignment if alignment in ("left", "center", "right", "justify") else ("right" if is_rtl else "left")
    pad_v, pad_h = _MARGIN_PADDING_PX.get((margin_preset or "normal").lower(), (24, 30))
    dir_attr = "rtl" if is_rtl else "ltr"
    safe_ff = html_lib.escape(font_family or "Noto Serif")

    hdr_html = ""
    if show_header and (header_text or "").strip():
        hdr_html = (
            f"<div style='font-size:10px;color:#64748b;border-bottom:1px solid #e2e8f0;"
            f"padding-bottom:6px;margin-bottom:10px;text-align:{align_css};'>"
            f"{html_lib.escape(header_text.strip())}</div>"
        )

    raw_paras = [p.strip() for p in (text or "").split("\n") if p.strip()]
    if not raw_paras:
        body_html = "<p style='color:#94a3b8;font-style:italic;'>(Empty page)</p>"
    else:
        p_parts = []
        for p in raw_paras:
            p_parts.append(
                f"<p style='margin:0 0 {int(paragraph_spacing)}pt 0;"
                f"text-indent:{float(first_line_indent_em):.2f}em;"
                f"text-align:{align_css};line-height:{float(line_spacing):.2f};'>"
                f"{html_lib.escape(p)}</p>"
            )
        body_html = "".join(p_parts)

    ftr_bits = []
    if show_footer and (footer_text or "").strip():
        ftr_bits.append(html_lib.escape(footer_text.strip()))
    if show_page_numbers:
        ftr_bits.append(f"Page {int(page_number)}")
    ftr_html = ""
    if ftr_bits:
        ftr_html = (
            f"<div style='font-size:10px;color:#64748b;border-top:1px solid #e2e8f0;"
            f"padding-top:6px;margin-top:12px;display:flex;justify-content:space-between;'>"
            f"<span>{' · '.join(ftr_bits)}</span>"
            f"<span>{align_css.upper()} · {float(font_size):.1f}pt · {margin_preset.title()}</span>"
            f"</div>"
        )

    return (
        f"<div dir='{dir_attr}' style='background:#ffffff;color:#0f172a;border:1px solid #cbd5e1;"
        f"border-radius:8px;box-shadow:0 2px 8px rgba(15,23,42,0.08);min-height:340px;max-height:460px;"
        f"overflow:auto;padding:{pad_v}px {pad_h}px;font-family:\"{safe_ff}\",serif;"
        f"font-size:{float(font_size):.1f}pt;box-sizing:border-box;'>"
        f"{hdr_html}{body_html}{ftr_html}</div>"
    )
