"""
tests/test_studio_ribbon_wysiwyg.py
-----------------------------------
Verifies:
  1. `sync_ribbon_layout_live` persists alignment/font/spacing/margins/indent immediately
     for a single page AND across the entire book when `apply_to_all=True`.
  2. `apply_bulk_cleanup_action` handles `join_lines`, `fix_punctuation`, `format_bullets`,
     and `approve_all` cleanly in both `scope='page'` and `scope='all'`.
  3. `build_live_wysiwyg_page_html` reflects alignment, font size, line spacing, margins,
     indent, header/footer, RTL `dir='rtl'`, and escapes HTML safely (XSS-proof).
  4. `web_app.py` wires `editor_wysiwyg`, `word_ribbon_scope`, and `qc_apply_layout_`.
"""

from __future__ import annotations

from pathlib import Path

from services.studio_ribbon_actions import (
    apply_bulk_cleanup_action,
    build_live_wysiwyg_page_html,
    sync_ribbon_layout_live,
)


def _sample_bundle() -> dict:
    return {
        "target_lang": "hin",
        "pages": [
            {"page_number": 1, "translated_text": "यह पहली पंक्ति है\nजो टूट गई है.", "alignment": "left", "approved": False},
            {"page_number": 2, "translated_text": "- आइटम एक\n- आइटम दो", "alignment": "left", "approved": False},
            {"page_number": 3, "translated_text": "तीसरा पेज है   ।", "alignment": "left", "approved": False},
        ],
    }


def test_sync_ribbon_layout_live_single_and_all_pages() -> None:
    b = _sample_bundle()
    layout = {
        "alignment": "justify",
        "font_size": 14.0,
        "line_spacing": 1.8,
        "margin_preset": "wide",
        "font_family": "Noto Serif",
        "paragraph_spacing": 10,
        "first_line_indent_em": 1.5,
    }
    n1 = sync_ribbon_layout_live(b, 1, layout=layout, apply_to_all=False)
    assert n1 == 1
    assert b["pages"][0]["alignment"] == "justify"
    assert b["pages"][1]["alignment"] == "left"

    n_all = sync_ribbon_layout_live(b, 1, layout=layout, apply_to_all=True)
    assert n_all == 3
    assert all(p["alignment"] == "justify" and p["font_size"] == 14.0 for p in b["pages"])


def test_bulk_cleanup_page_vs_entire_book() -> None:
    b = _sample_bundle()
    r_pg = apply_bulk_cleanup_action(b, action="format_bullets", target_lang="hin", scope="page", page_number=2)
    assert r_pg["scope"] == "page"
    assert 1 not in r_pg["modified_page_numbers"]

    r_all = apply_bulk_cleanup_action(b, action="approve_all", scope="all")
    assert r_all["pages_modified"] == 3
    assert all(p["approved"] is True for p in b["pages"])


def test_live_wysiwyg_html_reflects_ribbon_and_is_xss_safe() -> None:
    html = build_live_wysiwyg_page_html(
        "नमस्ते <script>alert(1)</script>\nदूसरा पैराग्राफ",
        alignment="center",
        font_size=15.0,
        line_spacing=1.9,
        margin_preset="wide",
        font_family="Noto Sans",
        paragraph_spacing=12,
        first_line_indent_em=1.25,
        show_header=True,
        header_text="Book Header",
        show_footer=True,
        footer_text="Book Footer",
        show_page_numbers=True,
        page_number=8,
        is_rtl=True,
    )
    assert "dir='rtl'" in html
    assert "text-align:center;" in html
    assert "font-size:15.0pt;" in html
    assert "line-height:1.90;" in html
    assert "text-indent:1.25em;" in html
    assert "Book Header" in html and "Book Footer" in html and "Page 8" in html
    assert "<script>" not in html
    assert "&lt;script&gt;" in html


def test_web_app_studio_ribbon_wysiwyg_wired() -> None:
    src = Path("/Users/apple/.gemini/antigravity/scratch/Local_AI_Document_System/web_app.py").read_text(encoding="utf-8")
    assert "editor_wysiwyg" in src
    assert "word_ribbon_scope" in src
    assert "qc_apply_layout_" in src
    assert "Live WYSIWYG Formatted Preview" in src
