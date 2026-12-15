"""Unit tests for the Photoshop/Figma-inspired Page Editing Studio assistant & UI."""

from pathlib import Path

from services.studio_guided_assistant import (
    STYLE_PRESETS,
    analyze_page_editing_recommendations,
    build_book_publish_summary,
)


def test_style_presets_have_valid_complete_layouts():
    assert set(STYLE_PRESETS.keys()) >= {"novel_book", "legal_formal", "compact_modern"}
    required_keys = {
        "alignment",
        "font_family",
        "font_size",
        "line_spacing",
        "paragraph_spacing",
        "first_line_indent_em",
        "margin_preset",
    }
    for key, preset in STYLE_PRESETS.items():
        assert preset["label"]
        assert preset["description"]
        assert required_keys.issubset(preset["layout"].keys()), f"Missing keys in {key}"


def test_analyze_page_recommendations_detects_issues_and_next_flagged():
    pages = [
        {
            "page_number": 1,
            "translated_text": (
                "This is a long translated sentence that got split abruptly across lines\n"
                "without punctuation  and extra spaces.\n\n- Raw bullet item"
            ),
            "readability_score": 72,
            "approved": False,
        },
        {
            "page_number": 2,
            "translated_text": "Clean approved page.",
            "readability_score": 96,
            "approved": True,
        },
        {
            "page_number": 3,
            "translated_text": "Another weak page needing attention.",
            "readability_score": 68,
            "approved": False,
        },
    ]

    rec = analyze_page_editing_recommendations(pages[0], pages, target_lang="hin")
    assert rec["broken_lines"] >= 1
    assert rec["spacing_issues"] >= 1
    assert rec["raw_bullets"] >= 1
    assert rec["severity"] == "attention"
    assert rec["flagged_pages"] == [1, 3]
    assert rec["next_flagged_page"] == 3
    fix_ids = {f["id"] for f in rec["quick_fixes"]}
    assert {"join_lines", "fix_punctuation", "format_bullets", "ai_fix_grammar"}.issubset(fix_ids)


def test_analyze_page_recommendations_all_approved_ready_to_publish():
    pages = [
        {"page_number": 1, "translated_text": "Clean sentence.", "readability_score": 95, "approved": True},
        {"page_number": 2, "translated_text": "Another clean sentence.", "readability_score": 94, "approved": True},
    ]
    rec = analyze_page_editing_recommendations(pages[0], pages)
    assert rec["severity"] == "good"
    assert rec["next_flagged_page"] is None
    assert rec["next_unapproved_page"] is None
    assert "Publish Entire Book to Library" in rec["headline"]


def test_build_book_publish_summary_reports_unambiguous_whole_book_scope():
    bundle = {
        "pages": [
            {"page_number": 1, "edited": True, "ai_enhanced": True, "approved": True, "readability_score": 92},
            {"page_number": 2, "edited": False, "ai_enhanced": True, "approved": False, "readability_score": 74},
            {"page_number": 3, "edited": False, "ai_enhanced": False, "approved": True, "readability_score": 90},
        ]
    }
    summary = build_book_publish_summary(bundle)
    assert summary["total_pages"] == 3
    assert summary["edited_pages"] == 1
    assert summary["ai_polished_pages"] == 2
    assert summary["approved_pages"] == 2
    assert summary["flagged_pages"] == 1
    assert summary["ready_for_final"] is False
    assert "All 3 Pages" in summary["scope_text"]
    assert "Flagged" in summary["readiness_badge"]


def test_web_app_studio_uses_inspector_and_removes_legacy_single_page_ai_card():
    src = Path(__file__).resolve().parent.parent / "web_app.py"
    text = src.read_text(encoding="utf-8")
    assert 'st.subheader("🤖 AI Proofreading & Formatting Assistant")' not in text
    assert 'st.markdown("##### 📝 Document Ribbon — Page Alignment, Typography & Navigation")' not in text
    assert 'st.tabs(["✨ Assist", "🎨 Style", "🧹 Tools"])' in text
    assert "Publish Entire Book to Library — All " in text
