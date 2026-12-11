"""
tests/test_editorial_book_studio.py
-----------------------------------
100% offline 3-chapter end-to-end verification of the KLINGUA AI Editorial Book Studio:
  1. 3-Chapter paragraph segmentation (`ch01_p001`..`ch03_p003`) & strict immutable order lock.
  2. Author Voice, Genre-tuned temperature, Chapter Style & exact structured prompt.
  3. 1-to-1 binding Glossary lock + post-translation red failure flagging.
  4. Human Review workflow (edited tracking, edit %, read-aloud export gate, Editor Name).
  5. Chapter Rhythm / Sentence-Length Variation analyzer (uniform rhythm warning, no auto-fix).
  6. Pre-Export QA Engine: Critical dropped negation, wrong number, missing placeholder,
     modified URL/code, Major glossary & omission checks, categorized report + QA score.
  7. Editorial Transparency Card ("This book uses AI draft + Human Review.").
  8. Zero-dependency EPUB 3 & Bilingual EPUB 3 export preserving original CSS + pre-download
     structural EPUB validator (`validate_epub_bytes`) + malformed XML hardening.
  9. 100% Headless AST guard (zero PySide6 / ui imports).
"""

from __future__ import annotations

import ast
import io
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import pytest

from exporters.epub3_exporter import build_epub3_bytes, validate_epub_bytes
from services.editorial_studio import (
    analyze_chapter_rhythm,
    apply_human_edit,
    build_segment_translation_prompt,
    build_transparency_card,
    compute_review_metrics,
    export_ordered_segments,
    get_genre_temperature,
    normalize_glossary_rows,
    run_pre_export_qa,
    segment_chapters_to_records,
    translate_single_segment,
    verify_glossary_on_segment,
)


def _three_chapter_sample() -> List[Dict[str, Any]]:
    return [
        {
            "chapter": 1,
            "title": "Chapter 1: Dawn",
            "text": (
                "The river rose at 6 AM near Varanasi.\n\n"
                "Do not forget the sacred bell in the courtyard."
            ),
        },
        {
            "chapter": 2,
            "title": "Chapter 2: Journey",
            "text": (
                "Visit https://klingua.ai for chapter {num} notes.\n\n"
                "Use `sync_book()` before closing the ledger."
            ),
        },
        {
            "chapter": 3,
            "title": "Chapter 3: Return",
            "text": (
                "Meera opened the old wooden box.\n\n"
                "Inside lay 3 silver coins and a folded letter."
            ),
        },
    ]


def test_3_chapter_segmentation_and_strict_order_lock() -> None:
    segs = segment_chapters_to_records(_three_chapter_sample())
    assert len(segs) == 6
    assert [s["id"] for s in segs] == [
        "ch01_p001", "ch01_p002",
        "ch02_p001", "ch02_p002",
        "ch03_p001", "ch03_p002",
    ]
    assert all(s["status"] == "pending" and s["edited"] is False for s in segs)

    # Shuffled input must export in strict immutable source order
    shuffled = list(reversed(segs))
    ordered = export_ordered_segments(shuffled)
    assert [s["id"] for s in ordered] == [s["id"] for s in segs]

    # Duplicate segment ID raises ValueError
    with pytest.raises(ValueError, match="Duplicate segment ID"):
        export_ordered_segments([segs[0], dict(segs[0])])


def test_voice_genre_temperature_and_structured_prompt() -> None:
    assert get_genre_temperature("Fiction") > get_genre_temperature("Technical")
    assert get_genre_temperature("Fiction") == 0.55
    assert get_genre_temperature("Technical") == 0.10

    gloss = [{"source_term": "Varanasi", "target_term": "वाराणसी", "notes": "City name"}]
    prompt = build_segment_translation_prompt(
        "The river rose near Varanasi.",
        target_lang="Hindi",
        author_voice="Poetic and warm",
        chapter_style="Reflective",
        glossary=gloss,
    )
    for required_line in (
        "Use the glossary.",
        "Glossary is binding.",
        "Use the author voice: Poetic and warm",
        "Use chapter style: Reflective",
        "Translate meaning, not word order.",
        "Do not add new facts.",
        "Return only translation.",
        "Source: The river rose near Varanasi.",
    ):
        assert required_line in prompt


def test_glossary_lock_and_red_failure_flagging() -> None:
    raw_gloss = [
        {"source_term": "Varanasi", "target_term": "वाराणसी", "notes": "Locked"},
        {"source_term": "varanasi", "target_term": "बनारस", "notes": "Duplicate conflict ignored"},
    ]
    locked = normalize_glossary_rows(raw_gloss)
    assert len(locked) == 1
    assert locked[0]["target_term"] == "वाराणसी"

    segs = segment_chapters_to_records(_three_chapter_sample())
    # Mock LLM returns wrong glossary term -> must mark segment status == "failed"
    res = translate_single_segment(
        segs[0],
        target_lang="Hindi",
        author_voice="Warm",
        genre="Fiction",
        chapter_style="Narrative",
        glossary=locked,
        transport_fn=lambda _sys, _usr, _temp: "सुबह 6 बजे नदी का स्तर बढ़ गया।",
    )
    assert res["segment"]["status"] == "failed"
    assert len(res["segment"]["glossary_errors"]) == 1
    assert "वाराणसी" in res["segment"]["glossary_errors"][0]

    # Human editor fixes glossary term -> passes cleanly
    fixed = apply_human_edit(
        res["segment"],
        "वाराणसी के पास सुबह 6 बजे नदी का स्तर बढ़ गया।",
        editor_name="Anita Rao",
        approve=True,
        glossary=locked,
    )
    assert fixed["status"] == "approved"
    assert fixed["edited"] is True
    assert fixed["editor"] == "Anita Rao"
    assert fixed["glossary_errors"] == []


def test_human_review_gate_and_edit_percentage() -> None:
    segs = segment_chapters_to_records(_three_chapter_sample())
    for s in segs:
        s["target"] = f"Translated: {s['source']}"
        s["status"] = "translated"

    # Blocked when Editor Name missing and chapters not read aloud
    m0 = compute_review_metrics(segs, {}, editor_name="")
    assert m0["can_export"] is False
    assert m0["edit_percentage"] == 0.0

    # Edit 3 of 6 segments -> 50.0%
    for i in (0, 2, 4):
        segs[i] = apply_human_edit(segs[i], f"Human edited {i}: {segs[i]['source']}", editor_name="Anita Rao")

    # Still blocked if Chapter 3 not read aloud
    partial_rev = {1: {"read_aloud": True, "notes": ""}, 2: {"read_aloud": True, "notes": ""}}
    m1 = compute_review_metrics(segs, partial_rev, editor_name="Anita Rao")
    assert m1["can_export"] is False
    assert m1["edit_percentage"] == 50.0

    # Unlocked once all 3 chapters read aloud + Editor Name set
    full_rev = {
        1: {"read_aloud": True, "notes": "Idiom adapted."},
        2: {"read_aloud": True, "notes": "Technical term kept."},
        3: {"read_aloud": True, "notes": "Smooth ending."},
    }
    m2 = compute_review_metrics(segs, full_rev, editor_name="Anita Rao")
    assert m2["can_export"] is True
    assert m2["all_chapters_read_aloud"] is True


def test_chapter_rhythm_variation_warning_and_no_autofix() -> None:
    # Identical sentence lengths across all 3 chapters -> triggers warning
    uniform_segs = [
        {"id": "ch01_p001", "chapter": 1, "order_index": 0, "source": "a", "target": "One two three four five. Six seven eight nine ten."},
        {"id": "ch02_p001", "chapter": 2, "order_index": 1, "source": "b", "target": "One two three four five. Six seven eight nine ten."},
        {"id": "ch03_p001", "chapter": 3, "order_index": 2, "source": "c", "target": "One two three four five. Six seven eight nine ten."},
    ]
    r_warn = analyze_chapter_rhythm(uniform_segs)
    assert r_warn["uniform_rhythm_warning"] is True
    assert r_warn["warning_message"] == "All chapters have same rhythm. Vary sentences."

    # Varied sentence lengths across chapters -> clears warning
    varied_segs = [
        {"id": "ch01_p001", "chapter": 1, "order_index": 0, "source": "a", "target": "Stop. Run now."},
        {"id": "ch02_p001", "chapter": 2, "order_index": 1, "source": "b", "target": "The old wooden boat drifted slowly across the quiet silver water under the morning mist."},
        {"id": "ch03_p001", "chapter": 3, "order_index": 2, "source": "c", "target": "She smiled and closed the book gently."},
    ]
    r_ok = analyze_chapter_rhythm(varied_segs)
    assert r_ok["uniform_rhythm_warning"] is False


def test_pre_export_qa_critical_checks_and_transparency_card() -> None:
    segs = segment_chapters_to_records(_three_chapter_sample())
    # Introduce deliberate Critical errors:
    segs[0]["target"] = "सुबह 9 बजे नदी बढ़ी।"                  # Wrong number (9 vs 6) + missing glossary
    segs[1]["target"] = "आंगन की पवित्र घंटी याद रखना।"         # Dropped negation ("Do not forget") -> Critical
    segs[2]["target"] = "नोट्स के लिए वेबसाइट पर जाएँ।"         # Missing URL + missing {num} placeholder -> Critical
    segs[3]["target"] = "लेजर बंद करने से पहले सिंक करें।"       # Missing `sync_book()` code span -> Critical
    segs[4]["target"] = "मीरा ने पुराना लकड़ी का डिब्बा खोला।"   # Clean
    segs[5]["target"] = "अंदर 3 चाँदी के सिक्के और एक पत्र था।" # Clean

    gloss = [{"source_term": "Varanasi", "target_term": "वाराणसी", "notes": ""}]
    qa = run_pre_export_qa(segs, gloss)
    assert qa["has_critical"] is True
    assert qa["counts_by_severity"]["Critical"] >= 5
    assert qa["counts_by_category"]["Accuracy"] >= 5
    assert qa["counts_by_category"]["Terminology"] >= 1
    assert any("Dropped negation" in i["message"] and i["severity"] == "Critical" for i in qa["issues"])
    assert any("Number mismatch" in i["message"] and i["severity"] == "Critical" for i in qa["issues"])
    assert any("Missing placeholder: {num}" in i["message"] for i in qa["issues"])
    assert any("Protected URL" in i["message"] for i in qa["issues"])
    assert any("Protected code span" in i["message"] for i in qa["issues"])

    card = build_transparency_card(
        engine_used="do_inference:llama3.3-70b-instruct",
        editor_name="Anita Rao",
        edit_percentage=66.7,
        qa_score=qa["qa_score"],
    )
    assert card["statement"] == "This book uses AI draft + Human Review."
    assert card["editor_name"] == "Anita Rao"
    assert card["edit_percentage"] == 66.7


def test_epub3_and_bilingual_epub_export_validation_and_xml_hardening() -> None:
    segs = segment_chapters_to_records(_three_chapter_sample())
    for s in segs:
        # Include XML special chars & illegal control byte to prove hardening
        s["target"] = f"अनुवाद <safe> & \x07 {s['source']}"
    card = build_transparency_card(
        engine_used="do_inference",
        editor_name="Anita Rao",
        edit_percentage=100.0,
        qa_score=98,
    )
    custom_css = "h1 { color: #1E3A8A; }"

    ep_bytes = build_epub3_bytes(
        segs,
        title="Three Chapter Test",
        author="Anita Rao",
        language="hi",
        bilingual=False,
        original_css=custom_css,
        transparency_card=card,
    )
    val = validate_epub_bytes(ep_bytes)
    assert val["valid"] is True, val["errors"]
    assert val["chapter_count"] == 3

    with zipfile.ZipFile(io.BytesIO(ep_bytes), "r") as zf:
        css_txt = zf.read("OEBPS/styles.css").decode("utf-8")
        assert "h1 { color: #1E3A8A; }" in css_txt
        assert "Noto Sans Devanagari" in css_txt
        ch3_txt = zf.read("OEBPS/ch03.xhtml").decode("utf-8")
        assert "This book uses AI draft + Human Review." in ch3_txt
        assert 'id="ch03_p002"' in ch3_txt

    bi_bytes = build_epub3_bytes(
        segs,
        title="Three Chapter Bilingual",
        author="Anita Rao",
        language="hi",
        bilingual=True,
        original_css=custom_css,
        transparency_card=card,
    )
    val_bi = validate_epub_bytes(bi_bytes)
    assert val_bi["valid"] is True, val_bi["errors"]
    with zipfile.ZipFile(io.BytesIO(bi_bytes), "r") as zf:
        ch1_bi = zf.read("OEBPS/ch01.xhtml").decode("utf-8")
        assert 'class="bilingual-pair"' in ch1_bi
        assert 'class="src-text"' in ch1_bi
        assert 'class="tgt-text"' in ch1_bi


def test_editorial_studio_modules_are_100_percent_headless() -> None:
    repo = Path(__file__).resolve().parents[1]
    for rel in (
        "services/editorial_studio.py",
        "services/editorial_studio_ui.py",
        "exporters/epub3_exporter.py",
    ):
        tree = ast.parse((repo / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("PySide6")
                    assert not alias.name.startswith("ui.")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("PySide6")
                assert not mod.startswith("ui.")
