"""
tests/test_human_grade_publishing_pipeline.py
---------------------------------------------
100% offline verification for the Human-Grade Publishing Pipeline:
  1. Stage A: Pre-translation OCR repair, broken hyphenation join, running header/footer
     removal & duplicate consecutive heading elimination.
  2. Stage B: Pass 0 Book Bible proper-noun/historical-term extraction & prompt block.
  3. Stage D: Per-page Human-Readability Quality Gate (0–100 score + concrete flags).
  4. Stage C: Pass 2 Literary Copy-Editor (`smart_flagged` vs `all_pages`), sliding context,
     Book Bible injection, and `EnhanceSafetyChecker` number/date protection.
  5. Headless guard (zero PySide6 / ui imports).
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.local_ai_formatter import CORRECTION_MODES
from services.publishing_pipeline import (
    clean_ocr_and_deduplicate_pages,
    extract_book_bible_entities,
    format_book_bible_prompt_block,
    run_literary_copy_editor_pass,
    score_human_readability,
)


def test_publishing_pipeline_headless_no_pyside6_or_ui():
    tree = ast.parse((PROJECT_ROOT / "services/publishing_pipeline.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("PySide6")
                assert not alias.name.startswith("ui.")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("PySide6")
            assert not node.module.startswith("ui.")
    assert "literary_human" in CORRECTION_MODES


def test_ocr_cleanup_removes_running_headers_duplicates_and_repairs_hyphens():
    raw_pages = [
        {
            "page_number": 1,
            "text": "HISTORY OF BHARATPUR\nOrigins of the Jat Community\nOrigins of the Jat Community\nThe hist-\nory of Maharaja Suraj Mal in 1756 ¦¦.",
        },
        {
            "page_number": 2,
            "text": "HISTORY OF BHARATPUR\nBharatpur flourished under Maharaja Suraj Mal.",
        },
        {
            "page_number": 3,
            "text": "HISTORY OF BHARATPUR\nJat rulers defended Bharatpur fort.",
        },
        {
            "page_number": 4,
            "text": "HISTORY OF BHARATPUR\nLater treaties reshaped Bharatpur.",
        },
    ]
    res = clean_ocr_and_deduplicate_pages(raw_pages)
    assert res["headers_removed"] == 4
    assert res["duplicate_lines_removed"] == 1
    assert res["ocr_repairs"] >= 2
    p1 = res["pages"][0]["cleaned_text"]
    assert "HISTORY OF BHARATPUR" not in p1
    assert p1.count("Origins of the Jat Community") == 1
    assert "history" in p1
    assert "¦¦" not in p1


def test_pass0_book_bible_extraction_and_prompt_block():
    pages = [
        {"page_number": 1, "original_text": "Maharaja Suraj Mal ruled Bharatpur and led the Jat community."},
        {"page_number": 2, "original_text": "In Bharatpur, Maharaja Suraj Mal strengthened the Jat forts."},
        {"page_number": 3, "original_text": "The legacy of Bharatpur and Maharaja Suraj Mal endures."},
    ]
    entities = extract_book_bible_entities(pages, min_freq=2, max_terms=20)
    terms = [e["term"] for e in entities]
    assert "Bharatpur" in terms
    assert "Maharaja Suraj Mal" in terms

    block = format_book_bible_prompt_block(
        entities,
        glossary_entries=[{"source_term": "Jat", "target_term": "जाट"}],
    )
    assert "Jat => जाट" in block
    assert "Bharatpur" in block


def test_readability_scorer_flags_machine_artifacts_and_rewards_clean_hindi():
    bad = score_human_readability(
        "Maharaja Suraj Mal ruled Bharatpur in 1756.",
        "यह कहा जा सकता है कि Bharatpur kingdom ruled heavily द्वारा किया गया था ¦¦\nयह कहा जा सकता है कि Bharatpur kingdom ruled heavily द्वारा किया गया था ¦¦",
        target_lang="hin",
    )
    assert bad["score"] < 70
    assert bad["grade"] == "Needs Polish"
    assert any("ocr_corruption" in f for f in bad["flags"])
    assert any("repeated_sentences" in f for f in bad["flags"])

    good = score_human_readability(
        "Maharaja Suraj Mal ruled Bharatpur in 1756.",
        "महाराजा सूरजमल ने 1756 में भरतपुर पर शासन किया।",
        target_lang="hin",
    )
    assert good["score"] >= 85
    assert good["grade"] == "Publish-Ready"
    assert good["flags"] == []


def test_literary_copy_editor_smart_flagged_sliding_context_and_safety_guard():
    calls = []

    def _mock_ollama(payload):
        calls.append(payload)
        user_msg = payload["messages"][1]["content"]
        if "1756" in user_msg:
            # Clean literary rewrite preserving date 1756
            return "1756 में महाराजा सूरजमल ने भरतपुर का कुशल नेतृत्व किया।"
        # Deliberately corrupt number 1805 -> 1999 to verify safety rejection
        return "1999 में संधि हुई।"

    pages = [
        {
            "page_number": 1,
            "original_text": "Maharaja Suraj Mal led Bharatpur wisely in 1756.",
            "translated_text": "महाराजा सूरजमल ने 1756 में भरतपुर का नेतृत्व किया।",  # Clean (>=85) -> skipped in smart_flagged!
        },
        {
            "page_number": 2,
            "original_text": "In 1756 Maharaja Suraj Mal defended Bharatpur fort.",
            "translated_text": "1756 में Bharatpur fort defended द्वारा किया गया था ¦¦",  # Corrupted (<80) -> polished!
        },
        {
            "page_number": 3,
            "original_text": "A treaty was signed in 1805.",
            "translated_text": "1805 में treaty signed द्वारा किया गया था ¦¦",  # Corrupted (<80) -> LLM corrupts date -> rejected safely!
        },
    ]

    res = run_literary_copy_editor_pass(
        pages,
        target_lang="hin",
        mode="smart_flagged",
        book_bible_block="Locked Book Terminology:\n- Bharatpur => भरतपुर",
        quality_threshold=80,
        transport_fn=_mock_ollama,
    )
    # Page 1 was clean so smart_flagged skipped it; Pages 2 and 3 triggered LLM calls
    assert len(calls) == 2
    assert "Locked Book Terminology" in calls[0]["messages"][0]["content"]
    assert "<previous_page_ending>" in calls[0]["messages"][1]["content"]
    # Page 2 polished and improved
    assert res["polished_pages"] == 1
    assert res["pages"][1]["literary_polished"] is True
    assert res["pages"][1]["readability_score"] >= 85
    # Page 3 safety-rejected because LLM altered 1805 -> 1999
    assert res["safety_rejected"] == 1
    assert "1805" in res["pages"][2]["translated_text"]
