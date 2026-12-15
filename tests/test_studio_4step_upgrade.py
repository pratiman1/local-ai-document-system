"""
tests/test_studio_4step_upgrade.py
----------------------------------
100% offline verification for the Studio 4-Step Pipeline Upgrade:
  - Source-grounded safety validation (rejects candidates dropping numbers from original_text)
  - Unified Single-Pass Publication Mode (1 LLM call per page instead of 3, ~3x faster)
  - Automatic Book Bible term extraction & prompt injection
  - Pre-pipeline text snapshot for Before/After diff & 1-click revert
"""

from __future__ import annotations

from services.local_ai_formatter import (
    extract_book_bible_terms,
    humanize_literary_entire_book,
    run_complete_book_ai_pipeline,
)


def test_extract_book_bible_terms_prioritizes_glossary_and_recurring_nouns():
    pages = [
        {"page_number": 1, "original_text": "Vikramaditya ruled Ujjain in ancient India."},
        {"page_number": 2, "original_text": "Later, Vikramaditya expanded Ujjain across the region."},
        {"page_number": 3, "original_text": "Scholars visited Ujjain to meet Vikramaditya."},
    ]
    terms = extract_book_bible_terms(
        pages,
        glossary=[{"source_term": "Dharma", "target_term": "धर्म"}],
    )
    assert terms[0] == "Dharma -> धर्म"
    assert "Vikramaditya" in terms
    assert "Ujjain" in terms


def test_step4_humanize_is_source_grounded_and_blocks_dropped_source_numbers():
    bundle = {
        "target_lang": "hin",
        "pages": [
            {
                "page_number": 1,
                "original_text": "In 1857, the movement began across northern India.",
                "translated_text": "1857 में उत्तर भारत में यह आंदोलन शुरू हुआ।",
            }
        ],
    }
    captured_prompts = []

    def _bad_llm_drops_year(req):
        captured_prompts.append(req)
        # Drops '1857' — must be REJECTED by source-grounded safety checker!
        return "उत्तर भारत में यह महान आंदोलन प्रारंभ हुआ।"

    res = humanize_literary_entire_book(bundle, transport_fn=_bad_llm_drops_year)
    assert len(captured_prompts) == 1
    # Verify original_text was actually passed into Step 4 prompt!
    user_msg = captured_prompts[0]["messages"][-1]["content"]
    assert "In 1857" in user_msg
    # Dropped number must be rejected (original 1857 preserved!)
    assert "1857" in bundle["pages"][0]["translated_text"]
    assert res["llm_pages"] == 0


def test_unified_single_pass_makes_one_llm_call_per_page_and_snapshots_pre_text():
    bundle = {
        "source_lang": "eng",
        "target_lang": "hin",
        "pages": [
            {
                "page_number": 1,
                "original_text": "Vikramaditya governed Ujjain in 57 BCE with wisdom.",
                "translated_text": "यह ध्यान दिया जाना चाहिए कि विक्रमादित्य ने 57 ईसा पूर्व में उज्जैन पर शासन किया।",
            },
            {
                "page_number": 2,
                "original_text": "Vikramaditya invited poets to Ujjain in 57 BCE.",
                "translated_text": "विक्रमादित्य ने 57 ईसा पूर्व में कवियों को उज्जैन आमंत्रित किया।",
            },
        ],
    }
    calls = []

    def _mock_unified_llm(req):
        calls.append(req)
        sys_msg = req["messages"][0]["content"]
        assert "Vikramaditya" in sys_msg
        if "wisdom" in req["messages"][-1]["content"]:
            return "विक्रमादित्य ने 57 ईसा पूर्व में बुद्धिमत्ता से उज्जैन का शासन संभाला।"
        return "विक्रमादित्य ने 57 ईसा पूर्व में उज्जैन के दरबार में कवियों को आमंत्रित किया।"

    out = run_complete_book_ai_pipeline(
        bundle,
        transport_fn=_mock_unified_llm,
        unified_single_pass=True,
    )
    # Exactly 1 LLM call per page (2 total instead of 6!)
    assert len(calls) == 2
    assert out["unified_single_pass"] is True
    assert "Vikramaditya" in out["book_bible_terms"]
    assert bundle["step_translation_checked"] is True
    assert bundle["step_grammar_checked"] is True
    assert bundle["step_aligned_to_input"] is True
    assert bundle["step_human_polished"] is True
    # Pre-pipeline snapshot preserved for Before/After diff & 1-click Undo
    assert "यह ध्यान दिया जाना चाहिए कि" in bundle["pages"][0]["pre_pipeline_text"]
    assert "बुद्धिमत्ता से उज्जैन" in bundle["pages"][0]["translated_text"]
