"""
tests/test_book_quality_benchmark.py
------------------------------------
100% offline unit tests for the Deliverable-Aware Input-vs-Output Book Translation
Benchmark & Pre-Viewer Quality Gate (`services/book_quality_benchmark.py`).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

from services.book_quality_benchmark import (
    analyze_page_word_readability,
    auto_fix_flagged_benchmark_pages,
    run_book_deliverable_benchmark,
)


def _human_grade_bundle():
    return {
        "target_lang": "hin",
        "source_lang": "eng",
        "step_translation_checked": True,
        "step_grammar_checked": True,
        "step_aligned_to_input": True,
        "step_human_polished": True,
        "pages": [
            {
                "page_number": 1,
                "original_text": (
                    "In 1947, India began a new chapter. The morning sun rose gently over the valley.\n\n"
                    "People gathered in the courtyard to share stories of courage, hope, and resilience across 12 villages."
                ),
                "translated_text": (
                    "1947 में भारत ने एक नया अध्याय शुरू किया। सुबह की धूप घाटी पर कोमलता से बिखर गई।\n\n"
                    "आँगन में लोग इकट्ठा हुए और 12 गाँवों में साहस, आशा और धैर्य की कहानियाँ साझा करने लगे।"
                ),
            },
            {
                "page_number": 2,
                "original_text": (
                    "Knowledge grows when shared freely. Every reader discovers a quiet spark within.\n\n"
                    "By 1950, the library held over 500 manuscripts written with care."
                ),
                "translated_text": (
                    "ज्ञान बाँटने से बढ़ता है। हर पाठक के भीतर एक शांत ज्योति जगती है।\n\n"
                    "1950 तक इस पुस्तकालय में बड़े जतन से लिखी 500 से अधिक पांडुलिपियाँ सहेजी जा चुकी थीं।"
                ),
            },
        ],
    }


def test_human_grade_book_passes_benchmark_and_deliverables():
    bundle = _human_grade_bundle()
    report = run_book_deliverable_benchmark(bundle, use_ai_critic=False)

    assert report["passed"] is True
    assert report["overall_score"] >= 85
    assert report["grade"] in ("A", "A+")
    assert report["flagged_page_numbers"] == []
    assert all(d["passed"] for d in report["deliverables"])
    assert bundle["benchmark_report"] is report


def test_flawed_page_catches_leaks_missing_numbers_duplicates_and_calques():
    rep = analyze_page_word_readability(
        source_text="In 1947, the committee approved 250 schools in the district.",
        translated_text="समिति ने जिले में schools approved और और द्वारा किया गया था।",
        target_lang="hin",
        page_number=3,
    )
    assert rep["needs_fix"] is True
    assert "1947" in rep["missing_numbers"]
    assert "250" in rep["missing_numbers"]
    assert "schools" in rep["leaked_words"]
    assert "और" in rep["duplicate_words"]
    assert len(rep["critical_issues"]) >= 1

    bundle = {
        "target_lang": "hin",
        "step_translation_checked": True,
        "step_grammar_checked": True,
        "step_aligned_to_input": True,
        "step_human_polished": True,
        "pages": [
            {
                "page_number": 1,
                "original_text": "In 1947, the committee approved 250 schools in the district.",
                "translated_text": "समिति ने जिले में schools approved और और द्वारा किया गया था।",
            },
            {
                "page_number": 2,
                "original_text": "This page was never translated at all.",
                "translated_text": "",
            },
        ],
    }
    full = run_book_deliverable_benchmark(bundle, use_ai_critic=False)
    assert full["passed"] is False
    assert 1 in full["flagged_page_numbers"]
    assert 2 in full["flagged_page_numbers"]
    assert len(full["mt_calques"]) >= 1


def test_ai_model_critic_blends_score_and_surfaces_editor_verdict():
    bundle = _human_grade_bundle()

    def _mock_critic(payload):
        return json.dumps({
            "model_overall_score": 94,
            "human_likeness_score": 96,
            "meaning_fidelity_score": 93,
            "verdict": "Human-Grade Ready",
            "editor_summary": "Natural literary Hindi flow with exact numeric fidelity.",
            "flagged_notes": ["Page 2: Consider 'सहेजी गई थीं' for even smoother cadence."],
        })

    report = run_book_deliverable_benchmark(
        bundle,
        model_name="qwen2.5:3b-instruct",
        use_ai_critic=True,
        transport_fn=_mock_critic,
    )
    assert report["ai_critic"]["used_ai"] is True
    assert report["ai_critic"]["model_overall_score"] == 94
    assert report["ai_critic"]["verdict"] == "Human-Grade Ready"
    assert len(report["ai_critic"]["flagged_notes"]) == 1
    assert report["passed"] is True


def test_auto_fix_flagged_pages_heals_book_and_improves_score():
    bundle = {
        "target_lang": "hin",
        "source_lang": "eng",
        "step_translation_checked": True,
        "step_grammar_checked": True,
        "step_aligned_to_input": True,
        "step_human_polished": True,
        "pages": [
            {
                "page_number": 1,
                "original_text": "In 1947, India began a new chapter with 12 villages.",
                "translated_text": "भारत ने नए chapter की शुरुआत की।",
            }
        ],
    }

    before = run_book_deliverable_benchmark(bundle, use_ai_critic=False)
    assert before["passed"] is False
    assert before["flagged_page_numbers"] == [1]

    def _mock_heal(payload):
        sys_p = str(payload.get("messages", [{}])[0].get("content", ""))
        if "Benchmark Judge" in sys_p:
            return json.dumps({
                "model_overall_score": 92,
                "human_likeness_score": 93,
                "meaning_fidelity_score": 94,
                "verdict": "Human-Grade Ready",
                "editor_summary": "All numbers preserved and prose reads naturally.",
                "flagged_notes": [],
            })
        return "1947 में भारत ने 12 गाँवों के साथ एक नया अध्याय शुरू किया।"

    res = auto_fix_flagged_benchmark_pages(
        bundle,
        model_name="qwen2.5:3b-instruct",
        use_ai_critic=True,
        transport_fn=_mock_heal,
    )
    assert res["fixed_pages"] == 1
    assert res["after_score"] > res["before_score"]
    assert res["report"]["passed"] is True


def test_benchmark_module_is_100_percent_headless():
    src = Path("services/book_quality_benchmark.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("PySide6", "ui."))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith(("PySide6", "ui."))


def test_ai_critic_defaults_to_qwen38_max_not_llama33(monkeypatch):
    from services import book_quality_benchmark as bqb
    from services import runtime_secrets

    class _DummySecrets:
        def get_active_ai_subsystem_summary(self):
            return {"do_inference_configured": True, "do_polish_model": ""}

    monkeypatch.setattr(runtime_secrets, "get_runtime_secrets_service", lambda: _DummySecrets())
    seen_models = []

    def _mock_critic(payload):
        seen_models.append(payload.get("model"))
        return json.dumps({
            "model_overall_score": 90,
            "human_likeness_score": 90,
            "meaning_fidelity_score": 90,
            "verdict": "Human-Grade Ready",
            "editor_summary": "Good.",
            "flagged_notes": [],
        })

    bundle = _human_grade_bundle()
    res = bqb.run_book_deliverable_benchmark(bundle, model_name="", use_ai_critic=True, transport_fn=_mock_critic)
    ai_rev = res.get("ai_critic") or {}
    assert ai_rev.get("model") == "qwen3.8-max"
    assert "llama3.3-70b-instruct" not in json.dumps(ai_rev)
