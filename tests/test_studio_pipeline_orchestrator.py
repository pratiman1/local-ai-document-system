"""
tests/test_studio_pipeline_orchestrator.py
------------------------------------------
100% offline verification for the Strict 7-Gate Studio Rework Process Orchestrator:
  - Executes all 7 gates (G1_PREFLIGHT -> G7_PUBLICATION_VERDICT)
  - Emits PASS & publication_ready=True on clean, source-grounded book output
  - Flags G3_FIDELITY_PURITY=FAIL when a page drops a source number
"""

from __future__ import annotations

from unittest.mock import patch

from services.studio_pipeline_orchestrator import run_strict_studio_rework_orchestrator


def test_7gate_orchestrator_passes_clean_book():
    bundle = {
        "source_lang": "eng",
        "target_lang": "hin",
        "pages": [
            {
                "page_number": 1,
                "original_text": "Vikramaditya governed Ujjain in 57 BCE with fairness.",
                "translated_text": "यह ध्यान दिया जाना चाहिए कि विक्रमादित्य ने 57 ईसा पूर्व में उज्जैन पर न्याय से शासन किया।",
            },
            {
                "page_number": 2,
                "original_text": "Vikramaditya welcomed scholars to Ujjain in 57 BCE.",
                "translated_text": "विक्रमादित्य ने 57 ईसा पूर्व में उज्जैन में विद्वानों का स्वागत किया।",
            },
        ],
    }

    def _good_llm(req):
        if "fairness" in req["messages"][-1]["content"]:
            return "विक्रमादित्य ने 57 ईसा पूर्व में उज्जैन पर न्यायपूर्ण शासन किया।"
        return "विक्रमादित्य ने 57 ईसा पूर्व में उज्जैन के दरबार में विद्वानों का स्वागत किया।"

    with patch(
        "services.studio_pipeline_orchestrator.run_book_deliverable_benchmark",
        return_value={"overall_score": 94, "grade": "A+", "grade_label": "Publication Grade", "passed": True},
    ):
        rep = run_strict_studio_rework_orchestrator(
            bundle,
            use_ai_critic=False,
            transport_fn=_good_llm,
        )

    assert len(rep["checklist"]) == 7
    gate_ids = [g["gate_id"] for g in rep["checklist"]]
    assert gate_ids == [
        "G1_PREFLIGHT",
        "G2_UNIFIED_POLISH",
        "G3_FIDELITY_PURITY",
        "G4_AUTO_HEAL",
        "G5_ALIGNMENT",
        "G6_BENCHMARK",
        "G7_PUBLICATION_VERDICT",
    ]
    assert rep["publication_ready"] is True
    assert rep["overall_score"] == 94.0
    assert rep["overall_grade"] == "A+"
    assert "Vikramaditya" in rep["book_bible_terms"]
    assert bundle["studio_rework_checklist"]["publication_ready"] is True


def test_7gate_orchestrator_flags_dropped_source_number():
    bundle = {
        "source_lang": "eng",
        "target_lang": "hin",
        "pages": [
            {
                "page_number": 1,
                "original_text": "In 1947, India gained independence.",
                # Missing '1947' from the draft translation
                "translated_text": "भारत ने ऐतिहासिक स्वतंत्रता प्राप्त की।",
            }
        ],
    }

    with patch(
        "services.studio_pipeline_orchestrator.run_book_deliverable_benchmark",
        return_value={"overall_score": 85, "grade": "A", "grade_label": "Good", "passed": True},
    ):
        rep = run_strict_studio_rework_orchestrator(
            bundle,
            use_ai_critic=False,
            transport_fn=lambda _req: "",
        )

    by_id = {g["gate_id"]: g for g in rep["checklist"]}
    assert by_id["G3_FIDELITY_PURITY"]["status"] == "FAIL"
    assert rep["publication_ready"] is False
    assert 1 in rep["flagged_pages_for_human"]
