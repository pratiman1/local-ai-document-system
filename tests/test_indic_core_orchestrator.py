"""
tests/test_indic_core_orchestrator.py
-------------------------------------
100% offline verification for Metadata-Driven Automatic Offline Indian-Language
Model Loading & 2-Phase Sequential RAM Handoff Refinement (`services/indic_model_orchestrator.py`).
"""

from __future__ import annotations

import ast
from pathlib import Path

from services.book_metadata_scanner import scan_uploaded_book_metadata
from services.indic_model_orchestrator import (
    plan_indian_language_core_models,
    run_indic_core_refinement_pass,
)


class _DummyModelMgr:
    def __init__(self, active_id: str) -> None:
        self.active_model_id = active_id
        self.unloaded = []

    def unload_active_model(self):
        self.unloaded.append(self.active_model_id)
        self.active_model_id = None


def test_metadata_scanner_extracts_alignment_domain_script_and_ram_tier():
    legal_txt = (
        "IN THE HON'BLE HIGH COURT OF JUDICATURE\n"
        "Petitioner vs Respondent\n"
        "Affidavit filed under Section 138 along with FIR copy and Vakalatnama."
    ).encode("utf-8")
    meta_leg = scan_uploaded_book_metadata(legal_txt, "petition.txt")
    assert meta_leg["content_domain"] == "legal_official"
    assert meta_leg["dominant_alignment"] == "justify"
    assert meta_leg["indic_script_profile"] == "Latin"
    assert meta_leg["recommended_ram_tier"] == "full_literary"

    hindi_txt = "अध्याय 1: भारत का प्राचीन इतिहास और संस्कृति बहुत समृद्ध रही है।".encode("utf-8")
    meta_hi = scan_uploaded_book_metadata(hindi_txt, "bharat_itihas.txt")
    assert meta_hi["indic_script_profile"] == "Devanagari"


def test_plan_indian_language_core_models_adapts_alignment_and_ram_tier(tmp_path):
    # Long 80-page book -> vps_light -> qwen2.5:1.5b-instruct
    long_meta = {
        "source_lang": "eng",
        "page_count": 80,
        "content_domain": "literary_book",
        "dominant_alignment": "justify",
        "recommended_ram_tier": "vps_light",
        "indic_script_profile": "Latin",
    }
    p_long = plan_indian_language_core_models(
        long_meta, source_lang="eng", target_langs=["hin"], models_root=tmp_path, probe_ollama=False
    )
    assert p_long["is_indian_language_job"] is True
    assert p_long["grammar_model_name"] == "qwen2.5:1.5b-instruct"
    assert p_long["dominant_alignment"] == "justify"

    # Urdu target -> forces right alignment
    p_urd = plan_indian_language_core_models(
        {"source_lang": "eng", "page_count": 10, "content_domain": "literary_book"},
        source_lang="eng",
        target_langs=["urd"],
        models_root=tmp_path,
        probe_ollama=False,
    )
    assert p_urd["dominant_alignment"] == "right"
    assert p_urd["grammar_model_name"] == "qwen2.5:3b-instruct"


def test_core_refinement_unloads_translator_ram_and_achieves_passing_benchmark():
    mgr = _DummyModelMgr("indictrans2")
    bundle = {
        "target_lang": "hin",
        "source_lang": "eng",
        "pages": [
            {
                "page_number": 1,
                "original_text": "In 1947, India began a new chapter. People across 12 villages shared stories of hope.",
                "translated_text": "1947 में भारत ने एक नया अध्याय शुरू किया गया था। 12 गाँवों के लोगों ने आशा की कहानियाँ साझा कीं।",
            }
        ],
    }

    def _mock_llm(payload):
        return "1947 में भारत ने एक नया अध्याय शुरू किया। 12 गाँवों के लोगों ने मिलकर आशा और साहस की कहानियाँ साझा कीं।"

    res = run_indic_core_refinement_pass(
        bundle,
        model_mgr=mgr,
        grammar_model_name="qwen2.5:3b-instruct",
        dominant_alignment="justify",
        transport_fn=_mock_llm,
    )

    # Translator MUST be unloaded before grammar/humanize runs (4 GB VPS safety!)
    assert res["unloaded_translator"] == "indictrans2"
    assert mgr.active_model_id is None
    assert mgr.unloaded == ["indictrans2"]

    assert res["alignment_applied"] == "justify"
    assert bundle["pages"][0]["alignment"] == "justify"
    assert bundle["pages"][0]["approved"] is True
    assert bundle["step_grammar_checked"] is True
    assert bundle["step_aligned_to_input"] is True
    assert bundle["step_human_polished"] is True
    assert res["benchmark_passed"] is True
    assert res["benchmark_score"] >= 85
    assert "benchmark_report" in bundle


def test_indic_orchestrator_is_100_percent_headless():
    tree = ast.parse(Path("services/indic_model_orchestrator.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("PySide6", "ui."))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith(("PySide6", "ui."))
