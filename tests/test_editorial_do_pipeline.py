"""
tests/test_editorial_do_pipeline.py
-----------------------------------
100% offline verification for the DigitalOcean AI-powered Decision-Centric 6-Stage
AI Correction & Editorial Studio pipeline.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

from services.book_quality_benchmark import run_book_deliverable_benchmark
from services.editorial_studio import (
    EDITORIAL_BENCHMARK_TARGETS,
    compute_editorial_pipeline_state,
    find_improvement_opportunities,
    improve_flagged_segments_with_ai,
    improve_segment_with_do_ai,
    segments_to_benchmark_bundle,
)
from services.runtime_secrets import RuntimeSecretsService
from services.admin_vault import AdminCredentialVault


class _AdminActor:
    id = 1
    username = "admin"
    role = "admin"


def test_runtime_secrets_lists_do_models_and_prefers_do_inference(tmp_path, monkeypatch):
    # This test checks provider routing, not attribution: allow a paid call with no signed-in user in server mode.
    monkeypatch.setenv("LOCALAI_ALLOW_UNATTRIBUTED_AI", "1")
    vault = AdminCredentialVault(db_path=tmp_path / "vault.db", master_key_path=tmp_path / "vault.key")
    rts = RuntimeSecretsService(vault=vault)
    actor = _AdminActor()
    rts.save_credential(
        actor,
        key_name="do_model_access_key",
        value="do_test_key_1234567890",
        is_enabled=True,
        metadata={"available_models": ["llama3.3-instruct-70b", "deepseek-r1-distill-llama-70b"]},
    )
    rts.save_credential(actor, key_name="do_polish_model", value="llama3.3-instruct-70b", is_enabled=True)
    # Even if priority has ollama first, prefer_do_inference=True must route to DO first
    rts.set_provider_priority(actor, ["ollama", "do_inference", "human_only"])

    models = rts.get_available_do_models()
    assert "llama3.3-instruct-70b" in models
    assert "deepseek-r1-distill-llama-70b" in models

    seen_urls = []

    def _mock_post(url, headers, payload):
        seen_urls.append((url, payload["model"]))
        return "यह एक स्वाभाविक मानव-अनुवादित वाक्य है।"

    res = rts.call_active_ai_polisher(
        system_prompt="Polish",
        user_prompt="Draft",
        preferred_model="deepseek-r1-distill-llama-70b",
        prefer_do_inference=True,
        transport_fn=_mock_post,
    )
    assert res["provider"] == "do_inference"
    assert res["model"] == "deepseek-r1-distill-llama-70b"
    assert seen_urls[0][0].endswith("/chat/completions")


def test_deterministic_6_stage_pipeline_transitions_from_setup_to_publish():
    # Stage 1: Empty -> setup
    st1 = compute_editorial_pipeline_state([], [], {}, "Editor A", None)
    assert st1["recommended_stage"] == "setup"
    assert st1["can_publish"] is False

    # Stage 2: Untranslated segment -> correct
    segs = [
        {"id": "ch01_p001", "chapter": 1, "source": "In 1947, India began a new era.", "target": "", "status": "pending", "edited": False},
    ]
    st2 = compute_editorial_pipeline_state(segs, [], {1: {"read_aloud": False}}, "Editor A", None)
    assert st2["recommended_stage"] == "correct"

    # Stage 3: Glossary failed -> glossary
    segs[0]["target"] = "1947 में भारत ने एक नया युग शुरू किया।"
    segs[0]["status"] = "failed"
    st3 = compute_editorial_pipeline_state(segs, [{"source_term": "India", "target_term": "हिंदुस्तान"}], {1: {"read_aloud": False}}, "Editor A", None)
    assert st3["recommended_stage"] == "glossary"

    # Stage 4: Not read aloud -> review
    segs[0]["status"] = "edited"
    segs[0]["edited"] = True
    st4 = compute_editorial_pipeline_state(segs, [], {1: {"read_aloud": False}}, "Editor A", None)
    assert st4["recommended_stage"] == "review"

    # Stage 5: Read aloud done, benchmark not run -> benchmark
    st5 = compute_editorial_pipeline_state(segs, [], {1: {"read_aloud": True}}, "Editor A", None)
    assert st5["recommended_stage"] == "benchmark"

    # Stage 6: Benchmark passed -> publish
    bm_rep = run_book_deliverable_benchmark(
        segments_to_benchmark_bundle(segs, target_lang="hin"),
        use_ai_critic=False,
        pass_threshold=EDITORIAL_BENCHMARK_TARGETS["overall_score"],
    )
    assert bm_rep["passed"] is True
    st6 = compute_editorial_pipeline_state(segs, [], {1: {"read_aloud": True}}, "Editor A", bm_rep)
    assert st6["recommended_stage"] == "publish"
    assert st6["can_publish"] is True


def test_chances_to_improve_and_do_ai_auto_improvement_loop():
    segs = [
        {
            "id": "ch01_p001",
            "chapter": 1,
            "source": "In 1947, 12 villages celebrated the harvest together.",
            "target": "गाँवों ने harvest का उत्सव द्वारा किया गया था।",
            "status": "translated",
            "edited": False,
        }
    ]
    opps = find_improvement_opportunities(segs, [], target_lang="hin")
    cats = {o["category"] for o in opps}
    assert "Numbers" in cats
    assert "Leaked Source Words" in cats
    assert "Robotic / MT Calque" in cats

    def _mock_do_ai(sys_p, user_p, temp):
        return "1947 में 12 गाँवों ने मिलकर फसल का उत्सव मनाया।"

    res = improve_flagged_segments_with_ai(
        segs,
        target_lang="hin",
        glossary=[],
        preferred_model="llama3.3-instruct-70b",
        transport_fn=_mock_do_ai,
    )
    assert res["improved_count"] == 1
    assert "1947" in res["segments"][0]["target"]
    assert "12" in res["segments"][0]["target"]

    # Re-scan opportunities: should be 0 now!
    opps_after = find_improvement_opportunities(res["segments"], [], target_lang="hin")
    assert opps_after == []

    # Benchmark should now pass cleanly
    bm = run_book_deliverable_benchmark(
        segments_to_benchmark_bundle(res["segments"], target_lang="hin"),
        use_ai_critic=False,
    )
    assert bm["passed"] is True


def test_safety_guard_blocks_numeric_drift_in_do_ai_improvement():
    seg = {
        "id": "ch01_p002",
        "chapter": 1,
        "source": "The treaty was signed in 1950 by 24 delegates.",
        "target": "संधि पर 1950 में 24 प्रतिनिधियों ने हस्ताक्षर किए।",
        "status": "translated",
        "edited": False,
    }
    res = improve_segment_with_do_ai(
        seg,
        target_lang="hin",
        transport_fn=lambda s, u, t: "संधि पर 1999 में 10 प्रतिनिधियों ने हस्ताक्षर किए।",
    )
    assert res["changed"] is False
    assert "number mismatch" in res["error"].lower()
    assert "1950" in res["segment"]["target"]


def test_editorial_modules_are_100_percent_headless():
    for rel in ("services/editorial_studio.py", "services/editorial_studio_ui.py", "services/book_quality_benchmark.py"):
        tree = ast.parse(Path(rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("PySide6", "ui."))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith(("PySide6", "ui."))
