"""
tests/test_ai_alignment_and_grammar_inspector.py
------------------------------------------------
100% offline tests for the Dedicated AI Input-Alignment Engine, Alignment Parity
Scoring, Interactive Grammar Re-Run & Benchmark (`services/ai_alignment_engine.py`).
"""

from __future__ import annotations

import ast
from pathlib import Path

from services.ai_alignment_engine import (
    ai_align_page_to_input,
    extract_input_layout_blueprint,
    run_grammar_check_and_benchmark,
    score_alignment_parity,
)


def test_input_layout_blueprint_and_parity_detect_mismatches():
    orig = (
        "Chapter 1: Dawn of Freedom\n\n"
        "In 1947, India began a new journey across 12 provinces.\n\n"
        "- First milestone achieved.\n"
        "- Second milestone achieved.\n"
        "- Third milestone achieved."
    )
    collapsed_out = "अध्याय 1: स्वतंत्रता का प्रभात 1947 में भारत ने 12 प्रांतों में नई यात्रा शुरू की। पहला मील का पत्थर। दूसरा। तीसरा।"

    bp = extract_input_layout_blueprint(orig, target_lang="hin")
    assert bp["paragraph_count"] == 3
    assert bp["heading_count"] >= 1
    assert bp["bullet_lines"] == 3
    assert bp["direction"] == "ltr"

    parity = score_alignment_parity(orig, collapsed_out, target_lang="hin", current_alignment="left")
    assert parity["parity_score"] < 70
    assert len(parity["mismatches"]) >= 2

    # Urdu RTL check
    bp_ur = extract_input_layout_blueprint(orig, target_lang="urd")
    assert bp_ur["direction"] == "rtl"
    assert bp_ur["recommended_alignment"] == "right"


def test_ai_align_page_to_input_improves_parity_and_guards_numbers():
    orig = (
        "Chapter 1: Dawn\n\n"
        "In 1947, India began a new era.\n\n"
        "By 1950, over 500 libraries were built."
    )
    collapsed_out = "अध्याय 1: प्रभात 1947 में भारत ने नया युग शुरू किया। 1950 तक 500 से अधिक पुस्तकालय बने।"

    def _mock_aligner(payload):
        return (
            "अध्याय 1: प्रभात\n\n"
            "1947 में भारत ने नया युग शुरू किया।\n\n"
            "1950 तक 500 से अधिक पुस्तकालय बने।"
        )

    res = ai_align_page_to_input(
        orig,
        collapsed_out,
        target_lang="hin",
        current_alignment="left",
        model_name="qwen2.5:3b-instruct",
        transport_fn=_mock_aligner,
    )
    assert res["used_ai"] is True
    assert res["after_parity_score"] > res["before_parity_score"]
    assert res["after_parity_score"] >= 95
    assert res["recommended_alignment"] == "justify"

    # Numeric drift must be blocked and fall back safely to deterministic mirror
    res_bad = ai_align_page_to_input(
        orig,
        collapsed_out,
        target_lang="hin",
        current_alignment="left",
        model_name="qwen2.5:3b-instruct",
        transport_fn=lambda p: "अध्याय 1\n\n1999 में नया युग।\n\n2020 में 10 पुस्तकालय।",
    )
    assert res_bad["used_ai"] is False
    assert "1947" in res_bad["aligned_text"]
    assert "500" in res_bad["aligned_text"]


def test_run_grammar_check_and_benchmark_returns_before_after_delta():
    orig = "In 1947, the service was very good across 12 centers."
    bad_hi = "1947 में 12 केंद्रों पर सेवा बहुत अच्छा है . और और लोग खुश थे"

    def _mock_grammar(payload):
        return "1947 में 12 केंद्रों पर सेवा बहुत अच्छी थी और लोग प्रसन्न थे।"

    res = run_grammar_check_and_benchmark(
        orig,
        bad_hi,
        target_lang="hin",
        model_name="qwen2.5:3b-instruct",
        page_number=1,
        transport_fn=_mock_grammar,
    )
    assert res["changed"] is True
    assert res["used_ai"] is True
    assert res["after_score"] >= res["before_score"]
    assert res["missing_numbers_after"] == []
    assert "<ins" in res["diff_html"] or "<del" in res["diff_html"]


def test_alignment_modules_are_100_percent_headless():
    for rel in ("services/ai_alignment_engine.py", "services/alignment_viewer_ui.py"):
        tree = ast.parse(Path(rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("PySide6", "ui."))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith(("PySide6", "ui."))
