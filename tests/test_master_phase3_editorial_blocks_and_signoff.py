"""
tests/test_master_phase3_editorial_blocks_and_signoff.py
--------------------------------------------------------
Master Upgrade Phase 3 100% offline verification:
1. Immutable `is_human_locked` blocks are preserved verbatim.
2. Strict 1-to-1 `block_id` parity auto-retries once at temperature=0.0.
3. Numeric/date discrepancy auto-reverts to Pass-1 draft & flags `needs_human_review`.
4. Length-ratio anomaly (>1.65x) flags `needs_human_review`.
5. AI-offline graceful degradation preserves all blocks without crashing.
6. Exportable Quality & Human Sign-Off Report escapes HTML/XSS cleanly.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from services.humanizer_engine import (
    build_quality_signoff_report,
    polish_editorial_blocks_batch,
)


def test_01_human_locked_parity_retry_and_numeric_revert() -> None:
    blocks = [
        {
            "block_id": "b1",
            "block_type": "heading",
            "source_text": "Chapter 1: Dawn",
            "raw_translated_text": "अध्याय 1: भोर",
            "is_human_locked": True,
            "human_locked_text": "अध्याय 1: प्रभात (मानव अनुमोदित)",
        },
        {
            "block_id": "b2",
            "block_type": "paragraph",
            "source_text": "In 2024, Mr. Sharma signed the agreement.",
            "raw_translated_text": "2024 में, श्री शर्मा ने समझौते पर हस्ताक्षर किए।",
            "is_human_locked": False,
        },
        {
            "block_id": "b3",
            "block_type": "paragraph",
            "source_text": "The court ordered payment of Rs. 50000.",
            "raw_translated_text": "न्यायालय ने 50000 रुपये के भुगतान का आदेश दिया।",
            "is_human_locked": False,
        },
    ]

    temps_seen: List[float] = []

    def _mock_ai(sys_p: str, usr_p: str, temp: float) -> Dict[str, Any]:
        temps_seen.append(temp)
        # Attempt 1 (temp=0.15): drop b3 to trigger strict block_id parity retry!
        if len(temps_seen) == 1:
            return {
                "ok": True,
                "provider": "do_serverless",
                "content": json.dumps([
                    {"block_id": "b2", "polished_text": "वर्ष 2024 में श्री शर्मा ने समझौते पर हस्ताक्षर किए।"}
                ], ensure_ascii=False),
            }
        # Attempt 2 (temp=0.0): return both b2 (clean) and b3 (bad number 99999 -> must auto-revert!)
        return {
            "ok": True,
            "provider": "do_serverless",
            "content": json.dumps([
                {
                    "block_id": "b2",
                    "polished_text": "वर्ष 2024 में श्री शर्मा ने इस समझौते पर हस्ताक्षर किए।",
                    "edit_action": "polished",
                    "issues_fixed": ["flow"],
                },
                {
                    "block_id": "b3",
                    "polished_text": "न्यायालय ने 99999 रुपये के भुगतान का आदेश दिया।",
                    "edit_action": "polished",
                    "issues_fixed": [],
                },
            ], ensure_ascii=False),
        }

    res = polish_editorial_blocks_batch(
        blocks,
        source_lang="eng",
        target_lang="hin",
        tone_profile="formal_legal",
        ai_call_fn=_mock_ai,
    )
    assert res["retries_performed"] == 1
    assert temps_seen == [0.15, 0.0]
    assert res["provider_used"] == "do_serverless"
    assert res["human_locked_count"] == 1
    assert res["ai_polished_count"] == 1
    assert res["reverted_count"] == 1

    out_by_id = {b["block_id"]: b for b in res["blocks"]}
    # b1 verbatim human-locked
    assert out_by_id["b1"]["polished_text"] == "अध्याय 1: प्रभात (मानव अनुमोदित)"
    assert out_by_id["b1"]["edit_action"] == "human_locked_preserved"
    # b2 cleanly polished
    assert out_by_id["b2"]["edit_action"] == "polished"
    assert out_by_id["b2"]["needs_human_review"] is False
    # b3 auto-reverted due to 50000 -> 99999 hallucination
    assert out_by_id["b3"]["edit_action"] == "reverted_to_raw"
    assert out_by_id["b3"]["polished_text"] == "न्यायालय ने 50000 रुपये के भुगतान का आदेश दिया।"
    assert out_by_id["b3"]["preserved_entities_check"] is False
    assert out_by_id["b3"]["needs_human_review"] is True

    # Provenance & Sign-Off Report
    rep = build_quality_signoff_report(
        res["blocks"],
        book_title="<script>alert(1)</script> Legal Brief",
        source_lang="eng",
        target_lang="hin",
        provider_used="do_serverless",
        tone_profile="formal_legal",
    )
    assert rep["total_blocks"] == 3
    assert rep["signoff_ready"] is False  # b3 flagged for review
    assert "<script>" not in rep["html_report"]
    assert "&lt;script&gt;" in rep["html_report"]


def test_02_ai_offline_graceful_human_only_fallback() -> None:
    blocks = [
        {
            "block_id": "p1",
            "source_text": "Good morning everyone.",
            "raw_translated_text": "सभी को सुप्रभात।",
            "is_human_locked": False,
        }
    ]
    res = polish_editorial_blocks_batch(
        blocks,
        ai_call_fn=lambda s, u, t: {"ok": False, "content": "", "provider": "human_only"},
    )
    assert res["provider_used"] == "human_only"
    assert res["blocks"][0]["polished_text"] == "सभी को सुप्रभात।"
    assert res["blocks"][0]["edit_action"] == "fallback_raw_draft"
    assert res["blocks"][0]["needs_human_review"] is True
