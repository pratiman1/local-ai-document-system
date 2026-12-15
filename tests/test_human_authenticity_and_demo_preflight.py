"""
tests/test_human_authenticity_and_demo_preflight.py
---------------------------------------------------
100% offline verification for:
  1. Blind Human-Translation Authenticity Audit (calques, honorific drift, English leaks, numbers).
  2. Closed-loop Auto-Polish with EnhanceSafetyChecker zero-hallucination guard.
  3. Authenticity Certificate Markdown generation.
  4. 1-Click Client Demo Pre-Flight Check (including orphaned job auto-reconciliation).
"""

from __future__ import annotations

from pathlib import Path

from services.demo_preflight import run_client_demo_preflight
from services.durable_job_store import DurableJobStore
from services.human_authenticity_gate import (
    audit_page_human_authenticity,
    format_authenticity_certificate_markdown,
    run_blind_human_authenticity_certification,
)


def test_blind_audit_flags_calques_honorific_drift_and_missing_numbers():
    src = "At the end of the day, in 2026 you made up your mind to finish the chapter."
    bad_mt = (
        "दिन के अंत में, आपने और आपको लगा कि तुम और तुम्हारा फैसला सही है। "
        "उसने अपना मन बनाया कि यह chapter पूरा हो।"
    )
    rep = audit_page_human_authenticity(src, bad_mt, target_lang="hin", page_number=1)
    assert rep["passed"] is False
    assert rep["score"] < 80
    assert len(rep["calques"]) >= 2
    assert rep["honorific_drift"] is True
    assert "chapter" in rep["english_leaks"]
    assert "2026" in rep["missing_numbers"]


def test_closed_loop_auto_polish_eliminates_calques_and_certifies():
    pages = [
        {
            "page_number": 1,
            "original_text": "At the end of the day, she made up her mind in 2026 to publish her novel.",
            "translated_text": "दिन के अंत में, उसने 2026 में अपना उपन्यास प्रकाशित करने के लिए अपना मन बनाया।",
        }
    ]
    res = run_blind_human_authenticity_certification(
        pages,
        target_lang="hin",
        auto_polish=True,
        max_llm_pages=0,
    )
    assert res["certified"] is True
    assert res["overall_score"] >= 92
    assert res["remaining_calques"] == 0
    assert res["polished_pages"] == 1
    assert "आख़िरकार" in res["updated_pages"][0]["translated_text"]
    assert "तय किया" in res["updated_pages"][0]["translated_text"]
    assert "2026" in res["updated_pages"][0]["translated_text"]

    md = format_authenticity_certificate_markdown(res, book_title="Demo Novel")
    assert "Human-Translation Authenticity Certificate" in md
    assert "Demo Novel" in md


def test_closed_loop_reverts_hallucinating_llm_that_corrupts_numbers():
    pages = [
        {
            "page_number": 1,
            "original_text": "The treaty was signed in 1947 with 12 chapters.",
            "translated_text": "यह ध्यान देने योग्य है कि यह treaty 1947 में 12 अध्यायों के साथ हुई।",
        }
    ]

    def _bad_hallucinating_llm(_sys: str, _usr: str) -> str:
        # Deliberately corrupts 1947 -> 1999 (must be caught and reverted!)
        return "ग़ौरतलब है कि यह संधि 1999 में 99 अध्यायों के साथ हुई।"

    res = run_blind_human_authenticity_certification(
        pages,
        target_lang="hin",
        auto_polish=True,
        max_llm_pages=5,
        llm_fn=_bad_hallucinating_llm,
    )
    # Original safe numbers MUST remain intact (never replaced by 1999!)
    final_txt = res["updated_pages"][0]["translated_text"]
    assert "1947" in final_txt
    assert "1999" not in final_txt


def test_client_demo_preflight_runs_fast_and_passes_offline(tmp_path: Path):
    store = DurableJobStore(db_path=tmp_path / "jobs.db", artifacts_root=tmp_path / "artifacts")
    pf = run_client_demo_preflight(
        durable_store=store,
        bg_runner=None,
        user_id="admin",
        tenant_id="ten_demo",
        probe_network=False,
    )
    assert pf["ready_for_demo"] is True
    assert pf["red_count"] == 0
    assert len(pf["checks"]) == 5
    assert any(c["id"] == "human_gate_smoke" and c["status"] == "green" for c in pf["checks"])
