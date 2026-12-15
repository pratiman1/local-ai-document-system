"""
tests/test_studio_background_pipeline.py
----------------------------------------
100% offline verification for durable Page Editing Studio background AI pipeline:
  - Registers real background worker in ThreadRegistry + BackgroundJobRunner + DurableJobStore
  - Survives tab switches and seamlessly re-attaches via find_active_or_completed_studio_job
  - Applies refined pages, step flags, and benchmark back into active_bundle
"""

from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import patch

from services.background_job_runner import BackgroundJobRunner
from services.durable_job_store import DurableJobStore
from services.studio_background_pipeline import (
    apply_completed_studio_job_to_bundle,
    find_active_or_completed_studio_job,
    launch_studio_ai_background_job,
)
from services.thread_manager import ThreadMonitorRegistry


def _sample_bundle() -> dict:
    return {
        "original_filename": "9781839260254-5-15_guj_exact_validated.pdf",
        "book_context": "9781839260254-5-15",
        "source_lang": "eng",
        "target_lang": "guj",
        "pages": [
            {"page_number": i, "original_text": f"Source page {i}", "translated_text": f"Raw page {i}"}
            for i in range(1, 6)
        ],
    }


def test_studio_all4_runs_in_background_and_visible_in_thread_registry(tmp_path: Path):
    store = DurableJobStore(db_path=tmp_path / "durable.db", artifacts_root=tmp_path / "artifacts")
    runner = BackgroundJobRunner(store_dir=tmp_path / "store", durable_store=store)
    treg = ThreadMonitorRegistry()
    bundle = _sample_bundle()

    def _fake_all4(work_b, *, progress_cb=None, **_kw):
        if progress_cb:
            progress_cb(0.5, "Step 2/4: Grammar on Page 3/5...")
        for pg in work_b["pages"]:
            pg["translated_text"] = f"Polished {pg['page_number']}"
            pg["approved"] = True
        work_b["step_translation_checked"] = True
        work_b["step_grammar_checked"] = True
        work_b["step_aligned_to_input"] = True
        work_b["step_human_polished"] = True
        return {
            "step1_translation": {"improved_pages": 5},
            "step2_grammar": {"changed_pages": 5},
            "step3_alignment": {"alignment_applied": "justify"},
            "step4_humanize": {"polished_pages": 5},
        }

    def _fake_bm(work_b, *, progress_cb=None, **_kw):
        if progress_cb:
            progress_cb(1.0, "Benchmark complete")
        return {"overall_score": 94, "grade": "A+", "grade_label": "Publication Grade", "passed": True}

    with patch("services.studio_pipeline_orchestrator.run_complete_book_ai_pipeline", side_effect=_fake_all4), \
         patch("services.studio_pipeline_orchestrator.run_book_deliverable_benchmark", side_effect=_fake_bm):
        jid = launch_studio_ai_background_job(
            bg_runner=runner,
            thread_registry=treg,
            tenant_id="ten_st",
            user_id="usr_st",
            active_bundle=bundle,
            action="all4",
            model_name="qwen2.5:1.5b-instruct",
            book_title=bundle["original_filename"],
            target_lang="guj",
        )
        for _ in range(80):
            snap = find_active_or_completed_studio_job(
                runner, tenant_id="ten_st", user_id="usr_st", tracked_job_id=jid
            )
            if snap and snap["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)

    # Verify visible in ThreadMonitorRegistry (powers Threads & System Monitor!)
    threads = treg.list_threads(include_all=True)
    assert len(threads) >= 1

    # Verify DurableJobStore tracked all 5 pages
    d_row = store.get_job(job_id=jid, user_id="usr_st", tenant_id="ten_st")
    assert d_row is not None
    assert int(d_row["total_units"]) == 5

    # Apply completed result back into bundle
    final_snap = find_active_or_completed_studio_job(
        runner, tenant_id="ten_st", user_id="usr_st", tracked_job_id=jid
    )
    assert final_snap is not None
    assert final_snap["status"] == "completed"
    meta = apply_completed_studio_job_to_bundle(bundle, final_snap)
    assert meta is not None
    assert meta["action_code"] == "all4"
    assert bundle["step_human_polished"] is True
    assert bundle["pages"][0]["translated_text"] == "Polished 1"


def test_studio_single_step_grammar_background_job(tmp_path: Path):
    runner = BackgroundJobRunner(store_dir=tmp_path / "store")
    treg = ThreadMonitorRegistry()
    bundle = _sample_bundle()

    def _fake_gram(work_b, *, progress_cb=None, **_kw):
        if progress_cb:
            progress_cb(5, 5, "Grammar checked 5/5")
        return {"total_pages": 5, "changed_pages": 3, "llm_pages": 3, "fallback_pages": 2}

    with patch("services.studio_background_pipeline.fix_grammar_entire_book", side_effect=_fake_gram):
        jid = launch_studio_ai_background_job(
            bg_runner=runner,
            thread_registry=treg,
            tenant_id="ten_g",
            user_id="usr_g",
            active_bundle=bundle,
            action="grammar",
            book_title=bundle["original_filename"],
            target_lang="guj",
        )
        for _ in range(80):
            snap = runner.get_job("ten_g", jid, user_id="usr_g")
            if snap and snap["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)

    snap = runner.get_job("ten_g", jid, user_id="usr_g")
    assert snap is not None
    assert snap["status"] == "completed"
    meta = apply_completed_studio_job_to_bundle(bundle, snap)
    assert meta is not None
    assert meta["action_code"] == "grammar"
    assert bundle["step_grammar_checked"] is True
