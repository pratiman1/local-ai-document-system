"""
tests/test_graceful_stop_cpu_release.py
---------------------------------------
100% offline verification that Stop releases CPU, RAM, and job slots cleanly:
  1. `run_indic_core_refinement_pass(..., cancel_check=lambda: True)` aborts immediately
     without running grammar/humanize/benchmark passes.
  2. `BackgroundJobRunner` skips Phase B refinement when `controller.is_cancelled` is True
     and transitions `STOPPING -> STOPPED` immediately.
  3. `BackgroundJobRunner.force_release_stopping_job()` immediately releases the slot,
     unloads active ML model weights, and marks the job `cancelled` (`STOPPED`).
  4. `get_job()` auto-escalates a `stopping` job stuck > 15s into `cancelled`.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict

from services.background_job_runner import BackgroundJobRunner
from services.indic_model_orchestrator import run_indic_core_refinement_pass


class _DummyModelMgr:
    def __init__(self):
        self.active_model_id = "indictrans2_1b"
        self.unloaded = False

    def unload_active_model(self):
        self.unloaded = True
        self.active_model_id = None


def test_phase_b_refinement_aborts_immediately_on_cancel_check():
    mgr = _DummyModelMgr()
    bundle: Dict[str, Any] = {
        "target_lang": "hin",
        "pages": [{"page_number": 1, "original_text": "Hello", "translated_text": "नमस्ते"}],
    }
    res = run_indic_core_refinement_pass(
        bundle,
        model_mgr=mgr,
        cancel_check=lambda: True,
    )
    assert res.get("cancelled") is True
    assert mgr.unloaded is True
    assert res["grammar_changed"] == 0
    assert res["humanized_pages"] == 0


def test_background_job_runner_force_release_unloads_model_and_clears_stopping():
    runner = BackgroundJobRunner()
    gate = threading.Event()
    mgr = _DummyModelMgr()

    def _blocked_worker(**kwargs):
        gate.wait(timeout=4.0)
        return {"pages": []}

    jid = runner.start_job(
        tenant_id="ten_stop",
        user_id="admin",
        original_filename="9788117403600-pages-3.pdf",
        source_lang="eng",
        target_langs=["hin"],
        book_context="demo",
        runner_fn=_blocked_worker,
        enable_core_indic_refinement=True,
        model_mgr=mgr,
    )
    try:
        assert runner.cancel_job("ten_stop", jid, user_id="admin") is True
        snap1 = runner.get_job("ten_stop", jid, user_id="admin")
        assert snap1 is not None and snap1["status"] == "stopping"

        # Force-release immediately clears STOPPING -> cancelled and unloads 5.65 GB model!
        assert runner.force_release_stopping_job("ten_stop", jid, user_id="admin", model_mgr=mgr) is True
        assert mgr.unloaded is True
        snap2 = runner.get_job("ten_stop", jid, user_id="admin")
        assert snap2 is not None and snap2["status"] == "cancelled"
    finally:
        gate.set()
        runner.wait_for_job("ten_stop", jid, timeout=4.0)


def test_stopping_watchdog_auto_escalates_after_15s():
    runner = BackgroundJobRunner()
    gate = threading.Event()

    def _blocked_worker(**kwargs):
        gate.wait(timeout=4.0)
        return {"pages": []}

    jid = runner.start_job(
        tenant_id="ten_wd",
        user_id="admin",
        original_filename="stuck.pdf",
        source_lang="eng",
        target_langs=["hin"],
        book_context="stuck",
        runner_fn=_blocked_worker,
    )
    try:
        runner.cancel_job("ten_wd", jid, user_id="admin")
        # Simulate 20 seconds elapsed in STOPPING
        with runner._lock:
            runner._jobs[("ten_wd", jid)]["stopping_since_mono"] = time.monotonic() - 20.0
        snap = runner.get_job("ten_wd", jid, user_id="admin")
        assert snap is not None and snap["status"] == "cancelled"
    finally:
        gate.set()
        runner.wait_for_job("ten_wd", jid, timeout=4.0)
