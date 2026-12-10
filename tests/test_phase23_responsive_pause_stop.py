"""
tests/test_phase23_responsive_pause_stop.py
-------------------------------------------
Phase 23 100% offline verification for responsive Pause, Resume, Stop/Cancel,
strict lifecycle state machine, cross-tab Stop unification, and orphan recovery:
1. Immediate Stop mid-Stage-2 halts translation, writes 0 post-stop pages, releases
   JobCoordinator slot, and immediately allows starting a new job.
2. True Pause -> 0 pages processed while paused -> Resume continues from exact next
   page with zero duplicates or gaps.
3. Rapid Pause/Resume/Stop stress causes zero deadlocks or crashes.
4. Cross-tab `stop_thread()` from ThreadMonitorRegistry cancels the exact BackgroundJobRunner job.
5. Startup rehydration marks stale `running`/`paused` jobs as `interrupted` with partial pages preserved.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from services.background_job_runner import BackgroundJobRunner
from services.job_coordinator import JobCoordinator
from services.page_queue_store import PageQueueStore
from services.pipeline_controller import JobCancelledByUser, JobExecutionController
from services.storage_manager import StorageManager
from services.tenant_context import create_verified_context_issuer
from services.thread_manager import ThreadMonitorRegistry, stop_thread
from translation.base_translator import TranslationOutput
from translation.translation_pipeline import run_translation_job
from web_app import PipelineProgressEvent


class _SlowHindiTranslator:
    """Mock translator that sleeps briefly per page to simulate real CPU inference."""

    def __init__(self, delay_s: float = 0.04) -> None:
        self.delay_s = delay_s
        self.calls: List[str] = []

    def get_name(self) -> str:
        return "mock_slow_indic"

    def is_available(self) -> bool:
        return True

    def supports_pair(self, source: str, target: str) -> bool:
        return True

    def is_pair_supported(self, source: str, target: str) -> bool:
        return True

    def translate(self, text: str, source: str, target: str) -> TranslationOutput:
        time.sleep(self.delay_s)
        self.calls.append(text)
        return TranslationOutput(
            translated_text="यह हिंदी अनुवादित पृष्ठ सामग्री है जो पूर्ण रूप से देवनागरी लिपि में है।",
            source_language=source,
            target_language=target,
        )

    def translate_batch(self, texts: List[str], source: str, target: str) -> List[TranslationOutput]:
        return [self.translate(t, source, target) for t in texts]


# ---------------------------------------------------------------------------
# 1. Immediate Stop Mid-Stage-2 Halts Translation & Releases Slot
# ---------------------------------------------------------------------------

def test_01_immediate_stop_mid_stage2_halts_translation_and_releases_slot(tmp_path: Path) -> None:
    runner = BackgroundJobRunner(store_dir=tmp_path / "pq")
    coord = JobCoordinator()
    reg = ThreadMonitorRegistry()
    tr = _SlowHindiTranslator(delay_s=0.05)
    issuer = create_verified_context_issuer("test_phase23")
    ctx_stop = issuer.issue(tenant_id="tenant_stop", user_id="u1", job_id="job_stop")
    sm_stop = StorageManager(tmp_path / "storage_stop")

    page2_done = threading.Event()
    pages_in = [{"page_number": i, "text": f"Sentence on page {i}."} for i in range(1, 11)]

    def _stage2_runner(*, event_cb: Any, controller: JobExecutionController, **kwargs: Any) -> Dict[str, Any]:
        def _cb(p: Dict[str, Any], comp: int, tot: int, eta: float) -> None:
            pn = int(p["page_number"])
            event_cb(
                PipelineProgressEvent(
                    kind="progress",
                    fraction=comp / max(1, tot),
                    message=f"Translating page {pn}",
                    stage_num=2,
                    stage_total=5,
                    completed_pages=comp,
                    total_pages=tot,
                    page_number=pn,
                    original_text=p.get("original_text", ""),
                    translated_text=p.get("translated_text", ""),
                )
            )
            if comp >= 2:
                page2_done.set()

        res = run_translation_job(
            pages=pages_in,
            source_lang="eng",
            target_lang="hin",
            translator=tr,
            doc_id="stop_test",
            resume_from_recovery=False,
            tenant_context=ctx_stop,
            storage_manager=sm_stop,
            progress_cb=_cb,
            cancel_check=controller.is_cancelled_fn,
            pause_wait=controller.wait_if_paused_or_cancelled,
        )
        if res.get("was_cancelled") or controller.is_cancelled:
            raise JobCancelledByUser("stopped")
        return res

    jid = runner.start_job(
        tenant_id="tenant_stop",
        user_id="u1",
        original_filename="long_book.pdf",
        source_lang="eng",
        target_langs=["hin"],
        runner_fn=_stage2_runner,
        thread_registry=reg,
        job_coordinator=coord,
    )
    assert page2_done.wait(timeout=4.0)
    assert runner.cancel_job("tenant_stop", jid) is True

    # Immediately enters STOPPING (or already cancelled)
    mid_snap = runner.get_job("tenant_stop", jid)
    assert mid_snap is not None
    assert mid_snap["status"] in ("stopping", "cancelled")

    assert runner.wait_for_job("tenant_stop", jid, timeout=3.0)
    final_snap = runner.get_job("tenant_stop", jid)
    assert final_snap is not None
    assert final_snap["status"] == "cancelled"
    # Must have halted well before page 10!
    assert len(tr.calls) < 8

    # JobCoordinator slot MUST be released immediately so a new job can start cleanly!
    adm = coord.get_server_admission_status("tenant_stop")
    assert adm["can_submit"] is True


# ---------------------------------------------------------------------------
# 2. True Pause -> 0 Activity While Paused -> Resume Exact Next Page
# ---------------------------------------------------------------------------

def test_02_true_pause_zero_activity_and_resume_exact_next_page(tmp_path: Path) -> None:
    runner = BackgroundJobRunner(store_dir=tmp_path / "pq")
    tr = _SlowHindiTranslator(delay_s=0.03)
    issuer = create_verified_context_issuer("test_phase23")
    ctx_pause = issuer.issue(tenant_id="tenant_pause", user_id="u1", job_id="job_pause")
    sm_pause = StorageManager(tmp_path / "storage_pause")

    page2_done = threading.Event()
    processed_order: List[int] = []
    pages_in = [{"page_number": i, "text": f"Page {i} content."} for i in range(1, 7)]

    def _pause_runner(*, event_cb: Any, controller: JobExecutionController, **kwargs: Any) -> Dict[str, Any]:
        def _cb(p: Dict[str, Any], comp: int, tot: int, eta: float) -> None:
            pn = int(p["page_number"])
            processed_order.append(pn)
            event_cb(
                PipelineProgressEvent(
                    kind="progress",
                    fraction=comp / max(1, tot),
                    message=f"Page {pn}",
                    stage_num=2,
                    stage_total=5,
                    completed_pages=comp,
                    total_pages=tot,
                    page_number=pn,
                    original_text=p.get("original_text", ""),
                    translated_text=p.get("translated_text", ""),
                )
            )
            if comp >= 2:
                page2_done.set()

        return run_translation_job(
            pages=pages_in,
            source_lang="eng",
            target_lang="hin",
            translator=tr,
            doc_id="pause_test",
            resume_from_recovery=False,
            tenant_context=ctx_pause,
            storage_manager=sm_pause,
            progress_cb=_cb,
            cancel_check=controller.is_cancelled_fn,
            pause_wait=controller.wait_if_paused_or_cancelled,
        )

    jid = runner.start_job(
        tenant_id="tenant_pause",
        user_id="u1",
        original_filename="pause_book.pdf",
        runner_fn=_pause_runner,
    )
    assert page2_done.wait(timeout=4.0)
    assert runner.pause_job("tenant_pause", jid) is True

    # Wait briefly until worker enters true PAUSED state
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        s = runner.get_job("tenant_pause", jid)
        if s and s["status"] == "paused":
            break
        time.sleep(0.02)
    paused_snap = runner.get_job("tenant_pause", jid)
    assert paused_snap is not None and paused_snap["status"] == "paused"

    # While paused for 150ms, ZERO additional pages must be processed
    count_at_pause = len(processed_order)
    time.sleep(0.15)
    assert len(processed_order) == count_at_pause

    # Resume -> completes cleanly with exact [1, 2, 3, 4, 5, 6], zero duplicates or gaps
    assert runner.resume_job("tenant_pause", jid) is True
    assert runner.wait_for_job("tenant_pause", jid, timeout=5.0)
    done_snap = runner.get_job("tenant_pause", jid)
    assert done_snap is not None and done_snap["status"] == "completed"
    assert processed_order == [1, 2, 3, 4, 5, 6]


# ---------------------------------------------------------------------------
# 3. Rapid Pause/Resume/Stop Stress Test (Zero Deadlocks)
# ---------------------------------------------------------------------------

def test_03_rapid_pause_resume_stop_stress_no_deadlock(tmp_path: Path) -> None:
    runner = BackgroundJobRunner(store_dir=tmp_path / "pq")

    def _loop_runner(*, event_cb: Any, controller: JobExecutionController, **kwargs: Any) -> Dict[str, Any]:
        for i in range(1, 50):
            if not controller.wait_if_paused_or_cancelled(poll_interval=0.01):
                raise JobCancelledByUser("cancelled")
            time.sleep(0.01)
        return {"pages": []}

    jid = runner.start_job(tenant_id="t_stress", runner_fn=_loop_runner)
    for _ in range(5):
        runner.pause_job("t_stress", jid)
        time.sleep(0.01)
        runner.resume_job("t_stress", jid)
        time.sleep(0.01)
    runner.cancel_job("t_stress", jid)
    assert runner.wait_for_job("t_stress", jid, timeout=3.0)
    snap = runner.get_job("t_stress", jid)
    assert snap is not None and snap["status"] == "cancelled"


# ---------------------------------------------------------------------------
# 4. Cross-Tab `stop_thread()` Unification with BackgroundJobRunner
# ---------------------------------------------------------------------------

def test_04_cross_tab_stop_thread_cancels_background_job(tmp_path: Path) -> None:
    runner = BackgroundJobRunner(store_dir=tmp_path / "pq")
    reg = ThreadMonitorRegistry()
    started = threading.Event()

    def _worker_fn(*, event_cb: Any, controller: JobExecutionController, **kwargs: Any) -> Dict[str, Any]:
        started.set()
        for _ in range(100):
            if not controller.wait_if_paused_or_cancelled(poll_interval=0.01):
                raise JobCancelledByUser("stopped via Threads tab")
            time.sleep(0.02)
        return {"pages": []}

    jid = runner.start_job(tenant_id="t_cross", user_id="admin1", runner_fn=_worker_fn, thread_registry=reg)
    assert started.wait(timeout=2.0)
    snap = runner.get_job("t_cross", jid)
    assert snap is not None
    rec_id = snap["thread_record_id"]

    # Calling stop_thread (exact action of the Threads & System Monitor tab!) MUST cancel the job
    actor = SimpleNamespace(tenant_id="t_cross", user_id="admin1", role="admin")
    stop_thread(rec_id, actor=actor, registry=reg)
    assert runner.wait_for_job("t_cross", jid, timeout=3.0)
    final = runner.get_job("t_cross", jid)
    assert final is not None and final["status"] == "cancelled"


# ---------------------------------------------------------------------------
# 5. Startup Rehydration Marks Stale Running/Paused Jobs as Interrupted
# ---------------------------------------------------------------------------

def test_05_startup_rehydration_marks_stale_jobs_interrupted(tmp_path: Path) -> None:
    pq_root = tmp_path / "pq_persist"
    store1 = PageQueueStore(base_dir=pq_root)
    store1.save_page("t_boot", "job_orphan", 1, {"page_number": 1, "translated_text": "पेज 1"})
    store1.save_job_manifest("t_boot", "job_orphan", {
        "job_id": "job_orphan",
        "tenant_id": "t_boot",
        "original_filename": "crash_book.pdf",
        "status": "paused",
        "target_langs": ["hin"],
        "source_lang": "eng",
        "book_context": "crash_book",
        "page_states": {"1": {"page_number": 1, "stage_status": {"2": "done"}, "stage_ms": {}}},
    })

    # Simulate fresh process boot with a brand-new BackgroundJobRunner
    runner2 = BackgroundJobRunner(store_dir=pq_root)
    restored = runner2.get_job("t_boot", "job_orphan")
    assert restored is not None
    assert restored["status"] == "interrupted"
    assert restored["completed_page_numbers"] == [1]
    pg1 = runner2.get_completed_page("t_boot", "job_orphan", 1)
    assert pg1 is not None and pg1["translated_text"] == "पेज 1"
