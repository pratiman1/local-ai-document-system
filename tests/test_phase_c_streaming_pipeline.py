"""
tests/test_phase_c_streaming_pipeline.py
----------------------------------------
Phase C Automated Acceptance Gate:
  1. Page 1 completes & streams to `on_page_ready` WHILE later pages are still in Stage 1 OCR.
  2. Bounded queue depth stays <= `queue_maxsize=8` (constant low RAM ceiling).
  3. Incremental Book Bible extracts recurring entities without delaying Page 1.
  4. `Stop` exits cleanly in < 500 ms with zero queue deadlock.
  5. Mid-book stop & resume executes 0 duplicate model calls for already-completed pages.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Dict, List

from services.resilient_page_executor import SerializedWALCheckpointStore
from services.streaming_book_pipeline import StreamingBookPipeline


def test_streaming_pipeline_streams_page1_before_ocr_finishes_and_bounds_queue(tmp_path: Path):
    store = SerializedWALCheckpointStore(tmp_path / "stream.db")
    pipe = StreamingBookPipeline(checkpoint_store=store, queue_maxsize=8, poll_interval=0.01, backoff_schedule=(0.0,))

    page1_ready_evt = threading.Event()
    ocr_finished_all = threading.Event()
    page1_arrived_while_ocr_active = False

    def _slow_ocr_stream():
        for p in range(1, 13):
            if p >= 4:
                time.sleep(0.02)
            yield {
                "page_number": p,
                "original_text": f"King Vikramaditya visited Patliputra on page {p}.",
            }
        ocr_finished_all.set()

    def _on_ready(rec: Dict):
        nonlocal page1_arrived_while_ocr_active
        if rec["page_number"] == 1:
            if not ocr_finished_all.is_set():
                page1_arrived_while_ocr_active = True
            page1_ready_evt.set()

    res = pipe.run(
        job_id="job_stream_1",
        page_stream=_slow_ocr_stream(),
        target_langs=["hin", "ben"],
        total_pages=12,
        primary_fn=lambda txt, pn, lg: f"{lg}-P{pn}: {txt}",
        on_page_ready=_on_ready,
    )
    assert res["status"] == "COMPLETED"
    assert page1_ready_evt.is_set()
    assert page1_arrived_while_ocr_active is True, "Page 1 must stream before Stage 1 OCR finishes all pages!"
    assert res["telemetry"]["peak_q1_depth"] <= 8
    assert res["telemetry"]["peak_q2_depth"] <= 8
    assert any("Vikramaditya" in t for t in res["book_bible_terms"])
    assert "Patliputra" in res["book_bible_terms"]
    assert len(res["languages"]["hin"]) == 12
    assert len(res["languages"]["ben"]) == 12


def test_streaming_pipeline_stop_exits_under_500ms_without_deadlock(tmp_path: Path):
    store = SerializedWALCheckpointStore(tmp_path / "stop_fast.db")
    pipe = StreamingBookPipeline(checkpoint_store=store, queue_maxsize=4, poll_interval=0.01, backoff_schedule=(0.0,))
    cancel_evt = threading.Event()

    def _infinite_stream():
        p = 1
        while True:
            yield {"page_number": p, "original_text": f"Page {p} text"}
            p += 1
            time.sleep(0.01)

    t_cancel_start = 0.0

    def _on_ready(rec: Dict):
        nonlocal t_cancel_start
        if rec["page_number"] >= 3 and not cancel_evt.is_set():
            t_cancel_start = time.monotonic()
            cancel_evt.set()

    res = pipe.run(
        job_id="job_stop_fast",
        page_stream=_infinite_stream(),
        target_langs=["hin"],
        total_pages=100,
        primary_fn=lambda txt, pn, lg: f"HI-P{pn}: {txt}",
        on_page_ready=_on_ready,
        cancel_check=cancel_evt.is_set,
    )
    stop_elapsed_ms = (time.monotonic() - t_cancel_start) * 1000.0
    assert res["status"] == "STOPPED"
    assert res["was_cancelled"] is True
    assert stop_elapsed_ms < 500.0, f"Stop took {stop_elapsed_ms:.1f}ms (expected < 500ms)!"


def test_streaming_pipeline_mid_book_crash_and_resume_zero_duplicate_calls(tmp_path: Path):
    store = SerializedWALCheckpointStore(tmp_path / "resume_zero_dup.db")
    pages = [{"page_number": p, "original_text": f"Chapter content on page {p}."} for p in range(1, 11)]

    # Run 1: cancel right after Page 5 commits
    cancel_run1 = threading.Event()
    calls_run1: List[int] = []

    def _tr1(txt: str, pn: int, lg: str) -> str:
        calls_run1.append(pn)
        return f"HI-P{pn}: {txt}"

    def _on_r1(rec: Dict):
        if rec["page_number"] >= 5:
            cancel_run1.set()

    pipe1 = StreamingBookPipeline(checkpoint_store=store, queue_maxsize=2, poll_interval=0.01, backoff_schedule=(0.0,))
    r1 = pipe1.run(
        job_id="job_resume_10",
        page_stream=pages,
        target_langs=["hin"],
        total_pages=10,
        primary_fn=_tr1,
        on_page_ready=_on_r1,
        cancel_check=cancel_run1.is_set,
    )
    assert r1["status"] == "STOPPED"
    completed_after_run1 = set(store.load_completed_map("job_resume_10").keys())
    assert len(completed_after_run1) >= 5

    # Run 2: resume from WAL checkpoint — ZERO already-completed pages may be re-translated!
    calls_run2: List[int] = []

    def _tr2(txt: str, pn: int, lg: str) -> str:
        calls_run2.append(pn)
        return f"HI-P{pn}: {txt}"

    pipe2 = StreamingBookPipeline(checkpoint_store=store, queue_maxsize=8, poll_interval=0.01, backoff_schedule=(0.0,))
    r2 = pipe2.run(
        job_id="job_resume_10",
        page_stream=pages,
        target_langs=["hin"],
        total_pages=10,
        primary_fn=_tr2,
    )
    assert r2["status"] == "COMPLETED"
    assert len(r2["languages"]["hin"]) == 10
    for pn in calls_run2:
        assert (pn, "hin") not in completed_after_run1, f"Duplicate model call on already-completed Page {pn}!"
