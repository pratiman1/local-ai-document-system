"""
tests/test_sprint3_reliability_and_telemetry.py
-----------------------------------------------
100% offline verification for Sprint 3:
1. BackgroundJobRunner reads `completed_pages`/`total_pages`, tracks `translated_pages_count`
   separately from OCR-only events, enforces `JobCoordinator` single-active-job `JobBusyError`,
   and always releases the admission slot on completion or failure.
2. `run_multilang_processing_stages` wires `TranslationMemoryCache` (skipping redundant
   translator calls on repeat runs + intra-document duplicate pages) and populates real
   `router_telemetry`, `batch_telemetry`, and `layout_telemetry`.
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import List

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pymupdf

from services.background_job_runner import BackgroundJobRunner
from services.job_coordinator import JobBusyError, JobCoordinator
from services.storage_manager import StorageManager
from services.tenant_context import TenantJobContext
from translation.base_translator import TranslationOutput, Translator
from translation.batch_optimizer import TranslationMemoryCache
from web_app import (
    PipelineProgressEvent,
    format_phase13_telemetry_summary,
    mint_job_context,
    run_multilang_processing_stages,
)


class _CountingHindiTranslator(Translator):
    def __init__(self) -> None:
        self.call_count = 0

    @property
    def engine_name(self) -> str:
        return "mock_counting_indictrans2"

    def get_name(self) -> str:
        return self.engine_name

    def is_available(self) -> bool:
        return True

    def is_pair_supported(self, source_lang: str, target_lang: str) -> bool:
        return True

    def supported_pairs(self):
        return [("eng", "hin")]

    def get_installation_instructions(self) -> str:
        return "Mock translator for offline tests."

    def translate(self, text: str, source_lang: str, target_lang: str) -> TranslationOutput:
        self.call_count += 1
        return TranslationOutput(
            translated_text="हमारे होटल में आपका स्वागत है।",
            source_language=source_lang,
            target_language=target_lang,
        )

    def translate_batch(
        self, texts: List[str], source: str = "eng", target: str = "hin", **_kwargs
    ) -> List[TranslationOutput]:
        self.call_count += 1
        return [
            TranslationOutput(
                translated_text="हमारे होटल में आपका स्वागत है।",
                source_language=source,
                target_language=target,
            )
            for _t in texts
        ]


def _make_two_page_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text(pymupdf.Point(60, 100), "Welcome to our hotel on page one.", fontsize=12)
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text(pymupdf.Point(60, 100), "Welcome to our hotel on page two.", fontsize=12)
    raw = doc.tobytes()
    doc.close()
    return raw


def test_background_job_runner_counters_and_single_job_vps_lock():
    runner = BackgroundJobRunner()
    coord = JobCoordinator()
    gate = threading.Event()
    started = threading.Event()

    def _slow_runner(*, event_cb=None, **_kwargs):
        started.set()
        if event_cb is not None:
            # Stage 1 OCR event (no translated_text yet)
            event_cb(
                PipelineProgressEvent(
                    kind="progress",
                    fraction=0.10,
                    message="Language 1 of 1: Hindi — Stage 1 of 5: Parse / OCR page 1 of 2",
                    stage_num=1,
                    completed_pages=1,
                    total_pages=2,
                    page_number=1,
                    original_text="Welcome to our hotel.",
                    translated_text=None,
                )
            )
        gate.wait(timeout=5.0)
        if event_cb is not None:
            # Stage 2 Translation event (with translated_text)
            event_cb(
                PipelineProgressEvent(
                    kind="progress",
                    fraction=0.55,
                    message="Language 1 of 1: Hindi — Stage 2 of 5: Language Conversion — page 1 of 2",
                    stage_num=2,
                    completed_pages=1,
                    total_pages=2,
                    page_number=1,
                    original_text="Welcome to our hotel.",
                    translated_text="हमारे होटल में आपका स्वागत है।",
                )
            )
        return {"pages": [{"page_number": 1, "original_text": "Welcome", "translated_text": "स्वागत है।"}]}

    jid1 = runner.start_job(
        tenant_id="tenant_a",
        user_id="user_a",
        job_id="job_lock_1",
        original_filename="book.pdf",
        source_lang="eng",
        target_langs=["hin"],
        runner_fn=_slow_runner,
        job_coordinator=coord,
    )
    assert started.wait(timeout=3.0)

    # Wait briefly for Stage 1 event to land
    snap = runner.get_job("tenant_a", jid1)
    assert snap is not None
    assert snap["completed_count"] == 1
    assert snap["total_count"] == 2
    assert snap["translated_pages_count"] == 0  # OCR-only event must NOT count as translated

    # A second concurrent job MUST be blocked with JobBusyError
    with pytest.raises(JobBusyError):
        runner.start_job(
            tenant_id="tenant_b",
            user_id="user_b",
            job_id="job_lock_2",
            original_filename="other.pdf",
            source_lang="eng",
            target_langs=["hin"],
            runner_fn=lambda **_kw: {"pages": []},
            job_coordinator=coord,
        )

    gate.set()
    assert runner.wait_for_job("tenant_a", jid1, timeout=5.0)
    done_snap = runner.get_job("tenant_a", jid1)
    assert done_snap is not None
    assert done_snap["status"] == "completed"
    assert done_snap["translated_pages_count"] >= 1

    # Slot must now be released — even if next job fails, it must release the slot again
    def _failing_runner(**_kw):
        raise RuntimeError("boom")

    jid_fail = runner.start_job(
        tenant_id="tenant_b",
        user_id="user_b",
        job_id="job_lock_fail",
        original_filename="fail.pdf",
        source_lang="eng",
        target_langs=["hin"],
        runner_fn=_failing_runner,
        job_coordinator=coord,
    )
    assert runner.wait_for_job("tenant_b", jid_fail, timeout=5.0)
    assert coord.get_server_admission_status("tenant_a")["can_submit"] is True


def test_multilang_pipeline_tm_cache_and_real_telemetry(tmp_path: Path):
    storage = StorageManager(base_dir=tmp_path / "storage")
    tm_cache = TranslationMemoryCache(db_path=tmp_path / "tm.db")
    pdf_bytes = _make_two_page_pdf_bytes()
    translator = _CountingHindiTranslator()

    # Run 1: cold cache -> invokes translator & populates real telemetry
    ctx1 = mint_job_context("t_tm", "u_tm", "job_tm_1")
    res1 = run_multilang_processing_stages(
        file_bytes=pdf_bytes,
        original_filename="hotel_guide.pdf",
        source_lang="eng",
        target_langs=["hin"],
        mode="offline",
        ctx=ctx1,
        storage_manager=storage,
        translator=translator,
        speed_mode="fast",
        tm_cache=tm_cache,
    )
    assert translator.call_count >= 1
    assert res1["router_telemetry"]["total_pages"] == 2
    assert res1["batch_telemetry"]["total_segments"] == 2
    assert res1["batch_telemetry"]["cache_hits"] == 0
    assert res1["layout_telemetry"]["pages_per_min"] > 0

    summary1 = format_phase13_telemetry_summary(
        res1["router_telemetry"],
        res1["batch_telemetry"],
        res1["layout_telemetry"],
        speed_mode="fast",
    )
    assert summary1["pages_per_min"] > 0
    assert "Digital" in summary1["routing_label"] or "OCR" in summary1["routing_label"]

    # Run 2: warm cache -> 100% TM hit rate, ZERO additional translator calls!
    calls_after_run1 = translator.call_count
    ctx2 = mint_job_context("t_tm", "u_tm", "job_tm_2")
    res2 = run_multilang_processing_stages(
        file_bytes=pdf_bytes,
        original_filename="hotel_guide.pdf",
        source_lang="eng",
        target_langs=["hin"],
        mode="offline",
        ctx=ctx2,
        storage_manager=storage,
        translator=translator,
        speed_mode="fast",
        tm_cache=tm_cache,
    )
    assert translator.call_count == calls_after_run1
    assert res2["batch_telemetry"]["cache_hits"] == 2
    assert res2["batch_telemetry"]["hit_rate_pct"] == 100.0
    assert len(res2["languages"]["hin"]["pages"]) == 2
