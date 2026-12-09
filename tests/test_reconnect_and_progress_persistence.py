"""
tests/test_reconnect_and_progress_persistence.py
------------------------------------------------
100% offline deterministic tests for:
  1. CPU-VPS-safe reconnect watchdog thresholds (no false-positive reloads under heavy ML load).
  2. Persistent `job_manifest.json` + `page_000N.json` storage in `PageQueueStore`.
  3. Full server-restart simulation: brand-new `BackgroundJobRunner` rehydrates persisted jobs,
     marks unfinished `running` jobs as `interrupted`, preserves `completed_page_numbers`, and
     lazily loads any preserved page via `get_completed_page(...)` with strict tenant isolation.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from services.background_job_runner import BackgroundJobRunner
from services.page_queue_store import PageQueueStore
from services.reconnect_manager import (
    DEFAULT_FETCH_TIMEOUT_MS,
    DEFAULT_OFFLINE_THRESHOLD,
    DEFAULT_POLL_INTERVAL_MS,
    DEFAULT_RELOAD_COOLDOWN_MS,
    build_reconnect_watchdog_html,
)


def test_watchdog_defaults_are_cpu_vps_safe_and_prevent_reload_loops():
    assert DEFAULT_POLL_INTERVAL_MS >= 10000
    assert DEFAULT_FETCH_TIMEOUT_MS >= 8000
    assert DEFAULT_OFFLINE_THRESHOLD >= 4
    assert DEFAULT_RELOAD_COOLDOWN_MS >= 60000

    html = build_reconnect_watchdog_html()
    assert "localai_last_reload_ts" in html
    assert "AbortError" in html
    assert "visibilityState" in html
    assert "canReloadNow" in html


def test_page_queue_store_persists_and_lists_job_manifests(tmp_path: Path):
    store = PageQueueStore(base_dir=tmp_path / "pq", max_cached_pages=4)
    store.save_page("tenant_a", "job_1", 1, {"page_number": 1, "translated_text": "पृष्ठ 1"})
    store.save_job_manifest(
        "tenant_a",
        "job_1",
        {
            "tenant_id": "tenant_a",
            "job_id": "job_1",
            "original_filename": "book.pdf",
            "status": "running",
            "completed_page_numbers": [1],
        },
    )

    loaded = store.load_job_manifest("tenant_a", "job_1")
    assert loaded is not None
    assert loaded["original_filename"] == "book.pdf"
    assert len(store.list_persisted_manifests("tenant_a")) == 1
    assert store.list_persisted_manifests("tenant_b") == []


def test_background_job_runner_rehydrates_persisted_job_after_server_restart(tmp_path: Path):
    store_dir = tmp_path / "persistent_pq"

    @dataclass
    class _Ev:
        kind: str = "progress"
        fraction: float = 0.5
        stage_num: int = 4
        message: str = "Done"
        page_number: Optional[int] = None
        original_text: Optional[str] = None
        translated_text: Optional[str] = None

    # Process #1: runs a job and persists pages 1..4 + job_manifest.json
    runner1 = BackgroundJobRunner(page_cache_size=4, store_dir=store_dir)

    def _job_fn(event_cb=None, **_kw):
        for pn in range(1, 5):
            event_cb(
                _Ev(
                    fraction=pn / 4.0,
                    stage_num=4,
                    message=f"Page {pn} ready",
                    page_number=pn,
                    original_text=f"Orig {pn}",
                    translated_text=f"अनुवाद {pn}",
                )
            )
        return {
            "target_langs": ["hin"],
            "languages": {
                "hin": {
                    "pages": [
                        {"page_number": pn, "original_text": f"Orig {pn}", "translated_text": f"अनुवाद {pn}"}
                        for pn in range(1, 5)
                    ]
                }
            },
        }

    jid = runner1.start_job(
        tenant_id="tenant_restart",
        user_id="u1",
        original_filename="manual.pdf",
        runner_fn=_job_fn,
    )
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        s = runner1.get_job("tenant_restart", jid, include_page_bodies=False)
        if s and s["status"] == "completed":
            break
        time.sleep(0.05)

    # Simulate an interrupted mid-run job manifest on disk from a crashed prior server
    runner1._page_store.save_page(
        "tenant_restart",
        "job_mid_crash",
        1,
        {"page_number": 1, "original_text": "Crash Orig 1", "translated_text": "क्रैश अनुवाद 1"},
    )
    runner1._page_store.save_page(
        "tenant_restart",
        "job_mid_crash",
        2,
        {"page_number": 2, "original_text": "Crash Orig 2", "translated_text": "क्रैश अनुवाद 2"},
    )
    runner1._page_store.save_job_manifest(
        "tenant_restart",
        "job_mid_crash",
        {
            "tenant_id": "tenant_restart",
            "job_id": "job_mid_crash",
            "original_filename": "in_progress.pdf",
            "source_lang": "eng",
            "target_langs": ["hin"],
            "status": "running",
            "stage_num": 2,
            "fraction": 0.4,
            "page_states": {
                "1": {"page_number": 1, "stage_status": {"1": "done", "2": "done", "4": "done"}, "stage_ms": {}},
                "2": {"page_number": 2, "stage_status": {"1": "done", "2": "done", "4": "done"}, "stage_ms": {}},
            },
            "completed_page_numbers": [1, 2],
            "completed_pages_count": 2,
        },
    )

    # Process #2 (fresh BackgroundJobRunner after server restart!)
    runner2 = BackgroundJobRunner(page_cache_size=4, store_dir=store_dir)
    jobs = runner2.list_jobs("tenant_restart", include_page_bodies=False)
    by_id = {j["job_id"]: j for j in jobs}
    assert jid in by_id
    assert by_id[jid]["completed_page_numbers"] == [1, 2, 3, 4]

    assert "job_mid_crash" in by_id
    assert by_id["job_mid_crash"]["status"] == "interrupted"
    assert by_id["job_mid_crash"]["completed_page_numbers"] == [1, 2]

    # Lazy single-page viewer works seamlessly after restart
    p2 = runner2.get_completed_page("tenant_restart", "job_mid_crash", 2)
    assert p2 is not None
    assert p2["translated_text"] == "क्रैश अनुवाद 2"

    # Partial editor bundle can be loaded straight into Studio from disk
    bundle = runner2.get_partial_editor_bundle("tenant_restart", "job_mid_crash")
    assert bundle is not None
    assert len(bundle["pages"]) == 2

    # Strict tenant isolation after restart
    assert runner2.list_jobs("tenant_other", include_page_bodies=False) == []
    assert runner2.get_completed_page("tenant_other", "job_mid_crash", 2) is None
