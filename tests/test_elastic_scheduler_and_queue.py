"""
tests/test_elastic_scheduler_and_queue.py
-----------------------------------------
100% offline verification for the Work-Conserving Elastic Infrastructure Scheduler
(`services/elastic_resource_scheduler.py`) and FIFO Auto-Queue in `BackgroundJobRunner`.
"""

from __future__ import annotations

import ast
import threading
import time
from pathlib import Path
import pytest

from services.background_job_runner import BackgroundJobRunner
from services.elastic_resource_scheduler import (
    compute_elastic_allocation,
    probe_live_infra_metrics,
    set_elastic_policy,
)
from services.job_coordinator import JobCoordinator


class _Actor:
    def __init__(self, role: str) -> None:
        self.role = role


def test_solo_turbo_scales_up_and_fair_share_rebalances():
    live = probe_live_infra_metrics()
    assert live["cpu_cores"] >= 1
    assert live["total_ram_gb"] > 0

    host_4c_16g = {
        "cpu_cores": 4,
        "cpu_usage_pct": 20.0,
        "total_ram_gb": 16.0,
        "available_ram_gb": 13.0,
        "ram_usage_pct": 18.7,
        "swap_used_gb": 0.0,
        "headroom_status": "abundant",
    }
    solo = compute_elastic_allocation(active_jobs_count=0, queued_jobs_count=0, metrics=host_4c_16g)
    assert solo["mode"] == "solo_turbo"
    assert solo["torch_threads"] == 3
    assert solo["indictrans_batch_size"] == 6
    assert solo["parallel_workers"] == 4
    assert solo["can_admit_now"] is True

    # Multi-user fair-share on same host
    shared = compute_elastic_allocation(active_jobs_count=2, queued_jobs_count=0, metrics=host_4c_16g)
    assert shared["mode"] == "multi_user_fair_share"
    assert shared["torch_threads"] < solo["torch_threads"]

    # High RAM pressure (> 78% watermark) triggers backpressure
    tight_host = dict(host_4c_16g, available_ram_gb=1.8, ram_usage_pct=88.5, headroom_status="tight")
    bp = compute_elastic_allocation(active_jobs_count=1, queued_jobs_count=1, metrics=tight_host)
    assert bp["can_admit_now"] is False


def test_fifo_auto_queue_promotes_user_b_automatically_when_user_a_finishes(tmp_path):
    runner = BackgroundJobRunner(store_dir=tmp_path / "pages")
    coord = JobCoordinator()

    release_a = threading.Event()
    started_a = threading.Event()
    finished_b = threading.Event()

    def _work_a(**kwargs):
        started_a.set()
        release_a.wait(timeout=5.0)
        return {"pages": [{"page_number": 1, "original_text": "A", "translated_text": "अ"}]}

    def _work_b(**kwargs):
        finished_b.set()
        return {"pages": [{"page_number": 1, "original_text": "B", "translated_text": "ब"}]}

    jid_a = runner.start_job(
        tenant_id="tenant_a",
        user_id="user_a",
        original_filename="secret_book_a.pdf",
        runner_fn=_work_a,
        job_coordinator=coord,
        queue_if_busy=True,
    )
    assert started_a.wait(timeout=3.0)

    # User B submits while User A holds the 1-slot coordinator -> smoothly queued!
    jid_b = runner.start_job(
        tenant_id="tenant_b",
        user_id="user_b",
        original_filename="book_b.pdf",
        runner_fn=_work_b,
        job_coordinator=coord,
        queue_if_busy=True,
    )
    snap_b = runner.get_job("tenant_b", jid_b, user_id="user_b")
    assert snap_b is not None
    assert snap_b["status"] == "queued"
    assert snap_b["queue_position"] == 1
    # Privacy check: User B must NEVER see User A's filename or tenant
    assert "secret_book_a" not in str(snap_b.get("message") or "")
    assert "tenant_a" not in str(snap_b.get("message") or "")

    # User C queues behind User B, then cancels cleanly
    jid_c = runner.start_job(
        tenant_id="tenant_c",
        user_id="user_c",
        original_filename="book_c.pdf",
        runner_fn=_work_b,
        job_coordinator=coord,
        queue_if_busy=True,
    )
    assert runner.get_job("tenant_c", jid_c, user_id="user_c")["queue_position"] == 2
    assert runner.cancel_job("tenant_c", jid_c, user_id="user_c") is True
    assert runner.get_job("tenant_c", jid_c, user_id="user_c")["status"] == "cancelled"

    # Release User A -> User B MUST auto-start and complete with zero manual clicks!
    release_a.set()
    assert finished_b.wait(timeout=5.0)
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        st_b = runner.get_job("tenant_b", jid_b, user_id="user_b")
        if st_b and st_b["status"] == "completed":
            break
        time.sleep(0.05)
    assert runner.get_job("tenant_b", jid_b, user_id="user_b")["status"] == "completed"


def test_rbac_blocks_non_admin_from_elastic_policy_override():
    with pytest.raises(PermissionError, match="403 Forbidden"):
        set_elastic_policy(_Actor("user"), ram_watermark_pct=90.0)


def test_elastic_scheduler_module_is_headless():
    tree = ast.parse(Path("services/elastic_resource_scheduler.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("PySide6", "ui."))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith(("PySide6", "ui."))
