"""
tests/test_live_page_view_memory.py
-----------------------------------
100% offline deterministic tests for:
  - `services/page_queue_store.py` (disk spillover, bounded LRU cache, sequence gate, pagination)
  - `services/background_job_runner.py` (`include_page_bodies=False` lightweight polling,
    tenant-isolated lazy `get_completed_page(...)` loader)
  - Headless AST guard (zero PySide6 / ui/ imports, zero shell=True)
"""

from __future__ import annotations

import ast
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from services.background_job_runner import BackgroundJobRunner
from services.page_queue_store import (
    PageQueueStore,
    is_page_sequence_complete,
    paginate_page_numbers,
)


def test_page_queue_store_bounded_lru_and_disk_spillover(tmp_path: Path):
    store = PageQueueStore(base_dir=tmp_path / "pq", max_cached_pages=5)

    for pn in range(1, 26):
        store.save_page(
            "tenant_alpha",
            "job_001",
            pn,
            {
                "page_number": pn,
                "original_text": f"Original page {pn}",
                "translated_text": f"अनुवादित पृष्ठ {pn}",
                "grammar_report": {"corrections_count": pn % 3, "diff_html": f"<div>diff {pn}</div>"},
            },
        )
        # In-memory LRU must NEVER exceed max_cached_pages
        assert store.cached_page_count <= 5

    # Ready list sees all 25 pages without loading bodies
    assert store.list_ready_page_numbers("tenant_alpha", "job_001") == list(range(1, 26))

    # Evicted early page #1 is seamlessly loaded from disk spillover
    p1 = store.load_page("tenant_alpha", "job_001", 1)
    assert p1 is not None
    assert p1["translated_text"] == "अनुवादित पृष्ठ 1"
    assert store.cached_page_count <= 5

    # Strict tenant isolation: another tenant cannot load tenant_alpha's page
    assert store.load_page("tenant_other", "job_001", 1) is None

    # Evict & cleanup removes spillover files cleanly
    store.evict_job("tenant_alpha", "job_001", delete_files=True)
    assert store.cached_page_count == 0
    assert store.load_page("tenant_alpha", "job_001", 1) is None


def test_is_page_sequence_complete_gates_view_button():
    # Not in completed set -> False
    assert is_page_sequence_complete({"stage_status": {1: "done", 2: "running"}}, set(), 1) is False
    # Still running stage 3 -> False
    assert is_page_sequence_complete(
        {"stage_status": {1: "done", 2: "done", 3: "running", 4: "pending"}}, {1}, 1
    ) is False
    # Stage 4 still pending -> False
    assert is_page_sequence_complete(
        {"stage_status": {1: "done", 2: "done", 3: "done", 4: "pending"}}, {1}, 1
    ) is False
    # Full sequence complete -> True (View button turns live!)
    assert is_page_sequence_complete(
        {"stage_status": {1: "done", 2: "done", 3: "done", 4: "done"}}, {1}, 1
    ) is True


def test_paginate_page_numbers_windows_and_clamps():
    all_pages = list(range(1, 101))
    vis, idx, total = paginate_page_numbers(all_pages, window_index=2, page_size=15)
    assert vis == list(range(31, 46))
    assert idx == 2
    assert total == 7

    # Clamps high & negative indices safely
    vis_hi, idx_hi, _ = paginate_page_numbers(all_pages, window_index=999, page_size=15)
    assert vis_hi == list(range(91, 101))
    assert idx_hi == 6

    vis_lo, idx_lo, _ = paginate_page_numbers(all_pages, window_index=-5, page_size=15)
    assert vis_lo == list(range(1, 16))
    assert idx_lo == 0


def test_background_runner_lightweight_poll_and_lazy_single_page_loader():
    @dataclass
    class _FakeEv:
        kind: str = "progress"
        fraction: float = 0.5
        stage_num: int = 4
        message: str = "Done page"
        page_number: Optional[int] = None
        original_text: Optional[str] = None
        translated_text: Optional[str] = None
        grammar_report: Optional[Dict[str, Any]] = None

    runner = BackgroundJobRunner(page_cache_size=4)

    def _fake_pipeline(event_cb=None, **_kwargs):
        for pn in range(1, 7):
            event_cb(
                _FakeEv(
                    fraction=pn / 7.0,
                    stage_num=4,
                    message=f"Finished page {pn}",
                    page_number=pn,
                    original_text=f"Source text {pn}",
                    translated_text=f"लक्ष्य पाठ {pn}",
                    grammar_report={
                        "corrections_count": 2,
                        "safety_status": "passed",
                        "applied_rules": ["danda_spacing"],
                        "rule_family": "indic",
                        "elapsed_ms": 4.2,
                        "diff_html": f"<div>LARGE HTML DIFF FOR PAGE {pn}</div>",
                    },
                )
            )
        return {
            "target_langs": ["hin"],
            "languages": {
                "hin": {
                    "pages": [
                        {"page_number": pn, "original_text": f"Source text {pn}", "translated_text": f"लक्ष्य पाठ {pn}"}
                        for pn in range(1, 7)
                    ]
                }
            },
        }

    job_id = runner.start_job(
        tenant_id="tenant_mem",
        user_id="u1",
        original_filename="bigbook.pdf",
        runner_fn=_fake_pipeline,
    )
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        snap = runner.get_job("tenant_mem", job_id, include_page_bodies=False)
        if snap and snap["status"] == "completed":
            break
        time.sleep(0.05)

    # Lightweight poll omits heavy completed_pages bodies & diff_html blobs
    light = runner.get_job("tenant_mem", job_id, include_page_bodies=False)
    assert light is not None
    assert light["completed_pages"] == {}
    assert light["completed_page_numbers"] == [1, 2, 3, 4, 5, 6]
    assert light["completed_pages_count"] == 6
    assert "diff_html" not in (light["page_states"][1]["grammar_report"] or {})
    assert light["page_states"][1]["grammar_report"]["has_diff"] is True

    # Lazy single-page loader retrieves full text & diff_html for ONLY page 3
    p3 = runner.get_completed_page("tenant_mem", job_id, 3)
    assert p3 is not None
    assert p3["translated_text"] == "लक्ष्य पाठ 3"
    assert "LARGE HTML DIFF FOR PAGE 3" in p3["grammar_report"]["diff_html"]

    # Cross-tenant isolation on lazy loader
    assert runner.get_completed_page("tenant_evil", job_id, 3) is None


def test_page_queue_store_is_headless_pure_python():
    src_path = Path(__file__).resolve().parents[1] / "services" / "page_queue_store.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("PySide6", "ui."))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith(("PySide6", "ui."))
        elif isinstance(node, ast.keyword) and node.arg == "shell":
            assert isinstance(node.value, ast.Constant) and node.value.value is False
