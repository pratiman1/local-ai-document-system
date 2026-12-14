"""
tests/test_zombie_resume_and_page_count.py
------------------------------------------
100% offline tests verifying:
  - 11-page PDF auto-detects `total_units == 11` in BackgroundJobRunner + DurableJobStore
  - Recovery engine reads real PDF page count from disk (`Page 1 of 11`, never `Page 1 of 1`)
  - Orphaned `RESUMING` jobs with zero live threads in `bg_runner.get_live_job_ids()` are reconciled cleanly
"""

from __future__ import annotations

import time
from pathlib import Path

import pymupdf

from services.background_job_runner import BackgroundJobRunner
from services.durable_job_store import DurableJobStore
from services.job_recovery_engine import execute_recovery_action


def _make_n_page_pdf(n: int = 11) -> bytes:
    doc = pymupdf.open()
    for i in range(1, n + 1):
        p = doc.new_page(width=595, height=842)
        p.insert_text(pymupdf.Point(50, 70), f"Poem Page {i} of {n}", fontsize=12)
    raw = doc.tobytes()
    doc.close()
    return raw


def test_start_job_auto_detects_11_page_pdf_total_units(tmp_path: Path):
    store = DurableJobStore(db_path=tmp_path / "durable.db", artifacts_root=tmp_path / "artifacts")
    runner = BackgroundJobRunner(store_dir=tmp_path / "store", durable_store=store)
    pdf_11 = _make_n_page_pdf(11)

    jid = runner.start_job(
        tenant_id="ten_11",
        user_id="usr_11",
        original_filename="Personal-Poetry-Stories-and-Poems.pdf",
        source_lang="eng",
        target_langs=["hin"],
        runner_fn=lambda **_kw: {"target_lang": "hin", "pages": [{"page_number": i, "translated_text": f"p{i}"} for i in range(1, 12)]},
        runner_kwargs={},
        input_bytes=pdf_11,
        total_units=0,  # Intentionally omitted — must auto-detect 11!
    )
    row = store.get_job(job_id=jid, user_id="usr_11", tenant_id="ten_11")
    assert row is not None
    assert int(row["total_units"]) == 11

    for _ in range(50):
        snap = runner.get_job("ten_11", jid, user_id="usr_11")
        if snap and snap["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)


def test_recovery_engine_reads_11_page_pdf_when_total_units_was_zero(tmp_path: Path):
    store = DurableJobStore(db_path=tmp_path / "durable.db", artifacts_root=tmp_path / "artifacts")
    pdf_11 = _make_n_page_pdf(11)
    row, _ = store.create_or_get_job(
        user_id="usr_r",
        tenant_id="ten_r",
        original_filename="Personal-Poetry-Stories-and-Poems.pdf",
        total_units=0,
        input_bytes=pdf_11,
    )
    jid = row["id"]
    res = execute_recovery_action(
        store,
        jid,
        user_id="usr_r",
        tenant_id="ten_r",
        action="retry_from_point",
    )
    assert res["ok"] is True
    assert "Page 1 of 11" in str(res["job"]["current_stage_label"])


def test_zombie_resuming_job_reconciled_when_no_live_thread(tmp_path: Path):
    store = DurableJobStore(db_path=tmp_path / "durable.db", artifacts_root=tmp_path / "artifacts")
    runner = BackgroundJobRunner(store_dir=tmp_path / "store", durable_store=store)
    row, _ = store.create_or_get_job(
        user_id="usr_z",
        tenant_id="ten_z",
        original_filename="zombie.pdf",
        total_units=11,
    )
    jid = row["id"]
    store.update_job_progress(jid, status="RESUMING", current_stage_label="Resuming from Page 1 of 11")

    live_ids = runner.get_live_job_ids()
    assert jid not in live_ids
    reconciled = store.reconcile_orphaned_active_jobs(
        live_job_ids=list(live_ids),
        user_id="usr_z",
        tenant_id="ten_z",
        min_stale_seconds=0.0,
    )
    assert jid in reconciled
    updated = store.get_job(job_id=jid, user_id="usr_z", tenant_id="ten_z")
    assert updated is not None
    assert updated["status"] != "RESUMING"
