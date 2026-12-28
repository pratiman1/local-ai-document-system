"""
tests/test_resuming_ghost_job_fix.py
------------------------------------
100% offline verification for the Stuck RESUMING (0%) Ghost Job fix:
  1. DurableJobStore.reconcile_orphaned_active_jobs() detects RESUMING/RUNNING jobs
     with 0 live threads and transitions them to ACTION_REQUIRED.
  2. DurableJobStore.force_pause_job() pauses orphaned jobs cleanly in SQLite WAL.
  3. BackgroundJobRunner.has_live_worker() & list_live_job_ids() accurately reflect
     whether a thread is alive in memory.
  4. execute_recovery_action() never emits misleading "Page 1 of 1" when total_units == 0.
  5. render_guided_outcome_workspace(..., worker_is_live=False) renders the stalled warning
     instead of pretending the job is actively translating.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Dict, List

from services.background_job_runner import BackgroundJobRunner
from services.durable_job_store import DurableJobStore
from services.job_recovery_engine import execute_recovery_action
from web.guided_outcome_workspace import render_guided_outcome_workspace


class _FakeCol:
    def __init__(self, parent: "_FakeSt"):
        self._p = parent

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def button(self, label: str, **kwargs):
        return self._p.button(label, **kwargs)

    def metric(self, *args, **kwargs):
        return None

    def caption(self, text: str):
        self._p.captions.append(text)

    def markdown(self, text: str, **kwargs):
        self._p.markdowns.append(text)

    def selectbox(self, *args, **kwargs):
        return kwargs.get("options", [None])[0]


class _FakeSt:
    def __init__(self):
        self.session_state: Dict[str, Any] = {}
        self.warnings: List[str] = []
        self.infos: List[str] = []
        self.errors: List[str] = []
        self.successes: List[str] = []
        self.buttons: List[str] = []
        self.captions: List[str] = []
        self.markdowns: List[str] = []
        self.progress_calls: List[float] = []

    def container(self, **kwargs):
        return _FakeCol(self)

    def columns(self, spec):
        n = len(spec) if isinstance(spec, (list, tuple)) else int(spec)
        return [_FakeCol(self) for _ in range(n)]

    def markdown(self, text: str, **kwargs):
        self.markdowns.append(text)

    def info(self, text: str):
        self.infos.append(text)

    def warning(self, text: str):
        self.warnings.append(text)

    def error(self, text: str):
        self.errors.append(text)

    def success(self, text: str):
        self.successes.append(text)

    def caption(self, text: str):
        self.captions.append(text)

    def progress(self, val: float):
        self.progress_calls.append(float(val))

    def button(self, label: str, **kwargs):
        self.buttons.append(label)
        return False

    def rerun(self):
        pass


def test_reconcile_orphaned_resuming_job_to_action_required(tmp_path: Path):
    store = DurableJobStore(db_path=tmp_path / "jobs.db", artifacts_root=tmp_path / "artifacts")
    job, _ = store.create_or_get_job(
        user_id="admin",
        tenant_id="ten_1",
        original_filename="Personal-Poetry-Stories-and-Poems.pdf",
        job_id="job_4601102e",
        total_units=0,
    )
    store.update_job_progress(
        job["id"],
        status="RESUMING",
        current_stage_label="Resuming from Page 1",
    )

    # Live job is skipped; orphaned job is reconciled immediately when min_stale_seconds=0
    reconciled = store.reconcile_orphaned_active_jobs(
        live_job_ids=["some_other_live_job"],
        user_id="admin",
        tenant_id="ten_1",
        min_stale_seconds=0.0,
    )
    assert reconciled == ["job_4601102e"]

    refreshed = store.get_job(job_id="job_4601102e", user_id="admin", tenant_id="ten_1")
    assert refreshed is not None
    assert refreshed["status"] == "ACTION_REQUIRED"
    assert "No background worker" in refreshed["error_details"]


def test_force_pause_job_works_without_live_worker(tmp_path: Path):
    store = DurableJobStore(db_path=tmp_path / "jobs.db", artifacts_root=tmp_path / "artifacts")
    store.create_or_get_job(
        user_id="admin",
        tenant_id="ten_1",
        original_filename="book.pdf",
        job_id="job_orphan_pause",
    )
    store.update_job_progress("job_orphan_pause", status="RESUMING")

    paused = store.force_pause_job(
        "job_orphan_pause",
        user_id="admin",
        tenant_id="ten_1",
        reason="Paused by user",
    )
    assert paused is not None
    assert paused["status"] == "PAUSED"


def test_recovery_label_never_says_page_1_of_1_when_total_unknown(tmp_path: Path):
    store = DurableJobStore(db_path=tmp_path / "jobs.db", artifacts_root=tmp_path / "artifacts")
    store.create_or_get_job(
        user_id="admin",
        tenant_id="ten_1",
        original_filename="Personal-Poetry-Stories-and-Poems.pdf",
        job_id="job_zero_total",
        total_units=0,
    )
    res = execute_recovery_action(
        store,
        "job_zero_total",
        user_id="admin",
        tenant_id="ten_1",
        action="retry_from_point",
    )
    assert res["ok"] is True
    lbl = res["job"]["current_stage_label"]
    assert "Page 1 of 1" not in lbl
    assert "Resuming from Page 1" == lbl


def test_background_job_runner_live_worker_detection(tmp_path: Path):
    runner = BackgroundJobRunner()
    assert runner.has_live_worker("ten_1", "nonexistent") is False
    assert runner.list_live_job_ids("ten_1") == []

    gate = threading.Event()

    def _slow_worker(**kwargs):
        gate.wait(timeout=3.0)
        return {"pages": []}

    jid = runner.start_job(
        tenant_id="ten_1",
        user_id="admin",
        original_filename="live.pdf",
        source_lang="eng",
        target_langs=["hin"],
        book_context="live",
        runner_fn=_slow_worker,
    )
    try:
        assert runner.has_live_worker("ten_1", jid) is True
        assert jid in runner.list_live_job_ids("ten_1")
    finally:
        gate.set()
        runner.wait_for_job("ten_1", jid, timeout=3.0)

    time.sleep(0.05)
    assert runner.has_live_worker("ten_1", jid) is False


def test_guided_workspace_shows_stalled_warning_when_worker_not_live(tmp_path: Path):
    store = DurableJobStore(db_path=tmp_path / "jobs.db", artifacts_root=tmp_path / "artifacts")
    store.create_or_get_job(
        user_id="admin",
        tenant_id="ten_1",
        original_filename="Personal-Poetry-Stories-and-Poems.pdf",
        job_id="job_stalled_ui",
    )
    job = store.update_job_progress("job_stalled_ui", status="RESUMING", current_stage_label="Resuming from Page 1")
    fake_st = _FakeSt()
    render_guided_outcome_workspace(
        fake_st,
        job_record=job,
        durable_store=store,
        user_id="admin",
        tenant_id="ten_1",
        on_resume_paused_job=lambda _jid: None,
        on_stop_job=lambda _jid: None,
        worker_is_live=False,
    )
    assert any("No Live Worker Running" in w for w in fake_st.warnings)
    assert any("Re-Launch Worker Now" in b for b in fake_st.buttons)
    assert any("Stop & Clear Stalled Job" in b for b in fake_st.buttons)


def test_retry_from_failed_point_skips_precompleted_pages_zero_duplicate_work(tmp_path: Path):
    import fitz
    import web_app
    from services.tenant_context import TenantJobContext
    from services.storage_manager import StorageManager

    # Build a 3-page PDF in memory
    doc = fitz.open()
    for i in range(1, 4):
        p = doc.new_page()
        p.insert_text((72, 72), f"Page {i} unique strategic content about India chapter {i}.")
    pdf_bytes = doc.tobytes()
    doc.close()

    translated_calls = []

    from types import SimpleNamespace

    class _CountingTranslator:
        def get_name(self):
            return "CountingTestTranslator"

        def is_available(self):
            return True

        def is_pair_supported(self, source_lang, target_lang):
            return True

        def translate(self, text, source=None, target=None, **kwargs):
            translated_calls.append(text)
            return SimpleNamespace(translated_text="हिन्दी अनुवाद पेज तीन भारत की रणनीतिक सामग्री।")

        def translate_batch(self, texts, source=None, target=None, **kwargs):
            out = []
            for t in texts:
                translated_calls.append(t)
                out.append(SimpleNamespace(translated_text="हिन्दी अनुवाद पेज तीन भारत की रणनीतिक सामग्री।"))
            return out

    ctx = TenantJobContext.from_verified_auth(
        tenant_id="ten_ckpt_test",
        user_id="usr_ckpt_test",
        job_id="job_ckpt_resume_1",
    )
    sm = StorageManager(base_dir=tmp_path / "tenants")
    progress_events = []

    res = web_app.run_multilang_processing_stages(
        file_bytes=pdf_bytes,
        original_filename="strategic_test.pdf",
        source_lang="eng",
        target_langs=["hin"],
        mode="offline",
        book_context="strategic_test",
        translator=_CountingTranslator(),
        ctx=ctx,
        storage_manager=sm,
        literary_polish_mode="off",
        precompleted_pages_by_lang={
            "hin": {
                1: "हिन्दी पहले से पूर्ण पेज 1",
                2: "हिन्दी पहले से पूर्ण पेज 2",
            }
        },
        event_cb=lambda ev: progress_events.append(ev),
    )

    hin_pages = res["languages"]["hin"]["pages"]
    assert len(hin_pages) == 3
    # Pages 1 and 2 must be preserved verbatim from checkpoint, NOT re-translated
    assert hin_pages[0]["translated_text"] == "हिन्दी पहले से पूर्ण पेज 1"
    assert hin_pages[1]["translated_text"] == "हिन्दी पहले से पूर्ण पेज 2"
    # ONLY Page 3 should have been sent to the translator!
    assert len(translated_calls) == 1
    # (numbers like "3" are masked as ⟦#NNN#⟧ placeholders before reaching the model, by design)
    assert "unique strategic content" in translated_calls[0]
    assert "हिन्दी अनुवाद पेज तीन" in hin_pages[2]["translated_text"]
    # Early Stage 2 progress must immediately emit precompleted pages (1, 2) before Page 3
    stage2_completed = [
        int(getattr(ev, "completed_pages", getattr(ev, "completed", 0)) or 0)
        for ev in progress_events
        if int(getattr(ev, "stage_num", 0)) == 2
    ]
    assert 2 in stage2_completed and 3 in stage2_completed


def test_approve_and_close_review_advances_to_outcome_ready_and_persists(tmp_path: Path):
    store = DurableJobStore(db_path=tmp_path / "jobs.db", artifacts_root=tmp_path / "artifacts")
    store.create_or_get_job(
        user_id="admin",
        tenant_id="ten_1",
        original_filename="India's Strategic Interests.pdf",
        job_id="job_approve_test",
        total_units=274,
    )
    job = store.update_job_progress("job_approve_test", status="COMPLETED", completed_units=274, total_units=274)

    class _ClickApproveSt(_FakeSt):
        def __init__(self):
            super().__init__()
            self.reran = False

        def button(self, label, *args, **kwargs):
            self.buttons.append(label)
            return "Approve & Close Review" in str(label)

        def checkbox(self, label, value=False, **kwargs):
            return value

        def rerun(self):
            self.reran = True

    fake_st = _ClickApproveSt()
    called_gen = []

    def _fast_reuse(jrec, skip_polish):
        called_gen.append((jrec["id"], skip_polish))
        return {"final_output_path": str(tmp_path / "existing.pdf"), "filename": "existing.pdf", "reused_existing": True}

    render_guided_outcome_workspace(
        fake_st,
        job_record=job,
        durable_store=store,
        user_id="admin",
        tenant_id="ten_1",
        on_generate_final_artifacts=_fast_reuse,
    )

    assert len(called_gen) == 1
    assert fake_st.reran is True
    # Reload from SQLite (simulates F5 refresh) -> MUST be OUTCOME_READY (Step 4)
    reloaded = store.get_job(job_id="job_approve_test", user_id="admin", tenant_id="ten_1")
    assert reloaded is not None
    assert reloaded["status"] == "OUTCOME_READY"
    assert int(reloaded["journey_step"]) == 4
    assert reloaded["outcome_artifacts"].get("reused_existing") is True


def test_resolve_job_download_bytes_reads_outcome_artifacts_and_closed_step5_persists(tmp_path: Path):
    from services.library_history_orchestrator import resolve_job_download_bytes

    pdf_path = tmp_path / "India_Strategic_HI_FINAL.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF\n")

    store = DurableJobStore(db_path=tmp_path / "jobs.db", artifacts_root=tmp_path / "artifacts")
    store.create_or_get_job(
        user_id="admin",
        tenant_id="ten_1",
        original_filename="India's Strategic Interests.pdf",
        job_id="job_closed_dl_1",
        total_units=274,
    )
    store.approve_review_and_set_outcome(
        "job_closed_dl_1",
        approved_by="admin",
        expected_user_id="admin",
        expected_tenant_id="ten_1",
        outcome_artifacts={"final_output_path": str(pdf_path), "filename": pdf_path.name},
        publish_gate_verdict={"can_publish": True},
    )
    closed_job = store.close_job(
        "job_closed_dl_1",
        closed_by="admin",
        expected_user_id="admin",
        expected_tenant_id="ten_1",
        publish_gate_verdict={"can_publish": True},
    )
    assert closed_job is not None
    assert not closed_job.get("final_output_path")  # Top-level column is empty after approve_review_and_set_outcome!

    # Must resolve pdf_bytes cleanly from outcome_artifacts["final_output_path"] (zero loop!)
    resolved = resolve_job_download_bytes(closed_job)
    assert resolved["pdf_bytes"] is not None
    assert resolved["pdf_bytes"].startswith(b"%PDF-1.4")
