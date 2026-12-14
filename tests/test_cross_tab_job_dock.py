"""
tests/test_cross_tab_job_dock.py
--------------------------------
Verifies that the Persistent Cross-Tab Visual Job & Recovery Dock:
  1. Keeps `⚠️ Resume Interrupted / Failed Job` consistently visible across ALL tabs
     (`translate`, `word`, `ai_corr`, `books`, `nyayaflow`, `gov`, `threads`).
  2. Never vanishes during `ACTION_REQUIRED -> RESUMING -> RUNNING -> NEEDS_REVIEW -> OUTCOME_READY`
     and visually displays progress bar, page progress, and active stage label.
  3. Opens the inline 4-Action Recovery Drawer right on non-translate tabs (e.g., `gov`, `books`)
     without losing user context.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from services.durable_job_store import DurableJobStore
from services.job_recovery_engine import classify_failure_for_user, execute_recovery_action
from web.guided_outcome_workspace import render_cross_tab_job_dock


class _FakeCol:
    def __init__(self, parent: "_FakeSt") -> None:
        self._p = parent

    def __enter__(self) -> "_FakeCol":
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._p, name)


class _FakeSt:
    def __init__(self, initial_state: Dict[str, Any] | None = None) -> None:
        self.session_state: Dict[str, Any] = dict(initial_state or {})
        self.buttons: List[str] = []
        self.markdowns: List[str] = []
        self.progress_vals: List[float] = []
        self.errors: List[str] = []

    def container(self, **_kw: Any) -> _FakeCol:
        return _FakeCol(self)

    def expander(self, *a: Any, **kw: Any) -> _FakeCol:
        return _FakeCol(self)

    def columns(self, spec: Any) -> List[_FakeCol]:
        n = spec if isinstance(spec, int) else len(spec)
        return [_FakeCol(self) for _ in range(n)]

    def markdown(self, body: str, **_kw: Any) -> None:
        self.markdowns.append(str(body))

    def progress(self, val: float) -> None:
        self.progress_vals.append(float(val))

    def caption(self, *_a: Any, **_kw: Any) -> None:
        return None

    def code(self, *_a: Any, **_kw: Any) -> None:
        return None

    def info(self, *_a: Any, **_kw: Any) -> None:
        return None

    def success(self, *_a: Any, **_kw: Any) -> None:
        return None

    def warning(self, *_a: Any, **_kw: Any) -> None:
        return None

    def error(self, msg: str, **_kw: Any) -> None:
        self.errors.append(str(msg))

    def button(self, label: str, **_kw: Any) -> bool:
        self.buttons.append(label)
        return False

    def rerun(self) -> None:
        return None


def test_resume_interrupted_failed_job_consistent_across_all_tabs(tmp_path: Path) -> None:
    store = DurableJobStore(db_path=tmp_path / "dock_tabs.db")
    job, _ = store.create_or_get_job(
        user_id="u1",
        tenant_id="t1",
        original_filename="vedic_atlas.pdf",
        total_units=12,
    )
    store.update_job_progress(job["id"], status="RUNNING", progress_percent=33.3, completed_units=4, total_units=12)
    store.record_action_required(
        job["id"],
        failure_checkpoint=classify_failure_for_user(
            "Ollama connection refused",
            failed_page=5,
            total_pages=12,
            failed_stage="AI Polish",
            succeeded_pages=[1, 2, 3, 4],
        ),
    )

    for tab in ("translate", "word", "ai_corr", "books", "nyayaflow", "gov", "threads"):
        fake = _FakeSt()
        render_cross_tab_job_dock(
            fake,
            durable_store=store,
            user_id="u1",
            tenant_id="t1",
            active_tab_key=tab,
        )
        assert any("Resume Interrupted / Failed Job" in b for b in fake.buttons), f"Missing Resume button on tab={tab}"
        assert any("vedic_atlas.pdf" in m and "Page 4/12" in m for m in fake.markdowns), f"Missing visual status on tab={tab}"
        assert len(fake.progress_vals) == 1


def test_dock_never_vanishes_on_resuming_running_review_outcome(tmp_path: Path) -> None:
    store = DurableJobStore(db_path=tmp_path / "dock_lifecycle.db")
    job, _ = store.create_or_get_job(user_id="u1", tenant_id="t1", original_filename="book.pdf", total_units=10)
    jid = job["id"]

    # 1. ACTION_REQUIRED
    store.record_action_required(
        jid,
        failure_checkpoint=classify_failure_for_user("Timeout", failed_page=3, total_pages=10, succeeded_pages=[1, 2]),
    )
    # 2. User clicks Retry -> RESUMING (previously vanished!)
    r = execute_recovery_action(store, jid, user_id="u1", tenant_id="t1", action="retry_from_point")
    assert r["ok"] is True
    fake_resuming = _FakeSt()
    summary = render_cross_tab_job_dock(
        fake_resuming,
        durable_store=store,
        user_id="u1",
        tenant_id="t1",
        active_tab_key="books",
    )
    assert len(summary["active_running"]) == 1
    assert any("RESUMING" in m and "Resuming from Page 3 of 10" in m for m in fake_resuming.markdowns)
    assert any("Pause Job" in b for b in fake_resuming.buttons)
    assert any("Stop Job" in b for b in fake_resuming.buttons)

    # 3. NEEDS_REVIEW
    store.transition_to_needs_review(jid)
    fake_rev = _FakeSt()
    render_cross_tab_job_dock(fake_rev, durable_store=store, user_id="u1", tenant_id="t1", active_tab_key="gov")
    assert any("Review & Approve" in b for b in fake_rev.buttons)

    # 4. OUTCOME_READY
    store.approve_review_and_set_outcome(jid, approved_by="u1")
    fake_out = _FakeSt()
    render_cross_tab_job_dock(fake_out, durable_store=store, user_id="u1", tenant_id="t1", active_tab_key="nyayaflow")
    assert any("Open Final Outcome" in b for b in fake_out.buttons)


def test_inline_recovery_drawer_renders_on_any_tab(tmp_path: Path) -> None:
    store = DurableJobStore(db_path=tmp_path / "dock_drawer.db")
    job, _ = store.create_or_get_job(user_id="u1", tenant_id="t1", original_filename="case_file.pdf", total_units=6)
    jid = job["id"]
    store.record_action_required(
        jid,
        failure_checkpoint=classify_failure_for_user("Scan unreadable", failed_page=2, total_pages=6, succeeded_pages=[1]),
    )

    # Simulate user clicking the Resume button while on Admin Governance (`gov`)
    fake = _FakeSt(initial_state={"active_journey_job_id": jid, f"cross_tab_recovery_drawer_open_{jid}": True})
    render_cross_tab_job_dock(
        fake,
        durable_store=store,
        user_id="u1",
        tenant_id="t1",
        active_tab_key="gov",
    )
    assert any("Retry From Failed Point (Page 2)" in b for b in fake.buttons)
    assert any("Retry With Fallback Mode" in b for b in fake.buttons)
    assert any("Skip Page 2 & Continue" in b for b in fake.buttons)
    assert any("Close With Partial Outcome" in b for b in fake.buttons)
