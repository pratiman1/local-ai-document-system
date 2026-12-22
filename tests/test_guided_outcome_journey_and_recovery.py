"""
tests/test_guided_outcome_journey_and_recovery.py
-------------------------------------------------
End-to-end verification of the Guided 5-Step Outcome Journey, Failure Recovery
("Where to Pick Up") Engine, Final Outcome Hub & Closure, Browser-Reload Persistence,
and NyayaFlow AI Admin Isolation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pytest

from services.durable_job_store import DurableJobStore
from services.job_recovery_engine import (
    build_recovery_options,
    classify_failure_for_user,
    execute_recovery_action,
)
from services.workflow_navigator import compute_5step_journey_state
from web.guided_outcome_workspace import (
    build_5step_journey_bar_html,
    render_guided_outcome_workspace,
)


def test_happy_path_5step_guided_closure_and_reopen(tmp_path: Path) -> None:
    """
    Test 1: Upload (Step 1) -> Translate (Step 2) -> NEEDS_REVIEW (Step 3) ->
    Approve & Close Review -> OUTCOME_READY (Step 4) -> Mark Job Complete & Close ->
    CLOSED (Step 5) -> Reopen for Edits (back to Step 3).
    """
    store = DurableJobStore(db_path=tmp_path / "durable.db")
    job, created = store.create_or_get_job(
        user_id="adv_1",
        tenant_id="tenant_a",
        original_filename="constitution_book.pdf",
        total_units=10,
    )
    assert created is True
    jid = job["id"]

    j1 = compute_5step_journey_state(job)
    assert j1["active_step"] == 1
    assert j1["status"] == "QUEUED"

    # Simulate translation running -> completed -> Step 3 Review
    store.update_job_progress(jid, status="RUNNING", progress_percent=50.0, completed_units=5, total_units=10)
    j2 = compute_5step_journey_state(store.get_job(job_id=jid, user_id="adv_1", tenant_id="tenant_a"))
    assert j2["active_step"] == 2

    rev_job = store.transition_to_needs_review(jid)
    assert rev_job is not None
    assert rev_job["status"] == "NEEDS_REVIEW"
    j3 = compute_5step_journey_state(rev_job)
    assert j3["active_step"] == 3
    assert "Approve & Close Review" in j3["next_banner"]["cta_label"]

    # Explicit Step 3 Closure -> Step 4 Final Outcome Hub
    out_job = store.approve_review_and_set_outcome(
        jid,
        expected_user_id="adv_1",
        expected_tenant_id="tenant_a",
        approved_by="adv_1",
        skipped_ai_polish=True,
        human_locked_count=4,
        outcome_artifacts={"pdf_path": "final.pdf", "docx_path": "final.docx"},
    )
    assert out_job is not None
    assert out_job["status"] == "OUTCOME_READY"
    assert out_job["review_signoff"]["skipped_ai_polish"] is True
    j4 = compute_5step_journey_state(out_job)
    assert j4["active_step"] == 4
    assert "Mark Job Complete & Close" in j4["next_banner"]["cta_label"]

    # Explicit Step 4 Closure -> Step 5 Closed & Archived
    closed_job = store.close_job(jid, closed_by="adv_1", expected_user_id="adv_1", expected_tenant_id="tenant_a")
    assert closed_job is not None
    assert closed_job["status"] == "CLOSED"
    assert closed_job["closed_at"] != ""
    j5 = compute_5step_journey_state(closed_job)
    assert j5["active_step"] == 5
    assert all(s["state"] == "done" for s in j5["steps"])

    # Reopen for Edits -> back to Step 3
    reopened = store.reopen_job_for_edits(jid, reopened_by="adv_1", expected_user_id="adv_1", expected_tenant_id="tenant_a")
    assert reopened is not None
    assert reopened["status"] == "NEEDS_REVIEW"
    assert reopened["closed_at"] == ""
    assert compute_5step_journey_state(reopened)["active_step"] == 3


def test_mid_book_failure_page5_and_all_4_recovery_actions(tmp_path: Path) -> None:
    """
    Test 2: Simulate failure on Page 5 of 10 -> verify exact failed page & Pages 1-4 preserved ->
    verify all 4 recovery actions (`retry_from_point`, `retry_with_fallback`, `skip_and_continue`,
    `close_partial`).
    """
    store = DurableJobStore(db_path=tmp_path / "durable.db")
    job, _ = store.create_or_get_job(
        user_id="adv_2",
        tenant_id="tenant_b",
        original_filename="mahabharata_vol1.pdf",
        total_units=10,
    )
    jid = job["id"]
    store.update_job_progress(jid, status="RUNNING", progress_percent=40.0, completed_units=4, total_units=10)

    fc = classify_failure_for_user(
        "HTTP 402 insufficient balance on DigitalOcean Serverless Inference",
        failed_page=5,
        total_pages=10,
        failed_stage="Picture Text Inpainting",
        succeeded_pages=[1, 2, 3, 4],
    )
    assert fc["failed_page"] == 5
    assert fc["succeeded_pages"] == [1, 2, 3, 4]
    assert "Pages 1–4" in fc["succeeded_summary"]
    assert "quota" in fc["plain_reason"].lower() or "balance" in fc["plain_reason"].lower()

    failed_job = store.record_action_required(jid, failure_checkpoint=fc)
    assert failed_job is not None
    assert failed_job["status"] == "ACTION_REQUIRED"

    plan = build_recovery_options(failed_job)
    assert "Page 5 of 10" in plan["headline"]
    assert [a["action_id"] for a in plan["actions"]] == [
        "retry_from_point",
        "retry_with_fallback",
        "skip_and_continue",
        "close_partial",
    ]

    # Action 1: Retry From Failed Point (Page 5, preserving Pages 1-4)
    r1 = execute_recovery_action(store, jid, user_id="adv_2", tenant_id="tenant_b", action="retry_from_point")
    assert r1["ok"] is True
    assert r1["resume_from_page"] == 5
    assert r1["job"]["status"] == "RESUMING"

    # Action 2: Retry With Fallback Mode
    store.record_action_required(jid, failure_checkpoint=fc)
    r2 = execute_recovery_action(store, jid, user_id="adv_2", tenant_id="tenant_b", action="retry_with_fallback")
    assert r2["ok"] is True
    assert r2["resume_from_page"] == 5
    assert r2["job"]["checkpoint_data"]["fallback_mode"] != ""

    # Action 3: Skip Page 5 (NEEDS_HUMAN_FIX) & Continue from Page 6
    store.record_action_required(jid, failure_checkpoint=fc)
    r3 = execute_recovery_action(store, jid, user_id="adv_2", tenant_id="tenant_b", action="skip_and_continue")
    assert r3["ok"] is True
    assert r3["skipped_page"] == 5
    assert r3["resume_from_page"] == 6
    assert "5" in r3["job"]["checkpoint_data"]["needs_human_fix_pages"]

    # Action 4: Close With Partial Outcome (Pages 1-4 -> Step 3 Review)
    store.record_action_required(jid, failure_checkpoint=fc)
    r4 = execute_recovery_action(store, jid, user_id="adv_2", tenant_id="tenant_b", action="close_partial")
    assert r4["ok"] is True
    assert r4["partial_outcome"] is True
    assert r4["job"]["status"] == "NEEDS_REVIEW"
    assert r4["job"]["checkpoint_data"]["partial_outcome"] is True


def test_browser_close_relogin_restores_exact_step_and_recovery_badges(tmp_path: Path) -> None:
    """
    Test 3: Closing the browser and logging back in (fresh DurableJobStore instance)
    automatically restores exact persisted step and top-bar recovery/ready pills.
    """
    db_file = tmp_path / "relogin_durable.db"
    store1 = DurableJobStore(db_path=db_file)

    j_fail, _ = store1.create_or_get_job(user_id="u1", tenant_id="t1", original_filename="failed_book.pdf", total_units=8)
    store1.record_action_required(
        j_fail["id"],
        failure_checkpoint=classify_failure_for_user("Ollama timeout", failed_page=3, total_pages=8, succeeded_pages=[1, 2]),
    )
    j_ready, _ = store1.create_or_get_job(user_id="u1", tenant_id="t1", original_filename="ready_book.pdf", total_units=4)
    store1.approve_review_and_set_outcome(j_ready["id"], approved_by="u1", expected_user_id="u1", expected_tenant_id="t1")

    # Simulate browser close & fresh server/session re-login
    store2 = DurableJobStore(db_path=db_file)
    summary = store2.get_recovery_and_ready_summary(user_id="u1", tenant_id="t1")
    assert len(summary["needs_recovery"]) == 1
    assert summary["needs_recovery"][0]["id"] == j_fail["id"]
    assert summary["needs_recovery"][0]["failure_checkpoint"]["failed_page"] == 3
    assert len(summary["outcome_ready"]) == 1
    assert summary["outcome_ready"][0]["id"] == j_ready["id"]

    # Journey bar HTML renders error badge for failed job
    j_state = compute_5step_journey_state(summary["needs_recovery"][0])
    assert j_state["action_required"] is True
    html = build_5step_journey_bar_html(j_state)
    assert "⚠️" in html


def test_nyayaflow_handoff_strictly_hidden_when_admin_disables_module(tmp_path: Path) -> None:
    """
    Test 4: Verify `Send Final Document to NyayaFlow Case` appears when NyayaFlow AI is ON
    and is completely hidden when Admin turns NyayaFlow AI OFF.
    """
    store = DurableJobStore(db_path=tmp_path / "nf_iso.db")
    job, _ = store.create_or_get_job(user_id="u1", tenant_id="t1", original_filename="judgment.pdf", total_units=2)
    out_job = store.approve_review_and_set_outcome(job["id"], approved_by="u1", expected_user_id="u1", expected_tenant_id="t1")
    assert out_job is not None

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
        def __init__(self) -> None:
            self.session_state: Dict[str, Any] = {}
            self.buttons: List[str] = []

        def container(self, **_kw: Any) -> _FakeCol:
            return _FakeCol(self)

        def columns(self, spec: Any) -> List[_FakeCol]:
            n = spec if isinstance(spec, int) else len(spec)
            return [_FakeCol(self) for _ in range(n)]

        def markdown(self, *a: Any, **kw: Any) -> None:
            return None

        def success(self, *a: Any, **kw: Any) -> None:
            return None

        def info(self, *a: Any, **kw: Any) -> None:
            return None

        def warning(self, *a: Any, **kw: Any) -> None:
            return None

        def error(self, *a: Any, **kw: Any) -> None:
            return None

        def caption(self, *a: Any, **kw: Any) -> None:
            return None

        def download_button(self, label: str, **kw: Any) -> bool:
            self.buttons.append(label)
            return False

        def button(self, label: str, **kw: Any) -> bool:
            self.buttons.append(label)
            return False

    # Case A: NyayaFlow ON -> handoff button rendered
    st_on = _FakeSt()
    render_guided_outcome_workspace(
        st_on,
        job_record=out_job,
        durable_store=store,
        user_id="u1",
        tenant_id="t1",
        nyayaflow_enabled=True,
    )
    assert any("NyayaFlow" in b for b in st_on.buttons)

    # Case B: NyayaFlow OFF -> handoff button strictly hidden
    st_off = _FakeSt()
    render_guided_outcome_workspace(
        st_off,
        job_record=out_job,
        durable_store=store,
        user_id="u1",
        tenant_id="t1",
        nyayaflow_enabled=False,
    )
    assert not any("NyayaFlow" in b for b in st_off.buttons)
    assert any("Mark Job Complete & Close" in b for b in st_off.buttons)
