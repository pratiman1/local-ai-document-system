"""
tests/test_job_store_ownership.py
---------------------------------
Job-store mutators that used to take only a `job_id` must not let one user/tenant act on another's job.
A job owned by someone else behaves exactly like a missing job (no information leak).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from services.durable_job_store import DurableJobStore, JobOwnershipError

A = {"expected_user_id": "alice", "expected_tenant_id": "tenant_a"}
B = {"expected_user_id": "bob", "expected_tenant_id": "tenant_b"}
A_WRONG_TENANT = {"expected_user_id": "alice", "expected_tenant_id": "tenant_b"}


@pytest.fixture()
def store(tmp_path: Path) -> DurableJobStore:
    return DurableJobStore(db_path=tmp_path / "jobs.db", artifacts_root=tmp_path / "artifacts")


def _job(store: DurableJobStore, **kw):
    job, _ = store.create_or_get_job(user_id="alice", tenant_id="tenant_a", original_filename="book.pdf", total_units=4, **kw)
    return job["id"]


@pytest.mark.parametrize("attacker", [B, A_WRONG_TENANT], ids=["other_user", "same_user_other_tenant"])
def test_every_mutator_treats_foreign_job_as_missing_and_leaves_it_untouched(store, attacker):
    jid = _job(store)
    store.update_job_progress(jid, status="RUNNING", progress_percent=40.0)
    before = store.get_job(user_id="alice", tenant_id="tenant_a", job_id=jid)

    assert store.update_job_progress(jid, status="FAILED", progress_percent=0.0, **attacker) is None
    assert store.save_final_artifact(jid, data=b"%PDF-evil", filename="x.pdf", **attacker) is None
    assert store.record_action_required(jid, failure_checkpoint={"failed_page": 1}, **attacker) is None
    assert store.transition_to_needs_review(jid, **attacker) is None
    assert store.approve_review_and_set_outcome(jid, approved_by="mallory", **attacker) is None
    assert store.close_job(jid, closed_by="mallory", **attacker) is None
    assert store.reopen_job_for_edits(jid, reopened_by="mallory", **attacker) is None

    after = store.get_job(user_id="alice", tenant_id="tenant_a", job_id=jid)
    assert after == before  # not even updated_at moved
    assert not (store.artifacts_root.exists() and any(store.artifacts_root.rglob("x.pdf")))


def test_owner_can_still_do_everything(store):
    jid = _job(store)
    assert store.update_job_progress(jid, status="RUNNING", progress_percent=10.0, **A)["status"] == "RUNNING"
    assert store.transition_to_needs_review(jid, **A)["status"] == "NEEDS_REVIEW"
    assert store.approve_review_and_set_outcome(jid, approved_by="alice", **A)["status"] == "OUTCOME_READY"
    assert store.close_job(jid, closed_by="alice", **A)["status"] == "CLOSED"
    assert store.reopen_job_for_edits(jid, reopened_by="alice", **A)["status"] == "NEEDS_REVIEW"
    assert store.save_final_artifact(jid, data=b"%PDF-ok", filename="ok.pdf", **A)


def test_owner_arguments_must_come_as_a_pair(store):
    jid = _job(store)
    with pytest.raises(ValueError):
        store.update_job_progress(jid, status="RUNNING", expected_user_id="alice")


def test_user_facing_mutators_require_an_owner_in_server_mode_only(store, monkeypatch):
    jid = _job(store)
    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    for call in (
        lambda: store.close_job(jid, closed_by="x"),
        lambda: store.reopen_job_for_edits(jid, reopened_by="x"),
        lambda: store.approve_review_and_set_outcome(jid, approved_by="x"),
    ):
        with pytest.raises(JobOwnershipError):
            call()
    assert store.get_job(user_id="alice", tenant_id="tenant_a", job_id=jid)["status"] == "QUEUED"
    # internal worker/recovery paths still work without a UI owner
    assert store.update_job_progress(jid, status="RUNNING")["status"] == "RUNNING"
    monkeypatch.setenv("APP_EXECUTION_MODE", "desktop")
    assert store.close_job(jid, closed_by="x")["status"] == "CLOSED"


def test_create_or_get_job_never_returns_resumes_or_overwrites_another_owners_job(store):
    jid = _job(store, job_id="bg_victim000001")
    store.update_job_progress(jid, status="RUNNING", progress_percent=60.0)
    snapshot = store.get_job(user_id="alice", tenant_id="tenant_a", job_id=jid)

    # RUNNING victim: used to be returned verbatim to the caller (cross-tenant disclosure)
    with pytest.raises(JobOwnershipError):
        store.create_or_get_job(user_id="bob", tenant_id="tenant_b", job_id=jid, original_filename="evil.pdf",
                                input_bytes=b"%PDF-attacker")
    store.update_job_progress(jid, status="COMPLETED")
    # finished victim: used to be reset to QUEUED with the attacker's input and checkpoint merged in
    with pytest.raises(JobOwnershipError):
        store.create_or_get_job(user_id="bob", tenant_id="tenant_b", job_id=jid, original_filename="evil.pdf",
                                input_bytes=b"%PDF-attacker", checkpoint_data={"evil": True})
    # same user id in a different tenant is a different owner
    with pytest.raises(JobOwnershipError):
        store.create_or_get_job(user_id="alice", tenant_id="tenant_b", job_id=jid)

    now = store.get_job(user_id="alice", tenant_id="tenant_a", job_id=jid)
    assert now["status"] == "COMPLETED"
    assert now["input_payload_path"] == snapshot["input_payload_path"]
    assert "evil" not in str(now.get("checkpoint_data"))
    assert not any(store.artifacts_root.rglob("input_payload*")) or all(
        "tenant_b" not in str(p) for p in store.artifacts_root.rglob("input_payload*")
    )


def test_owner_can_still_resume_their_own_job_in_place(store):
    jid = _job(store, job_id="bg_resume0000001")
    store.update_job_progress(jid, status="FAILED")
    job, created = store.create_or_get_job(user_id="alice", tenant_id="tenant_a", job_id=jid, original_filename="book.pdf")
    assert created is True and job["id"] == jid and job["status"] == "QUEUED"
