"""
tests/test_durable_background_jobs.py
-------------------------------------
100% offline end-to-end verification of Session-Independent Persistent Background Tasks
& Seamless Re-Login Rehydration across all 5 required scenarios:
  - Test 1 (Logout Mid-Job): job continues running after logout/session revoke -> re-login
    rehydrates exact live progress with working Pause/Stop controls.
  - Test 2 (Complete While Logged Out): job completes while user is logged out -> re-login
    surfaces "Completed While You Were Away" with intact downloadable artifact -> clears on view.
  - Test 3 (Close Browser + Token Expiry): session token expires in AuthDatabase while worker
    is running -> worker finishes COMPLETED with zero auth errors -> fresh login retrieves output.
  - Test 4 (Multi-Tab Control & Ordered Event Replay): Pause in Tab A -> Tab B immediately
    reflects PAUSED + ordered seq_id event replay with zero duplicates -> Resume in Tab B.
  - Test 5 (Strict User Isolation + Idempotency + Server-Restart Self-Heal & Checkpoint Resume):
    User A vs User B in the same tenant see zero cross-leakage; duplicate client_request_id
    returns the same job_id without spawning a second thread; boot self-heal marks stale RUNNING
    jobs PAUSED with preserved checkpoint and resumes cleanly from saved input/checkpoint.
"""

from __future__ import annotations

import ast
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from services.auth_db import AuthDatabase
from services.background_job_runner import BackgroundJobRunner
from services.durable_job_store import DurableJobStore
from services.pipeline_controller import JobExecutionController


@dataclass
class _StubProgressEvent:
    kind: str = "progress"
    fraction: float = 0.0
    stage_num: int = 2
    stage_total: int = 5
    message: str = ""
    completed_pages: int = 0
    total_pages: int = 0
    page_number: Optional[int] = None
    original_text: Optional[str] = None
    translated_text: Optional[str] = None


def _make_runner(tmp_path: Path) -> tuple[BackgroundJobRunner, DurableJobStore]:
    store = DurableJobStore(
        db_path=tmp_path / "durable_jobs.db",
        artifacts_root=tmp_path / "durable_artifacts",
    )
    runner = BackgroundJobRunner(
        store_dir=tmp_path / "page_queue",
        durable_store=store,
    )
    return runner, store


def _make_auth_db(tmp_path: Path) -> AuthDatabase:
    return AuthDatabase(db_path=tmp_path / "auth_test.db")


def _register_verified_user(
    auth_db: AuthDatabase,
    *,
    username: str,
    email: str,
    tenant_id: str,
) -> Any:
    user = auth_db.register_user(
        username=username,
        email=email,
        password="StrongPassword!123",
        tenant_id=tenant_id,
    )
    with auth_db._connect() as conn:
        conn.execute("UPDATE users SET email_verified = 1, is_active = 1 WHERE id = ?", (user.user_id,))
    return user


# ---------------------------------------------------------------------------
# Test 1: Logout Mid-Job -> Server Continues -> Re-Login Rehydrates Live State
# ---------------------------------------------------------------------------
def test_1_logout_mid_job_continues_and_rehydrates_on_relogin(tmp_path: Path) -> None:
    auth_db = _make_auth_db(tmp_path)
    user_a = _register_verified_user(
        auth_db,
        username="advocate_a",
        email="advocate_a@example.com",
        tenant_id="tenant_chambers",
    )
    token_1 = auth_db.create_session(user_a)
    assert auth_db.verify_session(token_1) is not None

    runner, store = _make_runner(tmp_path)
    gate_page2 = threading.Event()
    gate_finish = threading.Event()
    reached_page1 = threading.Event()
    reached_page3 = threading.Event()

    def _mock_pipeline(
        event_cb,
        thread_registry=None,
        thread_record_id=None,
        controller: Optional[JobExecutionController] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        pages = []
        for pn in range(1, 6):
            if controller is not None:
                controller.wait_if_paused_or_cancelled(poll_interval=0.02)
            if pn == 2:
                gate_page2.wait(timeout=5.0)
            if pn == 4:
                gate_finish.wait(timeout=5.0)
            if controller is not None:
                controller.wait_if_paused_or_cancelled(poll_interval=0.02)
            event_cb(
                _StubProgressEvent(
                    fraction=pn / 5.0,
                    stage_num=2,
                    message=f"Translated page {pn} of 5",
                    completed_pages=pn,
                    total_pages=5,
                    page_number=pn,
                    original_text=f"Source page {pn}",
                    translated_text=f"Translated page {pn}",
                )
            )
            pages.append({"page_number": pn, "original_text": f"Source page {pn}", "translated_text": f"Translated page {pn}"})
            if pn == 1:
                reached_page1.set()
            if pn == 3:
                reached_page3.set()
        return {"pages": pages}

    jid = runner.start_job(
        tenant_id=user_a.tenant_id,
        user_id=user_a.user_id,
        original_filename="constitution_book.pdf",
        source_lang="eng",
        target_langs=("hin",),
        runner_fn=_mock_pipeline,
        input_bytes=b"%PDF-1.4 dummy book bytes",
        total_units=5,
    )
    assert reached_page1.wait(timeout=5.0)

    # User A logs out mid-job (session revoked, frontend session_state wiped)
    auth_db.revoke_session(token_1)
    assert auth_db.verify_session(token_1) is None

    # Allow server worker to keep progressing to page 3 (60%) while user is logged out
    gate_page2.set()
    assert reached_page3.wait(timeout=5.0)

    # User A logs back in with a brand-new session token
    token_2 = auth_db.create_session(user_a)
    relogged_user = auth_db.verify_session(token_2)
    assert relogged_user is not None

    # Authoritative login bootstrap immediately shows live progress >= 60%
    boot = runner.get_active_and_recent_for_user(
        user_id=relogged_user.user_id,
        tenant_id=relogged_user.tenant_id,
    )
    assert len(boot["active_jobs"]) == 1
    active = boot["active_jobs"][0]
    assert active["id"] == jid
    assert active["status"] == "RUNNING"
    assert active["progress_percent"] >= 60.0
    assert active["completed_units"] >= 3

    # Working Pause & Resume after re-login
    assert runner.pause_job(relogged_user.tenant_id, jid, user_id=relogged_user.user_id) is True
    assert runner.resume_job(relogged_user.tenant_id, jid, user_id=relogged_user.user_id) is True
    gate_finish.set()
    assert runner.wait_for_job(relogged_user.tenant_id, jid, timeout=5.0)

    final_row = store.get_job(user_id=relogged_user.user_id, tenant_id=relogged_user.tenant_id, job_id=jid)
    assert final_row is not None
    assert final_row["status"] == "COMPLETED"
    assert final_row["progress_percent"] == 100.0


# ---------------------------------------------------------------------------
# Test 2: Complete While Logged Out -> "Completed While Away" + Artifact Download
# ---------------------------------------------------------------------------
def test_2_complete_while_logged_out_surfaces_banner_and_artifact(tmp_path: Path) -> None:
    auth_db = _make_auth_db(tmp_path)
    user_a = _register_verified_user(
        auth_db,
        username="writer_b",
        email="writer_b@example.com",
        tenant_id="tenant_pub",
    )
    tok = auth_db.create_session(user_a)
    runner, _store = _make_runner(tmp_path)

    gate_run = threading.Event()
    expected_pdf = b"%PDF-1.4 translated final exact fidelity output"

    def _mock_complete_pipeline(event_cb, thread_registry=None, thread_record_id=None, **kwargs) -> Dict[str, Any]:
        gate_run.wait(timeout=5.0)
        event_cb(
            _StubProgressEvent(
                fraction=1.0,
                stage_num=5,
                message="Finished page 1",
                completed_pages=1,
                total_pages=1,
                page_number=1,
                original_text="Hello",
                translated_text="नमस्ते",
            )
        )
        return {
            "pages": [{"page_number": 1, "original_text": "Hello", "translated_text": "नमस्ते"}],
            "exact_copy_artifact": {
                "bytes": expected_pdf,
                "filename": "novel_hin.pdf",
                "mime": "application/pdf",
            },
        }

    jid = runner.start_job(
        tenant_id=user_a.tenant_id,
        user_id=user_a.user_id,
        original_filename="novel.pdf",
        runner_fn=_mock_complete_pipeline,
        input_bytes=b"%PDF-1.4 source",
        total_units=1,
    )

    # Logout before job finishes
    auth_db.revoke_session(tok)
    gate_run.set()
    assert runner.wait_for_job(user_a.tenant_id, jid, timeout=5.0)

    # User logs back in -> job appears in completed_unviewed with downloadable bytes
    boot = runner.get_active_and_recent_for_user(user_id=user_a.user_id, tenant_id=user_a.tenant_id)
    assert len(boot["completed_unviewed"]) == 1
    done_job = boot["completed_unviewed"][0]
    assert done_job["id"] == jid
    assert done_job["status"] == "COMPLETED"

    art = runner.read_final_artifact_bytes(user_id=user_a.user_id, tenant_id=user_a.tenant_id, job_id=jid)
    assert art is not None
    assert art[0] == expected_pdf
    assert art[1] == "novel_hin.pdf"
    assert art[2] == "application/pdf"

    # Marking viewed clears the "Completed While Away" banner
    assert runner.mark_job_viewed(user_id=user_a.user_id, tenant_id=user_a.tenant_id, job_id=jid) is True
    boot_after = runner.get_active_and_recent_for_user(user_id=user_a.user_id, tenant_id=user_a.tenant_id)
    assert boot_after["completed_unviewed"] == []


# ---------------------------------------------------------------------------
# Test 3: Close Browser + Access Token Expiry -> Worker Finishes Without Auth Error
# ---------------------------------------------------------------------------
def test_3_token_expiry_does_not_fail_server_worker(tmp_path: Path) -> None:
    auth_db = _make_auth_db(tmp_path)
    user_a = _register_verified_user(
        auth_db,
        username="counsel_c",
        email="counsel_c@example.com",
        tenant_id="tenant_hc",
    )
    tok = auth_db.create_session(user_a)
    runner, store = _make_runner(tmp_path)
    gate = threading.Event()

    def _mock_long_job(event_cb, thread_registry=None, thread_record_id=None, **kwargs) -> Dict[str, Any]:
        gate.wait(timeout=5.0)
        return {
            "pages": [{"page_number": 1, "original_text": "FIR", "translated_text": "Translated FIR"}],
            "exact_copy_artifact": {
                "bytes": b"FIR-TRANSLATED-DATA",
                "filename": "fir_eng.pdf",
                "mime": "application/pdf",
            },
        }

    jid = runner.start_job(
        tenant_id=user_a.tenant_id,
        user_id=user_a.user_id,
        original_filename="fir_scan.pdf",
        module="nyayaflow",
        job_type="vernacular_annexure",
        runner_fn=_mock_long_job,
    )

    # Simulate browser closed + token expired in AuthDatabase
    with auth_db._connect() as conn:
        conn.execute("UPDATE sessions SET expires_at = 0.0 WHERE user_id = ?", (user_a.user_id,))
    assert auth_db.verify_session(tok) is None

    # Worker completes cleanly with zero auth errors
    gate.set()
    assert runner.wait_for_job(user_a.tenant_id, jid, timeout=5.0)

    row = store.get_job(user_id=user_a.user_id, tenant_id=user_a.tenant_id, job_id=jid)
    assert row is not None
    assert row["status"] == "COMPLETED"
    assert row["module"] == "nyayaflow"
    assert row["error_details"] == ""


# ---------------------------------------------------------------------------
# Test 4: Multi-Tab Pause/Resume Sync & Duplicate-Free Ordered Event Replay
# ---------------------------------------------------------------------------
def test_4_multi_tab_control_and_ordered_event_replay(tmp_path: Path) -> None:
    runner, store = _make_runner(tmp_path)
    p1_done = threading.Event()
    p2_gate = threading.Event()

    def _mock_pausable(
        event_cb,
        thread_registry=None,
        thread_record_id=None,
        controller: Optional[JobExecutionController] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        pages = []
        for pn in (1, 2, 3):
            if controller is not None:
                controller.wait_if_paused_or_cancelled(poll_interval=0.02)
            event_cb(
                _StubProgressEvent(
                    fraction=pn / 3.0,
                    message=f"Page {pn} done",
                    completed_pages=pn,
                    total_pages=3,
                    page_number=pn,
                    original_text=f"Orig {pn}",
                    translated_text=f"Trans {pn}",
                )
            )
            pages.append({"page_number": pn, "original_text": f"Orig {pn}", "translated_text": f"Trans {pn}"})
            if pn == 1:
                p1_done.set()
                p2_gate.wait(timeout=5.0)
        return {"pages": pages}

    jid = runner.start_job(
        tenant_id="tenant_sync",
        user_id="user_multi",
        original_filename="brief.pdf",
        runner_fn=_mock_pausable,
        total_units=3,
    )
    assert p1_done.wait(timeout=5.0)

    # Tab A clicks Pause
    assert runner.pause_job("tenant_sync", jid, user_id="user_multi") is True
    p2_gate.set()

    # Wait briefly for worker to hit controller.checkpoint() and enter PAUSED
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        snap_tab_b = store.get_job(user_id="user_multi", tenant_id="tenant_sync", job_id=jid)
        if snap_tab_b and snap_tab_b["status"] == "PAUSED":
            break
        time.sleep(0.05)

    # Tab B sees PAUSED immediately and replays events from seq_id=0
    snap_tab_b = store.get_job(user_id="user_multi", tenant_id="tenant_sync", job_id=jid)
    assert snap_tab_b is not None
    assert snap_tab_b["status"] == "PAUSED"

    ev_batch_1 = runner.get_job_events_since(
        user_id="user_multi",
        tenant_id="tenant_sync",
        job_id=jid,
        last_seq_id=0,
    )
    assert len(ev_batch_1["events"]) >= 2
    seq_cursor = ev_batch_1["latest_seq_id"]
    seqs_1 = [e["seq_id"] for e in ev_batch_1["events"]]
    assert seqs_1 == sorted(seqs_1)

    # Tab B clicks Resume -> completes cleanly
    assert runner.resume_job("tenant_sync", jid, user_id="user_multi") is True
    assert runner.wait_for_job("tenant_sync", jid, timeout=5.0)

    # Incremental replay from seq_cursor returns ONLY new events (zero duplicates)
    ev_batch_2 = runner.get_job_events_since(
        user_id="user_multi",
        tenant_id="tenant_sync",
        job_id=jid,
        last_seq_id=seq_cursor,
    )
    seqs_2 = [e["seq_id"] for e in ev_batch_2["events"]]
    assert len(seqs_2) >= 1
    assert min(seqs_2) > seq_cursor
    assert set(seqs_1).isdisjoint(set(seqs_2))


# ---------------------------------------------------------------------------
# Test 5: User Isolation + Idempotency + Boot Self-Heal & Checkpoint Resume
# ---------------------------------------------------------------------------
def test_5_user_isolation_idempotency_and_boot_self_heal(tmp_path: Path) -> None:
    runner, store = _make_runner(tmp_path)
    gate = threading.Event()
    started_count = 0

    def _mock_job(event_cb, thread_registry=None, thread_record_id=None, **kwargs) -> Dict[str, Any]:
        nonlocal started_count
        started_count += 1
        gate.wait(timeout=5.0)
        return {"pages": [{"page_number": 1, "original_text": "A", "translated_text": "B"}]}

    # Idempotent client_request_id: double-click must NOT spawn two jobs
    jid1 = runner.start_job(
        tenant_id="shared_firm",
        user_id="user_alpha",
        original_filename="confidential_petition.pdf",
        runner_fn=_mock_job,
        client_request_id="req_abc_123",
        input_bytes=b"ORIGINAL-PDF-PAYLOAD",
        total_units=4,
    )
    jid2 = runner.start_job(
        tenant_id="shared_firm",
        user_id="user_alpha",
        original_filename="confidential_petition.pdf",
        runner_fn=_mock_job,
        client_request_id="req_abc_123",
        input_bytes=b"ORIGINAL-PDF-PAYLOAD",
        total_units=4,
    )
    assert jid1 == jid2

    # User B in the SAME tenant must see ZERO leakage and cannot pause/stop/read User A's job
    assert runner.list_jobs("shared_firm", user_id="user_beta") == []
    assert runner.get_job("shared_firm", jid1, user_id="user_beta") is None
    assert runner.pause_job("shared_firm", jid1, user_id="user_beta") is False
    assert runner.cancel_job("shared_firm", jid1, user_id="user_beta") is False
    boot_b = runner.get_active_and_recent_for_user(user_id="user_beta", tenant_id="shared_firm")
    assert boot_b["active_jobs"] == []
    assert boot_b["recent_jobs"] == []

    gate.set()
    assert runner.wait_for_job("shared_firm", jid1, timeout=5.0)
    assert started_count == 1

    # Server restart self-heal: simulate a job interrupted mid-flight in DB
    stale_row, created = store.create_or_get_job(
        user_id="user_alpha",
        tenant_id="shared_firm",
        original_filename="interrupted_book.pdf",
        input_bytes=b"SAVED-BOOK-BYTES",
        total_units=10,
        checkpoint_data={"last_page": 4, "source_lang": "eng", "target_langs": ["hin"]},
    )
    assert created is True
    store.update_job_progress(stale_row["id"], status="RUNNING", completed_units=4, progress_percent=40.0)

    healed_n = store.self_heal_interrupted_jobs_on_boot()
    assert healed_n == 1
    after_heal = store.get_job(user_id="user_alpha", tenant_id="shared_firm", job_id=stale_row["id"])
    assert after_heal is not None
    assert after_heal["status"] == "PAUSED"
    assert after_heal["completed_units"] == 4

    # Resume from last checkpoint receives saved file_bytes and checkpoint_data
    received: Dict[str, Any] = {}

    def _mock_resumed(event_cb, thread_registry=None, thread_record_id=None, file_bytes=None, resume_checkpoint=None, **kwargs):
        received["file_bytes"] = file_bytes
        received["resume_checkpoint"] = resume_checkpoint
        return {"pages": [{"page_number": 5, "original_text": "P5", "translated_text": "T5"}]}

    resumed_jid = runner.resume_job_from_checkpoint(
        user_id="user_alpha",
        tenant_id="shared_firm",
        job_id=stale_row["id"],
        runner_fn=_mock_resumed,
    )
    assert resumed_jid is not None
    assert runner.wait_for_job("shared_firm", resumed_jid, timeout=5.0)
    assert received["file_bytes"] == b"SAVED-BOOK-BYTES"
    assert received["resume_checkpoint"]["last_page"] == 4


def test_durable_job_store_is_100_percent_headless() -> None:
    """Enforces zero PySide6 / ui imports in durable_job_store.py and background_job_runner.py."""
    repo = Path(__file__).resolve().parents[1]
    for rel in ("services/durable_job_store.py", "services/background_job_runner.py"):
        tree = ast.parse((repo / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("PySide6")
                    assert not alias.name.startswith("ui.")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("PySide6")
                assert not mod.startswith("ui.")
