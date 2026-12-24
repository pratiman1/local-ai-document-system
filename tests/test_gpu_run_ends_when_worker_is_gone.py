"""A paid GPU run must end soon after its worker dies, survive one slow reply, and leave no 'running' ledger row."""

import json
import shutil
import subprocess
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

import services.gpu_ephemeral_orchestrator as orchestrator
from scripts.run_gpu_orphan_watchdog import run_watchdog_sweep
from services.gpu_ephemeral_orchestrator import (
    EphemeralGpuStallOrTimeoutError,
    GpuFleetRunLedger,
    run_ephemeral_gpu_translation_job,
)
from services.storage_manager import StorageManager
from services.tenant_context import TenantJobContext


@pytest.fixture
def ledger(tmp_path):
    return GpuFleetRunLedger(db_path=tmp_path / "runs.db")


@pytest.fixture
def remote(monkeypatch):
    """Runs the "remote" shell commands in a local bash, so the real poll command is exercised."""
    job_id = f"job{uuid.uuid4().hex[:8]}"
    job_dir = Path(f"/tmp/klingua_job_{job_id}")
    real_run = subprocess.run
    state = SimpleNamespace(job_id=job_id, dir=job_dir, polls=0, on_poll=lambda n: None)

    def fake_run(cmd, **kwargs):
        if kwargs.get("input") is not None:  # upload and start of the worker
            return subprocess.CompletedProcess(cmd, 0, b"", b"")
        if "worker.pid" in cmd[-1]:
            state.polls += 1
            state.on_poll(state.polls)
        return real_run(cmd, **kwargs)

    job_dir.mkdir()
    monkeypatch.setattr(orchestrator.subprocess, "run", fake_run)
    monkeypatch.setattr(orchestrator.time, "sleep", lambda _s: None)
    monkeypatch.setattr(orchestrator, "record_runtime_incident", lambda *a, **k: None)
    yield state
    shutil.rmtree(job_dir)


def _write_progress(remote, **fields):
    (remote.dir / "progress.json").write_text(json.dumps({"total_pages": 5, **fields}), encoding="utf-8")


def _run_job(remote, ledger, tmp_path):
    ledger.create_run(run_id="grun_1", job_id=remote.job_id, tenant_id="ten_g", droplet_id="77")
    lease = SimpleNamespace(
        run_id="grun_1", run_ledger=ledger, ssh_base=["bash", "-c"], droplet_id=77, pub_ip="", deploy_res={},
        boot_ready_s=0.0, t_burst0=time.monotonic(), max_wall_s=600.0, peak_util=0.0, peak_mem=0.0,
        final_ledger_status="destroyed", incident_note="", books_completed=0,
    )
    try:
        run_ephemeral_gpu_translation_job(
            file_bytes=b"%PDF-", original_filename="book.pdf", source_lang="eng", target_langs=["hin"],
            domain_profile="general", book_context="book",
            ctx=TenantJobContext(tenant_id="ten_g", user_id="usr_g", job_id=remote.job_id),
            storage_manager=StorageManager(base_dir=tmp_path / "storage"), repo_root=tmp_path, api_token="x",
            node1_droplet_id="1", existing_lease=lease,
        )
    finally:
        remote.lease = lease


def _dead_pid():
    proc = subprocess.Popen(["true"])
    proc.wait()
    return str(proc.pid)


def test_run_ends_when_the_worker_process_has_died(remote, ledger, tmp_path):
    _write_progress(remote, status="running", completed_pages=2)
    (remote.dir / "worker.pid").write_text(_dead_pid(), encoding="utf-8")

    with pytest.raises(EphemeralGpuStallOrTimeoutError, match="worker_process_exited"):
        _run_job(remote, ledger, tmp_path)

    assert remote.polls == 2
    assert remote.lease.final_ledger_status == "rescued_destroyed"


def test_one_slow_reply_does_not_end_a_run(remote, ledger, tmp_path):
    with subprocess.Popen(["sleep", "30"]) as worker:
        (remote.dir / "worker.pid").write_text(str(worker.pid), encoding="utf-8")
        _write_progress(remote, status="running", completed_pages=1)

        def on_poll(number):
            if number == 1:
                raise subprocess.TimeoutExpired("ssh", 20)
            if number == 4:
                _write_progress(remote, status="failed", error="reported by the worker")

        remote.on_poll = on_poll
        try:
            with pytest.raises(RuntimeError, match="reported by the worker"):
                _run_job(remote, ledger, tmp_path)
        finally:
            worker.kill()
    assert remote.polls == 4


class _CloudClient:
    def __init__(self, droplets=()):
        self.droplets = list(droplets)

    def list_ephemeral_gpu_droplets(self, *, current_user):
        return self.droplets


def _sweep(ledger, *, minutes_later, droplets=(), **kwargs):
    return run_watchdog_sweep(
        client=_CloudClient(droplets), ledger=ledger, node1_droplet_id="1",
        now_utc=datetime.now(timezone.utc) + timedelta(minutes=minutes_later), **kwargs,
    )


def _ledger_status(ledger):
    return ledger.list_recent_runs()[0]["status"]


def test_ledger_row_is_closed_when_its_server_is_gone(ledger):
    ledger.create_run(run_id="grun_1", job_id="j", tenant_id="t", droplet_id="77")
    ledger.update_run("grun_1", status="running")

    assert _sweep(ledger, minutes_later=5)["closed_run_ids"] == [], "the server may still be starting"
    assert _sweep(ledger, minutes_later=30, dry_run=True)["closed_run_ids"] == ["grun_1"]
    assert _ledger_status(ledger) == "running"

    assert _sweep(ledger, minutes_later=30)["closed_run_ids"] == ["grun_1"]
    assert _ledger_status(ledger) == "closed_server_gone"


def test_ledger_row_stays_open_while_its_server_exists_or_the_list_may_be_cut_off(ledger):
    ledger.create_run(run_id="grun_1", job_id="j", tenant_id="t", droplet_id="77")
    ledger.update_run("grun_1", status="running")
    just_created = (datetime.now(timezone.utc) + timedelta(minutes=29)).isoformat()
    others = [{"id": n, "name": "other", "created_at": just_created} for n in range(100, 150)]

    _sweep(ledger, minutes_later=30, droplets=[{"id": 77, "name": "own", "created_at": just_created}])
    _sweep(ledger, minutes_later=30, droplets=others)

    assert _ledger_status(ledger) == "running"
