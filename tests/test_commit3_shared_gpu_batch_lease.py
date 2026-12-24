"""
Commit 3 Regression Tests: Shared Multi-Book H100 Session Lease (`EphemeralGpuLease`).
  1. 3-book batch reuses ONE warm H100 droplet (`create=1`, `deploy=1`, `destroy=1`),
     cleans up finished `/tmp/klingua_job_*` dirs between books, and completes all 3 handoffs.
  2. Exception mid-batch (Book 2) still triggers guaranteed `destroy_droplet_verified` exactly once.
  3. Single-book call with `existing_lease=None` creates & destroys 1 droplet (backward-compatible).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

import services.gpu_ephemeral_orchestrator as orch
from services.storage_manager import StorageManager
from services.tenant_context import create_verified_context_issuer

_ISSUER = create_verified_context_issuer("test_commit3_lease")


class _FakeDoClient:
    def __init__(self) -> None:
        self.created: List[str] = []
        self.destroyed: List[int] = []

    def resolve_snapshot_by_name(self, *, current_user, exact_name):
        return {"id": "260521721", "name": exact_name, "regions": ["nyc2"]}

    def create_ephemeral_gpu_droplet(self, *, current_user, name, snapshot_id, ssh_keys, region, size_slug):
        self.created.append(name)
        return {"ok": True, "data": {"droplet": {"id": 990001}}}

    def get_droplet(self, *, current_user, droplet_id):
        return {
            "ok": True,
            "data": {
                "droplet": {
                    "id": droplet_id,
                    "status": "active",
                    "networks": {"v4": [{"ip_address": "198.51.100.42", "type": "public"}]},
                }
            },
        }

    def destroy_droplet_verified(self, *, current_user, droplet_id, **kw):
        self.destroyed.append(int(droplet_id))
        return {"ok": True, "status": 204}


def _patch_ssh_and_handoff(monkeypatch, *, fail_on_job_substr: str = ""):
    deploys: List[str] = []
    rm_rf_cmds: List[str] = []
    handoffs: List[str] = []

    monkeypatch.setattr(
        orch,
        "deploy_worker_release_over_ssh",
        lambda **kw: (deploys.append(kw["host"]) or {"ok": True, "git_sha": "abc1234"}),
    )

    def _fake_subproc_run(argv, **kw):
        cmd_tail = str(argv[-1]) if argv else ""
        if cmd_tail == "echo READY":
            return subprocess.CompletedProcess(argv, 0, stdout="READY\n", stderr="")
        if "rm -rf /tmp/klingua_job_" in cmd_tail:
            rm_rf_cmds.append(cmd_tail)
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        if "progress.json" in cmd_tail:
            if fail_on_job_substr and fail_on_job_substr in cmd_tail:
                prog = {"status": "failed", "error": "simulated_worker_crash"}
            else:
                prog = {
                    "status": "completed",
                    "fraction": 1.0,
                    "stage_num": 5,
                    "completed_pages": 6,
                    "total_pages": 6,
                    "peak_gpu_util_pct": 95.0,
                    "peak_gpu_mem_mb": 14200.0,
                }
            return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(prog), stderr="")
        # Stage & start worker
        return subprocess.CompletedProcess(argv, 0, stdout="12345\n", stderr="")

    monkeypatch.setattr(orch.subprocess, "run", _fake_subproc_run)

    def _fake_pull(**kw):
        handoffs.append(kw["remote_job_dir"])
        return {
            "ok": True,
            "manifest": {"page_count": 6, "files": []},
            "promoted_languages": {"hin": {}},
            "tm_merged_count": 5,
            "gpu_stage_telemetry": {"overall_gpu": {"gpu_util_avg_pct": 91.0}, "stages": {"translate": {"wall_seconds": 10.2}}},
        }

    monkeypatch.setattr(orch, "pull_and_verify_worker_handoff", _fake_pull)
    return deploys, rm_rf_cmds, handoffs


def test_3_book_batch_reuses_single_warm_h100_lease(tmp_path: Path, monkeypatch):
    deploys, rm_rf_cmds, handoffs = _patch_ssh_and_handoff(monkeypatch)
    fake_do = _FakeDoClient()
    sm = StorageManager(base_dir=tmp_path / "storage")
    ledger = orch.GpuFleetRunLedger(db_path=tmp_path / "storage" / "gpu_fleet_runs.db")
    ctx0 = _ISSUER.issue(tenant_id="ten_batch1", user_id="usr_1", job_id="job_batch_main")

    with orch.EphemeralGpuLease(
        ctx=ctx0,
        storage_manager=sm,
        repo_root=tmp_path,
        api_token="dop_v1_fake",
        node1_droplet_id="100000001",
        ledger=ledger,
        do_client=fake_do,
    ) as lease:
        for i in range(1, 4):
            ctx_i = ctx0.with_job(f"job_batch_main_b{i}")
            out = orch.run_ephemeral_gpu_translation_job(
                file_bytes=b"%PDF-1.4 fake",
                original_filename=f"book_{i}.pdf",
                source_lang="eng",
                target_langs=["hin"],
                domain_profile="general",
                book_context=f"book_{i}",
                ctx=ctx_i,
                storage_manager=sm,
                repo_root=tmp_path,
                api_token="dop_v1_fake",
                node1_droplet_id="100000001",
                poll_interval_seconds=0.01,
                ledger=ledger,
                do_client=fake_do,
                existing_lease=lease,
            )
            assert out["ok"] is True

    assert len(fake_do.created) == 1
    assert len(deploys) == 1
    assert len(handoffs) == 3
    assert len(rm_rf_cmds) == 3
    assert fake_do.destroyed == [990001]
    row = ledger.list_recent_runs(limit=1)[0]
    assert row["status"] == "destroyed"
    assert row["peak_gpu_util_pct"] == 95.0
    assert row["avg_gpu_util_pct"] == 91.0


def test_shared_lease_destroys_h100_on_mid_batch_error(tmp_path: Path, monkeypatch):
    _patch_ssh_and_handoff(monkeypatch, fail_on_job_substr="_b2")
    fake_do = _FakeDoClient()
    sm = StorageManager(base_dir=tmp_path / "storage")
    ledger = orch.GpuFleetRunLedger(db_path=tmp_path / "storage" / "gpu_fleet_runs.db")
    ctx0 = _ISSUER.issue(tenant_id="ten_batch2", user_id="usr_1", job_id="job_fail_main")

    with pytest.raises(RuntimeError, match="simulated_worker_crash"):
        with orch.EphemeralGpuLease(
            ctx=ctx0,
            storage_manager=sm,
            repo_root=tmp_path,
            api_token="dop_v1_fake",
            node1_droplet_id="100000001",
            ledger=ledger,
            do_client=fake_do,
        ) as lease:
            for i in (1, 2):
                orch.run_ephemeral_gpu_translation_job(
                    file_bytes=b"%PDF-1.4 fake",
                    original_filename=f"book_{i}.pdf",
                    source_lang="eng",
                    target_langs=["hin"],
                    domain_profile="general",
                    book_context=f"book_{i}",
                    ctx=ctx0.with_job(f"job_fail_main_b{i}"),
                    storage_manager=sm,
                    repo_root=tmp_path,
                    api_token="dop_v1_fake",
                    node1_droplet_id="100000001",
                    poll_interval_seconds=0.01,
                    ledger=ledger,
                    do_client=fake_do,
                    existing_lease=lease,
                )

    assert len(fake_do.created) == 1
    assert fake_do.destroyed == [990001]
    assert ledger.list_recent_runs(limit=1)[0]["status"] == "failed_destroyed"


def test_single_book_without_lease_remains_backward_compatible(tmp_path: Path, monkeypatch):
    deploys, rm_rf_cmds, handoffs = _patch_ssh_and_handoff(monkeypatch)
    fake_do = _FakeDoClient()
    sm = StorageManager(base_dir=tmp_path / "storage")
    ledger = orch.GpuFleetRunLedger(db_path=tmp_path / "storage" / "gpu_fleet_runs.db")
    ctx = _ISSUER.issue(tenant_id="ten_single", user_id="usr_1", job_id="job_single_1")

    out = orch.run_ephemeral_gpu_translation_job(
        file_bytes=b"%PDF-1.4 fake",
        original_filename="solo.pdf",
        source_lang="eng",
        target_langs=["hin"],
        domain_profile="general",
        book_context="solo",
        ctx=ctx,
        storage_manager=sm,
        repo_root=tmp_path,
        api_token="dop_v1_fake",
        node1_droplet_id="100000001",
        poll_interval_seconds=0.01,
        ledger=ledger,
        do_client=fake_do,
    )
    assert out["ok"] is True
    assert len(fake_do.created) == 1
    assert len(deploys) == 1
    assert len(handoffs) == 1
    assert len(rm_rf_cmds) == 0
    assert fake_do.destroyed == [990001]
