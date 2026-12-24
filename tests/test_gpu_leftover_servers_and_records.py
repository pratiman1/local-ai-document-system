"""A server whose app died during start-up goes within minutes, and each run leaves a usable record."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from scripts.run_gpu_orphan_watchdog import evaluate_droplet_for_watchdog_sweep, run_watchdog_sweep
from services import gpu_ephemeral_orchestrator as orch
from services.gpu_stage_profiler import GpuStageProfiler, parse_nvidia_smi_csv_line
from services.storage_manager import StorageManager
from tests import test_commit3_shared_gpu_batch_lease as lease_tests

NOW = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)


def _decide(status: str, *, age_min: float, silent_min: float) -> bool:
    row = {"status": status, "last_heartbeat_utc": (NOW - timedelta(minutes=silent_min)).isoformat(),
           "stall_timeout_minutes": 18}
    droplet = {"id": 1, "created_at": (NOW - timedelta(minutes=age_min)).isoformat()}
    return evaluate_droplet_for_watchdog_sweep(droplet, ledger_row=row, now_utc=NOW)["should_destroy"]


@pytest.mark.parametrize("status", ["provisioning", "booting_ssh"])
def test_a_starting_server_goes_when_the_app_falls_silent(status):
    assert _decide(status, age_min=7, silent_min=6.5)
    assert not _decide(status, age_min=9, silent_min=1), "a slow start with a living app is left alone"


def test_a_translating_server_keeps_the_longer_limit():
    assert not _decide("running", age_min=30, silent_min=15)
    assert _decide("running", age_min=30, silent_min=19)


def test_watchdog_records_what_the_leftover_server_cost(tmp_path):
    ledger = orch.GpuFleetRunLedger(db_path=tmp_path / "runs.db")
    ledger.create_run(run_id="grun_1", job_id="j", tenant_id="t", droplet_id="77")
    now = datetime.now(timezone.utc) + timedelta(minutes=30)

    class Client:
        def list_ephemeral_gpu_droplets(self, *, current_user):
            return [{"id": 77, "name": "x", "created_at": (now - timedelta(minutes=30)).isoformat()}]

        def destroy_droplet_verified(self, **_kwargs):
            return {"ok": True}

    run_watchdog_sweep(client=Client(), ledger=ledger, node1_droplet_id="1", now_utc=now)
    row = ledger.list_recent_runs()[0]
    assert row["status"] == "watchdog_destroyed"
    assert row["estimated_cost_usd"] == pytest.approx(orch.H100_HOURLY_USD_ESTIMATE / 2, abs=0.01)


def test_the_app_reports_while_the_server_starts_and_then_counts_as_running(monkeypatch, tmp_path):
    lease_tests._patch_ssh_and_handoff(monkeypatch)
    ledger = orch.GpuFleetRunLedger(db_path=tmp_path / "storage" / "runs.db")
    signs = []
    original = ledger.update_run
    monkeypatch.setattr(ledger, "update_run", lambda run_id, **kw: (signs.append(kw), original(run_id, **kw))[1])
    with orch.EphemeralGpuLease(
        ctx=lease_tests._ISSUER.issue(tenant_id="ten_a", user_id="usr_1", job_id="job_a"),
        storage_manager=StorageManager(base_dir=tmp_path / "storage"),
        repo_root=tmp_path, api_token="dop_v1_fake", node1_droplet_id="100000001",
        ledger=ledger, do_client=lease_tests._FakeDoClient(),
    ):
        assert ledger.list_recent_runs()[0]["status"] == "running"
    assert signs.count({"touch_heartbeat": True}) >= 2


def test_run_record_is_valid_json_with_facts_and_used_stages_only():
    busy = {"gpu_util_pct": 90.0, "vram_used_mib": 9000.0, "power_w": 400.0, "temp_c": 61.0}
    idle = {**busy, "gpu_util_pct": 0.0}
    overall = GpuStageProfiler._aggregate_samples([busy, idle, idle, idle])
    assert (overall["gpu_idle_share_pct"], overall["gpu_busy_share_pct"], overall["gpu_temp_peak_c"]) == (75.0, 25.0, 61.0)
    stages = {f"stage_{n}": {"wall_seconds": float(n), **overall} for n in range(12)}
    record = json.loads(orch.run_record_json({"stages": stages, "overall_gpu": overall}, boot_seconds=80.5))
    assert record["boot_seconds"] == 80.5
    assert len(record["stages"]) == 11 and "stage_0" not in record["stages"]


def test_temperature_is_read_when_the_card_reports_it():
    assert parse_nvidia_smi_csv_line("90, 40, 9000, 400.5, 61")["temp_c"] == 61.0
    assert "temp_c" not in parse_nvidia_smi_csv_line("90, 40, 9000, 400.5")
