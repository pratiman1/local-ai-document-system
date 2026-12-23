"""A full region must not fail the job when the snapshot also lives elsewhere."""

from __future__ import annotations

from services import gpu_ephemeral_orchestrator as orch
from services.do_cloud_controller import DO_ALLOWED_REGIONS
from services.gpu_ephemeral_orchestrator import _candidate_regions, _is_size_unavailable
from services.storage_manager import StorageManager


def test_home_region_is_tried_first_and_unknown_regions_are_skipped():
    other = next(r for r in sorted(DO_ALLOWED_REGIONS) if r != "nyc2")
    assert _candidate_regions([other, "not-a-region", "nyc2"]) == ["nyc2", other]


def test_only_a_capacity_refusal_is_retried():
    full = {"ok": False, "status": 422, "error": "Size is not available in this region."}
    assert _is_size_unavailable(full)
    assert not _is_size_unavailable({"ok": False, "status": 422, "error": "ssh_keys are invalid"})
    assert not _is_size_unavailable({"ok": False, "status": 0, "error": "timed out"})


def test_job_moves_to_the_next_region_when_the_first_is_full(monkeypatch, tmp_path):
    from tests import test_commit3_shared_gpu_batch_lease as lease_tests

    second = next(r for r in sorted(DO_ALLOWED_REGIONS) if r != "nyc2")
    tried = []

    class FullHomeRegion(lease_tests._FakeDoClient):
        def resolve_snapshot_by_name(self, *, current_user, exact_name):
            return {"id": "260521721", "name": exact_name, "regions": [second, "nyc2"]}

        def create_ephemeral_gpu_droplet(self, *, region, **kw):
            tried.append(region)
            if region == "nyc2":
                return {"ok": False, "status": 422, "error": "Size is not available in this region."}
            return super().create_ephemeral_gpu_droplet(region=region, **kw)

    lease_tests._patch_ssh_and_handoff(monkeypatch)
    with orch.EphemeralGpuLease(
        ctx=lease_tests._ISSUER.issue(tenant_id="ten_region", user_id="usr_1", job_id="job_region"),
        storage_manager=StorageManager(base_dir=tmp_path / "storage"),
        repo_root=tmp_path,
        api_token="dop_v1_fake",
        node1_droplet_id="100000001",
        ledger=orch.GpuFleetRunLedger(db_path=tmp_path / "storage" / "runs.db"),
        do_client=FullHomeRegion(),
    ):
        pass
    assert tried == ["nyc2", second]
