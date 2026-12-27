"""
tests/test_nyayaflow_release_sync.py
------------------------------------
Pure-Python unit tests for Track A: automatic Node 1 -> Dedicated NyayaFlow Node 3
incremental release sync over encrypted VPC SSH with automatic rollback.
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.nyayaflow_fleet_controller import (
    NyayaFlowFleetStateStore,
    sync_code_to_nyayaflow_node3,
)


def _decode_remote_python(cmd: list[str]) -> str:
    arg = cmd[-1]
    marker = "b64decode('"
    if marker not in arg:
        return ""
    b64 = arg.split(marker, 1)[1].split("')", 1)[0]
    return base64.b64decode(b64).decode("utf-8")


def test_sync_skips_when_node3_off_or_not_created(tmp_path: Path) -> None:
    store = NyayaFlowFleetStateStore(db_path=tmp_path / "nyayaflow_fleet_state.db")
    res_nc = sync_code_to_nyayaflow_node3(repo_root=tmp_path, storage_root=tmp_path, state_store=store)
    assert res_nc["ok"] is True
    assert res_nc["skipped"] is True
    assert res_nc["reason"] == "node3_not_active"

    store.update_state(droplet_id="12345", private_ip="10.0.0.5", power_status="off", deployed_sha="aaaaaaa")
    res_off = sync_code_to_nyayaflow_node3(repo_root=tmp_path, storage_root=tmp_path, state_store=store)
    assert res_off["ok"] is True
    assert res_off["skipped"] is True
    assert res_off["reason"] == "node3_not_active"


def test_sync_skips_when_already_at_same_sha_unless_forced(tmp_path: Path) -> None:
    store = NyayaFlowFleetStateStore(db_path=tmp_path / "nyayaflow_fleet_state.db")
    store.update_state(droplet_id="12345", private_ip="10.0.0.5", power_status="active", deployed_sha="abc1234")
    (tmp_path / "RELEASE_SHA").write_text("abc1234\n", encoding="utf-8")

    called = {"deploy": 0}

    def fake_deploy(**kwargs):
        called["deploy"] += 1
        return {"ok": True, "git_sha": kwargs["git_sha"]}

    def fake_ssh(cmd, **_kwargs):
        if "readlink" in cmd[-1]:
            return SimpleNamespace(returncode=0, stdout="releases/abc1234\n", stderr="")
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"ok": True, "rolled_back": False, "streamlit_http": "200", "health_http": "200"}),
            stderr="",
        )

    res_skip = sync_code_to_nyayaflow_node3(
        repo_root=tmp_path,
        storage_root=tmp_path,
        state_store=store,
        known_hosts_path=str(tmp_path / "known_hosts"),
        deploy_fn=fake_deploy,
        ssh_runner=fake_ssh,
    )
    assert res_skip["ok"] is True and res_skip["skipped"] is True and res_skip["reason"] == "already_at_sha"
    assert called["deploy"] == 0

    res_force = sync_code_to_nyayaflow_node3(
        repo_root=tmp_path,
        storage_root=tmp_path,
        state_store=store,
        known_hosts_path=str(tmp_path / "known_hosts"),
        force=True,
        deploy_fn=fake_deploy,
        ssh_runner=fake_ssh,
    )
    assert res_force["ok"] is True and res_force["skipped"] is False
    assert called["deploy"] == 1


def test_sync_deploys_restarts_and_updates_deployed_sha(tmp_path: Path) -> None:
    store = NyayaFlowFleetStateStore(db_path=tmp_path / "nyayaflow_fleet_state.db")
    store.update_state(droplet_id="12345", private_ip="10.0.0.5", power_status="active", deployed_sha="1111111")
    (tmp_path / "RELEASE_SHA").write_text("2222222\n", encoding="utf-8")

    deploy_calls = []
    ssh_calls = []

    def fake_deploy(**kwargs):
        deploy_calls.append(kwargs)
        return {"ok": True, "git_sha": kwargs["git_sha"]}

    def fake_ssh(cmd, **_kwargs):
        ssh_calls.append(cmd)
        if "readlink" in cmd[-1]:
            return SimpleNamespace(returncode=0, stdout="releases/1111111\n", stderr="")
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"ok": True, "rolled_back": False, "streamlit_http": "200", "health_http": "200"}),
            stderr="",
        )

    res = sync_code_to_nyayaflow_node3(
        repo_root=tmp_path,
        storage_root=tmp_path,
        state_store=store,
        known_hosts_path=str(tmp_path / "known_hosts"),
        deploy_fn=fake_deploy,
        ssh_runner=fake_ssh,
    )
    assert res["ok"] is True
    assert res["skipped"] is False
    assert res["git_sha"] == "2222222"
    assert len(deploy_calls) == 1
    assert deploy_calls[0]["role"] == "nyayaflow_dedicated"
    assert deploy_calls[0]["host"] == "10.0.0.5"
    assert store.get_state()["deployed_sha"] == "2222222"

    remote_py = _decode_remote_python(ssh_calls[1])
    assert 'for link_name in ("storage", "logs"):' in remote_py
    assert "releases/1111111" in remote_py
    assert "localai-streamlit" in remote_py and "localai-health" in remote_py


def test_sync_reports_rollback_and_preserves_old_sha_when_node3_unhealthy(tmp_path: Path) -> None:
    store = NyayaFlowFleetStateStore(db_path=tmp_path / "nyayaflow_fleet_state.db")
    store.update_state(droplet_id="12345", private_ip="10.0.0.5", power_status="active", deployed_sha="1111111")
    (tmp_path / "RELEASE_SHA").write_text("bad0000\n", encoding="utf-8")

    def fake_deploy(**kwargs):
        return {"ok": True, "git_sha": kwargs["git_sha"]}

    def fake_ssh(cmd, **_kwargs):
        if "readlink" in cmd[-1]:
            return SimpleNamespace(returncode=0, stdout="releases/1111111\n", stderr="")
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps({
                "ok": False,
                "rolled_back": True,
                "prev_target": "releases/1111111",
                "streamlit_http": "502",
                "health_http": "000",
            }),
            stderr="",
        )

    with patch("services.nyayaflow_fleet_controller.record_runtime_incident") as mock_inc:
        res = sync_code_to_nyayaflow_node3(
            repo_root=tmp_path,
            storage_root=tmp_path,
            state_store=store,
            known_hosts_path=str(tmp_path / "known_hosts"),
            deploy_fn=fake_deploy,
            ssh_runner=fake_ssh,
        )

    assert res["ok"] is False
    assert res["rolled_back"] is True
    assert store.get_state()["deployed_sha"] == "1111111"
    mock_inc.assert_called_once()
