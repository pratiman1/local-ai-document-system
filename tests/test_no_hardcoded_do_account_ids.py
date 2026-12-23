"""
tests/test_no_hardcoded_do_account_ids.py
-----------------------------------------
SSH key ids and the NyayaFlow VPC UUID come from LOCALAI_FLEET_SSH_KEY_IDS / LOCALAI_NYAYAFLOW_VPC_UUID
(scripts/fleet.env.example), never from this public repository. Creating a fleet droplet without them fails closed.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

from services.do_api_client import (
    DigitalOceanAPIClient,
    build_nyayaflow_node3_blueprint,
    parse_ssh_key_ids,
    resolve_fleet_ssh_key_ids,
    resolve_nyayaflow_vpc_uuid,
)

ROOT = Path(__file__).resolve().parent.parent
ADMIN = type("Admin", (), {"user_id": "usr_admin", "username": "admin", "role": "admin", "tenant_id": "t1"})()
# Built at runtime so this file does not contain the literals it forbids.
OLD_LITERALS = ["".join(["6173", "6052"]), "".join(["6131", "3410"]), "".join(["8edd299d", "-4543"]), "".join(["17977", "55598147"])]
VPC = "00000000-0000-4000-8000-000000000001"


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("LOCALAI_FLEET_SSH_KEY_IDS", raising=False)
    monkeypatch.delenv("LOCALAI_NYAYAFLOW_VPC_UUID", raising=False)


def _client(calls: List[Tuple[str, str]]) -> DigitalOceanAPIClient:
    def http(method: str, url: str, headers: Dict[str, str], body: Any, timeout: float = 25.0) -> Dict[str, Any]:
        calls.append((method, url))
        if method == "GET":
            return {"ok": True, "status": 200, "data": {"droplets": [], "tags": []}}
        return {"ok": True, "status": 202, "data": {"droplet": {"id": 1}}}
    return DigitalOceanAPIClient(api_token="dop_v1_unit_test_token_1234567890", http_fn=http)


def test_old_literals_are_gone_from_the_repository():
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    hits = []
    for rel in files:
        p = ROOT / rel
        if p.suffix in {".pyc", ".png", ".jpg", ".pdf", ".zip", ".ttf", ".otf", ".db"} or not p.is_file():
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        hits += [f"{rel}: {lit}" for lit in OLD_LITERALS if lit in text]
    assert not hits, hits


def test_parse_and_resolve(monkeypatch):
    assert parse_ssh_key_ids("100000011, 100000012") == [100000011, 100000012]
    assert parse_ssh_key_ids("3b:16:bf:e4:8b:00:8b:b8:59:8c:a9:d9:f4:61:d7:3a") == ["3b:16:bf:e4:8b:00:8b:b8:59:8c:a9:d9:f4:61:d7:3a"]
    with pytest.raises(ValueError):
        parse_ssh_key_ids("100000011; rm -rf /")
    assert resolve_fleet_ssh_key_ids() == []
    monkeypatch.setenv("LOCALAI_FLEET_SSH_KEY_IDS", "100000011")
    assert resolve_fleet_ssh_key_ids() == [100000011]
    assert resolve_fleet_ssh_key_ids([100000013]) == [100000013]
    assert resolve_nyayaflow_vpc_uuid() == ""
    monkeypatch.setenv("LOCALAI_NYAYAFLOW_VPC_UUID", "not-a-uuid")
    assert resolve_nyayaflow_vpc_uuid() == ""
    monkeypatch.setenv("LOCALAI_NYAYAFLOW_VPC_UUID", VPC)
    assert resolve_nyayaflow_vpc_uuid() == VPC
    bp = build_nyayaflow_node3_blueprint()
    assert bp["ssh_keys"] == [100000011] and bp["vpc_uuid"] == VPC


def test_node3_creation_refused_without_ssh_keys_or_vpc(monkeypatch):
    calls: List[Tuple[str, str]] = []
    with pytest.raises(ValueError, match="LOCALAI_FLEET_SSH_KEY_IDS"):
        _client(calls).ensure_nyayaflow_droplet(current_user=ADMIN)
    monkeypatch.setenv("LOCALAI_FLEET_SSH_KEY_IDS", "100000011")
    with pytest.raises(ValueError, match="LOCALAI_NYAYAFLOW_VPC_UUID"):
        _client(calls).ensure_nyayaflow_droplet(current_user=ADMIN)
    assert not [c for c in calls if c[0] == "POST"]
    monkeypatch.setenv("LOCALAI_NYAYAFLOW_VPC_UUID", VPC)
    res = _client(calls).ensure_nyayaflow_droplet(current_user=ADMIN)
    assert res["created"] is True


def test_ephemeral_gpu_create_refuses_without_ssh_keys():
    calls: List[Tuple[str, str]] = []
    with pytest.raises(ValueError, match="SSH key"):
        _client(calls).create_ephemeral_gpu_droplet(
            current_user=ADMIN, name="klingua-ephemeral-gpu-x", snapshot_id=123, ssh_keys=resolve_fleet_ssh_key_ids(),
        )
    assert not [c for c in calls if c[0] == "POST"]


def test_lease_picks_up_env_keys(monkeypatch):
    from services.gpu_ephemeral_orchestrator import EphemeralGpuLease
    import inspect
    sig = inspect.signature(EphemeralGpuLease.__init__)
    assert sig.parameters["fleet_ssh_key_ids"].default is None
