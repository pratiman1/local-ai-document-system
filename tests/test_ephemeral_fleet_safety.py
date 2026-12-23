"""
tests/test_ephemeral_fleet_safety.py
------------------------------------
Regression tests for Commit B Ephemeral H100 Fleet safety invariants:
  1. `resolve_snapshot_by_name`: exact equality only (0 matches -> LookupError,
     >1 matches -> RuntimeError, substring near-miss rejected).
  2. `destroy_droplet_verified`: 4-check hard safety gate:
     - fails closed when `node1_droplet_id` is empty/non-numeric
     - blocks DELETE when target ID == `node1_droplet_id` or `node1_ip` in `networks.v4`
     - blocks DELETE when target ID == `nyayaflow_droplet_id` or `nyayaflow_server_host` in `networks.v4`
     - blocks DELETE when `klingua-ephemeral-gpu` tag is missing
     - blocks DELETE when droplet name lacks `klingua-ephemeral-gpu-` prefix
     - treats HTTP 404 on GET or DELETE as idempotent `already_gone=True` success
     - permits DELETE (HTTP 204) only when all 4 checks pass
  3. `dop_v1_*` and `doo_v1_*` prefix redaction across `scrub_cloud_secrets`,
     `sanitize_error_message`, and `AdminCredentialVault.redact_secrets`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

from services.admin_vault import AdminCredentialVault
from services.auth_db import AuthError
from services.do_api_client import (
    EPHEMERAL_GPU_NAME_PREFIX,
    EPHEMERAL_GPU_TAG,
    DigitalOceanAPIClient,
    extract_droplet_ipv4_set,
    extract_droplet_public_ipv4,
)
from services.do_cloud_controller import DO_ALLOWED_REGIONS, get_node_role, scrub_cloud_secrets
from services.thread_manager import sanitize_error_message

TEST_SNAPSHOT_NAME = "snapshots-test-gpu-h100x1-0000000000000"  # fake; the real name is configuration
ADMIN_USER = type("Admin", (), {"user_id": "usr_admin", "username": "admin", "role": "admin", "tenant_id": "t1"})()
REGULAR_USER = type("Member", (), {"user_id": "usr_member", "username": "member", "role": "member", "tenant_id": "t1"})()


def _make_droplet_payload(
    *,
    droplet_id: int = 999111222,
    name: str = "klingua-ephemeral-gpu-job123",
    tags: Tuple[str, ...] = (EPHEMERAL_GPU_TAG,),
    public_ip: str = "203.0.113.55",
    private_ip: str = "10.108.0.5",
) -> Dict[str, Any]:
    return {
        "droplet": {
            "id": droplet_id,
            "name": name,
            "status": "active",
            "region": {"slug": "nyc2"},
            "size_slug": "gpu-h100x1-80gb",
            "tags": list(tags),
            "networks": {
                "v4": [
                    {"ip_address": public_ip, "type": "public"},
                    {"ip_address": private_ip, "type": "private"},
                ]
            },
        }
    }


def test_resolve_snapshot_by_name_exact_match_and_ambiguity_guards() -> None:
    calls: List[Tuple[str, str]] = []

    def mock_http(method: str, url: str, headers: Dict[str, str], body: Optional[bytes], timeout: float) -> Dict[str, Any]:
        calls.append((method, url))
        return {
            "ok": True,
            "status": 200,
            "data": {
                "snapshots": [
                    {"id": "259979396", "name": "Booker.AI-1797519104938", "regions": ["blr1", "nyc2"]},
                    {"id": "260521721", "name": TEST_SNAPSHOT_NAME, "regions": ["nyc2"]},
                    {"id": "260521799", "name": "snapshots-gpu-h100x1-80gb-nyc", "regions": ["nyc2"]},
                ]
            },
        }

    client = DigitalOceanAPIClient(api_token="dop_v1_unit_test_token_1234567890", http_fn=mock_http)

    with pytest.raises(AuthError):
        client.resolve_snapshot_by_name(current_user=REGULAR_USER, exact_name=TEST_SNAPSHOT_NAME)

    # Exact match resolves canonical nyc2 snapshot without colliding with `-nyc` prefix
    snap = client.resolve_snapshot_by_name(current_user=ADMIN_USER, exact_name=TEST_SNAPSHOT_NAME)
    assert snap["id"] == "260521721"
    assert snap["regions"] == ["nyc2"]

    # Substring near-miss fails closed with LookupError (0 exact matches)
    with pytest.raises(LookupError, match="0 droplet snapshots named 'snapshots-gpu-h100x1-80gb-nyc2'"):
        client.resolve_snapshot_by_name(current_user=ADMIN_USER, exact_name="snapshots-gpu-h100x1-80gb-nyc2")

    # Duplicate exact names fail closed with RuntimeError (>1 matches)
    def dup_http(method: str, url: str, headers: Dict[str, str], body: Optional[bytes], timeout: float) -> Dict[str, Any]:
        return {
            "ok": True,
            "status": 200,
            "data": {
                "snapshots": [
                    {"id": "111", "name": TEST_SNAPSHOT_NAME, "regions": ["nyc2"]},
                    {"id": "222", "name": TEST_SNAPSHOT_NAME, "regions": ["nyc2"]},
                ]
            },
        }

    dup_client = DigitalOceanAPIClient(api_token="dop_v1_unit_test_token_1234567890", http_fn=dup_http)
    with pytest.raises(RuntimeError, match="2 droplet snapshots share exact name"):
        dup_client.resolve_snapshot_by_name(current_user=ADMIN_USER, exact_name=TEST_SNAPSHOT_NAME)


def test_destroy_droplet_verified_enforces_all_four_hard_guards() -> None:
    delete_issued: List[str] = []
    live_payload: Dict[str, Any] = _make_droplet_payload()

    def mock_http(method: str, url: str, headers: Dict[str, str], body: Optional[bytes], timeout: float) -> Dict[str, Any]:
        if method == "GET":
            return {"ok": True, "status": 200, "data": live_payload}
        if method == "DELETE":
            delete_issued.append(url)
            return {"ok": True, "status": 204, "data": {}}
        raise AssertionError(f"Unexpected method {method}")

    client = DigitalOceanAPIClient(api_token="dop_v1_unit_test_token_1234567890", http_fn=mock_http)

    # 1. Fail closed when node1_droplet_id is empty
    with pytest.raises(ValueError, match="node1_droplet_id is required"):
        client.destroy_droplet_verified(current_user=ADMIN_USER, droplet_id=999111222, node1_droplet_id="")
    assert delete_issued == []

    # 2. Block when target ID == node1_droplet_id
    with pytest.raises(PermissionError, match="Node 1 controller ID"):
        client.destroy_droplet_verified(current_user=ADMIN_USER, droplet_id=100000001, node1_droplet_id=100000001)
    assert delete_issued == []

    # 3. Block when live droplet IPv4 set contains Node 1 IP (`203.0.113.10`)
    live_payload = _make_droplet_payload(public_ip="203.0.113.10")
    with pytest.raises(PermissionError, match="protected Node 1 controller"):
        client.destroy_droplet_verified(
            current_user=ADMIN_USER,
            droplet_id=999111222,
            node1_droplet_id=100000001,
            node1_ip="203.0.113.10",
        )
    assert delete_issued == []

    # 4. Block when live droplet matches NyayaFlow Node 3 private/public IP or ID
    live_payload = _make_droplet_payload(private_ip="10.122.0.99")
    with pytest.raises(PermissionError, match="protected NyayaFlow Node 3"):
        client.destroy_droplet_verified(
            current_user=ADMIN_USER,
            droplet_id=999111222,
            node1_droplet_id=100000001,
            nyayaflow_droplet_id="777888999",
            nyayaflow_server_host="10.122.0.99",
        )
    assert delete_issued == []

    # 5. Block when tag `klingua-ephemeral-gpu` is missing
    live_payload = _make_droplet_payload(tags=("production",))
    with pytest.raises(PermissionError, match="missing required tag"):
        client.destroy_droplet_verified(
            current_user=ADMIN_USER,
            droplet_id=999111222,
            node1_droplet_id=100000001,
        )
    assert delete_issued == []

    # 6. Block when droplet name lacks `klingua-ephemeral-gpu-` prefix
    live_payload = _make_droplet_payload(name="Booker.AI")
    with pytest.raises(PermissionError, match=EPHEMERAL_GPU_NAME_PREFIX):
        client.destroy_droplet_verified(
            current_user=ADMIN_USER,
            droplet_id=999111222,
            node1_droplet_id=100000001,
        )
    assert delete_issued == []

    # 7. Succeed (HTTP 204) only when all 4 guards pass
    live_payload = _make_droplet_payload()
    res = client.destroy_droplet_verified(
        current_user=ADMIN_USER,
        droplet_id=999111222,
        node1_droplet_id=100000001,
        node1_ip="203.0.113.10",
        nyayaflow_droplet_id="777888999",
        nyayaflow_server_host="10.122.0.99",
    )
    assert res["ok"] is True
    assert res["status"] == 204
    assert res["already_gone"] is False
    assert len(delete_issued) == 1


def test_destroy_droplet_verified_treats_404_as_idempotent_success() -> None:
    def not_found_http(method: str, url: str, headers: Dict[str, str], body: Optional[bytes], timeout: float) -> Dict[str, Any]:
        return {"ok": False, "status": 404, "data": {"id": "not_found"}, "error": "The resource you were accessing could not be found."}

    client = DigitalOceanAPIClient(api_token="dop_v1_unit_test_token_1234567890", http_fn=not_found_http)
    res = client.destroy_droplet_verified(
        current_user=ADMIN_USER,
        droplet_id=999111222,
        node1_droplet_id=100000001,
    )
    assert res["ok"] is True
    assert res["status"] == 404
    assert res["already_gone"] is True


def test_ipv4_extraction_node_roles_and_dop_doo_secret_scrubbing(tmp_path: Path) -> None:
    d = _make_droplet_payload(public_ip="203.0.113.55", private_ip="10.108.0.5")["droplet"]
    assert extract_droplet_ipv4_set(d) == {"203.0.113.55", "10.108.0.5"}
    assert extract_droplet_public_ipv4(d) == "203.0.113.55"
    assert "nyc2" in DO_ALLOWED_REGIONS
    assert get_node_role("controller_studio_hub") == "controller_studio_hub"
    assert get_node_role("ephemeral_gpu_worker") == "ephemeral_gpu_worker"
    assert get_node_role("nyayaflow_dedicated") == "nyayaflow_dedicated"
    assert get_node_role("invalid_role") == ""

    fake_dop = "dop_v1_" + ("a1b2" * 12)
    fake_doo = "doo_v1_" + ("c3_d-" * 10)
    assert fake_dop not in scrub_cloud_secrets(f"failed auth {fake_dop}")
    assert fake_doo not in scrub_cloud_secrets(f"failed auth {fake_doo}")
    assert fake_dop not in sanitize_error_message(f"raw error {fake_dop}")
    assert fake_doo not in sanitize_error_message(f"raw error {fake_doo}")

    vault = AdminCredentialVault(db_path=tmp_path / "vault.db", master_key_path=tmp_path / "master.key")
    assert fake_dop not in vault.redact_secrets(f"log line {fake_dop}")
    assert fake_doo not in vault.redact_secrets(f"log line {fake_doo}")



def test_node1_ip_comes_from_environment_not_source(tmp_path) -> None:
    """This repo is public: no Node 1 IP may be baked into the module default."""
    import os
    import subprocess
    import sys

    root = Path(__file__).resolve().parent.parent
    code = "from services.do_api_client import DEFAULT_NODE1_PUBLIC_IP as v; print(repr(v))"
    base_env = {k: v for k, v in os.environ.items() if k != "LOCALAI_NODE1_PUBLIC_IP"}
    unset = subprocess.run([sys.executable, "-c", code], cwd=root, env=base_env, capture_output=True, text=True, timeout=60)
    assert unset.stdout.strip() == "''", unset.stderr
    with_env = subprocess.run(
        [sys.executable, "-c", code], cwd=root, env={**base_env, "LOCALAI_NODE1_PUBLIC_IP": " 203.0.113.77 "},
        capture_output=True, text=True, timeout=60,
    )
    assert with_env.stdout.strip() == "'203.0.113.77'", with_env.stderr


def test_unset_node1_ip_is_loud_but_other_guards_still_block(monkeypatch, caplog) -> None:
    import logging

    client = DigitalOceanAPIClient(api_token="dop_v1_" + "a" * 40)
    live_payload = _make_droplet_payload(tags=("something-else",))
    monkeypatch.setattr(client, "_request", lambda method, path, **kw: {"ok": True, "status": 200, "data": live_payload})
    with caplog.at_level(logging.WARNING, logger="services.do_api_client"):
        with pytest.raises(PermissionError, match="missing required tag"):
            client.destroy_droplet_verified(
                current_user=ADMIN_USER, droplet_id=999111222, node1_droplet_id=100000001, node1_ip="",
            )
    assert any("Node 1 IP check is OFF" in r.getMessage() for r in caplog.records)
