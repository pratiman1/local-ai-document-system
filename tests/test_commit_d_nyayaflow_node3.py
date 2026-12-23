"""
tests/test_commit_d_nyayaflow_node3.py
--------------------------------------
Commit D Regression & Security Tests for Dedicated NyayaFlow AI Server (Node 3):
  1. Exact DigitalOcean Blueprint match (`blr1`, `s-2vcpu-2gb-amd`, `ubuntu-24-04-x64`,
     `tags=["NAYAY"]`, SSH keys and `vpc_uuid` from the environment,
     `name="ubuntu-s-2vcpu-2gb-amd-blr1"`).
  2. Hard DELETE protection for `"NAYAY"` tag & `"ubuntu-s-2vcpu-2gb-amd-blr1"` inside
     `destroy_droplet_verified()`, plus Node 1 power-action immunity.
  3. Admin ON/OFF coupling (`handle_admin_nyayaflow_module_toggle`):
     - ON (no droplet) -> creates via `POST /v2/droplets`
     - OFF (active droplet) -> powers off via `POST /v2/droplets/{id}/actions` (`power_off`)
     - ON (existing `off` droplet) -> powers on via `POST /v2/droplets/{id}/actions` (`power_on`)
  4. Fast `4.0s` offline circuit breaker (`probe_remote_nyayaflow_status`,
     `list_remote_nyayaflow_matters`, `push_bundle_to_remote_nyayaflow`).
  5. Clean-env headless import isolation on `services/nyayaflow_fleet_controller.py`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

from services.do_api_client import (
    EPHEMERAL_GPU_TAG,
    NYAYAFLOW_NODE3_BLUEPRINT,
    NYAYAFLOW_NODE3_NAME,
    NYAYAFLOW_NODE3_TAG,
    DigitalOceanAPIClient,
    extract_droplet_private_ipv4,
)
from services.fleet_code_deployer import build_release_tarball_bytes
from services.nyayaflow_fleet_controller import (
    OFFLINE_NYAYAFLOW_BANNER,
    NyayaFlowFleetStateStore,
    handle_admin_nyayaflow_module_toggle,
    list_remote_nyayaflow_matters,
    probe_remote_nyayaflow_status,
    push_bundle_to_remote_nyayaflow,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ADMIN = type("Admin", (), {"user_id": "adm_1", "username": "admin", "role": "admin", "tenant_id": "t1"})()


def test_exact_user_blueprint_and_headless_import_isolation(monkeypatch) -> None:
    monkeypatch.setenv("LOCALAI_FLEET_SSH_KEY_IDS", "100000011,100000012")
    monkeypatch.setenv("LOCALAI_NYAYAFLOW_VPC_UUID", "00000000-0000-4000-8000-000000000001")
    from services.do_api_client import build_nyayaflow_node3_blueprint
    assert build_nyayaflow_node3_blueprint() == {
        "region": "blr1",
        "size": "s-2vcpu-2gb-amd",
        "image": "ubuntu-24-04-x64",
        "ssh_keys": [100000011, 100000012],
        "backups": False,
        "ipv6": False,
        "monitoring": True,
        "tags": ["NAYAY"],
        "user_data": "",
        "vpc_uuid": "00000000-0000-4000-8000-000000000001",
        "name": "ubuntu-s-2vcpu-2gb-amd-blr1",
    }

    code = """
import importlib.abc, sys
BLOCKED = {'streamlit', 'PySide6', 'ui', 'web_app'}
class _B(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split('.')[0] in BLOCKED:
            raise ImportError(f'FORBIDDEN:{fullname}')
        return None
sys.meta_path.insert(0, _B())
import services.nyayaflow_fleet_controller
print('NYAYAFLOW_CONTROLLER_HEADLESS_OK')
"""
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=20)
    assert proc.returncode == 0, proc.stderr
    assert "NYAYAFLOW_CONTROLLER_HEADLESS_OK" in proc.stdout

    raw, meta = build_release_tarball_bytes(repo_root=REPO_ROOT, role="nyayaflow_dedicated", git_sha="922a1a8")
    assert len(raw) < 6 * 1024 * 1024
    assert "web_app.py" in meta["files"]
    assert "nyayaflow/ui.py" in meta["files"]
    assert "assets/fonts/ArialUnicode.ttf" not in meta["files"]


def test_nayay_droplet_is_immune_to_delete_and_node1_is_immune_to_power_off() -> None:
    nayay_droplet = {
        "id": 777000111,
        "name": "klingua-ephemeral-gpu-accidental-name",
        "tags": [EPHEMERAL_GPU_TAG, NYAYAFLOW_NODE3_TAG],
        "networks": {
            "v4": [
                {"ip_address": "203.0.113.20", "type": "public"},
                {"ip_address": "10.122.0.9", "type": "private"},
            ]
        },
    }
    assert extract_droplet_private_ipv4(nayay_droplet) == "10.122.0.9"

    def mock_http(method: str, url: str, headers: Dict[str, str], body: Optional[bytes], timeout: float) -> Dict[str, Any]:
        if method == "GET":
            return {"ok": True, "status": 200, "data": {"droplet": nayay_droplet}}
        raise AssertionError("DELETE must never be issued on NAYAY-tagged droplet")

    client = DigitalOceanAPIClient(api_token="dop_v1_unit_test_nayay_12345678", http_fn=mock_http)
    with pytest.raises(PermissionError, match="protected NyayaFlow Node 3"):
        client.destroy_droplet_verified(
            current_user=ADMIN,
            droplet_id=777000111,
            node1_droplet_id=100000001,
        )

    # Node 1 (`100000001`) cannot be powered off via `power_action_nyayaflow_droplet`
    with pytest.raises(PermissionError, match="protected Node 1 controller"):
        client.power_action_nyayaflow_droplet(
            current_user=ADMIN,
            droplet_id=100000001,
            action_type="power_off",
            node1_droplet_id=100000001,
        )


def test_admin_toggle_on_creates_then_off_stops_then_on_restarts_without_duplicate(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LOCALAI_NODE1_DROPLET_ID", "100000001")  # protected controller now comes from the environment
    monkeypatch.setenv("LOCALAI_FLEET_SSH_KEY_IDS", "100000011,100000012")
    monkeypatch.setenv("LOCALAI_NYAYAFLOW_VPC_UUID", "00000000-0000-4000-8000-000000000001")
    calls: List[Tuple[str, str, Dict[str, Any]]] = []
    live_droplets: List[Dict[str, Any]] = []

    def mock_http(method: str, url: str, headers: Dict[str, str], body: Optional[bytes], timeout: float) -> Dict[str, Any]:
        pl = json.loads(body.decode("utf-8")) if body else {}
        calls.append((method, url, pl))
        if method == "GET" and "/droplets?per_page=" in url:
            return {"ok": True, "status": 200, "data": {"droplets": list(live_droplets)}}
        if method == "GET" and "/tags/NAYAY" in url:
            return {"ok": True, "status": 200, "data": {"tag": {"name": "NAYAY"}}}
        if method == "POST" and url.endswith("/droplets"):
            created = {
                "id": 888999000,
                "name": pl["name"],
                "status": "active",
                "region": {"slug": pl["region"]},
                "size_slug": pl["size"],
                "vpc_uuid": pl["vpc_uuid"],
                "tags": pl["tags"],
                "networks": {
                    "v4": [
                        {"ip_address": "203.0.113.44", "type": "public"},
                        {"ip_address": "10.122.0.15", "type": "private"},
                    ]
                },
            }
            live_droplets.append(created)
            return {"ok": True, "status": 202, "data": {"droplet": created}}
        if method == "POST" and "/actions" in url:
            act_t = pl["type"]
            live_droplets[0]["status"] = "off" if act_t == "power_off" else "active"
            return {"ok": True, "status": 201, "data": {"action": {"type": act_t, "status": "in-progress"}}}
        raise AssertionError(f"Unexpected DO call: {method} {url}")

    client = DigitalOceanAPIClient(api_token="dop_v1_unit_test_nayay_12345678", http_fn=mock_http)
    store = NyayaFlowFleetStateStore(db_path=tmp_path / "nyayaflow_fleet_state.db")
    # Pre-mark bootstrapped=1 so unit test verifies API calls without launching background SSH thread
    store.update_state(bootstrapped=1)

    # 1. First ON -> creates exact `ubuntu-s-2vcpu-2gb-amd-blr1` droplet
    r_on1 = handle_admin_nyayaflow_module_toggle(
        current_user=ADMIN,
        enabled=True,
        repo_root=REPO_ROOT,
        storage_root=tmp_path,
        do_api_token="dop_v1_unit_test_nayay_12345678",
        do_client=client,
        state_store=store,
        run_bootstrap_async=True,
    )
    # Wait: when created=True, `already_bootstrapped` is False, so let's mark bootstrapped=1 for subsequent toggles
    assert r_on1["ok"] is True
    assert r_on1["action"] == "created"
    assert r_on1["droplet_id"] == "888999000"
    create_calls = [c for c in calls if c[0] == "POST" and c[1].endswith("/droplets")]
    assert len(create_calls) == 1
    from services.do_api_client import build_nyayaflow_node3_blueprint
    assert create_calls[0][2] == build_nyayaflow_node3_blueprint()

    store.update_state(bootstrapped=1, power_status="active")

    # 2. Switch OFF -> issues `power_off` action
    r_off = handle_admin_nyayaflow_module_toggle(
        current_user=ADMIN,
        enabled=False,
        repo_root=REPO_ROOT,
        storage_root=tmp_path,
        do_api_token="dop_v1_unit_test_nayay_12345678",
        do_client=client,
        state_store=store,
    )
    assert r_off["ok"] is True
    assert r_off["action"] == "power_off"
    assert store.get_state()["power_status"] == "off"

    # 3. Switch ON again -> issues `power_on` on existing droplet (ZERO duplicate POST /droplets!)
    r_on2 = handle_admin_nyayaflow_module_toggle(
        current_user=ADMIN,
        enabled=True,
        repo_root=REPO_ROOT,
        storage_root=tmp_path,
        do_api_token="dop_v1_unit_test_nayay_12345678",
        do_client=client,
        state_store=store,
    )
    assert r_on2["ok"] is True
    assert r_on2["action"] == "power_on"
    assert len([c for c in calls if c[0] == "POST" and c[1].endswith("/droplets")]) == 1
    action_types = [c[2]["type"] for c in calls if c[0] == "POST" and "/actions" in c[1]]
    assert action_types == ["power_off", "power_on"]


def test_graceful_4s_offline_banner_when_node3_is_powered_off_or_unreachable(tmp_path: Path) -> None:
    store = NyayaFlowFleetStateStore(db_path=tmp_path / "nyayaflow_fleet_state.db")
    store.update_state(
        droplet_id="888999000",
        private_ip="10.122.0.15",
        public_ip="203.0.113.44",
        power_status="off",
        bootstrapped=1,
    )

    st_off = probe_remote_nyayaflow_status(storage_root=tmp_path, timeout_seconds=4.0)
    assert st_off["online"] is False
    assert st_off["offline_banner"] == OFFLINE_NYAYAFLOW_BANNER

    m_off = list_remote_nyayaflow_matters(tenant_id="ten_1", storage_root=tmp_path, timeout_seconds=4.0)
    assert m_off["ok"] is False
    assert m_off["offline"] is True
    assert "powered off" in m_off["error"]

    p_off = push_bundle_to_remote_nyayaflow(
        multi_bundle={"original_filename": "order.pdf", "languages": {"hin": {"pages": []}}},
        tenant_id="ten_1",
        user_id="u_1",
        target_lang="hin",
        storage_root=tmp_path,
    )
    assert p_off["ok"] is False
    assert p_off["offline"] is True
    assert "powered off" in p_off["error"]
