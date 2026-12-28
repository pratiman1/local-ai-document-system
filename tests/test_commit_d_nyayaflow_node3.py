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

import time
from concurrent.futures import ThreadPoolExecutor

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


def _fake_do(snapshot_status: str = "completed") -> Tuple[DigitalOceanAPIClient, Dict[str, Any]]:
    do: Dict[str, Any] = {"calls": [], "droplets": [], "snapshots": []}

    def ok(data: Dict[str, Any], status: int = 200) -> Dict[str, Any]:
        return {"ok": True, "status": status, "data": data}

    def mock_http(method: str, url: str, headers: Dict[str, str], body: Optional[bytes], timeout: float) -> Dict[str, Any]:
        pl = json.loads(body.decode("utf-8")) if body else {}
        do["calls"].append((method, url, pl))
        live = do["droplets"]
        if method == "GET" and "/droplets?per_page=" in url:
            return ok({"droplets": list(live)})
        if method == "GET" and "/tags/NAYAY" in url:
            return ok({"tag": {"name": "NAYAY"}})
        if method == "GET" and ("/snapshots?" in url or url.endswith("/snapshots")):
            return ok({"snapshots": list(do["snapshots"])})
        if method == "GET" and "/actions/" in url:
            return ok({"action": {"status": snapshot_status}})
        if method == "GET" and "/droplets/" in url:
            return ok({"droplet": dict(live[0])})
        if method == "DELETE" and "/droplets/" in url:
            live.clear()
            return ok({}, 204)
        if method == "POST" and url.endswith("/droplets"):
            created = {"id": 888999000, "name": pl["name"], "status": "active", "tags": pl["tags"], "networks": {"v4": []}}
            live.append(created)
            return ok({"droplet": created}, 202)
        if method == "POST" and "/actions" in url:
            if pl["type"] == "snapshot":
                if snapshot_status == "completed":
                    do["snapshots"].append({"id": 5550001, "name": pl["name"], "created_at": "2026-12-24T00:00:00Z"})
                return ok({"action": {"id": 77, "status": "in-progress"}}, 201)
            live[0]["status"] = "off" if pl["type"] == "power_off" else "active"
            return ok({"action": {"type": pl["type"]}}, 201)
        raise AssertionError(f"Unexpected DO call: {method} {url}")

    return DigitalOceanAPIClient(api_token="dop_v1_unit_test_nayay_12345678", http_fn=mock_http), do


def _toggle(enabled: bool, client: DigitalOceanAPIClient, store: NyayaFlowFleetStateStore, tmp_path: Path) -> Dict[str, Any]:
    return handle_admin_nyayaflow_module_toggle(
        current_user=ADMIN, enabled=enabled, repo_root=REPO_ROOT, storage_root=tmp_path,
        do_api_token="dop_v1_unit_test_nayay_12345678", do_client=client, state_store=store,
        run_bootstrap_async=False,
    )


def _node3_env(monkeypatch) -> None:
    monkeypatch.setenv("LOCALAI_NODE1_DROPLET_ID", "100000001")
    monkeypatch.setenv("LOCALAI_FLEET_SSH_KEY_IDS", "100000011,100000012")
    monkeypatch.setenv("LOCALAI_NYAYAFLOW_VPC_UUID", "00000000-0000-4000-8000-000000000001")
    monkeypatch.setattr(
        "services.nyayaflow_fleet_controller.bootstrap_and_deploy_nyayaflow_node3", lambda **_kw: {}
    )


def test_admin_toggle_off_snapshots_then_deletes_and_on_rebuilds_from_snapshot(tmp_path: Path, monkeypatch) -> None:
    _node3_env(monkeypatch)
    client, do = _fake_do()
    store = NyayaFlowFleetStateStore(db_path=tmp_path / "nyayaflow_fleet_state.db")

    assert _toggle(True, client, store, tmp_path)["action"] == "created"
    assert _toggle(False, client, store, tmp_path)["ok"] is True
    assert do["droplets"] == []
    assert store.get_state()["power_status"] == "not_created"

    assert _toggle(True, client, store, tmp_path)["action"] == "created"
    created = [c[2] for c in do["calls"] if c[0] == "POST" and c[1].endswith("/droplets")]
    assert [p["image"] for p in created] == ["ubuntu-24-04-x64", 5550001]
    methods = [(c[0], c[2].get("type")) for c in do["calls"]]
    assert methods.index(("POST", "snapshot")) < methods.index(("DELETE", None))


def test_droplet_is_kept_when_the_snapshot_fails(tmp_path: Path, monkeypatch) -> None:
    _node3_env(monkeypatch)
    client, do = _fake_do(snapshot_status="errored")
    store = NyayaFlowFleetStateStore(db_path=tmp_path / "nyayaflow_fleet_state.db")
    _toggle(True, client, store, tmp_path)

    _toggle(False, client, store, tmp_path)

    assert len(do["droplets"]) == 1
    assert not [c for c in do["calls"] if c[0] == "DELETE"]


def test_delete_is_refused_without_a_snapshot_or_for_the_controller(monkeypatch) -> None:
    _node3_env(monkeypatch)
    client, do = _fake_do()
    do["droplets"].append({"id": 888999000, "status": "off", "tags": ["NAYAY"]})
    for droplet_id in ("888999000", "100000001"):
        with pytest.raises(PermissionError):
            client.delete_nyayaflow_droplet(current_user=ADMIN, droplet_id=droplet_id, snapshot_id=1)
    assert not [c for c in do["calls"] if c[0] == "DELETE"]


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


def _switch_off_screen():
    import streamlit as st

    from services.nyayaflow_toggle_ui import render_switch_off

    st.session_state.setdefault("switched_off", 0)

    def _off() -> None:
        st.session_state["switched_off"] += 1

    render_switch_off(_off)


def test_switch_off_button_changes_nothing_until_confirmed() -> None:
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_function(_switch_off_screen, default_timeout=60).run()
    app.button(key="admin_nf_toggle_off").click().run()
    assert app.session_state["switched_off"] == 0
    assert "deleted" in app.warning[0].value

    app.button(key="admin_nf_off_cancel").click().run()
    assert app.session_state["switched_off"] == 0
    assert not app.warning

    app.button(key="admin_nf_toggle_off").click().run()
    app.button(key="admin_nf_off_confirm").click().run()
    assert app.session_state["switched_off"] == 1


def test_switch_on_creates_one_server_when_do_has_not_listed_it_yet(tmp_path: Path, monkeypatch) -> None:
    """Regression: the bootstrap looked the new droplet up again, did not find it and created a second one."""
    monkeypatch.setenv("LOCALAI_NODE1_DROPLET_ID", "100000001")
    monkeypatch.setenv("LOCALAI_FLEET_SSH_KEY_IDS", "100000011,100000012")
    monkeypatch.setenv("LOCALAI_NYAYAFLOW_VPC_UUID", "00000000-0000-4000-8000-000000000001")
    stopped: List[str] = []
    monkeypatch.setattr(
        "services.nyayaflow_fleet_controller.record_runtime_incident",
        lambda _module, _function, exc, **_kw: stopped.append(str(exc)),
    )
    creates: List[str] = []
    polled: List[str] = []

    def mock_http(method: str, url: str, headers: Dict[str, str], body: Optional[bytes], timeout: float) -> Dict[str, Any]:
        if method == "GET" and "/droplets?per_page=" in url:
            return {"ok": True, "status": 200, "data": {"droplets": []}}
        if method == "GET" and "/droplets/" in url:
            polled.append(url.rsplit("/", 1)[-1])
            raise RuntimeError("stop before SSH")
        if method == "POST" and url.endswith("/droplets"):
            creates.append(url)
            droplet = {"id": 888999000 + len(creates), "status": "new", "networks": {"v4": []}}
            return {"ok": True, "status": 202, "data": {"droplet": droplet}}
        return {"ok": True, "status": 200, "data": {}}

    client = DigitalOceanAPIClient(api_token="dop_v1_unit_test_nayay_12345678", http_fn=mock_http)
    store = NyayaFlowFleetStateStore(db_path=tmp_path / "nyayaflow_fleet_state.db")

    assert _toggle(True, client, store, tmp_path)["droplet_id"] == "888999001"
    assert len(creates) == 1
    assert polled == ["888999001"] and stopped == ["stop before SSH"]
    assert store.get_state()["droplet_id"] == "888999001"


def test_two_switch_on_clicks_create_one_server_while_do_does_not_list_it(tmp_path: Path, monkeypatch) -> None:
    """Regression: a second click found nothing in DigitalOcean's list yet and created a second server."""
    _node3_env(monkeypatch)
    creates: List[str] = []

    def mock_http(method: str, url: str, headers: Dict[str, str], body: Optional[bytes], timeout: float) -> Dict[str, Any]:
        if method == "GET" and "/droplets?per_page=" in url:
            time.sleep(0.2)
            return {"ok": True, "status": 200, "data": {"droplets": []}}
        if method == "GET" and "/droplets/" in url:
            return {"ok": True, "status": 200, "data": {"droplet": {"id": 888999001, "status": "new"}}}
        if method == "POST" and url.endswith("/droplets"):
            creates.append(url)
            return {"ok": True, "status": 202, "data": {"droplet": {"id": 888999000 + len(creates), "status": "new"}}}
        return {"ok": True, "status": 200, "data": {}}

    client = DigitalOceanAPIClient(api_token="dop_v1_unit_test_nayay_12345678", http_fn=mock_http)
    store = NyayaFlowFleetStateStore(db_path=tmp_path / "nyayaflow_fleet_state.db")

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _n: _toggle(True, client, store, tmp_path), range(2)))

    assert len(creates) == 1
    assert {r["droplet_id"] for r in results} == {"888999001"}

