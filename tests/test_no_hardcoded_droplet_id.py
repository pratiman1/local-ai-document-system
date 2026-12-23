"""
tests/test_no_hardcoded_droplet_id.py
-------------------------------------
The protected Node 1 controller droplet id comes from LOCALAI_NODE1_DROPLET_ID (see scripts/fleet.env.example),
never from code in this public repository. Without it, anything that could power off or delete a droplet
fails closed.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from services.do_api_client import DigitalOceanAPIClient, resolve_node1_droplet_id

ROOT = Path(__file__).resolve().parent.parent
ADMIN = type("Admin", (), {"user_id": "usr_admin", "username": "admin", "role": "admin", "tenant_id": "t1"})()
# Built at runtime so this file does not contain the literal it forbids.
OLD_ID = "".join(["6255", "26865"])


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("LOCALAI_NODE1_DROPLET_ID", raising=False)


def _client(calls):
    def http(method, url, headers, body, timeout=25.0):
        calls.append((method, url))
        return {"ok": True, "status": 200, "data": {}}
    return DigitalOceanAPIClient(api_token="dop_v1_unit_test_token_1234567890", http_fn=http)


def test_old_literal_is_gone_from_the_repository():
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    hits = []
    for rel in files:
        p = ROOT / rel
        if p.suffix in {".pyc", ".png", ".jpg", ".pdf", ".zip", ".ttf", ".otf", ".db"} or not p.is_file():
            continue
        try:
            if OLD_ID in p.read_text(encoding="utf-8", errors="ignore"):
                hits.append(rel)
        except OSError:
            pass
    assert not hits, f"hardcoded droplet id found in: {hits}"


def test_resolver_prefers_explicit_then_env_then_empty(monkeypatch):
    assert resolve_node1_droplet_id() == ""
    monkeypatch.setenv("LOCALAI_NODE1_DROPLET_ID", " 200000002 ")
    assert resolve_node1_droplet_id() == "200000002"
    assert resolve_node1_droplet_id("300000003") == "300000003"


@pytest.mark.parametrize("action", ["power_off", "shutdown"])
def test_power_off_fails_closed_when_protected_id_not_configured(action):
    calls = []
    with pytest.raises(PermissionError, match="LOCALAI_NODE1_DROPLET_ID"):
        _client(calls).power_action_nyayaflow_droplet(current_user=ADMIN, droplet_id="400000004", action_type=action)
    assert calls == []


def test_power_on_still_works_without_the_protected_id():
    calls = []
    res = _client(calls).power_action_nyayaflow_droplet(current_user=ADMIN, droplet_id="400000004", action_type="power_on")
    assert res.get("ok") and calls and calls[0][0] == "POST"


def test_env_id_protects_the_controller(monkeypatch):
    monkeypatch.setenv("LOCALAI_NODE1_DROPLET_ID", "200000002")
    calls = []
    with pytest.raises(PermissionError, match="protected Node 1"):
        _client(calls).power_action_nyayaflow_droplet(current_user=ADMIN, droplet_id="200000002", action_type="power_off")
    assert calls == []
    assert _client(calls).power_action_nyayaflow_droplet(current_user=ADMIN, droplet_id="400000004", action_type="power_off").get("ok")


def test_non_numeric_protected_id_refuses(monkeypatch):
    monkeypatch.setenv("LOCALAI_NODE1_DROPLET_ID", "not-a-number")
    with pytest.raises(PermissionError):
        _client([]).power_action_nyayaflow_droplet(current_user=ADMIN, droplet_id="400000004", action_type="power_off")


def test_watchdog_exits_nonzero_and_deletes_nothing_without_the_id(tmp_path, monkeypatch, capsys):
    import scripts.run_gpu_orphan_watchdog as wd

    class _Vault:
        def get_internal_record(self, name):
            return {"value": "dop_v1_unit_test_token_1234567890"}

    class _RTS:
        vault = _Vault()

    monkeypatch.setattr(wd, "RuntimeSecretsService", _RTS)
    monkeypatch.setattr(wd, "run_watchdog_sweep", lambda **kw: pytest.fail("sweep must not run without the protected id"))
    rc = wd.main(["--lock-file", str(tmp_path / "l.lock"), "--storage-root", str(tmp_path)])
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc == 2 and out["ok"] is False and "LOCALAI_NODE1_DROPLET_ID" in out["error"]
