"""
tests/test_one_click_deploy.py
------------------------------
The one-click deploy pieces: fleet-variable validation (render_fleet_env.py), the server-side merge
(sync_fleet_env.sh, exercised for real in a temp dir), the wiring in deploy_remote.sh / cd.yml, and the
GitHub setup helper (dry run, secrets never on a command line).
"""

from __future__ import annotations

import base64
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
RENDER = ROOT / "scripts" / "render_fleet_env.py"
SYNC = ROOT / "scripts" / "sync_fleet_env.sh"
SETUP = ROOT / "scripts" / "setup_github_deploy.sh"
GOOD = {
    "LOCALAI_NODE1_DROPLET_ID": "200000002",
    "LOCALAI_NODE1_PUBLIC_IP": "203.0.113.9",
    "LOCALAI_FLEET_SSH_KEY_IDS": "100000011, 100000012",
    "LOCALAI_NYAYAFLOW_VPC_UUID": "00000000-0000-4000-8000-000000000001",
    "LOCALAI_H100_SNAPSHOT_NAME": "snapshots-test-gpu-0000",
}


def _render(env):
    full = {k: v for k, v in os.environ.items() if not k.startswith("LOCALAI_")}
    full.update(env)
    return subprocess.run([sys.executable, str(RENDER)], env=full, capture_output=True, text=True)


def test_render_accepts_valid_values_and_reports_missing_ones():
    r = _render(GOOD)
    assert r.returncode == 0 and r.stdout.count("=") == 5 and "NOT" not in r.stdout
    r = _render({"LOCALAI_NODE1_DROPLET_ID": "200000002"})
    assert r.returncode == 0 and "LOCALAI_FLEET_SSH_KEY_IDS" in r.stderr and r.stdout.strip() == "LOCALAI_NODE1_DROPLET_ID=200000002"
    assert _render({}).stdout == ""


@pytest.mark.parametrize("name,value", [
    ("LOCALAI_NODE1_DROPLET_ID", "12;rm -rf /"),
    ("LOCALAI_NODE1_PUBLIC_IP", "not-an-ip"),
    ("LOCALAI_FLEET_SSH_KEY_IDS", "abc"),
    ("LOCALAI_NYAYAFLOW_VPC_UUID", "1234"),
    ("LOCALAI_H100_SNAPSHOT_NAME", "bad name$(id)"),
])
def test_render_rejects_malformed_values_without_echoing_them(name, value):
    r = _render({**GOOD, name: value})
    assert r.returncode == 2 and name in r.stderr and value not in (r.stderr + r.stdout)


def _sync(tmp_path, b64=None, *args):
    env = {**os.environ, "LOCALAI_ETC_DIR": str(tmp_path / "etc"), "SYSTEMD_DIR": str(tmp_path / "sd"), "SUDO": "", "SKIP_SYSTEMCTL": "1"}
    env.pop("FLEET_ENV_B64", None)
    if b64 is not None:
        env["FLEET_ENV_B64"] = base64.b64encode(b64.encode()).decode()
    return subprocess.run(["bash", str(SYNC), *(args or ("localai-streamlit",))], env=env, capture_output=True, text=True)


def test_sync_creates_private_file_and_dropin_and_is_idempotent(tmp_path):
    r = _sync(tmp_path, "LOCALAI_NODE1_DROPLET_ID=200000002\n")
    assert r.returncode == 0, r.stderr + r.stdout
    f = tmp_path / "etc" / "fleet.env"
    assert f.read_text() == "LOCALAI_NODE1_DROPLET_ID=200000002\n"
    assert oct(f.stat().st_mode & 0o777) == "0o600"
    assert (tmp_path / "sd" / "localai-streamlit.service.d" / "10-fleet-env.conf").read_text().startswith("[Service]\nEnvironmentFile=-")
    assert "already up to date" in _sync(tmp_path, "LOCALAI_NODE1_DROPLET_ID=200000002\n").stdout


def test_partial_update_keeps_unlisted_lines_and_restore_returns_previous(tmp_path):
    _sync(tmp_path, "LOCALAI_NODE1_DROPLET_ID=200000002\nLOCALAI_FLEET_SSH_KEY_IDS=100000011\n")
    f = tmp_path / "etc" / "fleet.env"
    f.write_text(f.read_text() + "MY_OWN=keep\n")
    _sync(tmp_path, "LOCALAI_NODE1_DROPLET_ID=300000003\n")
    now = f.read_text()
    assert "MY_OWN=keep" in now and "LOCALAI_FLEET_SSH_KEY_IDS=100000011" in now and "LOCALAI_NODE1_DROPLET_ID=300000003" in now
    assert now.count("LOCALAI_NODE1_DROPLET_ID") == 1
    _sync(tmp_path, "LOCALAI_NODE1_DROPLET_ID=300000003\n")  # no-op must not clobber the backup
    assert _sync(tmp_path, None, "--restore").returncode == 0
    assert "LOCALAI_NODE1_DROPLET_ID=200000002" in f.read_text()


@pytest.mark.parametrize("payload", ["EVIL=1\n", "LOCALAI_NODE1_DROPLET_ID=1;rm -rf /\n", "LOCALAI_NODE1_DROPLET_ID=$(id)\n"])
def test_sync_rejects_unknown_keys_and_unsafe_values(tmp_path, payload):
    r = _sync(tmp_path, payload)
    assert r.returncode == 2 and not (tmp_path / "etc" / "fleet.env").exists()


def test_deploy_script_runs_sync_before_restart_and_restores_on_rollback():
    text = (ROOT / "scripts" / "deploy_remote.sh").read_text()
    assert text.index("sync_fleet_env.sh") < text.index('systemctl restart "$SERVICE"\nif wait_healthy')
    assert "--restore" in text and "FLEET_CHANGED" in text


def test_cd_renders_only_variables_and_passes_them_to_the_server():
    cd = yaml.safe_load((ROOT / ".github/workflows/cd.yml").read_text())
    steps = cd["jobs"]["deploy"]["steps"]
    names = [s.get("name", "") for s in steps]
    i_render = next(i for i, n in enumerate(names) if n.startswith("Render and validate fleet"))
    i_deploy = next(i for i, n in enumerate(names) if n.startswith("Deploy over SSH"))
    assert i_render < i_deploy
    env_vals = " ".join(str(v) for v in steps[i_render]["env"].values())
    assert "secrets." not in env_vals and "vars.LOCALAI_NODE1_DROPLET_ID" in env_vals
    assert "FLEET_ENV_B64" in steps[i_deploy]["env"] and "FLEET_ENV_B64" in steps[i_deploy]["run"]


def test_setup_helper_dry_run_and_no_secret_on_a_command_line():
    text = SETUP.read_text()
    for line in text.splitlines():
        if "gh secret set" in line and "printf" not in line and "[dry-run]" not in line:
            assert "--body" not in line
    env = {**os.environ, "DEPLOY_HOST": "203.0.113.9", "DEPLOY_KEY_FILE": str(ROOT / "nonexistent_key_for_dry_run")}
    r = subprocess.run(["bash", str(SETUP), "--repo", "o/r", "--dry-run", "--auto-deploy"], env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stderr
    for expect in ("gh secret set DEPLOY_HOST", "environments/production", "branches/pdf-export-fix_2/protection", "AUTO_DEPLOY_BRANCH"):
        assert expect in r.stdout
