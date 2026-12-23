"""Functional tests for scripts/migrate_to_nonroot.sh, run against a temp tree with fake systemctl/useradd/curl/chown.

Nothing here touches the real system: every path is injected through environment variables and every privileged binary is
a recording stub placed first on PATH.
"""
from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "migrate_to_nonroot.sh"
SUDOERS_TMPL = REPO / "scripts" / "sudoers_localai_deploy.tmpl"
pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="bash required")


def _exe(path: Path, body: str) -> None:
    path.write_text("#!/usr/bin/env bash\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


@pytest.fixture()
def box(tmp_path: Path):
    bindir = tmp_path / "fakebin"
    bindir.mkdir()
    log = tmp_path / "calls.log"
    unit_dir = tmp_path / "systemd"
    unit_dir.mkdir()
    old_dir = tmp_path / "root" / "local-ai-document-system"
    (old_dir / "scripts").mkdir(parents=True)
    (old_dir / "venv" / "bin").mkdir(parents=True)
    (old_dir / "storage").mkdir()
    (old_dir / "storage" / "tenant.db").write_text("DATA")
    (old_dir / "venv" / "pyvenv.cfg").write_text(f"home = {old_dir}/venv/bin\n")
    _exe(old_dir / "venv" / "bin" / "streamlit", f"#!{old_dir}/venv/bin/python\n")
    shutil.copy(REPO / "scripts" / "sync_fleet_env.sh", old_dir / "scripts" / "sync_fleet_env.sh")
    old_home = tmp_path / "root"
    (old_home / ".localai_secrets").mkdir()
    (old_home / ".localai_secrets" / "vault.master.key").write_text("K" * 44)
    unit = (REPO / "scripts" / "localai-streamlit.service").read_text().replace("/root/local-ai-document-system", str(old_dir))
    (unit_dir / "localai-streamlit.service").write_text(unit)

    user_marker = tmp_path / "user_created"
    _exe(bindir / "systemctl", f'echo "systemctl $*" >> "{log}"; '
         'case "$1" in is-active) exit 0;; show) echo 4242;; esac; exit 0')
    _exe(bindir / "curl", f'if [ -n "${{FAKE_UNHEALTHY_NEW:-}}" ] && grep -q "^User=localai" "{unit_dir}/localai-streamlit.service"; then exit 22; fi; exit 0')
    _exe(bindir / "useradd", f'echo "useradd $*" >> "{log}"; touch "{user_marker}"')
    _exe(bindir / "getent", f'if [ "$1" = passwd ] && [ -e "{user_marker}" ]; then echo "localai:x:999:999::/::/bin/bash"; exit 0; fi; exit 2')
    for name in ("passwd", "usermod", "chown"):
        _exe(bindir / name, f'echo "{name} $*" >> "{log}"')
    env = {
        **os.environ,
        "PATH": f"{bindir}:{os.environ['PATH']}",
        "MIGRATE_SKIP_ROOT_CHECK": "1",
        "OLD_DIR": str(old_dir),
        "NEW_DIR": str(tmp_path / "opt" / "local-ai-document-system"),
        "OLD_HOME": str(old_home),
        "APP_HOME": str(tmp_path / "var" / "localai"),
        "UNIT_DIR": str(unit_dir),
        "SUDOERS_DIR": str(tmp_path / "sudoers.d"),
        "HELPER": str(tmp_path / "sbin" / "localai-sync-fleet-env"),
        "BACKUP_ROOT": str(tmp_path / "backups"),
        "HEALTH_TIMEOUT": "3",
    }
    for key in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy"):
        env.pop(key, None)
    env["NO_PROXY"] = "*"

    class Box:
        pass

    b = Box()
    b.env, b.log, b.old_dir, b.unit_dir, b.tmp = env, log, old_dir, unit_dir, tmp_path
    b.new_dir = Path(env["NEW_DIR"])
    b.run = lambda *args, **kw: subprocess.run(["bash", str(SCRIPT), *args], env={**env, **kw.get("env", {})},
                                                capture_output=True, text=True, timeout=60)
    return b


def test_plan_changes_nothing(box):
    before = (box.unit_dir / "localai-streamlit.service").read_text()
    r = box.run("plan")
    assert r.returncode == 0, r.stderr + r.stdout
    assert "PLAN" in r.stdout and not box.new_dir.exists()
    assert (box.unit_dir / "localai-streamlit.service").read_text() == before
    assert not box.log.exists() or "useradd" not in box.log.read_text()


def test_apply_requires_explicit_yes(box):
    r = box.run("apply")
    assert r.returncode != 0 and "--yes" in r.stderr
    assert not box.new_dir.exists()


def test_apply_refuses_without_vault_key(box):
    (box.tmp / "root" / ".localai_secrets" / "vault.master.key").unlink()
    r = box.run("apply", "--yes")
    assert r.returncode != 0 and "vault master key not found" in r.stderr
    assert not box.new_dir.exists(), "must not copy anything when the key is missing"
    assert "User=" not in (box.unit_dir / "localai-streamlit.service").read_text()


def test_apply_migrates_and_leaves_old_install_untouched(box):
    r = box.run("apply", "--yes")
    assert r.returncode == 0, r.stderr + r.stdout
    unit = (box.unit_dir / "localai-streamlit.service").read_text()
    assert f"WorkingDirectory={box.new_dir}" in unit and "User=localai" in unit and "/root/" not in unit
    assert str(box.old_dir) not in unit
    assert (box.new_dir / "storage" / "tenant.db").read_text() == "DATA"
    assert (box.old_dir / "storage" / "tenant.db").read_text() == "DATA", "old copy must stay"
    assert (box.old_dir / "venv" / "pyvenv.cfg").read_text().count(str(box.old_dir)) == 1
    assert str(box.new_dir) in (box.new_dir / "venv" / "pyvenv.cfg").read_text()
    assert str(box.new_dir) in (box.new_dir / "venv" / "bin" / "streamlit").read_text()
    key = Path(box.env["APP_HOME"]) / ".localai_secrets" / "vault.master.key"
    assert key.read_text() == "K" * 44 and stat.S_IMODE(key.stat().st_mode) == 0o600
    sudoers = Path(box.env["SUDOERS_DIR"]) / "localai-deploy"
    assert sudoers.exists() and stat.S_IMODE(sudoers.stat().st_mode) == 0o440
    assert "ALL=(root) NOPASSWD" in sudoers.read_text() and "ALL=(ALL)" not in sudoers.read_text()
    assert Path(box.env["HELPER"]).exists()


def test_unhealthy_new_install_rolls_back_automatically(box):
    original = (box.unit_dir / "localai-streamlit.service").read_text()
    r = box.run("apply", "--yes", env={"FAKE_UNHEALTHY_NEW": "1"})
    assert r.returncode == 1, r.stdout + r.stderr
    assert (box.unit_dir / "localai-streamlit.service").read_text() == original
    assert "rolling back" in r.stdout and "rollback healthy" in r.stdout


def test_manual_rollback_restores_units(box):
    original = (box.unit_dir / "localai-streamlit.service").read_text()
    assert box.run("apply", "--yes").returncode == 0
    assert (box.unit_dir / "localai-streamlit.service").read_text() != original
    r = box.run("rollback")
    assert r.returncode == 0, r.stderr + r.stdout
    assert (box.unit_dir / "localai-streamlit.service").read_text() == original


def test_second_apply_refused_when_target_not_empty(box):
    assert box.run("apply", "--yes").returncode == 0
    r = box.run("apply", "--yes")
    assert r.returncode != 0


def test_sudoers_template_is_narrow():
    text = SUDOERS_TMPL.read_text()
    assert "NOPASSWD: ALL" not in text and "ALL=(ALL" not in text
    assert "__HELPER__" in text and "restart __SERVICE__" in text


def test_deploy_user_may_restart_the_health_sidecar():
    """The deploy script ignores a failed sidecar restart, so a missing rule would leave it on old code silently."""
    assert "$SUDO systemctl try-restart localai-health" in (REPO / "scripts" / "deploy_remote.sh").read_text()
    assert "__SYSTEMCTL__ try-restart localai-health," in SUDOERS_TMPL.read_text()


def test_harden_is_reversible(box):
    assert box.run("apply", "--yes").returncode == 0
    assert box.run("harden").returncode == 0
    conf = box.unit_dir / "localai-streamlit.service.d" / "20-hardening.conf"
    assert conf.exists() and "NoNewPrivileges" in conf.read_text() and "NoNewPrivileges=true" not in conf.read_text()
    assert box.run("unharden").returncode == 0 and not conf.exists()


def test_deploy_script_uses_root_helper_when_not_root():
    text = (REPO / "scripts" / "deploy_remote.sh").read_text()
    assert "run_fleet_sync()" in text and "sudo -n \"$FLEET_HELPER\"" in text
    assert "run_fleet_sync --restore" in text and 'run_fleet_sync "$SERVICE"' in text


def test_deploy_script_never_blocks_on_sudo_password_and_skips_unit_sync_when_not_root():
    text = (REPO / "scripts" / "deploy_remote.sh").read_text()
    assert 'SUDO="sudo -n"' in text
    assert "SYNC_UNIT=1 ignored for a non-root deploy user" in text


# --- release-folder layout (current -> releases/<sha>, venv + data in shared/) and systemd drop-ins ------------------------
DROPIN_BIND = (
    '[Service]\nEnvironment="LOCALAI_BIND_ADDRESS=0.0.0.0"\nExecStart=\n'
    "ExecStart={old}/current/venv/bin/streamlit run web_app.py --server.address ${{LOCALAI_BIND_ADDRESS}}\n"
)
DROPIN_FLEET = "[Service]\nEnvironmentFile=-/etc/localai/fleet.env\n"


@pytest.fixture()
def release_box(box):
    old = box.old_dir
    shutil.rmtree(old / "venv")
    (old / "shared" / "venv" / "bin").mkdir(parents=True)
    (old / "shared" / "storage").mkdir(parents=True)
    (old / "shared" / "venv" / "pyvenv.cfg").write_text("home = /usr/bin\n")
    _exe(old / "shared" / "venv" / "bin" / "streamlit", f"#!{old}/shared/venv/bin/python\n")
    (old / "releases" / "abc1234").mkdir(parents=True)
    (old / "releases" / "abc1234" / "venv").symlink_to("../../shared/venv")  # relative links must survive as they are
    (old / "current").symlink_to("releases/abc1234")
    (old / "shared" / "abs_link").symlink_to(old / "shared" / "storage")  # absolute link into the old tree
    d = box.unit_dir / "localai-streamlit.service.d"
    d.mkdir()
    (d / "05-bind-address.conf").write_text(DROPIN_BIND.format(old=old))
    (d / "10-fleet-env.conf").write_text(DROPIN_FLEET)
    box.dropin_dir = d
    return box


def test_release_layout_is_relocated_and_dropins_rewritten(release_box):
    b = release_box
    r = b.run("apply", "--yes")
    assert r.returncode == 0, r.stderr + r.stdout
    new = b.new_dir
    assert str(new) in (new / "shared" / "venv" / "bin" / "streamlit").read_text(), "shared/venv launcher must be relocated"
    assert str(b.old_dir) not in (new / "shared" / "venv" / "bin" / "streamlit").read_text()
    assert (new / "shared" / "abs_link").readlink() == new / "shared" / "storage", "absolute link must be retargeted"
    assert (new / "current").readlink() == Path("releases/abc1234"), "relative links must be left alone"
    assert (new / "releases" / "abc1234" / "venv").resolve() == (new / "shared" / "venv").resolve()
    bind = (b.dropin_dir / "05-bind-address.conf").read_text()
    assert str(new) in bind and str(b.old_dir) not in bind, "drop-in ExecStart must follow the move"
    assert (b.dropin_dir / "10-fleet-env.conf").read_text() == DROPIN_FLEET


def test_unhealthy_new_install_restores_dropins(release_box):
    b = release_box
    original = (b.dropin_dir / "05-bind-address.conf").read_text()
    r = b.run("apply", "--yes", env={"FAKE_UNHEALTHY_NEW": "1"})
    assert r.returncode == 1, r.stdout + r.stderr
    assert (b.dropin_dir / "05-bind-address.conf").read_text() == original


def test_manual_rollback_restores_dropins(release_box):
    b = release_box
    original = (b.dropin_dir / "05-bind-address.conf").read_text()
    assert b.run("apply", "--yes").returncode == 0
    assert (b.dropin_dir / "05-bind-address.conf").read_text() != original
    assert b.run("rollback").returncode == 0
    assert (b.dropin_dir / "05-bind-address.conf").read_text() == original


def test_venv_python_under_old_home_is_refused_before_anything_changes(release_box):
    b = release_box
    (b.old_dir / "shared" / "venv" / "pyvenv.cfg").write_text(f"home = {b.tmp}/root/.local/py312/bin\n")
    for args in (("plan",), ("apply", "--yes")):
        r = b.run(*args)
        assert r.returncode != 0 and "cannot run it" in r.stderr, r.stdout + r.stderr
    assert not b.new_dir.exists()
    assert not b.log.exists() or "useradd" not in b.log.read_text()
