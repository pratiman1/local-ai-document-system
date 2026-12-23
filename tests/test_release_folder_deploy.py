"""
tests/test_release_folder_deploy.py
-----------------------------------
deploy_remote.sh against a `current -> releases/<sha>` server layout, run for real in a temp dir with a local git
repository and stand-ins for systemctl / curl / journalctl.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "deploy_remote.sh"

pytestmark = pytest.mark.skipif(os.name != "posix" or not shutil.which("git"), reason="needs bash, git and symlinks")


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@example.com", "-c", "user.name=t", *args],
                          check=True, capture_output=True, text=True).stdout.strip()


def _commit(repo, version):
    (repo / "web_app.py").write_text(f"VERSION = '{version}'\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", version)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture()
def server(tmp_path):
    repo = tmp_path / "repo"
    (repo / "uploads").mkdir(parents=True)
    (repo / "uploads" / ".gitkeep").write_text("")
    _git(repo, "init", "-q", "-b", "deploy")
    old = _commit(repo, "v1")

    app = tmp_path / "app"
    rel = app / "releases" / old[:7]
    rel.mkdir(parents=True)
    (rel / "web_app.py").write_text("VERSION = 'v1'\n")
    (rel / ".env").write_text("A=1\n")
    for name in ("uploads", "storage", "venv"):
        (app / "shared" / name).mkdir(parents=True)
        (rel / name).symlink_to(f"../../shared/{name}")
    st = app / "shared" / "venv" / "bin" / "streamlit"
    st.parent.mkdir()
    st.write_text("#!/bin/sh\n")
    st.chmod(0o755)
    (app / "shared" / "uploads" / "client.pdf").write_text("keep me")
    (app / "current").symlink_to(f"releases/{old[:7]}")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stubs = {
        "systemctl": f'case "$1" in list-unit-files) echo "svc.service enabled";; show) echo "{app}/current";; esac',
        # healthy unless the live release contains a file called UNHEALTHY
        "curl": f'[ ! -e "{app}/current/UNHEALTHY" ]',
        "journalctl": "true",
        "sudo": 'shift; exec "$@"',
    }
    for name, body in stubs.items():
        p = bin_dir / name
        p.write_text(f"#!/bin/sh\n{body}\n")
        p.chmod(0o755)

    def deploy(sha=""):
        env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "REPO_URL": f"file://{repo}",
               "HEALTH_TIMEOUT": "3", "LOCALAI_ETC_DIR": str(tmp_path / "etc"), "SYSTEMD_DIR": str(tmp_path / "sd"),
               "SKIP_SYSTEMCTL": "1", "SUDO": ""}
        env.pop("FLEET_ENV_B64", None)
        # fed on stdin, exactly as the workflow does over ssh
        return subprocess.run(["bash", "-s", "--", str(app), "deploy", "svc", sha], input=SCRIPT.read_text(),
                              env=env, capture_output=True, text=True, timeout=60)

    return repo, app, old, deploy


def test_deploy_switches_current_and_keeps_data_and_settings(server):
    repo, app, old, deploy = server
    new = _commit(repo, "v2")
    r = deploy(new)
    assert r.returncode == 0, r.stdout + r.stderr
    assert os.readlink(app / "current") == f"releases/{new[:7]}"
    cur = app / "current"
    assert (cur / "web_app.py").read_text() == "VERSION = 'v2'\n"
    assert (cur / "uploads" / "client.pdf").read_text() == "keep me"
    assert (cur / "uploads").is_symlink() and (cur / "venv").is_symlink()
    assert (cur / ".env").read_text() == "A=1\n"
    assert (app / "releases" / old[:7]).is_dir()


def test_unhealthy_release_is_rolled_back(server):
    repo, app, old, deploy = server
    (repo / "UNHEALTHY").write_text("")
    r = deploy(_commit(repo, "broken"))
    assert r.returncode == 1 and "rollback healthy" in r.stdout, r.stdout + r.stderr
    assert os.readlink(app / "current") == f"releases/{old[:7]}"


@pytest.mark.parametrize("breakage,message", [
    (lambda rel: (rel / "web_app.py").write_text("VERSION = 'hotfix'\n"), "differ from commit"),
    (lambda rel: ((rel / "exports").mkdir(), (rel / "exports" / "book.pdf").write_text("x")), "holding data"),
    (lambda rel: (rel / "users.db").write_text("x"), "would not have"),
])
def test_refuses_to_leave_hand_edits_or_data_behind(server, breakage, message):
    repo, app, old, deploy = server
    breakage(app / "releases" / old[:7])
    r = deploy(_commit(repo, "v2"))
    assert r.returncode == 1 and message in r.stdout, r.stdout + r.stderr
    assert os.readlink(app / "current") == f"releases/{old[:7]}"
    assert [p.name for p in (app / "releases").iterdir()] == [old[:7]]
