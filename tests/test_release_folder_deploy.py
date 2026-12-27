"""
tests/test_release_folder_deploy.py
-----------------------------------
deploy_remote.sh against a `current -> releases/<sha>` server layout, run for real in a temp dir with a local git
repository and stand-ins for systemctl / curl / journalctl.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from services.durable_job_store import DurableJobStore
from services.gpu_ephemeral_orchestrator import GpuFleetRunLedger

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

    def deploy(sha="", **extra_env):
        env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "REPO_URL": f"file://{repo}",
               "HEALTH_TIMEOUT": "3", "LOCALAI_ETC_DIR": str(tmp_path / "etc"), "SYSTEMD_DIR": str(tmp_path / "sd"),
               "SKIP_SYSTEMCTL": "1", "SUDO": "", **extra_env}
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


@pytest.mark.parametrize("verdict, skip, released", [(0, False, True), (1, False, False), (1, True, True)])
def test_book_check_decides_whether_the_new_release_goes_live(server, verdict, skip, released):
    repo, app, _, deploy = server
    (repo / "tools").mkdir()
    (repo / "tools" / "release_book_check.py").write_text("")
    sha = _commit(repo, "v2")
    python = app / "shared" / "venv" / "bin" / "python"  # stands in for the check's verdict
    python.write_text(f"#!/bin/sh\nexit {verdict}\n")
    python.chmod(0o755)
    flag = app / "shared" / "release_check" / "SKIP_ONCE"
    if skip:
        flag.parent.mkdir()
        flag.write_text("")
    before = os.readlink(app / "current")

    result = deploy(sha)

    assert (result.returncode == 0) is released, result.stdout + result.stderr
    assert (os.readlink(app / "current") != before) is released
    assert not flag.exists()


def test_an_older_version_does_not_replace_the_live_one(server):
    repo, app, old, deploy = server
    new = _commit(repo, "v2")
    assert deploy(new).returncode == 0
    r = deploy(old)
    assert r.returncode == 1 and "older than the live version" in r.stdout, r.stdout + r.stderr
    assert os.readlink(app / "current") == f"releases/{new[:7]}"

    assert deploy(new).returncode == 0, "the live version itself can be released again"
    r = deploy(old, DEPLOY_OLDER_VERSION="1")
    assert r.returncode == 0, r.stdout + r.stderr
    assert (app / "current" / "web_app.py").read_text() == "VERSION = 'v1'\n"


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


def _save_job(app, status, minutes_ago, *, gpu=False):
    storage = app / "shared" / "storage"
    seen = (datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)).isoformat()
    if gpu:
        store = GpuFleetRunLedger(db_path=storage / "gpu_fleet_runs.db")
        store.create_run(run_id="run_1", job_id="j", tenant_id="t")
        query, db = "UPDATE gpu_fleet_runs SET status = ?, last_heartbeat_utc = ?", store.db_path
    else:
        db = storage / "durable_jobs.db"
        DurableJobStore(db_path=db)
        query = ("INSERT INTO background_jobs (id, user_id, tenant_id, created_at, status, updated_at) "
                 "VALUES ('job_1', 'u', 't', '', ?, ?)")
    with sqlite3.connect(db) as conn:
        conn.execute(query, (status, seen))
    conn.close()


@pytest.mark.parametrize("status,gpu", [("RUNNING", False), ("QUEUED", False), ("running", True)])
def test_refuses_to_restart_over_running_work(server, status, gpu):
    repo, app, old, deploy = server
    _save_job(app, status, 2, gpu=gpu)
    r = deploy(_commit(repo, "v2"))
    assert r.returncode == 1 and "would interrupt" in r.stdout, r.stdout + r.stderr
    assert os.readlink(app / "current") == f"releases/{old[:7]}"


@pytest.mark.parametrize("status,minutes_ago,gpu", [
    ("COMPLETED", 1, False), ("PAUSED", 1, False), ("RUNNING", 600, False), ("running", 600, True),
])
def test_finished_paused_or_abandoned_work_does_not_block(server, status, minutes_ago, gpu):
    repo, app, old, deploy = server
    _save_job(app, status, minutes_ago, gpu=gpu)
    new = _commit(repo, "v2")
    r = deploy(new)
    assert r.returncode == 0, r.stdout + r.stderr
    assert os.readlink(app / "current") == f"releases/{new[:7]}"


def test_job_that_starts_during_the_deploy_keeps_the_live_release(server):
    repo, app, old, deploy = server
    _save_job(app, "COMPLETED", 1)
    db = app / "shared" / "storage" / "durable_jobs.db"
    # the package install is the slow step in which a user can start a job
    pip = app / "shared" / "venv" / "bin" / "pip"
    now = datetime.now(timezone.utc).isoformat()
    pip.write_text(f"""#!/bin/sh
[ "$1" = install ] || exit 0
python3 -c "import sqlite3; c = sqlite3.connect('{db}'); c.execute(\\"UPDATE background_jobs SET status='RUNNING', updated_at='{now}'\\"); c.commit()"
""")
    pip.chmod(0o755)
    (repo / "requirements-server.txt").write_text("")
    r = deploy(_commit(repo, "v2"))
    assert r.returncode == 1 and "started during the deploy" in r.stdout, r.stdout + r.stderr
    assert os.readlink(app / "current") == f"releases/{old[:7]}"
    assert [p.name for p in (app / "releases").iterdir()] == [old[:7]]
