"""The backup covers the whole library without secrets, and a chosen model is never swapped or dropped."""

import os
import sqlite3
import subprocess
from pathlib import Path

import pytest

from scripts.run_scheduled_backup import _what_failed

ROOT = Path(__file__).resolve().parents[1]
ORCH = (ROOT / "scripts" / "do_cloud_orchestrator.sh").read_text(encoding="utf-8")


def test_backup_reads_the_folder_it_is_installed_in_not_a_fixed_root_path():
    assert "LOCALAI_APP_DIR:-/root/" not in ORCH
    assert 'dirname "${BASH_SOURCE[0]}"' in ORCH


def test_backup_copies_the_library_and_keeps_keys_and_vault_local():
    body = ORCH.split("cmd_backup_spaces()", 1)[1].split("cmd_provision_pgvector", 1)[0]
    assert "/data/storage/" in body and "/data/databases/" in body
    for pattern in ("'*.key'", "'*.pem'", "'*.env'", "'*admin_vault*'"):
        assert f"--exclude {pattern}" in body
    assert "! -name '*admin_vault*'" in body
    assert "--delete" not in body


def test_spaces_keys_never_appear_on_a_command_line(tmp_path):
    log, storage = tmp_path / "commands.log", tmp_path / "app" / "storage"
    storage.mkdir(parents=True)
    sqlite3.connect(storage / "localai_app.db").close()
    for tool in ("s3cmd", "sqlite3"):
        fake = tmp_path / "bin" / tool
        fake.parent.mkdir(exist_ok=True)
        fake.write_text(f'#!/bin/sh\necho "{tool} $*" >> "{log}"\n')
        fake.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "LOCALAI_APP_DIR": str(tmp_path / "app"),
           "DO_SPACES_KEY": "KEY-ID", "DO_SPACES_SECRET": "KEY-SECRET"}
    for action in ("backup-spaces", "provision-spaces"):
        subprocess.run(["bash", str(ROOT / "scripts" / "do_cloud_orchestrator.sh"), action], env=env, check=True)
    calls = [line for line in log.read_text().splitlines() if line.startswith("s3cmd")]
    assert len(calls) == 4
    assert all("--config=" in call and "KEY-" not in call for call in calls)


def test_resume_keeps_the_selected_model():
    src = (ROOT / "web_app.py").read_text(encoding="utf-8")
    assert '"selected_model_id": _resumed_mid,' in src


def test_worker_refuses_to_replace_an_explicitly_chosen_model():
    src = (ROOT / "scripts" / "run_gpu_worker.py").read_text(encoding="utf-8")
    assert 'if not effective_model_id.startswith("indictrans2"):' in src


def _run_backup(tmp_path, *, s3cmd):
    """Runs the real script with stand-ins for `s3cmd` and `sqlite3`, and returns the result and the uploads."""
    log, tools = tmp_path / "uploads.log", tmp_path / "bin"
    tools.mkdir()
    (tools / "s3cmd").write_text(f'#!/bin/bash\necho "$*" >> "{log}"\n{s3cmd}\n')
    (tools / "sqlite3").write_text("""#!/bin/bash\nout="${2#.backup \\'}"; echo copy > "${out%\\'}"\n""")
    for tool in tools.iterdir():
        tool.chmod(0o755)
    env = {**os.environ, "PATH": f"{tools}:{os.environ['PATH']}", "LOCALAI_APP_DIR": str(tmp_path / "app"),
           "DO_SPACES_KEY": "KEY-ID", "DO_SPACES_SECRET": "KEY-SECRET"}
    script = str(ROOT / "scripts" / "do_cloud_orchestrator.sh")
    done = subprocess.run(["bash", script, "backup-spaces"], env=env, capture_output=True, text=True)
    return done, log.read_text().splitlines()


def _library(tmp_path):
    storage = tmp_path / "app" / "storage"
    (storage / "books").mkdir(parents=True)
    for name in ("localai_app.db", "durable_jobs.db", "books/good.json"):
        (storage / name).write_text("x")
    return storage


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root may read every file")
def test_one_unreadable_file_does_not_keep_the_rest_out_of_the_backup(tmp_path):
    locked = _library(tmp_path) / "books" / "old [copy].json"
    locked.write_text("x")
    locked.chmod(0)
    excluded = tmp_path / "excluded"
    keep = f'while [ $# -gt 0 ]; do [ "$1" = --exclude-from ] && cp "$2" "{excluded}"; shift; done'
    done, uploads = _run_backup(tmp_path, s3cmd=keep)
    assert done.returncode == 20
    assert "books/old [copy].json" in done.stderr
    assert excluded.read_text() == "books/old [[]copy].json\n"
    assert any("/data/databases/" in u for u in uploads) and any("/data/storage/" in u for u in uploads)


def test_failed_library_copy_still_copies_the_databases_and_leaves_no_snapshot(tmp_path):
    _library(tmp_path)
    seen = tmp_path / "snapshot"
    done, uploads = _run_backup(
        tmp_path, s3cmd=f'for a in "$@"; do case "$a" in /tmp/localai_backup_*/localai_app.db) '
        f'echo "$(dirname "$a") $(stat -c %a "$(dirname "$a")")" > "{seen}";; */data/storage/) exit 1;; esac; done'
    )
    folder, mode = seen.read_text().split()
    assert done.returncode == 20 and any("/data/databases/" in u for u in uploads)
    assert mode == "700" and not Path(folder).exists()


def test_the_incident_says_why_the_backup_failed():
    failed = {"spaces_tried": True, "spaces_log": "[INFO] start\nERROR: Access denied for this key\nbye"}
    assert "Access denied" in _what_failed(failed)
    assert "incomplete" in _what_failed({**failed, "spaces_incomplete": True})
    assert "not set up" in _what_failed({"spaces_tried": False})
