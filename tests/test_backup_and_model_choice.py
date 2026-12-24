"""The backup covers the whole library without secrets, and a chosen model is never swapped or dropped."""

import os
import sqlite3
import subprocess
from pathlib import Path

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
