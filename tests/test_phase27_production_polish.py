"""
tests/test_phase27_production_polish.py
---------------------------------------
100% offline verification for all 3 Production Readiness Priorities:
1. Zero deprecated `use_container_width` calls in `web_app.py`, `services/`, `nyayaflow/`.
2. Zero legacy `.bak*` files in `services/` and `translation/`.
3. Automated Daily Backup (`scripts/run_scheduled_backup.py` + systemd timer/service) creates
   consistent SQLite snapshots and syncs to DO Spaces via encrypted vault credentials.
4. HMAC-signed F5-Persistent Login Session Restore (`issue_f5_resume_token` / `verify_f5_resume_token`).
5. Quality & Human Sign-Off Report builder from language bundle + headless AST guard.
"""

from __future__ import annotations

import ast
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pytest

import scripts.run_scheduled_backup as backup_mod
from services.admin_vault import AdminCredentialVault
from services.runtime_secrets import RuntimeSecretsService
from web.session_persistence import (
    build_signoff_report_from_lang_bundle,
    issue_f5_resume_token,
    verify_f5_resume_token,
)


def test_01_zero_deprecated_use_container_width_and_zero_bak_files() -> None:
    targets = (
        [_REPO_ROOT / "web_app.py"]
        + sorted((_REPO_ROOT / "services").glob("*.py"))
        + sorted((_REPO_ROOT / "nyayaflow").glob("*.py"))
    )
    offenders = [str(p.relative_to(_REPO_ROOT)) for p in targets if "use_container_width" in p.read_text(encoding="utf-8")]
    assert offenders == [], f"Found deprecated use_container_width in: {offenders}"

    bak_files = list((_REPO_ROOT / "services").glob("*.bak*")) + list((_REPO_ROOT / "translation").glob("*.bak*"))
    assert bak_files == [], f"Found legacy .bak files: {bak_files}"


def test_02_automated_daily_backup_sqlite_and_spaces_vault(tmp_path: Path) -> None:
    assert (_REPO_ROOT / "scripts" / "localai-backup.service").is_file()
    assert (_REPO_ROOT / "scripts" / "localai-backup.timer").is_file()

    storage = tmp_path / "storage"
    storage.mkdir()
    conn = sqlite3.connect(str(storage / "localai_app.db"))
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY);")
    conn.execute("INSERT INTO t VALUES (1);")
    conn.commit()
    conn.close()

    vault = AdminCredentialVault(db_path=tmp_path / "vault.db", master_key_path=tmp_path / ".k")
    rts = RuntimeSecretsService(vault=vault)
    actor = SimpleNamespace(user_id="adm", tenant_id="t1", role="admin", username="admin")
    rts.save_credential(actor, key_name="do_spaces_access_key", value="SPACES_KEY_123456", is_enabled=True)
    rts.save_credential(actor, key_name="do_spaces_secret_key", value="SPACES_SEC_987654", is_enabled=True)
    rts.save_credential(actor, key_name="do_spaces_bucket", value="prod-backups", is_enabled=True)

    calls: List[List[str]] = []

    def _mock_subproc(argv: List[str], **kwargs: Any) -> Any:
        calls.append(list(argv))
        return SimpleNamespace(returncode=0, stdout="Uploaded to Spaces", stderr="")

    res = backup_mod.run_automated_backup(
        storage_root=storage,
        runtime_secrets=rts,
        subprocess_runner=_mock_subproc,
    )
    assert res["ok"] is True
    assert len(res["local_snapshots"]) == 1
    assert Path(res["local_snapshots"][0]).is_file()
    assert res["spaces_synced"] is True
    assert any("backup-spaces" in c for c in calls)


@pytest.mark.parametrize("synced,exit_code", [(True, 0), (False, 1)])
def test_backup_without_an_offsite_copy_is_reported_as_failed(monkeypatch, synced: bool, exit_code: int) -> None:
    incidents: List[Any] = []
    monkeypatch.setattr(backup_mod, "record_runtime_incident", lambda *a, **kw: incidents.append(a))
    monkeypatch.setattr(
        backup_mod,
        "run_automated_backup",
        lambda: {"timestamp_utc": "t", "local_snapshots": ["a.db"], "spaces_synced": synced, "spaces_log": ""},
    )
    assert backup_mod.main() == exit_code
    assert len(incidents) == (0 if synced else 1)


def test_03_f5_hmac_session_persistence_and_signoff_report() -> None:
    key = b"0" * 32
    tok = issue_f5_resume_token("sess_abc123", ttl_seconds=3600, secret_key=key, now_ts=1000.0)
    assert "." in tok
    # Valid token restores cleanly
    assert verify_f5_resume_token(tok, secret_key=key, now_ts=1500.0) == "sess_abc123"
    # Expired token rejected
    assert verify_f5_resume_token(tok, secret_key=key, now_ts=5000.0) is None
    # Tampered signature rejected
    assert verify_f5_resume_token(tok[:-2] + "ff", secret_key=key, now_ts=1500.0) is None

    rep = build_signoff_report_from_lang_bundle(
        {
            "engine_name": "IndicTrans2-1B-CT2",
            "pages": [
                {"page_number": 1, "fluency_score": 96, "humanizer_polished": 2, "humanizer_reverted": 0},
                {"page_number": 2, "fluency_score": 92, "humanizer_polished": 1, "humanizer_reverted": 0},
            ],
        },
        book_title="My Book.pdf",
        source_lang="eng",
        target_lang="hin",
    )
    assert rep["total_blocks"] == 2
    assert rep["signoff_ready"] is True
    assert "Quality, Alignment & Human Sign-Off Report" in rep["html_report"]

    # Headless AST guard
    tree = ast.parse((_REPO_ROOT / "web" / "session_persistence.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("PySide6", "ui."))
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith(("PySide6", "ui."))
