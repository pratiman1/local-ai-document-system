"""
tests/test_phase14_self_healing.py
----------------------------------
Phase 14 automated verification for:
1. Config Contract Test (SPEED_MODE_CONFIGS keys + repair_speed_mode_configs self-heal).
2. Startup Self-Heal Test (missing dirs, stale .tmp files, stale "running" SQLite job,
   missing system_settings keys, and retry_on_transient).
3. Allowlist Guard Test (rejects non-allowlisted packages; mocks subprocess.run for allowlisted).
4. Graceful Degradation Test (missing optional deps like docling/ollama/google-auth never crash).
5. Headless UI Render Smoke Test (streamlit.testing.v1.AppTest.from_file("web_app.py")
   verifying zero uncaught exceptions on boot and authenticated logged-in render!).
"""

from __future__ import annotations

import builtins
import os
import sqlite3
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from services.auth_db import AuthDatabase
from services.self_healer import (
    ALLOWLISTED_PIP_PACKAGES,
    SelfHealingManager,
    repair_speed_mode_configs,
    retry_on_transient,
)
from translation.batch_optimizer import SPEED_MODE_CONFIGS


# ---------------------------------------------------------------------------
# 1. Config Contract & Headless Guard Test
# ---------------------------------------------------------------------------

def test_01_config_contract_and_headless_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def _blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "PySide6" or name.startswith("PySide6.") or name == "ui" or name.startswith("ui."):
            raise ImportError(f"Blocked forbidden GUI import: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)
    src = Path(_REPO_ROOT, "services", "self_healer.py").read_text(encoding="utf-8")
    assert "import PySide6" not in src and "from PySide6" not in src
    assert "from ui." not in src and "import ui." not in src

    required_keys = {
        "label",
        "num_beams",
        "token_budget",
        "max_batch_size",
        "do_sample",
        "temperature",
        "seed",
        "digital_fast_path",
    }
    assert set(SPEED_MODE_CONFIGS.keys()) == {"fast", "balanced", "high_accuracy"}
    for mode, cfg in SPEED_MODE_CONFIGS.items():
        assert required_keys.issubset(cfg.keys()), f"Mode {mode} missing keys"

    # Verify repair_speed_mode_configs backfills missing keys cleanly on a broken dict
    broken = {"fast": {"label": "Fast"}}
    warns = repair_speed_mode_configs(broken)
    assert len(warns) >= 2
    assert "balanced" in broken
    assert broken["fast"]["digital_fast_path"] is True
    assert broken["fast"]["num_beams"] == 2


# ---------------------------------------------------------------------------
# 2. Startup Self-Heal & Transient Auto-Retry Test
# ---------------------------------------------------------------------------

def test_02_startup_self_heal_and_transient_retry(tmp_path: Path) -> None:
    base_dir = tmp_path / "app_root"
    storage_root = base_dir / "storage"
    db_path = base_dir / "data" / "auth.sqlite3"
    db_path.parent.mkdir(parents=True, exist_ok=True)

    # Create a stale *.tmp file older than 2 hours
    storage_root.mkdir(parents=True, exist_ok=True)
    stale_tmp = storage_root / "orphan_upload.tmp"
    stale_tmp.write_text("partial", encoding="utf-8")
    old_mtime = time.time() - 7200
    os.utime(stale_tmp, (old_mtime, old_mtime))

    # Create a fresh *.tmp file (must NOT be deleted)
    fresh_tmp = storage_root / "active_upload.tmp"
    fresh_tmp.write_text("in-flight", encoding="utf-8")

    # Seed SQLite DB with a stale "running" job and missing system_settings keys
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE system_settings (key TEXT PRIMARY KEY, value TEXT, updated_at TEXT);")
    conn.execute("CREATE TABLE jobs (id TEXT PRIMARY KEY, status TEXT, error_message TEXT, updated_at TEXT);")
    conn.execute("INSERT INTO jobs (id, status, error_message, updated_at) VALUES ('job-crashed-1', 'running', '', '');")
    conn.commit()
    conn.close()

    healer = SelfHealingManager(
        base_dir=base_dir,
        storage_root=storage_root,
        db_path=db_path,
        stale_tmp_age_seconds=3600,
    )
    report = healer.run_startup_heal(probe_services=False, allow_auto_install=False)

    assert (base_dir / "logs").is_dir()
    assert (storage_root / "drafts").is_dir()
    assert not stale_tmp.exists()
    assert fresh_tmp.exists()
    assert report["sqlite"]["integrity"] == "ok"
    assert report["sqlite"]["stale_jobs_healed"] == 1
    assert "allow_online_ai" in report["sqlite"]["settings_backfilled"]

    # Confirm DB reflects reconciled job
    conn = sqlite3.connect(str(db_path))
    row = conn.execute("SELECT status FROM jobs WHERE id='job-crashed-1';").fetchone()
    conn.close()
    assert row is not None and row[0] == "interrupted"

    # Verify retry_on_transient succeeds after 2 transient sqlite3.OperationalError failures
    attempts = {"n": 0}

    @retry_on_transient(max_attempts=3, base_delay=0.001)
    def _flaky_op() -> str:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise sqlite3.OperationalError("database is locked")
        return "recovered"

    assert _flaky_op() == "recovered"
    assert attempts["n"] == 3


# ---------------------------------------------------------------------------
# 3. Allowlist Guard & Mocked Auto-Install Test
# ---------------------------------------------------------------------------

def test_03_allowlist_guard_and_mocked_auto_install(tmp_path: Path) -> None:
    healer = SelfHealingManager(base_dir=tmp_path)

    # Non-allowlisted package MUST raise ValueError even when allow_install=False
    with pytest.raises(ValueError, match="not in the allowlisted"):
        healer.auto_install_missing(packages=["malicious-evil-pkg"], allow_install=False)

    with pytest.raises(ValueError, match="not in the allowlisted"):
        healer.auto_install_missing(packages=["pymupdf; rm -rf /"], allow_install=True)

    # When allow_install=False, zero subprocess calls occur
    called_cmds: List[List[str]] = []

    def _fake_run(cmd: List[str], **kwargs: Any) -> Any:
        assert kwargs.get("shell") is not True
        called_cmds.append(cmd)
        return SimpleNamespace(returncode=0, stdout="Successfully installed", stderr="")

    res_disabled = healer.auto_install_missing(
        packages=["requests"],
        allow_install=False,
        subprocess_runner=_fake_run,
    )
    assert res_disabled["allowed"] is False
    assert called_cmds == []

    # When allow_install=True with allowlisted package, uses [sys.executable, "-m", "pip", ...]
    imported: List[str] = []
    res_ok = healer.auto_install_missing(
        packages=["requests"],
        allow_install=True,
        subprocess_runner=_fake_run,
        importer=lambda name: imported.append(name),
    )
    assert "requests" in ALLOWLISTED_PIP_PACKAGES
    assert res_ok["installed"] == ["requests"]
    assert res_ok["failed"] == []
    assert len(called_cmds) == 1
    assert called_cmds[0][:4] == [sys.executable, "-m", "pip", "install"]
    assert imported == ["requests"]


# ---------------------------------------------------------------------------
# 4. Graceful Degradation Test (Missing Optional Dependencies)
# ---------------------------------------------------------------------------

def test_04_graceful_degradation_missing_optional_deps(tmp_path: Path) -> None:
    healer = SelfHealingManager(base_dir=tmp_path)
    optional_missing = {"docling", "google.auth", "pptx"}

    def _fake_find_spec(name: str) -> Any:
        if name in optional_missing:
            return None
        return object()

    dep_report = healer.check_all_dependencies(
        probe_services=False,
        import_finder=_fake_find_spec,
        binary_finder=lambda _b: None,
    )
    assert dep_report["all_core_ok"] is True
    assert "docling" in dep_report["missing_optional"]
    assert "google-auth" in dep_report["missing_optional"]
    assert "ollama" in dep_report["missing_optional"]
    assert dep_report["missing_required"] == []


# ---------------------------------------------------------------------------
# 5. Headless Streamlit UI Render Smoke Test (Boot + Logged-In Admin Render)
# ---------------------------------------------------------------------------

def test_05_streamlit_ui_render_smoke_test(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from streamlit.testing.v1 import AppTest

    db_path = tmp_path / "smoke_auth.sqlite3"
    storage_root = tmp_path / "smoke_storage"
    monkeypatch.setenv("LOCALAI_AUTH_DB_PATH", str(db_path))
    monkeypatch.setenv("LOCALAI_STORAGE_ROOT", str(storage_root))
    monkeypatch.setenv("LOCALAI_AUTO_INSTALL_DEPS", "0")

    web_app_path = str(Path(_REPO_ROOT, "web_app.py"))

    # 1. Boot smoke test (unauthenticated Auth Gate) — zero uncaught exceptions
    at = AppTest.from_file(web_app_path, default_timeout=20)
    at.run()
    assert not at.exception, f"Uncaught exception on Auth Gate boot: {at.exception}"

    # 2. Logged-in Admin render smoke test (exercises sidebar SPEED_MODE_CONFIGS,
    #    all 6 tabs including Admin Governance Self-Healing panel!)
    auth_db = AuthDatabase(db_path)
    user = auth_db.register_user(
        username="smokeadmin",
        email="smokeadmin@example.com",
        password="StrongPass!2026",
    )
    authed = auth_db.authenticate(identifier="smokeadmin", password="StrongPass!2026")
    token = auth_db.create_session(authed)
    assert user.role == "admin"

    at_logged = AppTest.from_file(web_app_path, default_timeout=25)
    at_logged.session_state["auth_session_token"] = token
    at_logged.run()
    assert not at_logged.exception, f"Uncaught exception on Logged-In Admin render: {at_logged.exception}"
    for err_el in at_logged.error:
        assert "Error ID:" not in str(err_el.value), f"Error boundary tripped during smoke render: {err_el.value}"


# ---------------------------------------------------------------------------
# 6. Regression Test: Legacy Singleton & No-'key' system_settings Schemas
# ---------------------------------------------------------------------------

def test_06_legacy_and_unrecognized_system_settings_schemas(tmp_path: Path) -> None:
    # Case A: Real pre-Phase-11 production singleton schema (no 'key' column, missing allowed_signup_domains)
    db_legacy = tmp_path / "legacy_prod.sqlite3"
    conn = sqlite3.connect(str(db_legacy))
    conn.execute(
        """
        CREATE TABLE system_settings (
            id                  INTEGER PRIMARY KEY CHECK (id = 1),
            max_upload_mb       INTEGER NOT NULL DEFAULT 50,
            ocr_dpi             INTEGER NOT NULL DEFAULT 150,
            max_concurrent_jobs INTEGER NOT NULL DEFAULT 1,
            chunk_workers       INTEGER NOT NULL DEFAULT 2,
            allow_registration  INTEGER NOT NULL DEFAULT 1,
            allow_online_ai     INTEGER NOT NULL DEFAULT 1,
            retention_days      INTEGER NOT NULL DEFAULT 30,
            updated_by          TEXT,
            updated_at          TEXT
        );
        """
    )
    conn.execute(
        "INSERT INTO system_settings (id, max_upload_mb, ocr_dpi, max_concurrent_jobs, chunk_workers, "
        "allow_registration, allow_online_ai, retention_days, updated_by, updated_at) "
        "VALUES (1, 120, 200, 1, 2, 0, 1, 14, 'admin-1', '2026-01-01T00:00:00Z');"
    )
    conn.commit()
    conn.close()

    healer_a = SelfHealingManager(base_dir=tmp_path / "root_a", db_path=db_legacy)
    rep_a = healer_a.run_startup_heal(probe_services=False, allow_auto_install=False)
    assert rep_a["sqlite"]["integrity"] == "ok"
    assert rep_a["sqlite"]["warnings"] == []
    assert "added_column:allowed_signup_domains" in rep_a["sqlite"]["settings_backfilled"]

    # Confirm existing production values were NOT altered or dropped
    conn = sqlite3.connect(str(db_legacy))
    row = conn.execute("SELECT max_upload_mb, allow_registration, allowed_signup_domains FROM system_settings WHERE id=1;").fetchone()
    conn.close()
    assert row == (120, 0, "")

    # Case B: Real AuthDatabase pre-existing on disk (exact production boot sequence)
    db_real = tmp_path / "real_auth.sqlite3"
    AuthDatabase(db_real)
    healer_b = SelfHealingManager(base_dir=tmp_path / "root_b", db_path=db_real)
    rep_b = healer_b.run_startup_heal(probe_services=False, allow_auto_install=False)
    assert rep_b["sqlite"]["integrity"] == "ok"
    assert rep_b["sqlite"]["warnings"] == []

    # Case C: Unrecognized schema with NO 'key' column and NO 'id' column
    db_unknown = tmp_path / "unknown_schema.sqlite3"
    conn = sqlite3.connect(str(db_unknown))
    conn.execute("CREATE TABLE system_settings (custom_flag TEXT, note TEXT);")
    conn.execute("INSERT INTO system_settings (custom_flag, note) VALUES ('keep_me', 'do_not_drop');")
    conn.commit()
    conn.close()

    healer_c = SelfHealingManager(base_dir=tmp_path / "root_c", db_path=db_unknown)
    rep_c = healer_c.run_startup_heal(probe_services=False, allow_auto_install=False)
    assert rep_c["sqlite"]["integrity"] == "ok"
    assert any("unrecognized schema" in w.lower() for w in rep_c["sqlite"]["warnings"])

    conn = sqlite3.connect(str(db_unknown))
    preserved = conn.execute("SELECT custom_flag, note FROM system_settings;").fetchall()
    conn.close()
    assert preserved == [("keep_me", "do_not_drop")]

    # Case D: Existing SQLite DB where system_settings table is missing -> creates canonical schema
    db_missing = tmp_path / "missing_table.sqlite3"
    conn = sqlite3.connect(str(db_missing))
    conn.execute("CREATE TABLE dummy (x INTEGER);")
    conn.commit()
    conn.close()

    healer_d = SelfHealingManager(base_dir=tmp_path / "root_d", db_path=db_missing)
    rep_d = healer_d.run_startup_heal(probe_services=False, allow_auto_install=False)
    assert rep_d["sqlite"]["integrity"] == "ok"
    assert "created_canonical_system_settings" in rep_d["sqlite"]["settings_backfilled"]
    conn = sqlite3.connect(str(db_missing))
    canonical_row = conn.execute("SELECT id, max_upload_mb, ocr_dpi FROM system_settings WHERE id=1;").fetchone()
    conn.close()
    assert canonical_row == (1, 50, 150)


# ---------------------------------------------------------------------------
# 7. User-Controlled Targeted Self-Healing & Actions Taken Log
# ---------------------------------------------------------------------------

def test_07_targeted_self_heal_full_control_and_action_log(tmp_path: Path) -> None:
    from services.job_coordinator import JobCoordinator

    db_p = tmp_path / "auth.sqlite3"
    AuthDatabase(db_p)
    healer = SelfHealingManager(base_dir=tmp_path / "ws", storage_root=tmp_path / "storage", db_path=db_p)

    # 1. Selective execution: ONLY directories + RAG/TM -> actions_taken has exactly those 2 aspects
    rep_partial = healer.run_targeted_self_heal(
        db_path=db_p,
        check_directories=True,
        check_sqlite=False,
        check_configs=False,
        check_dependencies=False,
        probe_ollama=False,
        check_models_and_abi=False,
        check_rag_and_tm=True,
        check_job_locks=False,
        tenant_id="tenant_sh",
    )
    aspects = [a["aspect"] for a in rep_partial["actions_taken"]]
    assert aspects == ["Storage & Temp Files", "Offline RAG & TM Cache"]
    assert rep_partial["rag_tm"]["rag_ok"] is True
    assert rep_partial["rag_tm"]["tm_ok"] is True

    # 2. Stuck JobCoordinator lock reset
    coord = JobCoordinator()
    coord.try_acquire_job_slot(
        tenant_id="tenant_sh",
        user_id="user_sh",
        job_id="stuck_job_1",
        original_filename="stuck.pdf",
    )
    assert coord.get_server_admission_status("tenant_sh")["can_submit"] is False

    rep_unlock = healer.run_targeted_self_heal(
        db_path=db_p,
        check_directories=False,
        check_sqlite=True,
        check_configs=False,
        check_dependencies=False,
        probe_ollama=False,
        check_models_and_abi=False,
        check_rag_and_tm=False,
        check_job_locks=True,
        reset_stuck_job_locks=True,
        job_coordinator=coord,
        tenant_id="tenant_sh",
    )
    assert rep_unlock["job_locks"]["cleared"] == 1
    assert coord.get_server_admission_status("tenant_sh")["can_submit"] is True
    assert any(a["aspect"] == "Job Admission Locks" and a["status"] == "repaired" for a in rep_unlock["actions_taken"])
