"""
tests/test_phase15_admin_bootstrap.py
-------------------------------------
Phase 15 automated verification for:
1. Env-var admin bootstrap (`seed_initial_admin_from_env`) — idempotent, verified, zero password logging.
2. RBAC Admin user provisioning (`create_user_by_admin`) — admin succeeds for member/admin with isolated
   tenants & audit logs; member is blocked with AuthError.
3. CLI helper (`scripts/create_admin.py`) with mocked getpass.
4. Headless Streamlit `AppTest` smoke test:
   - Brand-new empty DB -> shows "Initial Administrator Setup" with zero exceptions.
   - Once an admin exists -> shows normal "Sign In" landing page (setup permanently gone).
"""

from __future__ import annotations

import getpass
import sys
from pathlib import Path

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.create_admin import main as create_admin_cli_main
from services.auth_db import AuthDatabase, AuthError


def test_01_env_var_admin_seed_idempotent_and_safe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "env_seed.sqlite3"
    db = AuthDatabase(db_path)

    assert db.has_any_users() is False
    assert db.has_any_admin() is False

    # Without env vars, seeding is a no-op
    monkeypatch.delenv("LOCALAI_ADMIN_USERNAME", raising=False)
    monkeypatch.delenv("LOCALAI_ADMIN_EMAIL", raising=False)
    monkeypatch.delenv("LOCALAI_ADMIN_PASSWORD", raising=False)
    assert db.seed_initial_admin_from_env() is None
    assert db.has_any_users() is False

    # With env vars, creates verified admin once
    secret_pw = "EnvSeed!Strong2026"
    monkeypatch.setenv("LOCALAI_ADMIN_USERNAME", "bootadmin")
    monkeypatch.setenv("LOCALAI_ADMIN_EMAIL", "bootadmin@example.com")
    monkeypatch.setenv("LOCALAI_ADMIN_PASSWORD", secret_pw)
    monkeypatch.setenv("LOCALAI_ADMIN_FULL_NAME", "Boot Administrator")

    seeded = db.seed_initial_admin_from_env()
    assert seeded is not None
    assert seeded.username == "bootadmin"
    assert seeded.role == "admin"
    assert db.has_any_users() is True
    assert db.has_any_admin() is True

    # Can authenticate immediately (email_verified=1, is_active=1)
    authed = db.authenticate(identifier="bootadmin", password=secret_pw)
    assert authed.user_id == seeded.user_id

    # Idempotent on restart — does not overwrite or create duplicate
    monkeypatch.setenv("LOCALAI_ADMIN_USERNAME", "otheradmin")
    monkeypatch.setenv("LOCALAI_ADMIN_EMAIL", "other@example.com")
    assert db.seed_initial_admin_from_env() is None

    # Audit log recorded without ever leaking password
    events = db.list_all_audit_events(authed, limit=20)
    seed_events = [e for e in events if e["event_type"] == "auth.admin_env_seed"]
    assert len(seed_events) == 1
    assert secret_pw not in str(seed_events)


def test_02_rbac_create_user_by_admin_and_member_blocked(tmp_path: Path) -> None:
    db = AuthDatabase(tmp_path / "rbac_create.sqlite3")
    admin = db.register_user(
        username="rootadmin",
        email="root@example.com",
        password="AdminPass!2026",
    )
    assert admin.role == "admin"

    # Admin creates a member user (pre-verified, isolated tenant)
    member = db.create_user_by_admin(
        admin,
        username="alice.member",
        email="alice@example.com",
        password="MemberPass!2026",
        full_name="Alice Member",
        role="member",
        force_verified=True,
    )
    assert member.role == "member"
    assert member.tenant_id != admin.tenant_id
    assert db.authenticate(identifier="alice.member", password="MemberPass!2026").user_id == member.user_id

    # Admin creates a second admin user
    admin2 = db.create_user_by_admin(
        admin,
        username="bob.admin",
        email="bob@example.com",
        password="Admin2Pass!2026",
        full_name="Bob Admin",
        role="admin",
        force_verified=True,
    )
    assert admin2.role == "admin"
    assert admin2.tenant_id not in (admin.tenant_id, member.tenant_id)

    # Invalid role rejected
    with pytest.raises(AuthError):
        db.create_user_by_admin(
            admin,
            username="badrole",
            email="bad@example.com",
            password="ValidPass!2026",
            role="superadmin",
        )

    # Member is strictly blocked by require_admin
    with pytest.raises(AuthError):
        db.create_user_by_admin(
            member,
            username="unauthorized",
            email="unauth@example.com",
            password="ValidPass!2026",
            role="member",
        )

    # Audit events logged for admin.create_user with zero plaintext passwords
    events = db.list_all_audit_events(admin, limit=30)
    create_events = [e for e in events if e["event_type"] == "admin.create_user"]
    assert len(create_events) == 2
    assert "MemberPass!2026" not in str(create_events)
    assert "Admin2Pass!2026" not in str(create_events)


def test_03_cli_create_admin_script(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "cli_admin.sqlite3"
    monkeypatch.setattr(getpass, "getpass", lambda _prompt="": "CliStrong!2026")

    rc1 = create_admin_cli_main(
        ["--username", "cliadmin1", "--email", "cli1@example.com", "--db-path", str(db_path)]
    )
    assert rc1 == 0

    rc2 = create_admin_cli_main(
        ["--username", "cliadmin2", "--email", "cli2@example.com", "--db-path", str(db_path)]
    )
    assert rc2 == 0

    db = AuthDatabase(db_path)
    u1 = db.authenticate(identifier="cliadmin1", password="CliStrong!2026")
    u2 = db.authenticate(identifier="cliadmin2", password="CliStrong!2026")
    assert u1.role == "admin" and u2.role == "admin"


def test_04_streamlit_first_run_setup_then_signin_smoke(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from streamlit.testing.v1 import AppTest

    db_path = tmp_path / "firstrun_auth.sqlite3"
    storage_root = tmp_path / "firstrun_storage"
    monkeypatch.setenv("LOCALAI_AUTH_DB_PATH", str(db_path))
    monkeypatch.setenv("LOCALAI_STORAGE_ROOT", str(storage_root))
    monkeypatch.setenv("LOCALAI_AUTO_INSTALL_DEPS", "0")
    monkeypatch.delenv("LOCALAI_ADMIN_USERNAME", raising=False)
    monkeypatch.delenv("LOCALAI_ADMIN_EMAIL", raising=False)
    monkeypatch.delenv("LOCALAI_ADMIN_PASSWORD", raising=False)

    web_app_path = str(Path(_REPO_ROOT, "web_app.py"))

    # 1. Empty DB -> displays Initial Administrator Setup view with zero exceptions
    at_empty = AppTest.from_file(web_app_path, default_timeout=20)
    at_empty.run()
    assert not at_empty.exception, f"Uncaught exception on First-Run Setup: {at_empty.exception}"
    titles_empty = [str(t.value) for t in at_empty.title]
    assert any("Initial Administrator Setup" in t for t in titles_empty), f"Unexpected titles: {titles_empty}"

    # 2. Once an admin exists -> displays normal Sign In view (setup permanently gone)
    db = AuthDatabase(db_path)
    db.register_user(
        username="firstadmin",
        email="firstadmin@example.com",
        password="Setup-Owner!2026",
    )

    at_signin = AppTest.from_file(web_app_path, default_timeout=20)
    at_signin.run()
    assert not at_signin.exception, f"Uncaught exception on Sign In view: {at_signin.exception}"
    titles_signin = [str(t.value) for t in at_signin.title]
    assert any("Sign In" in t for t in titles_signin), f"Unexpected titles: {titles_signin}"
    assert not any("Initial Administrator Setup" in t for t in titles_signin)
