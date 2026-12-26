"""
Admin user management and role-based module access:
input rules, server-side authorisation, self / last-admin protection, sessions of
deactivated or demoted users, roles and their modules, job gating, and the screens.
"""

from __future__ import annotations

import os
import sqlite3
import sys
import threading
import time
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pytest
from streamlit.testing.v1 import AppTest

from services.access_control import MODULE_KEYS, ValidationError, md_escape, validate_email
from services.auth_db import (
    AuthDatabase,
    AuthError,
    LastAdminProtectionError,
    ModuleAccessError,
    SelfProtectionError,
    cli_operator_actor,
)
from services.background_job_runner import BackgroundJobRunner

PW = "Str0ng-Secret-77"


@pytest.fixture()
def db(tmp_path: Path) -> AuthDatabase:
    return AuthDatabase(tmp_path / "auth.db")


@pytest.fixture()
def admin(db: AuthDatabase):
    return db.register_user(username="root_admin", email="root@example.com", password=PW)


def _user(db, admin, name, role="member", **kw):
    return db.create_user_by_admin(admin, username=name, email=f"{name}@example.com", password=PW, role=role, **kw)


def _row(db, admin, user_id):
    return next(u for u in db.list_all_users(admin) if u["id"] == user_id)


def _events(db, admin, event_type):
    return [e for e in db.list_all_audit_events(admin, limit=500) if e["event_type"] == event_type]


# ---------------------------------------------------------------- input rules


@pytest.mark.parametrize(
    "field, value",
    [
        ("username", "ab"),
        ("username", "..."),
        ("username", "has space"),
        ("email", "no-at-sign.example.com"),
        ("email", "a@nodot"),
        ("email", "a..b@example.com"),
        ("email", "a@-example.com"),
        ("email", "a<b>@example.com"),
        ("full_name", "![x](http://example.com/a.png)"),
        ("full_name", "<b>bold</b>"),
        ("full_name", "x" * 121),
        ("full_name", "abc\u202edef"),
        ("password", "short1A"),
        ("password", "alllowercase1"),
        ("password", "NoDigitsHere"),
        ("password", "Password123"),
        ("password", "Newperson2026!"),
        ("role", "superuser"),
    ],
)
def test_create_user_rejects_bad_input(db, admin, field, value):
    values = {"username": "newperson", "email": "newperson@example.com", "password": PW, "full_name": "New Person"}
    values["role"] = "member"
    values[field] = value
    with pytest.raises(AuthError):
        db.create_user_by_admin(admin, **values)
    assert len(db.list_all_users(admin)) == 1


def test_names_in_indian_scripts_and_plus_addresses_are_accepted(db, admin):
    created = db.create_user_by_admin(
        admin, username="asha.k", email="Asha+work@Example.co.in", password=PW, full_name="  आशा   (QA) क्\u200dष "
    )
    assert created.email == "asha+work@example.co.in"
    assert created.full_name == "आशा (QA) क्\u200dष"
    with pytest.raises(ValidationError):
        validate_email("x@@example.com")


def test_duplicates_are_refused_whatever_the_case(db, admin):
    _user(db, admin, "jane")
    with pytest.raises(AuthError, match="username"):
        db.create_user_by_admin(admin, username="JANE", email="other@example.com", password=PW)
    with pytest.raises(AuthError, match="email"):
        db.create_user_by_admin(admin, username="jane2", email="JANE@example.com", password=PW)


def test_markdown_in_stored_names_is_shown_as_text():
    assert md_escape("![x](u)") == "\\!\\[x\\]\\(u\\)"


# ---------------------------------------------------------------- authorisation


def test_every_admin_action_checks_the_database_not_the_passed_object(db, admin):
    second = _user(db, admin, "second", role="admin")
    member = _user(db, admin, "jane")
    db.set_user_role(admin, second.user_id, "member")  # `second` still says role="admin"

    calls = [
        lambda: db.create_user_by_admin(second, username="x_user", email="x@example.com", password=PW),
        lambda: db.list_all_users(second),
        lambda: db.list_roles(second),
        lambda: db.set_user_role(second, member.user_id, "admin"),
        lambda: db.set_user_active(second, member.user_id, False),
        lambda: db.unlock_user(second, member.user_id),
        lambda: db.create_role(second, "proofer", ["word"]),
        lambda: db.set_role_modules(second, "member", ["word"]),
        lambda: db.delete_role(second, "proofer"),
        lambda: db.set_module_enabled(second, "nyayaflow_ai", False),
        lambda: db.set_tenant_module_override(second, member.tenant_id, "nyayaflow_ai", False),
        lambda: db.update_system_settings(second, {"max_upload_mb": 10}),
        lambda: db.list_all_audit_events(second),
        lambda: db.clear_audit_events(second),
    ]
    for call in calls:
        with pytest.raises(AuthError):
            call()
    assert len(_events(db, admin, "governance.denied")) == len(calls)
    assert db.modules_for_role("member") == MODULE_KEYS


def test_nobody_can_demote_or_deactivate_themself_or_the_last_admin(db, admin):
    with pytest.raises(LastAdminProtectionError):
        db.set_user_role(admin, admin.user_id, "member")
    with pytest.raises(LastAdminProtectionError):
        db.set_user_active(admin, admin.user_id, False)

    second = _user(db, admin, "second", role="admin")
    with pytest.raises(SelfProtectionError):
        db.set_user_role(admin, admin.user_id, "member")
    with pytest.raises(SelfProtectionError):
        db.set_user_active(admin, admin.user_id, False)

    db.set_user_active(admin, second.user_id, False)
    assert _row(db, admin, admin.user_id)["is_active"]


def test_an_unverified_admin_does_not_count_as_a_remaining_admin(db, admin):
    _user(db, admin, "unverified", role="admin", force_verified=False)
    with pytest.raises(LastAdminProtectionError):
        db.set_user_active(cli_operator_actor(), admin.user_id, False)


def test_two_admins_demoting_each_other_at_once_leave_one_admin(db, admin):
    second = _user(db, admin, "second", role="admin")
    barrier, errors = threading.Barrier(2), []

    def demote(actor, target):
        barrier.wait()
        try:
            db.set_user_role(actor, target, "member")
        except AuthError as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=demote, args=(admin, second.user_id)),
        threading.Thread(target=demote, args=(second, admin.user_id)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(errors) == 1
    with sqlite3.connect(db.db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM users WHERE role = 'admin' AND is_active = 1").fetchone()[0] == 1


def test_tenant_override_needs_a_real_workspace(db, admin):
    with pytest.raises(AuthError, match="Tenant"):
        db.set_tenant_module_override(admin, "ten_does_not_exist", "nyayaflow_ai", True)


# ---------------------------------------------------------------- sessions


def test_deactivation_ends_sessions_and_an_old_email_code_cannot_undo_it(db, admin):
    class _Mail:
        code = ""

        def send_verification_code(self, *, to_email, full_name, code, expires_minutes):
            self.code = code

    mail = _Mail()
    pending = db.register_pending_user(
        full_name="P", username="pending", email="pending@example.com", password=PW, email_sender=mail
    )
    db.set_user_active(admin, pending.user_id, False)
    with pytest.raises(AuthError):
        db.verify_email_code(email="pending@example.com", code=mail.code)
    assert not _row(db, admin, pending.user_id)["is_active"]
    with pytest.raises(AuthError, match="deactivated"):
        db.resend_verification_code(email="pending@example.com", email_sender=mail, cooldown_seconds=0)
    with pytest.raises(AuthError, match="deactivated"):
        db.authenticate(identifier="pending", password=PW)

    member = _user(db, admin, "jane")
    token = db.create_session(member)
    db.set_user_active(admin, member.user_id, False)
    assert db.verify_session(token) is None
    db.set_user_active(admin, member.user_id, True)
    assert db.verify_session(token) is None  # the old session stays ended
    assert db.authenticate(identifier="jane", password=PW)


def test_demoting_an_admin_signs_them_out_other_role_changes_do_not(db, admin):
    second = _user(db, admin, "second", role="admin")
    member = _user(db, admin, "jane")
    admin_token, member_token = db.create_session(second), db.create_session(member)
    db.set_user_role(admin, second.user_id, "member")
    db.set_user_role(admin, member.user_id, "clerk")
    assert db.verify_session(admin_token) is None
    assert db.verify_session(member_token).role == "clerk"


def test_accounts_deactivated_before_the_upgrade_stay_deactivated(tmp_path, admin, db):
    member = _user(db, admin, "jane")
    with sqlite3.connect(db.db_path) as conn:
        conn.execute("UPDATE users SET is_active = 0 WHERE id = ?", (member.user_id,))
        conn.execute("ALTER TABLE users DROP COLUMN deactivated_at")
        conn.execute("DROP TABLE roles")
    upgraded = AuthDatabase(db.db_path)
    assert _row(upgraded, admin, member.user_id)["deactivated_at"]
    assert _row(upgraded, admin, admin.user_id)["deactivated_at"] is None


# ---------------------------------------------------------------- roles and modules


def test_existing_roles_keep_every_module_and_unknown_roles_get_none(db):
    assert db.modules_for_role("admin") == MODULE_KEYS
    assert db.modules_for_role("member") == MODULE_KEYS
    assert db.modules_for_role("clerk") == MODULE_KEYS
    assert db.modules_for_role("nobody") == ()


def test_custom_role_lifecycle_and_audit(db, admin):
    db.create_role(admin, "Proofreader", ["books", "word"])
    person = _user(db, admin, "jane", role="proofreader")
    assert db.modules_for_user(person.tenant_id, person.user_id) == ("word", "books")
    db.require_module_access(person.tenant_id, person.user_id, "word")
    with pytest.raises(ModuleAccessError):
        db.require_module_access(person.tenant_id, person.user_id, "translate")
    with pytest.raises(ModuleAccessError):
        db.require_job_access(person.tenant_id, person.user_id, "translator")
    db.require_job_access(person.tenant_id, person.user_id, "studio_proofread")

    with pytest.raises(AuthError, match="already exists"):
        db.create_role(admin, "proofreader", ["word"])
    with pytest.raises(AuthError, match="another role first"):
        db.delete_role(admin, "proofreader")
    db.set_role_modules(admin, "proofreader", ["history"])
    assert db.modules_for_user(person.tenant_id, person.user_id) == ("history",)
    db.set_user_role(admin, person.user_id, "member")
    db.delete_role(admin, "proofreader")
    assert "proofreader" not in db.list_role_names()

    for event in ("role_created", "role_modules_changed", "role_deleted", "user_role_changed"):
        assert _events(db, admin, f"governance.{event}")
    assert '"module_key": "translate"' in _events(db, admin, "access.module_denied")[-1]["details_json"]


@pytest.mark.parametrize(
    "name, modules",
    [("admin", ["word"]), ("member", ["word"]), ("client", ["word"]), ("x", ["word"]), ("ok_role", []), ("ok_role", ["gov"])],
)
def test_bad_roles_are_refused(db, admin, name, modules):
    with pytest.raises(AuthError):
        db.create_role(admin, name, modules)


def test_admin_modules_and_builtin_roles_are_fixed(db, admin):
    with pytest.raises(AuthError):
        db.set_role_modules(admin, "admin", ["word"])
    with pytest.raises(AuthError):
        db.delete_role(admin, "clerk")


# ---------------------------------------------------------------- jobs


def _wait_for(predicate, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def test_job_runner_refuses_to_start_or_resume_without_the_module(db, admin):
    db.create_role(admin, "reader", ["books"])
    member = _user(db, admin, "jane")
    runner = BackgroundJobRunner()
    runner.set_access_check(db.require_job_access)
    release = threading.Event()

    def work(**_kwargs):
        release.wait(10)
        return {}

    def start(job_id):
        return runner.start_job(
            tenant_id=member.tenant_id, user_id=member.user_id, job_id=job_id, runner_fn=work
        )

    start("job_allowed")
    assert runner.pause_job(member.tenant_id, "job_allowed", user_id=member.user_id)
    db.set_user_role(admin, member.user_id, "reader")
    assert not runner.resume_job(member.tenant_id, "job_allowed", user_id=member.user_id)
    with pytest.raises(ModuleAccessError):
        start("job_refused")
    assert runner.get_job(member.tenant_id, "job_refused") is None

    db.set_user_active(admin, member.user_id, False)
    assert runner.cancel_jobs_of_user(member.tenant_id, member.user_id) == 1
    assert runner.get_job(member.tenant_id, "job_allowed")["is_cancelled"]
    release.set()
    assert _wait_for(lambda: not runner.has_live_worker(member.tenant_id, "job_allowed"))


# ---------------------------------------------------------------- screens


def _users_screen(db_path: str, actor_id: str):
    from pathlib import Path

    from services.admin_users_ui import render_user_management
    from services.auth_db import AuthDatabase

    database = AuthDatabase(Path(db_path))
    with database._connect() as conn:
        row = conn.execute("SELECT tenant_id FROM users WHERE id = ?", (actor_id,)).fetchone()
    actor = database.get_active_user(row["tenant_id"], actor_id)
    render_user_management(current_user=actor, auth_db=database)


def _screen(db, admin):
    return AppTest.from_function(_users_screen, args=(str(db.db_path), admin.user_id), default_timeout=60).run()


def test_screen_locks_own_account_and_confirms_before_deactivating(db, admin):
    member = _user(db, admin, "jane")
    app = _screen(db, admin)
    assert not app.exception
    assert app.button(key=f"gov_deactivate_{admin.user_id}").disabled
    assert app.selectbox(key=f"gov_rolesel_{admin.user_id}_admin").disabled

    app.button(key=f"gov_deactivate_{member.user_id}").click().run()
    assert _row(db, admin, member.user_id)["is_active"], "nothing changes before Confirm"
    app.button(key=f"gov_cancel_user_{member.user_id}").click().run()
    assert _row(db, admin, member.user_id)["is_active"]

    app.button(key=f"gov_deactivate_{member.user_id}").click().run()
    app.button(key=f"gov_confirm_user_{member.user_id}").click().run()
    assert not _row(db, admin, member.user_id)["is_active"]


def test_screen_confirms_the_action_shown_even_if_another_admin_got_there_first(db, admin):
    member = _user(db, admin, "jane")
    app = _screen(db, admin)
    app.button(key=f"gov_deactivate_{member.user_id}").click().run()
    db.set_user_active(admin, member.user_id, False)
    app.button(key=f"gov_confirm_user_{member.user_id}").click().run()
    assert not _row(db, admin, member.user_id)["is_active"]


def test_screen_creates_a_role_and_a_user_with_it(db, admin):
    app = _screen(db, admin)
    app.text_input[0].set_value("proofreader")
    next(m for m in app.multiselect if m.label == "Modules this role can use").set_value(["word", "books"])
    next(b for b in app.button if b.label == "➕ Create Role").click().run()
    assert db.modules_for_role("proofreader") == ("word", "books")

    def box(label):
        return next(t for t in app.text_input if t.label == label)

    box("Username").set_value("jane")
    box("Email").set_value("jane@example.com")
    box("Password (required unless auto-generating)").set_value(PW)
    box("Confirm password").set_value(PW + "x")
    next(s for s in app.selectbox if s.label == "Role").set_value("proofreader")
    next(b for b in app.button if b.label == "➕ Create User Account").click().run()
    assert any("do not match" in e.value for e in app.error)
    assert box("Username").value == "jane", "a refused form keeps what was typed"

    box("Confirm password").set_value(PW)
    next(b for b in app.button if b.label == "➕ Create User Account").click().run()
    assert not app.exception
    assert db.authenticate(identifier="jane", password=PW).role == "proofreader"
    assert box("Username").value == ""


def test_screen_needs_the_tick_to_create_an_admin(db, admin):
    app = _screen(db, admin)
    for label, value in [
        ("Username", "boss"),
        ("Email", "boss@example.com"),
        ("Password (required unless auto-generating)", PW),
        ("Confirm password", PW),
    ]:
        next(t for t in app.text_input if t.label == label).set_value(value)
    next(s for s in app.selectbox if s.label == "Role").set_value("admin")
    next(b for b in app.button if b.label == "➕ Create User Account").click().run()
    assert app.error and len(db.list_all_users(admin)) == 1


def test_whole_app_shows_only_the_modules_of_the_role(db, admin, tmp_path, monkeypatch):
    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    monkeypatch.setenv("LOCALAI_AUTH_DB_PATH", str(db.db_path))
    monkeypatch.setenv("LOCALAI_STORAGE_ROOT", str(tmp_path / "storage"))
    db.create_role(admin, "reader", ["books", "history"])
    reader = _user(db, admin, "reader_one", role="reader")

    app = AppTest.from_file(os.path.join(_REPO_ROOT, "web_app.py"), default_timeout=180)
    app.session_state["auth_session_token"] = db.create_session(reader)
    app.session_state["active_main_tab"] = "gov"  # a forged or stale tab
    app.run()
    assert not app.exception
    nav = app.radio(key="active_main_tab")
    assert nav.options == ["📚 Book Library", "🕘 My History"]
    assert nav.value == "books"

    # The library's "go to Translate" button explains itself instead of doing nothing.
    app.button(key="books_empty_go_translate").click().run()
    assert any("not available for your account" in w.value for w in app.warning)

    from services.background_job_runner import get_default_background_job_runner

    get_default_background_job_runner().set_access_check(None)
