"""
tests/test_auto_reconnect.py
----------------------------
100% offline deterministic tests for Automatic Browser Reconnect Watchdog and
Seamless Post-Restart Session Recovery.
"""

from __future__ import annotations

import ast
from pathlib import Path

from services.auth_db import AuthDatabase
from services.reconnect_manager import (
    SESSION_COOKIE_NAME,
    build_reconnect_watchdog_html,
    build_session_cookie_sync_html,
    extract_resumable_session_token,
    is_valid_cookie_token_shape,
)


def test_reconnect_watchdog_html_contains_singleton_health_poll_and_reload():
    html = build_reconnect_watchdog_html(
        health_path="/_stcore/health",
        poll_interval_ms=4000,
        timeout_ms=2500,
        offline_threshold=2,
    )
    assert "__localaiReconnectWatchdog" in html
    assert "/_stcore/health" in html
    assert "AbortController" in html
    assert "P.location.reload()" in html
    assert "localai-reconnect-banner" in html
    assert "Reconnect Now" in html


def test_session_cookie_sync_html_set_clear_and_injection_guard():
    set_html = build_session_cookie_sync_html(action="set", token="abcDEF123456_token-value", max_age_sec=3600)
    assert f"{SESSION_COOKIE_NAME}=" in set_html
    assert "SameSite=Strict" in set_html
    assert "Path=/" in set_html
    assert "Max-Age=3600" in set_html

    clear_html = build_session_cookie_sync_html(action="clear")
    assert "Max-Age=0" in clear_html
    assert "SameSite=Strict" in clear_html

    # Malformed / script-injection token must fall back to clearing the cookie safely
    bad_html = build_session_cookie_sync_html(action="set", token="bad';alert(1);//")
    assert "alert(1)" not in bad_html
    assert "Max-Age=0" in bad_html
    assert is_valid_cookie_token_shape("bad';alert(1);//") is False


def test_extract_resumable_session_token_priority_and_validation():
    # 1. Active session_state wins over cookie
    tok, from_ck = extract_resumable_session_token(
        {"auth_session_token": "mem_token_12345"},
        {SESSION_COOKIE_NAME: "cookie_token_99999"},
    )
    assert tok == "mem_token_12345"
    assert from_ck is False

    # 2. Empty session_state (post-restart) restores valid cookie
    tok2, from_ck2 = extract_resumable_session_token(
        {},
        {SESSION_COOKIE_NAME: "cookie_token_99999"},
    )
    assert tok2 == "cookie_token_99999"
    assert from_ck2 is True

    # 3. Malformed cookie is ignored
    tok3, from_ck3 = extract_resumable_session_token(
        {},
        {SESSION_COOKIE_NAME: "<script>bad</script>"},
    )
    assert tok3 == ""
    assert from_ck3 is False


def test_post_restart_session_recovery_end_to_end_with_auth_db(tmp_path: Path):
    db_path = tmp_path / "restart_test.db"

    # Server Process #1: user registers, logs in, receives session token stored in cookie
    db1 = AuthDatabase(db_path=db_path)
    user = db1.register_user(
        username="reconn_user",
        email="reconn@example.com",
        password="StrongPassword!123",
        full_name="Reconnect Tester",
    )
    raw_token = db1.create_session(user)

    # Simulate server restart: fresh AuthDatabase instance + empty st.session_state + browser cookie
    db2 = AuthDatabase(db_path=db_path)
    restored_tok, from_ck = extract_resumable_session_token(
        {}, {SESSION_COOKIE_NAME: raw_token}
    )
    assert from_ck is True
    verified_user = db2.verify_session(restored_tok)
    assert verified_user is not None
    assert verified_user.username == "reconn_user"
    assert verified_user.tenant_id == user.tenant_id

    # After explicit Sign Out (revoke_session), cookie token is immediately rejected
    db2.revoke_session(restored_tok)
    assert db2.verify_session(restored_tok) is None


def test_reconnect_manager_is_headless_pure_python():
    src_path = Path(__file__).resolve().parents[1] / "services" / "reconnect_manager.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("PySide6", "ui."))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith(("PySide6", "ui."))
        elif isinstance(node, ast.keyword) and node.arg == "shell":
            assert isinstance(node.value, ast.Constant) and node.value.value is False
