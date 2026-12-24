"""
Phase 11 Tests (100% Offline — Mocked Email & Mocked Google OIDC):
1. Headless imports with PySide6 blocked and zero `ui/` imports.
2. `register_pending_user` creates inactive/unverified member, emails 6-digit OTP via
   `InMemoryEmailSender`, and stores ONLY SHA-256 hash (no plaintext OTP in SQLite).
3. Unverified user cannot log in (`EmailNotVerifiedError`) and cannot receive a session token.
4. Wrong OTP increments attempts; 5 wrong attempts invalidate the code; expired codes and
   replayed single-use codes are rejected.
5. `resend_verification_code` enforces 60-second cooldown and invalidates prior code.
6. Valid OTP activates the account (`email_verified=1`, `is_active=1`) so password login succeeds.
7. Domain allowlist (`LOCALAI_ALLOWED_SIGNUP_DOMAINS`) blocks non-matching domains on both
   local registration and Google Sign-In.
8. Google Sign-In (`handle_oauth_callback` with mocked exchanger/verifier):
   - Rejects invalid, expired, or replayed `state` (CSRF protection).
   - Rejects `email_verified=False` or wrong `aud`.
   - Auto-provisions verified `member` on first login and reuses on subsequent login.
   - Blocks admin-deactivated users (`is_active=0`).
9. `allow_self_registration=False` blocks `register_pending_user`.
"""

from __future__ import annotations

import sqlite3
import re
import subprocess
import sys
import time
import urllib.parse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pytest

from services.auth_db import AuthDatabase, AuthError, EmailNotVerifiedError, OTP_MAX_ATTEMPTS
from services.email_service import InMemoryEmailSender
from services.google_auth import (
    build_authorization_url,
    handle_oauth_callback,
    is_google_oauth_configured,
)


def test_phase11_headless_imports_zero_pyside6_and_ui() -> None:
    """Verify auth_db, email_service, google_auth, and web_app import cleanly with PySide6 blocked."""
    project_root = Path(__file__).resolve().parents[1]
    script = (
        "import sys\n"
        "class _BlockPySide6:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'PySide6' or fullname.startswith('PySide6.'):\n"
        "            raise ImportError('PySide6 blocked in headless test')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockPySide6())\n"
        "import services.auth_db\n"
        "import services.email_service\n"
        "import services.google_auth\n"
        "import web_app\n"
        "bad = [m for m in sys.modules if m == 'PySide6' or m.startswith('PySide6.') or m == 'ui' or m.startswith('ui.')]\n"
        "assert not bad, f'Forbidden UI modules loaded: {bad}'\n"
        "print('HEADLESS_PHASE11_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert "HEADLESS_PHASE11_OK" in proc.stdout


def test_email_otp_registration_verify_lockout_expiry_single_use_and_cooldown(tmp_path: Path) -> None:
    """Tests the full OTP registration, verification, lockout, expiry, single-use, and resend cooldown lifecycle."""
    db_path = tmp_path / "auth.db"
    auth_db = AuthDatabase(db_path)
    sender = InMemoryEmailSender()

    # 1. Register pending user -> inactive & unverified; 6-digit OTP emailed; plaintext NOT in SQLite
    pending_user = auth_db.register_pending_user(
        full_name="Jane Reader",
        username="jane_reader",
        email="jane@example.com",
        password="StrongPassword123!",
        email_sender=sender,
    )
    assert pending_user.role == "member"
    assert len(sender.sent) == 1
    otp_code = str(sender.sent[0]["code"])
    assert len(otp_code) == 6 and otp_code.isdigit()

    # Plaintext OTP must NEVER appear in SQLite
    # (timestamps and hex ids are removed first: their digits can equal a random 6-digit code by chance)
    stored = b"".join(p.read_bytes() for p in tmp_path.glob("auth.db*"))
    stored = re.sub(rb"\d{4}-\d\d-\d\dT[\d:.]+|[0-9a-f]{12,}", b"", stored)
    assert otp_code.encode("utf-8") not in stored

    # 2. Unverified user cannot log in (`EmailNotVerifiedError`) and cannot create a session
    with pytest.raises(EmailNotVerifiedError):
        auth_db.authenticate(identifier="jane@example.com", password="StrongPassword123!")
    with pytest.raises(AuthError):
        auth_db.create_session(pending_user)

    # 3. Resend cooldown (60s) blocks immediate resend
    with pytest.raises(AuthError, match="wait"):
        auth_db.resend_verification_code(email="jane@example.com", email_sender=sender, cooldown_seconds=60)

    # 4. 5 wrong OTP attempts invalidate the code
    wrong_code = "000000" if otp_code != "000000" else "999999"
    for _ in range(OTP_MAX_ATTEMPTS):
        with pytest.raises(AuthError):
            auth_db.verify_email_code(email="jane@example.com", code=wrong_code)
    # Even the real original code is now invalidated!
    with pytest.raises(AuthError):
        auth_db.verify_email_code(email="jane@example.com", code=otp_code)

    # 5. Resend with cooldown=0 issues fresh code and invalidates old ones
    auth_db.resend_verification_code(email="jane@example.com", email_sender=sender, cooldown_seconds=0)
    assert len(sender.sent) == 2
    fresh_code = str(sender.sent[1]["code"])

    # 6. Expired code check: backdate expires_at in SQLite and confirm rejection
    past_iso = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("UPDATE email_verifications SET expires_at = ? WHERE used_at IS NULL", (past_iso,))
    with pytest.raises(AuthError, match="expired"):
        auth_db.verify_email_code(email="jane@example.com", code=fresh_code)

    # 7. Resend again, verify valid code -> activates user -> password login succeeds -> replay rejected
    auth_db.resend_verification_code(email="jane@example.com", email_sender=sender, cooldown_seconds=0)
    final_code = str(sender.sent[2]["code"])
    verified = auth_db.verify_email_code(email="jane@example.com", code=final_code)
    assert verified.user_id == pending_user.user_id

    # Single-use: replaying the same code fails
    with pytest.raises(AuthError):
        auth_db.verify_email_code(email="jane@example.com", code=final_code)

    # Now password login and session creation succeed
    logged_in = auth_db.authenticate(identifier="jane@example.com", password="StrongPassword123!")
    assert logged_in.user_id == pending_user.user_id
    token = auth_db.create_session(logged_in)
    assert auth_db.verify_session(token) is not None


def test_domain_allowlist_and_disabled_registration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies LOCALAI_ALLOWED_SIGNUP_DOMAINS and allow_self_registration=False enforcement."""
    auth_db = AuthDatabase(tmp_path / "auth.db")
    admin = auth_db.register_user(
        username="admin_p11",
        email="admin@company.com",
        password="AdminPassword123!",
        full_name="Admin",
    )
    sender = InMemoryEmailSender()

    # 1. Env domain allowlist blocks non-matching domain
    monkeypatch.setenv("LOCALAI_ALLOWED_SIGNUP_DOMAINS", "company.com,partner.org")
    with pytest.raises(AuthError, match="domain is not allowed"):
        auth_db.register_pending_user(
            full_name="Outsider",
            username="outsider",
            email="outsider@gmail.com",
            password="StrongPassword123!",
            email_sender=sender,
        )

    # Matching domain succeeds
    ok_user = auth_db.register_pending_user(
        full_name="Partner",
        username="partner_user",
        email="alice@partner.org",
        password="StrongPassword123!",
        email_sender=sender,
    )
    assert ok_user.email == "alice@partner.org"

    # 2. Disabling self-registration blocks register_pending_user
    auth_db.update_system_settings(admin, {"allow_self_registration": False})
    with pytest.raises(AuthError, match="disabled"):
        auth_db.register_pending_user(
            full_name="Blocked",
            username="blocked_user",
            email="bob@company.com",
            password="StrongPassword123!",
            email_sender=sender,
        )


def test_google_oauth_signin_csrf_claims_provisioning_domain_and_deactivation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Offline test for Google Sign-In OAuth2/OIDC: PKCE/CSRF state, claims, allowlist, provisioning, deactivation."""
    auth_db = AuthDatabase(tmp_path / "auth.db")
    admin = auth_db.register_user(
        username="admin_g",
        email="admin@company.com",
        password="AdminPassword123!",
        full_name="Admin G",
    )

    # Graceful degradation when env vars are unset
    monkeypatch.delenv("GOOGLE_OAUTH_CLIENT_ID", raising=False)
    monkeypatch.delenv("GOOGLE_OAUTH_CLIENT_SECRET", raising=False)
    monkeypatch.delenv("GOOGLE_OAUTH_REDIRECT_URI", raising=False)
    assert is_google_oauth_configured() is False

    # Configure Google OAuth env vars
    client_id = "test-google-client-id.apps.googleusercontent.com"
    monkeypatch.setenv("GOOGLE_OAUTH_CLIENT_ID", client_id)
    monkeypatch.setenv("GOOGLE_OAUTH_CLIENT_SECRET", "test-google-secret")
    monkeypatch.setenv("GOOGLE_OAUTH_REDIRECT_URI", "http://localhost:8501")
    monkeypatch.setenv("LOCALAI_ALLOWED_SIGNUP_DOMAINS", "company.com")
    assert is_google_oauth_configured() is True

    def _extract_state(url: str) -> str:
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        return qs["state"][0]

    def _mock_exchanger(**kwargs: Any) -> Dict[str, Any]:
        assert kwargs["code_verifier"]
        return {"id_token": "mock.jwt.token"}

    # 1. Invalid state rejected (CSRF protection)
    with pytest.raises(AuthError, match="state"):
        handle_oauth_callback(
            auth_db,
            code="code_1",
            state="forged_state",
            token_exchanger=_mock_exchanger,
            id_token_verifier=lambda _tok, _cid: {},
        )

    # 2. Unverified Google email rejected
    st1 = _extract_state(build_authorization_url(auth_db))
    with pytest.raises(AuthError, match="not verified"):
        handle_oauth_callback(
            auth_db,
            code="code_2",
            state=st1,
            token_exchanger=_mock_exchanger,
            id_token_verifier=lambda _tok, _cid: {
                "iss": "https://accounts.google.com",
                "aud": client_id,
                "exp": time.time() + 600,
                "email_verified": False,
                "sub": "sub_unverified",
                "email": "u@company.com",
            },
        )

    # Replaying consumed st1 is rejected
    with pytest.raises(AuthError, match="state"):
        handle_oauth_callback(
            auth_db,
            code="code_2",
            state=st1,
            token_exchanger=_mock_exchanger,
            id_token_verifier=lambda _tok, _cid: {},
        )

    # 3. Wrong audience rejected
    st2 = _extract_state(build_authorization_url(auth_db))
    with pytest.raises(AuthError, match="audience"):
        handle_oauth_callback(
            auth_db,
            code="code_3",
            state=st2,
            token_exchanger=_mock_exchanger,
            id_token_verifier=lambda _tok, _cid: {
                "iss": "https://accounts.google.com",
                "aud": "wrong-client-id",
                "exp": time.time() + 600,
                "email_verified": True,
                "sub": "sub_wrong_aud",
                "email": "u@company.com",
            },
        )

    # 4. Disallowed domain blocked on Google Sign-In
    st3 = _extract_state(build_authorization_url(auth_db))
    with pytest.raises(AuthError, match="domain is not allowed"):
        handle_oauth_callback(
            auth_db,
            code="code_4",
            state=st3,
            token_exchanger=_mock_exchanger,
            id_token_verifier=lambda _tok, _cid: {
                "iss": "https://accounts.google.com",
                "aud": client_id,
                "exp": time.time() + 600,
                "email_verified": True,
                "sub": "sub_outsider",
                "email": "outsider@gmail.com",
                "name": "Outsider",
            },
        )

    # 5. Valid Google Sign-In auto-provisions verified member + issues session
    st4 = _extract_state(build_authorization_url(auth_db))
    valid_claims = {
        "iss": "https://accounts.google.com",
        "aud": client_id,
        "exp": time.time() + 600,
        "email_verified": True,
        "sub": "sub_alice_google_123",
        "email": "alice.g@company.com",
        "name": "Alice Google",
    }
    g_user, g_token = handle_oauth_callback(
        auth_db,
        code="code_5",
        state=st4,
        token_exchanger=_mock_exchanger,
        id_token_verifier=lambda _tok, _cid: valid_claims,
    )
    assert g_user.role == "member"
    assert g_user.email == "alice.g@company.com"
    assert auth_db.verify_session(g_token) is not None

    # Subsequent sign-in links/returns the same user
    st5 = _extract_state(build_authorization_url(auth_db))
    g_user_again, _ = handle_oauth_callback(
        auth_db,
        code="code_6",
        state=st5,
        token_exchanger=_mock_exchanger,
        id_token_verifier=lambda _tok, _cid: valid_claims,
    )
    assert g_user_again.user_id == g_user.user_id

    # 6. Admin deactivates Google user -> subsequent Google Sign-In is blocked
    auth_db.set_user_active(admin, g_user.user_id, False)
    st6 = _extract_state(build_authorization_url(auth_db))
    with pytest.raises(AuthError, match="deactivated"):
        handle_oauth_callback(
            auth_db,
            code="code_7",
            state=st6,
            token_exchanger=_mock_exchanger,
            id_token_verifier=lambda _tok, _cid: valid_claims,
        )
