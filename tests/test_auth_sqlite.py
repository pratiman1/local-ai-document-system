"""
tests/test_auth_sqlite.py
-------------------------
Verifies SQLite authentication, session management, brute-force lockout,
document/job/audit persistence, strict cross-tenant isolation, and integration
with `web_app.py`.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pymupdf
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import web_app
from services.auth_db import (
    AuthDatabase,
    AuthError,
    MAX_FAILED_LOGINS,
    hash_password,
    verify_password,
)
from services.storage_manager import StorageManager
from services.tenant_context import is_context_verified
from translation.base_translator import TranslationOutput, Translator


class _MockTranslator(Translator):
    def get_name(self) -> str:
        return "MockAuthTranslator"

    def is_available(self) -> bool:
        return True

    def supported_pairs(self):
        return [("eng", "hin")]

    def is_pair_supported(self, source: str, target: str) -> bool:
        return True

    def get_installation_instructions(self, pair=None) -> str:
        return ""

    def translate(self, text: str, source_lang: str, target_lang: str) -> TranslationOutput:
        return TranslationOutput(
            translated_text=f"अनुवाद: {text}",
            source_language=source_lang,
            target_language=target_lang,
            engine_name=self.get_name(),
        )


def _make_pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_textbox(pymupdf.Rect(50, 60, 540, 200), text, fontsize=11)
    raw = doc.tobytes(deflate=True)
    doc.close()
    return raw


def test_01_password_hashing_and_registration_validation(tmp_path: Path):
    h1 = hash_password("StrongPass123!")
    h2 = hash_password("StrongPass123!")
    assert h1 != h2  # Random salt per hash
    assert verify_password("StrongPass123!", h1) is True
    assert verify_password("WrongPass123!", h1) is False

    db = AuthDatabase(db_path=tmp_path / "app.db")
    with pytest.raises(AuthError):
        db.register_user(username="ab", email="a@example.com", password="StrongPass123!")  # too short username
    with pytest.raises(AuthError):
        db.register_user(username="alice", email="not-an-email", password="StrongPass123!")
    with pytest.raises(AuthError):
        db.register_user(username="alice", email="alice@example.com", password="short")

    user = db.register_user(
        username="alice",
        email="alice@example.com",
        password="StrongPass123!",
        full_name="Alice Tester",
    )
    assert user.user_id.startswith("usr_")
    assert user.tenant_id.startswith("ten_")

    # Duplicate username or email rejected (case-insensitive)
    with pytest.raises(AuthError):
        db.register_user(username="ALICE", email="other@example.com", password="StrongPass123!")
    with pytest.raises(AuthError):
        db.register_user(username="alice2", email="ALICE@example.com", password="StrongPass123!")

    # Plaintext password must NEVER appear in the SQLite database
    raw_db = (tmp_path / "app.db").read_bytes()
    assert b"StrongPass123!" not in raw_db


def test_02_login_brute_force_lockout_and_session_lifecycle(tmp_path: Path):
    db = AuthDatabase(db_path=tmp_path / "app.db")
    db.register_user(username="bob", email="bob@example.com", password="CorrectPassword99")

    # Login succeeds with either username or email
    u1 = db.authenticate(identifier="bob", password="CorrectPassword99")
    u2 = db.authenticate(identifier="BOB@example.com", password="CorrectPassword99")
    assert u1.user_id == u2.user_id

    # Create session; raw token must NOT be stored in SQLite (only SHA-256 hash)
    raw_token = db.create_session(u1)
    assert raw_token.encode("utf-8") not in (tmp_path / "app.db").read_bytes()

    verified_user = db.verify_session(raw_token)
    assert verified_user is not None and verified_user.user_id == u1.user_id

    # Mint verified TenantJobContext from active session
    ctx = db.mint_verified_context_for_session(raw_token, job_id="job_abc123")
    assert is_context_verified(ctx) is True
    assert ctx.tenant_id == u1.tenant_id
    assert ctx.user_id == u1.user_id
    assert ctx.job_id == "job_abc123"

    # Revoke session -> verify_session returns None and minting raises AuthError
    db.revoke_session(raw_token)
    assert db.verify_session(raw_token) is None
    with pytest.raises(AuthError):
        db.mint_verified_context_for_session(raw_token)

    # Brute-force lockout after MAX_FAILED_LOGINS consecutive wrong passwords
    for _ in range(MAX_FAILED_LOGINS):
        with pytest.raises(AuthError):
            db.authenticate(identifier="bob", password="WrongPassword")

    with pytest.raises(AuthError, match="locked"):
        db.authenticate(identifier="bob", password="CorrectPassword99")


def test_03_web_pipeline_sqlite_persistence_and_cross_tenant_isolation(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    db_path = tmp_path / "storage" / "localai_app.db"
    db = AuthDatabase(db_path=db_path)
    sm = StorageManager(base_dir=tmp_path / "storage")

    alice = db.register_user(username="alice", email="alice@example.com", password="AlicePassword123")
    bob = db.register_user(username="bob", email="bob@example.com", password="BobPassword123")
    assert alice.tenant_id != bob.tenant_id

    alice_token = db.create_session(alice)
    alice_ctx = db.mint_verified_context_for_session(alice_token)

    res = web_app.run_web_pipeline(
        file_bytes=_make_pdf_bytes("Alice private document content."),
        original_filename="alice_doc.pdf",
        source_lang="eng",
        target_lang="hin",
        mode="offline",
        ctx=alice_ctx,
        storage_manager=sm,
        auth_db=db,
        translator=_MockTranslator(),
    )
    assert res["export_pdf_bytes"].startswith(b"%PDF-")
    assert res["document_id"] is not None

    # Alice sees her completed job; Bob sees ZERO jobs and cannot fetch Alice's job by ID
    alice_jobs = db.list_jobs_for_tenant(alice.tenant_id)
    bob_jobs = db.list_jobs_for_tenant(bob.tenant_id)
    assert len(alice_jobs) == 1
    assert alice_jobs[0]["status"] == "completed"
    assert alice_jobs[0]["id"] == alice_ctx.job_id
    assert bob_jobs == []
    assert db.get_job_for_tenant(job_id=alice_ctx.job_id, tenant_id=bob.tenant_id) is None

    # Audit log recorded auth + job events without leaking secrets or document text
    alice_audits = db.list_audit_events_for_tenant(alice.tenant_id)
    event_types = {e["event_type"] for e in alice_audits}
    assert {"auth.register", "job.start", "job.completed"}.issubset(event_types)
    assert b"Alice private document content." not in db_path.read_bytes()
