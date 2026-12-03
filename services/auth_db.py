"""
services/auth_db.py
-------------------
SQLite-backed authentication, session management, document/job history, and
metadata-only audit logging for the Local AI Document System web interface.

Security Guarantees:
- Passwords hashed with stdlib `hashlib.scrypt` + per-user 16-byte random salt
  and verified via constant-time `hmac.compare_digest` (zero external dependencies).
- Session tokens are high-entropy random tokens (`secrets.token_urlsafe(32)`);
  ONLY the SHA-256 digest of a session token is stored in SQLite.
- Brute-force lockout after repeated failed login attempts (5 failures -> 5 min lockout).
- Every document/job read or download query enforces strict `tenant_id` ownership.
- Verified `TenantJobContext` objects are minted strictly AFTER validating an active,
  non-expired, non-revoked session in SQLite.
- Never stores document text, prompts, or AI provider API keys in SQLite.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from services.storage_manager import get_default_storage_root
from services.tenant_context import (
    TenantIsolationError,
    TenantJobContext,
    create_verified_context_issuer,
    validate_identifier,
)

# Private capability issuer for SQLite-verified sessions
_SQLITE_AUTH_ISSUER = create_verified_context_issuer("sqlite_session_auth")

_USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,40}$")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

_SCRYPT_N = 2**14
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32

MAX_FAILED_LOGINS = 5
LOCKOUT_SECONDS = 300          # 5 minutes
DEFAULT_SESSION_TTL_HOURS = 12


class AuthError(PermissionError):
    """Raised on authentication, authorization, or registration failures."""


@dataclass(frozen=True)
class AuthenticatedUser:
    """Verified user record returned after login or session validation."""

    user_id: str
    tenant_id: str
    username: str
    email: str
    full_name: str
    role: str


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso_now() -> str:
    return _utc_now().isoformat()


def hash_password(password: str) -> str:
    """Hashes a plaintext password with scrypt and a random 16-byte salt."""
    if not isinstance(password, str) or len(password) < 8:
        raise AuthError("Password must be at least 8 characters long.")
    if len(password) > 256:
        raise AuthError("Password is too long (maximum 256 characters).")
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
    )
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verifies a plaintext password against a stored scrypt hash in constant time."""
    if not password or not stored_hash:
        return False
    try:
        scheme, n_s, r_s, p_s, salt_hex, dk_hex = stored_hash.split("$")
        if scheme != "scrypt":
            return False
        salt = bytes.fromhex(salt_hex)
        expected_dk = bytes.fromhex(dk_hex)
        actual_dk = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=int(n_s),
            r=int(r_s),
            p=int(p_s),
            dklen=len(expected_dk),
        )
        return hmac.compare_digest(actual_dk, expected_dk)
    except Exception:
        return False


def _hash_session_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def get_default_auth_db_path() -> Path:
    """Resolves SQLite DB path from `LOCALAI_AUTH_DB_PATH` or default storage root."""
    env_path = os.environ.get("LOCALAI_AUTH_DB_PATH", "").strip()
    if env_path:
        return Path(env_path).resolve()
    return (get_default_storage_root() / "localai_app.db").resolve()


class AuthDatabase:
    """SQLite persistence layer for users, sessions, documents, jobs, and audit logs."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path).resolve() if db_path is not None else get_default_auth_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        try:
            os.chmod(self.db_path, 0o600)
        except OSError:
            pass

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id                    TEXT PRIMARY KEY,
                    tenant_id             TEXT NOT NULL,
                    username              TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    email                 TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    full_name             TEXT NOT NULL,
                    password_hash         TEXT NOT NULL,
                    role                  TEXT NOT NULL DEFAULT 'member',
                    is_active             INTEGER NOT NULL DEFAULT 1,
                    failed_login_attempts INTEGER NOT NULL DEFAULT 0,
                    locked_until          REAL,
                    created_at            TEXT NOT NULL,
                    last_login_at         TEXT
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash            TEXT PRIMARY KEY,
                    user_id               TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    tenant_id             TEXT NOT NULL,
                    expires_at            REAL NOT NULL,
                    revoked_at            REAL,
                    created_at            TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);

                CREATE TABLE IF NOT EXISTS documents (
                    id                    TEXT PRIMARY KEY,
                    tenant_id             TEXT NOT NULL,
                    user_id               TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    original_filename     TEXT NOT NULL,
                    sha256                TEXT NOT NULL,
                    size_bytes            INTEGER NOT NULL,
                    page_count            INTEGER NOT NULL DEFAULT 1,
                    storage_path          TEXT NOT NULL,
                    created_at            TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_documents_tenant ON documents(tenant_id, created_at DESC);

                CREATE TABLE IF NOT EXISTS jobs (
                    id                    TEXT PRIMARY KEY,
                    tenant_id             TEXT NOT NULL,
                    user_id               TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    document_id           TEXT REFERENCES documents(id) ON DELETE SET NULL,
                    original_filename     TEXT NOT NULL,
                    source_lang           TEXT NOT NULL,
                    target_lang           TEXT NOT NULL,
                    mode                  TEXT NOT NULL,
                    domain_profile        TEXT NOT NULL DEFAULT 'general',
                    status                TEXT NOT NULL,
                    page_count            INTEGER NOT NULL DEFAULT 0,
                    ocr_pages             INTEGER NOT NULL DEFAULT 0,
                    direct_pages          INTEGER NOT NULL DEFAULT 0,
                    export_filename       TEXT,
                    export_path           TEXT,
                    error_message         TEXT,
                    created_at            TEXT NOT NULL,
                    finished_at           TEXT,
                    stage_num             INTEGER DEFAULT 0,
                    stage_message         TEXT DEFAULT '',
                    completed_pages       INTEGER DEFAULT 0,
                    progress_pct          INTEGER DEFAULT 0,
                    updated_at            TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_jobs_tenant ON jobs(tenant_id, created_at DESC);

                CREATE TABLE IF NOT EXISTS audit_logs (
                    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
                    tenant_id             TEXT NOT NULL,
                    user_id               TEXT,
                    job_id                TEXT,
                    event_type            TEXT NOT NULL,
                    outcome               TEXT NOT NULL,
                    details_json          TEXT NOT NULL DEFAULT '{}',
                    created_at            TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_audit_tenant ON audit_logs(tenant_id, created_at DESC);
                """
            )
            # Safe idempotent migration for pre-Phase-9 SQLite databases
            existing_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(jobs)").fetchall()
            }
            migrations = (
                ("stage_num", "INTEGER DEFAULT 0"),
                ("stage_message", "TEXT DEFAULT ''"),
                ("completed_pages", "INTEGER DEFAULT 0"),
                ("progress_pct", "INTEGER DEFAULT 0"),
                ("updated_at", "TEXT"),
            )
            for col_name, col_def in migrations:
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE jobs ADD COLUMN {col_name} {col_def}")

    # ------------------------------------------------------------------
    # Users & Authentication
    # ------------------------------------------------------------------

    def register_user(
        self,
        *,
        username: str,
        email: str,
        password: str,
        full_name: str = "",
        role: str = "member",
        tenant_id: Optional[str] = None,
    ) -> AuthenticatedUser:
        clean_user = (username or "").strip()
        clean_email = (email or "").strip().lower()
        clean_name = (full_name or clean_user).strip()[:120]
        clean_role = role if role in ("admin", "member") else "member"

        if not _USERNAME_RE.fullmatch(clean_user):
            raise AuthError("Username must be 3–40 characters (letters, digits, '_', '-', '.').")
        if not _EMAIL_RE.fullmatch(clean_email):
            raise AuthError("Please enter a valid email address.")

        pw_hash = hash_password(password)
        user_id = validate_identifier(f"usr_{uuid.uuid4().hex[:16]}", "user_id")
        resolved_tenant = validate_identifier(
            tenant_id if tenant_id else f"ten_{uuid.uuid4().hex[:16]}",
            "tenant_id",
        )
        now_iso = _iso_now()

        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO users (
                        id, tenant_id, username, email, full_name, password_hash,
                        role, is_active, failed_login_attempts, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, 0, ?)
                    """,
                    (user_id, resolved_tenant, clean_user, clean_email, clean_name, pw_hash, clean_role, now_iso),
                )
        except sqlite3.IntegrityError as exc:
            raise AuthError("An account with that username or email already exists.") from exc

        self.log_event(
            tenant_id=resolved_tenant,
            user_id=user_id,
            event_type="auth.register",
            outcome="success",
            details={"role": clean_role},
        )
        return AuthenticatedUser(
            user_id=user_id,
            tenant_id=resolved_tenant,
            username=clean_user,
            email=clean_email,
            full_name=clean_name,
            role=clean_role,
        )

    def authenticate(self, *, identifier: str, password: str) -> AuthenticatedUser:
        """Authenticates by username or email with brute-force lockout protection."""
        clean_id = (identifier or "").strip()
        if not clean_id or not password:
            raise AuthError("Invalid username/email or password.")

        now_ts = time.time()
        auth_error_msg: Optional[str] = None
        authenticated_user: Optional[AuthenticatedUser] = None

        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, tenant_id, username, email, full_name, password_hash,
                       role, is_active, failed_login_attempts, locked_until
                FROM users
                WHERE username = ? COLLATE NOCASE OR email = ? COLLATE NOCASE
                LIMIT 1
                """,
                (clean_id, clean_id.lower()),
            ).fetchone()

            if row is None or not row["is_active"]:
                auth_error_msg = "Invalid username/email or password."
            else:
                locked_until = row["locked_until"]
                if locked_until is not None and locked_until > now_ts:
                    remaining = max(1, int(locked_until - now_ts))
                    auth_error_msg = f"Account temporarily locked due to failed logins. Try again in {remaining}s."
                elif not verify_password(password, row["password_hash"]):
                    attempts = int(row["failed_login_attempts"] or 0) + 1
                    new_lock = (now_ts + LOCKOUT_SECONDS) if attempts >= MAX_FAILED_LOGINS else None
                    conn.execute(
                        "UPDATE users SET failed_login_attempts = ?, locked_until = ? WHERE id = ?",
                        (attempts, new_lock, row["id"]),
                    )
                    conn.execute(
                        """
                        INSERT INTO audit_logs (tenant_id, user_id, event_type, outcome, details_json, created_at)
                        VALUES (?, ?, 'auth.login_failed', 'denied', ?, ?)
                        """,
                        (row["tenant_id"], row["id"], json.dumps({"attempts": attempts}), _iso_now()),
                    )
                    auth_error_msg = "Invalid username/email or password."
                else:
                    conn.execute(
                        """
                        UPDATE users
                        SET failed_login_attempts = 0, locked_until = NULL, last_login_at = ?
                        WHERE id = ?
                        """,
                        (_iso_now(), row["id"]),
                    )
                    conn.execute(
                        """
                        INSERT INTO audit_logs (tenant_id, user_id, event_type, outcome, details_json, created_at)
                        VALUES (?, ?, 'auth.login', 'success', '{}', ?)
                        """,
                        (row["tenant_id"], row["id"], _iso_now()),
                    )
                    authenticated_user = AuthenticatedUser(
                        user_id=row["id"],
                        tenant_id=row["tenant_id"],
                        username=row["username"],
                        email=row["email"],
                        full_name=row["full_name"],
                        role=row["role"],
                    )

        if auth_error_msg is not None or authenticated_user is None:
            raise AuthError(auth_error_msg or "Invalid username/email or password.")
        return authenticated_user

    def create_session(self, user: AuthenticatedUser, *, ttl_hours: int = DEFAULT_SESSION_TTL_HOURS) -> str:
        """Creates a new opaque session token and stores only its SHA-256 hash in SQLite."""
        raw_token = secrets.token_urlsafe(32)
        token_hash = _hash_session_token(raw_token)
        expires_at = time.time() + max(1, ttl_hours) * 3600
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (token_hash, user_id, tenant_id, expires_at, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (token_hash, user.user_id, user.tenant_id, expires_at, _iso_now()),
            )
        return raw_token

    def verify_session(self, raw_token: str) -> Optional[AuthenticatedUser]:
        """Validates an active, non-expired, non-revoked session token against SQLite."""
        if not raw_token or not isinstance(raw_token, str):
            return None
        token_hash = _hash_session_token(raw_token)
        now_ts = time.time()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT u.id, u.tenant_id, u.username, u.email, u.full_name, u.role, u.is_active,
                       s.expires_at, s.revoked_at
                FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token_hash = ?
                LIMIT 1
                """,
                (token_hash,),
            ).fetchone()
            if row is None or not row["is_active"]:
                return None
            if row["revoked_at"] is not None or row["expires_at"] <= now_ts:
                return None
            return AuthenticatedUser(
                user_id=row["id"],
                tenant_id=row["tenant_id"],
                username=row["username"],
                email=row["email"],
                full_name=row["full_name"],
                role=row["role"],
            )

    def revoke_session(self, raw_token: str) -> None:
        """Revokes a session token in SQLite."""
        if not raw_token:
            return
        token_hash = _hash_session_token(raw_token)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT user_id, tenant_id FROM sessions WHERE token_hash = ?",
                (token_hash,),
            ).fetchone()
            conn.execute(
                "UPDATE sessions SET revoked_at = ? WHERE token_hash = ? AND revoked_at IS NULL",
                (time.time(), token_hash),
            )
            if row is not None:
                conn.execute(
                    """
                    INSERT INTO audit_logs (tenant_id, user_id, event_type, outcome, details_json, created_at)
                    VALUES (?, ?, 'auth.logout', 'success', '{}', ?)
                    """,
                    (row["tenant_id"], row["user_id"], _iso_now()),
                )

    def mint_verified_context_for_session(
        self,
        raw_token: str,
        *,
        job_id: Optional[str] = None,
    ) -> TenantJobContext:
        """
        Verifies the session token against SQLite and mints a verified `TenantJobContext`
        bound to the authenticated user's `tenant_id` and `user_id`.
        """
        user = self.verify_session(raw_token)
        if user is None:
            raise AuthError("Session is invalid or expired. Please sign in again.")
        clean_job = validate_identifier(job_id or f"job_{uuid.uuid4().hex[:16]}", "job_id")
        return _SQLITE_AUTH_ISSUER.issue(
            tenant_id=user.tenant_id,
            user_id=user.user_id,
            job_id=clean_job,
        )

    # ------------------------------------------------------------------
    # Documents, Jobs & Audit Logs (Strictly Tenant-Scoped)
    # ------------------------------------------------------------------

    def record_document(
        self,
        *,
        tenant_id: str,
        user_id: str,
        original_filename: str,
        sha256: str,
        size_bytes: int,
        page_count: int,
        storage_path: str,
    ) -> str:
        doc_id = validate_identifier(f"doc_{uuid.uuid4().hex[:16]}", "doc_id")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    id, tenant_id, user_id, original_filename, sha256,
                    size_bytes, page_count, storage_path, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (doc_id, tenant_id, user_id, original_filename[:255], sha256, int(size_bytes), int(page_count), str(storage_path), _iso_now()),
            )
        return doc_id

    def create_job(
        self,
        *,
        job_id: str,
        tenant_id: str,
        user_id: str,
        original_filename: str,
        source_lang: str,
        target_lang: str,
        mode: str,
        domain_profile: str = "general",
        document_id: Optional[str] = None,
    ) -> str:
        clean_job = validate_identifier(job_id, "job_id")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    id, tenant_id, user_id, document_id, original_filename,
                    source_lang, target_lang, mode, domain_profile, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'running', ?)
                """,
                (clean_job, tenant_id, user_id, document_id, original_filename[:255], source_lang, target_lang, mode, domain_profile, _iso_now()),
            )
        self.log_event(
            tenant_id=tenant_id,
            user_id=user_id,
            job_id=clean_job,
            event_type="job.start",
            outcome="success",
            details={"source_lang": source_lang, "target_lang": target_lang, "mode": mode},
        )
        return clean_job

    def complete_job(
        self,
        *,
        job_id: str,
        tenant_id: str,
        page_count: int,
        ocr_pages: int,
        direct_pages: int,
        export_filename: str,
        export_path: str,
        document_id: Optional[str] = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = 'completed',
                    document_id = COALESCE(?, document_id),
                    page_count = ?,
                    ocr_pages = ?,
                    direct_pages = ?,
                    export_filename = ?,
                    export_path = ?,
                    progress_pct = 100,
                    completed_pages = ?,
                    stage_message = 'Completed',
                    updated_at = ?,
                    finished_at = ?
                WHERE id = ? AND tenant_id = ?
                """,
                (document_id, int(page_count), int(ocr_pages), int(direct_pages), export_filename[:255], str(export_path), int(page_count), _iso_now(), _iso_now(), job_id, tenant_id),
            )
        self.log_event(
            tenant_id=tenant_id,
            job_id=job_id,
            event_type="job.completed",
            outcome="success",
            details={"page_count": int(page_count), "ocr_pages": int(ocr_pages)},
        )

    def fail_job(self, *, job_id: str, tenant_id: str, error_message: str) -> None:
        safe_err = (error_message or "Unknown error")[:400]
        now_s = _iso_now()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = 'failed', error_message = ?, updated_at = ?, finished_at = ?
                WHERE id = ? AND tenant_id = ?
                """,
                (safe_err, now_s, now_s, job_id, tenant_id),
            )
        self.log_event(
            tenant_id=tenant_id,
            job_id=job_id,
            event_type="job.failed",
            outcome="error",
            details={"error_summary": safe_err[:120]},
        )

    def update_job_progress(
        self,
        job_id: str,
        tenant_id: str,
        *,
        stage_num: int,
        stage_message: str,
        completed_pages: int,
        total_pages: Optional[int] = None,
        progress_pct: int = 0,
    ) -> None:
        """Persists live job stage & page progress (metadata only, never document text)."""
        pct = max(0, min(100, int(progress_pct)))
        msg = (stage_message or "")[:240]
        now_s = _iso_now()
        with self._connect() as conn:
            if total_pages is not None and int(total_pages) > 0:
                conn.execute(
                    """
                    UPDATE jobs
                    SET stage_num = ?, stage_message = ?, completed_pages = ?,
                        page_count = ?, progress_pct = ?, updated_at = ?
                    WHERE id = ? AND tenant_id = ? AND status = 'running'
                    """,
                    (int(stage_num), msg, int(completed_pages), int(total_pages), pct, now_s, job_id, tenant_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE jobs
                    SET stage_num = ?, stage_message = ?, completed_pages = ?,
                        progress_pct = ?, updated_at = ?
                    WHERE id = ? AND tenant_id = ? AND status = 'running'
                    """,
                    (int(stage_num), msg, int(completed_pages), pct, now_s, job_id, tenant_id),
                )

    def get_active_running_jobs(self) -> List[Dict[str, Any]]:
        """Returns metadata-only rows for currently active `status = 'running'` jobs."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, tenant_id, status, stage_num, stage_message,
                       completed_pages, page_count, progress_pct, created_at, updated_at
                FROM jobs
                WHERE status = 'running'
                ORDER BY created_at DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def mark_stale_running_jobs_failed(self, stale_after_seconds: int = 3600) -> int:
        """
        Cleans up orphaned `status = 'running'` jobs older than `stale_after_seconds`
        (e.g., after an unexpected server restart) so the admission lock never stays stuck.
        """
        cutoff = (_utc_now() - timedelta(seconds=max(1, int(stale_after_seconds)))).isoformat()
        now_s = _iso_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE jobs
                SET status = 'failed',
                    error_message = 'Job marked failed after server restart or inactivity timeout.',
                    updated_at = ?,
                    finished_at = ?
                WHERE status = 'running'
                  AND COALESCE(updated_at, created_at) < ?
                """,
                (now_s, now_s, cutoff),
            )
            return int(cur.rowcount or 0)

    def list_jobs_for_tenant(self, tenant_id: str, *, limit: int = 50) -> List[Dict[str, Any]]:
        """Returns job history strictly scoped to `tenant_id`."""
        clean_tenant = validate_identifier(tenant_id, "tenant_id")
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, tenant_id, user_id, original_filename, source_lang, target_lang,
                       mode, domain_profile, status, page_count, ocr_pages, direct_pages,
                       export_filename, export_path, error_message, created_at, finished_at,
                       stage_num, stage_message, completed_pages, progress_pct, updated_at
                FROM jobs
                WHERE tenant_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (clean_tenant, max(1, min(200, int(limit)))),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_job_for_tenant(self, *, job_id: str, tenant_id: str) -> Optional[Dict[str, Any]]:
        """Fetches a single job ONLY if it belongs to `tenant_id` (returns None otherwise)."""
        clean_tenant = validate_identifier(tenant_id, "tenant_id")
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, tenant_id, user_id, original_filename, source_lang, target_lang,
                       mode, domain_profile, status, page_count, ocr_pages, direct_pages,
                       export_filename, export_path, error_message, created_at, finished_at,
                       stage_num, stage_message, completed_pages, progress_pct, updated_at
                FROM jobs
                WHERE id = ? AND tenant_id = ?
                LIMIT 1
                """,
                (job_id, clean_tenant),
            ).fetchone()
            return dict(row) if row is not None else None

    def log_event(
        self,
        *,
        tenant_id: str,
        event_type: str,
        outcome: str,
        user_id: Optional[str] = None,
        job_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Records a metadata-only audit event (never stores secrets or document text)."""
        safe_details: Dict[str, Any] = {}
        forbidden = ("key", "secret", "password", "token", "text", "prompt", "content")
        for k, v in (details or {}).items():
            if any(bad in str(k).lower() for bad in forbidden):
                continue
            safe_details[str(k)] = v
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_logs (tenant_id, user_id, job_id, event_type, outcome, details_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (tenant_id, user_id, job_id, event_type, outcome, json.dumps(safe_details), _iso_now()),
            )

    def list_audit_events_for_tenant(self, tenant_id: str, *, limit: int = 50) -> List[Dict[str, Any]]:
        clean_tenant = validate_identifier(tenant_id, "tenant_id")
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, tenant_id, user_id, job_id, event_type, outcome, details_json, created_at
                FROM audit_logs
                WHERE tenant_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (clean_tenant, max(1, min(200, int(limit)))),
            ).fetchall()
            return [dict(r) for r in rows]
