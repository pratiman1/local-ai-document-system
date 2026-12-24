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

from services.legacy_paths import rebase_stored_paths  # noqa: E402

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


class EmailNotVerifiedError(AuthError):
    """Raised when a user tries to sign in before verifying their email address."""


class LastAdminProtectionError(AuthError):
    """Raised when attempting to demote, deactivate, or delete the last active admin."""


DEFAULT_SESSION_IDLE_SECONDS = 3600


OTP_TTL_MINUTES = 15
OTP_MAX_ATTEMPTS = 5
OTP_RESEND_COOLDOWN_SECONDS = 60

DEFAULT_SYSTEM_SETTINGS: Dict[str, Any] = {
    "max_upload_mb": 50,
    "ocr_dpi": 150,
    "max_concurrent_jobs": 1,
    "chunk_workers": 2,
    "allow_registration": True,
    "allow_self_registration": True,
    "allow_online_ai": True,
    "retention_days": 30,
    "allowed_signup_domains": "",
    "enable_pii_redaction": True,
}


def _hash_otp(code: str) -> str:
    return hashlib.sha256((code or "").strip().encode("utf-8")).hexdigest()


def parse_allowed_domains(raw: str) -> List[str]:
    out: List[str] = []
    for part in (raw or "").split(","):
        d = part.strip().lower().lstrip("@")
        if d and d not in out:
            out.append(d)
    return out


def is_email_domain_allowed(email: str, *, db_domains: str = "") -> bool:
    """
    Enforces optional email domain allowlist configured via `LOCALAI_ALLOWED_SIGNUP_DOMAINS`
    and/or Admin's `system_settings.allowed_signup_domains`. If neither is set, allows all domains.
    """
    env_domains = parse_allowed_domains(os.environ.get("LOCALAI_ALLOWED_SIGNUP_DOMAINS", ""))
    cfg_domains = parse_allowed_domains(db_domains)
    combined = env_domains + [d for d in cfg_domains if d not in env_domains]
    if not combined:
        return True
    clean = (email or "").strip().lower()
    if "@" not in clean:
        return False
    domain = clean.rsplit("@", 1)[1].strip()
    return domain in combined


@dataclass(frozen=True)
class AuthenticatedUser:
    """Verified user record returned after login or session validation."""

    user_id: str
    tenant_id: str
    username: str
    email: str
    full_name: str
    role: str


def require_admin(actor: Optional[AuthenticatedUser]) -> AuthenticatedUser:
    """Backend RBAC guard: raises AuthError unless `actor` has role == 'admin'."""
    if actor is None or (actor.role or "").strip().lower() != "admin":
        raise AuthError("Administrator privileges are required for this operation.")
    return actor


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
        conn.execute("PRAGMA busy_timeout = 10000;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _backup_before_migration(self) -> None:
        """Creates a timestamped backup copy of an existing SQLite DB before schema migration."""
        try:
            if self.db_path.is_file() and self.db_path.stat().st_size > 0:
                import shutil as _shutil
                ts = _utc_now().strftime("%Y%m%dT%H%M%SZ")
                bak_path = self.db_path.with_name(f"{self.db_path.name}.pre_migrate_{ts}.bak")
                if not bak_path.exists():
                    _shutil.copy2(self.db_path, bak_path)
        except OSError:
            pass

    def _init_schema(self) -> None:
        with self._connect() as conn:
            qc = conn.execute("PRAGMA quick_check;").fetchone()
            if qc is not None and str(qc[0]).lower() != "ok":
                raise RuntimeError(f"SQLite integrity check failed: {qc[0]}")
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

                CREATE TABLE IF NOT EXISTS system_settings (
                    id                    INTEGER PRIMARY KEY CHECK (id = 1),
                    max_upload_mb         INTEGER NOT NULL DEFAULT 50,
                    ocr_dpi               INTEGER NOT NULL DEFAULT 150,
                    max_concurrent_jobs   INTEGER NOT NULL DEFAULT 1,
                    chunk_workers         INTEGER NOT NULL DEFAULT 2,
                    allow_registration    INTEGER NOT NULL DEFAULT 1,
                    allow_online_ai       INTEGER NOT NULL DEFAULT 1,
                    retention_days        INTEGER NOT NULL DEFAULT 30,
                    allowed_signup_domains TEXT NOT NULL DEFAULT '',
                    enable_pii_redaction  INTEGER NOT NULL DEFAULT 1,
                    updated_by            TEXT,
                    updated_at            TEXT
                );

                CREATE TABLE IF NOT EXISTS system_module_config (
                    module_key            TEXT PRIMARY KEY,
                    is_enabled            INTEGER NOT NULL DEFAULT 1,
                    updated_by            TEXT NOT NULL DEFAULT 'system',
                    updated_at            TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS tenant_module_overrides (
                    tenant_id             TEXT NOT NULL,
                    module_key            TEXT NOT NULL,
                    is_enabled            INTEGER NOT NULL,
                    updated_by            TEXT NOT NULL DEFAULT 'admin',
                    updated_at            TEXT NOT NULL,
                    PRIMARY KEY (tenant_id, module_key)
                );

                CREATE TABLE IF NOT EXISTS email_verifications (
                    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id               TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    email                 TEXT NOT NULL,
                    code_hash             TEXT NOT NULL,
                    expires_at            TEXT NOT NULL,
                    attempts              INTEGER NOT NULL DEFAULT 0,
                    used_at               TEXT,
                    created_at            TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_email_verif_email ON email_verifications(email, created_at DESC);

                CREATE TABLE IF NOT EXISTS oauth_states (
                    state_hash            TEXT PRIMARY KEY,
                    code_verifier         TEXT NOT NULL,
                    expires_at            TEXT NOT NULL,
                    used_at               TEXT
                );

                CREATE TABLE IF NOT EXISTS studio_drafts (
                    tenant_id             TEXT NOT NULL,
                    doc_key               TEXT NOT NULL,
                    page_number           INTEGER NOT NULL,
                    draft_text            TEXT NOT NULL,
                    layout_json           TEXT NOT NULL DEFAULT '{}',
                    updated_at            TEXT NOT NULL,
                    PRIMARY KEY (tenant_id, doc_key, page_number)
                );
                """
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO system_settings (
                    id, max_upload_mb, ocr_dpi, max_concurrent_jobs, chunk_workers,
                    allow_registration, allow_online_ai, retention_days, allowed_signup_domains, updated_at
                ) VALUES (1, 50, 150, 1, 2, 1, 1, 30, '', ?)
                """,
                (_iso_now(),),
            )
            # Safe idempotent migration for pre-Phase-9/11 SQLite databases
            existing_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(jobs)").fetchall()
            }
            migrations = (
                ("stage_num", "INTEGER DEFAULT 0"),
                ("stage_message", "TEXT DEFAULT ''"),
                ("completed_pages", "INTEGER DEFAULT 0"),
                ("progress_pct", "INTEGER DEFAULT 0"),
                ("updated_at", "TEXT"),
                ("heartbeat_at", "TEXT"),
            )
            if any(c not in existing_cols for c, _ in migrations):
                self._backup_before_migration()
            for col_name, col_def in migrations:
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE jobs ADD COLUMN {col_name} {col_def}")

            sess_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(sessions)").fetchall()
            }
            if "last_seen_at" not in sess_cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN last_seen_at REAL")

            user_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(users)").fetchall()
            }
            if "email_verified" not in user_cols:
                conn.execute("ALTER TABLE users ADD COLUMN email_verified INTEGER NOT NULL DEFAULT 0")
                # Backfill existing accounts (e.g., seeded/admin) to verified so nobody is locked out
                conn.execute("UPDATE users SET email_verified = 1 WHERE is_active = 1")
            if "auth_provider" not in user_cols:
                conn.execute("ALTER TABLE users ADD COLUMN auth_provider TEXT NOT NULL DEFAULT 'local'")
            if "google_sub" not in user_cols:
                conn.execute("ALTER TABLE users ADD COLUMN google_sub TEXT")
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_google_sub ON users(google_sub) WHERE google_sub IS NOT NULL"
            )

            settings_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(system_settings)").fetchall()
            }
            if "allowed_signup_domains" not in settings_cols:
                conn.execute("ALTER TABLE system_settings ADD COLUMN allowed_signup_domains TEXT NOT NULL DEFAULT ''")
            if "enable_pii_redaction" not in settings_cols:
                conn.execute("ALTER TABLE system_settings ADD COLUMN enable_pii_redaction INTEGER NOT NULL DEFAULT 1")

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
        admin_email_env = os.environ.get("LOCALAI_ADMIN_EMAIL", "").strip().lower()

        try:
            with self._connect() as conn:
                existing_count = int(conn.execute("SELECT COUNT(*) FROM users").fetchone()[0])
                if existing_count == 0 or (
                    admin_email_env and (clean_email == admin_email_env or clean_user.lower() == admin_email_env)
                ):
                    clean_role = "admin"
                else:
                    # Public self-registration strictly defaults to 'member' (ignores untrusted role input)
                    clean_role = "member"

                conn.execute(
                    """
                    INSERT INTO users (
                        id, tenant_id, username, email, full_name, password_hash,
                        role, is_active, email_verified, auth_provider, failed_login_attempts, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, 1, 'local', 0, ?)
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

    def has_any_users(self) -> bool:
        """Returns True if at least one user account exists in the database."""
        with self._connect() as conn:
            row = conn.execute("SELECT 1 FROM users LIMIT 1").fetchone()
            return row is not None

    def has_any_admin(self) -> bool:
        """Returns True if at least one active admin account exists in the database."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM users WHERE LOWER(role) = 'admin' AND is_active = 1 LIMIT 1"
            ).fetchone()
            return row is not None

    def seed_initial_admin_from_env(self) -> Optional[AuthenticatedUser]:
        """
        Phase 15: Optional idempotent admin bootstrap from environment variables:
        `LOCALAI_ADMIN_USERNAME`, `LOCALAI_ADMIN_EMAIL`, `LOCALAI_ADMIN_PASSWORD`
        (plus optional `LOCALAI_ADMIN_FULL_NAME`).
        Only runs when `has_any_admin()` is False and all three required env vars are set.
        Never overwrites an existing admin and never logs passwords.
        """
        if self.has_any_admin():
            return None

        username = os.environ.get("LOCALAI_ADMIN_USERNAME", "").strip()
        email = os.environ.get("LOCALAI_ADMIN_EMAIL", "").strip().lower()
        password = os.environ.get("LOCALAI_ADMIN_PASSWORD", "")
        full_name = os.environ.get("LOCALAI_ADMIN_FULL_NAME", "").strip()

        if not (username and email and password):
            return None

        if not _USERNAME_RE.fullmatch(username):
            raise AuthError("LOCALAI_ADMIN_USERNAME must be 3–40 characters (letters, digits, '_', '-', '.').")
        if not _EMAIL_RE.fullmatch(email):
            raise AuthError("LOCALAI_ADMIN_EMAIL must be a valid email address.")

        clean_name = (full_name or username)[:120]
        pw_hash = hash_password(password)
        user_id = validate_identifier(f"usr_{uuid.uuid4().hex[:16]}", "user_id")
        tenant_id = validate_identifier(f"ten_{uuid.uuid4().hex[:16]}", "tenant_id")
        now_iso = _iso_now()

        try:
            with self._connect() as conn:
                if conn.execute(
                    "SELECT 1 FROM users WHERE LOWER(role) = 'admin' AND is_active = 1 LIMIT 1"
                ).fetchone():
                    return None
                conn.execute(
                    """
                    INSERT INTO users (
                        id, tenant_id, username, email, full_name, password_hash,
                        role, is_active, email_verified, auth_provider, failed_login_attempts, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 'admin', 1, 1, 'local', 0, ?)
                    """,
                    (user_id, tenant_id, username, email, clean_name, pw_hash, now_iso),
                )
        except sqlite3.IntegrityError:
            return None

        self.log_event(
            tenant_id=tenant_id,
            user_id=user_id,
            event_type="auth.admin_env_seed",
            outcome="success",
            details={"username": username, "role": "admin"},
        )
        return AuthenticatedUser(
            user_id=user_id,
            tenant_id=tenant_id,
            username=username,
            email=email,
            full_name=clean_name,
            role="admin",
        )

    def create_user_by_admin(
        self,
        actor: AuthenticatedUser,
        *,
        username: str,
        email: str,
        password: str,
        full_name: str = "",
        role: str = "member",
        tenant_id: Optional[str] = None,
        force_verified: bool = True,
    ) -> AuthenticatedUser:
        """
        Phase 15: RBAC-protected Admin user provisioning.
        Strictly enforces `require_admin(actor)` and allows creating `member` or `admin`
        accounts directly (optionally pre-verified) without requiring SMTP.
        """
        require_admin(actor)
        clean_role = (role or "member").strip().lower()
        if clean_role not in ("member", "admin", "clerk"):
            raise AuthError("Role must be 'member', 'admin', or 'clerk'.")

        clean_user = (username or "").strip()
        clean_email = (email or "").strip().lower()
        clean_name = (full_name or clean_user).strip()[:120]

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
        verified_flag = 1 if force_verified else 0
        now_iso = _iso_now()

        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO users (
                        id, tenant_id, username, email, full_name, password_hash,
                        role, is_active, email_verified, auth_provider, failed_login_attempts, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, 'local', 0, ?)
                    """,
                    (
                        user_id,
                        resolved_tenant,
                        clean_user,
                        clean_email,
                        clean_name,
                        pw_hash,
                        clean_role,
                        verified_flag,
                        now_iso,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise AuthError("An account with that username or email already exists.") from exc

        self.log_event(
            tenant_id=actor.tenant_id,
            user_id=actor.user_id,
            event_type="admin.create_user",
            outcome="success",
            details={
                "target_user_id": user_id,
                "target_username": clean_user,
                "target_tenant_id": resolved_tenant,
                "role": clean_role,
                "email_verified": bool(verified_flag),
            },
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
        email_unverified = False
        authenticated_user: Optional[AuthenticatedUser] = None

        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, tenant_id, username, email, full_name, password_hash,
                       role, is_active, email_verified, failed_login_attempts, locked_until
                FROM users
                WHERE username = ? COLLATE NOCASE OR email = ? COLLATE NOCASE
                LIMIT 1
                """,
                (clean_id, clean_id.lower()),
            ).fetchone()

            if row is None:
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
                elif not int(row["email_verified"] or 0):
                    email_unverified = True
                elif not int(row["is_active"] or 0):
                    auth_error_msg = "This account has been deactivated by an administrator."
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

        if email_unverified:
            raise EmailNotVerifiedError(
                "Email address is not yet verified. Please enter your 6-digit verification code to activate your account."
            )
        if auth_error_msg is not None or authenticated_user is None:
            raise AuthError(auth_error_msg or "Invalid username/email or password.")
        return authenticated_user

    def create_session(self, user: AuthenticatedUser, *, ttl_hours: int = DEFAULT_SESSION_TTL_HOURS) -> str:
        """Creates a new opaque session token (fail-closed if user is unverified or inactive)."""
        raw_token = secrets.token_urlsafe(32)
        token_hash = _hash_session_token(raw_token)
        expires_at = time.time() + max(1, ttl_hours) * 3600
        with self._connect() as conn:
            row = conn.execute(
                "SELECT is_active, email_verified FROM users WHERE id = ? LIMIT 1",
                (user.user_id,),
            ).fetchone()
            if row is None or not int(row["is_active"] or 0) or not int(row["email_verified"] or 0):
                raise AuthError("Cannot create session for an unverified or inactive user.")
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

    def get_active_user(self, tenant_id: str, user_id: str) -> Optional[AuthenticatedUser]:
        """
        Looks up an ACTIVE user by (tenant_id, user_id). Used to attribute AI calls made in
        background worker threads (which carry a TenantJobContext but no web session) to the
        right user for budget enforcement. Never returns inactive users.
        """
        if not tenant_id or not user_id:
            return None
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, tenant_id, username, email, full_name, role, is_active
                FROM users
                WHERE id = ? AND tenant_id = ?
                LIMIT 1
                """,
                (str(user_id), str(tenant_id)),
            ).fetchone()
        if row is None or not row["is_active"]:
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
            # A retry reuses its job id: reopen that row, but only for the same tenant and user.
            cursor = conn.execute(
                """
                INSERT INTO jobs (
                    id, tenant_id, user_id, document_id, original_filename,
                    source_lang, target_lang, mode, domain_profile, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'running', ?)
                ON CONFLICT(id) DO UPDATE SET status = 'running', error_message = NULL, finished_at = NULL,
                    target_lang = excluded.target_lang, mode = excluded.mode
                WHERE jobs.tenant_id = excluded.tenant_id AND jobs.user_id = excluded.user_id
                """,
                (clean_job, tenant_id, user_id, document_id, original_filename[:255], source_lang, target_lang, mode, domain_profile, _iso_now()),
            )
            if cursor.rowcount == 0:
                raise sqlite3.IntegrityError("job id belongs to another user")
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
                        page_count = ?, progress_pct = ?, updated_at = ?, heartbeat_at = ?
                    WHERE id = ? AND tenant_id = ? AND status = 'running'
                    """,
                    (int(stage_num), msg, int(completed_pages), int(total_pages), pct, now_s, now_s, job_id, tenant_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE jobs
                    SET stage_num = ?, stage_message = ?, completed_pages = ?,
                        progress_pct = ?, updated_at = ?, heartbeat_at = ?
                    WHERE id = ? AND tenant_id = ? AND status = 'running'
                    """,
                    (int(stage_num), msg, int(completed_pages), pct, now_s, now_s, job_id, tenant_id),
                )

    def get_active_running_jobs(self) -> List[Dict[str, Any]]:
        """Returns metadata-only rows for currently active `status = 'running'` jobs."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, tenant_id, status, stage_num, stage_message,
                       completed_pages, page_count, progress_pct, created_at, updated_at, heartbeat_at
                FROM jobs
                WHERE status = 'running'
                ORDER BY created_at DESC
                """
            ).fetchall()
            return [rebase_stored_paths(dict(r)) for r in rows]

    def clear_audit_events(self, actor: AuthenticatedUser) -> int:
        """Admin-only: clears old governance audit events and records a fresh accountability marker."""
        admin = require_admin(actor)
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM audit_logs")
            deleted = int(cur.rowcount or 0)
        self.log_event(
            tenant_id=admin.tenant_id,
            user_id=admin.user_id,
            event_type="governance.audit_log_cleared",
            outcome="success",
            details={"deleted_rows": deleted},
        )
        return deleted

    def mark_job_interrupted(
        self,
        *,
        job_id: str,
        tenant_id: str,
        reason: str = "Recovered after unexpected restart",
    ) -> None:
        """Marks a crashed/stale running job as `'interrupted'` so the lock is released and retryable."""
        now_s = _iso_now()
        safe_reason = (reason or "Recovered after unexpected restart")[:300]
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = 'interrupted',
                    error_message = ?,
                    stage_message = ?,
                    updated_at = ?,
                    finished_at = ?
                WHERE id = ? AND tenant_id = ? AND status = 'running'
                """,
                (safe_reason, safe_reason, now_s, now_s, job_id, tenant_id),
            )
        self.log_event(
            tenant_id=tenant_id,
            job_id=job_id,
            event_type="job.interrupted_recovered",
            outcome="recovered",
            details={"reason": safe_reason[:120]},
        )

    # ------------------------------------------------------------------
    # Phase 12: Proofreading Studio Auto-Save Drafts (Tenant-Scoped)
    # ------------------------------------------------------------------

    def save_studio_draft(
        self,
        *,
        tenant_id: str,
        doc_key: str,
        page_number: int,
        draft_text: str,
        layout: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Persists an unsaved Proofreading Studio page draft strictly scoped to `tenant_id`."""
        clean_tenant = validate_identifier(tenant_id, "tenant_id")
        now_s = _iso_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO studio_drafts (tenant_id, doc_key, page_number, draft_text, layout_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(tenant_id, doc_key, page_number) DO UPDATE SET
                    draft_text = excluded.draft_text,
                    layout_json = excluded.layout_json,
                    updated_at = excluded.updated_at
                """,
                (clean_tenant, str(doc_key)[:160], int(page_number), draft_text or "", json.dumps(layout or {}), now_s),
            )
        return now_s

    def load_studio_draft(
        self,
        *,
        tenant_id: str,
        doc_key: str,
        page_number: int,
    ) -> Optional[Dict[str, Any]]:
        """Loads a saved Proofreading Studio draft strictly for `tenant_id`."""
        clean_tenant = validate_identifier(tenant_id, "tenant_id")
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT tenant_id, doc_key, page_number, draft_text, layout_json, updated_at
                FROM studio_drafts
                WHERE tenant_id = ? AND doc_key = ? AND page_number = ?
                LIMIT 1
                """,
                (clean_tenant, str(doc_key)[:160], int(page_number)),
            ).fetchone()
            if row is None:
                return None
            out = dict(row)
            try:
                out["layout"] = json.loads(out.pop("layout_json") or "{}")
            except Exception:
                out["layout"] = {}
            return out

    def clear_studio_draft(
        self,
        *,
        tenant_id: str,
        doc_key: str,
        page_number: Optional[int] = None,
    ) -> None:
        clean_tenant = validate_identifier(tenant_id, "tenant_id")
        with self._connect() as conn:
            if page_number is not None:
                conn.execute(
                    "DELETE FROM studio_drafts WHERE tenant_id = ? AND doc_key = ? AND page_number = ?",
                    (clean_tenant, str(doc_key)[:160], int(page_number)),
                )
            else:
                conn.execute(
                    "DELETE FROM studio_drafts WHERE tenant_id = ? AND doc_key = ?",
                    (clean_tenant, str(doc_key)[:160]),
                )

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
            return [rebase_stored_paths(dict(r)) for r in rows]

    def clear_audit_events(self, actor: AuthenticatedUser) -> int:
        """Admin-only: clears old governance audit events and records a fresh accountability marker."""
        admin = require_admin(actor)
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM audit_logs")
            deleted = int(cur.rowcount or 0)
        self.log_event(
            tenant_id=admin.tenant_id,
            user_id=admin.user_id,
            event_type="governance.audit_log_cleared",
            outcome="success",
            details={"deleted_rows": deleted},
        )
        return deleted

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
            return rebase_stored_paths(dict(row)) if row is not None else None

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

    def clear_audit_events(self, actor: AuthenticatedUser) -> int:
        """Admin-only: clears old governance audit events and records a fresh accountability marker."""
        admin = require_admin(actor)
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM audit_logs")
            deleted = int(cur.rowcount or 0)
        self.log_event(
            tenant_id=admin.tenant_id,
            user_id=admin.user_id,
            event_type="governance.audit_log_cleared",
            outcome="success",
            details={"deleted_rows": deleted},
        )
        return deleted

    # ------------------------------------------------------------------
    # Phase 10: Admin-Gated Governance, System Settings & User Management
    # ------------------------------------------------------------------

    def get_system_settings(self) -> Dict[str, Any]:
        """Returns the current persisted runtime system settings (readable by app)."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT max_upload_mb, ocr_dpi, max_concurrent_jobs, chunk_workers,
                       allow_registration, allow_online_ai, retention_days,
                       allowed_signup_domains, enable_pii_redaction, updated_by, updated_at
                FROM system_settings
                WHERE id = 1
                LIMIT 1
                """
            ).fetchone()
            if row is None:
                return dict(DEFAULT_SYSTEM_SETTINGS)
            allow_reg = bool(row["allow_registration"])
            return {
                "max_upload_mb": int(row["max_upload_mb"]),
                "ocr_dpi": int(row["ocr_dpi"]),
                "max_concurrent_jobs": int(row["max_concurrent_jobs"]),
                "chunk_workers": int(row["chunk_workers"]),
                "allow_registration": allow_reg,
                "allow_self_registration": allow_reg,
                "allow_online_ai": bool(row["allow_online_ai"]),
                "retention_days": int(row["retention_days"]),
                "allowed_signup_domains": str(row["allowed_signup_domains"] or ""),
                "enable_pii_redaction": bool(row["enable_pii_redaction"]),
                "updated_by": row["updated_by"],
                "updated_at": row["updated_at"],
            }

    def get_module_config(self, module_key: str, *, default_enabled: bool = True) -> Dict[str, Any]:
        """Returns global SystemModuleConfig record for `module_key`."""
        clean_key = str(module_key or "").strip().lower()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT module_key, is_enabled, updated_by, updated_at FROM system_module_config WHERE module_key = ?",
                (clean_key,),
            ).fetchone()
            if row is None:
                return {
                    "module_key": clean_key,
                    "is_enabled": bool(default_enabled),
                    "updated_by": "default",
                    "updated_at": "",
                }
            return {
                "module_key": row["module_key"],
                "is_enabled": bool(row["is_enabled"]),
                "updated_by": row["updated_by"],
                "updated_at": row["updated_at"],
            }

    def set_module_enabled(
        self,
        actor: AuthenticatedUser,
        module_key: str,
        is_enabled: bool,
    ) -> Dict[str, Any]:
        """Admin-only toggle for optional feature modules (zero data loss when OFF)."""
        admin = require_admin(actor)
        clean_key = str(module_key or "").strip().lower()
        if not clean_key:
            raise AuthError("module_key is required.")
        now_s = _iso_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO system_module_config (module_key, is_enabled, updated_by, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(module_key) DO UPDATE SET
                    is_enabled = excluded.is_enabled,
                    updated_by = excluded.updated_by,
                    updated_at = excluded.updated_at
                """,
                (clean_key, 1 if is_enabled else 0, admin.username or admin.user_id, now_s),
            )
        self.log_event(
            tenant_id=admin.tenant_id,
            user_id=admin.user_id,
            event_type="module_toggle",
            outcome="success",
            details={"module_key": clean_key, "is_enabled": bool(is_enabled)},
        )
        return self.get_module_config(clean_key)

    def set_tenant_module_override(
        self,
        actor: AuthenticatedUser,
        tenant_id: str,
        module_key: str,
        is_enabled: Optional[bool],
    ) -> None:
        """Admin-only per-workspace override for a module (`None` removes override)."""
        admin = require_admin(actor)
        clean_key = str(module_key or "").strip().lower()
        clean_tid = str(tenant_id or "").strip()
        if not clean_key or not clean_tid:
            raise AuthError("tenant_id and module_key are required.")
        now_s = _iso_now()
        with self._connect() as conn:
            if is_enabled is None:
                conn.execute(
                    "DELETE FROM tenant_module_overrides WHERE tenant_id = ? AND module_key = ?",
                    (clean_tid, clean_key),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO tenant_module_overrides (tenant_id, module_key, is_enabled, updated_by, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(tenant_id, module_key) DO UPDATE SET
                        is_enabled = excluded.is_enabled,
                        updated_by = excluded.updated_by,
                        updated_at = excluded.updated_at
                    """,
                    (clean_tid, clean_key, 1 if is_enabled else 0, admin.username or admin.user_id, now_s),
                )
        self.log_event(
            tenant_id=admin.tenant_id,
            user_id=admin.user_id,
            event_type="tenant_module_override",
            outcome="success",
            details={"target_tenant_id": clean_tid, "module_key": clean_key, "is_enabled": is_enabled},
        )

    def list_tenant_module_overrides(self, module_key: str) -> List[Dict[str, Any]]:
        clean_key = str(module_key or "").strip().lower()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT tenant_id, module_key, is_enabled, updated_by, updated_at "
                "FROM tenant_module_overrides WHERE module_key = ? ORDER BY tenant_id ASC",
                (clean_key,),
            ).fetchall()
            return [
                {
                    "tenant_id": r["tenant_id"],
                    "module_key": r["module_key"],
                    "is_enabled": bool(r["is_enabled"]),
                    "updated_by": r["updated_by"],
                    "updated_at": r["updated_at"],
                }
                for r in rows
            ]

    def is_module_enabled(
        self,
        module_key: str,
        *,
        tenant_id: Optional[str] = None,
        default_enabled: bool = True,
    ) -> bool:
        """Evaluates effective module flag: per-tenant override -> global flag -> default."""
        clean_key = str(module_key or "").strip().lower()
        with self._connect() as conn:
            if tenant_id:
                ov = conn.execute(
                    "SELECT is_enabled FROM tenant_module_overrides WHERE tenant_id = ? AND module_key = ?",
                    (str(tenant_id).strip(), clean_key),
                ).fetchone()
                if ov is not None:
                    return bool(ov["is_enabled"])
            row = conn.execute(
                "SELECT is_enabled FROM system_module_config WHERE module_key = ?",
                (clean_key,),
            ).fetchone()
            if row is not None:
                return bool(row["is_enabled"])
        return bool(default_enabled)

    def update_system_settings(
        self,
        actor: AuthenticatedUser,
        updates: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Admin-only update of runtime governance settings persisted to SQLite."""
        admin = require_admin(actor)
        current = self.get_system_settings()
        if "allow_self_registration" in updates:
            allow_reg_val = bool(updates["allow_self_registration"])
        else:
            allow_reg_val = bool(updates.get("allow_registration", current["allow_registration"]))
        clean_domains = ",".join(
            parse_allowed_domains(str(updates.get("allowed_signup_domains", current.get("allowed_signup_domains", ""))))
        )
        new_cfg = {
            "max_upload_mb": max(5, min(500, int(updates.get("max_upload_mb", current["max_upload_mb"])))),
            "ocr_dpi": max(72, min(400, int(updates.get("ocr_dpi", current["ocr_dpi"])))),
            "max_concurrent_jobs": max(1, min(8, int(updates.get("max_concurrent_jobs", current["max_concurrent_jobs"])))),
            "chunk_workers": max(1, min(4, int(updates.get("chunk_workers", current["chunk_workers"])))),
            "allow_registration": allow_reg_val,
            "allow_self_registration": allow_reg_val,
            "allow_online_ai": bool(updates.get("allow_online_ai", current["allow_online_ai"])),
            "retention_days": max(1, min(365, int(updates.get("retention_days", current["retention_days"])))),
            "allowed_signup_domains": clean_domains,
            "enable_pii_redaction": bool(updates.get("enable_pii_redaction", current.get("enable_pii_redaction", True))),
        }
        now_s = _iso_now()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE system_settings
                SET max_upload_mb = ?,
                    ocr_dpi = ?,
                    max_concurrent_jobs = ?,
                    chunk_workers = ?,
                    allow_registration = ?,
                    allow_online_ai = ?,
                    retention_days = ?,
                    allowed_signup_domains = ?,
                    enable_pii_redaction = ?,
                    updated_by = ?,
                    updated_at = ?
                WHERE id = 1
                """,
                (
                    new_cfg["max_upload_mb"],
                    new_cfg["ocr_dpi"],
                    new_cfg["max_concurrent_jobs"],
                    new_cfg["chunk_workers"],
                    1 if new_cfg["allow_registration"] else 0,
                    1 if new_cfg["allow_online_ai"] else 0,
                    new_cfg["retention_days"],
                    new_cfg["allowed_signup_domains"],
                    1 if new_cfg["enable_pii_redaction"] else 0,
                    admin.user_id,
                    now_s,
                ),
            )
        self.log_event(
            tenant_id=admin.tenant_id,
            user_id=admin.user_id,
            event_type="governance.settings_updated",
            outcome="success",
            details=new_cfg,
        )
        return self.get_system_settings()

    def list_all_users(self, actor: AuthenticatedUser) -> List[Dict[str, Any]]:
        """Admin-only list of all users (never returns `password_hash`)."""
        require_admin(actor)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, tenant_id, username, email, full_name, role, is_active,
                       email_verified, auth_provider, failed_login_attempts,
                       locked_until, created_at, last_login_at
                FROM users
                ORDER BY created_at ASC
                """
            ).fetchall()
            out: List[Dict[str, Any]] = []
            now_ts = time.time()
            for r in rows:
                d = dict(r)
                d["is_active"] = bool(d["is_active"])
                d["email_verified"] = bool(d["email_verified"])
                d["is_locked"] = bool(d["locked_until"] and float(d["locked_until"]) > now_ts)
                out.append(d)
            return out

    def set_user_role(
        self,
        actor: AuthenticatedUser,
        target_user_id: str,
        new_role: str,
    ) -> Dict[str, Any]:
        """Admin-only role assignment; strictly prevents demoting the last active admin."""
        admin = require_admin(actor)
        clean_role = (new_role or "").strip().lower()
        if clean_role not in ("admin", "member", "clerk"):
            raise AuthError("Role must be 'admin', 'member', or 'clerk'.")

        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, tenant_id, username, role, is_active FROM users WHERE id = ? LIMIT 1",
                (target_user_id,),
            ).fetchone()
            if row is None:
                raise AuthError("Target user not found.")
            if row["role"] == "admin" and clean_role != "admin":
                active_admins = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM users WHERE role = 'admin' AND is_active = 1"
                    ).fetchone()[0]
                )
                if active_admins <= 1:
                    raise LastAdminProtectionError("Cannot demote the last remaining active administrator.")
            conn.execute(
                "UPDATE users SET role = ? WHERE id = ?",
                (clean_role, target_user_id),
            )
            updated = dict(row)
            updated["role"] = clean_role

        self.log_event(
            tenant_id=admin.tenant_id,
            user_id=admin.user_id,
            event_type="governance.user_role_changed",
            outcome="success",
            details={"target_user_id": target_user_id, "new_role": clean_role},
        )
        return updated

    def set_user_active(
        self,
        actor: AuthenticatedUser,
        target_user_id: str,
        is_active: bool,
    ) -> Dict[str, Any]:
        """
        Admin-only user activation/deactivation.
        Prevents deactivating the last active admin and revokes active sessions on deactivation.
        """
        admin = require_admin(actor)
        active_flag = 1 if is_active else 0

        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, tenant_id, username, role, is_active FROM users WHERE id = ? LIMIT 1",
                (target_user_id,),
            ).fetchone()
            if row is None:
                raise AuthError("Target user not found.")
            if not is_active and row["role"] == "admin" and int(row["is_active"]) == 1:
                active_admins = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM users WHERE role = 'admin' AND is_active = 1"
                    ).fetchone()[0]
                )
                if active_admins <= 1:
                    raise LastAdminProtectionError("Cannot deactivate the last remaining active administrator.")
            conn.execute(
                "UPDATE users SET is_active = ? WHERE id = ?",
                (active_flag, target_user_id),
            )
            if not is_active:
                conn.execute(
                    "UPDATE sessions SET revoked_at = ? WHERE user_id = ? AND revoked_at IS NULL",
                    (time.time(), target_user_id),
                )
            updated = dict(row)
            updated["is_active"] = bool(is_active)

        self.log_event(
            tenant_id=admin.tenant_id,
            user_id=admin.user_id,
            event_type="governance.user_status_changed",
            outcome="success",
            details={"target_user_id": target_user_id, "is_active": bool(is_active)},
        )
        return updated

    def unlock_user(
        self,
        actor: AuthenticatedUser,
        target_user_id: str,
    ) -> Dict[str, Any]:
        """Admin-only account unlock (clears failed login lockout counters)."""
        admin = require_admin(actor)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, tenant_id, username FROM users WHERE id = ? LIMIT 1",
                (target_user_id,),
            ).fetchone()
            if row is None:
                raise AuthError("Target user not found.")
            conn.execute(
                "UPDATE users SET failed_login_attempts = 0, locked_until = NULL WHERE id = ?",
                (target_user_id,),
            )
            updated = dict(row)

        self.log_event(
            tenant_id=admin.tenant_id,
            user_id=admin.user_id,
            event_type="governance.user_unlocked",
            outcome="success",
            details={"target_user_id": target_user_id},
        )
        return updated

    def list_all_audit_events(
        self,
        actor: AuthenticatedUser,
        *,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """Admin-only metadata-only audit log viewer across all tenants."""
        require_admin(actor)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, tenant_id, user_id, job_id, event_type, outcome, details_json, created_at
                FROM audit_logs
                ORDER BY id DESC
                LIMIT ?
                """,
                (max(1, min(500, int(limit))),),
            ).fetchall()
            return [dict(r) for r in rows]

    def clear_audit_events(self, actor: AuthenticatedUser) -> int:
        """Admin-only: clears old governance audit events and records a fresh accountability marker."""
        admin = require_admin(actor)
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM audit_logs")
            deleted = int(cur.rowcount or 0)
        self.log_event(
            tenant_id=admin.tenant_id,
            user_id=admin.user_id,
            event_type="governance.audit_log_cleared",
            outcome="success",
            details={"deleted_rows": deleted},
        )
        return deleted

    # ------------------------------------------------------------------
    # Phase 11: Email Verification (OTP) Onboarding & Google OAuth State
    # ------------------------------------------------------------------

    def register_pending_user(
        self,
        *,
        full_name: str,
        username: str,
        email: str,
        password: str,
        email_sender: Any,
    ) -> AuthenticatedUser:
        """
        Creates a new unverified, inactive `member` account (`is_active=0`, `email_verified=0`),
        generates a 6-digit OTP (stored ONLY as SHA-256 hash, 15-min TTL), and sends it via
        `email_sender.send_verification_code(...)`. Never issues a session token.
        """
        sys_cfg = self.get_system_settings()
        if not sys_cfg.get("allow_self_registration", True):
            raise AuthError("Self-registration is disabled by the administrator.")

        clean_user = (username or "").strip()
        clean_email = (email or "").strip().lower()
        clean_name = (full_name or clean_user).strip()[:120]

        if not _USERNAME_RE.fullmatch(clean_user):
            raise AuthError("Username must be 3–40 characters (letters, digits, '_', '-', '.').")
        if not _EMAIL_RE.fullmatch(clean_email):
            raise AuthError("Please enter a valid email address.")
        if not is_email_domain_allowed(clean_email, db_domains=sys_cfg.get("allowed_signup_domains", "")):
            raise AuthError("Email domain is not allowed for registration on this server.")

        pw_hash = hash_password(password)
        user_id = validate_identifier(f"usr_{uuid.uuid4().hex[:16]}", "user_id")
        tenant_id = validate_identifier(f"ten_{uuid.uuid4().hex[:16]}", "tenant_id")
        now_dt = _utc_now()
        now_iso = now_dt.isoformat()
        expires_iso = (now_dt + timedelta(minutes=OTP_TTL_MINUTES)).isoformat()

        code = f"{secrets.randbelow(1_000_000):06d}"
        code_hash = _hash_otp(code)

        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO users (
                        id, tenant_id, username, email, full_name, password_hash,
                        role, is_active, email_verified, auth_provider, failed_login_attempts, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 'member', 0, 0, 'local', 0, ?)
                    """,
                    (user_id, tenant_id, clean_user, clean_email, clean_name, pw_hash, now_iso),
                )
                conn.execute(
                    """
                    INSERT INTO email_verifications (
                        user_id, email, code_hash, expires_at, attempts, used_at, created_at
                    ) VALUES (?, ?, ?, ?, 0, NULL, ?)
                    """,
                    (user_id, clean_email, code_hash, expires_iso, now_iso),
                )
        except sqlite3.IntegrityError as exc:
            raise AuthError("An account with that username or email already exists.") from exc

        # Dispatch email outside the DB transaction; rollback user if delivery fails
        try:
            email_sender.send_verification_code(
                to_email=clean_email,
                full_name=clean_name,
                code=code,
                expires_minutes=OTP_TTL_MINUTES,
            )
        except Exception as exc:
            with self._connect() as conn:
                conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
            raise AuthError(f"Could not deliver verification email: {exc}") from exc

        self.log_event(
            tenant_id=tenant_id,
            user_id=user_id,
            event_type="user_registered_pending_verification",
            outcome="success",
            details={"auth_provider": "local"},
        )
        return AuthenticatedUser(
            user_id=user_id,
            tenant_id=tenant_id,
            username=clean_user,
            email=clean_email,
            full_name=clean_name,
            role="member",
        )

    def resend_verification_code(
        self,
        *,
        email: str,
        email_sender: Any,
        cooldown_seconds: int = OTP_RESEND_COOLDOWN_SECONDS,
    ) -> None:
        """
        Re-issues a fresh 6-digit OTP for an unverified account, enforcing a 60-second
        cooldown and invalidating all previous unused codes for that user.
        """
        clean_email = (email or "").strip().lower()
        if not clean_email or not _EMAIL_RE.fullmatch(clean_email):
            raise AuthError("Please enter a valid email address.")

        now_dt = _utc_now()
        now_iso = now_dt.isoformat()
        expires_iso = (now_dt + timedelta(minutes=OTP_TTL_MINUTES)).isoformat()
        code = f"{secrets.randbelow(1_000_000):06d}"
        code_hash = _hash_otp(code)

        user_id = ""
        tenant_id = ""
        full_name = ""

        with self._connect() as conn:
            u_row = conn.execute(
                """
                SELECT id, tenant_id, full_name, email_verified
                FROM users
                WHERE email = ? COLLATE NOCASE
                LIMIT 1
                """,
                (clean_email,),
            ).fetchone()
            if u_row is None:
                raise AuthError("No pending account found for that email address.")
            if int(u_row["email_verified"] or 0) == 1:
                raise AuthError("This email address is already verified. You can sign in directly.")

            last_row = conn.execute(
                """
                SELECT created_at
                FROM email_verifications
                WHERE user_id = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (u_row["id"],),
            ).fetchone()
            if last_row is not None and cooldown_seconds > 0:
                try:
                    last_dt = datetime.fromisoformat(last_row["created_at"])
                    elapsed = (now_dt - last_dt).total_seconds()
                    if elapsed < cooldown_seconds:
                        wait_s = max(1, int(cooldown_seconds - elapsed))
                        raise AuthError(f"Please wait {wait_s}s before requesting a new verification code.")
                except ValueError:
                    pass

            # Invalidate prior unused codes and insert fresh code
            conn.execute(
                "UPDATE email_verifications SET used_at = ? WHERE user_id = ? AND used_at IS NULL",
                (now_iso, u_row["id"]),
            )
            conn.execute(
                """
                INSERT INTO email_verifications (
                    user_id, email, code_hash, expires_at, attempts, used_at, created_at
                ) VALUES (?, ?, ?, ?, 0, NULL, ?)
                """,
                (u_row["id"], clean_email, code_hash, expires_iso, now_iso),
            )
            user_id = u_row["id"]
            tenant_id = u_row["tenant_id"]
            full_name = u_row["full_name"]

        email_sender.send_verification_code(
            to_email=clean_email,
            full_name=full_name,
            code=code,
            expires_minutes=OTP_TTL_MINUTES,
        )
        self.log_event(
            tenant_id=tenant_id,
            user_id=user_id,
            event_type="user_verification_code_resent",
            outcome="success",
            details={},
        )

    def verify_email_code(self, *, email: str, code: str) -> AuthenticatedUser:
        """
        Verifies a 6-digit OTP code in constant time (`hmac.compare_digest`), enforces
        expiration, single-use, and max 5 failed attempts, then activates the account.
        """
        clean_email = (email or "").strip().lower()
        clean_code = (code or "").strip()
        if not clean_email or not clean_code:
            raise AuthError("Email and 6-digit verification code are required.")

        now_dt = _utc_now()
        now_iso = now_dt.isoformat()
        err_msg: Optional[str] = None
        verified_user: Optional[AuthenticatedUser] = None

        with self._connect() as conn:
            v_row = conn.execute(
                """
                SELECT ev.id AS verif_id, ev.user_id, ev.code_hash, ev.expires_at, ev.attempts,
                       u.tenant_id, u.username, u.email, u.full_name, u.role
                FROM email_verifications ev
                JOIN users u ON u.id = ev.user_id
                WHERE ev.email = ? COLLATE NOCASE AND ev.used_at IS NULL
                ORDER BY ev.id DESC
                LIMIT 1
                """,
                (clean_email,),
            ).fetchone()

            if v_row is None:
                err_msg = "No active verification code found. Please request a new code."
            else:
                try:
                    exp_dt = datetime.fromisoformat(v_row["expires_at"])
                except ValueError:
                    exp_dt = now_dt - timedelta(seconds=1)

                if now_dt > exp_dt:
                    conn.execute(
                        "UPDATE email_verifications SET used_at = ? WHERE id = ?",
                        (now_iso, v_row["verif_id"]),
                    )
                    err_msg = "Verification code has expired. Please request a new code."
                elif int(v_row["attempts"] or 0) >= OTP_MAX_ATTEMPTS:
                    conn.execute(
                        "UPDATE email_verifications SET used_at = ? WHERE id = ?",
                        (now_iso, v_row["verif_id"]),
                    )
                    err_msg = "Too many failed attempts. This verification code is invalidated; please request a new code."
                elif not hmac.compare_digest(_hash_otp(clean_code), v_row["code_hash"]):
                    new_attempts = int(v_row["attempts"] or 0) + 1
                    if new_attempts >= OTP_MAX_ATTEMPTS:
                        conn.execute(
                            "UPDATE email_verifications SET attempts = ?, used_at = ? WHERE id = ?",
                            (new_attempts, now_iso, v_row["verif_id"]),
                        )
                        err_msg = "Invalid verification code. Maximum attempts reached; please request a new code."
                    else:
                        conn.execute(
                            "UPDATE email_verifications SET attempts = ? WHERE id = ?",
                            (new_attempts, v_row["verif_id"]),
                        )
                        err_msg = f"Invalid verification code ({OTP_MAX_ATTEMPTS - new_attempts} attempt(s) remaining)."
                else:
                    conn.execute(
                        "UPDATE email_verifications SET used_at = ? WHERE id = ?",
                        (now_iso, v_row["verif_id"]),
                    )
                    conn.execute(
                        "UPDATE users SET email_verified = 1, is_active = 1 WHERE id = ?",
                        (v_row["user_id"],),
                    )
                    conn.execute(
                        """
                        INSERT INTO audit_logs (tenant_id, user_id, event_type, outcome, details_json, created_at)
                        VALUES (?, ?, 'user_email_verified', 'success', '{}', ?)
                        """,
                        (v_row["tenant_id"], v_row["user_id"], now_iso),
                    )
                    verified_user = AuthenticatedUser(
                        user_id=v_row["user_id"],
                        tenant_id=v_row["tenant_id"],
                        username=v_row["username"],
                        email=v_row["email"],
                        full_name=v_row["full_name"],
                        role=v_row["role"],
                    )

        if err_msg is not None or verified_user is None:
            raise AuthError(err_msg or "Verification failed.")
        return verified_user

    def store_oauth_state(
        self,
        state_hash: str,
        code_verifier: str,
        *,
        ttl_minutes: int = 10,
    ) -> None:
        expires_iso = (_utc_now() + timedelta(minutes=max(1, int(ttl_minutes)))).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO oauth_states (state_hash, code_verifier, expires_at, used_at)
                VALUES (?, ?, ?, NULL)
                """,
                (state_hash, code_verifier, expires_iso),
            )

    def consume_oauth_state(self, state_hash: str) -> Optional[str]:
        """Atomically validates and consumes a single-use OAuth CSRF/PKCE state."""
        if not state_hash:
            return None
        now_dt = _utc_now()
        now_iso = now_dt.isoformat()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT state_hash, code_verifier, expires_at, used_at
                FROM oauth_states
                WHERE state_hash = ?
                LIMIT 1
                """,
                (state_hash,),
            ).fetchone()
            if row is None or row["used_at"] is not None:
                return None
            try:
                exp_dt = datetime.fromisoformat(row["expires_at"])
            except ValueError:
                return None
            if now_dt > exp_dt:
                conn.execute("UPDATE oauth_states SET used_at = ? WHERE state_hash = ?", (now_iso, state_hash))
                return None
            cur = conn.execute(
                "UPDATE oauth_states SET used_at = ? WHERE state_hash = ? AND used_at IS NULL",
                (now_iso, state_hash),
            )
            if cur.rowcount != 1:
                return None
            return str(row["code_verifier"])

    def upsert_google_user(
        self,
        *,
        google_sub: str,
        email: str,
        full_name: str = "",
    ) -> AuthenticatedUser:
        """
        Finds an existing user by `google_sub` or verified `email` (linking `google_sub`),
        or auto-provisions a new verified `member` account (`auth_provider='google'`).
        Enforces domain allowlist and blocks deactivated (`is_active == 0`) accounts.
        """
        clean_sub = (google_sub or "").strip()
        clean_email = (email or "").strip().lower()
        if not clean_sub or not clean_email or not _EMAIL_RE.fullmatch(clean_email):
            raise AuthError("Invalid Google identity claims.")

        sys_cfg = self.get_system_settings()
        if not is_email_domain_allowed(clean_email, db_domains=sys_cfg.get("allowed_signup_domains", "")):
            raise AuthError("Your Google email domain is not allowed on this server.")

        now_iso = _iso_now()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, tenant_id, username, email, full_name, role, is_active, google_sub
                FROM users
                WHERE google_sub = ? OR email = ? COLLATE NOCASE
                LIMIT 1
                """,
                (clean_sub, clean_email),
            ).fetchone()

            if row is not None:
                if not int(row["is_active"] or 0):
                    raise AuthError("This account has been deactivated by an administrator.")
                conn.execute(
                    """
                    UPDATE users
                    SET google_sub = COALESCE(google_sub, ?),
                        email_verified = 1,
                        last_login_at = ?
                    WHERE id = ?
                    """,
                    (clean_sub, now_iso, row["id"]),
                )
                user = AuthenticatedUser(
                    user_id=row["id"],
                    tenant_id=row["tenant_id"],
                    username=row["username"],
                    email=row["email"],
                    full_name=row["full_name"],
                    role=row["role"],
                )
            else:
                env_allows = os.environ.get("LOCALAI_ALLOW_REGISTRATION", "true").strip().lower()
                if not sys_cfg.get("allow_registration", True) or env_allows in ("0", "false", "no", "off"):
                    raise AuthError("Registration is closed. Ask an administrator to create your account.")
                # Auto-provision verified member user
                user_id = validate_identifier(f"usr_{uuid.uuid4().hex[:16]}", "user_id")
                tenant_id = validate_identifier(f"ten_{uuid.uuid4().hex[:16]}", "tenant_id")
                base_uname = re.sub(r"[^A-Za-z0-9_.-]", "_", clean_email.split("@", 1)[0])[:28] or "google_user"
                if len(base_uname) < 3:
                    base_uname = f"usr_{base_uname}"
                username = base_uname
                suffix = 0
                while conn.execute("SELECT 1 FROM users WHERE username = ? COLLATE NOCASE", (username,)).fetchone():
                    suffix += 1
                    username = f"{base_uname[:24]}_{suffix}"
                # Random unguessable password hash (Google users authenticate via OAuth)
                pw_hash = hash_password(secrets.token_urlsafe(24))
                clean_name = (full_name or username).strip()[:120]
                conn.execute(
                    """
                    INSERT INTO users (
                        id, tenant_id, username, email, full_name, password_hash,
                        role, is_active, email_verified, auth_provider, google_sub,
                        failed_login_attempts, created_at, last_login_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 'member', 1, 1, 'google', ?, 0, ?, ?)
                    """,
                    (user_id, tenant_id, username, clean_email, clean_name, pw_hash, clean_sub, now_iso, now_iso),
                )
                user = AuthenticatedUser(
                    user_id=user_id,
                    tenant_id=tenant_id,
                    username=username,
                    email=clean_email,
                    full_name=clean_name,
                    role="member",
                )

            conn.execute(
                """
                INSERT INTO audit_logs (tenant_id, user_id, event_type, outcome, details_json, created_at)
                VALUES (?, ?, 'google_oauth_login', 'success', '{}', ?)
                """,
                (user.tenant_id, user.user_id, now_iso),
            )
            return user

    def delete_job_for_tenant(self, tenant_id: str, job_id: str) -> bool:
        """Deletes a single job history record strictly scoped to `tenant_id`."""
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM jobs WHERE tenant_id = ? AND id = ?",
                (str(tenant_id), str(job_id)),
            )
            return int(cur.rowcount or 0) > 0

    def clear_jobs_for_tenant(self, tenant_id: str) -> int:
        """Deletes all job history records strictly scoped to `tenant_id`."""
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM jobs WHERE tenant_id = ?",
                (str(tenant_id),),
            )
            return int(cur.rowcount or 0)
