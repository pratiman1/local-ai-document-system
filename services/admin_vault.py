"""
services/admin_vault.py
-----------------------
Admin-Managed Encrypted Access Keys Vault (Zero-SSH Runtime Configuration).

Security & Hygiene Guarantees:
  1. Authenticated Encryption at Rest:
     - Uses AES-256-GCM (`cryptography.hazmat.primitives.ciphers.aead.AESGCM`) when installed.
     - Automatically falls back to 100% pure-Python stdlib Encrypt-then-MAC
       (`HKDF-SHA256` + 16-byte CSPRNG nonce + SHA-256 CTR stream + `HMAC-SHA256` tag)
       when `cryptography` is absent, with versioned ciphertext envelopes (`v1:aesgcm:` / `v1:hmac_ctr:`).
  2. Zero-SSH Master Key Bootstrapping:
     - Reads `VAULT_MASTER_KEY` from environment if set; otherwise generates a 256-bit
       key once on first boot and saves it outside the web root (`~/.localai_secrets/vault.master.key`
       or `LOCALAI_VAULT_KEY_PATH`) with strict `0600` permissions.
  3. Write-Only Masked API:
     - `list_masked_credentials()` NEVER returns plaintext or ciphertext; only `masked_preview`
       (e.g. `•••••••9a4f`), `is_configured`, `is_enabled`, and test metadata.
  4. Strict Admin-Only RBAC:
     - Every admin-facing method enforces `role == "admin"` (raises `PermissionError("403 Forbidden...")`).
  5. Log Redaction Guard:
     - `redact_secrets(text)` scrubs all active secret values before logging or displaying errors.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM as _AESGCM
except Exception:
    _AESGCM = None  # type: ignore[assignment]


DO_SPACES_REGIONS: Tuple[str, ...] = (
    "blr1", "sgp1", "nyc3", "sfo3", "ams3", "fra1", "lon1", "syd1",
)

DEFAULT_PROVIDER_PRIORITY: Tuple[str, ...] = (
    "do_inference",
    "ollama",
    "gemini",
    "openai",
    "bhashini",
    "human_only",
)

VAULT_KEY_SPECS: Dict[str, Dict[str, Any]] = {
    # Card 1: DigitalOcean Serverless Inference
    "do_model_access_key": {
        "category": "do_inference",
        "is_secret": True,
        "env_fallback": ("DO_MODEL_ACCESS_KEY", "DIGITALOCEAN_INFERENCE_API_KEY"),
        "default": "",
    },
    "do_base_url": {
        "category": "do_inference",
        "is_secret": False,
        "env_fallback": ("DO_INFERENCE_BASE_URL",),
        "default": "https://inference.do-ai.run/v1",
    },
    "do_polish_model": {
        "category": "do_inference",
        "is_secret": False,
        "env_fallback": ("DO_POLISH_MODEL",),
        "default": "",
    },
    "do_legal_model": {
        "category": "do_inference",
        "is_secret": False,
        "env_fallback": ("DO_LEGAL_MODEL",),
        "default": "",
    },
    # Card 2: DigitalOcean Spaces
    "do_spaces_access_key": {
        "category": "do_spaces",
        "is_secret": True,
        "env_fallback": ("DO_SPACES_ACCESS_KEY", "SPACES_ACCESS_KEY"),
        "default": "",
    },
    "do_spaces_secret_key": {
        "category": "do_spaces",
        "is_secret": True,
        "env_fallback": ("DO_SPACES_SECRET_KEY", "SPACES_SECRET_KEY"),
        "default": "",
    },
    "do_spaces_bucket": {
        "category": "do_spaces",
        "is_secret": False,
        "env_fallback": ("DO_SPACES_BUCKET",),
        "default": "",
    },
    "do_spaces_region": {
        "category": "do_spaces",
        "is_secret": False,
        "env_fallback": ("DO_SPACES_REGION",),
        "default": "blr1",
    },
    # Card 3: Local Ubuntu Ollama Subsystem
    "ollama_host_url": {
        "category": "ollama",
        "is_secret": False,
        "env_fallback": ("LOCALAI_LOCAL_LLM_URL",),
        "default": "http://127.0.0.1:11434",
    },
    "ollama_default_model": {
        "category": "ollama",
        "is_secret": False,
        "env_fallback": ("LOCALAI_OLLAMA_MODEL",),
        "default": "qwen2.5:1.5b-instruct",
    },
    # Card 4: DigitalOcean Personal Access Token (Fallback Auth)
    "do_personal_access_token": {
        "category": "do_pat",
        "is_secret": True,
        "env_fallback": ("DIGITALOCEAN_ACCESS_TOKEN", "DO_PAT"),
        "default": "",
    },
    # Card 5: External AI / Translation Keys
    "gemini_api_key": {
        "category": "external_ai",
        "is_secret": True,
        "env_fallback": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "default": "",
    },
    "openai_api_key": {
        "category": "external_ai",
        "is_secret": True,
        "env_fallback": ("OPENAI_API_KEY",),
        "default": "",
    },
    "bhashini_api_key": {
        "category": "external_ai",
        "is_secret": True,
        "env_fallback": ("BHASHINI_API_KEY",),
        "default": "",
    },
    "bhashini_endpoint_url": {
        "category": "external_ai",
        "is_secret": False,
        "env_fallback": ("BHASHINI_ENDPOINT_URL",),
        "default": "",
    },
    "huggingface_token": {
        "category": "external_ai",
        "is_secret": True,
        "env_fallback": ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"),
        "default": "",
    },
    # Card 6: InvoiceFlow AI — Universal ERP Connector Secrets
    "erp_sap_secret": {
        "category": "invoiceflow_erp",
        "is_secret": True,
        "env_fallback": ("INVOICEFLOW_SAP_SECRET",),
        "default": "",
    },
    "erp_tally_secret": {
        "category": "invoiceflow_erp",
        "is_secret": True,
        "env_fallback": ("INVOICEFLOW_TALLY_SECRET",),
        "default": "",
    },
    "erp_webhook_secret": {
        "category": "invoiceflow_erp",
        "is_secret": True,
        "env_fallback": ("INVOICEFLOW_WEBHOOK_SECRET",),
        "default": "",
    },
    # Provider Priority Routing
    "provider_priority": {
        "category": "routing",
        "is_secret": False,
        "env_fallback": (),
        "default": json.dumps(list(DEFAULT_PROVIDER_PRIORITY)),
    },
}


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def mask_secret(raw: str) -> str:
    """Returns a non-reversible masked preview (e.g., `•••••••9a4f`)."""
    clean = (raw or "").strip()
    if not clean:
        return ""
    if len(clean) <= 4:
        return "••••"
    return f"•••••••{clean[-4:]}"


def _extract_actor_role_and_id(actor: Any) -> Tuple[str, str]:
    if actor is None:
        return "", ""
    if isinstance(actor, dict):
        return str(actor.get("role") or "").strip().lower(), str(actor.get("user_id") or actor.get("username") or "").strip()
    role = str(getattr(actor, "role", "") or "").strip().lower()
    uid = str(getattr(actor, "user_id", "") or getattr(actor, "username", "") or "").strip()
    return role, uid


def assert_vault_admin(actor: Any) -> str:
    """Enforces strict Admin-only RBAC on all vault operations (raises PermissionError 403)."""
    role, uid = _extract_actor_role_and_id(actor)
    if role != "admin":
        raise PermissionError("403 Forbidden: Administrator role is required to access or modify the Credential Vault.")
    return uid or "admin"


# ------------------------------------------------------------------
# Authenticated Encryption Engine (AES-256-GCM or Stdlib EtM-HMAC)
# ------------------------------------------------------------------

def _hkdf_sha256(master_key: bytes, salt: bytes, info: bytes, length: int = 32) -> bytes:
    prk = hmac.new(salt, master_key, hashlib.sha256).digest()
    out = b""
    prev = b""
    counter = 1
    while len(out) < length:
        prev = hmac.new(prk, prev + info + bytes([counter]), hashlib.sha256).digest()
        out += prev
        counter += 1
    return out[:length]


def _ctr_keystream(enc_key: bytes, nonce: bytes, length: int) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < length:
        block = hashlib.sha256(enc_key + nonce + counter.to_bytes(8, "big")).digest()
        out.extend(block)
        counter += 1
    return bytes(out[:length])


class VaultCipher:
    """Authenticated encryption wrapper supporting AES-256-GCM and zero-dependency stdlib EtM."""

    def __init__(self, master_key: bytes) -> None:
        if len(master_key) < 32:
            master_key = hashlib.sha256(master_key).digest()
        self._key = master_key[:32]

    @property
    def backend_name(self) -> str:
        return "aes-256-gcm" if _AESGCM is not None else "hmac-sha256-ctr"

    def encrypt(self, plaintext: str, aad: str = "") -> str:
        raw = (plaintext or "").encode("utf-8")
        aad_b = (aad or "").encode("utf-8")
        if _AESGCM is not None:
            nonce = secrets.token_bytes(12)
            ct = _AESGCM(self._key).encrypt(nonce, raw, aad_b)
            blob = base64.urlsafe_b64encode(nonce + ct).decode("ascii")
            return f"v1:aesgcm:{blob}"
        nonce = secrets.token_bytes(16)
        enc_key = _hkdf_sha256(self._key, nonce, b"localai-vault-enc", 32)
        mac_key = _hkdf_sha256(self._key, nonce, b"localai-vault-mac", 32)
        ks = _ctr_keystream(enc_key, nonce, len(raw))
        ct = bytes(a ^ b for a, b in zip(raw, ks))
        tag = hmac.new(mac_key, nonce + aad_b + ct, hashlib.sha256).digest()
        blob = base64.urlsafe_b64encode(nonce + tag + ct).decode("ascii")
        return f"v1:hmac_ctr:{blob}"

    def decrypt(self, envelope: str, aad: str = "") -> str:
        if not envelope:
            return ""
        aad_b = (aad or "").encode("utf-8")
        if envelope.startswith("v1:aesgcm:"):
            if _AESGCM is None:
                raise RuntimeError("Ciphertext requires `cryptography` package for AES-256-GCM decryption.")
            data = base64.urlsafe_b64decode(envelope[len("v1:aesgcm:"):].encode("ascii"))
            nonce, ct = data[:12], data[12:]
            return _AESGCM(self._key).decrypt(nonce, ct, aad_b).decode("utf-8")
        if envelope.startswith("v1:hmac_ctr:"):
            data = base64.urlsafe_b64decode(envelope[len("v1:hmac_ctr:"):].encode("ascii"))
            if len(data) < 48:
                raise ValueError("Corrupted vault ciphertext.")
            nonce, tag, ct = data[:16], data[16:48], data[48:]
            enc_key = _hkdf_sha256(self._key, nonce, b"localai-vault-enc", 32)
            mac_key = _hkdf_sha256(self._key, nonce, b"localai-vault-mac", 32)
            expected = hmac.new(mac_key, nonce + aad_b + ct, hashlib.sha256).digest()
            if not hmac.compare_digest(tag, expected):
                raise ValueError("Vault authentication tag verification failed.")
            ks = _ctr_keystream(enc_key, nonce, len(ct))
            return bytes(a ^ b for a, b in zip(ct, ks)).decode("utf-8")
        raise ValueError("Unsupported vault ciphertext envelope version.")


def load_or_bootstrap_master_key(key_file_path: Optional[Path] = None) -> Tuple[bytes, str]:
    """
    Zero-SSH Master Key bootstrapper:
      1. Uses `VAULT_MASTER_KEY` env var if set.
      2. Otherwise loads or generates a 256-bit key at `~/.localai_secrets/vault.master.key`
         (or `key_file_path` / `LOCALAI_VAULT_KEY_PATH`) with strict `0600` permissions.
    """
    env_key = (os.environ.get("VAULT_MASTER_KEY") or "").strip()
    if env_key:
        try:
            decoded = base64.urlsafe_b64decode(env_key.encode("ascii"))
            if len(decoded) >= 32:
                return decoded[:32], "env"
        except Exception:
            pass
        return hashlib.sha256(env_key.encode("utf-8")).digest(), "env"

    env_path = (os.environ.get("LOCALAI_VAULT_KEY_PATH") or "").strip()
    target = Path(key_file_path) if key_file_path is not None else (
        Path(env_path) if env_path else (Path.home() / ".localai_secrets" / "vault.master.key")
    )
    if target.is_file():
        raw_b64 = target.read_text(encoding="utf-8").strip()
        decoded = base64.urlsafe_b64decode(raw_b64.encode("ascii"))
        return decoded[:32], str(target)

    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(target.parent, 0o700)
    except OSError:
        pass
    new_key = secrets.token_bytes(32)
    encoded = base64.urlsafe_b64encode(new_key).decode("ascii")
    tmp = target.parent / f".{target.name}.{os.getpid()}.tmp"
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, encoded.encode("ascii"))
    finally:
        os.close(fd)
    os.replace(tmp, target)
    try:
        os.chmod(target, 0o600)
    except OSError:
        pass
    return new_key, str(target)


class AdminCredentialVault:
    """Thread-safe, Admin-RBAC-enforced, encrypted SQLite WAL Credential Vault."""

    def __init__(
        self,
        *,
        db_path: Optional[Path] = None,
        master_key_path: Optional[Path] = None,
    ) -> None:
        base_storage = Path(__file__).resolve().parents[1] / "storage"
        self.db_path = Path(db_path) if db_path is not None else (base_storage / "admin_vault.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        master_key, self._key_source = load_or_bootstrap_master_key(master_key_path)
        self._cipher = VaultCipher(master_key)
        self._lock = threading.RLock()
        self._init_schema()

    @property
    def encryption_backend(self) -> str:
        return self._cipher.backend_name

    @property
    def master_key_source(self) -> str:
        return self._key_source

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=10000;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS admin_credential_vault (
                    key_name          TEXT PRIMARY KEY,
                    category          TEXT NOT NULL,
                    encrypted_value   TEXT NOT NULL DEFAULT '',
                    is_secret         INTEGER NOT NULL DEFAULT 1,
                    masked_preview    TEXT NOT NULL DEFAULT '',
                    is_configured     INTEGER NOT NULL DEFAULT 0,
                    is_enabled        INTEGER NOT NULL DEFAULT 0,
                    metadata_json     TEXT NOT NULL DEFAULT '{}',
                    last_tested_at    TEXT NOT NULL DEFAULT '',
                    last_test_status  TEXT NOT NULL DEFAULT 'not_configured',
                    last_latency_ms   INTEGER,
                    last_error_msg    TEXT NOT NULL DEFAULT '',
                    updated_by        TEXT NOT NULL DEFAULT '',
                    updated_at        TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS vault_audit_log (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    admin_user_id   TEXT NOT NULL,
                    credential_key  TEXT NOT NULL,
                    action          TEXT NOT NULL,
                    status          TEXT NOT NULL DEFAULT 'ok',
                    created_at      TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_vault_audit_created
                    ON vault_audit_log (created_at DESC);
                """
            )

    def _audit(self, conn: sqlite3.Connection, admin_uid: str, key_name: str, action: str, status: str = "ok") -> None:
        conn.execute(
            """
            INSERT INTO vault_audit_log (admin_user_id, credential_key, action, status, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (admin_uid, key_name, action, status, _iso_now()),
        )

    def save_credential(
        self,
        actor: Any,
        *,
        key_name: str,
        value: str,
        is_enabled: Optional[bool] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Encrypts and stores a credential or config key (Admin-only). Returns masked record."""
        admin_uid = assert_vault_admin(actor)
        clean_key = str(key_name or "").strip()
        if clean_key not in VAULT_KEY_SPECS:
            raise ValueError(f"Unknown vault credential key: {clean_key}")
        spec = VAULT_KEY_SPECS[clean_key]
        clean_val = (value or "").strip()
        is_sec = bool(spec["is_secret"])
        now = _iso_now()

        with self._lock, self._connect() as conn:
            prev = conn.execute(
                "SELECT * FROM admin_credential_vault WHERE key_name = ?",
                (clean_key,),
            ).fetchone()
            prev_meta = json.loads(prev["metadata_json"]) if (prev and prev["metadata_json"]) else {}
            if metadata:
                prev_meta.update(metadata)
            enc_val = self._cipher.encrypt(clean_val, aad=clean_key) if clean_val else ""
            masked = mask_secret(clean_val) if (is_sec and clean_val) else clean_val
            configured = 1 if clean_val else 0
            enabled = int(is_enabled) if is_enabled is not None else (
                int(prev["is_enabled"]) if prev is not None else configured
            )
            conn.execute(
                """
                INSERT INTO admin_credential_vault (
                    key_name, category, encrypted_value, is_secret, masked_preview,
                    is_configured, is_enabled, metadata_json, last_test_status,
                    updated_by, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(key_name) DO UPDATE SET
                    encrypted_value = excluded.encrypted_value,
                    masked_preview = excluded.masked_preview,
                    is_configured = excluded.is_configured,
                    is_enabled = excluded.is_enabled,
                    metadata_json = excluded.metadata_json,
                    updated_by = excluded.updated_by,
                    updated_at = excluded.updated_at
                """,
                (
                    clean_key,
                    spec["category"],
                    enc_val,
                    1 if is_sec else 0,
                    masked,
                    configured,
                    enabled,
                    json.dumps(prev_meta, ensure_ascii=False, default=str),
                    "configured" if configured else "not_configured",
                    admin_uid,
                    now,
                ),
            )
            self._audit(conn, admin_uid, clean_key, "UPDATED", "ok")
            row = conn.execute(
                "SELECT * FROM admin_credential_vault WHERE key_name = ?",
                (clean_key,),
            ).fetchone()
            assert row is not None
            return self._row_to_masked(row)

    def clear_credential(self, actor: Any, *, key_name: str) -> Dict[str, Any]:
        """Wipes a stored credential cleanly and marks it Not Configured / Disabled (Admin-only)."""
        admin_uid = assert_vault_admin(actor)
        clean_key = str(key_name or "").strip()
        if clean_key not in VAULT_KEY_SPECS:
            raise ValueError(f"Unknown vault credential key: {clean_key}")
        spec = VAULT_KEY_SPECS[clean_key]
        now = _iso_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO admin_credential_vault (
                    key_name, category, encrypted_value, is_secret, masked_preview,
                    is_configured, is_enabled, metadata_json, last_tested_at,
                    last_test_status, last_latency_ms, last_error_msg, updated_by, updated_at
                ) VALUES (?, ?, '', ?, '', 0, 0, '{}', '', 'not_configured', NULL, '', ?, ?)
                ON CONFLICT(key_name) DO UPDATE SET
                    encrypted_value = '',
                    masked_preview = '',
                    is_configured = 0,
                    is_enabled = 0,
                    last_test_status = 'not_configured',
                    last_latency_ms = NULL,
                    last_error_msg = '',
                    updated_by = excluded.updated_by,
                    updated_at = excluded.updated_at
                """,
                (clean_key, spec["category"], 1 if spec["is_secret"] else 0, admin_uid, now),
            )
            self._audit(conn, admin_uid, clean_key, "CLEARED", "ok")
            row = conn.execute(
                "SELECT * FROM admin_credential_vault WHERE key_name = ?",
                (clean_key,),
            ).fetchone()
            assert row is not None
            return self._row_to_masked(row)

    def set_enabled(self, actor: Any, *, key_name: str, enabled: bool) -> Dict[str, Any]:
        """Toggles a credential/integration ON or OFF without deleting the stored secret."""
        admin_uid = assert_vault_admin(actor)
        clean_key = str(key_name or "").strip()
        if clean_key not in VAULT_KEY_SPECS:
            raise ValueError(f"Unknown vault credential key: {clean_key}")
        spec = VAULT_KEY_SPECS[clean_key]
        now = _iso_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO admin_credential_vault (
                    key_name, category, is_secret, is_enabled, updated_by, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(key_name) DO UPDATE SET
                    is_enabled = excluded.is_enabled,
                    updated_by = excluded.updated_by,
                    updated_at = excluded.updated_at
                """,
                (clean_key, spec["category"], 1 if spec["is_secret"] else 0, 1 if enabled else 0, admin_uid, now),
            )
            self._audit(conn, admin_uid, clean_key, "TOGGLED", "on" if enabled else "off")
            row = conn.execute(
                "SELECT * FROM admin_credential_vault WHERE key_name = ?",
                (clean_key,),
            ).fetchone()
            assert row is not None
            return self._row_to_masked(row)

    def record_test_result(
        self,
        actor: Any,
        *,
        key_name: str,
        status: str,
        latency_ms: Optional[int] = None,
        error_message: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Records a live connection test outcome (sanitized, never stores secrets)."""
        admin_uid = assert_vault_admin(actor)
        clean_key = str(key_name or "").strip()
        if clean_key not in VAULT_KEY_SPECS:
            raise ValueError(f"Unknown vault credential key: {clean_key}")
        spec = VAULT_KEY_SPECS[clean_key]
        now = _iso_now()
        safe_err = self.redact_secrets(error_message or "")[:300]
        with self._lock, self._connect() as conn:
            prev = conn.execute(
                "SELECT metadata_json FROM admin_credential_vault WHERE key_name = ?",
                (clean_key,),
            ).fetchone()
            prev_meta = json.loads(prev["metadata_json"]) if (prev and prev["metadata_json"]) else {}
            if metadata:
                prev_meta.update(metadata)
            conn.execute(
                """
                INSERT INTO admin_credential_vault (
                    key_name, category, is_secret, metadata_json, last_tested_at,
                    last_test_status, last_latency_ms, last_error_msg, updated_by, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(key_name) DO UPDATE SET
                    metadata_json = excluded.metadata_json,
                    last_tested_at = excluded.last_tested_at,
                    last_test_status = excluded.last_test_status,
                    last_latency_ms = excluded.last_latency_ms,
                    last_error_msg = excluded.last_error_msg,
                    updated_by = excluded.updated_by,
                    updated_at = excluded.updated_at
                """,
                (
                    clean_key,
                    spec["category"],
                    1 if spec["is_secret"] else 0,
                    json.dumps(prev_meta, ensure_ascii=False, default=str),
                    now,
                    status,
                    int(latency_ms) if latency_ms is not None else None,
                    safe_err,
                    admin_uid,
                    now,
                ),
            )
            self._audit(conn, admin_uid, clean_key, "TESTED", status)
            row = conn.execute(
                "SELECT * FROM admin_credential_vault WHERE key_name = ?",
                (clean_key,),
            ).fetchone()
            assert row is not None
            return self._row_to_masked(row)

    @staticmethod
    def _row_to_masked(row: sqlite3.Row) -> Dict[str, Any]:
        try:
            meta = json.loads(row["metadata_json"] or "{}")
        except Exception:
            meta = {}
        return {
            "key_name": row["key_name"],
            "category": row["category"],
            "is_secret": bool(row["is_secret"]),
            "is_configured": bool(row["is_configured"]),
            "masked_preview": row["masked_preview"],
            "is_enabled": bool(row["is_enabled"]),
            "metadata": meta,
            "last_tested_at": row["last_tested_at"],
            "last_test_status": row["last_test_status"],
            "last_latency_ms": row["last_latency_ms"],
            "last_error_msg": row["last_error_msg"],
            "updated_by": row["updated_by"],
            "updated_at": row["updated_at"],
        }

    def list_masked_credentials(self, actor: Any) -> Dict[str, Dict[str, Any]]:
        """Write-only masked view of all vault keys (Admin-only; zero plaintext ever returned)."""
        assert_vault_admin(actor)
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM admin_credential_vault").fetchall()
        by_key = {r["key_name"]: self._row_to_masked(r) for r in rows}
        out: Dict[str, Dict[str, Any]] = {}
        for k, spec in VAULT_KEY_SPECS.items():
            if k in by_key:
                out[k] = by_key[k]
            else:
                out[k] = {
                    "key_name": k,
                    "category": spec["category"],
                    "is_secret": bool(spec["is_secret"]),
                    "is_configured": False,
                    "masked_preview": "" if spec["is_secret"] else str(spec["default"]),
                    "is_enabled": False,
                    "metadata": {},
                    "last_tested_at": "",
                    "last_test_status": "not_configured",
                    "last_latency_ms": None,
                    "last_error_msg": "",
                    "updated_by": "",
                    "updated_at": "",
                }
        return out

    def list_audit_log(self, actor: Any, *, limit: int = 50) -> List[Dict[str, Any]]:
        """Metadata-only vault audit log (Admin-only)."""
        assert_vault_admin(actor)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, admin_user_id, credential_key, action, status, created_at FROM vault_audit_log ORDER BY id DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        return [dict(r) for r in rows]

    def clear_audit_log(self, actor: Any) -> int:
        """Admin-only: clears vault audit entries and leaves a single VAULT_AUDIT_CLEARED marker."""
        admin_uid = assert_vault_admin(actor)
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM vault_audit_log")
            deleted = int(cur.rowcount or 0)
            self._audit(conn, admin_uid, "vault_audit_log", "VAULT_AUDIT_CLEARED", f"deleted={deleted}")
        return deleted

    # ---- Backend-only internal decryption (never exposed to frontend) ----
    def get_internal_record(self, key_name: str) -> Optional[Dict[str, Any]]:
        """Backend-only decrypted read used exclusively by RuntimeSecretsService."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM admin_credential_vault WHERE key_name = ?",
                (key_name,),
            ).fetchone()
        if row is None:
            return None
        decrypted = ""
        if row["encrypted_value"]:
            try:
                decrypted = self._cipher.decrypt(row["encrypted_value"], aad=key_name)
            except Exception:
                decrypted = ""
        try:
            meta = json.loads(row["metadata_json"] or "{}")
        except Exception:
            meta = {}
        return {
            "key_name": row["key_name"],
            "value": decrypted,
            "is_configured": bool(row["is_configured"]),
            "is_enabled": bool(row["is_enabled"]),
            "metadata": meta,
            "last_test_status": row["last_test_status"],
            "last_latency_ms": row["last_latency_ms"],
        }

    def redact_secrets(self, text: str) -> str:
        """Scrubs every currently stored secret value from logs or error messages."""
        if not text:
            return ""
        redacted = str(text)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT key_name, encrypted_value FROM admin_credential_vault WHERE is_secret = 1 AND encrypted_value != ''"
            ).fetchall()
        for r in rows:
            try:
                sec = self._cipher.decrypt(r["encrypted_value"], aad=r["key_name"])
                if sec and len(sec) >= 6 and sec in redacted:
                    redacted = redacted.replace(sec, "[REDACTED_SECRET]")
            except Exception:
                continue
        redacted = re.sub(r"\bdo[po]_v1_[A-Za-z0-9_\-]{12,}\b", "[REDACTED_DO_TOKEN]", redacted)
        return redacted
