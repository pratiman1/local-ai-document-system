"""
tests/test_vault_crypto_hardening.py
------------------------------------
Admin vault + session-key hardening:
  * server mode refuses the stdlib HMAC-CTR fallback
  * a lost master key is never silently replaced by a new one (would orphan every credential)
  * race-free, 0600-from-birth key creation; truncated/empty key files are errors, not weak keys
  * legacy HMAC-CTR rows and legacy passphrase derivations are re-encrypted to AES-256-GCM
  * undecryptable credentials are logged loudly
"""

from __future__ import annotations

import base64
import hashlib
import logging
import os
import sqlite3
import stat
import threading
from pathlib import Path

import pytest

from services import admin_vault as av
from services.admin_vault import (
    AdminCredentialVault,
    VaultCipher,
    VaultConfigurationError,
    resolve_master_keys,
    write_secret_file_exclusive,
)

pytestmark = pytest.mark.skipif(av._AESGCM is None, reason="requires the `cryptography` package")

ADMIN = {"user_id": "admin1", "role": "admin"}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in ("VAULT_MASTER_KEY", "LOCALAI_VAULT_KEY_PATH", "LOCALAI_VAULT_ALLOW_NEW_KEY",
                 "LOCALAI_ALLOW_STDLIB_VAULT", "APP_EXECUTION_MODE"):
        monkeypatch.delenv(name, raising=False)


def _raw(db: Path, key_name: str) -> str:
    conn = sqlite3.connect(str(db))
    try:
        return conn.execute("SELECT encrypted_value FROM admin_credential_vault WHERE key_name=?", (key_name,)).fetchone()[0]
    finally:
        conn.close()


def _set_raw(db: Path, key_name: str, value: str) -> None:
    conn = sqlite3.connect(str(db))
    try:
        conn.execute("UPDATE admin_credential_vault SET encrypted_value=? WHERE key_name=?", (value, key_name))
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------- server mode / backend
def test_server_mode_refuses_stdlib_fallback_but_desktop_and_override_allow_it(tmp_path, monkeypatch):
    monkeypatch.setattr(av, "_AESGCM", None)
    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    with pytest.raises(VaultConfigurationError, match="cryptography"):
        AdminCredentialVault(db_path=tmp_path / "v.db", master_key_path=tmp_path / "k")
    monkeypatch.setenv("LOCALAI_ALLOW_STDLIB_VAULT", "1")
    assert AdminCredentialVault(db_path=tmp_path / "v.db", master_key_path=tmp_path / "k").encryption_backend == "hmac-sha256-ctr"
    monkeypatch.delenv("LOCALAI_ALLOW_STDLIB_VAULT")
    monkeypatch.setenv("APP_EXECUTION_MODE", "desktop")
    assert AdminCredentialVault(db_path=tmp_path / "v2.db", master_key_path=tmp_path / "k2").encryption_backend == "hmac-sha256-ctr"


# ---------------------------------------------------------------- key-loss guard
def test_lost_key_file_is_an_error_not_a_silent_new_key(tmp_path):
    db, key = tmp_path / "v.db", tmp_path / "keys" / "vault.master.key"
    vault = AdminCredentialVault(db_path=db, master_key_path=key)
    vault.save_credential(ADMIN, key_name="do_model_access_key", value="sk-live-abcdef123456")
    key.unlink()
    with pytest.raises(VaultConfigurationError, match="permanently unreadable"):
        AdminCredentialVault(db_path=db, master_key_path=key)
    assert not key.exists()  # nothing was minted


def test_new_key_allowed_for_empty_vault_and_with_explicit_override(tmp_path, monkeypatch):
    db, key = tmp_path / "v.db", tmp_path / "k"
    AdminCredentialVault(db_path=db, master_key_path=key)  # fresh vault: creating a key is fine
    assert key.is_file()
    v = AdminCredentialVault(db_path=db, master_key_path=key)
    v.save_credential(ADMIN, key_name="do_model_access_key", value="sk-live-abcdef123456")
    key.unlink()
    monkeypatch.setenv("LOCALAI_VAULT_ALLOW_NEW_KEY", "1")
    v2 = AdminCredentialVault(db_path=db, master_key_path=key)
    assert key.is_file()
    assert v2.get_internal_record("do_model_access_key")["value"] == ""  # old data is gone, and now says so


@pytest.mark.parametrize("content", ["", "AAAA", "not base64 !!!"])
def test_empty_truncated_or_corrupt_key_file_is_rejected_and_left_untouched(tmp_path, content):
    key = tmp_path / "k"
    key.write_text(content)
    with pytest.raises(VaultConfigurationError):
        resolve_master_keys(key)
    assert key.read_text() == content


# ---------------------------------------------------------------- race-free creation
def test_concurrent_bootstrap_yields_one_key_with_0600(tmp_path):
    key = tmp_path / "keys" / "vault.master.key"
    n = 12
    barrier = threading.Barrier(n)
    results: list = []
    errors: list = []

    def work():
        try:
            barrier.wait()
            results.append(resolve_master_keys(key)[0])
        except Exception as exc:  # pragma: no cover - failure path
            errors.append(exc)

    threads = [threading.Thread(target=work) for _ in range(n)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors
    assert len(results) == n and len(set(results)) == 1
    assert stat.S_IMODE(os.stat(key).st_mode) == 0o600
    assert not [p for p in key.parent.iterdir() if p.name.endswith(".tmp")]


def test_write_secret_file_exclusive_never_overwrites(tmp_path):
    target = tmp_path / "s"
    assert write_secret_file_exclusive(target, b"first") is True
    assert write_secret_file_exclusive(target, b"second") is False
    assert target.read_bytes() == b"first"
    assert stat.S_IMODE(os.stat(target).st_mode) == 0o600


# ---------------------------------------------------------------- legacy migration
def test_legacy_hmac_ctr_rows_are_reencrypted_to_aesgcm_on_load(tmp_path, monkeypatch):
    db, key = tmp_path / "v.db", tmp_path / "k"
    real = av._AESGCM
    monkeypatch.setattr(av, "_AESGCM", None)
    legacy_vault = AdminCredentialVault(db_path=db, master_key_path=key)
    legacy_vault.save_credential(ADMIN, key_name="do_model_access_key", value="sk-live-abcdef123456")
    assert _raw(db, "do_model_access_key").startswith("v1:hmac_ctr:")

    monkeypatch.setattr(av, "_AESGCM", real)
    upgraded = AdminCredentialVault(db_path=db, master_key_path=key)
    assert _raw(db, "do_model_access_key").startswith("v1:aesgcm:")
    assert upgraded.get_internal_record("do_model_access_key")["value"] == "sk-live-abcdef123456"
    conn = sqlite3.connect(str(db))
    try:
        assert conn.execute("SELECT COUNT(*) FROM vault_audit_log WHERE action='VAULT_REENCRYPTED_AESGCM'").fetchone()[0] == 1
    finally:
        conn.close()
    before = _raw(db, "do_model_access_key")
    AdminCredentialVault(db_path=db, master_key_path=key)  # idempotent: nothing left to migrate
    assert _raw(db, "do_model_access_key") == before


# ---------------------------------------------------------------- passphrase handling
def test_passphrase_uses_pbkdf2_and_legacy_sha256_data_is_migrated(tmp_path, monkeypatch):
    passphrase = "correct horse battery staple"
    monkeypatch.setenv("VAULT_MASTER_KEY", passphrase)
    primary, legacy, source = resolve_master_keys(tmp_path / "unused")
    assert source == "env"
    assert primary != hashlib.sha256(passphrase.encode()).digest()
    assert hashlib.sha256(passphrase.encode()).digest() in legacy

    db = tmp_path / "v.db"
    vault = AdminCredentialVault(db_path=db, master_key_path=tmp_path / "unused")
    vault.save_credential(ADMIN, key_name="do_model_access_key", value="sk-live-abcdef123456")
    # simulate a row written before the hardening (single SHA-256 derivation)
    old_cipher = VaultCipher(hashlib.sha256(passphrase.encode()).digest())
    _set_raw(db, "do_model_access_key", old_cipher.encrypt("sk-live-abcdef123456", aad="do_model_access_key"))

    reopened = AdminCredentialVault(db_path=db, master_key_path=tmp_path / "unused")
    assert reopened.get_internal_record("do_model_access_key")["value"] == "sk-live-abcdef123456"
    # now readable by the new key alone, i.e. it was re-encrypted
    VaultCipher(primary).decrypt(_raw(db, "do_model_access_key"), aad="do_model_access_key")


def test_key_shaped_env_value_is_used_directly(tmp_path, monkeypatch):
    raw = bytes(range(32))
    monkeypatch.setenv("VAULT_MASTER_KEY", base64.urlsafe_b64encode(raw).decode())
    primary, _legacy, source = resolve_master_keys(tmp_path / "unused")
    assert primary == raw and source == "env"


# ---------------------------------------------------------------- cipher + logging
def test_decrypt_ex_flags_upgrade_and_rejects_wrong_aad_or_tampering():
    c = VaultCipher(b"k" * 32)
    env = c.encrypt("secret-value", aad="a")
    assert c.decrypt_ex(env, aad="a") == ("secret-value", False)
    with pytest.raises(Exception):
        c.decrypt(env, aad="b")
    body = env.split(":", 2)[2]
    tampered = "v1:aesgcm:" + ("A" if body[0] != "A" else "B") + body[1:]
    with pytest.raises(Exception):
        c.decrypt(tampered, aad="a")
    other = VaultCipher(b"x" * 32, legacy_keys=[b"k" * 32])
    assert other.decrypt_ex(env, aad="a") == ("secret-value", True)  # readable via legacy key -> re-encrypt


def test_undecryptable_credential_is_logged_loudly_once(tmp_path, caplog):
    db, key = tmp_path / "v.db", tmp_path / "k"
    vault = AdminCredentialVault(db_path=db, master_key_path=key)
    vault.save_credential(ADMIN, key_name="do_model_access_key", value="sk-live-abcdef123456")
    _set_raw(db, "do_model_access_key", VaultCipher(b"z" * 32).encrypt("x", aad="do_model_access_key"))
    with caplog.at_level(logging.ERROR, logger="services.admin_vault"):
        assert vault.get_internal_record("do_model_access_key")["value"] == ""
        vault.get_internal_record("do_model_access_key")
    msgs = [r.getMessage() for r in caplog.records if "cannot be decrypted" in r.getMessage()]
    assert len(msgs) == 1 and "do_model_access_key" in msgs[0]
    assert "sk-live" not in caplog.text


# ---------------------------------------------------------------- session signing key
def test_session_hmac_key_is_created_0600_once_and_survives_concurrency(tmp_path):
    from web.session_persistence import get_or_create_session_hmac_key

    kp = tmp_path / "s" / ".session_hmac.key"
    n = 10
    barrier = threading.Barrier(n)
    out: list = []

    def work():
        barrier.wait()
        out.append(get_or_create_session_hmac_key(kp))

    ts = [threading.Thread(target=work) for _ in range(n)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(set(out)) == 1
    assert stat.S_IMODE(os.stat(kp).st_mode) == 0o600
    assert get_or_create_session_hmac_key(kp) == out[0]


def test_session_hmac_key_legacy_file_with_newline_keeps_same_key_and_truncated_is_replaced(tmp_path):
    from web.session_persistence import get_or_create_session_hmac_key

    kp = tmp_path / "k"
    kp.write_bytes(b"A" * 40 + b"\n")
    assert get_or_create_session_hmac_key(kp) == hashlib.sha256(b"A" * 40).digest()
    kp2 = tmp_path / "k2"
    kp2.write_bytes(b"short")
    k = get_or_create_session_hmac_key(kp2)
    assert len(k) == 32 and kp2.read_bytes() != b"short" and get_or_create_session_hmac_key(kp2) == k
