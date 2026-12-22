"""
tests/test_admin_vault_and_ai_polish.py
---------------------------------------
100% offline verification of:
  1. Encrypted AdminCredentialVault + Zero-SSH 0600 master key bootstrap + tamper rejection.
  2. Write-only masked API responses & log redaction (zero plaintext exposure).
  3. Strict Admin RBAC (403 Forbidden for non-admin / clerk roles).
  4. DigitalOcean Serverless Inference key save -> mocked `/v1/models` fetch -> immediate
     AI Polish dispatch with zero server restart and zero `.env` dependency.
  5. Clearing/disabling key immediately flips status to Offline and routes to Human Review.
  6. DigitalOcean Spaces AWS SigV4 signature + region endpoint + bucket test/upload/download.
  7. Ollama best-installed-model selector + Publishing Pipeline Human-Review escalation.
  8. 100% Headless AST guard (zero PySide6 / ui imports).
"""

from __future__ import annotations

import ast
import json
import os
import stat
from pathlib import Path
from typing import Any, Dict, Tuple

import pytest

from config.settings import get_allowed_ai_provider_hosts
from services.admin_vault import AdminCredentialVault, DO_SPACES_REGIONS, VaultCipher
from services.ollama_manager import select_best_installed_ollama_model, start_ollama, stop_ollama
from services.publishing_pipeline import run_literary_copy_editor_pass
from services.runtime_secrets import RuntimeSecretsService
from services.spaces_storage import build_sigv4_headers, derive_spaces_endpoint


ADMIN = {"user_id": "adm_001", "role": "admin"}
MEMBER = {"user_id": "usr_002", "role": "member"}
CLERK = {"user_id": "clk_003", "role": "clerk"}


def _make_service(tmp_path: Path) -> RuntimeSecretsService:
    vault = AdminCredentialVault(
        db_path=tmp_path / "admin_vault.db",
        master_key_path=tmp_path / "secrets" / "vault.master.key",
    )
    return RuntimeSecretsService(vault=vault)


def test_master_key_bootstrap_0600_and_tamper_detection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VAULT_MASTER_KEY", raising=False)
    key_file = tmp_path / "private_keys" / "vault.master.key"
    vault = AdminCredentialVault(db_path=tmp_path / "v.db", master_key_path=key_file)
    assert key_file.is_file()
    mode = stat.S_IMODE(os.stat(key_file).st_mode)
    assert mode == 0o600

    # Tampered ciphertext must fail authenticated decryption
    cipher = VaultCipher(b"0" * 32)
    enc = cipher.encrypt("super_secret_do_key_9a4f", aad="do_model_access_key")
    assert cipher.decrypt(enc, aad="do_model_access_key") == "super_secret_do_key_9a4f"
    with pytest.raises(Exception):
        cipher.decrypt(enc, aad="wrong_aad_key")
    assert vault.encryption_backend in ("aes-256-gcm", "hmac-sha256-ctr")


def test_write_only_masked_responses_and_log_redaction(tmp_path: Path) -> None:
    rts = _make_service(tmp_path)
    secret_val = "sk-do-live-9876543210abcdef9a4f"
    saved = rts.save_credential(ADMIN, key_name="do_model_access_key", value=secret_val, is_enabled=True)

    assert saved["is_configured"] is True
    assert saved["is_enabled"] is True
    assert saved["masked_preview"] == "•••••••9a4f"
    assert secret_val not in json.dumps(saved)

    all_masked = rts.list_masked(ADMIN)
    serialized = json.dumps(all_masked)
    assert secret_val not in serialized
    assert all_masked["do_model_access_key"]["masked_preview"] == "•••••••9a4f"

    audit = rts.list_audit(ADMIN)
    assert len(audit) >= 1
    assert secret_val not in json.dumps(audit)

    # Redaction guard scrubs secret from error strings
    dirty_log = f"Upstream error while sending Bearer {secret_val} to endpoint"
    clean_log = rts.vault.redact_secrets(dirty_log)
    assert secret_val not in clean_log
    assert "[REDACTED_SECRET]" in clean_log


def test_non_admin_receives_403_on_all_vault_and_ollama_controls(tmp_path: Path) -> None:
    rts = _make_service(tmp_path)
    for bad_actor in (MEMBER, CLERK, None):
        with pytest.raises(PermissionError, match="403 Forbidden"):
            rts.list_masked(bad_actor)
        with pytest.raises(PermissionError, match="403 Forbidden"):
            rts.save_credential(bad_actor, key_name="do_model_access_key", value="abc")
        with pytest.raises(PermissionError, match="403 Forbidden"):
            rts.clear_credential(bad_actor, key_name="do_model_access_key")
        with pytest.raises(PermissionError, match="403 Forbidden"):
            rts.test_do_inference_connection(bad_actor)
        with pytest.raises(PermissionError, match="403 Forbidden"):
            start_ollama(bad_actor)
        with pytest.raises(PermissionError, match="403 Forbidden"):
            stop_ollama(bad_actor)


def test_do_inference_save_test_models_and_immediate_ai_polish_failover(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # This test checks provider routing, not attribution: allow a paid call with no signed-in user in server mode.
    monkeypatch.setenv("LOCALAI_ALLOW_UNATTRIBUTED_AI", "1")
    rts = _make_service(tmp_path)
    v0 = rts.cache_version

    # 1. Paste DO Model Access Key -> cache invalidates immediately
    rts.save_credential(ADMIN, key_name="do_model_access_key", value="do-key-test-1234abcd", is_enabled=True)
    assert rts.cache_version > v0

    # 2. Test Connection fetches mocked `/v1/models` and auto-populates default models
    def _mock_models_get(url: str, headers: Dict[str, str]) -> Tuple[int, str]:
        assert url == "https://inference.do-ai.run/v1/models"
        assert headers["Authorization"] == "Bearer do-key-test-1234abcd"
        return 200, json.dumps({"data": [{"id": "llama3.3-70b-instruct"}, {"id": "qwen3-32b"}]})

    tres = rts.test_do_inference_connection(ADMIN, transport_fn=_mock_models_get)
    assert tres["ok"] is True
    assert tres["models"] == ["llama3.3-70b-instruct", "qwen3-32b"]
    assert rts.get_do_inference_config()["polish_model"] == "llama3.3-70b-instruct"

    # 3. AI Polish immediately uses DO Serverless Inference (zero server restart)
    captured: Dict[str, Any] = {}

    def _mock_chat(url: str, headers: Dict[str, str], payload: Dict[str, Any]) -> str:
        captured["url"] = url
        captured["model"] = payload["model"]
        return "यह एक स्वाभाविक मानव-शैली हिंदी अनुवाद है।"

    pol = rts.call_active_ai_polisher(
        system_prompt="Polish into natural Hindi.",
        user_prompt="यह मशीन द्वारा किया गया था।",
        transport_fn=_mock_chat,
    )
    assert pol["used_fallback"] is False
    assert pol["provider"] == "do_inference"
    assert pol["model"] == "llama3.3-70b-instruct"
    assert captured["url"] == "https://inference.do-ai.run/v1/chat/completions"

    # 4. Clearing the key immediately flips AI status to Offline & routes to Human Review
    rts.clear_credential(ADMIN, key_name="do_model_access_key")
    rts.set_enabled(ADMIN, key_name="ollama_host_url", enabled=False)
    summary = rts.get_active_ai_subsystem_summary()
    assert summary["active_provider"] == "human_only"
    assert "Offline" in summary["status_label"]

    pol_after = rts.call_active_ai_polisher(
        system_prompt="Polish",
        user_prompt="Sample text",
        transport_fn=_mock_chat,
    )
    assert pol_after["used_fallback"] is True
    assert pol_after["human_review_recommended"] is True
    assert pol_after["provider"] == "human_only"


def test_digitalocean_spaces_sigv4_and_bucket_connection(tmp_path: Path) -> None:
    for reg in DO_SPACES_REGIONS:
        assert derive_spaces_endpoint(reg) == f"https://{reg}.digitaloceanspaces.com"
    with pytest.raises(ValueError):
        derive_spaces_endpoint("invalid-region")

    hdrs = build_sigv4_headers(
        method="HEAD",
        host="blr1.digitaloceanspaces.com",
        canonical_uri="/my-books-bucket",
        region="blr1",
        access_key="DO00ACCESS",
        secret_key="DO00SECRET",
    )
    assert hdrs["Authorization"].startswith("AWS4-HMAC-SHA256 Credential=DO00ACCESS/")
    assert "Signature=" in hdrs["Authorization"]

    rts = _make_service(tmp_path)
    rts.save_credential(ADMIN, key_name="do_spaces_access_key", value="DO00ACCESS", is_enabled=True)
    rts.save_credential(ADMIN, key_name="do_spaces_secret_key", value="DO00SECRET", is_enabled=True)
    rts.save_credential(ADMIN, key_name="do_spaces_bucket", value="my-books-bucket", is_enabled=True)
    rts.save_credential(ADMIN, key_name="do_spaces_region", value="blr1", is_enabled=True)

    stored_objs: Dict[str, bytes] = {}

    def _mock_s3(method: str, url: str, headers: Dict[str, str], payload: bytes) -> Tuple[int, bytes]:
        assert "AWS4-HMAC-SHA256" in headers["Authorization"]
        if method == "HEAD":
            return 200, b""
        if method == "PUT":
            stored_objs[url] = payload
            return 200, b""
        if method == "GET":
            return (200, stored_objs[url]) if url in stored_objs else (404, b"")
        return 405, b""

    res = rts.test_spaces_connection(ADMIN, transport_fn=_mock_s3)
    assert res["ok"] is True
    assert res["status"] == "connected"

    client = rts.get_spaces_client(transport_fn=_mock_s3)
    assert client is not None
    assert client.upload_bytes("tenant1/book.pdf", b"%PDF-1.4 hello") is True
    assert client.download_bytes("tenant1/book.pdf") == b"%PDF-1.4 hello"


def test_ollama_best_model_selector_and_human_review_escalation() -> None:
    assert select_best_installed_ollama_model(["llama3.2:3b", "qwen2.5:3b-instruct"]) == "qwen2.5:3b-instruct"
    assert select_best_installed_ollama_model(["qwen2.5:1.5b-instruct"], "qwen2.5:7b-instruct") == "qwen2.5:1.5b-instruct"
    assert select_best_installed_ollama_model(["custom-indic:latest"]) == "custom-indic:latest"
    assert "inference.do-ai.run" in get_allowed_ai_provider_hosts()

    # When AI is unavailable, publishing pipeline flags Human Review instead of silently hiding it
    res = run_literary_copy_editor_pass(
        [{"page_number": 1, "original_text": "It can be said that this was done by him.", "translated_text": "यह कहा जा सकता है कि यह उसके द्वारा किया गया था।"}],
        target_lang="hin",
        mode="smart_flagged",
        base_url="http://127.0.0.1:19999/v1",  # unreachable loopback
    )
    assert res["llm_available"] is False
    assert res["human_review_recommended"] is True


def test_vault_modules_are_100_percent_headless() -> None:
    repo = Path(__file__).resolve().parents[1]
    for rel in (
        "services/admin_vault.py",
        "services/runtime_secrets.py",
        "services/ollama_manager.py",
        "services/spaces_storage.py",
        "services/admin_vault_ui.py",
    ):
        tree = ast.parse((repo / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("PySide6")
                    assert not alias.name.startswith("ui.")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("PySide6")
                assert not mod.startswith("ui.")
