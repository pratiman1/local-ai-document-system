"""
tests/test_phase2b_security.py
------------------------------
Comprehensive offline security test suite for Phase 2B (Cloud Security Foundation):
1. .gitignore PDF rules (blocks customer PDFs, allows explicit test fixtures & docs).
2. SSRF protection in services/ai_provider.py (server vs desktop mode, allowlist,
   HTTPS enforcement, scheme blocking, loopback/private/metadata IP blocking,
   DNS validation, DNS rebinding IP pinning, redirect blocking, credential sanitization).
3. Credential isolation in services/keychain_manager.py (desktop compatibility, server
   env credentials, ContextVar request scoping, concurrent thread & asyncio non-crossover,
   no global storage in server mode, frontend-safe status).
4. Configurable human review logging in translation/quality_checker.py (no hardcoded
   developer paths, desktop default preserved, disabled by default in server mode,
   source text redaction in server mode).

Strictly zero external network calls or paid API requests.
"""

import asyncio
import io
import json
import os
import socket
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# =========================================================================
# Task 1: .gitignore PDF Rules
# =========================================================================

def test_gitignore_blocks_customer_pdfs_but_allows_fixtures_and_docs():
    ignored_pdfs = [
        "customer.pdf",
        "uploads/confidential_book.pdf",
        "exports/translated_output.pdf",
        "debug/rendered.pdf",
        "misc/random_customer.pdf",
    ]
    for path in ignored_pdfs:
        res = subprocess.run(
            ["git", "check-ignore", "-q", path],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"Customer PDF '{path}' should be ignored by .gitignore"

    allowed_pdfs = [
        "tests/fixtures/minimal_sample.pdf",
        "tests/fixtures/nested/layout_fixture.pdf",
        "docs/deployment_guide.pdf",
    ]
    for path in allowed_pdfs:
        res = subprocess.run(
            ["git", "check-ignore", "-q", path],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
        )
        assert res.returncode == 1, f"Approved fixture/doc '{path}' should NOT be ignored by .gitignore"


# =========================================================================
# Task 2: SSRF Protections (Zero External Network Calls)
# =========================================================================

def test_ssrf_rejects_http_url_in_server_mode(monkeypatch):
    from services.ai_provider import validate_provider_url, GenericOpenAICompatibleProvider, AIProviderError

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    monkeypatch.setenv("AI_PROVIDER_ALLOWED_HOSTS", "api.together.xyz")

    with pytest.raises(AIProviderError, match="HTTPS"):
        validate_provider_url("http://api.openai.com/v1/chat/completions")

    with pytest.raises(AIProviderError, match="HTTPS"):
        GenericOpenAICompatibleProvider(
            api_key="sk-test-secret",
            base_url="http://api.together.xyz/v1",
            model_name="qwen",
        )


def test_ssrf_rejects_file_and_non_http_schemes_in_both_modes(monkeypatch):
    from services.ai_provider import validate_provider_url, AIProviderError

    for mode in ("desktop", "server"):
        monkeypatch.setenv("APP_EXECUTION_MODE", mode)
        for bad_url in (
            "file:///etc/passwd",
            "ftp://api.openai.com/data",
            "gopher://127.0.0.1:6379/_INFO",
            "javascript:alert(1)",
        ):
            with pytest.raises(AIProviderError, match="Unsupported URL scheme"):
                validate_provider_url(bad_url)


def test_ssrf_rejects_embedded_credentials_in_url(monkeypatch):
    from services.ai_provider import validate_provider_url, AIProviderError

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    with pytest.raises(AIProviderError, match="embedded credentials"):
        validate_provider_url("https://api.openai.com:secret@169.254.169.254/latest")


def test_ssrf_rejects_localhost_and_local_server_in_server_mode(monkeypatch):
    from services.ai_provider import (
        validate_provider_url,
        LocalServerProvider,
        GenericOpenAICompatibleProvider,
        AIProviderError,
    )

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")

    for url in (
        "https://localhost/v1/chat/completions",
        "https://127.0.0.1/v1/chat/completions",
        "https://[::1]/v1/chat/completions",
        "https://service.local/v1/chat/completions",
    ):
        with pytest.raises(AIProviderError):
            validate_provider_url(url)

    with pytest.raises(AIProviderError, match="disabled in server mode"):
        LocalServerProvider(base_url="http://localhost:11434/v1")

    with pytest.raises(AIProviderError):
        GenericOpenAICompatibleProvider(base_url="https://localhost:8443/v1", api_key="k")


def test_ssrf_rejects_private_and_metadata_ips_in_server_mode(monkeypatch):
    from services.ai_provider import validate_provider_url, is_blocked_ip, AIProviderError

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")

    blocked_urls = [
        "https://10.0.0.1/v1",
        "https://172.16.0.10/v1",
        "https://192.168.1.1/v1",
        "https://100.64.0.1/v1",
        "https://169.254.169.254/metadata/v1.json",
        "https://[::ffff:169.254.169.254]/metadata/v1",
        "https://[fc00::1]/v1",
        "https://[fe80::1]/v1",
        "https://metadata.google.internal/computeMetadata/v1/",
    ]
    for url in blocked_urls:
        with pytest.raises(AIProviderError):
            validate_provider_url(url)

    assert is_blocked_ip("169.254.169.254") is True
    assert is_blocked_ip("::ffff:169.254.169.254") is True
    assert is_blocked_ip("10.1.2.3") is True
    assert is_blocked_ip("127.0.0.1") is True
    assert is_blocked_ip("100.64.1.1") is True
    assert is_blocked_ip("93.184.216.34") is False


def test_ssrf_rejects_unallowlisted_public_host_in_server_mode(monkeypatch):
    from services.ai_provider import validate_provider_url, AIProviderError

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    monkeypatch.delenv("AI_PROVIDER_ALLOWED_HOSTS", raising=False)

    with pytest.raises(AIProviderError, match="not in the server's allowed"):
        validate_provider_url("https://untrusted-attacker.example.com/v1/chat/completions")


def test_ssrf_rejects_dns_resolving_to_blocked_ip(monkeypatch):
    from services.ai_provider import validate_provider_url, AIProviderError

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    monkeypatch.setenv("AI_PROVIDER_ALLOWED_HOSTS", "api.together.xyz")

    for bad_ip in ("127.0.0.1", "10.0.0.5", "169.254.169.254", "::1", "::ffff:169.254.169.254"):
        fake_addrinfo = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (bad_ip, 443))]
        with patch("socket.getaddrinfo", return_value=fake_addrinfo):
            with pytest.raises(AIProviderError, match="restricted network address"):
                validate_provider_url("https://api.together.xyz/v1/chat/completions")

    # Even if one IP is public and a second IP is metadata, must reject!
    mixed_addrinfo = [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 443)),
    ]
    with patch("socket.getaddrinfo", return_value=mixed_addrinfo):
        with pytest.raises(AIProviderError, match="restricted network address"):
            validate_provider_url("https://api.together.xyz/v1/chat/completions")


def test_ssrf_accepts_allowed_https_provider_and_pins_resolved_ip(monkeypatch):
    from services.ai_provider import (
        GenericOpenAICompatibleProvider,
        validate_provider_url,
        _PinnedHTTPSConnection,
        get_secure_ssl_context,
    )

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    monkeypatch.setenv("AI_PROVIDER_ALLOWED_HOSTS", "api.together.xyz")

    public_addrinfo = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]

    with patch("socket.getaddrinfo", return_value=public_addrinfo):
        validated = validate_provider_url("https://api.together.xyz/v1/chat/completions")
        assert validated.hostname == "api.together.xyz"
        assert validated.resolved_ips == ("93.184.216.34",)

        # Verify _PinnedHTTPSConnection connects strictly to pinned IP (DNS rebinding protection)
        # while verifying TLS SNI against original hostname.
        captured_connect = {}
        fake_raw_sock = MagicMock()
        fake_tls_sock = MagicMock()
        ssl_ctx = get_secure_ssl_context()

        def fake_create_conn(addr, timeout=None, source_address=None):
            captured_connect["addr"] = addr
            return fake_raw_sock

        with patch("socket.create_connection", side_effect=fake_create_conn), \
             patch.object(ssl_ctx, "wrap_socket", return_value=fake_tls_sock) as mock_wrap:
            conn = _PinnedHTTPSConnection(
                "api.together.xyz",
                443,
                pinned_ip="93.184.216.34",
                expected_host="api.together.xyz",
                context=ssl_ctx,
            )
            conn.connect()
            assert captured_connect["addr"] == ("93.184.216.34", 443)
            mock_wrap.assert_called_once_with(fake_raw_sock, server_hostname="api.together.xyz")

        # Verify end-to-end provider call in server mode with mocked opener
        provider = GenericOpenAICompatibleProvider(
            api_key="sk-server-test-key",
            base_url="https://api.together.xyz/v1",
            model_name="Qwen/Qwen2.5-72B-Instruct",
        )
        fake_resp = MagicMock()
        fake_resp.read.return_value = json.dumps({
            "choices": [{"message": {"content": "Polished text."}}]
        }).encode("utf-8")
        fake_resp.__enter__.return_value = fake_resp
        fake_resp.__exit__.return_value = False

        fake_opener = MagicMock()
        fake_opener.open.return_value = fake_resp

        with patch("urllib.request.build_opener", return_value=fake_opener) as mock_build:
            out = provider.enhance("Draft text.")
            assert out == "Polished text."
            assert mock_build.called
            # Ensure both _NoRedirectHandler and _PinnedHTTPSHandler were wired
            handler_types = [type(h).__name__ for h in mock_build.call_args[0]]
            assert "_NoRedirectHandler" in handler_types
            assert "_PinnedHTTPSHandler" in handler_types


def test_ssrf_blocks_redirects_without_following():
    from services.ai_provider import _NoRedirectHandler, AIProviderError

    handler = _NoRedirectHandler()
    req = urllib.request.Request("https://api.openai.com/v1/chat/completions")

    with pytest.raises(AIProviderError, match="HTTP redirect"):
        handler.redirect_request(
            req,
            io.BytesIO(b""),
            302,
            "Found",
            {"Location": "http://169.254.169.254/metadata/v1.json"},
            "http://169.254.169.254/metadata/v1.json",
        )


def test_desktop_mode_preserves_local_ollama_provider(monkeypatch):
    from services.ai_provider import LocalServerProvider, validate_provider_url

    monkeypatch.setenv("APP_EXECUTION_MODE", "desktop")
    v = validate_provider_url("http://localhost:11434/v1/chat/completions")
    assert v.hostname == "localhost"
    assert v.port == 11434

    local_prov = LocalServerProvider(base_url="http://localhost:11434/v1", model_name="qwen2.5:3b-instruct")
    assert local_prov.is_local is True


def test_error_sanitization_strips_authorization_header():
    from services.ai_provider import OpenAIProvider

    p = OpenAIProvider(api_key="sk-very-secret-123456")
    raw = "Error with Authorization: Bearer sk-very-secret-123456 and Authorization: Basic dXNlcjpwYXNz"
    sanitized = p._sanitize_error(raw)
    assert "sk-very-secret-123456" not in sanitized
    assert "dXNlcjpwYXNz" not in sanitized


# =========================================================================
# Task 3: Credential Separation & Cross-Request Isolation
# =========================================================================

def test_server_mode_uses_env_and_blocks_global_key_storage(monkeypatch):
    from services import keychain_manager as km

    # Seed desktop session key before entering server mode to prove server mode NEVER reads it
    monkeypatch.setenv("APP_EXECUTION_MODE", "desktop")
    km._SESSION_KEYS["openai"] = "sk-desktop-leaked-key"

    try:
        monkeypatch.setenv("APP_EXECUTION_MODE", "server")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)

        # Server mode must NOT see desktop _SESSION_KEYS
        assert km.get_api_key("openai") is None
        assert km.is_keyring_available() is False

        # Global storage must be rejected in server mode
        with pytest.raises(PermissionError):
            km.store_api_key("openai", "sk-customer-key")
        with pytest.raises(PermissionError):
            km.store_provider_config("openai", {"model_name": "gpt-4o"})

        # Admin environment variable works in server mode
        monkeypatch.setenv("OPENAI_API_KEY", "sk-admin-env-key")
        assert km.get_api_key("openai") == "sk-admin-env-key"
        assert km.get_key_storage_type("openai") == "env"

        # Frontend-safe status never returns raw keys or suffixes
        status = km.get_safe_provider_status("openai")
        assert status == {"provider": "openai", "configured": True, "storage_type": "env"}
        assert "sk-admin-env-key" not in json.dumps(status)
        assert km.mask_key("sk-admin-env-key") == "••••••••"
    finally:
        km._SESSION_KEYS.pop("openai", None)


def test_server_mode_concurrent_threads_never_cross_over_credentials(monkeypatch):
    from services.keychain_manager import request_credentials_scope, get_api_key

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    barrier = threading.Barrier(3)
    observed = {}

    def run_request(req_id, creds):
        if creds is not None:
            with request_credentials_scope(creds):
                barrier.wait()
                observed[req_id] = get_api_key("openai")
                barrier.wait()
        else:
            barrier.wait()
            observed[req_id] = get_api_key("openai")
            barrier.wait()

    t1 = threading.Thread(target=run_request, args=("req_A", {"openai": "sk-user-A-secret"}))
    t2 = threading.Thread(target=run_request, args=("req_B", {"openai": "sk-user-B-secret"}))
    t3 = threading.Thread(target=run_request, args=("req_C", None))

    t1.start()
    t2.start()
    t3.start()
    t1.join()
    t2.join()

    assert observed["req_A"] == "sk-user-A-secret"
    assert observed["req_B"] == "sk-user-B-secret"
    assert observed["req_C"] is None
    # After scopes exit, nothing remains in process scope
    assert get_api_key("openai") is None


def test_server_mode_concurrent_asyncio_tasks_never_cross_over_credentials(monkeypatch):
    from services.keychain_manager import request_credentials_scope, get_api_key

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    async def worker(user_key):
        if user_key:
            with request_credentials_scope({"gemini": user_key}):
                await asyncio.sleep(0.01)
                first = get_api_key("gemini")
                await asyncio.sleep(0.01)
                second = get_api_key("gemini")
                return first, second
        else:
            await asyncio.sleep(0.01)
            first = get_api_key("gemini")
            await asyncio.sleep(0.01)
            second = get_api_key("gemini")
            return first, second

    async def main():
        return await asyncio.gather(
            worker("AIzaSyUserAKey111111111111111111111"),
            worker("AIzaSyUserBKey222222222222222222222"),
            worker(None),
        )

    res_a, res_b, res_c = asyncio.run(main())
    assert res_a == ("AIzaSyUserAKey111111111111111111111", "AIzaSyUserAKey111111111111111111111")
    assert res_b == ("AIzaSyUserBKey222222222222222222222", "AIzaSyUserBKey222222222222222222222")
    assert res_c == (None, None)
    assert get_api_key("gemini") is None


# =========================================================================
# Task 4: Configurable Human Review Logging
# =========================================================================

def test_quality_checker_has_no_hardcoded_developer_path():
    qc_src = (PROJECT_ROOT / "translation" / "quality_checker.py").read_text(encoding="utf-8")
    assert "/Users/apple" not in qc_src


def test_human_review_log_desktop_vs_server_modes(monkeypatch, tmp_path):
    from config.settings import BASE_DIR
    from translation.quality_checker import (
        resolve_human_review_log_path,
        log_human_review_flag,
        check_hindi_quality,
    )

    # 1. Desktop mode default resolves portably to BASE_DIR / human_review_flags.md
    monkeypatch.setenv("APP_EXECUTION_MODE", "desktop")
    monkeypatch.delenv("HUMAN_REVIEW_LOG_PATH", raising=False)
    assert resolve_human_review_log_path() == BASE_DIR / "human_review_flags.md"

    # 2. Explicit env var overrides default in desktop mode
    custom_desktop_log = tmp_path / "custom_desktop_flags.md"
    monkeypatch.setenv("HUMAN_REVIEW_LOG_PATH", str(custom_desktop_log))
    assert resolve_human_review_log_path() == custom_desktop_log
    written = log_human_review_flag(1, "Desktop Flag", "Visible desktop snippet")
    assert written is True
    assert "Visible desktop snippet" in custom_desktop_log.read_text(encoding="utf-8")

    # 3. Server mode with NO explicit path disables logging (no shared log written!)
    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    monkeypatch.delenv("HUMAN_REVIEW_LOG_PATH", raising=False)
    assert resolve_human_review_log_path() is None
    assert log_human_review_flag(1, "Server Flag", "CONFIDENTIAL CUSTOMER TEXT") is False

    # 4. Server mode WITH explicit log path redacts sensitive source text snippets
    server_log = tmp_path / "server_review_flags.md"
    monkeypatch.setenv("HUMAN_REVIEW_LOG_PATH", str(server_log))
    secret_text = "Confidential Customer Contract SSN 123-45-6789"
    check_hindi_quality(
        original_text="This is a long confidential English paragraph for testing.",
        hindi_text=secret_text,
        page_number=2,
        auto_log_flags=True,
    )
    assert server_log.is_file()
    log_content = server_log.read_text(encoding="utf-8")
    assert secret_text not in log_content
    assert "123-45-6789" not in log_content
    assert "[REDACTED_IN_SERVER_MODE]" in log_content
