"""
tests/test_master_phase1_vault_do_runtime.py
--------------------------------------------
Master Upgrade Phase 1 100% offline verification:
1. DO Serverless Inference `detect_do_balance_or_quota_error` (402/429/quota headers).
2. `RuntimeSecretsService.call_do_embeddings` & `call_do_vlm_ocr` with dynamic vault resolution.
3. `do_cloud_controller.execute_do_cloud_action` dynamic vault credential resolution + secret scrubbing.
4. `local_ai_formatter.get_configured_local_llm_url` dynamic resolution from `RuntimeSecretsService`.
5. `ollama_manager.get_ollama_status` mocked `nvidia-smi` GPU VRAM telemetry & Admin Vault UI badges.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from services.admin_vault import AdminCredentialVault
from services.admin_vault_ui import _status_badge
from services.do_cloud_controller import execute_do_cloud_action
from services.local_ai_formatter import get_configured_local_llm_url
from services.ollama_manager import get_ollama_status
from services.runtime_secrets import (
    RuntimeSecretsService,
    detect_do_balance_or_quota_error,
)


def _admin_actor() -> Any:
    return SimpleNamespace(user_id="adm_1", tenant_id="t_1", role="admin", username="admin")


def _make_rts(tmp_path: Path) -> RuntimeSecretsService:
    vault = AdminCredentialVault(
        db_path=tmp_path / "vault.db",
        master_key_path=tmp_path / ".vault_master.key",
    )
    return RuntimeSecretsService(vault=vault)


def test_01_do_balance_and_quota_error_detector() -> None:
    b402 = detect_do_balance_or_quota_error(402, '{"error": "payment required"}')
    assert b402["is_balance_issue"] is True
    assert b402["status"] == "balance_exhausted"

    b429 = detect_do_balance_or_quota_error(429, "too many requests", {"Retry-After": "30"})
    assert b429["is_balance_issue"] is True
    assert b429["status"] == "rate_limited"
    assert b429["retry_after_s"] == 30

    ok = detect_do_balance_or_quota_error(200, '{"ok": true}')
    assert ok["is_balance_issue"] is False
    assert ok["status"] == "ok"

    assert "402" in _status_badge({"is_configured": True, "is_enabled": True, "last_test_status": "balance_exhausted"})
    assert "429" in _status_badge({"is_configured": True, "is_enabled": True, "last_test_status": "rate_limited"})


def test_02_do_embeddings_and_vlm_ocr_with_402_detection(tmp_path: Path) -> None:
    rts = _make_rts(tmp_path)
    actor = _admin_actor()
    rts.save_credential(actor, key_name="do_model_access_key", value="do_key_test_999888777", is_enabled=True)

    # A. /v1/embeddings happy path
    def _mock_emb(url: str, headers: Dict[str, str], payload: Dict[str, Any]) -> Tuple[int, str, Dict[str, str]]:
        assert url.endswith("/embeddings")
        assert headers["Authorization"] == "Bearer do_key_test_999888777"
        body = json.dumps({
            "data": [
                {"index": 1, "embedding": [0.2, 0.3]},
                {"index": 0, "embedding": [0.1, 0.9]},
            ]
        })
        return 200, body, {}

    emb_res = rts.call_do_embeddings(["Clause 1", "Clause 2"], transport_fn=_mock_emb)
    assert emb_res["ok"] is True
    assert emb_res["vectors"] == [[0.1, 0.9], [0.2, 0.3]]

    # B. /v1/embeddings 402 balance alert
    def _mock_402(url: str, headers: Dict[str, str], payload: Dict[str, Any]) -> Tuple[int, str, Dict[str, str]]:
        return 402, '{"error": "insufficient_quota"}', {}

    emb_402 = rts.call_do_embeddings(["Clause 1"], transport_fn=_mock_402)
    assert emb_402["ok"] is False
    assert emb_402["balance_alert"]["status"] == "balance_exhausted"

    # C. VLM multimodal OCR
    def _mock_vlm(url: str, headers: Dict[str, str], payload: Dict[str, Any]) -> Tuple[int, str, Dict[str, str]]:
        assert url.endswith("/chat/completions")
        content = payload["messages"][0]["content"]
        assert any(part.get("type") == "image_url" for part in content)
        return 200, json.dumps({"choices": [{"message": {"content": "न्यायालय आदेश दिनांक 12/05/2025"}}]}), {}

    vlm_res = rts.call_do_vlm_ocr("iVBORw0KGgo=", transport_fn=_mock_vlm)
    assert vlm_res["ok"] is True
    assert "न्यायालय आदेश" in vlm_res["text"]


def test_03_do_cloud_controller_and_local_ai_formatter_resolve_from_vault(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rts = _make_rts(tmp_path)
    actor = _admin_actor()
    secret_pat = "dop_v1_vaultsecret1234567890abcdef"
    rts.save_credential(actor, key_name="do_personal_access_token", value=secret_pat, is_enabled=True)
    rts.save_credential(actor, key_name="ollama_host_url", value="http://127.0.0.1:11435", is_enabled=True)

    monkeypatch.setattr("services.runtime_secrets.get_runtime_secrets_service", lambda: rts)
    monkeypatch.setenv("LOCALAI_ENABLE_LOCAL_LLM", "true")

    # 1. local_ai_formatter dynamically picks up Admin-saved Ollama URL
    assert get_configured_local_llm_url() == "http://127.0.0.1:11435/v1"

    # 2. do_cloud_controller resolves DO_API_TOKEN from vault without session input & scrubs logs
    captured: Dict[str, Any] = {}

    def _fake_runner(argv: List[str], **kwargs: Any) -> Any:
        captured["env_tok"] = (kwargs.get("env") or {}).get("DO_API_TOKEN")
        return SimpleNamespace(returncode=0, stdout=f"OK with {secret_pat}", stderr="")

    res = execute_do_cloud_action(
        current_user=actor,
        action="status",
        dry_run=False,
        do_api_token="",  # Intentionally omitted — MUST resolve from vault!
        subprocess_runner=_fake_runner,
    )
    assert res["ok"] is True
    assert captured["env_tok"] == secret_pat
    assert secret_pat not in res["log"]
    assert "***REDACTED***" in res["log"]


def test_04_ollama_manager_gpu_vram_telemetry() -> None:
    def _mock_nvidia_smi(cmd: List[str], **kwargs: Any) -> Any:
        assert cmd[0] == "nvidia-smi"
        assert kwargs.get("shell") is False
        return SimpleNamespace(returncode=0, stdout="NVIDIA RTX 4000 Ada Generation, 20480, 18432\n", stderr="")

    st = get_ollama_status("http://127.0.0.1:11434", timeout=0.2, gpu_runner=_mock_nvidia_smi)
    assert st["gpu_available"] is True
    assert "RTX 4000" in st["gpu_name"]
    assert st["gpu_vram_total_gb"] == 20.0
    assert st["gpu_vram_free_gb"] == 18.0
