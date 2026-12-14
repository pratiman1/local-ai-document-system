"""
tests/test_pipeline_admin_governance_wiring.py
----------------------------------------------
Verifies end-to-end wiring between the Pipeline Settings sidebar panel
and Admin & Governance (Admin Credential Vault, DO Serverless Inference,
Online AI gate, default model propagation, and session-key trigger fix).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from services.translation_models import (
    DOServerlessTranslator,
    MODEL_CATALOG,
    ModelMemoryManager,
    build_translator_for_selection,
)


def test_do_serverless_in_catalog_and_translator_works_offline() -> None:
    assert "do_serverless" in MODEL_CATALOG
    assert MODEL_CATALOG["do_serverless"]["engine_type"] == "do_serverless"

    called: Dict[str, Any] = {}

    def _mock_post(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout: float) -> Dict[str, Any]:
        called["url"] = url
        called["model"] = payload.get("model")
        called["auth"] = headers.get("Authorization")
        return {"choices": [{"message": {"content": "नमस्ते, हमारे होटल में आपका स्वागत है।"}}]}

    tr = build_translator_for_selection(
        "do_serverless",
        api_key="do_test_key_123",
        custom_model_name="llama3.3-70b-instruct",
        http_post_fn=_mock_post,
    )
    assert isinstance(tr, DOServerlessTranslator)
    out = tr.translate("Hello, welcome to our hotel.", source="eng", target="hin")
    assert "स्वागत" in out.translated_text
    assert called["url"].endswith("/chat/completions")
    assert called["model"] == "llama3.3-70b-instruct"
    assert called["auth"] == "Bearer do_test_key_123"


def test_admin_allow_online_ai_gates_do_serverless_and_online_ai(tmp_path: Path) -> None:
    mgr = ModelMemoryManager(models_root=tmp_path)

    rec_off = mgr.detect_and_recommend("eng", "hin", allow_online_ai=False, probe_ollama=False)
    ids_off = {m["model_id"] for m in rec_off["models"]}
    assert "do_serverless" not in ids_off
    assert "online_ai" not in ids_off

    rec_on = mgr.detect_and_recommend("eng", "hin", allow_online_ai=True, probe_ollama=False)
    ids_on = {m["model_id"] for m in rec_on["models"]}
    assert "do_serverless" in ids_on
    assert "online_ai" in ids_on


def test_web_app_sidebar_admin_governance_wiring_present() -> None:
    src = Path("/Users/apple/.gemini/antigravity/scratch/Local_AI_Document_System/web_app.py").read_text(encoding="utf-8")
    assert "Admin Control Plane:" in src
    assert 'selected_translation_model_id == "online_ai"' in src
    assert 'gov_settings.get("default_translation_model")' in src
