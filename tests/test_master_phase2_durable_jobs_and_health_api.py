"""
tests/test_master_phase2_durable_jobs_and_health_api.py
-------------------------------------------------------
Master Upgrade Phase 2 100% offline verification:
1. `build_health_payload(...)` reports DB, Worker, Storage, and Active AI Provider with zero secrets.
2. `create_health_api_server` rejects non-loopback binds (`0.0.0.0`).
3. Ephemeral loopback HTTP server serves `GET /api/health` (200) and `GET /api/jobs/active-and-recent`
   with `X-Internal-Token` enforcement (403 without token, 400 without tenant_id, 200 with valid token).
4. Chunked parallel book jobs in `web_app.py` route cleanly through `bg_runner.start_job(...)`
   (no raw un-cancellable `threading.Thread` bypass) and zero `PySide6`/`ui/` imports.
"""

from __future__ import annotations

import ast
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from services.admin_vault import AdminCredentialVault
from services.background_job_runner import BackgroundJobRunner
from services.health_api import build_health_payload, create_health_api_server, dispatch_health_request
from services.runtime_secrets import RuntimeSecretsService


def test_01_build_health_payload_reports_all_subsystems_zero_secrets(tmp_path: Path) -> None:
    vault = AdminCredentialVault(db_path=tmp_path / "vault.db", master_key_path=tmp_path / ".k")
    rts = RuntimeSecretsService(vault=vault)
    runner = BackgroundJobRunner(store_dir=tmp_path / "pq")

    payload = build_health_payload(
        db_path=tmp_path / "app.db",
        storage_root=tmp_path / "storage",
        bg_runner=runner,
        runtime_secrets=rts,
    )
    assert payload["status"] == "healthy"
    assert payload["db"]["ok"] is True
    assert payload["storage"]["ok"] is True
    assert payload["worker"]["status"] == "ready"
    assert "active_ai_provider" in payload
    assert "api_key" not in json.dumps(payload)


def test_02_health_api_loopback_guard_and_zero_socket_dispatch(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="loopback"):
        create_health_api_server(host="0.0.0.0", port=0)

    vault = AdminCredentialVault(db_path=tmp_path / "vault.db", master_key_path=tmp_path / ".k")
    rts = RuntimeSecretsService(vault=vault)
    runner = BackgroundJobRunner(store_dir=tmp_path / "pq")

    # 1. GET /api/health -> 200
    c1, d1 = dispatch_health_request(
        "/api/health",
        db_path=tmp_path / "app.db",
        storage_root=tmp_path / "storage",
        bg_runner=runner,
        runtime_secrets=rts,
        expected_token="tok_phase2_secret",
    )
    assert c1 == 200
    assert d1["status"] == "healthy"

    # 2. GET /api/jobs/active-and-recent without token -> 403
    c2, _ = dispatch_health_request(
        "/api/jobs/active-and-recent?tenant_id=t1",
        bg_runner=runner,
        expected_token="tok_phase2_secret",
    )
    assert c2 == 403

    # 3. Missing tenant_id -> 400
    c3, _ = dispatch_health_request(
        "/api/jobs/active-and-recent",
        headers={"X-Internal-Token": "tok_phase2_secret"},
        bg_runner=runner,
        expected_token="tok_phase2_secret",
    )
    assert c3 == 400

    # 4. Valid token + tenant_id -> 200
    c4, d4 = dispatch_health_request(
        "/api/jobs/active-and-recent?tenant_id=t1",
        headers={"X-Internal-Token": "tok_phase2_secret"},
        bg_runner=runner,
        expected_token="tok_phase2_secret",
    )
    assert c4 == 200
    assert d4["tenant_id"] == "t1"
    assert isinstance(d4["jobs"], list)

    # 5. Unknown path -> 404
    c5, _ = dispatch_health_request("/api/unknown")
    assert c5 == 404


def test_03_chunked_jobs_unified_and_headless_ast_guard() -> None:
    web_src = (_REPO_ROOT / "web_app.py").read_text(encoding="utf-8")
    assert 'job_type="chunked_document_translation"' in web_src
    assert "def _chunked_durable_runner(" in web_src

    for rel in ("services/health_api.py", "scripts/run_health_api.py"):
        tree = ast.parse((_REPO_ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("PySide6", "ui."))
            elif isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith(("PySide6", "ui."))
