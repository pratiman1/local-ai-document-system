"""
tests/test_phase26_do_cloud_automation.py
-----------------------------------------
Phase 26 100% offline verification for Ubuntu DigitalOcean Cloud Orchestrator:
1. `bash -n scripts/do_cloud_orchestrator.sh` syntax check & real `--dry-run` execution.
2. Strict Admin RBAC enforcement (`require_admin` blocks non-admin users).
3. Allowlist & command-injection guard (`shell=False`, rejects bad actions/regions/names/domains).
4. Billable confirmation guard (blocks live `provision-droplet` / `resize-droplet` without `confirm_billable=True`).
5. Secret scrubber masks `DO_API_TOKEN` and `DO_SPACES_SECRET` in stdout/stderr logs.
6. Demand trigger engine (`evaluate_cloud_demand_triggers`) detects RAM, Disk, CPU/GPU, and RAG triggers.
7. AST headless guard (zero PySide6 / ui/* imports).
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from services.do_cloud_controller import (
    DEFAULT_ORCHESTRATOR_SCRIPT,
    DO_ALLOWED_ACTIONS,
    build_do_orchestrator_command,
    evaluate_cloud_demand_triggers,
    execute_do_cloud_action,
    scrub_cloud_secrets,
)


def _make_user(role: str = "admin") -> Any:
    return SimpleNamespace(user_id="u_1", tenant_id="t_1", role=role, username=f"user_{role}")


def test_01_ubuntu_bash_script_syntax_and_real_dry_run() -> None:
    assert DEFAULT_ORCHESTRATOR_SCRIPT.is_file()
    chk = subprocess.run(["bash", "-n", str(DEFAULT_ORCHESTRATOR_SCRIPT)], capture_output=True, text=True, check=False)
    assert chk.returncode == 0, f"Bash syntax error: {chk.stderr}"

    # Real offline --dry-run execution across key actions (zero network, zero billing)
    for act in ("status", "bootstrap", "provision-droplet", "provision-pgvector", "deploy-app"):
        res = execute_do_cloud_action(
            current_user=_make_user("admin"),
            action=act,
            dry_run=True,
            region="blr1",
            size_slug="s-4vcpu-8gb",
        )
        assert res["ok"] is True, f"Dry-run failed for {act}: {res['log']}"
        assert "[DRY-RUN]" in res["log"]


def test_02_admin_rbac_and_injection_allowlist_guards() -> None:
    # Non-admin user MUST be denied
    with pytest.raises(PermissionError):
        execute_do_cloud_action(
            current_user=_make_user("user"),
            action="status",
            dry_run=True,
        )

    # Unknown / injected action rejected
    with pytest.raises(ValueError, match="DO_ALLOWED_ACTIONS|Unsupported"):
        build_do_orchestrator_command("status; rm -rf /")

    # Invalid region rejected
    with pytest.raises(ValueError, match="DO_ALLOWED_REGIONS"):
        build_do_orchestrator_command("status", region="evil-region")

    # Command injection in droplet name rejected
    with pytest.raises(ValueError, match="Invalid droplet name"):
        build_do_orchestrator_command("provision-droplet", droplet_name="node$(whoami)")

    # Invalid domain rejected
    with pytest.raises(ValueError, match="Invalid domain name"):
        build_do_orchestrator_command("configure-ssl", domain_name="bad domain; ls")


def test_03_billable_confirmation_and_secret_scrubbing() -> None:
    # Live billable action without confirm_billable MUST be blocked
    with pytest.raises(ValueError, match="confirm_billable"):
        execute_do_cloud_action(
            current_user=_make_user("admin"),
            action="provision-droplet",
            dry_run=False,
            confirm_billable=False,
            do_api_token="dop_v1_supersecret1234567890abcdef",
        )

    # Live execution with mocked runner scrubs secrets completely and enforces shell=False
    captured: Dict[str, Any] = {}
    secret_tok = "dop_v1_supersecret1234567890abcdef"
    secret_sp = "spaces_secret_xyz987654"

    def _fake_runner(argv: List[str], **kwargs: Any) -> Any:
        captured["argv"] = argv
        captured["shell"] = kwargs.get("shell")
        captured["env_tok"] = (kwargs.get("env") or {}).get("DO_API_TOKEN")
        return SimpleNamespace(
            returncode=0,
            stdout=f"Provisioned using token {secret_tok} and spaces {secret_sp}",
            stderr="",
        )

    audit_events: List[Dict[str, Any]] = []

    class _FakeAuthDB:
        def log_event(self, **kw: Any) -> None:
            audit_events.append(kw)

    res = execute_do_cloud_action(
        current_user=_make_user("admin"),
        action="provision-droplet",
        dry_run=False,
        confirm_billable=True,
        do_api_token=secret_tok,
        do_spaces_secret=secret_sp,
        region="blr1",
        size_slug="gpu-rtx4000adax1-20gb",
        auth_db=_FakeAuthDB(),
        subprocess_runner=_fake_runner,
    )
    assert res["ok"] is True
    assert captured["shell"] is False
    assert captured["env_tok"] == secret_tok
    assert secret_tok not in res["log"]
    assert secret_sp not in res["log"]
    assert "***REDACTED***" in res["log"]
    assert len(audit_events) == 1
    assert audit_events[0]["event_type"] == "admin.do_cloud_action"
    assert secret_tok not in str(audit_events[0])

    # Direct scrubber test
    assert "dop_v1_" not in scrub_cloud_secrets("err: dop_v1_abcdef1234567890xyz987")


def test_04_demand_triggers_and_headless_ast_guard() -> None:
    high_load = evaluate_cloud_demand_triggers(
        cpu_percent=91.0,
        ram_percent=88.5,
        disk_percent=84.0,
        disk_free_gb=8.2,
        nyayaflow_docs_count=650,
    )
    assert high_load["needs_action"] is True
    rec_actions = {t["recommended_action"] for t in high_load["triggers"]}
    assert {"resize-droplet", "provision-volume", "provision-droplet", "provision-pgvector"}.issubset(rec_actions)

    healthy = evaluate_cloud_demand_triggers(
        cpu_percent=20.0,
        ram_percent=42.0,
        disk_percent=35.0,
        disk_free_gb=90.0,
        nyayaflow_docs_count=50,
    )
    assert healthy["needs_action"] is False

    # All 11 allowlisted actions present
    assert len(DO_ALLOWED_ACTIONS) == 11

    # Headless AST guard
    tree = ast.parse((_REPO_ROOT / "services" / "do_cloud_controller.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("PySide6", "ui."))
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith(("PySide6", "ui."))
