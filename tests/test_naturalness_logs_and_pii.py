"""
tests/test_naturalness_logs_and_pii.py
--------------------------------------
100% offline verification of:
  1. Naturalness, Burstiness & Originality (Plagiarism-Safety) Audit:
     - Calque & repetitive sentence-starter detection
     - Burstiness CV calculation & flat-cadence warning
     - 6-gram internal duplication & reference-text overlap %
  2. Admin Unified Log Center:
     - Strict Admin RBAC (403 Forbidden for member/clerk) on server log tail/truncate,
       governance audit clear, and vault audit clear
     - Automatic secret redaction in server log viewer
     - Safe in-place truncation of `streamlit.log`
     - Post-clear accountability marker in `audit_logs` and `vault_audit_log`
     - Pruning finished background job events while keeping running jobs intact
  3. Admin Global PII Redaction Toggle:
     - `enable_pii_redaction` default=True, Admin toggle OFF/ON persistence in SQLite
  4. 100% Headless AST guard (zero PySide6 / ui imports).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from services.admin_logs import read_server_log_tail, truncate_server_log
from services.admin_vault import AdminCredentialVault
from services.auth_db import AuthDatabase, AuthError
from services.durable_job_store import DurableJobStore
from services.originality_audit import run_naturalness_and_originality_audit


ADMIN_DICT = {"user_id": "adm_1", "role": "admin"}
MEMBER_DICT = {"user_id": "mem_1", "role": "member"}


def test_naturalness_calques_burstiness_and_originality_overlap() -> None:
    stiff_segs = [
        {
            "id": "ch01_p001",
            "chapter": 1,
            "source": "src",
            "target": (
                "यह कहा जा सकता है कि यह कार्य उसके द्वारा किया गया था। "
                "The dog ran fast. The cat ran fast. The bird ran fast."
            ),
        },
        {
            "id": "ch02_p001",
            "chapter": 2,
            "source": "src2",
            "target": (
                "It is important to note that the morning river flows quietly past the old stone ghat every single day."
            ),
        },
        {
            "id": "ch03_p001",
            "chapter": 3,
            "source": "src3",
            "target": (
                "The morning river flows quietly past the old stone ghat every single day under clear skies."
            ),
        },
    ]
    ref = "The morning river flows quietly past the old stone ghat every single day."
    report = run_naturalness_and_originality_audit(stiff_segs, reference_text=ref)

    assert len(report["calque_hits"]) >= 3  # 2 Hindi calques + 1 English AI filler + repetitive starter
    assert report["originality"]["duplicate_count"] >= 1
    assert report["originality"]["reference_overlap_pct"] > 0.0
    assert report["originality"]["originality_score"] < 100
    assert report["naturalness_score"] < 90


def test_admin_unified_log_center_rbac_redaction_and_clear(tmp_path: Path) -> None:
    # 1. Server log tail + secret redaction + safe in-place truncate
    vault = AdminCredentialVault(
        db_path=tmp_path / "vault.db",
        master_key_path=tmp_path / "vault.master.key",
    )
    secret_tok = "sk-do-supersecret-99887766"
    vault.save_credential(ADMIN_DICT, key_name="do_model_access_key", value=secret_tok, is_enabled=True)

    log_f = tmp_path / "streamlit.log"
    log_f.write_text(
        f"INFO booted server\nERROR failed with Bearer {secret_tok}\nINFO healthy\n",
        encoding="utf-8",
    )

    with pytest.raises(PermissionError, match="403 Forbidden"):
        read_server_log_tail(MEMBER_DICT, log_path=log_f)
    with pytest.raises(PermissionError, match="403 Forbidden"):
        truncate_server_log(MEMBER_DICT, log_path=log_f)

    tail = read_server_log_tail(
        ADMIN_DICT,
        log_path=log_f,
        max_lines=50,
        redact_fn=vault.redact_secrets,
    )
    assert tail["exists"] is True
    assert secret_tok not in tail["text"]
    assert "[REDACTED_SECRET]" in tail["text"]

    # Truncate in-place leaves file existing with 0 bytes
    tr = truncate_server_log(ADMIN_DICT, log_path=log_f)
    assert tr["ok"] is True
    assert tr["cleared_bytes"] > 0
    assert log_f.is_file() and log_f.stat().st_size == 0

    # 2. Vault audit clear leaves 1 accountability marker
    with pytest.raises(PermissionError, match="403 Forbidden"):
        vault.clear_audit_log(MEMBER_DICT)
    deleted_v = vault.clear_audit_log(ADMIN_DICT)
    assert deleted_v >= 1
    remaining_v = vault.list_audit_log(ADMIN_DICT)
    assert len(remaining_v) == 1
    assert remaining_v[0]["action"] == "VAULT_AUDIT_CLEARED"

    # 3. Durable job events prune removes finished jobs while preserving active ones
    dstore = DurableJobStore(db_path=tmp_path / "jobs.db", artifacts_root=tmp_path / "jart")
    j_done, _ = dstore.create_or_get_job(user_id="u1", tenant_id="t1", original_filename="done.pdf")
    dstore.update_job_progress(j_done["id"], status="COMPLETED", event_type="completed", event_message="done")
    j_run, _ = dstore.create_or_get_job(user_id="u1", tenant_id="t1", original_filename="run.pdf")
    dstore.update_job_progress(j_run["id"], status="RUNNING", event_type="progress", event_message="running")

    pruned = dstore.prune_completed_job_events()
    assert pruned >= 2
    rem_events = dstore.list_recent_job_events(limit=50)
    assert all(e["job_id"] == j_run["id"] for e in rem_events)


def test_admin_global_pii_toggle_and_governance_audit_clear(tmp_path: Path) -> None:
    auth_db = AuthDatabase(db_path=tmp_path / "auth.db")
    admin_u = auth_db.register_user(
        username="root_admin",
        email="root_admin@example.com",
        password="StrongPassword!123",
    )
    member_u = auth_db.register_user(
        username="normal_user",
        email="normal_user@example.com",
        password="StrongPassword!123",
    )

    # Default PII Redaction is ON
    cfg0 = auth_db.get_system_settings()
    assert cfg0["enable_pii_redaction"] is True

    # Non-admin cannot toggle PII or clear audit log
    with pytest.raises(AuthError):
        auth_db.update_system_settings(member_u, {"enable_pii_redaction": False})
    with pytest.raises(AuthError):
        auth_db.clear_audit_events(member_u)

    # Admin turns PII Redaction OFF -> persisted in SQLite
    cfg1 = auth_db.update_system_settings(admin_u, {"enable_pii_redaction": False})
    assert cfg1["enable_pii_redaction"] is False
    assert auth_db.get_system_settings()["enable_pii_redaction"] is False

    # Admin turns PII Redaction back ON
    cfg2 = auth_db.update_system_settings(admin_u, {"enable_pii_redaction": True})
    assert cfg2["enable_pii_redaction"] is True

    # Admin clears governance audit log -> leaves 1 fresh accountability marker
    deleted_g = auth_db.clear_audit_events(admin_u)
    assert deleted_g >= 1
    rem_g = auth_db.list_all_audit_events(admin_u, limit=20)
    assert len(rem_g) == 1
    assert rem_g[0]["event_type"] == "governance.audit_log_cleared"


def test_new_modules_are_100_percent_headless() -> None:
    repo = Path(__file__).resolve().parents[1]
    for rel in ("services/originality_audit.py", "services/admin_logs.py"):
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
