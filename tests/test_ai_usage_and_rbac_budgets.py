"""
tests/test_ai_usage_and_rbac_budgets.py
---------------------------------------
100% offline tests for DigitalOcean AI cost transparency, usage ledger logging,
daily/monthly Admin analytics, and strict RBAC per-user monthly budget enforcement.
"""

from __future__ import annotations

import ast
from pathlib import Path
import pytest

from services.admin_vault import AdminCredentialVault
from services.ai_usage_ledger import (
    AIUsageLedger,
    estimate_ai_call_cost,
    set_current_ai_actor,
)
from services.runtime_secrets import RuntimeSecretsService


class _Actor:
    def __init__(self, uid: int, username: str, role: str) -> None:
        self.id = uid
        self.username = username
        self.role = role


def test_cost_estimation_paid_vs_local_ollama():
    do_est = estimate_ai_call_cost(model="llama3.3-70b-instruct", provider="do_inference", input_chars=4000)
    assert do_est["is_paid"] is True
    assert do_est["estimated_cost_usd"] > 0.0
    assert do_est["estimated_cost_inr"] > 0.0

    ol_est = estimate_ai_call_cost(model="qwen2.5:3b-instruct", provider="ollama", input_chars=4000)
    assert ol_est["is_paid"] is False
    assert ol_est["estimated_cost_usd"] == 0.0


def test_rbac_blocks_non_admin_from_editing_budgets(tmp_path):
    ledger = AIUsageLedger(db_path=tmp_path / "usage.db")
    normal_user = _Actor(2, "alice", "user")

    with pytest.raises(PermissionError, match="403 Forbidden"):
        ledger.set_user_budget(normal_user, username="alice", monthly_budget_usd=999.0)

    with pytest.raises(PermissionError, match="403 Forbidden"):
        ledger.set_global_policy(
            normal_user,
            default_user_monthly_budget_usd=500.0,
            default_admin_monthly_budget_usd=500.0,
            global_monthly_cap_usd=0.0,
            enforce_hard_budget_stop=False,
            require_user_cost_consent=False,
        )


def test_do_ai_call_logs_usage_and_enforces_user_monthly_budget(tmp_path):
    vault = AdminCredentialVault(db_path=tmp_path / "vault.db", master_key_path=tmp_path / "vault.key")
    rts = RuntimeSecretsService(vault=vault)
    ledger = AIUsageLedger(db_path=tmp_path / "usage.db")
    admin = _Actor(1, "admin", "admin")
    alice = _Actor(2, "alice", "user")

    rts.save_credential(admin, key_name="do_model_access_key", value="do_key_abcdef123456", is_enabled=True)
    rts.save_credential(admin, key_name="do_polish_model", value="llama3.3-70b-instruct", is_enabled=True)
    rts.set_provider_priority(admin, ["do_inference", "human_only"])

    # Give alice a tiny $0.002 monthly budget
    ledger.set_user_budget(admin, username="alice", monthly_budget_usd=0.002, allow_paid_do_ai=True, role="user")

    # 1st call succeeds and is logged
    res1 = rts.call_active_ai_polisher(
        system_prompt="Polish this.",
        user_prompt="A short book paragraph.",
        actor=alice,
        action_label="Editorial Polish",
        book_title="My Book",
        consent_accepted=True,
        usage_ledger=ledger,
        transport_fn=lambda u, h, p: "यह एक सुंदर अनुवाद है।",
    )
    assert res1["provider"] == "do_inference"
    assert res1["used_fallback"] is False
    assert res1["cost_usd"] > 0.0

    # Record heavy usage to push alice over her $0.002 monthly budget
    ledger.record_ai_usage(
        username="alice",
        user_role="user",
        provider="do_inference",
        model="llama3.3-70b-instruct",
        action_label="Batch Polish",
        input_tokens=5000,
        output_tokens=5000,
    )

    # 2nd call MUST be strictly blocked by monthly budget without calling transport!
    called = []
    res2 = rts.call_active_ai_polisher(
        system_prompt="Polish this.",
        user_prompt="Another paragraph.",
        actor=alice,
        usage_ledger=ledger,
        transport_fn=lambda u, h, p: (called.append(1) or "should not run"),
    )
    assert called == []
    assert res2["used_fallback"] is True
    assert res2["budget_blocked"] is True
    assert "Monthly AI budget limit" in res2["fallback_reason"]

    # Admin disables DO AI for bob completely
    bob = _Actor(3, "bob", "user")
    ledger.set_user_budget(admin, username="bob", monthly_budget_usd=10.0, allow_paid_do_ai=False, role="user")
    res_bob = rts.call_active_ai_polisher(
        system_prompt="Polish",
        user_prompt="Hello",
        actor=bob,
        usage_ledger=ledger,
        transport_fn=lambda u, h, p: "should not run",
    )
    assert res_bob["budget_blocked"] is True
    assert "disabled paid DigitalOcean AI" in res_bob["fallback_reason"]

    # Admin daily & monthly summary accurately shows who used what
    summary = ledger.get_admin_cost_summary(
        known_users=[
            {"username": "admin", "role": "admin"},
            {"username": "alice", "role": "user"},
            {"username": "bob", "role": "user"},
        ]
    )
    assert summary["today_cost_usd"] > 0.0
    assert summary["month_cost_usd"] >= summary["today_cost_usd"]
    assert summary["month_calls"] == 2
    alice_row = next(u for u in summary["per_user"] if u["username"] == "alice")
    assert alice_row["month_calls"] == 2
    assert alice_row["monthly_budget_usd"] == 0.002
    assert len(summary["per_model"]) == 1
    assert summary["per_model"][0]["model"] == "llama3.3-70b-instruct"
    assert len(summary["recent_logs"]) == 2

    # Clean up thread-local actor
    set_current_ai_actor(None)


def test_ai_usage_modules_are_headless():
    for rel in ("services/ai_usage_ledger.py", "services/admin_ai_budget_ui.py"):
        tree = ast.parse(Path(rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("PySide6", "ui."))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith(("PySide6", "ui."))
