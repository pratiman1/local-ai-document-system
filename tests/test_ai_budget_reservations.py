"""
tests/test_ai_budget_reservations.py
------------------------------------
100% offline tests for atomic AI budget reservations, worker-thread actor attribution,
and fail-closed handling of unattributed paid AI calls in server mode.
"""

from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest

from services import ai_usage_ledger
from services.admin_vault import AdminCredentialVault
from services.ai_usage_ledger import (
    AIUsageLedger,
    get_current_ai_actor,
    register_actor_resolver,
    set_current_ai_actor,
    unattributed_paid_ai_blocked,
)
from services.runtime_secrets import RuntimeSecretsService
from services.tenant_context import create_verified_context_issuer, tenant_job_scope


class _Actor:
    def __init__(self, uid: int, username: str, role: str = "user") -> None:
        self.id = uid
        self.username = username
        self.role = role


@pytest.fixture(autouse=True)
def _clean_actor_state():
    set_current_ai_actor(None)
    register_actor_resolver(None)
    yield
    set_current_ai_actor(None)
    register_actor_resolver(None)


def _ledger(tmp_path) -> AIUsageLedger:
    return AIUsageLedger(db_path=tmp_path / "usage.db")


def _set_budget(ledger: AIUsageLedger, username: str, usd: float) -> None:
    ledger.set_user_budget(_Actor(1, "admin", "admin"), username=username, monthly_budget_usd=usd, role="user")


# ---------------------------------------------------------------- atomic reservations


def test_concurrent_reservations_cannot_overshoot_budget(tmp_path):
    ledger = _ledger(tmp_path)
    _set_budget(ledger, "alice", 0.010)  # room for exactly two $0.004 calls

    n = 12
    barrier = threading.Barrier(n)

    def _try() -> bool:
        barrier.wait()
        res = ledger.reserve_budget(username="alice", estimated_cost_usd=0.004, provider="do_inference")
        return bool(res["allowed"])

    with ThreadPoolExecutor(max_workers=n) as pool:
        results = list(pool.map(lambda _: _try(), range(n)))

    assert sum(results) == 2, results


def test_concurrent_reservations_across_two_ledger_instances(tmp_path):
    """Two instances = two processes' view of the same SQLite file (the write lock must serialise)."""
    a, b = _ledger(tmp_path), _ledger(tmp_path)

    for round_no in range(25):  # many rounds: the race window is tiny, one round proves little
        user = f"user{round_no}"
        _set_budget(a, user, 0.010)
        barrier = threading.Barrier(8)

        def _try(i: int, user: str = user, barrier: threading.Barrier = barrier) -> bool:
            barrier.wait()
            led = a if i % 2 == 0 else b
            return bool(led.reserve_budget(username=user, estimated_cost_usd=0.004)["allowed"])

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(_try, range(8)))
        assert sum(results) == 2, (round_no, results)


def test_settle_replaces_estimate_with_real_cost_and_frees_headroom(tmp_path):
    ledger = _ledger(tmp_path)
    _set_budget(ledger, "alice", 0.010)

    res = ledger.reserve_budget(username="alice", estimated_cost_usd=0.009)
    assert res["allowed"] and res["reservation_id"] > 0
    # While reserved, a second call that would not fit is refused.
    assert ledger.reserve_budget(username="alice", estimated_cost_usd=0.005)["allowed"] is False

    ledger.record_ai_usage(
        username="alice",
        provider="do_inference",
        model="llama3.3-70b-instruct",
        input_tokens=1000,
        output_tokens=1000,  # real cost ~ $0.0013, far below the estimate
        reservation_id=res["reservation_id"],
    )
    again = ledger.reserve_budget(username="alice", estimated_cost_usd=0.005)
    assert again["allowed"] is True
    assert again["user_month_reserved_usd"] == 0.0


def test_release_and_expiry_free_the_budget(tmp_path):
    ledger = _ledger(tmp_path)
    _set_budget(ledger, "alice", 0.010)

    r1 = ledger.reserve_budget(username="alice", estimated_cost_usd=0.009)
    assert r1["allowed"]
    assert ledger.reserve_budget(username="alice", estimated_cost_usd=0.009)["allowed"] is False
    ledger.release_reservation(r1["reservation_id"])
    r2 = ledger.reserve_budget(username="alice", estimated_cost_usd=0.009)
    assert r2["allowed"]

    # Expire r2 by hand (simulates a crashed worker); it must stop counting.
    past = (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat()
    with ledger._connect() as conn:
        conn.execute("UPDATE ai_budget_reservations SET expires_at = ?", (past,))
    assert ledger.reserve_budget(username="alice", estimated_cost_usd=0.009)["allowed"] is True


def test_free_providers_never_reserve_or_block(tmp_path):
    ledger = _ledger(tmp_path)
    _set_budget(ledger, "alice", 0.0)
    res = ledger.reserve_budget(username="alice", estimated_cost_usd=9.99, provider="ollama")
    assert res["allowed"] is True and res["reservation_id"] == 0


def test_org_cap_counts_open_reservations(tmp_path):
    ledger = _ledger(tmp_path)
    admin = _Actor(1, "admin", "admin")
    ledger.set_global_policy(
        admin,
        default_user_monthly_budget_usd=10.0,
        default_admin_monthly_budget_usd=10.0,
        global_monthly_cap_usd=0.010,
        enforce_hard_budget_stop=True,
        require_user_cost_consent=True,
    )
    _set_budget(ledger, "alice", 5.0)
    _set_budget(ledger, "bob", 5.0)
    assert ledger.reserve_budget(username="alice", estimated_cost_usd=0.008)["allowed"]
    blocked = ledger.reserve_budget(username="bob", estimated_cost_usd=0.008)
    assert blocked["allowed"] is False
    assert "Organization monthly AI budget cap" in blocked["reason"]


def test_usernames_are_case_insensitive_for_spend_and_budget(tmp_path):
    ledger = _ledger(tmp_path)
    _set_budget(ledger, "alice", 0.010)
    ledger.record_ai_usage(
        username="Alice", provider="do_inference", model="llama3.3-70b-instruct",
        input_tokens=10_000, output_tokens=10_000,
    )  # ~ $0.013 > budget
    res = ledger.reserve_budget(username="ALICE", estimated_cost_usd=0.001)
    assert res["allowed"] is False
    assert "Monthly AI budget limit" in res["reason"]


# ---------------------------------------------------------------- actor attribution


def test_actor_is_resolved_in_worker_threads_from_tenant_context():
    alice = _Actor(7, "alice")
    calls = []

    def _resolver(tenant_id: str, user_id: str):
        calls.append((tenant_id, user_id))
        return alice if (tenant_id, user_id) == ("tenant-a", "user-a") else None

    register_actor_resolver(_resolver)
    ctx = create_verified_context_issuer("test_issuer").issue(
        tenant_id="tenant-a", user_id="user-a", job_id="job-1"
    )

    def _worker():
        with tenant_job_scope(ctx):
            return get_current_ai_actor()

    # No actor bound on this thread; worker thread has no inherited ContextVar either.
    assert get_current_ai_actor() is None
    with ThreadPoolExecutor(max_workers=2) as pool:
        got = [f.result() for f in [pool.submit(_worker) for _ in range(4)]]
    assert all(a is alice for a in got)
    assert len(calls) <= 4  # cached after first lookups


def test_explicit_actor_wins_over_resolver():
    register_actor_resolver(lambda t, u: _Actor(9, "someone-else"))
    bound = _Actor(1, "bound-user")
    set_current_ai_actor(bound)
    assert get_current_ai_actor() is bound


# ---------------------------------------------------------------- fail-closed + integration


def _rts_with_do(tmp_path):
    vault = AdminCredentialVault(db_path=tmp_path / "vault.db", master_key_path=tmp_path / "vault.key")
    rts = RuntimeSecretsService(vault=vault)
    admin = _Actor(1, "admin", "admin")
    rts.save_credential(admin, key_name="do_model_access_key", value="do_key_abcdef123456", is_enabled=True)
    rts.save_credential(admin, key_name="do_polish_model", value="llama3.3-70b-instruct", is_enabled=True)
    rts.set_provider_priority(admin, ["do_inference", "human_only"])
    return rts


def test_unattributed_paid_call_blocked_in_server_mode(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    monkeypatch.delenv("LOCALAI_ALLOW_UNATTRIBUTED_AI", raising=False)
    assert unattributed_paid_ai_blocked() is True

    rts = _rts_with_do(tmp_path)
    ledger = _ledger(tmp_path)
    called = []
    with caplog.at_level(logging.WARNING):
        res = rts.call_active_ai_polisher(
            system_prompt="Polish",
            user_prompt="Text",
            usage_ledger=ledger,
            transport_fn=lambda u, h, p: (called.append(1) or "should not run"),
        )
    assert called == []
    assert res["budget_blocked"] is True
    assert "no signed-in user" in res["fallback_reason"]
    assert any("unattributed paid AI call" in r.getMessage() for r in caplog.records)


def test_unattributed_paid_call_allowed_in_desktop_mode_and_with_escape_hatch(tmp_path, monkeypatch):
    rts = _rts_with_do(tmp_path)
    ledger = _ledger(tmp_path)

    monkeypatch.setenv("APP_EXECUTION_MODE", "desktop")
    assert unattributed_paid_ai_blocked() is False
    res = rts.call_active_ai_polisher(
        system_prompt="Polish", user_prompt="Text", usage_ledger=ledger,
        transport_fn=lambda u, h, p: "ok-desktop",
    )
    assert res["text"] == "ok-desktop"

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    monkeypatch.setenv("LOCALAI_ALLOW_UNATTRIBUTED_AI", "1")
    assert unattributed_paid_ai_blocked() is False


def test_worker_thread_call_is_budgeted_and_logged_in_server_mode(tmp_path, monkeypatch):
    """The original bug: a paid call from a worker thread bypassed the budget and was never logged."""
    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    monkeypatch.delenv("LOCALAI_ALLOW_UNATTRIBUTED_AI", raising=False)
    rts = _rts_with_do(tmp_path)
    ledger = _ledger(tmp_path)
    _set_budget(ledger, "alice", 5.0)

    register_actor_resolver(lambda t, u: _Actor(7, "alice") if u == "user-a" else None)
    ctx = create_verified_context_issuer("test_issuer").issue(tenant_id="tenant-a", user_id="user-a", job_id="job-1")

    def _worker():
        with tenant_job_scope(ctx):
            return rts.call_active_ai_polisher(
                system_prompt="Polish", user_prompt="A paragraph.", usage_ledger=ledger,
                transport_fn=lambda u, h, p: "polished",
            )

    with ThreadPoolExecutor(max_workers=1) as pool:
        res = pool.submit(_worker).result()

    assert res["text"] == "polished" and res["used_fallback"] is False
    spend = ledger.get_user_spend("alice")
    assert spend["month_calls"] == 1 and spend["month_cost_usd"] > 0.0
    with ledger._connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM ai_budget_reservations").fetchone()[0] == 0


def test_failed_provider_call_releases_reservation(tmp_path):
    rts = _rts_with_do(tmp_path)
    ledger = _ledger(tmp_path)
    _set_budget(ledger, "alice", 5.0)

    def _boom(u, h, p):
        raise RuntimeError("network down")

    res = rts.call_active_ai_polisher(
        system_prompt="Polish", user_prompt="Text", actor=_Actor(7, "alice"),
        usage_ledger=ledger, transport_fn=_boom,
    )
    assert res["used_fallback"] is True
    with ledger._connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM ai_budget_reservations").fetchone()[0] == 0
    assert ledger.get_user_spend("alice")["month_calls"] == 0


def test_usage_logging_failure_is_logged_not_swallowed(tmp_path, caplog):
    rts = _rts_with_do(tmp_path)
    ledger = _ledger(tmp_path)
    _set_budget(ledger, "alice", 5.0)

    def _broken_record(**kwargs):
        raise sqlite_error()

    def sqlite_error():
        import sqlite3

        return sqlite3.OperationalError("database is locked")

    ledger.record_ai_usage = _broken_record  # type: ignore[assignment]
    with caplog.at_level(logging.ERROR):
        res = rts.call_active_ai_polisher(
            system_prompt="Polish", user_prompt="Text", actor=_Actor(7, "alice"),
            usage_ledger=ledger, transport_fn=lambda u, h, p: "polished",
        )
    assert res["text"] == "polished"
    assert any("AI usage NOT recorded" in r.getMessage() for r in caplog.records)
    with ledger._connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM ai_budget_reservations").fetchone()[0] == 0


def test_module_has_no_threading_local_actor():
    assert not hasattr(ai_usage_ledger, "_ACTOR_LOCAL")
