"""
tests/test_phase21_interactive_pipeline_multithread.py
------------------------------------------------------
Phase 21 100% offline verification for:
1. Deterministic parallel page processing (`run_parallel_page_stage`) + VPS worker caps.
2. Thread-safe `JobExecutionController` Pause / Resume / Cancel preserving completed pages.
3. Live Grammar Check Diff Inspector (`inspect_and_fix_page_grammar`, XSS-safe word diffs,
   and `EnhanceSafetyChecker` auto-revert on unsafe mutations).
4. Foolproof Dual-Mode Microservice Mesh (`service_mesh.py`): loopback SSRF guard,
   constant-time `X-LocalAI-Internal-Token` HMAC verification, `CircuitBreaker` tripping,
   and zero-downtime in-process fallback.
5. `BackgroundJobRunner` per-page stage ledger, aggregate grammar summary, and tenant-isolated
   Pause / Resume / Cancel controls.
6. Zero `PySide6`/`ui.*` headless guard + `SelfHealingManager.run_targeted_self_heal(check_service_mesh=True)`.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from services.background_job_runner import BackgroundJobRunner
from services.language_grammar_checker import (
    build_grammar_diff_html,
    inspect_and_fix_page_grammar,
)
from services.pipeline_controller import (
    JobCancelledByUser,
    JobExecutionController,
    compute_safe_worker_count,
    run_parallel_page_stage,
)
from services.self_healer import SelfHealingManager
from services.service_mesh import (
    SERVICE_CATALOG,
    CircuitBreaker,
    MicroserviceClient,
    validate_loopback_service_url,
    verify_internal_service_token,
)
from web_app import PipelineProgressEvent


# ---------------------------------------------------------------------------
# 1. Deterministic Parallel Ordering & VPS Worker Safety Caps
# ---------------------------------------------------------------------------

def test_01_parallel_page_stage_deterministic_ordering_and_vps_caps() -> None:
    # Local PyTorch IndicTrans2 MUST always stay capped at 1 worker
    assert compute_safe_worker_count(16, stage="local_indictrans2") == 1
    assert compute_safe_worker_count(None, stage="indictrans2") == 1
    # Low RAM VPS cap protects against OOM
    assert compute_safe_worker_count(8, stage="grammar", available_ram_mb=500.0) == 1
    assert compute_safe_worker_count(8, stage="grammar", available_ram_mb=1200.0) == 2
    assert compute_safe_worker_count(16, stage="grammar", available_ram_mb=8000.0) == 4

    items = [{"page_number": i, "text": f"Page {i} text"} for i in range(1, 9)]

    def _inverted_delay_worker(item: Dict[str, Any]) -> Dict[str, Any]:
        # Page 1 sleeps longest, Page 8 finishes fastest — tests strict 1..8 reassembly
        pn = int(item["page_number"])
        time.sleep(0.005 * (9 - pn))
        return {"page_number": pn, "out": f"processed-{pn}"}

    seq_res, seq_can = run_parallel_page_stage(items, _inverted_delay_worker, max_workers=1, stage="grammar")
    par_callbacks: List[int] = []
    par_res, par_can = run_parallel_page_stage(
        items,
        _inverted_delay_worker,
        max_workers=4,
        stage="grammar",
        on_item_done=lambda pn, res, ms: par_callbacks.append(pn),
    )

    assert seq_can is False and par_can is False
    assert par_res == seq_res
    assert [r["page_number"] for r in par_res] == list(range(1, 9))
    assert sorted(par_callbacks) == list(range(1, 9))


# ---------------------------------------------------------------------------
# 2. Pause / Resume / Cancel Preserves Completed Pages
# ---------------------------------------------------------------------------

def test_02_job_execution_controller_pause_resume_and_cancel_preserves_pages() -> None:
    ctrl = JobExecutionController()
    assert not ctrl.is_paused and not ctrl.is_cancelled

    # Pause blocks worker until resumed
    ctrl.pause()
    assert ctrl.is_paused
    resumed_flag = {"done": False}

    def _waiter() -> None:
        ok = ctrl.wait_if_paused_or_cancelled(poll_interval=0.02)
        resumed_flag["done"] = ok

    t = threading.Thread(target=_waiter, daemon=True)
    t.start()
    time.sleep(0.05)
    assert resumed_flag["done"] is False
    ctrl.resume()
    t.join(timeout=2.0)
    assert resumed_flag["done"] is True

    # Cancel halts remaining pages and preserves already completed pages
    items = [{"page_number": i} for i in range(1, 11)]

    def _cancel_after_3(item: Dict[str, Any]) -> Dict[str, Any]:
        pn = int(item["page_number"])
        if pn == 3:
            ctrl.cancel()
        return {"page_number": pn, "ok": True}

    res, was_cancelled = run_parallel_page_stage(
        items,
        _cancel_after_3,
        max_workers=1,
        stage="grammar",
        controller=ctrl,
    )
    assert was_cancelled is True
    assert [r["page_number"] for r in res] == [1, 2, 3]


# ---------------------------------------------------------------------------
# 3. Grammar Check Diff Inspector (XSS-Safe) & Safety Auto-Revert
# ---------------------------------------------------------------------------

def test_03_grammar_diff_inspector_xss_safe_and_safety_revert() -> None:
    # Real Hindi grammar fixes (period -> danda, duplicate word removal)
    rep = inspect_and_fix_page_grammar("यह एक और और किताब है . <script>alert(1)</script>", target_lang="hin")
    assert rep["safety_status"] == "passed"
    assert rep["corrections_count"] >= 2
    assert "।" in rep["corrected_text"]
    assert "removed_duplicate_words" in rep["applied_rules"]
    assert len(rep["rule_labels"]) == len(rep["applied_rules"])
    # XSS protection: raw <script> must NEVER appear unescaped in diff_html
    assert "<script>" not in rep["diff_html"]
    assert "&lt;script&gt;" in rep["diff_html"]

    # Safety Guard auto-revert when a rogue grammar rewrite drops a critical number/URL
    orig = "Invoice #98765 due on 2026-05-01 at https://example.com/pay."

    def _unsafe_mutator(txt: str, target_lang: str) -> Dict[str, Any]:
        return {
            "corrected_text": "Invoice due soon.",
            "applied_rules": ["rogue_drop"],
            "corrections_count": 1,
            "rule_family": "latin:eng",
        }

    reverted = inspect_and_fix_page_grammar(orig, target_lang="eng", grammar_fn=_unsafe_mutator)
    assert reverted["safety_status"] == "reverted"
    assert reverted["corrected_text"] == orig
    assert reverted["corrections_count"] == 0
    assert len(reverted["safety_warnings"]) >= 1
    assert "No changes required" in build_grammar_diff_html("same", "same")


# ---------------------------------------------------------------------------
# 4. Microservice Mesh: SSRF Guard, HMAC Token, Circuit Breaker & Fallback
# ---------------------------------------------------------------------------

def test_04_microservice_mesh_ssrf_token_circuit_breaker_and_fallback() -> None:
    # SSRF guard blocks any non-loopback host
    assert validate_loopback_service_url("http://127.0.0.1:8092/") == "http://127.0.0.1:8092"
    with pytest.raises(ValueError, match="Blocked non-loopback"):
        validate_loopback_service_url("http://169.254.169.254:8092")
    with pytest.raises(ValueError, match="Blocked non-loopback"):
        validate_loopback_service_url("https://evil.example.com/rpc")

    # Constant-time internal token check
    assert verify_internal_service_token("secret-123", expected="secret-123") is True
    assert verify_internal_service_token("wrong", expected="secret-123") is False
    assert verify_internal_service_token("", expected="secret-123") is False

    # Circuit breaker trips after 3 consecutive remote failures & seamlessly falls back in-process
    remote_attempts = {"n": 0}

    def _failing_http(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout: float) -> Dict[str, Any]:
        remote_attempts["n"] += 1
        assert "X-LocalAI-Internal-Token" in headers
        raise ConnectionRefusedError("simulated microservice down")

    client = MicroserviceClient(mode="distributed", failure_threshold=3, cooldown_seconds=60.0, http_caller=_failing_http)

    for i in range(5):
        out = client.call(
            "grammar_rag_service",
            "inspect_and_fix_page_grammar",
            {"val": i},
            fallback_fn=lambda pl: {"source": "inprocess_fallback", "val": pl["val"]},
        )
        assert out == {"source": "inprocess_fallback", "val": i}

    # Only 3 remote attempts should have occurred; calls 4 & 5 bypassed directly while circuit was OPEN
    assert remote_attempts["n"] == 3
    br_snap = client.get_breaker("grammar_rag_service").snapshot()
    assert br_snap["state"] == "OPEN"
    assert br_snap["total_fallbacks"] == 5

    client.reset_all_breakers()
    assert client.get_breaker("grammar_rag_service").state() == "CLOSED"


# ---------------------------------------------------------------------------
# 5. BackgroundJobRunner Per-Page Ledger, Grammar Summary & Pause/Cancel
# ---------------------------------------------------------------------------

def test_05_background_job_runner_per_page_ledger_grammar_summary_and_controls() -> None:
    runner = BackgroundJobRunner()
    gate_started = threading.Event()

    def _mock_pipeline(
        *,
        event_cb: Any,
        controller: JobExecutionController,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        for pn in (1, 2, 3):
            if not controller.wait_if_paused_or_cancelled(poll_interval=0.02):
                raise JobCancelledByUser("stopped")
            g_rep = inspect_and_fix_page_grammar(f"यह पृष्ठ {pn} है .", target_lang="hin")
            event_cb(
                PipelineProgressEvent(
                    kind="progress",
                    fraction=pn / 3.0,
                    message=f"Stage 3 Grammar page {pn}",
                    stage_num=3,
                    stage_total=5,
                    completed_pages=pn,
                    total_pages=3,
                    page_number=pn,
                    original_text=f"This is page {pn}.",
                    translated_text=g_rep["corrected_text"],
                    grammar_report=g_rep,
                    stage_elapsed_ms=12.5,
                    worker_count=2,
                )
            )
            if pn == 1:
                gate_started.set()
                time.sleep(0.15)
        return {"pages": []}

    jid = runner.start_job(
        tenant_id="tenant_a",
        user_id="user_1",
        original_filename="demo.pdf",
        source_lang="eng",
        target_langs=["hin"],
        runner_fn=_mock_pipeline,
    )
    assert gate_started.wait(timeout=3.0)
    # Tenant B cannot control Tenant A's job
    assert runner.cancel_job("tenant_b", jid) is False
    # Tenant A cancels cleanly -> preserves completed Page 1
    assert runner.cancel_job("tenant_a", jid) is True
    assert runner.wait_for_job("tenant_a", jid, timeout=3.0)

    snap = runner.get_job("tenant_a", jid)
    assert snap is not None
    assert snap["status"] == "cancelled"
    assert 1 in snap["page_states"]
    assert snap["page_states"][1]["stage_status"][3] == "done"
    assert snap["page_states"][1]["grammar_report"]["corrections_count"] >= 1
    assert snap["grammar_summary"]["pages_checked"] >= 1
    assert snap["grammar_summary"]["total_corrections"] >= 1
    partial = runner.get_partial_editor_bundle("tenant_a", jid)
    assert partial is not None and partial["page_count"] >= 1


# ---------------------------------------------------------------------------
# 6. Headless Import Guard & SelfHealer Microservice Mesh Reporting
# ---------------------------------------------------------------------------

def test_06_headless_import_guard_and_self_healer_mesh(tmp_path: Path) -> None:
    for rel in (
        "services/pipeline_controller.py",
        "services/service_mesh.py",
        "services/language_grammar_checker.py",
        "services/background_job_runner.py",
        "scripts/run_microservice.py",
        "web_app.py",
    ):
        src = Path(_REPO_ROOT, rel).read_text(encoding="utf-8")
        assert "import PySide6" not in src and "from PySide6" not in src
        assert "from ui." not in src and "import ui." not in src

    healer = SelfHealingManager(base_dir=tmp_path, storage_root=tmp_path / "storage")
    rep = healer.run_targeted_self_heal(
        check_directories=False,
        check_sqlite=False,
        check_configs=False,
        check_dependencies=False,
        probe_ollama=False,
        check_models_and_abi=False,
        check_rag_and_tm=False,
        check_job_locks=False,
        check_service_mesh=True,
    )
    assert len(rep["service_mesh"]) == len(SERVICE_CATALOG) == 6
    assert any("Microservice Mesh" in a["aspect"] for a in rep["actions_taken"])
