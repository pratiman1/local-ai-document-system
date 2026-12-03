"""
Phase 7 Tests:
1. Headless imports with PySide6 blocked and zero `ui/` imports.
2. `indictrans2_inference_slot()` strict serialization of concurrent threads.
3. `ThreadMonitorRegistry` lifecycle (`queued` -> `running` -> `completed` / `failed`),
   strict exception capture, secret redaction, SQLite audit logging, bounded online AI
   context propagation, and strict tenant isolation.
4. `recommend_cloud_infra()` monotonic scaling (Tier 1 -> Tier 2 -> Tier 3) and
   explicit OOM warning when Docling + IndicTrans2 run on constrained 8 GB RAM.
"""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import List

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pytest

from services.auth_db import AuthDatabase
from services.cloud_advisor import recommend_cloud_infra
from services.keychain_manager import _REQUEST_CREDENTIALS, get_api_key
from services.tenant_context import get_current_tenant_context
from services.thread_manager import (
    ThreadMonitorRegistry,
    indictrans2_inference_slot,
    run_bounded_online_ai_tasks,
    sanitize_error_message,
)


def test_phase7_headless_imports_zero_pyside6_and_ui() -> None:
    """Verify thread_manager, cloud_advisor, and web_app import cleanly with PySide6 blocked."""
    project_root = Path(__file__).resolve().parents[1]
    script = (
        "import sys\n"
        "class _BlockPySide6:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'PySide6' or fullname.startswith('PySide6.'):\n"
        "            raise ImportError('PySide6 blocked in headless test')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockPySide6())\n"
        "import services.thread_manager\n"
        "import services.cloud_advisor\n"
        "import web_app\n"
        "bad = [m for m in sys.modules if m == 'PySide6' or m.startswith('PySide6.') or m == 'ui' or m.startswith('ui.')]\n"
        "assert not bad, f'Forbidden UI modules loaded: {bad}'\n"
        "print('HEADLESS_PHASE7_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert "HEADLESS_PHASE7_OK" in proc.stdout


def test_indictrans2_inference_slot_strictly_serializes_concurrent_threads() -> None:
    """Two concurrent threads entering indictrans2_inference_slot must never overlap inside the lock."""
    registry = ThreadMonitorRegistry()
    test_lock = threading.Lock()
    barrier = threading.Barrier(2)
    counter_lock = threading.Lock()
    active_inside = 0
    max_overlap = 0
    execution_intervals: List[tuple[float, float]] = []

    def _worker(idx: int) -> None:
        nonlocal active_inside, max_overlap
        rec_id = registry.register_thread(
            job_id=f"job_ml_{idx}",
            tenant_id=f"ten_{idx}",
            task_type="indictrans2_test",
        )
        barrier.wait()
        with indictrans2_inference_slot(
            job_id=f"job_ml_{idx}",
            tenant_id=f"ten_{idx}",
            registry=registry,
            record_id=rec_id,
            lock=test_lock,
        ):
            t_start = time.monotonic()
            with counter_lock:
                active_inside += 1
                max_overlap = max(max_overlap, active_inside)
            time.sleep(0.08)
            with counter_lock:
                active_inside -= 1
            t_end = time.monotonic()
            execution_intervals.append((t_start, t_end))
        registry.complete_thread(rec_id)

    t1 = threading.Thread(target=_worker, args=(1,))
    t2 = threading.Thread(target=_worker, args=(2,))
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert not t1.is_alive() and not t2.is_alive()
    assert max_overlap == 1, f"Expected strictly serialized ML execution (max_overlap=1), got {max_overlap}"
    assert len(execution_intervals) == 2
    intervals_sorted = sorted(execution_intervals, key=lambda pair: pair[0])
    assert intervals_sorted[0][1] <= intervals_sorted[1][0] + 0.005


def test_thread_registry_lifecycle_error_redaction_and_tenant_isolation(tmp_path: Path) -> None:
    """
    Verify:
    - Lifecycle transitions: queued -> running -> completed / failed
    - Uncaught exceptions are recorded strictly + logged to SQLite audit_logs
    - API keys / bearer tokens are redacted from error messages & SQLite
    - Tenant A cannot see Tenant B's threads unless include_all=True (admin)
    - Bounded online AI runner propagates tenant_job_scope and request_credentials_scope
    """
    auth_db = AuthDatabase(tmp_path / "auth.db")
    user_a = auth_db.register_user(
        username="alice_p7",
        email="alice_p7@example.com",
        password="StrongPass123!",
        full_name="Alice P7",
    )
    user_b = auth_db.register_user(
        username="bob_p7",
        email="bob_p7@example.com",
        password="StrongPass456!",
        full_name="Bob P7",
    )
    tok_a = auth_db.create_session(user_a)
    ctx_a = auth_db.mint_verified_context_for_session(tok_a)

    registry = ThreadMonitorRegistry()

    # 1. Tenant A successful lifecycle
    rec_ok = registry.register_thread(
        job_id="job_a_ok",
        tenant_id=user_a.tenant_id,
        user_id=user_a.user_id,
        task_type="multilang_pipeline",
    )
    assert registry.list_threads(tenant_id=user_a.tenant_id)[0]["status"] == "queued"

    out = registry.run_monitored(rec_ok, lambda x: x * 2, 21, stage="Translating", auth_db=auth_db)
    assert out == 42
    rows_a = registry.list_threads(tenant_id=user_a.tenant_id)
    assert rows_a[0]["status"] == "completed"
    assert rows_a[0]["error_message"] is None

    # 2. Tenant B failing thread with embedded secrets -> must capture, redact, audit-log, and re-raise
    secret_api_key = "sk-ant-supersecretkey987654"
    secret_bearer = "Bearer eyJhbGciOiJIUzI1NiJ9.secretpayload"
    rec_fail = registry.register_thread(
        job_id="job_b_fail",
        tenant_id=user_b.tenant_id,
        user_id=user_b.user_id,
        task_type="online_ai_polish",
    )

    def _boom() -> None:
        raise RuntimeError(f"Provider rejected api_key={secret_api_key} with {secret_bearer}")

    with pytest.raises(RuntimeError):
        registry.run_monitored(rec_fail, _boom, stage="Calling AI", auth_db=auth_db)

    # Tenant isolation: Tenant A must NOT see Tenant B's thread
    a_ids = {r["job_id"] for r in registry.list_threads(tenant_id=user_a.tenant_id)}
    b_ids = {r["job_id"] for r in registry.list_threads(tenant_id=user_b.tenant_id)}
    all_ids = {r["job_id"] for r in registry.list_threads(include_all=True)}
    assert a_ids == {"job_a_ok"}
    assert b_ids == {"job_b_fail"}
    assert {"job_a_ok", "job_b_fail"}.issubset(all_ids)

    # Strict error redaction check
    fail_row = registry.list_threads(tenant_id=user_b.tenant_id)[0]
    assert fail_row["status"] == "failed"
    assert fail_row["error_type"] == "RuntimeError"
    assert secret_api_key not in (fail_row["error_message"] or "")
    assert "secretpayload" not in (fail_row["error_message"] or "")
    assert "[REDACTED]" in (fail_row["error_message"] or "")

    # Verify SQLite audit log recorded worker.thread_error without leaking secrets
    audit_b = auth_db.list_audit_events_for_tenant(user_b.tenant_id, limit=10)
    assert any(ev["event_type"] == "worker.thread_error" and ev["outcome"] == "failed" for ev in audit_b)
    db_bytes = (tmp_path / "auth.db").read_bytes()
    assert secret_api_key.encode("utf-8") not in db_bytes
    assert b"secretpayload" not in db_bytes

    # 3. Bounded online AI parallel runner propagates tenant_job_scope & request_credentials_scope
    ephemeral_key = "sk-openai-bounded-worker-777"

    def _ai_worker(page_num: int) -> tuple[int, str, str]:
        cur_ctx = get_current_tenant_context()
        cur_key = get_api_key("openai") or ""
        return (page_num, cur_ctx.tenant_id if cur_ctx else "", cur_key)

    results = run_bounded_online_ai_tasks(
        [1, 2, 3],
        _ai_worker,
        ctx=ctx_a,
        creds={"openai": ephemeral_key},
        max_workers=2,
        registry=registry,
        auth_db=auth_db,
    )
    assert results == [
        (1, user_a.tenant_id, ephemeral_key),
        (2, user_a.tenant_id, ephemeral_key),
        (3, user_a.tenant_id, ephemeral_key),
    ]
    assert _REQUEST_CREDENTIALS.get() is None


def test_cloud_infra_advisor_monotonic_tiers_and_docling_oom_warning() -> None:
    """Verify Tier 1 -> Tier 2 -> Tier 3 monotonic scaling and Docling 8 GB OOM warning."""
    tier1 = recommend_cloud_infra(
        concurrent_users=2,
        avg_pages_per_doc=15,
        docs_per_day=10,
        scanned_ocr_percent=20,
        target_languages_per_job=1,
        use_docling_parser=False,
        use_online_ai_polish=False,
    )
    tier1_docling = recommend_cloud_infra(
        concurrent_users=2,
        avg_pages_per_doc=15,
        docs_per_day=10,
        scanned_ocr_percent=20,
        target_languages_per_job=1,
        use_docling_parser=True,
        use_online_ai_polish=False,
    )
    tier2 = recommend_cloud_infra(
        concurrent_users=12,
        avg_pages_per_doc=40,
        docs_per_day=50,
        scanned_ocr_percent=40,
        target_languages_per_job=2,
        use_docling_parser=False,
        use_online_ai_polish=True,
    )
    tier3 = recommend_cloud_infra(
        concurrent_users=60,
        avg_pages_per_doc=120,
        docs_per_day=200,
        scanned_ocr_percent=60,
        target_languages_per_job=3,
        use_docling_parser=True,
        use_online_ai_polish=True,
    )

    assert tier1["tier_level"] == 1
    assert tier2["tier_level"] == 2
    assert tier3["tier_level"] == 3

    # Monotonic scaling of RAM, storage, and ML workers
    assert tier1["peak_ram_gb"] < tier2["peak_ram_gb"] < tier3["peak_ram_gb"]
    assert tier1["recommended_storage_gb"] <= tier2["recommended_storage_gb"] < tier3["recommended_storage_gb"]
    assert tier1["recommended_ml_workers"] <= tier2["recommended_ml_workers"] <= tier3["recommended_ml_workers"]

    # Explicit OOM warning when Docling + IndicTrans2 enabled on Tier 1 (8 GB Droplet)
    assert tier1_docling["tier_level"] == 1
    assert any("OOM" in w or "8 GB" in w for w in tier1_docling["bottleneck_warnings"])

    # Direct sanitizer sanity check
    assert "sk-secret123456" not in sanitize_error_message("Failed with sk-secret123456")
