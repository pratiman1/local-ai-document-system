"""
tests/test_phase2c_isolation.py
-------------------------------
Comprehensive offline multi-tenant data isolation test suite for Phase 2C.
Uses strictly temporary directories (tmp_path) and synthetic bytes/files.
Zero customer documents, zero network requests, zero model downloads.

Covers:
 1. Tenant A cannot access Tenant B uploads.
 2. Tenant A cannot access Tenant B exports.
 3. Tenant A cannot access Tenant B checkpoints.
 4. Tenant A cannot access Tenant B recovery files.
 5. Tenant A cannot access Tenant B cache entries (even for identical SHA-256 files).
 6. Path traversal attempts (.., separators, absolute paths, null bytes, symlinks) rejected.
 7. Filename collisions do not overwrite another job's or upload's files.
 8. Missing or unverified tenant context is rejected in server mode.
 9. Missing job context is rejected where required.
10. Context is cleaned up after exceptions (including composed credential scope).
11. Concurrent jobs (threads, asyncio tasks, background worker binding) never leak context.
12. Desktop mode continues to work without regression.
13. Audit logs are strictly isolated by tenant and job with zero content/secret leakage.
"""

import asyncio
import json
import os
import sys
import threading
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _make_synthetic_pdf(path: Path, payload: bytes = b"%PDF-1.4\n%Synthetic test fixture\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


# =========================================================================
# 1 & 2. Upload & Export Isolation Between Tenants
# =========================================================================

def test_01_tenant_a_cannot_access_tenant_b_uploads(monkeypatch, tmp_path):
    from services.tenant_context import TenantJobContext, CrossTenantAccessError
    from services.storage_manager import StorageManager

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    sm = StorageManager(base_dir=tmp_path / "storage")

    ctx_a = TenantJobContext.from_verified_auth("tenant_alpha", user_id="u1", job_id="job_1")
    ctx_b = TenantJobContext.from_verified_auth("tenant_beta", user_id="u2", job_id="job_1")

    upload_b = sm.allocate_upload_path("secret_contract.pdf", context=ctx_b)
    upload_b.write_bytes(b"%PDF-1.4 Tenant B Confidential")

    # Tenant B owns its upload; Tenant A must be rejected
    assert sm.verify_path_ownership(upload_b, context=ctx_b) == upload_b.resolve()
    with pytest.raises(CrossTenantAccessError):
        sm.verify_path_ownership(upload_b, context=ctx_a)

    # Tenant A's upload directory is completely separate and does not contain Tenant B's file
    dir_a = sm.get_uploads_dir(ctx_a)
    dir_b = sm.get_uploads_dir(ctx_b)
    assert dir_a != dir_b
    assert not (dir_a / upload_b.name).exists()


def test_02_tenant_a_cannot_access_tenant_b_exports(monkeypatch, tmp_path):
    from services.tenant_context import TenantJobContext, CrossTenantAccessError
    from services.storage_manager import StorageManager

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    sm = StorageManager(base_dir=tmp_path / "storage")

    ctx_a = TenantJobContext.from_verified_auth("tenant_alpha", job_id="job_99")
    ctx_b = TenantJobContext.from_verified_auth("tenant_beta", job_id="job_99")

    export_b = sm.allocate_export_path("translated_book.pdf", context=ctx_b)
    export_b.write_bytes(b"%PDF-1.4 Tenant B Export")

    assert sm.verify_path_ownership(export_b, context=ctx_b) == export_b.resolve()
    with pytest.raises(CrossTenantAccessError):
        sm.verify_path_ownership(export_b, context=ctx_a)


# =========================================================================
# 3 & 5. Checkpoint & Cache Isolation (Identical Content SHA-256!)
# =========================================================================

def test_03_and_05_tenant_a_cannot_access_tenant_b_checkpoints_or_cache(monkeypatch, tmp_path):
    from services.tenant_context import TenantJobContext, CrossTenantAccessError
    from services.storage_manager import StorageManager
    from services.cache_manager import (
        save_document_checkpoint,
        load_document_checkpoint,
        save_document_units,
        load_document_units,
        get_document_checkpoint_path,
    )

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    sm = StorageManager(base_dir=tmp_path / "storage")

    ctx_a = TenantJobContext.from_verified_auth("tenant_alpha", user_id="ua", job_id="job_shared")
    ctx_b = TenantJobContext.from_verified_auth("tenant_beta", user_id="ub", job_id="job_shared")

    # Both tenants upload byte-identical PDFs (EXACT same SHA-256!)
    identical_bytes = b"%PDF-1.4 Identical Content Payload 1234567890"
    pdf_a = _make_synthetic_pdf(sm.allocate_upload_path("report.pdf", context=ctx_a), identical_bytes)
    pdf_b = _make_synthetic_pdf(sm.allocate_upload_path("report.pdf", context=ctx_b), identical_bytes)

    # Tenant B writes both a job-scoped checkpoint and a tenant-scoped cache entry + units
    ckpt_b_path = save_document_checkpoint(
        pdf_b,
        {"pages": {"1": {"translated_text": "Tenant B Secret Translation"}}},
        target_lang="hin",
        context=ctx_b,
        storage_manager=sm,
        scope="job",
    )
    cache_b_path = save_document_checkpoint(
        pdf_b,
        {"pages": {"1": {"translated_text": "Tenant B Tenant-Cache Entry"}}},
        target_lang="hin",
        context=ctx_b,
        storage_manager=sm,
        scope="tenant",
    )
    save_document_units(
        pdf_b,
        {"pages": {"1": [{"unit_id": "p1_u1", "hindi_text": "Tenant B Secret Unit"}]}},
        target_lang="hin",
        context=ctx_b,
        storage_manager=sm,
        scope="job",
    )

    # Tenant A must see None (cache miss), NEVER Tenant B's checkpoint, cache, or units
    assert load_document_checkpoint(pdf_a, "hin", context=ctx_a, storage_manager=sm, scope="job") is None
    assert load_document_checkpoint(pdf_a, "hin", context=ctx_a, storage_manager=sm, scope="tenant") is None
    assert load_document_units(pdf_a, target_lang="hin", context=ctx_a, storage_manager=sm, scope="job") is None

    # Tenant B reads its own entries cleanly
    loaded_b = load_document_checkpoint(pdf_b, "hin", context=ctx_b, storage_manager=sm, scope="job")
    assert loaded_b["pages"]["1"]["translated_text"] == "Tenant B Secret Translation"
    assert "source_path" not in loaded_b["_metadata"]  # No host filesystem path leaked in server mode
    assert loaded_b["_metadata"]["tenant_id"] == "tenant_beta"

    # Direct path ownership check rejects Tenant A accessing Tenant B's checkpoint path
    with pytest.raises(CrossTenantAccessError):
        sm.verify_path_ownership(ckpt_b_path, context=ctx_a)
    with pytest.raises(CrossTenantAccessError):
        sm.verify_path_ownership(cache_b_path, context=ctx_a, require_job=False)

    # Tampered metadata defense: if a file with Tenant B metadata sits in Tenant A's path, reject!
    ckpt_a_path = get_document_checkpoint_path(pdf_a, "hin", context=ctx_a, storage_manager=sm, scope="job")
    ckpt_a_path.write_text(ckpt_b_path.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(CrossTenantAccessError):
        load_document_checkpoint(pdf_a, "hin", context=ctx_a, storage_manager=sm, scope="job")


# =========================================================================
# 4. Recovery File Isolation (BookEnhanceWorkerThread + OCR + Translation)
# =========================================================================

def test_04_tenant_a_cannot_access_tenant_b_recovery_files(monkeypatch, tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from services.tenant_context import TenantJobContext, CrossTenantAccessError
    from services.storage_manager import StorageManager
    from services.book_enhance_worker import BookEnhanceWorkerThread
    from ocr.ocr_pipeline import get_recovery_file_path
    from translation.translation_pipeline import get_translation_recovery_path

    _ = QApplication.instance() or QApplication([])
    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    sm = StorageManager(base_dir=tmp_path / "storage")

    ctx_a = TenantJobContext.from_verified_auth("tenant_alpha", job_id="job_1")
    ctx_b = TenantJobContext.from_verified_auth("tenant_beta", job_id="job_1")

    worker_a = BookEnhanceWorkerThread(
        pages_data=[{"page_number": 1, "text": "A", "translated_text": "अ"}],
        doc_stem="report",
        tenant_context=ctx_a,
        storage_manager=sm,
    )
    worker_b = BookEnhanceWorkerThread(
        pages_data=[{"page_number": 1, "text": "B", "translated_text": "ब"}],
        doc_stem="report",
        tenant_context=ctx_b,
        storage_manager=sm,
    )

    rec_a = worker_a.get_recovery_file_path()
    rec_b = worker_b.get_recovery_file_path()
    assert rec_a != rec_b
    assert "tenant_alpha" in str(rec_a)
    assert "tenant_beta" in str(rec_b)

    worker_b._save_recovery_checkpoint({1: {"status": "Done", "enhanced_translation": "B"}}, 1)
    assert rec_b.is_file()
    assert not rec_a.is_file()

    # Tenant A cannot claim ownership of Tenant B's recovery file
    with pytest.raises(CrossTenantAccessError):
        sm.verify_path_ownership(rec_b, context=ctx_a)

    # OCR and translation recovery paths are also strictly isolated by tenant/job
    ocr_a = get_recovery_file_path("report.pdf", context=ctx_a, storage_manager=sm)
    ocr_b = get_recovery_file_path("report.pdf", context=ctx_b, storage_manager=sm)
    trans_a = get_translation_recovery_path("report", context=ctx_a, storage_manager=sm)
    trans_b = get_translation_recovery_path("report", context=ctx_b, storage_manager=sm)
    assert ocr_a != ocr_b and trans_a != trans_b
    with pytest.raises(CrossTenantAccessError):
        sm.verify_path_ownership(ocr_b, context=ctx_a)
    with pytest.raises(CrossTenantAccessError):
        sm.verify_path_ownership(trans_b, context=ctx_a)


# =========================================================================
# 6. Path Traversal Rejection (Filenames, IDs, Stems, Langs, Symlinks)
# =========================================================================

def test_06_path_traversal_attempts_are_rejected(monkeypatch, tmp_path):
    from services.tenant_context import TenantJobContext, TenantIsolationError
    from services.storage_manager import (
        StorageManager,
        PathTraversalError,
        sanitize_filename,
        sanitize_stem,
        resolve_within,
    )
    from services.cache_manager import get_document_checkpoint_path
    from services.book_enhance_worker import BookEnhanceWorkerThread

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    sm = StorageManager(base_dir=tmp_path / "storage")
    ctx = TenantJobContext.from_verified_auth("tenant_safe", job_id="job_safe")

    # Malicious tenant_id / job_id / user_id rejected
    for bad_id in ("../other", "tenant/sub", "tenant\\sub", "..", "", "a b", "tenant\x00x"):
        with pytest.raises(TenantIsolationError):
            TenantJobContext.from_verified_auth(bad_id, job_id="job_1")
        with pytest.raises(TenantIsolationError):
            TenantJobContext.from_verified_auth("tenant_1", job_id=bad_id)

    # Malicious filenames rejected
    for bad_name in (
        "../secret.pdf",
        "..\\secret.pdf",
        "/etc/passwd",
        "subdir/file.pdf",
        ".hidden.pdf",
        "file\x00.pdf",
        "C:\\Windows\\system.ini",
    ):
        with pytest.raises(PathTraversalError):
            sanitize_filename(bad_name)
        with pytest.raises(PathTraversalError):
            sm.allocate_upload_path(bad_name, context=ctx)

    # Malicious doc_stem in BookEnhanceWorkerThread rejected (both server AND desktop modes!)
    for mode in ("server", "desktop"):
        monkeypatch.setenv("APP_EXECUTION_MODE", mode)
        for bad_stem in ("../../etc/passwd", "../other_tenant", "a/b/../c", "bad\x00stem"):
            with pytest.raises(PathTraversalError):
                sanitize_stem(bad_stem)
            w = BookEnhanceWorkerThread(
                pages_data=[],
                doc_stem=bad_stem,
                tenant_context=ctx if mode == "server" else None,
                storage_manager=sm,
            )
            with pytest.raises(PathTraversalError):
                w.get_recovery_file_path()

    # Malicious target_lang in cache_manager rejected
    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    pdf = _make_synthetic_pdf(sm.allocate_upload_path("ok.pdf", context=ctx))
    with pytest.raises(TenantIsolationError):
        get_document_checkpoint_path(pdf, target_lang="../../evil", context=ctx, storage_manager=sm)

    # Symlink escape outside tenant boundary rejected
    uploads_dir = sm.get_uploads_dir(ctx)
    outside_file = tmp_path / "outside_secret.txt"
    outside_file.write_text("outside", encoding="utf-8")
    escape_link = uploads_dir / "escape_link.pdf"
    escape_link.symlink_to(outside_file)
    with pytest.raises(PathTraversalError):
        resolve_within(uploads_dir, "escape_link.pdf")


# =========================================================================
# 7. Filename Collisions Never Overwrite Another Job's or Upload's Files
# =========================================================================

def test_07_filename_collisions_do_not_overwrite_files(monkeypatch, tmp_path):
    from services.tenant_context import TenantJobContext
    from services.storage_manager import StorageManager

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    sm = StorageManager(base_dir=tmp_path / "storage")

    ctx_j1 = TenantJobContext.from_verified_auth("tenant_a", job_id="job_1")
    ctx_j2 = TenantJobContext.from_verified_auth("tenant_a", job_id="job_2")

    # Same filename uploaded twice in same job -> unique IDs prevent collision
    p1 = sm.allocate_upload_path("report.pdf", context=ctx_j1)
    p2 = sm.allocate_upload_path("report.pdf", context=ctx_j1)
    p1.write_bytes(b"first-upload")
    p2.write_bytes(b"second-upload")
    assert p1 != p2
    assert p1.name != "report.pdf"  # Original filename is never the sole storage identifier
    assert p1.read_bytes() == b"first-upload"
    assert p2.read_bytes() == b"second-upload"

    # Same filename in job_2 -> isolated directory and non-colliding
    p3 = sm.allocate_upload_path("report.pdf", context=ctx_j2)
    p3.write_bytes(b"job-2-upload")
    assert p3.parent != p1.parent
    assert p1.read_bytes() == b"first-upload"
    assert p3.read_bytes() == b"job-2-upload"


# =========================================================================
# 8 & 9. Missing / Unverified Tenant Context & Missing Job Context Rejected
# =========================================================================

def test_08_missing_or_unverified_tenant_context_rejected_in_server_mode(monkeypatch, tmp_path):
    from services.tenant_context import (
        TenantJobContext,
        TenantIsolationError,
        MissingTenantContextError,
        tenant_job_scope,
    )
    from services.storage_manager import StorageManager
    from services.cache_manager import get_document_cache_dir
    from services.audit_logger import log_ai_request, get_ai_audit_log
    from services.book_enhance_worker import BookEnhanceWorkerThread

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    sm = StorageManager(base_dir=tmp_path / "storage")
    sample_pdf = _make_synthetic_pdf(tmp_path / "sample.pdf")

    # Missing tenant context rejected everywhere in server mode
    with pytest.raises(MissingTenantContextError):
        sm.get_uploads_dir()
    with pytest.raises(MissingTenantContextError):
        sm.get_exports_dir()
    with pytest.raises(MissingTenantContextError):
        get_document_cache_dir(sample_pdf, storage_manager=sm)
    with pytest.raises(MissingTenantContextError):
        log_ai_request("openai", "gpt-4o-mini", 100, storage_manager=sm)
    with pytest.raises(MissingTenantContextError):
        get_ai_audit_log(storage_manager=sm)
    w = BookEnhanceWorkerThread(pages_data=[], doc_stem="doc", storage_manager=sm)
    with pytest.raises(MissingTenantContextError):
        w.get_recovery_file_path()

    # Unverified context (verified=False, e.g. raw untrusted input) rejected in server mode!
    unverified_ctx = TenantJobContext(tenant_id="tenant_spoof", job_id="job_1", verified=False)
    with pytest.raises(TenantIsolationError, match="Unverified"):
        with tenant_job_scope(unverified_ctx):
            pass
    with pytest.raises(TenantIsolationError, match="Unverified"):
        sm.get_uploads_dir(context=unverified_ctx)


def test_09_missing_job_context_rejected_where_required(monkeypatch, tmp_path):
    from services.tenant_context import TenantJobContext, MissingJobContextError
    from services.storage_manager import StorageManager
    from services.cache_manager import get_document_cache_dir
    from services.audit_logger import log_ai_request, get_ai_audit_log
    from services.book_enhance_worker import BookEnhanceWorkerThread

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    sm = StorageManager(base_dir=tmp_path / "storage")
    sample_pdf = _make_synthetic_pdf(tmp_path / "sample.pdf")

    tenant_only_ctx = TenantJobContext.from_verified_auth("tenant_alpha", user_id="u1", job_id=None)

    with pytest.raises(MissingJobContextError):
        sm.get_job_root(tenant_only_ctx)
    with pytest.raises(MissingJobContextError):
        sm.get_uploads_dir(tenant_only_ctx)
    with pytest.raises(MissingJobContextError):
        sm.get_exports_dir(tenant_only_ctx)
    with pytest.raises(MissingJobContextError):
        get_document_cache_dir(sample_pdf, context=tenant_only_ctx, storage_manager=sm, scope="job")
    with pytest.raises(MissingJobContextError):
        log_ai_request("openai", "gpt-4o-mini", 100, context=tenant_only_ctx, storage_manager=sm)
    with pytest.raises(MissingJobContextError):
        get_ai_audit_log(context=tenant_only_ctx, storage_manager=sm)
    w = BookEnhanceWorkerThread(pages_data=[], doc_stem="doc", tenant_context=tenant_only_ctx, storage_manager=sm)
    with pytest.raises(MissingJobContextError):
        w.get_recovery_file_path()


# =========================================================================
# 10. Context Cleanup After Exceptions & Coexistence with Phase 2B Credentials
# =========================================================================

def test_10_context_cleaned_up_after_exception_and_coexists_with_credentials(monkeypatch):
    from services.tenant_context import (
        TenantJobContext,
        tenant_job_scope,
        get_current_tenant_context,
    )
    from services.keychain_manager import get_api_key

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    ctx = TenantJobContext.from_verified_auth("tenant_err", user_id="u1", job_id="job_err")
    assert get_current_tenant_context() is None

    with pytest.raises(RuntimeError, match="boom"):
        with tenant_job_scope(ctx, credentials={"openai": "sk-transient-job-key"}):
            assert get_current_tenant_context() == ctx
            assert get_api_key("openai") == "sk-transient-job-key"
            raise RuntimeError("boom")

    # Both tenant context AND request credentials must be completely cleared
    assert get_current_tenant_context() is None
    assert get_api_key("openai") is None


# =========================================================================
# 11. Concurrent Jobs (Threads, Asyncio Tasks, Background Workers) No Leakage
# =========================================================================

def test_11_concurrent_jobs_never_leak_tenant_context(monkeypatch, tmp_path):
    from services.tenant_context import (
        TenantJobContext,
        tenant_job_scope,
        get_current_tenant_context,
        bind_context_to_callable,
    )
    from services.storage_manager import StorageManager

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    sm = StorageManager(base_dir=tmp_path / "storage")

    ctx_a = TenantJobContext.from_verified_auth("tenant_alpha", user_id="ua", job_id="job_a")
    ctx_b = TenantJobContext.from_verified_auth("tenant_beta", user_id="ub", job_id="job_b")

    # 11a. Concurrent OS threads with barrier synchronization
    barrier = threading.Barrier(3)
    seen_threads = {}

    def run_thread(name, ctx):
        if ctx is not None:
            with tenant_job_scope(ctx):
                barrier.wait()
                cur = get_current_tenant_context()
                up_dir = sm.get_uploads_dir()
                seen_threads[name] = (cur.tenant_id, cur.job_id, str(up_dir))
                barrier.wait()
        else:
            barrier.wait()
            seen_threads[name] = get_current_tenant_context()
            barrier.wait()

    threads = [
        threading.Thread(target=run_thread, args=("A", ctx_a)),
        threading.Thread(target=run_thread, args=("B", ctx_b)),
        threading.Thread(target=run_thread, args=("NONE", None)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert seen_threads["A"][:2] == ("tenant_alpha", "job_a")
    assert "tenant_alpha" in seen_threads["A"][2]
    assert seen_threads["B"][:2] == ("tenant_beta", "job_b")
    assert "tenant_beta" in seen_threads["B"][2]
    assert seen_threads["NONE"] is None

    # 11b. Concurrent asyncio tasks
    async def async_job(ctx):
        with tenant_job_scope(ctx):
            await asyncio.sleep(0.01)
            c1 = get_current_tenant_context()
            await asyncio.sleep(0.01)
            c2 = get_current_tenant_context()
            return (c1.tenant_id, c1.job_id), (c2.tenant_id, c2.job_id)

    async def run_all():
        return await asyncio.gather(async_job(ctx_a), async_job(ctx_b))

    res_a, res_b = asyncio.run(run_all())
    assert res_a == (("tenant_alpha", "job_a"), ("tenant_alpha", "job_a"))
    assert res_b == (("tenant_beta", "job_b"), ("tenant_beta", "job_b"))

    # 11c. Explicit context propagation to a background worker thread via bind_context_to_callable
    bg_seen = {}

    def bg_task():
        c = get_current_tenant_context()
        bg_seen["tenant"] = c.tenant_id if c else None
        bg_seen["job"] = c.job_id if c else None

    bound = bind_context_to_callable(bg_task, context=ctx_a)
    bg_thread = threading.Thread(target=bound)
    bg_thread.start()
    bg_thread.join()
    assert bg_seen == {"tenant": "tenant_alpha", "job": "job_a"}
    assert get_current_tenant_context() is None


# =========================================================================
# 12. Desktop Mode Compatibility
# =========================================================================

def test_12_desktop_mode_continues_to_work(monkeypatch, tmp_path):
    from config.settings import UPLOADS_DIR, EXPORTS_DIR
    from services.storage_manager import StorageManager
    from services.cache_manager import save_document_checkpoint, load_document_checkpoint, CHECKPOINTS_BASE_DIR
    from services.book_enhance_worker import BookEnhanceWorkerThread

    monkeypatch.setenv("APP_EXECUTION_MODE", "desktop")
    sm = StorageManager(base_dir=tmp_path / "storage")

    # Desktop paths resolve to existing uploads/ and exports/ without requiring tenant context
    assert sm.get_uploads_dir(create=False) == UPLOADS_DIR
    assert sm.get_exports_dir(create=False) == EXPORTS_DIR

    # Desktop BookEnhanceWorkerThread recovery path preserves EXPORTS_DIR/<safe_stem>_enhance_recovery.json
    w = BookEnhanceWorkerThread(pages_data=[], doc_stem="desktop_sample_book")
    assert w.get_recovery_file_path() == (EXPORTS_DIR / "desktop_sample_book_enhance_recovery.json").resolve()

    # Desktop cache_manager still works without tenant context (isolated cleanly via tmp checkpoint root)
    fake_ckpt_root = tmp_path / "desktop_ckpts"
    sample_pdf = _make_synthetic_pdf(tmp_path / "desktop_doc.pdf", b"%PDF-1.4 Desktop Doc")
    monkeypatch.setattr("services.cache_manager.CHECKPOINTS_BASE_DIR", fake_ckpt_root)
    saved_path = save_document_checkpoint(sample_pdf, {"pages": {"1": {"translated_text": "नमस्ते"}}}, target_lang="hin")
    assert saved_path.is_file()
    loaded = load_document_checkpoint(sample_pdf, target_lang="hin")
    assert loaded["pages"]["1"]["translated_text"] == "नमस्ते"


# =========================================================================
# 13. Audit Log Isolation & Secret/Content Scrubbing
# =========================================================================

def test_13_audit_logs_isolated_per_tenant_and_job_without_leaking_secrets(monkeypatch, tmp_path):
    from services.tenant_context import TenantJobContext
    from services.storage_manager import StorageManager
    from services.audit_logger import (
        log_ai_request,
        log_audit_event,
        get_ai_audit_log,
        clear_ai_audit_log,
        AUDIT_LOG_FILE,
    )

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    sm = StorageManager(base_dir=tmp_path / "storage")

    ctx_a = TenantJobContext.from_verified_auth("tenant_alpha", user_id="ua", job_id="job_1")
    ctx_b = TenantJobContext.from_verified_auth("tenant_beta", user_id="ub", job_id="job_1")

    orig_global_mtime = AUDIT_LOG_FILE.stat().st_mtime if AUDIT_LOG_FILE.exists() else None

    log_ai_request(
        provider="openai",
        model="gpt-4o-mini",
        char_count=400,
        page_number=1,
        context=ctx_a,
        storage_manager=sm,
    )
    log_audit_event(
        event_type="document_export",
        status="success",
        metadata={
            "format": "pdf",
            "page_count": 10,
            "api_key": "sk-should-never-be-logged-999999",
            "prompt": "Secret document text should never be logged",
            "authorization": "Bearer secret-token",
        },
        context=ctx_a,
        storage_manager=sm,
    )
    log_ai_request(
        provider="gemini",
        model="gemini-3.8-flash",
        char_count=800,
        page_number=2,
        context=ctx_b,
        storage_manager=sm,
    )

    logs_a = get_ai_audit_log(context=ctx_a, storage_manager=sm)
    logs_b = get_ai_audit_log(context=ctx_b, storage_manager=sm)

    assert len(logs_a) == 2
    assert all(r["tenant_id"] == "tenant_alpha" and r["job_id"] == "job_1" for r in logs_a)
    assert len(logs_b) == 1
    assert logs_b[0]["tenant_id"] == "tenant_beta"
    assert logs_b[0]["provider"] == "gemini"

    raw_a = json.dumps(logs_a)
    assert "sk-should-never-be-logged" not in raw_a
    assert "Secret document text" not in raw_a
    assert "Bearer" not in raw_a
    assert "tenant_beta" not in raw_a

    # Server-mode audit logs are append-only: customer-facing clear_ai_audit_log() is rejected
    with pytest.raises(PermissionError):
        clear_ai_audit_log(context=ctx_a, storage_manager=sm)
    assert len(get_ai_audit_log(context=ctx_a, storage_manager=sm)) == 2
    assert len(get_ai_audit_log(context=ctx_b, storage_manager=sm)) == 1

    # Global desktop audit file was never touched in server mode
    if orig_global_mtime is not None:
        assert AUDIT_LOG_FILE.stat().st_mtime == orig_global_mtime
