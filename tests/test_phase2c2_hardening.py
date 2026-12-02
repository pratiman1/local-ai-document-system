"""
tests/test_phase2c2_hardening.py
--------------------------------
Comprehensive offline security hardening test suite for Phase 2C.2.
Uses strictly temporary directories (tmp_path) and synthetic PDFs/images.
Zero customer documents, zero network requests, zero paid APIs, zero model downloads.

Covers all 18 Phase 2C.2 security requirements plus storage file-access hardening:
 1. OCR worker context propagation in server mode.
 2. Translation worker context propagation in server mode.
 3. ThreadPoolExecutor context propagation.
 4. Missing context produces an explicit error rather than silent data loss.
 5. OCR temporary files are tenant/job scoped and cleaned up safely.
 6. Case-variant tenant IDs are handled consistently (rejected without silent merge).
 7. Untrusted input cannot create a verified tenant context.
 8. Concurrent audit writes preserve every record (and write errors propagate in server mode).
 9. Concurrent cache writes do not corrupt JSON.
10. Nested audit metadata cannot leak document text or secrets.
11. Audit records missing tenant_id/job_id or malformed JSON are rejected safely.
12. Customer audit clearing is rejected in server mode.
13. Invalid char_count is handled safely.
14. Same-tenant cross-job cache reuse works (while cross-tenant access is blocked).
15. Job-scoped cache isolation works.
16. Tampered or missing SHA-256 metadata is rejected in checkpoint & units loaders.
17. Invalid cache scope raises ValueError.
18. Existing desktop mode continues to work without regression.
19. Storage file-access hardening (exclusive creation, O_NOFOLLOW, boundary dir, sanitize_stem).
"""

import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pymupdf as fitz
import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _run_qthread(worker, app, timeout_ms: int = 15000):
    worker.start()
    assert worker.wait(timeout_ms)
    app.processEvents()


def _create_synthetic_text_pdf(path: Path, pages_text: List[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    for text in pages_text:
        page = doc.new_page(width=595, height=842)
        if text:
            page.insert_text((72, 200), text, fontsize=12)
    doc.save(str(path))
    doc.close()
    return path


def _create_synthetic_scanned_pdf(path: Path, num_pages: int = 2) -> Path:
    """Creates a synthetic PDF containing only blank/image pages (no selectable text)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    for _ in range(num_pages):
        doc.new_page(width=200, height=200)
    doc.save(str(path))
    doc.close()
    return path


class _ContextRecordingOCREngine:
    """Mock offline OCR engine that records active TenantJobContext & temp_dir per call."""

    def __init__(self):
        self.lock = threading.Lock()
        self.observed: List[Dict[str, Any]] = []

    def get_name(self) -> str:
        return "MockContextOCREngine"

    def is_available(self) -> bool:
        return True

    def is_language_installed(self, language: str) -> bool:
        return True

    def get_installation_instructions(self, missing_lang: Optional[str] = None) -> str:
        return ""

    def recognize_with_confidence(
        self,
        image: Image.Image,
        language: str = "eng",
        *,
        temp_dir: Optional[Path] = None,
        tenant_context: Optional[Any] = None,
        storage_manager: Optional[Any] = None,
    ) -> Tuple[str, float]:
        from services.tenant_context import get_current_tenant_context

        active = get_current_tenant_context()
        with self.lock:
            self.observed.append({
                "thread_id": threading.get_ident(),
                "active_tenant": active.tenant_id if active else None,
                "active_job": active.job_id if active else None,
                "param_tenant": tenant_context.tenant_id if tenant_context else None,
                "temp_dir": str(temp_dir) if temp_dir else None,
            })
        return "Synthetic OCR text from scanned page.", 96.5


class _ContextRecordingTranslator:
    """Mock offline translator that records the active TenantJobContext inside worker thread."""

    def __init__(self):
        self.observed_contexts: List[Optional[Tuple[str, Optional[str]]]] = []

    def get_name(self) -> str:
        return "MockContextTranslator"

    def is_available(self) -> bool:
        return True

    def is_pair_supported(self, source_lang: str, target_lang: str) -> bool:
        return True

    def get_installation_instructions(self, pair=None) -> str:
        return ""

    def translate(self, text: str, source: str, target: str):
        from services.tenant_context import get_current_tenant_context
        from translation.base_translator import TranslationOutput

        active = get_current_tenant_context()
        self.observed_contexts.append(
            (active.tenant_id, active.job_id) if active is not None else None
        )
        return TranslationOutput(
            translated_text=f"अनुवादित पाठ: {text}",
            source_language=source,
            target_language=target,
            engine_name=self.get_name(),
            was_pivoted=False,
        )

    def translate_batch(self, texts: List[str], source: str, target: str, **kwargs):
        return [self.translate(t, source=source, target=target) for t in texts]


# =========================================================================
# 1. OCR Worker Context Propagation in Server Mode
# =========================================================================

def test_01_ocr_worker_context_propagation_in_server_mode(monkeypatch, tmp_path):
    from PySide6.QtWidgets import QApplication
    from ocr.ocr_pipeline import OCRWorkerThread
    from services.storage_manager import StorageManager
    from services.tenant_context import TenantJobContext, get_current_tenant_context

    app = QApplication.instance() or QApplication([])
    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    sm = StorageManager(base_dir=tmp_path / "storage")
    ctx = TenantJobContext.from_verified_auth("tenant_ocr", user_id="u1", job_id="job_ocr_1")

    pdf_path = _create_synthetic_scanned_pdf(sm.allocate_upload_path("scan.pdf", context=ctx), num_pages=2)
    engine = _ContextRecordingOCREngine()

    finished_results: List[Dict[str, Any]] = []
    errors: List[Tuple[str, str]] = []

    worker = OCRWorkerThread(
        pdf_path=str(pdf_path),
        target_lang="eng",
        dpi=72,
        max_workers=2,
        engine=engine,
        tenant_context=ctx,
        storage_manager=sm,
    )
    worker.pipeline_finished.connect(lambda res: finished_results.append(res))
    worker.pipeline_error.connect(lambda msg, inst: errors.append((msg, inst)))

    _run_qthread(worker, app)

    assert errors == []
    assert len(finished_results) == 1
    assert finished_results[0]["success"] is True
    assert finished_results[0]["page_count"] == 2
    assert len(engine.observed) == 2

    expected_temp = str(sm.get_temporary_dir(ctx, create=False).resolve())
    for obs in engine.observed:
        assert obs["active_tenant"] == "tenant_ocr"
        assert obs["active_job"] == "job_ocr_1"
        assert obs["param_tenant"] == "tenant_ocr"
        assert obs["temp_dir"] == expected_temp

    # Main thread ContextVar remains clean
    assert get_current_tenant_context() is None


# =========================================================================
# 2. Translation Worker Context Propagation in Server Mode
# =========================================================================

def test_02_translation_worker_context_propagation_in_server_mode(monkeypatch, tmp_path):
    from PySide6.QtWidgets import QApplication
    from services.cache_manager import load_document_units
    from services.storage_manager import StorageManager
    from services.tenant_context import TenantJobContext, get_current_tenant_context
    from translation.translation_pipeline import TranslationWorkerThread

    app = QApplication.instance() or QApplication([])
    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    sm = StorageManager(base_dir=tmp_path / "storage")
    ctx = TenantJobContext.from_verified_auth("tenant_trans", user_id="u2", job_id="job_trans_1")

    pdf_path = _create_synthetic_text_pdf(
        sm.allocate_upload_path("chapter.pdf", context=ctx),
        ["Front office management introduces hotel guest registration clearly."],
    )
    translator = _ContextRecordingTranslator()

    finished: List[Dict[str, Any]] = []
    errors: List[Tuple[str, str]] = []

    worker = TranslationWorkerThread(
        pages=[{"page_number": 1, "text": "Front office management introduces hotel guest registration clearly."}],
        source_lang="eng",
        target_lang="hin",
        translator=translator,
        doc_id="chapter_doc",
        pdf_path=str(pdf_path),
        tenant_context=ctx,
        storage_manager=sm,
    )
    worker.translation_finished.connect(lambda res: finished.append(res))
    worker.translation_error.connect(lambda msg, inst: errors.append((msg, inst)))

    _run_qthread(worker, app)

    assert errors == []
    assert len(finished) == 1
    assert finished[0]["success"] is True
    assert len(translator.observed_contexts) >= 1
    assert all(c == ("tenant_trans", "job_trans_1") for c in translator.observed_contexts)

    # Units cache must have been saved inside the tenant/job isolated directory with metadata
    units = load_document_units(pdf_path, target_lang="hin", context=ctx, storage_manager=sm)
    assert units is not None
    assert units["_metadata"]["tenant_id"] == "tenant_trans"
    assert units["_metadata"]["job_id"] == "job_trans_1"
    assert len(units["_metadata"]["sha256"]) == 64
    assert get_current_tenant_context() is None


# =========================================================================
# 3. ThreadPoolExecutor Context Propagation
# =========================================================================

def test_03_thread_pool_executor_context_propagation(monkeypatch, tmp_path):
    from ocr.ocr_pipeline import run_ocr_pipeline_sync
    from services.storage_manager import StorageManager
    from services.tenant_context import (
        TenantJobContext,
        bind_context_to_callable,
        get_current_tenant_context,
    )

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    sm = StorageManager(base_dir=tmp_path / "storage")
    ctx_a = TenantJobContext.from_verified_auth("tenant_pool_a", job_id="job_a")
    ctx_b = TenantJobContext.from_verified_auth("tenant_pool_b", job_id="job_b")

    # 3a. Direct ThreadPoolExecutor concurrent tasks with two tenants sharing a pool
    def read_ctx(label: str):
        c = get_current_tenant_context()
        return label, (c.tenant_id if c else None), (c.job_id if c else None)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = []
        for i in range(6):
            ctx = ctx_a if i % 2 == 0 else ctx_b
            bound = bind_context_to_callable(read_ctx, context=ctx, require_job=True)
            futs.append(pool.submit(bound, f"task_{i}"))
        results = [f.result() for f in futs]

    for idx, (label, tid, jid) in enumerate(results):
        expected = ("tenant_pool_a", "job_a") if idx % 2 == 0 else ("tenant_pool_b", "job_b")
        assert (tid, jid) == expected

    # 3b. run_ocr_pipeline_sync propagates context into every pooled page task
    pdf_a = _create_synthetic_scanned_pdf(sm.allocate_upload_path("multi.pdf", context=ctx_a), num_pages=3)
    engine = _ContextRecordingOCREngine()
    res = run_ocr_pipeline_sync(
        str(pdf_a),
        target_lang="eng",
        dpi=72,
        max_workers=3,
        engine=engine,
        tenant_context=ctx_a,
        storage_manager=sm,
    )
    assert res["success"] is True
    assert len(engine.observed) == 3
    assert all(o["active_tenant"] == "tenant_pool_a" and o["active_job"] == "job_a" for o in engine.observed)
    assert get_current_tenant_context() is None


# =========================================================================
# 4. Missing Context Produces Explicit Error (Never Silent Data Loss)
# =========================================================================

def test_04_missing_context_produces_explicit_error_not_silent_data_loss(monkeypatch, tmp_path):
    from PySide6.QtWidgets import QApplication
    from ocr.ocr_pipeline import OCRWorkerThread, run_ocr_pipeline_sync
    from services.book_enhance_worker import BookEnhanceWorkerThread
    from services.cache_manager import get_document_units_path
    from services.storage_manager import StorageManager
    from services.tenant_context import MissingTenantContextError, TenantJobContext
    from translation.translation_pipeline import (
        TranslationWorkerThread,
        run_translation_pipeline_sync,
    )

    app = QApplication.instance() or QApplication([])
    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    sm = StorageManager(base_dir=tmp_path / "storage")
    sample_pdf = _create_synthetic_text_pdf(tmp_path / "doc.pdf", ["Hello world text for testing."])

    # 4a. Synchronous pipelines raise MissingTenantContextError
    with pytest.raises(MissingTenantContextError):
        run_ocr_pipeline_sync(str(sample_pdf), engine=_ContextRecordingOCREngine(), storage_manager=sm)

    with pytest.raises(MissingTenantContextError):
        run_translation_pipeline_sync(
            [{"page_number": 1, "text": "Hello world."}],
            source_lang="eng",
            target_lang="hin",
            translator=_ContextRecordingTranslator(),
            storage_manager=sm,
        )

    # 4b. OCRWorkerThread emits pipeline_error (NOT pipeline_finished)
    ocr_err: List[str] = []
    ocr_fin: List[Any] = []
    ocr_w = OCRWorkerThread(
        pdf_path=str(sample_pdf),
        engine=_ContextRecordingOCREngine(),
        storage_manager=sm,
    )
    ocr_w.pipeline_error.connect(lambda m, _: ocr_err.append(m))
    ocr_w.pipeline_finished.connect(lambda r: ocr_fin.append(r))
    _run_qthread(ocr_w, app)
    assert len(ocr_err) == 1
    assert "Tenant context is required" in ocr_err[0]
    assert ocr_fin == []

    # 4c. TranslationWorkerThread emits translation_error (NOT translation_finished)
    trans_err: List[str] = []
    trans_fin: List[Any] = []
    trans_w = TranslationWorkerThread(
        pages=[{"page_number": 1, "text": "Hello world."}],
        source_lang="eng",
        target_lang="hin",
        translator=_ContextRecordingTranslator(),
        pdf_path=str(sample_pdf),
        storage_manager=sm,
    )
    trans_w.translation_error.connect(lambda m, _: trans_err.append(m))
    trans_w.translation_finished.connect(lambda r: trans_fin.append(r))
    _run_qthread(trans_w, app)
    assert len(trans_err) == 1
    assert "Tenant context is required" in trans_err[0]
    assert trans_fin == []

    # 4d. Cross-tenant tampered units file is NOT silently swallowed by TranslationWorkerThread
    ctx_a = TenantJobContext.from_verified_auth("tenant_alpha", job_id="job_1")
    pdf_a = _create_synthetic_text_pdf(sm.allocate_upload_path("tamper.pdf", context=ctx_a), ["Sample text."])
    units_path = get_document_units_path(pdf_a, target_lang="hin", context=ctx_a, storage_manager=sm)
    units_path.write_text(
        json.dumps({"_metadata": {"tenant_id": "tenant_other", "job_id": "job_1", "sha256": "0" * 64}, "pages": {}}),
        encoding="utf-8",
    )
    tamper_err: List[str] = []
    tamper_fin: List[Any] = []
    tw_tamper = TranslationWorkerThread(
        pages=[{"page_number": 1, "text": "Sample text."}],
        source_lang="eng",
        target_lang="hin",
        translator=_ContextRecordingTranslator(),
        pdf_path=str(pdf_a),
        tenant_context=ctx_a,
        storage_manager=sm,
    )
    tw_tamper.translation_error.connect(lambda m, _: tamper_err.append(m))
    tw_tamper.translation_finished.connect(lambda r: tamper_fin.append(r))
    _run_qthread(tw_tamper, app)
    assert len(tamper_err) == 1
    assert "Cross-tenant" in tamper_err[0]
    assert tamper_fin == []

    # 4e. BookEnhanceWorkerThread without context emits error signal cleanly
    be_err: List[str] = []
    be_w = BookEnhanceWorkerThread(
        pages_data=[{"page_number": 1, "text": "Hello", "translated_text": "नमस्ते"}],
        doc_stem="doc",
        storage_manager=sm,
    )
    be_w.error.connect(lambda m: be_err.append(m))
    _run_qthread(be_w, app)
    assert len(be_err) == 1
    assert "Tenant context is required" in be_err[0]


# =========================================================================
# 5. OCR Temporary Files Are Tenant/Job Scoped and Cleaned Up
# =========================================================================

def test_05_ocr_temporary_files_are_tenant_job_scoped_and_cleaned_up(monkeypatch, tmp_path):
    from ocr.tesseract_engine import TesseractEngine
    from services.storage_manager import StorageManager
    from services.tenant_context import TenantJobContext, tenant_job_scope

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    sm = StorageManager(base_dir=tmp_path / "storage")
    ctx = TenantJobContext.from_verified_auth("tenant_tmp", job_id="job_tmp_1")
    expected_temp_dir = sm.get_temporary_dir(ctx, create=True).resolve()

    engine = TesseractEngine(custom_binary_path=None)
    engine._binary_path = "/usr/bin/fake-tesseract"
    monkeypatch.setattr(engine, "is_available", lambda: True)
    monkeypatch.setattr(engine, "is_language_installed", lambda lang: True)

    captured: Dict[str, Any] = {}

    def fake_subprocess_run(cmd, **kwargs):
        img_path = Path(cmd[1]).resolve()
        captured["img_path"] = img_path
        captured["existed_during_run"] = img_path.is_file()
        captured["env_tmpdir"] = kwargs.get("env", {}).get("TMPDIR")
        tsv_out = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
        tsv_out += "5\t1\t1\t1\t1\t1\t0\t0\t10\t10\t95.0\tHello\n"
        return subprocess.CompletedProcess(cmd, 0, stdout=tsv_out, stderr="")

    monkeypatch.setattr("ocr.tesseract_engine.subprocess.run", fake_subprocess_run)

    img = Image.new("RGB", (64, 32), color="white")
    with tenant_job_scope(ctx):
        text, conf = engine.recognize_with_confidence(img, language="eng", storage_manager=sm)

    assert text == "Hello"
    assert conf == 95.0
    assert captured["existed_during_run"] is True
    # Temp PNG MUST be strictly inside tenant/job temporary/ dir, NOT OS /tmp
    captured["img_path"].relative_to(expected_temp_dir)
    assert Path(captured["env_tmpdir"]).resolve() == expected_temp_dir
    # Temp PNG MUST be cleaned up after completion
    assert not captured["img_path"].exists()


# =========================================================================
# 6. Case-Variant Tenant IDs Handled Consistently (No Silent Customer Merge)
# =========================================================================

def test_06_case_variant_tenant_ids_handled_consistently(monkeypatch):
    from services.tenant_context import TenantJobContext, TenantIsolationError, validate_identifier

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")

    # Canonical lowercase IDs succeed
    ctx_lower = TenantJobContext.from_verified_auth("tenanta", user_id="user_1", job_id="job_1")
    assert ctx_lower.tenant_id == "tenanta"

    # Mixed-case / uppercase IDs are explicitly rejected rather than silently merged
    for bad_variant in ("TenantA", "TENANTA", "tenant_Alpha", "Job1", "UserA"):
        with pytest.raises(TenantIsolationError, match="uppercase"):
            validate_identifier(bad_variant, "tenant_id")
        with pytest.raises(TenantIsolationError, match="uppercase"):
            TenantJobContext.from_verified_auth(bad_variant, job_id="job_1")

    with pytest.raises(TenantIsolationError, match="uppercase"):
        TenantJobContext.from_verified_auth("tenanta", job_id="Job_1")
    with pytest.raises(TenantIsolationError, match="uppercase"):
        TenantJobContext.from_verified_auth("tenanta", user_id="User_1", job_id="job_1")


# =========================================================================
# 7. Untrusted Input Cannot Create a Verified Tenant Context
# =========================================================================

def test_07_untrusted_input_cannot_create_verified_tenant_context(monkeypatch):
    from services.tenant_context import (
        TenantJobContext,
        TenantIsolationError,
        VerifiedContextIssuer,
        create_verified_context_issuer,
        is_context_verified,
        tenant_job_scope,
    )

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")

    # 7a. Direct construction with verified=True is blocked
    with pytest.raises(TenantIsolationError, match="Direct construction"):
        TenantJobContext(tenant_id="tenant_a", job_id="job_1", verified=True)

    # 7b. Dict unpacking with verified=True is blocked
    untrusted_json = {"tenant_id": "tenant_a", "job_id": "job_1", "verified": True}
    with pytest.raises(TenantIsolationError):
        TenantJobContext(**untrusted_json)

    # 7c. Forged token object is blocked
    with pytest.raises(TenantIsolationError):
        TenantJobContext(tenant_id="tenant_a", job_id="job_1", verified=True, _verification_token=object())

    # 7d. from_untrusted_input rejects verified=True and otherwise produces verified=False
    with pytest.raises(TenantIsolationError):
        TenantJobContext.from_untrusted_input(untrusted_json)

    unverified = TenantJobContext.from_untrusted_input({"tenant_id": "tenant_a", "job_id": "job_1"})
    assert unverified.verified is False
    assert is_context_verified(unverified) is False
    with pytest.raises(TenantIsolationError, match="Unverified"):
        with tenant_job_scope(unverified):
            pass

    # 7e. Even mutating .verified via object.__setattr__ fails capability verification
    object.__setattr__(unverified, "verified", True)
    assert is_context_verified(unverified) is False
    with pytest.raises(TenantIsolationError, match="Unverified"):
        with tenant_job_scope(unverified):
            pass

    # 7f. Direct VerifiedContextIssuer() instantiation without capability is blocked
    with pytest.raises(TenantIsolationError):
        VerifiedContextIssuer("rogue_issuer")

    # 7g. Controlled issuer mints valid verified contexts
    issuer = create_verified_context_issuer("jwt_auth_middleware")
    issued_ctx = issuer.issue(tenant_id="tenant_a", user_id="u1", job_id="job_1")
    assert is_context_verified(issued_ctx) is True
    with tenant_job_scope(issued_ctx):
        assert issued_ctx.with_job("job_2").verified is True


# =========================================================================
# 8. Concurrent Audit Writes Preserve Every Record & Propagate Write Errors
# =========================================================================

def test_08_concurrent_audit_writes_preserve_every_record(monkeypatch, tmp_path):
    from services.audit_logger import get_ai_audit_log, log_audit_event
    from services.storage_manager import StorageManager
    from services.tenant_context import TenantJobContext

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    sm = StorageManager(base_dir=tmp_path / "storage")
    ctx = TenantJobContext.from_verified_auth("tenant_conc", job_id="job_conc")

    num_threads = 20
    barrier = threading.Barrier(num_threads)
    thread_errors: List[Exception] = []

    def worker(idx: int):
        try:
            barrier.wait()
            log_audit_event(
                event_type="concurrent_op",
                status="success",
                metadata={"seq": idx},
                context=ctx,
                storage_manager=sm,
            )
        except Exception as exc:
            thread_errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert thread_errors == []
    records = get_ai_audit_log(context=ctx, storage_manager=sm)
    assert len(records) == num_threads
    seen_seqs = sorted(r["metadata"]["seq"] for r in records)
    assert seen_seqs == list(range(num_threads))

    # Server-mode audit write error MUST NOT be silently swallowed
    def failing_atomic_write(*args, **kwargs):
        raise OSError("Simulated disk full")

    monkeypatch.setattr("services.audit_logger.atomic_write_json", failing_atomic_write)
    with pytest.raises(OSError, match="Simulated disk full"):
        log_audit_event("write_fail_test", context=ctx, storage_manager=sm)


# =========================================================================
# 9. Concurrent Cache Writes Do Not Corrupt JSON
# =========================================================================

def test_09_concurrent_cache_writes_do_not_corrupt_json(monkeypatch, tmp_path):
    from services.cache_manager import (
        load_document_checkpoint,
        load_document_units,
        save_document_checkpoint,
        save_document_units,
    )
    from services.storage_manager import StorageManager
    from services.tenant_context import TenantJobContext

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    sm = StorageManager(base_dir=tmp_path / "storage")
    ctx = TenantJobContext.from_verified_auth("tenant_cache_conc", job_id="job_c1")
    pdf = _create_synthetic_text_pdf(sm.allocate_upload_path("conc.pdf", context=ctx), ["Concurrent page"])

    num_threads = 16
    barrier = threading.Barrier(num_threads)
    errors: List[Exception] = []

    def writer_reader(idx: int):
        try:
            barrier.wait()
            save_document_checkpoint(
                pdf,
                {"pages": {"1": {"translated_text": f"Version {idx}", "idx": idx}}},
                target_lang="hin",
                context=ctx,
                storage_manager=sm,
                scope="tenant",
            )
            save_document_units(
                pdf,
                {"pages": {"1": [{"unit_id": f"u_{idx}", "hindi_text": f"पाठ {idx}"}]}},
                target_lang="hin",
                context=ctx,
                storage_manager=sm,
                scope="tenant",
            )
            loaded_ckpt = load_document_checkpoint(pdf, "hin", context=ctx, storage_manager=sm, scope="tenant")
            loaded_units = load_document_units(pdf, target_lang="hin", context=ctx, storage_manager=sm, scope="tenant")
            assert loaded_ckpt is not None and "pages" in loaded_ckpt
            assert loaded_units is not None and "pages" in loaded_units
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=writer_reader, args=(i,)) for i in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    # Verify no leftover .tmp files remain in tenant cache directory
    cache_dir = sm.get_tenant_cache_dir(ctx, create=False)
    leftover_tmps = list(cache_dir.rglob("*.tmp"))
    assert leftover_tmps == []


# =========================================================================
# 10. Nested Audit Metadata Cannot Leak Document Text or Secrets
# =========================================================================

def test_10_nested_audit_metadata_cannot_leak_text_or_secrets(monkeypatch, tmp_path):
    from services.audit_logger import get_ai_audit_log, log_audit_event
    from services.storage_manager import StorageManager
    from services.tenant_context import TenantJobContext

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    sm = StorageManager(base_dir=tmp_path / "storage")
    ctx = TenantJobContext.from_verified_auth("tenant_meta", job_id="job_meta")

    log_audit_event(
        event_type="ai_enhance",
        status="success",
        metadata={
            "page_count": 5,
            "nested": {
                "safe_flag": True,
                "prompt": "CONFIDENTIAL_CUSTOMER_PROMPT_TEXT",
                "source_text": "CONFIDENTIAL_SOURCE_DOCUMENT",
                "deep": {
                    "api_key": "sk-supersecretkey1234567890",
                    "headers": {"Authorization": "Bearer secret-jwt-token-xyz"},
                    "translated_text": "CONFIDENTIAL_TRANSLATION",
                    "latency_ms": 142,
                },
            },
            "items": [
                {"ok_count": 3, "secret_token": "AIzaSyAbCdEfGhIjKlMnOpQrStUvWxYz12345"},
                "Normal tag with Bearer leaked_bearer_token_999 and sk-inline12345678",
            ],
        },
        context=ctx,
        storage_manager=sm,
    )

    records = get_ai_audit_log(context=ctx, storage_manager=sm)
    assert len(records) == 1
    meta = records[0]["metadata"]
    assert meta["page_count"] == 5
    assert meta["nested"]["safe_flag"] is True
    assert meta["nested"]["deep"]["latency_ms"] == 142
    assert meta["items"][0]["ok_count"] == 3

    serialized = json.dumps(records)
    for forbidden_str in (
        "CONFIDENTIAL_CUSTOMER_PROMPT_TEXT",
        "CONFIDENTIAL_SOURCE_DOCUMENT",
        "CONFIDENTIAL_TRANSLATION",
        "sk-supersecretkey1234567890",
        "secret-jwt-token-xyz",
        "AIzaSyAbCdEfGhIjKlMnOpQrStUvWxYz12345",
        "leaked_bearer_token_999",
        "sk-inline12345678",
    ):
        assert forbidden_str not in serialized


# =========================================================================
# 11. Audit Records Missing tenant_id/job_id or Malformed JSON Rejected
# =========================================================================

def test_11_audit_records_missing_tenant_or_job_id_and_malformed_json_rejected(monkeypatch, tmp_path):
    from services.audit_logger import AuditIntegrityError, JsonFileAuditSink, get_ai_audit_log
    from services.storage_manager import StorageManager
    from services.tenant_context import CrossTenantAccessError, TenantJobContext

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    sm = StorageManager(base_dir=tmp_path / "storage")
    ctx = TenantJobContext.from_verified_auth("tenant_audit", job_id="job_1")
    audit_path = JsonFileAuditSink(storage_manager=sm).resolve_path(ctx, create=True)

    # 11a. Missing tenant_id rejected
    audit_path.write_text(json.dumps([{"event_type": "x", "job_id": "job_1"}]), encoding="utf-8")
    with pytest.raises(CrossTenantAccessError):
        get_ai_audit_log(context=ctx, storage_manager=sm)

    # 11b. Missing job_id rejected
    audit_path.write_text(json.dumps([{"event_type": "x", "tenant_id": "tenant_audit"}]), encoding="utf-8")
    with pytest.raises(CrossTenantAccessError):
        get_ai_audit_log(context=ctx, storage_manager=sm)

    # 11c. Mismatched job_id rejected
    audit_path.write_text(
        json.dumps([{"event_type": "x", "tenant_id": "tenant_audit", "job_id": "job_other"}]),
        encoding="utf-8",
    )
    with pytest.raises(CrossTenantAccessError):
        get_ai_audit_log(context=ctx, storage_manager=sm)

    # 11d. Malformed JSON rejected WITHOUT exposing raw file content
    audit_path.write_text("{CORRUPT_RAW_SECRET_CONTENT_DO_NOT_LEAK", encoding="utf-8")
    with pytest.raises(AuditIntegrityError) as exc_info:
        get_ai_audit_log(context=ctx, storage_manager=sm)
    assert "CORRUPT_RAW_SECRET_CONTENT_DO_NOT_LEAK" not in str(exc_info.value)


# =========================================================================
# 12. Customer Audit Clearing Rejected in Server Mode
# =========================================================================

def test_12_customer_audit_clearing_rejected_in_server_mode(monkeypatch, tmp_path):
    from services.audit_logger import clear_ai_audit_log, get_ai_audit_log, log_ai_request
    from services.storage_manager import StorageManager
    from services.tenant_context import TenantIsolationError, TenantJobContext

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    sm = StorageManager(base_dir=tmp_path / "storage")
    ctx = TenantJobContext.from_verified_auth("tenant_append", job_id="job_append")

    log_ai_request("openai", "gpt-4o-mini", 250, context=ctx, storage_manager=sm)
    assert len(get_ai_audit_log(context=ctx, storage_manager=sm)) == 1

    with pytest.raises(TenantIsolationError):
        clear_ai_audit_log(context=ctx, storage_manager=sm)

    # Record must remain intact
    assert len(get_ai_audit_log(context=ctx, storage_manager=sm)) == 1


# =========================================================================
# 13. Invalid char_count Handled Safely
# =========================================================================

def test_13_invalid_char_count_handled_safely(monkeypatch, tmp_path):
    from services.audit_logger import get_ai_audit_log, log_ai_request
    from services.storage_manager import StorageManager
    from services.tenant_context import TenantJobContext

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    sm = StorageManager(base_dir=tmp_path / "storage")
    ctx = TenantJobContext.from_verified_auth("tenant_chars", job_id="job_chars")

    bad_values = ["not-a-number", "", None, -100, float("nan"), float("inf"), True, {"nested": 1}]
    for val in bad_values:
        entry = log_ai_request(
            provider="openai",
            model="gpt-4o-mini",
            char_count=val,
            context=ctx,
            storage_manager=sm,
        )
        assert entry["character_count"] == 0
        assert entry["approx_tokens"] == 0

    valid_entry = log_ai_request("openai", "gpt-4o-mini", "400", context=ctx, storage_manager=sm)
    assert valid_entry["character_count"] == 400
    assert valid_entry["approx_tokens"] == 100
    assert len(get_ai_audit_log(context=ctx, storage_manager=sm)) == len(bad_values) + 1


# =========================================================================
# 14 & 15. Same-Tenant Cross-Job Cache Reuse + Job-Scoped Isolation
# =========================================================================

def test_14_and_15_same_tenant_cache_reuse_and_job_isolation(monkeypatch, tmp_path):
    from services.cache_manager import (
        get_document_checkpoint_path,
        load_document_checkpoint,
        load_document_units,
        save_document_checkpoint,
        save_document_units,
    )
    from services.storage_manager import StorageManager
    from services.tenant_context import CrossTenantAccessError, TenantJobContext

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    sm = StorageManager(base_dir=tmp_path / "storage")

    ctx_a_j1 = TenantJobContext.from_verified_auth("tenant_alpha", user_id="u1", job_id="job_1")
    ctx_a_j2 = TenantJobContext.from_verified_auth("tenant_alpha", user_id="u2", job_id="job_2")
    ctx_b_j1 = TenantJobContext.from_verified_auth("tenant_beta", user_id="u3", job_id="job_1")

    identical = b"%PDF-1.4 Shared Document Content For Cache Test"
    pdf_a1 = sm.allocate_upload_path("book.pdf", context=ctx_a_j1)
    pdf_a1.write_bytes(identical)
    pdf_a2 = sm.allocate_upload_path("book.pdf", context=ctx_a_j2)
    pdf_a2.write_bytes(identical)
    pdf_b1 = sm.allocate_upload_path("book.pdf", context=ctx_b_j1)
    pdf_b1.write_bytes(identical)

    # 14. Job 1 writes tenant-scoped cache -> Job 2 of SAME tenant reads it; Tenant B CANNOT
    save_document_checkpoint(
        pdf_a1,
        {"pages": {"1": {"translated_text": "Shared Tenant Alpha Cache"}}},
        target_lang="hin",
        context=ctx_a_j1,
        storage_manager=sm,
        scope="tenant",
    )
    save_document_units(
        pdf_a1,
        {"pages": {"1": [{"unit_id": "p1_u1", "hindi_text": "साझा यूनिट"}]}},
        target_lang="hin",
        context=ctx_a_j1,
        storage_manager=sm,
        scope="tenant",
    )

    reused_ckpt = load_document_checkpoint(pdf_a2, "hin", context=ctx_a_j2, storage_manager=sm, scope="tenant")
    reused_units = load_document_units(pdf_a2, target_lang="hin", context=ctx_a_j2, storage_manager=sm, scope="tenant")
    assert reused_ckpt is not None
    assert reused_ckpt["pages"]["1"]["translated_text"] == "Shared Tenant Alpha Cache"
    assert reused_units is not None
    assert reused_units["pages"]["1"][0]["hindi_text"] == "साझा यूनिट"

    # Tenant B must NEVER read Tenant A's tenant cache
    assert load_document_checkpoint(pdf_b1, "hin", context=ctx_b_j1, storage_manager=sm, scope="tenant") is None
    assert load_document_units(pdf_b1, target_lang="hin", context=ctx_b_j1, storage_manager=sm, scope="tenant") is None

    # 15. Job 1 writes job-scoped checkpoint -> Job 2 of SAME tenant CANNOT read it
    job1_ckpt_path = save_document_checkpoint(
        pdf_a1,
        {"pages": {"1": {"translated_text": "Job 1 Private Checkpoint"}}},
        target_lang="hin",
        context=ctx_a_j1,
        storage_manager=sm,
        scope="job",
    )
    save_document_units(
        pdf_a1,
        {"pages": {"1": [{"unit_id": "p1_u1", "hindi_text": "जॉब 1 यूनिट"}]}},
        target_lang="hin",
        context=ctx_a_j1,
        storage_manager=sm,
        scope="job",
    )

    assert load_document_checkpoint(pdf_a2, "hin", context=ctx_a_j2, storage_manager=sm, scope="job") is None
    assert load_document_units(pdf_a2, target_lang="hin", context=ctx_a_j2, storage_manager=sm, scope="job") is None

    # Even if Job 1's checkpoint file were copied into Job 2's directory, job_id mismatch rejects it
    job2_ckpt_path = get_document_checkpoint_path(pdf_a2, "hin", context=ctx_a_j2, storage_manager=sm, scope="job")
    job2_ckpt_path.write_text(job1_ckpt_path.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(CrossTenantAccessError):
        load_document_checkpoint(pdf_a2, "hin", context=ctx_a_j2, storage_manager=sm, scope="job")


# =========================================================================
# 16 & 17. Tampered/Missing SHA-256 Metadata Rejected & Invalid Scope ValueError
# =========================================================================

def test_16_and_17_tampered_sha256_rejected_and_invalid_scope_raises_value_error(monkeypatch, tmp_path):
    from services.cache_manager import (
        CacheIntegrityError,
        get_document_cache_dir,
        load_document_checkpoint,
        load_document_units,
        save_document_checkpoint,
        save_document_units,
    )
    from services.storage_manager import StorageManager
    from services.tenant_context import TenantJobContext

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    sm = StorageManager(base_dir=tmp_path / "storage")
    ctx = TenantJobContext.from_verified_auth("tenant_sha", job_id="job_sha")
    pdf = _create_synthetic_text_pdf(sm.allocate_upload_path("sha.pdf", context=ctx), ["Integrity test"])

    # 16a. Tampered SHA-256 in checkpoint rejected
    ckpt_path = save_document_checkpoint(pdf, {"pages": {}}, "hin", context=ctx, storage_manager=sm, scope="job")
    data = json.loads(ckpt_path.read_text(encoding="utf-8"))
    data["_metadata"]["sha256"] = "f" * 64
    ckpt_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(CacheIntegrityError):
        load_document_checkpoint(pdf, "hin", context=ctx, storage_manager=sm, scope="job")

    # 16b. Missing SHA-256 in checkpoint rejected
    del data["_metadata"]["sha256"]
    ckpt_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(CacheIntegrityError):
        load_document_checkpoint(pdf, "hin", context=ctx, storage_manager=sm, scope="job")

    # 16c. Tampered SHA-256 in units rejected
    units_path = save_document_units(pdf, {"pages": {}}, target_lang="hin", context=ctx, storage_manager=sm, scope="job")
    u_data = json.loads(units_path.read_text(encoding="utf-8"))
    u_data["_metadata"]["sha256"] = "a" * 64
    units_path.write_text(json.dumps(u_data), encoding="utf-8")
    with pytest.raises(CacheIntegrityError):
        load_document_units(pdf, target_lang="hin", context=ctx, storage_manager=sm, scope="job")

    # 16d. Missing SHA-256 in units rejected
    del u_data["_metadata"]["sha256"]
    units_path.write_text(json.dumps(u_data), encoding="utf-8")
    with pytest.raises(CacheIntegrityError):
        load_document_units(pdf, target_lang="hin", context=ctx, storage_manager=sm, scope="job")

    # 17. Invalid cache scopes raise ValueError
    for bad_scope in ("global", "shared", "", "JOB", "../job", None):
        with pytest.raises(ValueError, match="Invalid cache scope"):
            get_document_cache_dir(pdf, context=ctx, storage_manager=sm, scope=bad_scope)
        with pytest.raises(ValueError, match="Invalid cache scope"):
            load_document_checkpoint(pdf, "hin", context=ctx, storage_manager=sm, scope=bad_scope)
        with pytest.raises(ValueError, match="Invalid cache scope"):
            load_document_units(pdf, target_lang="hin", context=ctx, storage_manager=sm, scope=bad_scope)


# =========================================================================
# 18. Desktop Mode Compatibility & Storage Hardening
# =========================================================================

def test_18_desktop_mode_continues_to_work(monkeypatch, tmp_path):
    from PySide6.QtWidgets import QApplication
    from ocr.ocr_pipeline import OCRWorkerThread, run_ocr_pipeline_sync
    from services.audit_logger import clear_ai_audit_log, get_ai_audit_log, log_ai_request
    from services.cache_manager import (
        load_document_checkpoint,
        load_document_units,
        save_document_checkpoint,
        save_document_units,
    )
    from translation.translation_pipeline import TranslationWorkerThread

    app = QApplication.instance() or QApplication([])
    monkeypatch.setenv("APP_EXECUTION_MODE", "desktop")
    monkeypatch.setattr("services.cache_manager.CHECKPOINTS_BASE_DIR", tmp_path / "desktop_ckpts")
    monkeypatch.setattr("services.audit_logger.AUDIT_LOG_FILE", tmp_path / "desktop_audit.json")
    monkeypatch.setattr("ocr.ocr_pipeline.RECOVERY_DIR", tmp_path / "desktop_recovery")
    monkeypatch.setattr("translation.translation_pipeline.RECOVERY_DIR", tmp_path / "desktop_recovery")

    pdf = _create_synthetic_text_pdf(tmp_path / "desktop.pdf", ["Hello from desktop mode testing."])

    # Desktop OCR sync & worker work without tenant context
    ocr_res = run_ocr_pipeline_sync(str(pdf), engine=_ContextRecordingOCREngine())
    assert ocr_res["success"] is True

    ocr_done: List[Dict[str, Any]] = []
    ocr_w = OCRWorkerThread(pdf_path=str(pdf), engine=_ContextRecordingOCREngine())
    ocr_w.pipeline_finished.connect(lambda r: ocr_done.append(r))
    _run_qthread(ocr_w, app)
    assert len(ocr_done) == 1 and ocr_done[0]["success"] is True

    # Desktop TranslationWorkerThread works without tenant context
    tr_done: List[Dict[str, Any]] = []
    tr_w = TranslationWorkerThread(
        pages=[{"page_number": 1, "text": "Hello from desktop mode testing."}],
        source_lang="eng",
        target_lang="hin",
        translator=_ContextRecordingTranslator(),
        pdf_path=str(pdf),
    )
    tr_w.translation_finished.connect(lambda r: tr_done.append(r))
    _run_qthread(tr_w, app)
    assert len(tr_done) == 1 and tr_done[0]["success"] is True

    # Desktop cache save/load works
    save_document_checkpoint(pdf, {"pages": {"1": {"translated_text": "डेस्कटॉप"}}}, "hin")
    assert load_document_checkpoint(pdf, "hin")["pages"]["1"]["translated_text"] == "डेस्कटॉप"
    save_document_units(pdf, {"pages": {"1": [{"unit_id": "u1"}]}}, target_lang="hin")
    assert load_document_units(pdf, target_lang="hin")["pages"]["1"][0]["unit_id"] == "u1"

    # Desktop audit log write/read/clear still works
    log_ai_request("openai", "gpt-4o-mini", 120)
    assert len(get_ai_audit_log()) == 1
    clear_ai_audit_log()
    assert get_ai_audit_log() == []


def test_19_storage_file_access_hardening(monkeypatch, tmp_path):
    from services.storage_manager import (
        PathTraversalError,
        StorageManager,
        open_new_file_exclusive,
        sanitize_stem,
    )
    from services.tenant_context import CrossTenantAccessError, TenantJobContext

    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    sm = StorageManager(base_dir=tmp_path / "storage")
    ctx = TenantJobContext.from_verified_auth("tenant_fs", job_id="job_fs")

    # 19a. sanitize_stem consistently rejects directory separators
    for bad_stem in ("subdir/file", "subdir\\file", "../escape", "/abs"):
        with pytest.raises(PathTraversalError):
            sanitize_stem(bad_stem)

    # 19b. verify_path_ownership rejects boundary root directory itself
    job_root = sm.get_job_root(ctx, create=True)
    with pytest.raises(CrossTenantAccessError):
        sm.verify_path_ownership(job_root, context=ctx, require_job=True)

    # 19c. create_unique_file creates exclusive files atomically without overwrite
    p1, f1 = sm.create_unique_file("uploads", "doc.pdf", context=ctx)
    with f1:
        f1.write(b"payload-1")
    p2, f2 = sm.create_unique_file("uploads", "doc.pdf", context=ctx)
    with f2:
        f2.write(b"payload-2")
    assert p1 != p2
    assert p1.read_bytes() == b"payload-1"
    assert p2.read_bytes() == b"payload-2"

    # 19d. open_new_file_exclusive rejects overwriting existing file and existing symlink
    with pytest.raises(FileExistsError):
        open_new_file_exclusive(p1)

    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    link_path = sm.get_uploads_dir(ctx) / "evil_link.pdf"
    link_path.symlink_to(outside)
    with pytest.raises(PathTraversalError):
        open_new_file_exclusive(link_path)
    with pytest.raises(PathTraversalError):
        sm.open_owned_file(link_path, context=ctx)

    # 19e. open_owned_file safely reads owned regular file and rejects cross-tenant file
    with sm.open_owned_file(p1, context=ctx, mode="rb") as fh:
        assert fh.read() == b"payload-1"

    ctx_other = TenantJobContext.from_verified_auth("tenant_other", job_id="job_fs")
    with pytest.raises(CrossTenantAccessError):
        sm.open_owned_file(p1, context=ctx_other)
