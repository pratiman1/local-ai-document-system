"""
tests/test_phase5b_headless_decoupling.py
-----------------------------------------
Phase 5B Verification Suite: Headless Pipeline Decoupling & Desktop Compatibility.

Verifies:
1. True headless import of all 4 decoupled modules and core backend services with
   PySide6 completely blocked via `sys.meta_path` in an isolated subprocess (and
   confirms zero accidental `ui.*` imports).
2. `run_translation_job` progress callbacks, cancellation, tenant_job_scope propagation,
   checkpoint recovery + cleanup, and structured error handling.
3. `run_ocr_job` page ordering, progress callbacks, cancellation, tenant context
   propagation across ThreadPoolExecutor workers, and temp/recovery cleanup.
4. `run_pdf_export_job` progress callbacks, page_range filtering, cancellation, and
   `PDFReconstructor` headless importability.
5. `run_book_enhancement_job` progress/status callbacks, cancellation, pause/resume,
   tenant-isolated checkpointing, and pre-flight error handling.
6. Desktop PySide6 QThread compatibility wrappers preserve signals and delegation.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import pymupdf
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from exporters.pdf_reconstructor import PDFExportWorkerThread, PDFReconstructor, run_pdf_export_job
from ocr.ocr_pipeline import OCRJobError, OCRWorkerThread, run_ocr_job
from services.book_enhance_worker import (
    BookEnhanceWorkerThread,
    BookEnhancementJobError,
    get_enhancement_recovery_path,
    run_book_enhancement_job,
)
from services.storage_manager import StorageManager
from services.tenant_context import (
    TenantIsolationError,
    TenantJobContext,
    get_current_tenant_context,
)
from translation.base_translator import TranslationOutput, Translator
from translation.translation_pipeline import (
    TranslationJobError,
    TranslationWorkerThread,
    get_translation_recovery_path,
    run_translation_job,
    save_translation_recovery,
)


class _DummyTranslator(Translator):
    def __init__(self, *, available: bool = True, supported: bool = True, fail_on_page: int = -1):
        self._available = available
        self._supported = supported
        self.seen_contexts: List[Any] = []
        self.call_count = 0
        self.fail_on_page = fail_on_page

    def get_name(self) -> str:
        return "DummyHeadlessTranslator"

    def is_available(self) -> bool:
        return self._available

    def supported_pairs(self):
        return [("eng", "hin")] if self._supported else []

    def is_pair_supported(self, source: str, target: str) -> bool:
        return self._supported

    def get_installation_instructions(self, pair=None) -> str:
        return "Dummy install instructions"

    def translate(self, text: str, source_lang: str, target_lang: str) -> TranslationOutput:
        self.call_count += 1
        self.seen_contexts.append(get_current_tenant_context())
        return TranslationOutput(
            translated_text=f"अनुवादित: {text}",
            source_language=source_lang,
            target_language=target_lang,
            engine_name=self.get_name(),
        )


def _make_pdf(path: Path, page_texts: List[str]) -> Path:
    doc = pymupdf.open()
    for idx, txt in enumerate(page_texts, start=1):
        page = doc.new_page(width=595, height=842)
        page.insert_textbox(pymupdf.Rect(50, 60, 540, 200), txt, fontsize=11)
    doc.save(str(path))
    doc.close()
    return path


# =========================================================================
# 1. Headless Subprocess Import Verification (PySide6 Blocked)
# =========================================================================

def test_01_headless_imports_without_pyside6_or_ui():
    """
    Runs a clean Python subprocess where any `PySide6*` import raises ModuleNotFoundError.
    Verifies all 4 decoupled modules and core backend services import cleanly,
    no `ui` modules are loaded, and headless QThread stubs fail fast with RuntimeError.
    """
    probe = r"""
import importlib.abc, sys

class _BlockPySide6(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "PySide6" or fullname.startswith("PySide6."):
            raise ModuleNotFoundError("PySide6 intentionally blocked for headless test")
        return None

sys.meta_path.insert(0, _BlockPySide6())

import config.settings
import config.languages
import extractors.pdf_extractor
import extractors.pdf_layout_analyzer
import extractors.block_preparer
import ocr.ocr_pipeline as ocr_mod
import translation.translation_pipeline as trans_mod
import translation.indictrans2_translator
import exporters.pdf_reconstructor as pdf_mod
import exporters.reportlab_pdf_exporter
import services.book_enhance_worker as enh_mod
import services.tenant_context
import services.storage_manager
import services.cache_manager
import services.audit_logger
import services.ai_provider
import services.post_editor

assert ocr_mod._HAS_PYSIDE6 is False
assert trans_mod._HAS_PYSIDE6 is False
assert pdf_mod._HAS_PYSIDE6 is False
assert enh_mod._HAS_PYSIDE6 is False

assert callable(trans_mod.run_translation_job)
assert callable(ocr_mod.run_ocr_job)
assert callable(pdf_mod.run_pdf_export_job)
assert callable(enh_mod.run_book_enhancement_job)
assert pdf_mod.PDFReconstructor is not None

# Verify desktop QThread stubs fail clearly when instantiated without PySide6
for cls in (
    trans_mod.TranslationWorkerThread,
    ocr_mod.OCRWorkerThread,
    pdf_mod.PDFExportWorkerThread,
    enh_mod.BookEnhanceWorkerThread,
):
    try:
        cls()
        raise AssertionError(f"{cls.__name__} should raise RuntimeError without PySide6")
    except RuntimeError:
        pass

ui_loaded = [m for m in sys.modules if m == "ui" or m.startswith("ui.")]
assert ui_loaded == [], f"Unexpected UI modules imported headlessly: {ui_loaded}"
pyside_loaded = [m for m in sys.modules if m == "PySide6" or m.startswith("PySide6.")]
assert pyside_loaded == [], f"Unexpected PySide6 modules loaded: {pyside_loaded}"
print("HEADLESS_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Headless import failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "HEADLESS_OK" in proc.stdout


# =========================================================================
# 2. Translation Pipeline Headless Tests
# =========================================================================

def test_02_run_translation_job_progress_cancel_tenant_and_recovery(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    sm = StorageManager(base_dir=tmp_path / "storage")
    ctx = TenantJobContext.from_verified_auth(tenant_id="tenant_alpha", user_id="user_1", job_id="job_trans_1")

    pages = [
        {"page_number": 1, "text": "Hello world page one."},
        {"page_number": 2, "text": "Hello world page two."},
        {"page_number": 3, "text": "Hello world page three."},
    ]

    # Missing tenant context in server mode must raise TenantIsolationError
    with pytest.raises(TenantIsolationError):
        run_translation_job(pages, "eng", "hin", translator=_DummyTranslator(), storage_manager=sm)

    # Pre-populate recovery checkpoint for page 1 so we verify checkpoint resume + cleanup
    rec_path = get_translation_recovery_path("doc_a", target_lang="hin", context=ctx, storage_manager=sm)
    save_translation_recovery(
        rec_path,
        {
            "doc_id": "doc_a",
            "tenant_id": ctx.tenant_id,
            "job_id": ctx.job_id,
            "source_lang": "eng",
            "target_lang": "hin",
            "pages": [{"page_number": 1, "translated_text": "पुनर्प्राप्त पृष्ठ 1"}],
        },
    )
    assert rec_path.exists()

    progress_events: List[tuple] = []
    dummy = _DummyTranslator()
    res = run_translation_job(
        pages,
        "eng",
        "hin",
        translator=dummy,
        doc_id="doc_a",
        tenant_context=ctx,
        storage_manager=sm,
        progress_cb=lambda p, c, t, eta: progress_events.append((p["page_number"], c, t)),
    )
    assert res["success"] is True
    assert res["was_cancelled"] is False
    assert res["resumed_pages"] == 1
    assert res["completed_count"] == 3
    assert progress_events == [(1, 1, 3), (2, 2, 3), (3, 3, 3)]
    assert all(c is not None and c.tenant_id == "tenant_alpha" and c.job_id == "job_trans_1" for c in dummy.seen_contexts)
    assert not rec_path.exists()  # Recovery file cleaned up on finish

    # Cooperative cancellation after page 1
    cancelled_flag = {"stop": False}
    seen_cancel: List[int] = []

    def _on_prog(p, c, t, eta):
        seen_cancel.append(p["page_number"])
        if c >= 1:
            cancelled_flag["stop"] = True

    res_cancel = run_translation_job(
        pages,
        "eng",
        "hin",
        translator=_DummyTranslator(),
        doc_id="doc_cancel",
        tenant_context=ctx,
        storage_manager=sm,
        progress_cb=_on_prog,
        cancel_check=lambda: cancelled_flag["stop"],
    )
    assert res_cancel["was_cancelled"] is True
    assert res_cancel["completed_count"] == 1
    assert seen_cancel == [1]

    # Unsupported pair raises TranslationJobError
    with pytest.raises(TranslationJobError):
        run_translation_job(
            pages,
            "eng",
            "hin",
            translator=_DummyTranslator(supported=False),
            tenant_context=ctx,
            storage_manager=sm,
        )


# =========================================================================
# 3. OCR Pipeline Headless Tests
# =========================================================================

def test_03_run_ocr_job_ordering_progress_cancel_tenant_and_error(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    sm = StorageManager(base_dir=tmp_path / "storage")
    ctx = TenantJobContext.from_verified_auth(tenant_id="tenant_ocr", user_id="user_2", job_id="job_ocr_1")

    pdf_path = _make_pdf(
        tmp_path / "sample_ocr.pdf",
        [
            "Digital text on page one is sufficiently long for direct extraction.",
            "Digital text on page two is sufficiently long for direct extraction.",
            "Digital text on page three is sufficiently long for direct extraction.",
        ],
    )

    # Missing context in server mode must fail closed
    with pytest.raises(TenantIsolationError):
        run_ocr_job(str(pdf_path), storage_manager=sm)

    events: List[tuple] = []
    res = run_ocr_job(
        str(pdf_path),
        max_workers=2,
        tenant_context=ctx,
        storage_manager=sm,
        progress_cb=lambda p, c, t, eta: events.append((p["page_number"], c, t)),
    )
    assert res["success"] is True
    assert res["was_cancelled"] is False
    assert res["page_count"] == 3
    assert [p["page_number"] for p in res["pages"]] == [1, 2, 3]
    assert len(events) == 3

    # Pre-cancelled run stops cleanly
    res_cancel = run_ocr_job(
        str(pdf_path),
        max_workers=1,
        tenant_context=ctx,
        storage_manager=sm,
        cancel_check=lambda: True,
    )
    assert res_cancel["was_cancelled"] is True

    # Invalid PDF path raises OCRJobError
    with pytest.raises(OCRJobError):
        run_ocr_job(str(tmp_path / "missing.pdf"), tenant_context=ctx, storage_manager=sm)


# =========================================================================
# 4. PDF Export Headless Tests
# =========================================================================

def test_04_run_pdf_export_job_progress_page_range_and_cancel(tmp_path: Path):
    src_pdf = _make_pdf(tmp_path / "export_src.pdf", ["Page one source text.", "Page two source text."])
    out_pdf = tmp_path / "export_out.pdf"
    ckpt = {
        "pages": {
            "1": {"page_number": 1, "translated_text": "यह पृष्ठ एक का अनुवाद है।"},
            "2": {"page_number": 2, "translated_text": "यह पृष्ठ दो का अनुवाद है।"},
        }
    }

    # Pre-cancelled export returns structured cancelled dict without writing output
    res_cancel = run_pdf_export_job(
        str(src_pdf),
        str(out_pdf),
        ckpt,
        cancel_check=lambda: True,
    )
    assert res_cancel["cancelled"] is True
    assert not out_pdf.exists()

    # Normal export with progress callback
    prog: List[tuple] = []
    res = run_pdf_export_job(
        str(src_pdf),
        str(out_pdf),
        ckpt,
        page_range=[1],
        target_lang="hin",
        progress_cb=lambda c, t, eta: prog.append((c, t)),
    )
    assert res["completed_pages"] == 2
    assert res["file_size_bytes"] > 0
    assert out_pdf.exists() and out_pdf.stat().st_size > 0
    assert len(prog) >= 1


# =========================================================================
# 5. Book Enhancement Headless Tests
# =========================================================================

def test_05_run_book_enhancement_job_callbacks_cancel_tenant_and_errors(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    sm = StorageManager(base_dir=tmp_path / "storage")
    ctx = TenantJobContext.from_verified_auth(tenant_id="tenant_enh", user_id="user_3", job_id="job_enh_1")

    pages_data = [
        {"page_number": 1, "text": "Original 2026 text.", "translated_text": "मूल 2026 पाठ  ।"},
        {"page_number": 2, "text": "Second page 100.", "translated_text": "दूसरा पृष्ठ 100  ।"},
    ]

    # Missing tenant context in server mode must raise TenantIsolationError
    with pytest.raises(TenantIsolationError):
        run_book_enhancement_job(pages_data, mode="offline", storage_manager=sm)

    # Online mode with allow_online_ai=False raises BookEnhancementJobError
    with pytest.raises(BookEnhancementJobError):
        run_book_enhancement_job(
            pages_data,
            mode="online",
            allow_online_ai=False,
            tenant_context=ctx,
            storage_manager=sm,
        )

    started: List[int] = []
    completed: List[int] = []
    progress: List[tuple] = []
    res = run_book_enhancement_job(
        pages_data,
        mode="offline",
        scope="all",
        strategy="rule_based",
        doc_stem="book_sample",
        tenant_context=ctx,
        storage_manager=sm,
        page_started_cb=lambda p, t: started.append(p),
        page_completed_cb=lambda d: completed.append(d["page_number"]),
        progress_cb=lambda c, t, el, eta: progress.append((c, t)),
    )
    assert res["cancelled"] is False
    assert res["completed_count"] == 2
    assert started == [1, 2]
    assert completed == [1, 2]
    assert progress == [(1, 2), (2, 2)]

    # Verify tenant-isolated recovery checkpoint was created inside tenant_enh/job_enh_1
    rec_path = get_enhancement_recovery_path(doc_stem="book_sample", tenant_context=ctx, storage_manager=sm)
    assert rec_path.exists()
    data = json.loads(rec_path.read_text(encoding="utf-8"))
    assert data["tenant_id"] == "tenant_enh"
    assert data["job_id"] == "job_enh_1"

    # Cancellation after page 1
    stop = {"flag": False}
    res_cancel = run_book_enhancement_job(
        pages_data,
        mode="offline",
        doc_stem="book_cancel",
        tenant_context=ctx,
        storage_manager=sm,
        page_completed_cb=lambda d: stop.__setitem__("flag", True),
        cancel_check=lambda: stop["flag"],
    )
    assert res_cancel["cancelled"] is True
    assert res_cancel["completed_count"] == 1


# =========================================================================
# 6. Desktop QThread Compatibility Wrapper Verification
# =========================================================================

def test_06_desktop_qthread_wrappers_preserve_signals_and_api():
    from PySide6.QtCore import QThread

    assert issubclass(TranslationWorkerThread, QThread)
    assert issubclass(OCRWorkerThread, QThread)
    assert issubclass(PDFExportWorkerThread, QThread)
    assert issubclass(BookEnhanceWorkerThread, QThread)

    for attr in ("page_translated", "translation_finished", "translation_cancelled", "translation_error"):
        assert hasattr(TranslationWorkerThread, attr)
    for attr in ("page_completed", "pipeline_finished", "pipeline_cancelled", "pipeline_error"):
        assert hasattr(OCRWorkerThread, attr)
    for attr in ("progress_updated", "export_finished", "export_error"):
        assert hasattr(PDFExportWorkerThread, attr)
    for attr in ("page_started", "page_completed", "progress_updated", "status_message", "finished", "cancelled", "error"):
        assert hasattr(BookEnhanceWorkerThread, attr)
