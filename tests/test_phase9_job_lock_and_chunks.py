"""
Phase 9 Tests:
1. Headless imports with PySide6 blocked and zero `ui/` imports.
2. Single-active-job admission lock (`JobBusyError`), privacy-safe busy status (zero leak of
   other tenant's filename/ID), cross-tenant cancel blocking, and clean slot release.
3. Refresh-safe recovery: in-memory coordinator + SQLite `jobs` live progress columns
   (`stage_num`, `stage_message`, `completed_pages`, `progress_pct`) + stale job cleanup.
4. Chunked multi-thread merge: 12-page PDF split into 3 chunks of 4 pages across 3 threads
   merges strictly into ONE unified 12-page bundle -> ONE 12-page PDF + ONE TXT file.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from typing import Any, List

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pymupdf
import pytest

from services.auth_db import AuthDatabase
from services.job_coordinator import (
    JobBusyError,
    JobCoordinator,
    build_page_chunks,
    run_chunked_processing_stages,
)
from services.storage_manager import StorageManager
from translation.base_translator import TranslationOutput, Translator
import web_app


def _make_n_page_pdf(n_pages: int) -> bytes:
    doc = pymupdf.open()
    for i in range(1, n_pages + 1):
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 100), f"English source text for chapter page number {i}.", fontsize=12)
    raw = doc.tobytes()
    doc.close()
    return raw


class _MockChunkTranslator(Translator):
    def is_available(self) -> bool:
        return True

    def is_pair_supported(self, source: str, target: str) -> bool:
        return True

    def get_name(self) -> str:
        return "mock_chunk_indictrans2"

    def supported_pairs(self) -> List[tuple]:
        return [("eng", "hin")]

    def get_installation_instructions(self, pair: Any = None) -> str:
        return ""

    def translate(self, text: str, source: str = "eng", target: str = "hin") -> TranslationOutput:
        return TranslationOutput(
            translated_text=f"अनुवादित: {text.strip()}।",
            source_language=source,
            target_language=target,
        )

    def translate_batch(
        self, texts: List[str], source: str = "eng", target: str = "hin", max_length: int = 256
    ) -> List[TranslationOutput]:
        return [self.translate(t, source=source, target=target) for t in texts]


def test_phase9_headless_imports_zero_pyside6_and_ui() -> None:
    """Verify auth_db, job_coordinator, and web_app import cleanly with PySide6 blocked."""
    project_root = Path(__file__).resolve().parents[1]
    script = (
        "import sys\n"
        "class _BlockPySide6:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'PySide6' or fullname.startswith('PySide6.'):\n"
        "            raise ImportError('PySide6 blocked in headless test')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockPySide6())\n"
        "import services.auth_db\n"
        "import services.job_coordinator\n"
        "import web_app\n"
        "bad = [m for m in sys.modules if m == 'PySide6' or m.startswith('PySide6.') or m == 'ui' or m.startswith('ui.')]\n"
        "assert not bad, f'Forbidden UI modules loaded: {bad}'\n"
        "print('HEADLESS_PHASE9_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert "HEADLESS_PHASE9_OK" in proc.stdout


def test_single_active_job_lock_privacy_and_slot_release() -> None:
    """User B is blocked with JobBusyError while User A's job is active, with zero metadata leak."""
    coord = JobCoordinator()

    coord.try_acquire_job_slot(
        tenant_id="ten_alice_secret",
        user_id="usr_alice",
        job_id="job_alice_1",
        original_filename="Confidential_Merger_Plan.pdf",
        total_pages=20,
        max_concurrent=1,
    )

    # User B attempting a second job is immediately blocked
    with pytest.raises(JobBusyError):
        coord.try_acquire_job_slot(
            tenant_id="ten_bob",
            user_id="usr_bob",
            job_id="job_bob_1",
            original_filename="bob_doc.pdf",
            total_pages=5,
            max_concurrent=1,
        )

    # Privacy-safe admission check for User B: zero disclosure of Alice's tenant/filename
    adm_b = coord.get_server_admission_status("ten_bob", max_concurrent=1)
    assert adm_b["can_submit"] is False
    assert adm_b["busy_by_other"] is True
    assert adm_b["own_active_job"] is None
    assert "Confidential_Merger_Plan" not in adm_b["busy_message"]
    assert "ten_alice_secret" not in adm_b["busy_message"]

    # User B cannot cancel User A's job
    with pytest.raises(PermissionError):
        coord.request_cancel("job_alice_1", "ten_bob")

    # User A cancels & releases slot -> User B can now acquire cleanly
    assert coord.request_cancel("job_alice_1", "ten_alice_secret") is True
    assert coord.is_cancelled("job_alice_1") is True
    coord.release_job_slot("job_alice_1", "ten_alice_secret", status="cancelled")

    adm_b_after = coord.get_server_admission_status("ten_bob", max_concurrent=1)
    assert adm_b_after["can_submit"] is True
    rec_b = coord.try_acquire_job_slot(
        tenant_id="ten_bob",
        user_id="usr_bob",
        job_id="job_bob_1",
        original_filename="bob_doc.pdf",
        total_pages=5,
        max_concurrent=1,
    )
    assert rec_b["status"] == "running"
    coord.release_job_slot("job_bob_1", "ten_bob", status="completed")


def test_refresh_safe_recovery_coordinator_and_sqlite_progress(tmp_path: Path) -> None:
    """Fresh UI read after simulated browser refresh recovers exact stage, pages, % & previews."""
    auth_db = AuthDatabase(tmp_path / "auth.db")
    user = auth_db.register_user(
        username="refresh_user",
        email="refresh@example.com",
        password="StrongPass123!",
        full_name="Refresh User",
    )
    coord = JobCoordinator()
    job_id = "job_refresh_01"

    auth_db.create_job(
        job_id=job_id,
        tenant_id=user.tenant_id,
        user_id=user.user_id,
        original_filename="big_book.pdf",
        source_lang="eng",
        target_lang="hin",
        mode="offline",
    )
    coord.try_acquire_job_slot(
        tenant_id=user.tenant_id,
        user_id=user.user_id,
        job_id=job_id,
        original_filename="big_book.pdf",
        total_pages=20,
        max_concurrent=1,
    )

    # Simulate mid-run progress update
    coord.update_progress(
        job_id,
        user.tenant_id,
        stage_num=2,
        stage_message="Stage 2 of 4: Translating page 7 of 20",
        completed_pages=7,
        total_pages=20,
        progress_pct=45,
        page_preview={"page_number": 7, "original_text": "Source p7", "translated_text": "अनुवाद p7"},
        auth_db=auth_db,
    )

    # Simulate F5 refresh: fresh read from coordinator AND SQLite
    reattached = coord.get_active_job_for_tenant(user.tenant_id)
    assert reattached is not None
    assert reattached["stage_num"] == 2
    assert reattached["completed_pages"] == 7
    assert reattached["progress_pct"] == 45
    assert 7 in reattached["completed_page_previews"]

    db_row = auth_db.get_job_for_tenant(job_id=job_id, tenant_id=user.tenant_id)
    assert db_row is not None
    assert db_row["stage_num"] == 2
    assert db_row["completed_pages"] == 7
    assert db_row["progress_pct"] == 45
    assert len(auth_db.get_active_running_jobs()) == 1

    # Verify stale running job cleanup works after restart/timeout
    time.sleep(1.05)
    cleaned = auth_db.mark_stale_running_jobs_failed(stale_after_seconds=1)
    assert cleaned == 1
    assert len(auth_db.get_active_running_jobs()) == 0
    coord.release_job_slot(job_id, user.tenant_id, status="failed")


def test_chunked_multithread_12_page_merge_and_single_pdf_txt_export(tmp_path: Path) -> None:
    """12-page PDF split into 3 chunks of 4 pages across 3 threads merges strictly into 1 unified 12-page PDF + TXT."""
    assert build_page_chunks(12, chunk_size=4) == [
        [1, 2, 3, 4],
        [5, 6, 7, 8],
        [9, 10, 11, 12],
    ]

    storage_root = tmp_path / "storage"
    auth_db = AuthDatabase(tmp_path / "auth.db")
    storage_manager = StorageManager(base_dir=storage_root)
    coord = JobCoordinator()

    user = auth_db.register_user(
        username="chunk_user",
        email="chunk@example.com",
        password="StrongPass123!",
        full_name="Chunk User",
    )
    tok = auth_db.create_session(user)
    ctx = auth_db.mint_verified_context_for_session(tok)

    pdf_bytes = _make_n_page_pdf(12)
    bundle = run_chunked_processing_stages(
        file_bytes=pdf_bytes,
        original_filename="twelve_page_book.pdf",
        source_lang="eng",
        target_lang="hin",
        mode="offline",
        book_context="Twelve_Page_Book",
        chunk_size=4,
        chunk_workers=3,
        ctx=ctx,
        storage_manager=storage_manager,
        auth_db=auth_db,
        translator=_MockChunkTranslator(),
        coordinator=coord,
    )

    assert bundle["page_count"] == 12
    assert [p["page_number"] for p in bundle["pages"]] == list(range(1, 13))
    assert bundle["chunk_summary"] == {"chunk_size": 4, "chunk_workers": 3, "total_chunks": 3}

    # Admission slot must be released after completion
    assert coord.get_server_admission_status(user.tenant_id)["can_submit"] is True

    # Export ONE single unified 12-page PDF and ONE single TXT
    exp = web_app.export_processed_document(
        bundle,
        export_format="both",
        save_to_book_folder=True,
        book_context="Twelve_Page_Book",
        ctx=ctx,
        storage_manager=storage_manager,
        auth_db=auth_db,
    )
    assert "pdf" in exp["artifacts"]
    assert "txt" in exp["artifacts"]

    out_pdf = pymupdf.open(stream=exp["artifacts"]["pdf"]["bytes"], filetype="pdf")
    try:
        assert len(out_pdf) == 12
    finally:
        out_pdf.close()

    txt_content = exp["artifacts"]["txt"]["bytes"].decode("utf-8")
    for i in range(1, 13):
        assert f"page number {i}" in txt_content
