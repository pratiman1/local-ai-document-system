"""
Phase 12 Foolproofing & Chaos Test Suite (100% Offline):
1. Headless imports with PySide6 blocked and zero `ui/` imports.
2. Bad inputs: 0-byte file, fake `.pdf`, password-protected PDF, oversized upload, `../../etc/passwd`.
3. Low disk space pre-flight guard (`InsufficientDiskSpaceError` with MB needed vs available).
4. Stale crashed `"running"` job reconciliation -> marked `"interrupted"` & unlocks admission gate.
5. Per-page partial-failure isolation (4 of 5 pages succeed, 1 fails without aborting job).
6. Strict atomic write (mid-write failure preserves previous valid file) & 7-day Soft Delete/Restore.
7. Last-Admin Protection (`LastAdminProtectionError`) & server-side RBAC (`PermissionError`).
8. Proofreading Studio auto-save draft restore + Global UI Error Boundary (`ERR-XXXXXX`, zero secret leak).
"""

from __future__ import annotations

import sqlite3
import subprocess
import sys
from collections import namedtuple
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pymupdf
import pytest

from services.auth_db import AuthDatabase, AuthError, LastAdminProtectionError
from services.input_validator import (
    InputValidationError,
    InputValidator,
    InsufficientDiskSpaceError,
)
from services.job_coordinator import JobCoordinator
from services.job_recovery import (
    atomic_write_file_strict,
    list_trashed_book_files,
    reconcile_stale_jobs,
    restore_trashed_book_file,
    run_pages_with_partial_failure_isolation,
    soft_delete_book_file,
)
from services.storage_manager import PathTraversalError, StorageManager, resolve_within
import web_app


def _make_encrypted_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    p = doc.new_page()
    p.insert_text((72, 100), "Secret content")
    raw = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="secret123", owner_pw="owner123")
    doc.close()
    return raw


def _make_valid_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    p = doc.new_page()
    p.insert_text((72, 100), "Valid page 1")
    raw = doc.tobytes()
    doc.close()
    return raw


def test_01_phase12_headless_imports_zero_pyside6_and_ui() -> None:
    project_root = Path(__file__).resolve().parents[1]
    script = (
        "import sys\n"
        "class _BlockPySide6:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'PySide6' or fullname.startswith('PySide6.'):\n"
        "            raise ImportError('PySide6 blocked in headless test')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockPySide6())\n"
        "import services.input_validator\n"
        "import services.job_recovery\n"
        "import services.auth_db\n"
        "import web_app\n"
        "bad = [m for m in sys.modules if m == 'PySide6' or m.startswith('PySide6.') or m == 'ui' or m.startswith('ui.')]\n"
        "assert not bad, f'Forbidden UI modules loaded: {bad}'\n"
        "print('HEADLESS_PHASE12_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert "HEADLESS_PHASE12_OK" in proc.stdout


def test_02_bad_inputs_and_low_disk_space_guards(tmp_path: Path) -> None:
    # 1. 0-byte file
    with pytest.raises(InputValidationError, match="empty"):
        InputValidator.validate_upload(b"", "empty.pdf", target_dir=tmp_path)

    # 2. Fake .pdf with non-PDF magic bytes
    with pytest.raises(InputValidationError, match="not a valid PDF"):
        InputValidator.validate_upload(b"NOT_A_PDF_AT_ALL", "spoofed.pdf", target_dir=tmp_path)

    # 3. Password-protected / encrypted PDF
    enc_pdf = _make_encrypted_pdf_bytes()
    with pytest.raises(InputValidationError, match="password-protected"):
        InputValidator.validate_upload(enc_pdf, "locked.pdf", target_dir=tmp_path)

    # 4. Oversized upload
    with pytest.raises(InputValidationError, match="exceeds the maximum allowed limit"):
        InputValidator.validate_upload(b"%PDF-1.7\n" + b"0" * (2 * 1024 * 1024), "huge.pdf", max_upload_mb=1, target_dir=tmp_path)

    # 5. Path traversal (`../../etc/passwd`)
    with pytest.raises(PathTraversalError):
        InputValidator.validate_upload(b"hello", "../../etc/passwd", target_dir=tmp_path)
    with pytest.raises(PathTraversalError):
        InputValidator.sanitize_and_verify_path(tmp_path, "../../etc/passwd")

    # 6. Low disk space pre-flight guard
    Usage = namedtuple("Usage", ["total", "used", "free"])
    low_disk = lambda _p: Usage(10 * 1024**3, 9 * 1024**3, 120 * 1024 * 1024)  # 120 MB free
    with pytest.raises(InsufficientDiskSpaceError) as exc_info:
        InputValidator.validate_upload(
            _make_valid_pdf_bytes(),
            "ok.pdf",
            target_dir=tmp_path,
            min_free_disk_mb=500,
            disk_usage_fn=low_disk,
        )
    assert exc_info.value.required_mb >= 500
    assert exc_info.value.available_mb == 120.0


def test_03_stale_job_reconciliation_and_partial_page_failure(tmp_path: Path) -> None:
    db_path = tmp_path / "auth.db"
    auth_db = AuthDatabase(db_path)
    coord = JobCoordinator()
    user = auth_db.register_user(
        username="crash_user",
        email="crash@example.com",
        password="StrongPassword123!",
        full_name="Crash User",
    )

    # Simulate a crashed 'running' job in SQLite with stale heartbeat (> 60s ago)
    job_id = "job_crashed_99"
    auth_db.create_job(
        job_id=job_id,
        tenant_id=user.tenant_id,
        user_id=user.user_id,
        original_filename="crashed_book.pdf",
        source_lang="eng",
        target_lang="hin",
        mode="offline",
    )
    stale_iso = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("UPDATE jobs SET heartbeat_at = ?, updated_at = ? WHERE id = ?", (stale_iso, stale_iso, job_id))

    # Reconcile on startup -> marks 'interrupted' & unlocks admission gate
    recovered = reconcile_stale_jobs(auth_db, coordinator=coord, stale_after_seconds=60)
    assert len(recovered) == 1
    assert recovered[0]["job_id"] == job_id
    row = auth_db.get_job_for_tenant(job_id=job_id, tenant_id=user.tenant_id)
    assert row is not None and row["status"] == "interrupted"
    assert coord.get_server_admission_status(user.tenant_id)["can_submit"] is True

    # Per-page partial-failure isolation: page 3 fails, pages 1,2,4,5 complete cleanly
    pages = [{"page_number": i, "text": f"Page {i}"} for i in range(1, 6)]

    def _process(p: Dict[str, Any]) -> Dict[str, Any]:
        if p["page_number"] == 3:
            raise RuntimeError("Corrupt image stream on page 3")
        return {"page_number": p["page_number"], "translated_text": f"OK {p['page_number']}"}

    res = run_pages_with_partial_failure_isolation(pages, _process)
    assert res["completed_count"] == 4
    assert res["failed_count"] == 1
    assert res["partial_failure"] is True
    assert res["failed_pages"][0]["page_number"] == 3
    assert "4 of 5 pages completed" in res["summary"]


def test_04_atomic_write_and_7_day_soft_delete_restore(tmp_path: Path) -> None:
    storage_root = tmp_path / "storage"
    auth_db = AuthDatabase(tmp_path / "auth.db")
    sm = StorageManager(base_dir=storage_root)
    user = auth_db.register_user(
        username="atomic_user",
        email="atomic@example.com",
        password="StrongPassword123!",
        full_name="Atomic User",
    )
    tok = auth_db.create_session(user)
    ctx = auth_db.mint_verified_context_for_session(tok)

    # 1. Atomic write: write valid file, then simulate mid-write crash -> previous file stays intact
    book_file = resolve_within(sm.get_tenant_root(ctx), "books", "My_Book", "chapter1.txt")
    atomic_write_file_strict(book_file, lambda f: f.write(b"ORIGINAL_VALID_CONTENT"))
    assert book_file.read_bytes() == b"ORIGINAL_VALID_CONTENT"

    def _crashing_writer(f: Any) -> None:
        f.write(b"PARTIAL_CORRUPT_")
        raise IOError("Simulated power loss mid-write")

    with pytest.raises(IOError):
        atomic_write_file_strict(book_file, _crashing_writer)

    assert book_file.read_bytes() == b"ORIGINAL_VALID_CONTENT"
    assert not list(book_file.parent.glob("*.tmp"))

    # 2. 7-day Soft Delete & Restore
    trash_meta = soft_delete_book_file(book_file, ctx=ctx, storage_manager=sm)
    assert not book_file.exists()
    trashed_list = list_trashed_book_files(ctx, sm)
    assert len(trashed_list) == 1
    assert trashed_list[0]["trash_id"] == trash_meta["trash_id"]

    restored_path = restore_trashed_book_file(trash_meta["trash_id"], ctx=ctx, storage_manager=sm)
    assert restored_path.is_file()
    assert restored_path.read_bytes() == b"ORIGINAL_VALID_CONTENT"
    assert list_trashed_book_files(ctx, sm) == []


def test_05_last_admin_protection_rbac_draft_autosave_and_error_boundary(tmp_path: Path) -> None:
    auth_db = AuthDatabase(tmp_path / "auth.db")
    admin = auth_db.register_user(
        username="sole_admin",
        email="admin@example.com",
        password="AdminPassword123!",
        full_name="Sole Admin",
    )
    member = auth_db.register_user(
        username="regular_mem",
        email="mem@example.com",
        password="MemberPassword123!",
        full_name="Regular Member",
    )

    # 1. Last-Admin Protection
    with pytest.raises(LastAdminProtectionError):
        auth_db.set_user_role(admin, admin.user_id, "member")
    with pytest.raises(LastAdminProtectionError):
        auth_db.set_user_active(admin, admin.user_id, False)

    # 2. Server-side RBAC: member calling admin service method raises PermissionError
    with pytest.raises(PermissionError):
        auth_db.update_system_settings(member, {"max_upload_mb": 999})
    with pytest.raises(PermissionError):
        auth_db.list_all_users(member)

    # 3. Proofreading Studio Auto-Save Draft survives simulated refresh & is tenant-isolated
    auth_db.save_studio_draft(
        tenant_id=member.tenant_id,
        doc_key="book_hin",
        page_number=2,
        draft_text="Unsaved edited Hindi paragraph.",
        layout={"alignment": "justify", "font_size": 12.5},
    )
    restored = auth_db.load_studio_draft(tenant_id=member.tenant_id, doc_key="book_hin", page_number=2)
    assert restored is not None
    assert restored["draft_text"] == "Unsaved edited Hindi paragraph."
    assert restored["layout"]["alignment"] == "justify"
    # Other tenant cannot read member's draft
    assert auth_db.load_studio_draft(tenant_id=admin.tenant_id, doc_key="book_hin", page_number=2) is None

    # 4. Global UI Error Boundary returns structured ERR-XXXXXX with zero leaked secrets or tracebacks
    def _exploding_handler() -> None:
        raise RuntimeError("Database boom with api_key=sk-ant-topsecret99999")

    boundary = web_app.execute_with_error_boundary(_exploding_handler)
    assert boundary["ok"] is False
    assert str(boundary["error_id"]).startswith("ERR-")
    assert "Your saved files are safe" in boundary["user_message"]
    assert "sk-ant-topsecret99999" not in boundary["user_message"]
    assert "Traceback" not in boundary["user_message"]
