"""
tests/test_book_library_dedup.py
--------------------------------
100% offline verification of:
  1. `save_editor_bundle_to_book_folder(..., replace_latest=True)` replacing older duplicates.
  2. `detect_duplicate_books` catching both logical stem duplicates and exact SHA-256 duplicates.
  3. `deduplicate_book_library` keeping the newest copy and cleaning older duplicates safely.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from services.local_document_loader import (
    deduplicate_book_library,
    detect_duplicate_books,
    save_editor_bundle_to_book_folder,
)
from services.storage_manager import StorageManager
from services.tenant_context import TenantJobContext


def test_replace_latest_and_deduplicate_book_library(tmp_path: Path) -> None:
    sm = StorageManager(tmp_path)
    ctx = TenantJobContext.from_verified_auth(
        tenant_id="tenant_lib",
        user_id="user_lib",
        job_id="job_lib_1",
    )
    book_dir = sm.get_tenant_root(ctx) / "books" / "my_novel"
    book_dir.mkdir(parents=True, exist_ok=True)

    # Seed an older copy of the same logical book & format
    older = book_dir / "novel_hin_20261201.txt"
    older.write_text("Old draft text", encoding="utf-8")
    os.utime(older, (time.time() - 3600, time.time() - 3600))

    bundle = {
        "doc_stem": "novel",
        "book_context": "my_novel",
        "target_lang": "hin",
        "pages": [{"page_number": 1, "original_text": "Hello", "translated_text": "नमस्ते (Proofread)"}],
    }
    res = save_editor_bundle_to_book_folder(
        bundle,
        book_context="my_novel",
        export_format="txt",
        ctx=ctx,
        storage_manager=sm,
        replace_latest=True,
    )
    assert Path(res["saved_path"]).is_file()
    assert "novel_hin_20261201.txt" in res["replaced_duplicates"]
    assert not older.exists()

    # Now seed logical + exact SHA-256 duplicates to test 1-click Book Library cleanup
    dup_old = book_dir / "novel_hin_v1.txt"
    dup_old.write_text("Old v1 draft", encoding="utf-8")
    os.utime(dup_old, (time.time() - 7200, time.time() - 7200))

    exact_dup = book_dir / "copy_identical.txt"
    exact_dup.write_bytes(Path(res["saved_path"]).read_bytes())
    os.utime(exact_dup, (time.time() - 1800, time.time() - 1800))

    grouped = {"my_novel": [Path(res["saved_path"]), dup_old, exact_dup]}
    scan = detect_duplicate_books(grouped)
    assert scan["has_duplicates"] is True
    assert scan["duplicate_count"] == 2

    trashed: list[str] = []
    def _mock_soft_delete(p: Path, *, ctx, storage_manager) -> None:
        trashed.append(p.name)
        p.unlink()

    cleaned = deduplicate_book_library(
        grouped,
        ctx=ctx,
        storage_manager=sm,
        soft_delete_fn=_mock_soft_delete,
    )
    assert cleaned["removed_count"] == 2
    assert Path(res["saved_path"]).is_file()
    assert not dup_old.exists()
    assert not exact_dup.exists()
    assert set(trashed) == {"novel_hin_v1.txt", "copy_identical.txt"}
