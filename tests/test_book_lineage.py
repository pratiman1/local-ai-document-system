"""
tests/test_book_lineage.py
--------------------------
100% offline verification of:
  1. Pre-Save Book Metadata Scanner (PDF, TXT/MD, ISBN, word/page/image count, language, text_fingerprint).
  2. Library-first source storage under `tenants/<tid>/books/<ctx>/source/<filename>`.
  3. Strict duplicate upload prevention by BOTH exact SHA-256 hash AND normalized text fingerprint
     (even when re-uploaded under a different filename!).
  4. Strict 1-Parent -> N-Translations lineage (`converting` -> `converted` -> `proofread`) across
     multiple target languages (`hin`, `ben`).
  5. Strict multi-tenant isolation + headless AST guard.
"""

from __future__ import annotations

import ast
from pathlib import Path

from services.book_lineage_store import BookLineageStore
from services.book_metadata_scanner import scan_uploaded_book_metadata
from services.local_document_loader import save_editor_bundle_to_book_folder
from services.storage_manager import StorageManager
from services.tenant_context import TenantJobContext


def test_metadata_scanner_extracts_pdf_and_text_metadata() -> None:
    import fitz

    doc = fitz.open()
    pg = doc.new_page()
    pg.insert_text(
        (50, 72),
        "The River of Varanasi\nISBN 978-0-13-468599-1\n"
        "This is a sample English book chapter containing enough words to compute a stable normalized text fingerprint for duplicate checks.",
    )
    doc.set_metadata({"title": "The River of Varanasi", "author": "Anita Rao"})
    pdf_bytes = doc.tobytes()
    doc.close()

    meta = scan_uploaded_book_metadata(pdf_bytes, "river_book.pdf")
    assert meta["title"] == "The River of Varanasi"
    assert meta["author"] == "Anita Rao"
    assert meta["isbn"] == "9780134685991"
    assert meta["doc_type"] == "Digital PDF"
    assert meta["page_count"] == 1
    assert meta["word_count"] >= 15
    assert meta["source_lang"] == "eng"
    assert len(meta["sha256_hash"]) == 64
    assert len(meta["text_fingerprint"]) == 64


def test_strict_duplicate_prevention_and_parent_child_lineage(tmp_path: Path) -> None:
    sm = StorageManager(tmp_path / "storage")
    store = BookLineageStore(db_path=tmp_path / "book_lineage.db")
    ctx_a = TenantJobContext.from_verified_auth(tenant_id="tenant_a", user_id="user_a", job_id="job_1")
    ctx_b = TenantJobContext.from_verified_auth(tenant_id="tenant_b", user_id="user_b", job_id="job_2")

    book_text = (
        "Chapter One. Once upon a time near the sacred river of Varanasi, an ancient manuscript "
        "was preserved carefully across generations of scholars and historians for future readers."
    ).encode("utf-8")

    # 1. First upload -> scanned & saved under books/<ctx>/source/<filename>
    src_rec, is_dup = store.register_source_book(
        tenant_id="tenant_a",
        user_id="user_a",
        book_context="varanasi_story",
        filename="varanasi_story.txt",
        file_bytes=book_text,
        ctx=ctx_a,
        storage_manager=sm,
    )
    assert is_dup is False
    assert Path(src_rec["stored_path"]).is_file()
    assert "/source/" in src_rec["stored_path"]

    # 2. Exact byte duplicate -> strictly blocked, returns existing source_book_id
    dup_rec1, is_dup1 = store.register_source_book(
        tenant_id="tenant_a",
        user_id="user_a",
        book_context="different_folder",
        filename="renamed_copy.txt",
        file_bytes=book_text,
        ctx=ctx_a,
        storage_manager=sm,
    )
    assert is_dup1 is True
    assert dup_rec1["id"] == src_rec["id"]
    assert dup_rec1["duplicate_match_reason"] == "exact_file_hash"

    # 3. Same text content with extra whitespace (different SHA-256, same text_fingerprint) -> ALSO blocked!
    dup_rec2, is_dup2 = store.register_source_book(
        tenant_id="tenant_a",
        user_id="user_a",
        book_context="another_folder",
        filename="whitespace_copy.txt",
        file_bytes=b"\n\n  " + book_text + b"   \n",
        ctx=ctx_a,
        storage_manager=sm,
    )
    assert is_dup2 is True
    assert dup_rec2["id"] == src_rec["id"]
    assert dup_rec2["duplicate_match_reason"] == "identical_text_content"

    # 4. Link 2 target languages (hin + ben) strictly under the SAME parent source_book_id
    t_hi = store.register_or_update_translation(
        source_book_id=src_rec["id"],
        tenant_id="tenant_a",
        user_id="user_a",
        target_lang="hin",
        output_format="pdf",
        filename="varanasi_hin.pdf",
        stored_path="/tmp/varanasi_hin.pdf",
        status="converting",
    )
    assert t_hi is not None and t_hi["status"] == "converting"

    t_hi_done = store.register_or_update_translation(
        source_book_id=src_rec["id"],
        tenant_id="tenant_a",
        user_id="user_a",
        target_lang="hin",
        output_format="pdf",
        filename="varanasi_hin_edited.pdf",
        stored_path="/tmp/varanasi_hin_edited.pdf",
        status="proofread",
    )
    assert t_hi_done is not None and t_hi_done["id"] == t_hi["id"]
    assert t_hi_done["status"] == "proofread"

    t_bn = store.register_or_update_translation(
        source_book_id=src_rec["id"],
        tenant_id="tenant_a",
        user_id="user_a",
        target_lang="ben",
        output_format="epub",
        filename="varanasi_ben.epub",
        stored_path="/tmp/varanasi_ben.epub",
        status="converted",
    )
    assert t_bn is not None

    parent_after = store.get_source_book(tenant_id="tenant_a", source_book_id=src_rec["id"])
    assert parent_after is not None
    assert len(parent_after["translations"]) == 2

    # 5. Strict tenant isolation: Tenant B sees ZERO books from Tenant A
    assert store.list_source_books("tenant_b") == []
    assert store.get_source_book(tenant_id="tenant_b", source_book_id=src_rec["id"]) is None
    src_b, is_dup_b = store.register_source_book(
        tenant_id="tenant_b",
        user_id="user_b",
        book_context="varanasi_b",
        filename="varanasi_story.txt",
        file_bytes=book_text,
        ctx=ctx_b,
        storage_manager=sm,
    )
    assert is_dup_b is False
    assert src_b["id"] != src_rec["id"]


def test_lineage_modules_are_100_percent_headless() -> None:
    repo = Path(__file__).resolve().parents[1]
    for rel in ("services/book_metadata_scanner.py", "services/book_lineage_store.py"):
        tree = ast.parse((repo / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("PySide6")
                    assert not alias.name.startswith("ui.")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("PySide6")
                assert not mod.startswith("ui.")
