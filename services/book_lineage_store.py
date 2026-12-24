"""
services/book_lineage_store.py
------------------------------
Strict Source ↔ Translated Book Lineage Catalog (SQLite WAL, Tenant-Isolated).

Guarantees:
  - Every uploaded book is scanned for metadata and stored under
    `tenants/<tenant_id>/books/<book_context>/source/<filename>` BEFORE translation.
  - Strict duplicate prevention via BOTH `sha256_hash` (exact bytes) AND `text_fingerprint`
    (normalized text) — prevents duplicate source books in Book Library.
  - Maintains strict 1-Parent (`source_books`) -> N-Children (`translated_books`) lineage
    with live status transitions (`converting` -> `converted` -> `proofread` -> `published`).

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

from services.legacy_paths import rebase_stored_paths  # noqa: E402

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from services.book_metadata_scanner import scan_uploaded_book_metadata
from services.storage_manager import StorageManager, atomic_write_bytes, resolve_within, sanitize_stem
from services.tenant_context import TenantJobContext, tenant_job_scope


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class BookLineageStore:
    """Thread-safe, tenant-isolated SQLite WAL catalog for Source -> Translated book lineage."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        base_storage = Path(__file__).resolve().parents[1] / "storage"
        self.db_path = Path(db_path) if db_path is not None else (base_storage / "book_lineage.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=10000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS source_books (
                    id                TEXT PRIMARY KEY,
                    tenant_id         TEXT NOT NULL,
                    user_id           TEXT NOT NULL,
                    book_context      TEXT NOT NULL,
                    original_filename TEXT NOT NULL,
                    sha256_hash       TEXT NOT NULL,
                    text_fingerprint  TEXT NOT NULL DEFAULT '',
                    file_ext          TEXT NOT NULL,
                    size_bytes        INTEGER NOT NULL DEFAULT 0,
                    title             TEXT NOT NULL DEFAULT '',
                    author            TEXT NOT NULL DEFAULT '',
                    isbn              TEXT NOT NULL DEFAULT '',
                    doc_type          TEXT NOT NULL DEFAULT '',
                    source_lang       TEXT NOT NULL DEFAULT 'eng',
                    stored_path       TEXT NOT NULL,
                    page_count        INTEGER NOT NULL DEFAULT 0,
                    word_count        INTEGER NOT NULL DEFAULT 0,
                    image_count       INTEGER NOT NULL DEFAULT 0,
                    metadata_json     TEXT NOT NULL DEFAULT '{}',
                    created_at        TEXT NOT NULL,
                    updated_at        TEXT NOT NULL
                );
                CREATE UNIQUE INDEX IF NOT EXISTS idx_src_books_tenant_hash
                    ON source_books (tenant_id, sha256_hash);
                CREATE INDEX IF NOT EXISTS idx_src_books_tenant_txtfp
                    ON source_books (tenant_id, text_fingerprint);

                CREATE TABLE IF NOT EXISTS translated_books (
                    id                TEXT PRIMARY KEY,
                    source_book_id    TEXT NOT NULL REFERENCES source_books(id) ON DELETE CASCADE,
                    tenant_id         TEXT NOT NULL,
                    user_id           TEXT NOT NULL,
                    job_id            TEXT NOT NULL DEFAULT '',
                    target_lang       TEXT NOT NULL,
                    output_format     TEXT NOT NULL DEFAULT 'pdf',
                    filename          TEXT NOT NULL,
                    stored_path       TEXT NOT NULL,
                    status            TEXT NOT NULL DEFAULT 'converting',
                    engine_used       TEXT NOT NULL DEFAULT '',
                    created_at        TEXT NOT NULL,
                    updated_at        TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_trn_books_source
                    ON translated_books (source_book_id, updated_at DESC);
                """
            )

    @staticmethod
    def _row_to_source(row: sqlite3.Row, translations: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        d = rebase_stored_paths(dict(row))
        try:
            d["metadata"] = json.loads(d.pop("metadata_json", "{}") or "{}")
        except Exception:
            d["metadata"] = {}
        d["translations"] = list(translations or [])
        return d

    def _list_translations_for_source(self, conn: sqlite3.Connection, source_book_id: str) -> List[Dict[str, Any]]:
        rows = conn.execute(
            "SELECT * FROM translated_books WHERE source_book_id = ? AND status != 'deleted' ORDER BY updated_at DESC",
            (source_book_id,),
        ).fetchall()
        return [rebase_stored_paths(dict(r)) for r in rows]

    def find_duplicate_source_book(
        self,
        *,
        tenant_id: str,
        sha256_hash: str,
        text_fingerprint: str = "",
    ) -> Optional[Dict[str, Any]]:
        """Checks for an existing source book in `tenant_id` by exact SHA-256 OR normalized text fingerprint."""
        clean_tid = str(tenant_id or "").strip()
        if not clean_tid:
            return None
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM source_books WHERE tenant_id = ? AND sha256_hash = ? LIMIT 1",
                (clean_tid, sha256_hash),
            ).fetchone()
            match_reason = "exact_file_hash"
            if row is None and (text_fingerprint or "").strip():
                row = conn.execute(
                    "SELECT * FROM source_books WHERE tenant_id = ? AND text_fingerprint = ? LIMIT 1",
                    (clean_tid, text_fingerprint.strip()),
                ).fetchone()
                match_reason = "identical_text_content"
            if row is None:
                return None
            trns = self._list_translations_for_source(conn, row["id"])
            out = self._row_to_source(row, trns)
            out["duplicate_match_reason"] = match_reason
            return out

    def register_source_book(
        self,
        *,
        tenant_id: str,
        user_id: str,
        book_context: str,
        filename: str,
        file_bytes: bytes,
        ctx: TenantJobContext,
        storage_manager: StorageManager,
        scanned_meta: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], bool]:
        """
        Scans metadata, enforces strict duplicate prevention (SHA-256 + text fingerprint),
        and saves unique source books into `tenants/<tid>/books/<ctx>/source/<filename>`.
        Returns `(source_book_record, is_duplicate)`.
        """
        meta = dict(scanned_meta) if scanned_meta is not None else scan_uploaded_book_metadata(file_bytes, filename)
        existing = self.find_duplicate_source_book(
            tenant_id=tenant_id,
            sha256_hash=meta["sha256_hash"],
            text_fingerprint=meta.get("text_fingerprint", ""),
        )
        if existing is not None:
            return existing, True

        clean_ctx = sanitize_stem(book_context or Path(filename).stem or "my_book")
        safe_fname = sanitize_stem(Path(filename).stem or "book") + (Path(filename).suffix.lower() or ".pdf")
        with tenant_job_scope(ctx):
            t_root = storage_manager.get_tenant_root(ctx)
            src_dir = resolve_within(t_root, "books", clean_ctx, "source")
            src_dir.mkdir(parents=True, exist_ok=True)
            stored_p = resolve_within(src_dir, safe_fname)
            atomic_write_bytes(stored_p, file_bytes)

        src_id = f"src_{uuid.uuid4().hex[:12]}"
        now = _iso_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO source_books (
                    id, tenant_id, user_id, book_context, original_filename,
                    sha256_hash, text_fingerprint, file_ext, size_bytes,
                    title, author, isbn, doc_type, source_lang, stored_path,
                    page_count, word_count, image_count, metadata_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    src_id,
                    str(tenant_id).strip(),
                    str(user_id).strip(),
                    clean_ctx,
                    meta["original_filename"],
                    meta["sha256_hash"],
                    meta.get("text_fingerprint", ""),
                    meta["file_ext"],
                    int(meta["size_bytes"]),
                    meta["title"],
                    meta["author"],
                    meta["isbn"],
                    meta["doc_type"],
                    meta["source_lang"],
                    str(stored_p),
                    int(meta["page_count"]),
                    int(meta["word_count"]),
                    int(meta["image_count"]),
                    json.dumps(meta.get("extra_metadata") or {}, ensure_ascii=False, default=str),
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM source_books WHERE id = ?", (src_id,)).fetchone()
            assert row is not None
            return self._row_to_source(row, []), False

    def get_source_book(self, *, tenant_id: str, source_book_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM source_books WHERE id = ? AND tenant_id = ?",
                (source_book_id, str(tenant_id).strip()),
            ).fetchone()
            if row is None:
                return None
            return self._row_to_source(row, self._list_translations_for_source(conn, row["id"]))

    def list_source_books(self, tenant_id: str, *, limit: int = 100) -> List[Dict[str, Any]]:
        clean_tid = str(tenant_id or "").strip()
        if not clean_tid:
            return []
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM source_books WHERE tenant_id = ? ORDER BY updated_at DESC LIMIT ?",
                (clean_tid, max(1, int(limit))),
            ).fetchall()
            return [self._row_to_source(r, self._list_translations_for_source(conn, r["id"])) for r in rows]

    def register_or_update_translation(
        self,
        *,
        source_book_id: str,
        tenant_id: str,
        user_id: str,
        target_lang: str,
        output_format: str = "pdf",
        filename: str = "",
        stored_path: str = "",
        status: str = "converted",
        job_id: str = "",
        engine_used: str = "",
    ) -> Optional[Dict[str, Any]]:
        """Links or updates a child translated book strictly under `source_book_id`."""
        clean_tid = str(tenant_id or "").strip()
        clean_lang = str(target_lang or "hin").strip().lower()
        clean_fmt = str(output_format or "pdf").strip().lower()
        now = _iso_now()
        with self._lock, self._connect() as conn:
            parent = conn.execute(
                "SELECT id FROM source_books WHERE id = ? AND tenant_id = ?",
                (source_book_id, clean_tid),
            ).fetchone()
            if parent is None:
                return None
            existing = conn.execute(
                """
                SELECT id FROM translated_books
                WHERE source_book_id = ? AND tenant_id = ? AND target_lang = ? AND output_format = ?
                LIMIT 1
                """,
                (source_book_id, clean_tid, clean_lang, clean_fmt),
            ).fetchone()
            if existing is not None:
                trn_id = existing["id"]
                conn.execute(
                    """
                    UPDATE translated_books
                    SET job_id = COALESCE(NULLIF(?, ''), job_id),
                        filename = COALESCE(NULLIF(?, ''), filename),
                        stored_path = COALESCE(NULLIF(?, ''), stored_path),
                        status = ?,
                        engine_used = COALESCE(NULLIF(?, ''), engine_used),
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (job_id, filename, stored_path, status, engine_used, now, trn_id),
                )
            else:
                trn_id = f"trn_{uuid.uuid4().hex[:12]}"
                conn.execute(
                    """
                    INSERT INTO translated_books (
                        id, source_book_id, tenant_id, user_id, job_id,
                        target_lang, output_format, filename, stored_path,
                        status, engine_used, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        trn_id,
                        source_book_id,
                        clean_tid,
                        str(user_id).strip(),
                        job_id,
                        clean_lang,
                        clean_fmt,
                        filename,
                        stored_path,
                        status,
                        engine_used,
                        now,
                        now,
                    ),
                )
            conn.execute("UPDATE source_books SET updated_at = ? WHERE id = ?", (now, source_book_id))
            row = conn.execute("SELECT * FROM translated_books WHERE id = ?", (trn_id,)).fetchone()
            return rebase_stored_paths(dict(row)) if row else None

    def mark_translation_deleted(self, tenant_id: str, stored_path: str) -> int:
        """
        Marks any `translated_books` lineage record matching `stored_path` (or its filename)
        as `deleted` so trashed files never reappear as phantoms in Book Library.
        """
        clean_tid = str(tenant_id or "").strip()
        clean_path = str(stored_path or "").strip()
        if not clean_tid or not clean_path:
            return 0
        fname = Path(clean_path).name
        now = _iso_now()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE translated_books
                SET status = 'deleted', updated_at = ?
                WHERE tenant_id = ?
                  AND status != 'deleted'
                  AND (stored_path = ? OR filename = ?)
                """,
                (now, clean_tid, clean_path, fname),
            )
            return int(cur.rowcount or 0)

    def delete_all_books_for_tenant(self, tenant_id: str) -> int:
        """Deletes all source_books and translated_books lineage entries strictly for `tenant_id`."""
        clean_tid = str(tenant_id or "").strip()
        if not clean_tid:
            return 0
        with self._lock, self._connect() as conn:
            c1 = conn.execute("DELETE FROM translated_books WHERE tenant_id = ?", (clean_tid,))
            c2 = conn.execute("DELETE FROM source_books WHERE tenant_id = ?", (clean_tid,))
            return int((c1.rowcount or 0) + (c2.rowcount or 0))


_DEFAULT_LINEAGE_STORE: Optional[BookLineageStore] = None
_LINEAGE_LOCK = threading.Lock()


def get_book_lineage_store(db_path: Optional[Path] = None) -> BookLineageStore:
    global _DEFAULT_LINEAGE_STORE
    if db_path is not None:
        return BookLineageStore(db_path=db_path)
    with _LINEAGE_LOCK:
        if _DEFAULT_LINEAGE_STORE is None:
            _DEFAULT_LINEAGE_STORE = BookLineageStore()
        return _DEFAULT_LINEAGE_STORE
