"""
services/terminology_store.py
-----------------------------
Tenant-isolated, language-keyed SQLite WAL Terminology & Glossary Manager for KLINGUA AI.

One book can hold independent approved glossaries per `(source_lang, target_lang)` pair
(`eng->hin`, `eng->tel`, `eng->tam`, `eng->urd`, etc.), feeding Pass 1, Pass 2, and QA.

100% pure-Python — zero PySide6 and zero `streamlit` imports.
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config.language_profiles import get_language_profile, normalize_lang_code

logger = logging.getLogger(__name__)

TERM_CATEGORIES: Tuple[str, ...] = (
    "Person",
    "Institution",
    "Academic",
    "Biographical",
    "Technical",
    "Legal",
    "General",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _norm_term(term: str) -> str:
    return " ".join((term or "").strip().lower().split())


class TerminologyStore:
    """Thread-safe SQLite WAL store for per-book, per-language terminology locks."""

    def __init__(self, db_path: str | Path = "storage/book_terminology.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS book_terminology (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tenant_id TEXT NOT NULL,
                    book_context TEXT NOT NULL,
                    source_lang TEXT NOT NULL,
                    target_lang TEXT NOT NULL,
                    source_term TEXT NOT NULL,
                    source_term_norm TEXT NOT NULL,
                    approved_translation TEXT NOT NULL,
                    transliteration TEXT NOT NULL DEFAULT '',
                    term_category TEXT NOT NULL DEFAULT 'General',
                    usage_context TEXT NOT NULL DEFAULT '',
                    is_approved INTEGER NOT NULL DEFAULT 1,
                    updated_by TEXT NOT NULL DEFAULT '',
                    updated_at_utc TEXT NOT NULL,
                    UNIQUE(tenant_id, book_context, source_lang, target_lang, source_term_norm)
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_book_terminology_lookup
                ON book_terminology(tenant_id, book_context, source_lang, target_lang, is_approved)
                """
            )

    def upsert_term(
        self,
        *,
        tenant_id: str,
        book_context: str,
        source_lang: str,
        target_lang: str,
        source_term: str,
        approved_translation: str,
        transliteration: str = "",
        term_category: str = "General",
        usage_context: str = "",
        is_approved: bool = True,
        updated_by: str = "",
    ) -> Dict[str, Any]:
        clean_src = (source_term or "").strip()
        clean_tgt = (approved_translation or "").strip()
        if not clean_src or not clean_tgt:
            raise ValueError("Both source_term and approved_translation are required.")
        cat = term_category if term_category in TERM_CATEGORIES else "General"
        src_l = normalize_lang_code(source_lang)
        tgt_l = normalize_lang_code(target_lang)
        now = _utc_now_iso()
        norm_src = _norm_term(clean_src)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO book_terminology (
                    tenant_id, book_context, source_lang, target_lang,
                    source_term, source_term_norm, approved_translation,
                    transliteration, term_category, usage_context,
                    is_approved, updated_by, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tenant_id, book_context, source_lang, target_lang, source_term_norm)
                DO UPDATE SET
                    source_term = excluded.source_term,
                    approved_translation = excluded.approved_translation,
                    transliteration = excluded.transliteration,
                    term_category = excluded.term_category,
                    usage_context = excluded.usage_context,
                    is_approved = excluded.is_approved,
                    updated_by = excluded.updated_by,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (
                    str(tenant_id).strip(),
                    str(book_context or "default").strip(),
                    src_l,
                    tgt_l,
                    clean_src,
                    norm_src,
                    clean_tgt,
                    str(transliteration or "").strip(),
                    cat,
                    str(usage_context or "").strip(),
                    1 if is_approved else 0,
                    str(updated_by or "").strip(),
                    now,
                ),
            )
            row = conn.execute(
                """
                SELECT * FROM book_terminology
                WHERE tenant_id=? AND book_context=? AND source_lang=? AND target_lang=? AND source_term_norm=?
                """,
                (str(tenant_id).strip(), str(book_context or "default").strip(), src_l, tgt_l, norm_src),
            ).fetchone()
        return dict(row) if row else {}

    def approve_term(
        self,
        *,
        tenant_id: str,
        term_id: int,
        is_approved: bool = True,
        updated_by: str = "",
    ) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE book_terminology
                SET is_approved=?, updated_by=?, updated_at_utc=?
                WHERE id=? AND tenant_id=?
                """,
                (1 if is_approved else 0, str(updated_by or "").strip(), _utc_now_iso(), int(term_id), str(tenant_id).strip()),
            )
        return cur.rowcount > 0

    def delete_term(self, *, tenant_id: str, term_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM book_terminology WHERE id=? AND tenant_id=?",
                (int(term_id), str(tenant_id).strip()),
            )
        return cur.rowcount > 0

    def list_terms(
        self,
        *,
        tenant_id: str,
        book_context: str,
        source_lang: str,
        target_lang: str,
        approved_only: bool = False,
    ) -> List[Dict[str, Any]]:
        src_l = normalize_lang_code(source_lang)
        tgt_l = normalize_lang_code(target_lang)
        sql = (
            "SELECT * FROM book_terminology "
            "WHERE tenant_id=? AND book_context=? AND source_lang=? AND target_lang=?"
        )
        params: List[Any] = [str(tenant_id).strip(), str(book_context or "default").strip(), src_l, tgt_l]
        if approved_only:
            sql += " AND is_approved=1"
        sql += " ORDER BY is_approved DESC, term_category ASC, source_term ASC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def export_approved_glossary(
        self,
        *,
        tenant_id: str,
        book_context: str,
        source_lang: str,
        target_lang: str,
    ) -> Dict[str, str]:
        rows = self.list_terms(
            tenant_id=tenant_id,
            book_context=book_context,
            source_lang=source_lang,
            target_lang=target_lang,
            approved_only=True,
        )
        return {
            str(r["source_term"]): str(r["approved_translation"])
            for r in rows
            if str(r.get("source_term") or "").strip() and str(r.get("approved_translation") or "").strip()
        }

    def seed_default_terms(
        self,
        *,
        tenant_id: str,
        book_context: str,
        source_lang: str = "eng",
        target_lang: str = "hin",
        updated_by: str = "system_seed",
    ) -> int:
        """
        Seeds starter academic/biographical terms from `LanguageProfile.default_academic_terms`
        using `INSERT OR IGNORE` so existing human-edited or approved rows are never overwritten.
        """
        src_l = normalize_lang_code(source_lang)
        tgt_l = normalize_lang_code(target_lang)
        if src_l != "eng":
            return 0
        profile = get_language_profile(tgt_l)
        if not profile.default_academic_terms:
            return 0
        inserted = 0
        now = _utc_now_iso()
        with self._connect() as conn:
            for src_t, tgt_t in profile.default_academic_terms.items():
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO book_terminology (
                        tenant_id, book_context, source_lang, target_lang,
                        source_term, source_term_norm, approved_translation,
                        transliteration, term_category, usage_context,
                        is_approved, updated_by, updated_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, '', 'Academic', 'Default book-publishing glossary term', 1, ?, ?)
                    """,
                    (
                        str(tenant_id).strip(),
                        str(book_context or "default").strip(),
                        src_l,
                        tgt_l,
                        src_t,
                        _norm_term(src_t),
                        tgt_t,
                        updated_by,
                        now,
                    ),
                )
                inserted += int(cur.rowcount or 0)
        return inserted


_DEFAULT_STORE: Optional[TerminologyStore] = None


def get_terminology_store(db_path: str | Path = "storage/book_terminology.db") -> TerminologyStore:
    global _DEFAULT_STORE
    target = Path(db_path)
    if _DEFAULT_STORE is None or _DEFAULT_STORE.db_path != target:
        _DEFAULT_STORE = TerminologyStore(target)
    return _DEFAULT_STORE
