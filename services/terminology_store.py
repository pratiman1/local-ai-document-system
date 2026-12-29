"""
services/terminology_store.py
-----------------------------
Tenant-isolated, language-keyed SQLite WAL Terminology & Glossary Manager for KLINGUA AI.

One book can hold independent approved glossaries per `(source_lang, target_lang)` pair
(`eng->hin`, `eng->tel`, `eng->tam`, `eng->urd`, etc.), feeding Pass 1, Pass 2, and QA.
Editions of one work share their terms: a new edition is recognised by its text, whatever its file is called.

100% pure-Python — zero PySide6 and zero `streamlit` imports.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import logging
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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


# A sketch holds the smallest hashes of all word sequences of a book, so two books can be compared without
# keeping their text (bottom-k sketch, Broder 1997).
_SKETCH_SIZE, _SKETCH_WORDS, _MIN_SKETCH = 256, 5, 128
# Two books on one subject share next to nothing; an edition with a fifth of its text rewritten shares more than half.
_SAME_WORK = 0.25


def _sketch(text: str) -> List[int]:
    words = re.sub(r"[^\w\s]", "", (text or "").lower()).split()
    sequences = {" ".join(words[i : i + _SKETCH_WORDS]) for i in range(len(words) - _SKETCH_WORDS + 1)}
    hashes = {int.from_bytes(hashlib.blake2b(q.encode(), digest_size=7).digest(), "big") for q in sequences}
    return heapq.nsmallest(_SKETCH_SIZE, hashes) if len(hashes) >= _MIN_SKETCH else []


def _likeness(a: List[int], b: List[int]) -> float:
    if not a or not b:
        return 0.0
    union = heapq.nsmallest(min(len(a), len(b)), set(a) | set(b))
    both = set(a) & set(b)
    return sum(h in both for h in union) / len(union)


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
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS book_works (
                    tenant_id TEXT NOT NULL,
                    book_context TEXT NOT NULL,
                    work_id TEXT NOT NULL,
                    chosen_by_person INTEGER NOT NULL DEFAULT 0,
                    sketch TEXT NOT NULL DEFAULT '[]',
                    updated_at_utc TEXT NOT NULL,
                    PRIMARY KEY (tenant_id, book_context)
                )
                """
            )

    # ---- Editions of one work ----

    def _save_work(
        self, conn: sqlite3.Connection, tenant: str, book: str, work_id: str, sketch: str, by_person: bool
    ) -> None:
        conn.execute(
            "INSERT OR REPLACE INTO book_works VALUES (?, ?, ?, ?, ?, ?)",
            (tenant, book, work_id, int(by_person), sketch, _utc_now_iso()),
        )

    def remember_book(self, *, tenant_id: str, book_context: str, source_text: str) -> List[str]:
        """
        Notes what the book says and joins it to an earlier edition with mostly the same text. Returns the
        other editions. A choice a person made with `link_edition` or `unlink_edition` stays.
        """
        tenant, book = str(tenant_id).strip(), str(book_context or "default").strip()
        sketch = _sketch(source_text)
        if sketch:
            with self._connect() as conn:
                rows = conn.execute("SELECT * FROM book_works WHERE tenant_id=?", (tenant,)).fetchall()
                own = next((r for r in rows if r["book_context"] == book), None)
                work_id = own["work_id"] if own else uuid.uuid4().hex
                if not (own and own["chosen_by_person"]):
                    others = [
                        (_likeness(sketch, json.loads(r["sketch"])), r["updated_at_utc"], r["work_id"])
                        for r in rows
                        if r["book_context"] != book
                    ]
                    best = max(others, default=(0.0, "", ""))
                    work_id = best[2] if best[0] >= _SAME_WORK else work_id
                self._save_work(conn, tenant, book, work_id, json.dumps(sketch), bool(own and own["chosen_by_person"]))
        return self.other_editions(tenant_id=tenant, book_context=book)

    def link_edition(self, *, tenant_id: str, book_context: str, earlier_book: str) -> None:
        """A person says that both are editions of one work."""
        tenant, book, earlier = str(tenant_id).strip(), str(book_context).strip(), str(earlier_book).strip()
        with self._connect() as conn:
            rows = {
                r["book_context"]: r
                for r in conn.execute("SELECT * FROM book_works WHERE tenant_id=?", (tenant,)).fetchall()
            }
            work_id = rows[earlier]["work_id"] if earlier in rows else uuid.uuid4().hex
            for name in (earlier, book):
                self._save_work(conn, tenant, name, work_id, rows[name]["sketch"] if name in rows else "[]", True)

    def unlink_edition(self, *, tenant_id: str, book_context: str) -> None:
        """A person says that this book shares no terms with the others."""
        tenant, book = str(tenant_id).strip(), str(book_context).strip()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT sketch FROM book_works WHERE tenant_id=? AND book_context=?", (tenant, book)
            ).fetchone()
            self._save_work(conn, tenant, book, uuid.uuid4().hex, row["sketch"] if row else "[]", True)

    def other_editions(self, *, tenant_id: str, book_context: str) -> List[str]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT other.book_context FROM book_works AS own JOIN book_works AS other
                ON other.tenant_id = own.tenant_id AND other.work_id = own.work_id
                WHERE own.tenant_id=? AND own.book_context=? AND other.book_context != own.book_context
                ORDER BY other.book_context
                """,
                (str(tenant_id).strip(), str(book_context or "default").strip()),
            ).fetchall()
        return [str(r["book_context"]) for r in rows]

    def books_with_terms(self, *, tenant_id: str) -> List[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT book_context FROM book_terminology WHERE tenant_id=? ORDER BY book_context",
                (str(tenant_id).strip(),),
            ).fetchall()
        return [str(r["book_context"]) for r in rows]

    def inherited_terms(
        self, *, tenant_id: str, book_context: str, source_lang: str, target_lang: str
    ) -> List[Dict[str, Any]]:
        """Approved terms of the other editions that this book has not decided itself, the newest of each."""
        languages = {"source_lang": source_lang, "target_lang": target_lang}
        own = self.list_terms(tenant_id=tenant_id, book_context=book_context, **languages)
        decided = {str(r["source_term_norm"]) for r in own}
        newest: Dict[str, Dict[str, Any]] = {}
        for edition in self.other_editions(tenant_id=tenant_id, book_context=book_context):
            for row in self.list_terms(tenant_id=tenant_id, book_context=edition, **languages):
                key = str(row["source_term_norm"])
                if key not in decided and row["updated_at_utc"] > newest.get(key, {}).get("updated_at_utc", ""):
                    newest[key] = row
        return sorted((r for r in newest.values() if r["is_approved"]), key=lambda r: str(r["source_term"]).lower())

    def glossary_rows(
        self, *, tenant_id: str, book_context: str, source_lang: str, target_lang: str
    ) -> List[Dict[str, str]]:
        """The approved terms in use for a book, in the form the Editorial Studio edits them."""
        place = {
            "tenant_id": tenant_id,
            "book_context": book_context,
            "source_lang": source_lang,
            "target_lang": target_lang,
        }
        rows = self.list_terms(**place, approved_only=True) + self.inherited_terms(**place)
        return [
            {
                "source_term": str(r["source_term"]),
                "target_term": str(r["approved_translation"]),
                "notes": str(r["usage_context"]),
            }
            for r in rows
        ]

    def save_glossary(
        self,
        *,
        tenant_id: str,
        book_context: str,
        source_lang: str,
        target_lang: str,
        rows: Sequence[Dict[str, str]],
        updated_by: str = "",
    ) -> None:
        """Makes `rows` the whole glossary of a book. A term that is left out is no longer used in it."""
        place = {
            "tenant_id": tenant_id,
            "book_context": book_context,
            "source_lang": source_lang,
            "target_lang": target_lang,
        }
        before = {_norm_term(r["source_term"]): r for r in self.glossary_rows(**place)}
        own = {str(r["source_term_norm"]): r for r in self.list_terms(**place)}
        after = {_norm_term(r["source_term"]): r for r in rows}
        dropped = [r for key, r in before.items() if key not in after]
        for row in [*after.values(), *dropped]:
            key = _norm_term(row["source_term"])
            # A dropped term stays on file, so that it does not come back from another edition.
            keep = key in after
            if keep and before.get(key) == row:
                continue
            self.upsert_term(
                **place,
                source_term=row["source_term"],
                approved_translation=row["target_term"],
                transliteration=str(own[key]["transliteration"]) if key in own else "",
                term_category=str(own[key]["term_category"]) if key in own else "General",
                usage_context=row.get("notes", ""),
                is_approved=keep,
                updated_by=updated_by,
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
        """The terms of this book, and those of its other editions that it has not decided itself."""
        place = {
            "tenant_id": tenant_id,
            "book_context": book_context,
            "source_lang": source_lang,
            "target_lang": target_lang,
        }
        rows = self.list_terms(**place, approved_only=True) + self.inherited_terms(**place)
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
        pack: str = "academic",
    ) -> int:
        """
        Seeds starter terms from `LanguageProfile` (`pack`: `"academic"`, `"stem"`, or `"all"`)
        using `INSERT OR IGNORE` so existing human-edited or approved rows are never overwritten.
        """
        src_l = normalize_lang_code(source_lang)
        tgt_l = normalize_lang_code(target_lang)
        if src_l != "eng":
            return 0
        profile = get_language_profile(tgt_l)
        norm_pack = str(pack or "academic").strip().lower()
        batches: List[Tuple[Dict[str, str], str, str]] = []
        if norm_pack in ("academic", "all") and profile.default_academic_terms:
            batches.append((profile.default_academic_terms, "Academic", "Default book-publishing glossary term"))
        if norm_pack in ("stem", "all") and profile.default_stem_terms:
            batches.append((profile.default_stem_terms, "Technical", "STEM/Science domain glossary term"))
        if not batches:
            return 0
        inserted = 0
        now = _utc_now_iso()
        with self._connect() as conn:
            for terms_map, category, ctx_note in batches:
                for src_t, tgt_t in terms_map.items():
                    cur = conn.execute(
                        """
                        INSERT OR IGNORE INTO book_terminology (
                            tenant_id, book_context, source_lang, target_lang,
                            source_term, source_term_norm, approved_translation,
                            transliteration, term_category, usage_context,
                            is_approved, updated_by, updated_at_utc
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, '', ?, ?, 1, ?, ?)
                        """,
                        (
                            str(tenant_id).strip(),
                            str(book_context or "default").strip(),
                            src_l,
                            tgt_l,
                            src_t,
                            _norm_term(src_t),
                            tgt_t,
                            category,
                            ctx_note,
                            updated_by,
                            now,
                        ),
                    )
                    inserted += int(cur.rowcount or 0)
        return inserted

    def import_tenant_language_terms(
        self,
        *,
        tenant_id: str,
        book_context: str,
        source_lang: str,
        target_lang: str,
        updated_by: str = "tenant_import",
    ) -> int:
        """
        Copies approved terms from other books belonging to the SAME tenant and
        `(source_lang, target_lang)` pair using `INSERT OR IGNORE`, never overwriting
        current-book locks and never crossing tenants or languages.
        """
        tid = str(tenant_id).strip()
        bctx = str(book_context or "default").strip()
        src_l = normalize_lang_code(source_lang)
        tgt_l = normalize_lang_code(target_lang)
        now = _utc_now_iso()
        inserted = 0
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT source_term, source_term_norm, approved_translation,
                       transliteration, term_category, usage_context
                FROM book_terminology
                WHERE tenant_id=? AND book_context!=? AND source_lang=? AND target_lang=? AND is_approved=1
                ORDER BY updated_at_utc DESC
                """,
                (tid, bctx, src_l, tgt_l),
            ).fetchall()
            for r in rows:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO book_terminology (
                        tenant_id, book_context, source_lang, target_lang,
                        source_term, source_term_norm, approved_translation,
                        transliteration, term_category, usage_context,
                        is_approved, updated_by, updated_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                    """,
                    (
                        tid,
                        bctx,
                        src_l,
                        tgt_l,
                        str(r["source_term"]),
                        str(r["source_term_norm"]),
                        str(r["approved_translation"]),
                        str(r["transliteration"] or ""),
                        str(r["term_category"] or "General"),
                        str(r["usage_context"] or "Imported from tenant library"),
                        updated_by,
                        now,
                    ),
                )
                inserted += int(cur.rowcount or 0)
        return inserted

    def learn_approved_suggestion(
        self,
        *,
        tenant_id: str,
        book_context: str,
        source_lang: str,
        target_lang: str,
        original_phrase: str,
        suggested_phrase: str,
        updated_by: str = "",
    ) -> bool:
        """
        Records a short editor-accepted suggestion as a reusable book/language glossary term
        using `INSERT OR IGNORE` so manually locked terms are never overwritten.
        When `source_lang` is English, skips target-to-target phrasing tweaks lacking ASCII Latin.
        """
        orig = " ".join(str(original_phrase or "").strip().split())
        sugg = " ".join(str(suggested_phrase or "").strip().split())
        if not orig or not sugg or orig.lower() == sugg.lower():
            return False
        if not (2 <= len(orig) <= 80 and 2 <= len(sugg) <= 80):
            return False
        if len(orig.split()) > 6 or len(sugg.split()) > 6:
            return False
        src_l = normalize_lang_code(source_lang)
        tgt_l = normalize_lang_code(target_lang)
        if src_l == "eng" and not re.search(r"[A-Za-z]", orig):
            return False
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO book_terminology (
                    tenant_id, book_context, source_lang, target_lang,
                    source_term, source_term_norm, approved_translation,
                    transliteration, term_category, usage_context,
                    is_approved, updated_by, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, '', 'General', 'Learned from Studio accepted suggestion', 1, ?, ?)
                """,
                (
                    str(tenant_id).strip(),
                    str(book_context or "default").strip(),
                    src_l,
                    tgt_l,
                    orig,
                    _norm_term(orig),
                    sugg,
                    str(updated_by or "studio_accept").strip(),
                    _utc_now_iso(),
                ),
            )
        return int(cur.rowcount or 0) > 0


_DEFAULT_STORE: Optional[TerminologyStore] = None


def get_terminology_store(db_path: str | Path = "storage/book_terminology.db") -> TerminologyStore:
    global _DEFAULT_STORE
    target = Path(db_path)
    if _DEFAULT_STORE is None or _DEFAULT_STORE.db_path != target:
        _DEFAULT_STORE = TerminologyStore(target)
    return _DEFAULT_STORE
