"""
Keeps every approval and correction of the page editor on disk the moment it is made.

The editor works on a copy of the book in the browser session, so a reload, a sign-out or a restart of the app used to
lose the work of an editor. A page is stored under the text it had when the book was loaded. When the same text is
loaded again, the editor's version replaces it. A page that was translated anew since then has another text, so an old
approval never lands on it.

One book can be opened as a job, as a saved text or as a file, each with a name of its own. So a page is also found
under another name of the same language, when its text is long enough to tell it from the page of another book.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional
import uuid

from services.book_quality_state import PAGE_STATE_KEYS
from services.tenant_context import validate_identifier

# What a person can change on a page, and what an AI step of the editor records there.
SAVED_KEYS = tuple(dict.fromkeys((
    "translated_text", "approved", "review_approved", "edited", "ai_enhanced", "is_human_locked",
    "alignment", "font_family", "font_size", "line_spacing", "paragraph_spacing", "first_line_indent_em", "margin_preset",
    "show_header", "header_text", "show_footer", "footer_text", "show_page_numbers", *PAGE_STATE_KEYS,
)))
# Pages with less text, such as blank ones, are alike in many books and are only looked up under their own name.
_TELLING_LENGTH = 80
_SESSION, _LOADED, _STORED = "_page_store_session", "_page_store_loaded", "_page_store_stored"
_TABLE = """
CREATE TABLE IF NOT EXISTS studio_pages (
    tenant_id TEXT NOT NULL, doc_key TEXT NOT NULL, page_number INTEGER NOT NULL, loaded_hash TEXT NOT NULL,
    page_json TEXT NOT NULL, updated_at TEXT NOT NULL,
    PRIMARY KEY (tenant_id, doc_key, page_number, loaded_hash)
)
"""


def _hash(*parts: Any) -> str:
    return hashlib.sha256("\0".join(str(p or "") for p in parts).encode("utf-8")).hexdigest()


def _saved_part(page: Dict[str, Any]) -> str:
    return json.dumps({k: page[k] for k in SAVED_KEYS if k in page}, ensure_ascii=False, sort_keys=True, default=str)


def forget_loaded_state(bundle: Dict[str, Any]) -> None:
    """For a bundle that leaves the session, or whose pages were replaced: the next `restore_pages` starts afresh."""
    for key in (_SESSION, _LOADED, _STORED):
        bundle.pop(key, None)


class StudioPageStore:
    def __init__(self, db_path: Any, *, tenant_id: str, doc_key: str, session: Dict[str, Any]) -> None:
        self._db = Path(db_path)
        self._place = (validate_identifier(tenant_id, "tenant_id"), str(doc_key)[:160])
        # The name ends with the language: an untranslated page is the same in the Hindi and the Tamil book.
        self._language = "_" + self._place[1].rsplit("_", 1)[-1]
        self._session_id = session.setdefault(_SESSION, uuid.uuid4().hex)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db), timeout=15.0)
        conn.execute(_TABLE)
        return conn

    def restore_pages(self, bundle: Dict[str, Any]) -> int:
        """Puts the saved versions into a bundle that was just loaded, once per session, and returns how many."""
        if bundle.get(_SESSION) == self._session_id:
            return 0
        pages = bundle.get("pages") or []
        loaded = {int(p["page_number"]): _hash(p.get("original_text"), p.get("translated_text")) for p in pages}
        with closing(self._connect()) as conn, conn:
            rows = conn.execute(
                "SELECT page_number, loaded_hash, doc_key, page_json FROM studio_pages "
                "WHERE tenant_id = ? AND substr(doc_key, -length(?)) = ? ORDER BY updated_at",
                (self._place[0], self._language, self._language),
            ).fetchall()
        here: Dict[Any, str] = {}
        anywhere: Dict[Any, str] = {}
        for number, loaded_hash, doc_key, page_json in rows:
            anywhere[number, loaded_hash] = page_json
            if doc_key == self._place[1]:
                here[number, loaded_hash] = page_json
        restored = 0
        for page in pages:
            number = int(page["page_number"])
            text_length = len(f"{page.get('original_text') or ''}{page.get('translated_text') or ''}".strip())
            page_json: Optional[str] = (anywhere if text_length >= _TELLING_LENGTH else here).get((number, loaded[number]))
            if page_json is None or page_json == _saved_part(page):
                continue
            for key in SAVED_KEYS:
                page.pop(key, None)
            page.update(json.loads(page_json))
            export = (bundle.get("export_pages_dict") or {}).get(str(number))
            if isinstance(export, dict):
                export.update({k: page[k] for k in ("translated_text", "alignment", "font_size", "line_spacing") if k in page})
            restored += 1
        bundle[_LOADED] = loaded
        bundle[_STORED] = {int(p["page_number"]): _hash(_saved_part(p)) for p in pages}
        bundle[_SESSION] = self._session_id
        return restored

    def save_changed_pages(self, bundle: Dict[str, Any]) -> int:
        """Stores the pages that differ from what is on disk, and returns how many."""
        if bundle.get(_SESSION) != self._session_id:
            return 0
        now, rows, stored = datetime.now(timezone.utc).isoformat(), [], {}
        for page in bundle["pages"]:
            number, part = int(page["page_number"]), _saved_part(page)
            if number in bundle[_LOADED] and _hash(part) != bundle[_STORED].get(number):
                rows.append((*self._place, number, bundle[_LOADED][number], part, now))
                stored[number] = _hash(part)
        if rows:
            with closing(self._connect()) as conn, conn:
                conn.executemany("INSERT OR REPLACE INTO studio_pages VALUES (?, ?, ?, ?, ?, ?)", rows)
            bundle[_STORED].update(stored)
        return len(rows)
