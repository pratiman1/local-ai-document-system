"""
services/edition_store.py
-------------------------
What a publisher states about one edition of a book: title, people, publisher and ISBN. Kept per customer,
book and language, so that every export of the edition carries the same details.
"""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import List


@dataclass(frozen=True)
class Edition:
    title: str = ""
    subtitle: str = ""
    author: str = ""
    translator: str = ""
    publisher: str = ""
    place: str = ""
    edition: str = ""
    year: str = ""
    isbn_print: str = ""
    isbn_ebook: str = ""
    copyright_holder: str = ""
    translation_copyright_holder: str = ""
    original_title: str = ""
    original_publisher: str = ""
    printer: str = ""
    rights: str = "All rights reserved."

    def faults(self) -> List[str]:
        """What must be put right before the details can be printed."""
        faults = []
        if not self.title:
            faults.append("The title is missing.")
        for name, isbn in (("print", self.isbn_print), ("e-book", self.isbn_ebook)):
            if isbn and not isbn_digits(isbn):
                faults.append(f"The ISBN of the {name} edition is not valid. Please check it for a wrong digit.")
        if isbn_digits(self.isbn_print) and isbn_digits(self.isbn_print) == isbn_digits(self.isbn_ebook):
            faults.append("The print and e-book editions need different ISBNs.")
        if self.year and not re.fullmatch(r"\d{4}", self.year):
            faults.append("The year must have four digits.")
        return faults


def _check_digit(first_twelve: str) -> str:
    return str(-sum(int(d) * (3 if i % 2 else 1) for i, d in enumerate(first_twelve)) % 10)


def isbn_digits(isbn: str) -> str:
    """The 13 digits of an ISBN, also of an old one with 10 digits. Empty if the check digit is wrong."""
    plain = re.sub(r"[\s\u2010-\u2015-]", "", re.sub(r"^\s*ISBN(?:-1[03])?:?", "", isbn, flags=re.IGNORECASE)).upper()
    if re.fullmatch(r"97[89]\d{10}", plain, re.ASCII):
        return plain if _check_digit(plain[:12]) == plain[12] else ""
    if re.fullmatch(r"\d{9}[\dX]", plain, re.ASCII):
        total = sum((10 - i) * (10 if d == "X" else int(d)) for i, d in enumerate(plain))
        return f"978{plain[:9]}{_check_digit('978' + plain[:9])}" if total % 11 == 0 else ""
    return ""


class EditionStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS editions (tenant_id TEXT NOT NULL, book_context TEXT NOT NULL,"
                " language TEXT NOT NULL, details TEXT NOT NULL, updated_at_utc TEXT NOT NULL,"
                " PRIMARY KEY (tenant_id, book_context, language))"
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def save(self, edition: Edition, *, tenant_id: str, book_context: str, language: str) -> None:
        if not (tenant_id and book_context and language):
            raise ValueError("An edition belongs to a customer, a book and a language.")
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT OR REPLACE INTO editions VALUES (?, ?, ?, ?, ?)",
                (
                    tenant_id,
                    book_context,
                    language,
                    json.dumps(asdict(edition), ensure_ascii=False),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

    def load(self, *, tenant_id: str, book_context: str, language: str) -> Edition:
        """
        The saved details. A new language starts with what it shares with the other languages of the book,
        never with their ISBN, title or translator.
        """
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT language, details FROM editions WHERE tenant_id = ? AND book_context = ?"
                " ORDER BY updated_at_utc DESC",
                (tenant_id, book_context),
            ).fetchall()
        known = {f.name for f in fields(Edition)}
        for saved_language, details in rows:
            if saved_language == language:
                return Edition(**{k: v for k, v in json.loads(details).items() if k in known})
        if not rows:
            return Edition()
        shared = ("publisher", "place", "year", "copyright_holder", "original_title", "original_publisher", "printer", "rights")
        details = json.loads(rows[0][1])
        return Edition(**{k: details[k] for k in shared if k in details})
