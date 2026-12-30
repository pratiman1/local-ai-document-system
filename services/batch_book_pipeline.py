"""
services/batch_book_pipeline.py
-------------------------------
Translates many books into many languages in one run, for example 100 books into 10 languages.

The work is split so that a rented GPU server is never idle:

1. `prepare_sources`   reads every book before any server is rented.
2. `translate_all`     keeps many book and language pairs in flight, on the hosted model or cloud AI.
3. `finish_in_cloud`   after the server is gone: remaining and rejected pages go to cloud AI, each
                       book within its share of the cost limit.
4. `write_books`       makes the PDFs. A book goes to `ready` only when every page passed every check.
                       Any other book goes to `needs_review`, and the report names its open pages.

Everything is saved after each step and each group of pages. Running the same batch again continues
where it stopped and never pays twice for a finished page.

100% pure-Python: zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import contextvars
import csv
try:
    import fcntl
except ImportError:  # Windows has no POSIX `fcntl` module
    fcntl = None  # type: ignore[assignment]
import hashlib
import io
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Collection, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from config.languages import SUPPORTED_LANGUAGES
from services.book_cost_budget import BookBudget, limit_inr_for_pages
from services.book_quality_state import (
    OK,
    PDF_REASONS,
    TABLE_MISMATCH,
    mark_local_draft,
    mark_ocr_problems,
    page_state,
    summarize_book_quality,
)
from services.budget_book_translator import CloudTranslationUnavailable, translate_book_within_budget
from services.hosted_translation_model import PARALLEL_REQUESTS, REQUESTS_AT_A_TIME
from services.page_defect_map import blocking_pages, build_defect_map, defect_map_csv
from services.publishing_pipeline import (
    clean_ocr_and_deduplicate_pages,
    extract_book_bible_entities,
    format_book_bible_prompt_block,
)
from services.storage_manager import atomic_write_bytes, sanitize_stem

BOOK_TYPES = (".pdf",)
REQUESTS_PER_BOOK = 16
# Some requests wait for the last page of a group, so more books are open than the server needs.
_PARALLEL_BOOKS = PARALLEL_REQUESTS // REQUESTS_PER_BOOK * 3 // 2
# Twice what the server works on at a time, so that it has work while a group waits for its last page.
_SERVER_REQUESTS_FOR_FEW_BOOKS = 2 * REQUESTS_AT_A_TIME
_CLOUD_PARALLEL_BOOKS = 4
_ROUNDS = 2
# What the low-cost cloud model costs for translating and proofreading (estimate, December 2026).
CLOUD_INR_PER_1000_WORDS = 0.33
# The first pages of every book arrive late, so the speed is only judged after this time.
_SPEED_CHECK_AFTER_MINUTES = 40
_BATCH_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,60}$")

_NUMBER_FAULTS = ("kept_with_wrong_number", "number_mismatch", "page_safety_or_number_mismatch")

SayFn = Callable[[str], None]
Pair = Tuple["Book", str]


@dataclass(frozen=True)
class Book:
    book_id: str
    filename: str


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(path, json.dumps(data, ensure_ascii=False).encode("utf-8"))


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


class BookBatch:
    """The files of one batch: sources, page texts, translations and finished books."""

    def __init__(self, root: Path, source_lang: str, languages: Sequence[str], books: Sequence[Book]) -> None:
        self.root = root
        self.source_lang = source_lang
        self.languages = list(languages)
        self.books = list(books)
        self._cost_lock = threading.Lock()
        self.domain_profile = "general"
        self.server = "H100"  # the GPU server this batch is rented on
        # Approved terms for a book and language; the translate screen sets it from the terminology store.
        self.glossary: Callable[[Book, str], Dict[str, str]] = lambda _book, _lang: {}

    @classmethod
    def open(
        cls, batches_root: Path, name: str, *, files: Iterable[Tuple[str, bytes]], source_lang: str, languages: Sequence[str]
    ) -> "BookBatch":
        """
        Creates the batch, or continues it. New `files` (name and content) and languages are added to it.
        """
        if not _BATCH_NAME_RE.match(name):
            raise ValueError("The batch name may only contain letters, digits, '-' and '_'.")
        unknown = [lang for lang in (source_lang, *languages) if lang not in SUPPORTED_LANGUAGES]
        if unknown:
            raise ValueError(f"Unknown language code: {', '.join(unknown)}")
        root = Path(batches_root) / name
        saved = _read_json(root / "batch.json") or {"source_lang": source_lang, "languages": [], "books": []}
        if saved["source_lang"] != source_lang:
            raise ValueError(f"Batch {name} translates from {saved['source_lang']}, not from {source_lang}.")
        books = {b["book_id"]: Book(**b) for b in saved["books"]}
        for filename, content in files:
            if Path(filename).suffix.lower() not in BOOK_TYPES:
                raise ValueError(f"{filename}: only PDF books can be translated in a batch.")
            book_id = hashlib.sha256(content).hexdigest()[:16]
            if book_id not in books:
                target = root / "books" / book_id / "source.pdf"
                target.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_bytes(target, content)
                books[book_id] = Book(book_id, filename)
        merged = list(dict.fromkeys([*saved["languages"], *(lang for lang in languages if lang != source_lang)]))
        if not books or not merged:
            raise ValueError("A batch needs at least one book and one target language.")
        batch = cls(root, source_lang, merged, list(books.values()))
        _write_json(
            root / "batch.json",
            {"source_lang": source_lang, "languages": merged, "books": [vars(b) for b in batch.books]},
        )
        return batch

    @classmethod
    def for_books(
        cls, batches_root: Path, files: Sequence[Tuple[str, bytes]], *, source_lang: str, languages: Sequence[str]
    ) -> "BookBatch":
        """
        The batch of exactly these books: choosing the same books again continues it. Languages from an
        earlier run stay saved, but only the ones asked for now are worked on.
        """
        content = "".join(sorted(hashlib.sha256(data).hexdigest() for _name, data in files))
        name = f"books_{hashlib.sha256((source_lang + content).encode()).hexdigest()[:16]}"
        batch = cls.open(batches_root, name, files=files, source_lang=source_lang, languages=languages)
        batch.languages = [lang for lang in batch.languages if lang in languages]
        return batch

    def remember_job(self, job_id: str) -> None:
        _write_json(self.root / "job.json", {"job_id": job_id, "languages": self.languages, "server": self.server})

    @classmethod
    def of_job(cls, batches_root: Path, job_id: str) -> Optional["BookBatch"]:
        """The batch that `job_id` worked on last, with the languages of that job."""
        for path in Path(batches_root).glob("*/job.json"):
            job, saved = _read_json(path), _read_json(path.parent / "batch.json")
            if saved and job["job_id"] == job_id:
                batch = cls(path.parent, saved["source_lang"], job["languages"], [Book(**b) for b in saved["books"]])
                batch.server = job.get("server", "H100")
                return batch
        return None

    @contextmanager
    def only_run(self) -> Iterator[None]:
        """Refuses a second run of the same batch while one is going on, also from another process."""
        with open(self.root / "run.lock", "w") as lock:
            if fcntl is not None:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise RuntimeError("This batch is already running.") from None
            yield

    def source_path(self, book: Book) -> Path:
        return self.root / "books" / book.book_id / "source.pdf"

    def _text_path(self, book: Book, lang: str) -> Path:
        return self.root / "books" / book.book_id / f"{lang}.json"

    def source(self, book: Book) -> Optional[Dict[str, Any]]:
        return _read_json(self.root / "books" / book.book_id / "source.json")

    def save_source(self, book: Book, source: Dict[str, Any]) -> None:
        _write_json(self.root / "books" / book.book_id / "source.json", source)

    def save_ocr(self, source_path: Path, result: Dict[str, Any]) -> None:
        """Keeps the full reading result, so that the book is not read a second time when it is printed."""
        _write_json(source_path.parent / "ocr.json", result)

    def ocr(self, book: Book) -> Optional[Dict[str, Any]]:
        return _read_json(self.root / "books" / book.book_id / "ocr.json")

    def pairs(self) -> List[Pair]:
        """Every readable book in every language, the longest books first so that no long book runs last alone."""
        sizes = {b.book_id: len((self.source(b) or {}).get("pages") or []) for b in self.books}
        readable = sorted((b for b in self.books if sizes[b.book_id]), key=lambda b: -sizes[b.book_id])
        return [(book, lang) for book in readable for lang in self.languages]

    def translation(self, book: Book, lang: str) -> Dict[str, Any]:
        """`{"pages": [...], "cost_inr": x}`: saved progress, or the untranslated pages."""
        saved = _read_json(self._text_path(book, lang))
        return saved or {"pages": (self.source(book) or {}).get("pages") or [], "cost_inr": 0.0}

    def save_translation(self, book: Book, lang: str, pages: List[Dict[str, Any]], cost_inr: float) -> None:
        path = self._text_path(book, lang)
        server_inr = float((_read_json(path) or {}).get("server_inr") or 0.0)
        _write_json(path, {"pages": pages, "cost_inr": round(cost_inr, 4), "server_inr": server_inr})

    def guide_path(self, book: Book, lang: str) -> Path:
        """Where the style guide of a book in one language is kept (see `book_style_guide`)."""
        return self.root / "books" / book.book_id / f"{lang}_style_guide.json"

    def add_cost(self, book: Book, lang: str, inr: float) -> None:
        with self._cost_lock:
            saved = self.translation(book, lang)
            self.save_translation(book, lang, saved["pages"], saved["cost_inr"] + inr)
            path = self._text_path(book, lang)
            data = _read_json(path)
            data["server_inr"] = round(data["server_inr"] + inr, 4)
            _write_json(path, data)


# ---- page and book state ----


def _is_done(page: Dict[str, Any]) -> bool:
    """True when the page needs no more work: it has no text, or its translation passed every check."""
    if not str(page.get("original_text") or "").strip():
        return True
    return (
        bool(str(page.get("translated_text") or "").strip())
        and bool(page.get("literary_polished"))
        and page.get("proofread_status") == "proofread"
        and page_state(page) == OK
    )


def open_pages(pages: Sequence[Dict[str, Any]]) -> List[int]:
    return [int(p["page_number"]) for p in pages if not _is_done(p)]


# ---- 1. sources ----


def prepare_sources(batch: BookBatch, read_pages: Callable[[Path], List[Dict[str, Any]]], say: SayFn = print) -> None:
    """Reads the text of every book once. A book that cannot be read is reported, not dropped."""
    for number, book in enumerate(batch.books, start=1):
        saved = batch.source(book)
        if saved and saved["pages"]:
            continue
        try:
            pages = clean_ocr_and_deduplicate_pages(read_pages(batch.source_path(book)))["pages"]
            texts = [str(p.get("cleaned_text") or p.get("text") or "").strip() for p in pages]
            if not any(texts):
                raise ValueError("no text was found in it")
            source = {
                "pages": [
                    {"page_number": int(p.get("page_number") or i), "original_text": text, "translated_text": ""}
                    for i, (p, text) in enumerate(zip(pages, texts), start=1)
                ],
                "book_bible": format_book_bible_prompt_block(
                    extract_book_bible_entities(pages, min_freq=2, max_terms=40)
                ),
                "error": "",
            }
            say(f"Read book {number} of {len(batch.books)}: {book.filename}, {len(texts)} pages.")
        except Exception as exc:
            source = {"pages": [], "book_bible": "", "error": f"{type(exc).__name__}: {exc}"[:300]}
            say(f"Could not read {book.filename}: {source['error']}")
        batch.save_source(book, source)


@dataclass(frozen=True)
class WorkLeft:
    pages: int
    words: int


def work_left(batch: BookBatch) -> WorkLeft:
    left = [p for book, lang in batch.pairs() for p in batch.translation(book, lang)["pages"] if not _is_done(p)]
    return WorkLeft(len(left), sum(len(p["original_text"].split()) for p in left))


# ---- 2. translation ----


def _translate_pair(
    batch: BookBatch,
    pair: Pair,
    *,
    budget: BookBudget,
    transport_fn: Optional[Callable[[Dict[str, Any]], str]],
    stronger_model: str = "",
    spend_to_limit: bool = False,
    on_pages: Callable[[List[Dict[str, Any]]], None] = lambda _pages: None,
    check_cancelled: Optional[Callable[[], None]] = None,
    parallel_groups: int = 1,
    only_pages: Optional[Collection[int]] = None,
) -> None:
    book, lang = pair
    saved = batch.translation(book, lang)
    pages, cost_before = [dict(p) for p in saved["pages"]], float(saved["cost_inr"])
    index = {p["page_number"]: i for i, p in enumerate(pages)}
    finished = {p["page_number"] for p in pages if _is_done(p)}
    drafts = {n: pages[i] for n, i in index.items() if n not in finished and pages[i].get("translated_text")}

    def keep(new_pages: Sequence[Dict[str, Any]]) -> None:
        for page in new_pages:
            number = page["page_number"]
            # A failed new attempt must not erase text that a reviewer can still use.
            old = drafts.get(number)
            pages[index[number]] = old if old and not str(page.get("translated_text") or "").strip() else page
        batch.save_translation(book, lang, pages, cost_before + budget.spent_inr)

    def pages_done(new_pages: List[Dict[str, Any]], _done: int) -> None:
        keep(new_pages)
        on_pages(new_pages)

    # Rejected pages start again from the source, so that a bad draft is not copied.
    fresh = [
        p if p["page_number"] in finished
        else {"page_number": p["page_number"], "original_text": p["original_text"], "translated_text": ""}
        for p in pages
    ]
    try:
        result = translate_book_within_budget(
            fresh,
            source_lang=batch.source_lang,
            target_lang=lang,
            budget=budget,
            stronger_model=stronger_model,
            spend_to_limit=spend_to_limit,
            book_bible_block=str((batch.source(book) or {}).get("book_bible") or ""),
            finished_pages=finished,
            on_pages_done=pages_done,
            domain_profile=batch.domain_profile,
            glossary=batch.glossary(book, lang) or None,
            check_cancelled=check_cancelled,
            max_workers=REQUESTS_PER_BOOK,
            parallel_groups=parallel_groups,
            only_pages=only_pages,
            guide_path=batch.guide_path(book, lang),
            transport_fn=transport_fn,
        )
    except CloudTranslationUnavailable:
        batch.save_translation(book, lang, pages, cost_before + budget.spent_inr)
        raise
    keep(result["pages"])


def _run_pairs(pairs: Sequence[Pair], work: Callable[[Pair], None], parallel: int, say: SayFn) -> None:
    """One failing book must not stop the others: it is reported and stays open."""

    def guarded(pair: Pair) -> None:
        try:
            work(pair)
        except Exception as exc:
            say(f"{pair[0].filename} ({pair[1]}) stopped: {type(exc).__name__}: {str(exc)[:200]}")

    with ThreadPoolExecutor(max_workers=max(1, parallel), thread_name_prefix="batch-book") as pool:
        for future in [pool.submit(contextvars.copy_context().run, guarded, pair) for pair in pairs]:
            future.result()


def _open_pairs(batch: BookBatch) -> List[Pair]:
    return [pair for pair in batch.pairs() if open_pages(batch.translation(*pair)["pages"])]


def _worth_another_try(pages: Sequence[Dict[str, Any]]) -> List[int]:
    """
    Open pages without those that failed the number check. They had two attempts in the first round, and where the
    equations of a page are read as loose digits, the next attempt reads the same digits.
    """
    failed = {p["page_number"] for p in pages if p.get("translated_text") and p.get("manual_review_reason") in _NUMBER_FAULTS}
    return [n for n in open_pages(pages) if n not in failed]


def translate_all(
    batch: BookBatch, model: Any, say: SayFn = print, on_total: Callable[[int], None] = lambda _pages: None,
    cheaper_only: bool = True,
) -> None:
    """
    Translates and proofreads every open page on `model` (a `HostedModel`). A second round gives rejected
    pages another try. The cost of the server is shared among the books by the pages it worked on.
    With `cheaper_only`, the server is given up when it turns out to cost more for each page than cloud AI.
    """
    worked: Dict[Pair, int] = {}
    lock, started, inr_before = threading.Lock(), time.monotonic(), model.spent_inr
    words = [0]
    groups_per_book = 1
    again: Dict[Pair, List[int]] = {}
    done: set = set()  # a page tried again in the second round is still one page

    def work(pair: Pair) -> None:
        if model.stop_reason:
            return

        def on_pages(new_pages: List[Dict[str, Any]]) -> None:
            with lock:
                worked[pair] = worked.get(pair, 0) + len(new_pages)
                words[0] += sum(len(p["original_text"].split()) for p in new_pages)
                done.update((pair, page["page_number"]) for page in new_pages)
                total = len(done)
            minutes = max(1e-6, (time.monotonic() - started) / 60)
            price = (model.spent_inr - inr_before) * 1000 / max(1, words[0])
            if cheaper_only and minutes >= _SPEED_CHECK_AFTER_MINUTES and price > CLOUD_INR_PER_1000_WORDS:
                model.stop(f"at Rs {price:.2f} per 1000 words the server costs more than cloud AI")
            on_total(total)
            say(f"{total} pages done, {total / minutes:.0f} a minute, server cost Rs {model.spent_inr:.0f}.")

        # The server is paid by the hour, so its requests need no budget of their own.
        _translate_pair(
            batch, pair, budget=BookBudget(0.0), transport_fn=model.ask, on_pages=on_pages,
            parallel_groups=groups_per_book, only_pages=again.get(pair),
        )

    try:
        for round_number in range(_ROUNDS):
            pairs = _open_pairs(batch)
            if round_number:
                again = {pair: _worth_another_try(batch.translation(*pair)["pages"]) for pair in pairs}
                pairs = [pair for pair in pairs if again[pair]]
            if pairs and not model.stop_reason:
                # A few books alone do not fill the server, so each of them gets more requests.
                groups_per_book = max(1, _SERVER_REQUESTS_FOR_FEW_BOOKS // REQUESTS_PER_BOOK // len(pairs))
                _run_pairs(pairs, work, _PARALLEL_BOOKS, say)
    finally:
        total = sum(worked.values())
        for pair, count in worked.items():
            batch.add_cost(*pair, model.spent_inr * count / total)
    if model.stop_reason:
        say(f"The server stopped early: {model.stop_reason}. Finished pages are saved.")


# ---- 3. cloud AI ----


def finish_in_cloud(
    batch: BookBatch,
    *,
    stronger_model: str,
    spend_to_limit: bool = False,
    say: SayFn = print,
    check_cancelled: Optional[Callable[[], None]] = None,
    transport_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
    server_is_extra: bool = False,
) -> None:
    """Low-cost cloud AI translates pages that are still open, then the stronger model redoes rejected ones."""

    def work(pair: Pair) -> None:
        saved = batch.translation(*pair)
        spent = float(saved["cost_inr"]) - (float(saved.get("server_inr") or 0.0) if server_is_extra else 0.0)
        left_inr = limit_inr_for_pages(len(saved["pages"])) - spent
        if left_inr <= 0:
            say(f"{pair[0].filename} ({pair[1]}) has used its cost limit. Its open pages need a person.")
            return
        _translate_pair(
            batch,
            pair,
            budget=BookBudget.for_inr(left_inr),
            transport_fn=transport_fn,
            stronger_model=stronger_model,
            spend_to_limit=spend_to_limit,
            check_cancelled=check_cancelled,
        )

    _run_pairs(batch.pairs() if spend_to_limit else _open_pairs(batch), work, _CLOUD_PARALLEL_BOOKS, say)


# ---- 4. finished books ----


def incomplete_pdf_pages(pdf: Dict[str, Any], pages: Sequence[Dict[str, Any]] = ()) -> List[int]:
    """
    Pages whose text is missing, cut or too small in the finished PDF, from what the PDF export returned
    and from the pages it marked.
    """
    found = {int(p["page_number"]) for p in pages if p.get("pdf_problem")}
    for key in ("truncated_pages", "missing_text_pages", "very_small_type_pages"):
        found.update(int(number) for number in pdf.get(key) or ())
    return sorted(found)


def report_row(
    batch: BookBatch, book: Book, lang: str, *, printed: bool, problem: str, pdf_pages: Sequence[int] = (),
    pdf: Optional[Dict[str, Any]] = None, defects: Optional[List[Dict[str, Any]]] = None,
    printed_pages: Sequence[Dict[str, Any]] = (),
) -> Dict[str, Any]:
    """
    One line of the report. A book is only `ready` when every page passed every check and is complete in the
    PDF. `pdf_pages` are the pages that are not (see `incomplete_pdf_pages`), and `printed_pages` the pages as
    the PDF was made from them, when they can differ from the saved ones.
    """
    saved = batch.translation(book, lang)
    pages = saved["pages"]
    printed_by_number = {int(p["page_number"]): p for p in printed_pages}
    incomplete = {int(n) for key in ("truncated_pages", "missing_text_pages") for n in (pdf or {}).get(key) or ()}
    tiny = {int(n) for n in (pdf or {}).get("very_small_type_pages") or ()}
    tables = {int(n) for n in (pdf or {}).get("table_mismatch_pages") or ()}
    for page in pages:
        number = int(page["page_number"])
        in_pdf = printed_by_number.get(number) or {}
        # Cloud AI left the page empty, and the PDF got its text from the small model on the server.
        if not str(page.get("translated_text") or "").strip() and str(in_pdf.get("translated_text") or "").strip():
            page["translated_text"] = in_pdf["translated_text"]
            mark_local_draft(page)
        if number in tables or in_pdf.get("table_problem"):
            page["table_problem"] = TABLE_MISMATCH
        if number in pdf_pages:
            only_tiny = number not in incomplete and (number in tiny or in_pdf.get("pdf_problem") == PDF_REASONS[1])
            page["pdf_problem"] = PDF_REASONS[1 if only_tiny else 0]
    mark_ocr_problems(pages, (batch.ocr(book) or {}).get("pages") or ())
    found = build_defect_map(pages, pdf)
    if defects is not None:
        defects.extend({"book": book.filename, "language": lang, **row} for row in found)
    # A page that OCR could not read has no text, so only the defect map knows that it is open.
    waiting = sorted({*open_pages(pages), *pdf_pages, *blocking_pages(found)})
    if pdf_pages and not problem:
        problem = f"Text is missing, cut or very small in the PDF on page(s) {', '.join(map(str, pdf_pages))}"
    if not any(p.get("translated_text") for p in pages):
        status = "not translated"
    elif not printed:
        status = "not printed"
    else:
        status = "needs review" if waiting else "ready"
    return {
        "book": book.filename,
        "language": lang,
        "status": status,
        "pages": len(pages),
        "open_pages": " ".join(map(str, waiting)),
        "score": summarize_book_quality(pages)["book_score"] if pages else 0,
        "cost_inr": round(float(saved["cost_inr"]), 2),
        "problem": problem,
    }


def write_report(
    batch: BookBatch, rows: Sequence[Dict[str, Any]], defects: Sequence[Dict[str, Any]] = ()
) -> Path:
    table = io.StringIO()
    writer = csv.DictWriter(table, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    path = batch.root / "output" / "report.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(path, table.getvalue().encode("utf-8-sig"))
    atomic_write_bytes(path.with_name("defect_map.csv"), defect_map_csv(defects, ("book", "language")))
    return path


def write_books(
    batch: BookBatch, render: Callable[[Path, str, List[Dict[str, Any]], str], Dict[str, Any]], say: SayFn = print
) -> List[Dict[str, Any]]:
    """
    Writes one PDF for each book and language and `report.csv`, which has a row for every pair.
    `render(source_pdf, filename, pages, language)` returns the result of the PDF export.
    """
    output = batch.root / "output"
    rows: List[Dict[str, Any]] = []
    defects: List[Dict[str, Any]] = []
    for book in batch.books:
        source_problem = (batch.source(book) or {"error": "not read yet"})["error"]
        for lang in batch.languages:
            pages = batch.translation(book, lang)["pages"]
            # The id keeps two books with the same file name apart.
            leaf = f"{sanitize_stem(Path(book.filename).stem)}_{book.book_id[:6]}_{lang}.pdf"
            for folder in ("ready", "needs_review"):
                (output / folder / leaf).unlink(missing_ok=True)
            content, problem, pdf_pages, pdf = b"", source_problem, [], {}
            if not problem and any(p.get("translated_text") for p in pages):
                try:
                    pdf = render(batch.source_path(book), book.filename, pages, lang)
                    content, pdf_pages = bytes(pdf.get("bytes") or b""), incomplete_pdf_pages(pdf)
                    if not content.startswith(b"%PDF"):
                        raise ValueError("the result is not a PDF")
                except Exception as exc:
                    content, problem, pdf_pages = b"", f"{type(exc).__name__}: {exc}"[:300], []
            row = report_row(
                batch, book, lang, printed=bool(content), problem=problem, pdf_pages=pdf_pages,
                pdf=pdf, defects=defects,
            )
            if content:
                target = output / row["status"].replace(" ", "_") / leaf
                target.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_bytes(target, content)
            rows.append(row)
    report = write_report(batch, rows, defects)
    ready = sum(r["status"] == "ready" for r in rows)
    say(f"{ready} of {len(rows)} books are ready. The rest are listed with their open pages in {report}.")
    return rows
