"""
services/batch_book_run.py
--------------------------
Runs a batch of books on one rented H100 and compares its cost with cloud AI before it starts.

`h100_choice` is what the translate screen shows. `translate_on_h100` rents the server, translates, and
always releases it. `run_batch_from_screen` is the background job behind the screen's H100 option.

100% pure-Python: zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from config.languages import SUPPORTED_LANGUAGES
from services.ai_usage_ledger import USD_TO_INR_APPROX
from services.batch_book_pipeline import (
    Book,
    BookBatch,
    SayFn,
    finish_in_cloud,
    incomplete_pdf_pages,
    prepare_sources,
    report_row,
    translate_all,
    work_left,
    write_report,
)
from services.book_cost_budget import limit_inr_for_pages
from services.gpu_ephemeral_orchestrator import GPU_SERVERS, H100_HOURLY_USD_ESTIMATE, EphemeralGpuLease
from services.hosted_translation_model import HostedModel
from services.pipeline_controller import JobCancelledByUser

H100_BATCH_JOB_TYPE = "h100_book_batch"
WORDS_PER_PAGE = 300
# Published speeds of the hosted model on one H100 start at 1260 tokens a second. The upper end is a hope.
_TOKENS_PER_SECOND = (1260, 3000)
# Guess for Indian scripts, including the proofreading replies.
_TOKENS_PER_WORD = 3.0
# Guess: booting, installing the model server and loading the model.
_START_HOURS = 0.5
_H100_INR_PER_HOUR = H100_HOURLY_USD_ESTIMATE * USD_TO_INR_APPROX
# A small batch that a person sends to the H100 anyway may run this long: the model alone takes up to 45 minutes.
_MIN_CAP_HOURS = 1.5

# Weighted errors per 1000 words, best open model and best cloud model (Intento, 2026).
_PUBLISHED_ERRORS = {
    "hin": (26.4, 11.5), "guj": (45.2, 18.8), "mal": (51.7, 16.8), "ben": (59.0, 17.1),
    "tam": (65.6, 10.5), "tel": (67.6, 14.5), "pan": (69.9, 16.8), "asm": (95.6, 30.3),
}


def server_estimate(words: int) -> List[Dict[str, float]]:
    """Hours and rupees at the fast and the slow end, with start-up."""
    if words <= 0:
        return [{"hours": 0.0, "inr": 0.0}] * 2
    hours = [_START_HOURS + words * _TOKENS_PER_WORD / speed / 3600 for speed in reversed(_TOKENS_PER_SECOND)]
    return [{"hours": h, "inr": h * _H100_INR_PER_HOUR} for h in hours]


def _hours_label(hours: float) -> str:
    return f"{hours:.0f}" if hours >= 10 else f"{hours:.1f}"


def expected_quality(languages: Sequence[str]) -> str:
    """How many times the errors of the best cloud model the hosted model makes, from published tests."""
    known = [(SUPPORTED_LANGUAGES[c].name, _PUBLISHED_ERRORS[c]) for c in languages if c in _PUBLISHED_ERRORS]
    unknown = [SUPPORTED_LANGUAGES[c].name for c in languages if c not in _PUBLISHED_ERRORS]
    parts = []
    if known:
        times = ", ".join(f"{name} {ours / best:.1f}x" for name, (ours, best) in known)
        parts.append(f"Errors against the best cloud model in published tests: {times}.")
    if unknown:
        parts.append(f"No published figure for {', '.join(unknown)}.")
    return " ".join(parts)


@dataclass(frozen=True)
class H100Choice:
    blocked: str  # why the H100 cannot be used for these books, or ""
    limit_inr: float
    cost: str
    hours: str
    quality: str
    over_limit: bool = False  # the H100 may cost more than the books' limit; the person decides
    max_inr: float = 0.0  # the server is given up at this amount


def _server_cap_inr(limit: float, slow_inr: float) -> float:
    return limit if slow_inr <= limit else max(slow_inr, _H100_INR_PER_HOUR * _MIN_CAP_HOURS)


def h100_server_ready() -> bool:
    return bool(_do_token()) and os.environ.get("LOCALAI_NODE1_DROPLET_ID", "").strip().isdigit()


def h100_choice(book_pages: Sequence[int], languages: Sequence[str], *, all_pdf: bool) -> H100Choice:
    """
    Compares an H100 batch with the cost limit of the same books. A small batch can be chosen, but is marked
    as over the limit, because the start of the server alone uses it up.
    """
    total = sum(book_pages) * len(languages)
    limit = sum(limit_inr_for_pages(pages) for pages in book_pages) * len(languages)
    fast, slow = server_estimate(total * WORDS_PER_PAGE)
    blocked = ""
    if not all_pdf:
        blocked = "The H100 batch only takes PDF books."
    elif not h100_server_ready():
        blocked = "Renting an H100 is not set up. An admin has to save the DigitalOcean token first."
    return H100Choice(
        blocked=blocked,
        limit_inr=limit,
        cost=f"₹{fast['inr']:,.0f} to ₹{slow['inr']:,.0f}",
        hours=f"{_hours_label(fast['hours'])} to {_hours_label(slow['hours'])}",
        quality=expected_quality(languages),
        over_limit=slow["inr"] > limit,
        max_inr=_server_cap_inr(limit, slow["inr"]),
    )


def _smallest_batch() -> int:
    """Pages in all languages from which the slow estimate fits the cost limit, rounded up to hundreds."""
    start = _START_HOURS * _H100_INR_PER_HOUR
    per_page = (server_estimate(WORDS_PER_PAGE * 1000)[1]["inr"] - start) / 1000
    limit_per_page = limit_inr_for_pages(400) / 400
    return int(-(-start / (limit_per_page - per_page) // 100) * 100)


# ---- the server ----


def _do_token() -> str:
    try:
        from services.runtime_secrets import get_runtime_secrets_service

        record = get_runtime_secrets_service().vault.get_internal_record("do_personal_access_token") or {}
    except Exception:
        return ""
    token = str(record.get("value") or "").strip()
    return token if token.startswith("dop_v1_") else ""


def rent_h100(
    ctx: Any,
    storage: Any,
    *,
    repo_root: Path,
    max_usd: float,
    pages: int,
    cancel_check: Optional[Callable[[], bool]] = None,
    server: str = "H100",
) -> EphemeralGpuLease:
    if not h100_server_ready():
        raise RuntimeError("The DigitalOcean token (Admin, Cloud keys) or LOCALAI_NODE1_DROPLET_ID is missing.")
    return EphemeralGpuLease(
        ctx=ctx,
        storage_manager=storage,
        repo_root=repo_root,
        api_token=_do_token(),
        node1_droplet_id=os.environ["LOCALAI_NODE1_DROPLET_ID"].strip(),
        total_pages_hint=pages,
        server=server,
        cancel_check=cancel_check,
        # The watchdog destroys the server after this time even if this program is gone.
        max_runtime_minutes=int(max_usd / GPU_SERVERS[server][1] * 60) + 15,
    )


def batch_limit_inr(batch: BookBatch) -> float:
    return sum(limit_inr_for_pages(len(batch.translation(*pair)["pages"])) for pair in batch.pairs())


def translate_on_h100(
    batch: BookBatch,
    ctx: Any,
    storage: Any,
    *,
    repo_root: Path,
    max_inr: float,
    say: SayFn,
    on_total: Callable[[int], None] = lambda _pages: None,
    cancel_check: Callable[[], bool] = lambda: False,
    cheaper_only: bool = True,
) -> bool:
    """
    Translates the open pages on a rented H100 for at most `max_inr`. False when the server could not be
    used to the end; everything that was finished is saved, and the server is released in every case.
    """
    left = work_left(batch)
    if not left.pages:
        return True
    max_usd = max_inr / USD_TO_INR_APPROX
    say(f"Renting an {batch.server}. The model takes up to 45 minutes to start.")
    try:
        with rent_h100(
            ctx, storage, repo_root=repo_root, max_usd=max_usd, pages=left.pages, cancel_check=cancel_check,
            server=batch.server,
        ) as lease:
            with HostedModel(lease, max_usd=max_usd, on_status=say, cancel_check=cancel_check) as model:
                note = getattr(model, "note_pages", None)

                def pages_done(done: int) -> None:
                    if note:
                        note(done)
                    on_total(done)

                translate_all(batch, model, say, pages_done, cheaper_only=cheaper_only)
    except Exception as exc:
        say(f"The H100 part ended early: {type(exc).__name__}: {str(exc)[:300]}")
        return False
    return True


# ---- the job behind the translate screen ----


def finished_book(batch: BookBatch, book: Book) -> Dict[str, Any]:
    """What `run_multilang_processing_stages` needs to print the book without translating it again."""
    languages = {}
    for lang in batch.languages:
        saved = batch.translation(book, lang)
        languages[lang] = {
            "pages": saved["pages"],
            "ai_cost_inr": float(saved["cost_inr"]),
            "ai_cost_limit_inr": limit_inr_for_pages(len(saved["pages"])),
        }
    return {"ocr": batch.ocr(book), "languages": languages}


def run_batch_from_screen(
    batch: BookBatch,
    *,
    ctx: Any,
    storage: Any,
    repo_root: Path,
    stronger_model: str,
    read_book: Callable[[Path], Dict[str, Any]],
    print_book: Callable[[Book, Dict[str, Any], int, SayFn], Dict[str, Any]],
    progress: Callable[[float, str], None],
    cancel_check: Callable[[], bool] = lambda: False,
) -> Dict[str, Any]:
    """
    Reads the books, translates them on an H100, finishes open pages in cloud AI within each book's limit
    and prints every book into the Book Library. Returns the result of the first printed book.
    """

    def stop_if_cancelled() -> None:
        if cancel_check():
            raise JobCancelledByUser("Batch stopped by user. Finished pages are saved.")

    def step(fraction: float) -> SayFn:
        return lambda text: progress(fraction, text)

    def read_pages(path: Path) -> List[Dict[str, Any]]:
        stop_if_cancelled()
        result = read_book(path)
        if result.get("was_cancelled"):
            stop_if_cancelled()
        if not result.get("success"):
            raise RuntimeError(result.get("error") or "the text could not be read")
        batch.save_ocr(path, result)
        return result["pages"]

    prepare_sources(batch, read_pages, step(0.05))
    stop_if_cancelled()

    pages_left = max(1, work_left(batch).pages)
    reached = [0.10]

    def on_total(done: int) -> None:
        reached[0] = 0.10 + 0.60 * min(1.0, done / pages_left)

    limit = batch_limit_inr(batch)
    words = sum(
        len(str(p.get("original_text") or "").split())
        for pair in batch.pairs()
        for p in batch.translation(*pair)["pages"]
    )
    slow_inr = server_estimate(words)[1]["inr"]
    # The person was shown this cost and chose the server anyway.
    over_limit = slow_inr > limit
    translate_on_h100(
        batch,
        ctx,
        storage,
        repo_root=repo_root,
        max_inr=_server_cap_inr(limit, slow_inr),
        cheaper_only=not over_limit,
        say=lambda text: progress(reached[0], text),
        on_total=on_total,
        cancel_check=cancel_check,
    )
    stop_if_cancelled()
    progress(0.72, "The H100 is released. Cloud AI is finishing the open pages.")
    finish_in_cloud(
        batch, stronger_model=stronger_model, say=step(0.75), check_cancelled=stop_if_cancelled,
        server_is_extra=over_limit,
    )
    stop_if_cancelled()

    first: Dict[str, Any] = {}
    rows: List[Dict[str, Any]] = []
    defects: List[Dict[str, Any]] = []
    for number, book in enumerate(batch.books, start=1):
        stop_if_cancelled()
        problem, printed = (batch.source(book) or {}).get("error") or "", {}
        if not problem:
            say = step(0.78 + 0.21 * (number - 1) / len(batch.books))
            say(f"Printing book {number} of {len(batch.books)}: {book.filename}")
            try:
                result = print_book(book, finished_book(batch, book), number, say)
                printed = result.get("languages") or {}
                first = first or result
            except JobCancelledByUser:
                raise
            except Exception as exc:
                problem = f"{type(exc).__name__}: {exc}"[:300]
        for lang in batch.languages:
            edition = printed.get(lang) or {}
            pdf = edition.get("exact_copy_artifact") or {}
            pdf_pages = incomplete_pdf_pages(pdf, edition.get("pages") or ())
            rows.append(report_row(
                batch, book, lang, printed=bool(pdf), problem=problem, pdf_pages=pdf_pages,
                pdf=pdf, defects=defects, printed_pages=edition.get("pages") or (),
            ))
        write_report(batch, rows, defects)
    if not first:
        raise RuntimeError(f"No book could be printed. First problem: {rows[0]['problem'] or 'unknown'}")
    ready = sum(row["status"] == "ready" for row in rows)
    progress(0.99, f"{ready} of {len(rows)} translated books are ready. The others are listed in the batch report.")
    return first

