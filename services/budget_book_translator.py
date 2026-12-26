"""
services/budget_book_translator.py
----------------------------------
Publishing-quality translation of a whole book within its cost limit, without a GPU server.

1. One request settles the tone of the book and the form of its names (`book_style_guide`).
2. A low-cost model translates every page straight from the source.
3. A second pass of that model proofreads every page and rates how natural it reads.
4. The money that is left pays a stronger model to redo pages, the least natural first, until it is used up.

Pages that could not be translated, checked or paid for stay open for a person to review.

100% pure-Python: zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import contextvars
from itertools import groupby
from pathlib import Path
import re
import time
from typing import Any, Callable, Collection, Dict, List, Optional, Sequence, Tuple

from services.ai_model_catalog import BUDGET_TRANSLATION_MODEL, DEFAULT_FRONTIER_LITERARY_MODEL
from services.book_cost_budget import BookBudget, book_budget_scope, limit_inr_for_pages
from services.book_proofreader import proofread_pages
from services.book_quality_state import (
    NEEDS_REVIEW,
    OK,
    PAGE_STATE_KEYS,
    holds_only_source_text,
    is_untranslated,
    mark_kept_with_wrong_number,
    mark_local_draft,
    mark_not_polished,
    mark_polished,
    mark_proofread,
    page_state,
    summarize_book_quality,
)
from services.book_style_guide import BookStyleGuide, book_style_guide
from services.local_ai_formatter import _call_local_chat_completion_with_reason, _resolve_language_name
from services.page_break_sentences import sources_with_whole_sentences
from services.publishing_pipeline import (
    FRONTIER_TIMEOUT_SECONDS,
    extract_book_bible_entities,
    page_tail,
    run_literary_copy_editor_pass,
    score_human_readability,
    unfinished_page_continuation,
)

BATCH_PAGES = 30
_REPAIR_BATCH_PAGES = 6
GOOD_PAGE_SCORE = 88
LOCAL_DRAFT_MINUTES = 10
GOOD_NATURALNESS = 4
# From this size on, one request to the stronger model is a small part of the limit.
_STRONG_GUIDE_PAGES = 200
# Set aside for the style guide of the whole book when only a few pages are translated.
_GUIDE_INR = 5.0
_NO_ANSWER_SIGNS = ("cloud ai", "ai_provider_unavailable", "transport_error", "empty_response")
CLOUD_SUMMARY_KEYS = (
    "proofread_pages", "proofread_corrections", "stronger_model_pages", "ai_cost_inr", "ai_cost_limit_inr",
)


class CloudTranslationUnavailable(RuntimeError):
    """The cloud AI did not translate a single page."""


def cloud_translation_ready() -> bool:
    """True when DigitalOcean inference is set up, so a book needs no GPU server."""
    try:
        from services.runtime_secrets import get_runtime_secrets_service

        return bool(get_runtime_secrets_service().get_do_inference_config().get("configured"))
    except Exception:
        return False


def _number(page: Dict[str, Any], index: int) -> int:
    return int(page.get("page_number") or index + 1)


def _naturalness(page: Dict[str, Any]) -> int:
    return int(page.get("naturalness") or GOOD_NATURALNESS)


def _service_failed(pages: Sequence[Dict[str, Any]]) -> bool:
    """True when no page was translated because the AI did not answer, not because its text was rejected."""
    if any(p.get("literary_polished") for p in pages):
        return False
    reasons = [str(p.get("manual_review_reason") or "").lower() for p in pages if p.get("manual_review_reason")]
    return bool(reasons) and all(any(sign in r for sign in _NO_ANSWER_SIGNS) for r in reasons)


def local_draft_limit(
    user_cancelled: Optional[Callable[[], bool]], *, minutes: float = LOCAL_DRAFT_MINUTES
) -> Callable[[], bool]:
    """
    A cancel check that also stops the small model on this server when its time is up. It drafts pages that
    cloud AI left empty, but a dense page can take it a quarter of an hour, so the rest stay open for review.
    """
    deadline = time.monotonic() + minutes * 60.0
    return lambda: time.monotonic() > deadline or bool(user_cancelled is not None and user_cancelled())


def _without_translation(pages: Sequence[Dict[str, Any]], source_lang: str, target_lang: str) -> List[int]:
    """Indexes of the pages nobody translated: empty, or with the original text saved as the translation."""
    return [
        i
        for i, p in enumerate(pages)
        if not p.get("is_human_locked")
        and (is_untranslated(p) or (not p.get("review_approved") and holds_only_source_text(p, source_lang, target_lang)))
    ]


def translate_empty_pages(
    pages: List[Dict[str, Any]],
    *,
    source_lang: str,
    target_lang: str,
    check_cancelled: Optional[Callable[[], None]] = None,
    transport_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
) -> List[int]:
    """
    Translates the pages that have a source text but no translation, in place, and returns the numbers of those
    that now have one. Polishing cannot help such a page, because there is no draft to polish.
    """
    empty = {_number(pages[i], i) for i in _without_translation(pages, source_lang, target_lang)}
    if not empty or (transport_fn is None and not cloud_translation_ready()):
        return []
    try:
        result = translate_book_within_budget(
            # An earlier run may have settled the page as proofread without a text, which would skip it.
            [
                {**{k: v for k, v in p.items() if k != "proofread_status"}, "translated_text": ""}
                if _number(p, i) in empty
                else p
                for i, p in enumerate(pages)
            ],
            source_lang=source_lang,
            target_lang=target_lang,
            budget=BookBudget.for_inr(limit_inr_for_pages(len(empty)) + _GUIDE_INR),
            stronger_model=DEFAULT_FRONTIER_LITERARY_MODEL,
            spend_to_limit=False,
            only_pages=empty,
            check_cancelled=check_cancelled,
            transport_fn=transport_fn,
        )
    except CloudTranslationUnavailable:
        return []
    done = []
    for i, new in enumerate(result["pages"]):
        if _number(new, i) in empty and str(new.get("translated_text") or "").strip():
            pages[i].clear()
            pages[i].update(new)
            done.append(_number(new, i))
    return done


_IMPRINT_PAGE = re.compile(r"\bISBN\b|\S@\S", re.I)
_CONTACT_LINE = re.compile(
    r"@|www\.|https?:|\bISBN\b|\d{5,}|\b(?:Ph|Tel|Telefax|Fax|Road|Street|Floor|House|Nagar|Marg|Office|Off|Gate|Residency)\b",
    re.I,
)


def _draft_imprint_page(source: str, draft: Callable[[str], str]) -> str:
    """
    The small model garbles addresses, e-mail addresses and the ISBN, and it joins all lines of such a page. So
    those lines stay as they are, and only the text between them is translated.
    """
    out: List[str] = []
    lines = [line.strip() for line in source.splitlines() if line.strip()]
    for is_contact, group in groupby(lines, key=lambda line: len(line) < 90 and bool(_CONTACT_LINE.search(line))):
        part = "\n".join(group)
        out.append(part if is_contact or not any(ch.isalpha() for ch in part) else draft(part) or part)
    return "\n".join(out)


def draft_empty_pages(
    pages: List[Dict[str, Any]],
    *,
    source_lang: str,
    target_lang: str,
    job_id: str,
    tenant_id: str,
    cancelled: Optional[Callable[[], bool]] = None,
    translator: Optional[Any] = None,
    only_page: Optional[int] = None,
) -> List[int]:
    """
    Fills pages that cloud AI left empty with a draft of the translation model on this server, which costs nothing,
    and returns their numbers. Each stays open for review. Pages that have a translation are never touched.
    `only_page` is a page that a person asked for, so it is translated even when it was approved.
    """
    from services.thread_manager import indictrans2_inference_slot
    from translation.translation_pipeline import translate_page
    from translation.translator_factory import get_translator

    if only_page is None:
        empty = _without_translation(pages, source_lang, target_lang)
    else:
        empty = [i for i, p in enumerate(pages) if _number(p, i) == only_page and not p.get("is_human_locked")]
    engine = (translator or get_translator("indictrans2")) if empty else None
    if engine is None or not engine.is_available() or not engine.is_pair_supported(source_lang, target_lang):
        return []
    done: List[int] = []
    with indictrans2_inference_slot(job_id=job_id, tenant_id=tenant_id):
        stop = local_draft_limit(cancelled)
        for i in empty:
            if stop():
                break
            page = pages[i]
            source = str(page["original_text"])

            def draft(text: str) -> str:
                result = translate_page({**page, "text": text}, source_lang, target_lang, engine)
                return str(result.get("translated_text") or "").strip()

            text = _draft_imprint_page(source, draft) if _IMPRINT_PAGE.search(source) else draft(source)
            if text and " ".join(text.split()) != " ".join(source.split()):
                page["translated_text"] = text
                page["approved"] = page["review_approved"] = False
                mark_local_draft(page)
                done.append(_number(page, i))
    return done


def restore_cloud_page_states(
    pages: Sequence[Dict[str, Any]], cloud_pages: Sequence[Dict[str, Any]], *, rejected: Collection[int] = ()
) -> None:
    """
    Copies what the cloud passes recorded onto rebuilt pages. A page whose text was replaced needs review,
    and so does a page in `rejected`: its cloud text failed the script or length check.
    """
    by_number = {_number(p, i): p for i, p in enumerate(cloud_pages)}
    for i, page in enumerate(pages):
        cloud = by_number.get(_number(page, i))
        if cloud is None:
            continue
        page.update({k: cloud[k] for k in PAGE_STATE_KEYS if k in cloud})
        same = str(page.get("translated_text") or "").strip() == str(cloud.get("translated_text") or "").strip()
        if not same and not str(cloud.get("translated_text") or "").strip():
            mark_local_draft(page)
        elif (not same or _number(page, i) in rejected) and page_state(page) != NEEDS_REVIEW:
            page["needs_manual_review"] = True
            page["manual_review_reason"] = "cloud_text_rejected"
            page["literary_polished"] = False


def summarize_translated_pages(pages: List[Dict[str, Any]], cloud_result: Dict[str, Any]) -> Dict[str, Any]:
    """The result of `translate_book_within_budget` for pages that were rebuilt since."""
    cost = {k: cloud_result[k] for k in ("stronger_model_pages", "ai_cost_inr", "ai_cost_limit_inr") if k in cloud_result}
    return {**_summary(pages), **cost}


def _summary(pages: List[Dict[str, Any]]) -> Dict[str, Any]:
    quality = summarize_book_quality(pages)
    flagged = {
        _number(p, i) for i, p in enumerate(pages) if float(p.get("readability_score", 100)) < GOOD_PAGE_SCORE
    } | set(quality["open_pages"])
    return {
        "pages": pages,
        "book_quality": quality,
        "average_readability_score": quality["book_score"],
        "text_readability_score": quality["text_score"],
        "polished_pages": quality["polished_pages"],
        "flagged_pages": len(flagged),
        "proofread_pages": sum(1 for p in pages if p.get("proofread_status") == "proofread"),
        "proofread_corrections": sum(len(p.get("proofread_corrections") or []) for p in pages),
    }


def translate_book_within_budget(
    pages: Sequence[Dict[str, Any]],
    *,
    source_lang: str,
    target_lang: str,
    budget: BookBudget,
    stronger_model: str = "",
    domain_profile: str = "general",
    book_bible_block: str = "",
    glossary: Optional[Dict[str, str]] = None,
    finished_pages: Collection[int] = (),
    on_pages_done: Optional[Callable[[List[Dict[str, Any]], int], None]] = None,
    check_cancelled: Optional[Callable[[], None]] = None,
    max_workers: int = 10,
    parallel_groups: int = 1,
    spend_to_limit: bool = True,
    guide_path: Optional[Path] = None,
    only_pages: Optional[Collection[int]] = None,
    transport_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
) -> Dict[str, Any]:
    """
    Translates `pages` (`original_text`, and `translated_text` when there already is a draft).
    `finished_pages` were translated before the job was interrupted, so they are only proofread, once.
    `parallel_groups` groups of 30 pages are translated at a time, each with `max_workers` requests.
    `spend_to_limit=False` gives the stronger model only open and weak pages, not every page it can pay for.
    `guide_path` keeps the style guide, so that a book which is continued keeps its names and is not charged twice.
    `only_pages` leaves every other page as it is. The others still give context and cost nothing by themselves.
    `on_pages_done(new pages, pages done so far)` is called after each batch, `check_cancelled` may raise.
    Raises `CloudTranslationUnavailable` when the first pages fail and there is no draft to keep.
    """
    book = [dict(p) for p in pages]
    sources = sources_with_whole_sentences(book)
    source_of = {_number(p, i): text for i, (p, text) in enumerate(zip(book, sources))}
    previous_endings = {_number(p, i): page_tail(sources[i - 1]) if i else "" for i, p in enumerate(book)}
    next_beginnings = {
        _number(p, i): unfinished_page_continuation(sources[i], sources[i + 1]) for i, p in enumerate(book[:-1])
    }
    guide = BookStyleGuide()
    # A model of our own was checked when it was started. Cloud AI is known to answer after the first group.
    service_answers = [transport_fn is not None and parallel_groups > 1]

    def run(batch: List[Dict[str, Any]], model: str) -> List[Dict[str, Any]]:
        if check_cancelled is not None:
            check_cancelled()
        done = run_literary_copy_editor_pass(
            [{**p, "original_text": source_of[_number(p, 0)]} for p in batch],
            source_lang=source_lang,
            target_lang=target_lang,
            mode="publisher_transcreation",
            model_name=model,
            domain_profile=domain_profile,
            book_bible_block=book_bible_block,
            glossary=glossary,
            max_workers=max_workers,
            service_answers=service_answers[0],
            proofreader_model=BUDGET_TRANSLATION_MODEL,
            previous_endings=previous_endings,
            next_beginnings=next_beginnings,
            style=guide.style,
            guide_terms=guide.terms,
            transport_fn=transport_fn,
        )["pages"]
        return [{**new, "original_text": old.get("original_text")} for old, new in zip(batch, done)]

    def ask(system_prompt: str, user_prompt: str, model: str = BUDGET_TRANSLATION_MODEL) -> Tuple[Optional[str], str]:
        return _call_local_chat_completion_with_reason(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model_name=model,
            temperature=0.0,
            timeout=FRONTIER_TIMEOUT_SECONDS,
            transport_fn=transport_fn,
            cloud_only=True,
        )

    wanted = [only_pages is None or _number(p, i) in only_pages for i, p in enumerate(book)]
    for i, page in enumerate(book):
        text = str(page.get("original_text") or "").strip()
        if wanted[i] and text and not any(ch.isalpha() for ch in text):
            # Only a page number or a rule: there is nothing to translate, and the safety check would reject it.
            page.update(translated_text=text, literary_polished=True)
            mark_polished(page)
            page["proofread_status"] = "proofread"

    finished = [i for i, p in enumerate(book) if wanted[i] and _number(p, i) in finished_pages and p.get("translated_text")]
    unread = [i for i in finished if book[i].get("proofread_status") != "proofread"]
    waiting = [
        i
        for i in range(len(book))
        if wanted[i] and i not in set(finished) and book[i].get("proofread_status") != "proofread"
    ]
    guide_model = stronger_model if stronger_model and len(book) >= _STRONG_GUIDE_PAGES else BUDGET_TRANSLATION_MODEL
    with book_budget_scope(budget):
        if waiting or unread:
            guide = book_style_guide(
                book,
                source_name=_resolve_language_name(source_lang),
                target_lang=target_lang,
                ask=lambda system_prompt, user_prompt: ask(system_prompt, user_prompt, guide_model),
                names=[e["term"] for e in extract_book_bible_entities(book, min_freq=2, max_terms=80)],
                approved=glossary,
                path=guide_path,
            )
        groups = [waiting[at : at + BATCH_PAGES] for at in range(0, len(waiting), BATCH_PAGES)]
        had_text = any(str(book[i].get("translated_text") or "").strip() for i in finished + waiting)
        running: Dict[Future, List[int]] = {}
        pages_done, out_of_service = len(finished), False
        with ThreadPoolExecutor(max_workers=max(1, parallel_groups), thread_name_prefix="book-pages") as pool:
            while running or (groups and not out_of_service):
                # The next group starts only after a result was looked at, so that few requests follow a refusal.
                while groups and not out_of_service and len(running) < max(1, parallel_groups):
                    group = groups.pop(0)
                    call = contextvars.copy_context().run
                    running[pool.submit(call, run, [book[i] for i in group], BUDGET_TRANSLATION_MODEL)] = group
                for future in wait(running, return_when=FIRST_COMPLETED).done:
                    group, done = running.pop(future), future.result()
                    for i, page in zip(group, done):
                        book[i] = page
                    if _service_failed(done):
                        if not had_text and pages_done == len(finished) and not running:
                            reason = next((str(p["manual_review_reason"]) for p in done if p.get("manual_review_reason")), "")
                            raise CloudTranslationUnavailable(reason or "no usable answer")
                        # The balance or the limit ran out. More requests would fail in the same way.
                        out_of_service = True
                        continue
                    service_answers[0] = True
                    pages_done += len(done)
                    if on_pages_done is not None:
                        on_pages_done(done, pages_done)
        for i in (i for group in groups for i in group):
            mark_not_polished(book[i])

        texts = {i: (sources[i], str(book[i]["translated_text"])) for i in unread}
        checked = proofread_pages(
            texts, target_lang=target_lang, ask=ask, glossary=glossary, guide_terms=guide.terms, max_workers=max_workers
        )
        for i, proof in checked.items():
            page = book[i]
            page["translated_text"] = proof.text
            page["literary_polished"] = True
            mark_polished(page)
            mark_proofread(page, proof)
            page["readability_score"] = score_human_readability(texts[i][0], proof.text, target_lang=target_lang)["score"]

        repaired = 0
        if stronger_model and stronger_model != BUDGET_TRANSLATION_MODEL:
            redo = [
                i
                for i, p in enumerate(book)
                if wanted[i]
                and str(p.get("original_text") or "").strip()
                and not p.get("is_human_locked")
                and (
                    spend_to_limit
                    or page_state(p) != OK
                    or _naturalness(p) < GOOD_NATURALNESS
                    or float(p.get("readability_score", 100)) < GOOD_PAGE_SCORE
                )
            ]
            redo.sort(
                key=lambda i: (
                    page_state(book[i]) == OK, _naturalness(book[i]), float(book[i].get("readability_score", 100))
                )
            )
            for start in range(0, len(redo), _REPAIR_BATCH_PAGES):
                if budget.refused:
                    break
                chosen = redo[start : start + _REPAIR_BATCH_PAGES]
                # Without the old draft, so that its mistakes are not copied.
                sources = [{**book[i], "translated_text": "", "literary_polished": False} for i in chosen]
                redone = run(sources, stronger_model)
                if _service_failed(redone):
                    break
                for i, new in zip(chosen, redone):
                    if new.get("rejected_text") and not str(book[i].get("translated_text") or "").strip():
                        book[i]["rejected_text"] = new["rejected_text"]
                    if not new.get("literary_polished") or page_state(new) != OK:
                        continue
                    # The score only finds visible faults, so between two good pages the stronger model wins.
                    enough = min(GOOD_PAGE_SCORE, float(book[i].get("readability_score", 100)))
                    as_good = new["readability_score"] >= enough and _naturalness(new) >= _naturalness(book[i])
                    if page_state(book[i]) != OK or as_good:
                        book[i] = new
                        repaired += 1
    for page in book:
        # Only now, so that an interrupted book tries these pages again instead of taking them for finished.
        text = str(page.pop("rejected_text", "") or "")
        if text and not str(page.get("translated_text") or "").strip():
            page["translated_text"] = text
            mark_kept_with_wrong_number(page)
            # The score was given while the page was still empty.
            quality = score_human_readability(str(page.get("original_text") or ""), text, target_lang=target_lang)
            page["readability_score"], page["readability_flags"] = quality["score"], quality["flags"]
    return {
        **_summary(book),
        "stronger_model_pages": repaired,
        "ai_cost_inr": budget.spent_inr,
        "ai_cost_limit_inr": budget.limit_inr,
    }
