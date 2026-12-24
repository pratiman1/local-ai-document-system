"""
services/budget_book_translator.py
----------------------------------
Publishing-quality translation of a whole book within its cost limit, without a GPU server.

1. A low-cost model translates every page straight from the source.
2. A second pass of that model proofreads every page.
3. The money that is left pays a stronger model to redo pages, the weakest first, until it is used up.

Pages that could not be translated, checked or paid for stay open for a person to review.

100% pure-Python: zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

from typing import Any, Callable, Collection, Dict, List, Optional, Sequence, Tuple

from services.ai_model_catalog import BUDGET_TRANSLATION_MODEL
from services.book_cost_budget import BookBudget, book_budget_scope
from services.book_proofreader import proofread_pages
from services.book_quality_state import (
    NEEDS_REVIEW,
    OK,
    PAGE_STATE_KEYS,
    mark_not_polished,
    mark_polished,
    mark_proofread,
    page_state,
    summarize_book_quality,
)
from services.local_ai_formatter import _call_local_chat_completion_with_reason
from services.publishing_pipeline import (
    FRONTIER_TIMEOUT_SECONDS,
    page_tail,
    run_literary_copy_editor_pass,
    score_human_readability,
)

BATCH_PAGES = 30
_REPAIR_BATCH_PAGES = 6
_RETRY_ALLOWANCE = 3
GOOD_PAGE_SCORE = 88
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


def _service_failed(pages: Sequence[Dict[str, Any]]) -> bool:
    """True when no page was translated because the AI did not answer, not because its text was rejected."""
    if any(p.get("literary_polished") for p in pages):
        return False
    reasons = [str(p.get("manual_review_reason") or "").lower() for p in pages if p.get("manual_review_reason")]
    return bool(reasons) and all(any(sign in r for sign in _NO_ANSWER_SIGNS) for r in reasons)


def restore_cloud_page_states(pages: Sequence[Dict[str, Any]], cloud_pages: Sequence[Dict[str, Any]]) -> None:
    """Copies what the cloud passes recorded onto rebuilt pages. A page whose text was replaced needs review."""
    by_number = {_number(p, i): p for i, p in enumerate(cloud_pages)}
    for i, page in enumerate(pages):
        cloud = by_number.get(_number(page, i))
        if cloud is None:
            continue
        page.update({k: cloud[k] for k in PAGE_STATE_KEYS if k in cloud})
        same = str(page.get("translated_text") or "").strip() == str(cloud.get("translated_text") or "").strip()
        if not same and page_state(page) != NEEDS_REVIEW:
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


def pages_without_translation(
    pages: Sequence[Dict[str, Any]], drafts: Dict[int, str]
) -> List[Dict[str, Any]]:
    """
    Stand-ins for pages cloud AI could not translate: its draft if there is one, else the original text, so that
    the book keeps every page. The server has no GPU, so these are never translated on it.
    """
    out = []
    for page in pages:
        source = str(page.get("cleaned_text") or page.get("text") or "")
        number = int(page.get("page_number") or 0)
        out.append({**page, "original_text": source, "translated_text": drafts.get(number) or source})
    return out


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
    spend_to_limit: bool = True,
    transport_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
    usable: Optional[Callable[[str, str], bool]] = None,
) -> Dict[str, Any]:
    """
    Translates `pages` (`original_text`, and `translated_text` when there already is a draft).
    `finished_pages` were translated before the job was interrupted, so they are only proofread, once.
    `spend_to_limit=False` gives the stronger model only open and weak pages, not every page it can pay for.
    `on_pages_done(new pages, pages done so far)` is called after each batch, `check_cancelled` may raise.
    With `usable(translation, source)`, pages it rejects are asked for again within a small extra allowance that
    goes over the book's limit, and are marked for review if that fails too.
    Raises `CloudTranslationUnavailable` when the first pages fail and there is no draft to keep.
    """
    book = [dict(p) for p in pages]
    previous_endings = {
        _number(p, i): page_tail(str(book[i - 1].get("original_text") or "")) if i else "" for i, p in enumerate(book)
    }

    def run(batch: List[Dict[str, Any]], model: str) -> List[Dict[str, Any]]:
        if check_cancelled is not None:
            check_cancelled()
        return run_literary_copy_editor_pass(
            batch,
            source_lang=source_lang,
            target_lang=target_lang,
            mode="publisher_transcreation",
            model_name=model,
            domain_profile=domain_profile,
            book_bible_block=book_bible_block,
            glossary=glossary,
            max_workers=max_workers,
            proofreader_model=BUDGET_TRANSLATION_MODEL,
            previous_endings=previous_endings,
            transport_fn=transport_fn,
        )["pages"]

    def ask_proofreader(system_prompt: str, user_prompt: str) -> Tuple[Optional[str], str]:
        return _call_local_chat_completion_with_reason(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model_name=BUDGET_TRANSLATION_MODEL,
            temperature=0.0,
            timeout=FRONTIER_TIMEOUT_SECONDS,
            transport_fn=transport_fn,
            cloud_only=True,
        )

    for page in book:
        text = str(page.get("original_text") or "").strip()
        if text and not any(ch.isalpha() for ch in text):
            # Only a page number or a rule: there is nothing to translate, and the safety check would reject it.
            page.update(translated_text=text, literary_polished=True)
            mark_polished(page)
            page["proofread_status"] = "proofread"

    finished = [i for i, p in enumerate(book) if _number(p, i) in finished_pages and p.get("translated_text")]
    unread = [i for i in finished if book[i].get("proofread_status") != "proofread"]
    waiting = [
        i for i in range(len(book)) if i not in set(finished) and book[i].get("proofread_status") != "proofread"
    ]
    with book_budget_scope(budget):
        for start in range(0, len(waiting), BATCH_PAGES):
            chosen = waiting[start : start + BATCH_PAGES]
            batch = [book[i] for i in chosen]
            done = run(batch, BUDGET_TRANSLATION_MODEL)
            for i, page in zip(chosen, done):
                book[i] = page
            if _service_failed(done):
                if start == 0 and not any(str(book[i].get("translated_text") or "").strip() for i in finished + waiting):
                    reason = next((str(p["manual_review_reason"]) for p in done if p.get("manual_review_reason")), "")
                    raise CloudTranslationUnavailable(reason or "no usable answer")
                # The balance or the limit ran out. More requests would fail in the same way.
                for i in waiting[start + BATCH_PAGES :]:
                    mark_not_polished(book[i])
                break
            if on_pages_done is not None:
                on_pages_done(done, len(finished) + start + len(done))

        texts = {i: (str(book[i].get("original_text") or ""), str(book[i]["translated_text"])) for i in unread}
        checked = proofread_pages(
            texts, target_lang=target_lang, ask=ask_proofreader, glossary=glossary, max_workers=max_workers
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
                if str(p.get("original_text") or "").strip()
                and not p.get("is_human_locked")
                and (spend_to_limit or page_state(p) != OK or float(p.get("readability_score", 100)) < GOOD_PAGE_SCORE)
            ]
            redo.sort(key=lambda i: (page_state(book[i]) == OK, float(book[i].get("readability_score", 100))))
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
                    if not new.get("literary_polished") or page_state(new) != OK:
                        continue
                    # The score only finds visible faults, so between two good pages the stronger model wins.
                    enough = min(GOOD_PAGE_SCORE, float(book[i].get("readability_score", 100)))
                    if page_state(book[i]) != OK or new["readability_score"] >= enough:
                        book[i] = new
                        repaired += 1

    retry_cost_inr = 0.0
    if usable is not None:

        def missed() -> List[int]:
            return [
                i
                for i, p in enumerate(book)
                if any(ch.isalpha() for ch in str(p.get("original_text") or ""))
                and not p.get("is_human_locked")
                and not usable(str(p.get("translated_text") or ""), str(p.get("original_text") or ""))
            ]

        if missed():
            # Three times the pages' own share, so that one long page does not exhaust it.
            extra = BookBudget.for_pages(_RETRY_ALLOWANCE * len(missed()))
            with book_budget_scope(extra):
                for model in dict.fromkeys([BUDGET_TRANSLATION_MODEL, stronger_model or BUDGET_TRANSLATION_MODEL]):
                    todo = missed()
                    for start in range(0, len(todo), _REPAIR_BATCH_PAGES):
                        if extra.refused:
                            break
                        chosen = todo[start : start + _REPAIR_BATCH_PAGES]
                        sources = [{**dict(pages[i]), "translated_text": "", "literary_polished": False} for i in chosen]
                        redone = run(sources, model)
                        if _service_failed(redone):
                            break
                        for i, new in zip(chosen, redone):
                            if usable(str(new.get("translated_text") or ""), str(new.get("original_text") or "")):
                                book[i] = new
                                if on_pages_done is not None:
                                    on_pages_done([new], len(book))
            retry_cost_inr = extra.spent_inr
        for i in missed():
            book[i].update(needs_manual_review=True, manual_review_reason="page_not_translated", literary_polished=False)

    return {
        **_summary(book),
        "stronger_model_pages": repaired,
        "ai_cost_inr": budget.spent_inr + retry_cost_inr,
        "ai_cost_limit_inr": budget.limit_inr,
    }
