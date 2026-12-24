"""A page cloud AI misses is asked for again and then left for review; the GPU-less server never translates it."""

from pathlib import Path

import services.budget_book_translator as translator
from services.book_cost_budget import BookBudget
from services.book_quality_state import NEEDS_REVIEW, page_state

HINDI = "बच्चों को शिक्षा का अधिकार है।"


def _hindi(text, source):
    return any("\u0900" <= ch <= "\u097f" for ch in text)


def _run(monkeypatch, answers):
    """``answers(attempt, page_number)`` is what the faked cloud pass returns for a page."""
    calls = {}

    def fake_pass(batch, **kwargs):
        out = []
        for page in batch:
            number = page["page_number"]
            calls[number] = calls.get(number, 0) + 1
            text = answers(calls[number], number)
            out.append({**page, "translated_text": text, "literary_polished": bool(text), "readability_score": 99})
        return {"pages": out}

    monkeypatch.setattr(translator, "run_literary_copy_editor_pass", fake_pass)
    monkeypatch.setattr(translator, "proofread_pages", lambda texts, **kwargs: {})
    pages = [{"page_number": n, "original_text": "Children have a right to education."} for n in (1, 2)]
    result = translator.translate_book_within_budget(
        pages, source_lang="eng", target_lang="hin", budget=BookBudget.for_pages(2), usable=_hindi
    )
    return result["pages"], calls


def test_a_missed_page_is_asked_for_again(monkeypatch):
    pages, calls = _run(monkeypatch, lambda attempt, number: "" if number == 2 and attempt == 1 else HINDI)
    assert pages[1]["translated_text"] == HINDI and calls == {1: 1, 2: 2}


def test_a_page_cloud_cannot_translate_is_marked_for_review(monkeypatch):
    pages, _ = _run(monkeypatch, lambda attempt, number: "" if number == 2 else HINDI)
    assert page_state(pages[1]) == NEEDS_REVIEW and pages[1]["manual_review_reason"] == "page_not_translated"
    assert page_state(pages[0]) != NEEDS_REVIEW


def test_stand_ins_keep_the_draft_or_the_original():
    pages = [{"page_number": 1, "text": "one"}, {"page_number": 2, "cleaned_text": "two"}]
    out = translator.pages_without_translation(pages, {1: "आधा"})
    assert [p["translated_text"] for p in out] == ["आधा", "two"]


def test_the_cloud_route_does_not_call_the_local_model():
    src = (Path(__file__).resolve().parents[1] / "web_app.py").read_text(encoding="utf-8")
    branch = src.split("missed_by_cloud: set = set()", 1)[1].split("run_translation_job(", 1)[0]
    assert "if cloud_result is not None:" in branch and "else:" in branch
