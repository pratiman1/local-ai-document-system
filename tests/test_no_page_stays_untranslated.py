"""A translation with one wrong number is kept for review instead of leaving the page in the source language."""

import json

from services.ai_model_catalog import DEFAULT_FRONTIER_LITERARY_MODEL
from services.background_job_runner import _untranslated_notice
from services.book_cost_budget import BookBudget
from services.book_quality_state import describe_open_pages, page_list, page_state, summarize_book_quality
from services.budget_book_translator import translate_book_within_budget

SOURCE = "In 1995 the girls went to the old school. They read many books there."
GOOD = "1995 में लड़कियाँ पुराने स्कूल गईं। उन्होंने वहाँ कई किताबें पढ़ीं।"
WRONG = GOOD.replace("1995", "1959")


def _translate(answer, count=1, on_pages_done=None):
    def transport(payload):
        if "proofreader" in payload["messages"][0]["content"]:
            return json.dumps({"corrections": [], "missing": []})
        return answer(payload)

    pages = [{"page_number": n, "original_text": SOURCE, "translated_text": ""} for n in range(1, count + 1)]
    return translate_book_within_budget(
        pages, source_lang="eng", target_lang="hin", budget=BookBudget(1.0), transport_fn=transport,
        stronger_model=DEFAULT_FRONTIER_LITERARY_MODEL, on_pages_done=on_pages_done,
    )


def test_page_whose_number_stays_wrong_keeps_its_translation_and_stays_open():
    streamed = []
    result = _translate(lambda _p: WRONG, on_pages_done=lambda pages, _done: streamed.extend(dict(p) for p in pages))
    [page] = result["pages"]

    assert page["translated_text"] == WRONG
    assert page_state(page) == "needs_review" and page["manual_review_reason"] == "kept_with_wrong_number"
    assert "1995" in page["number_problem"] and "rejected_text" not in page
    assert "number" in describe_open_pages(result["book_quality"])
    # An interrupted book must not take the page for finished.
    assert streamed[0]["translated_text"] == ""


def test_stronger_model_still_replaces_a_page_with_a_wrong_number():
    result = _translate(lambda p: GOOD if p["model"] == DEFAULT_FRONTIER_LITERARY_MODEL else WRONG)
    [page] = result["pages"]
    assert page["translated_text"] == GOOD and page_state(page) == "ok" and "rejected_text" not in page


def test_unusable_text_is_not_kept():
    [page] = _translate(lambda _p: "This is not Hindi at all, it is English text.")["pages"]
    assert page["translated_text"] == ""


def test_book_with_an_empty_page_is_open_and_says_which():
    pages = [
        {"page_number": 1, "original_text": SOURCE, "translated_text": GOOD},
        {"page_number": 2, "original_text": SOURCE, "translated_text": ""},
        {"page_number": 3, "original_text": "17", "translated_text": ""},
        {"page_number": 4, "original_text": SOURCE, "translated_text": "", "keep_original": True},
    ]
    summary = summarize_book_quality(pages)
    assert summary["open_pages"] == summary["untranslated_pages"] == [2]
    assert "Not translated yet: page 2." in describe_open_pages(summary)

    assert "not translated: page 2." in _untranslated_notice({"languages": {"hin": {"pages": pages}}})
    assert _untranslated_notice({"languages": {"hin": {"pages": pages[:1]}}}) == ""
    assert _untranslated_notice(None) == ""


def test_page_list():
    assert page_list([4, 5, 198]) == "pages 4, 5 and 198"
    assert page_list(list(range(1, 16))).endswith("12 and 3 more")
