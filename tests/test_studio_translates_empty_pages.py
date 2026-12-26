"""The Studio translates pages that were left without a translation, and says so when one stays empty."""

import json
import time

import pytest

from services.background_job_runner import BackgroundJobRunner, _untranslated_notice
from services.book_quality_state import is_untranslated, page_state
from services.budget_book_translator import translate_empty_pages
from services.local_ai_formatter import run_complete_book_ai_pipeline
from services.studio_background_pipeline import launch_studio_ai_background_job
from services.thread_manager import ThreadMonitorRegistry

SOURCE = "In 1995 the girls went to the old school. They read many books there."
GOOD = "1995 में लड़कियाँ पुराने स्कूल गईं। उन्होंने वहाँ कई किताबें पढ़ीं।"


def _pages():
    return [
        {"page_number": 1, "original_text": SOURCE, "translated_text": GOOD},
        {"page_number": 2, "original_text": SOURCE.replace("girls", "boys"), "translated_text": "",
         "needs_manual_review": True, "manual_review_reason": "number_mismatch", "proofread_status": "proofread"},
        {"page_number": 3, "original_text": SOURCE, "translated_text": "", "is_human_locked": True},
    ]


class _Ai:
    def __init__(self, answer=GOOD):
        self.answer, self.requests = answer, []

    def __call__(self, payload):
        self.requests.append(payload["messages"][1]["content"])
        if "proofreader" in payload["messages"][0]["content"]:
            return json.dumps({"corrections": [], "missing": []})
        return self.answer


def test_only_the_empty_page_is_translated():
    pages, ai = _pages(), _Ai()
    before = [dict(p) for p in pages]
    assert translate_empty_pages(pages, source_lang="eng", target_lang="hin", transport_fn=ai) == [2]
    assert pages[1]["translated_text"] == GOOD and page_state(pages[1]) == "ok"
    assert pages[0] == before[0] and pages[2] == before[2]
    assert ai.requests and all("boys" in r for r in ai.requests)


def test_page_that_the_ai_does_not_translate_is_left_as_it_was():
    def no_answer(_payload):
        raise OSError("no service")

    pages = _pages()
    assert translate_empty_pages(pages, source_lang="eng", target_lang="hin", transport_fn=no_answer) == []
    assert pages == _pages()


def test_book_without_empty_pages_asks_nothing():
    ai = _Ai()
    assert translate_empty_pages(_pages()[:1], source_lang="eng", target_lang="hin", transport_fn=ai) == []
    assert ai.requests == []


def test_an_empty_page_is_not_approved_and_is_named_at_the_end():
    bundle = {"target_lang": "hin", "pages": _pages()[:2]}
    run_complete_book_ai_pipeline(bundle, transport_fn=lambda _p: GOOD)
    assert [p["approved"] for p in bundle["pages"]] == [True, False]
    assert "not translated: page 2." in _untranslated_notice(bundle)


@pytest.mark.parametrize("answer, still_empty", [(GOOD, False), ("This is English, not Hindi at all.", True)])
def test_studio_job(tmp_path, answer, still_empty):
    runner = BackgroundJobRunner(store_dir=tmp_path / "store")
    job = launch_studio_ai_background_job(
        bg_runner=runner, thread_registry=ThreadMonitorRegistry(), tenant_id="t", user_id="u",
        active_bundle={"source_lang": "eng", "target_lang": "hin", "pages": _pages()[:2]},
        action="all4", target_lang="hin", transport_fn=_Ai(answer),
    )
    for _ in range(200):
        snap = runner.get_job("t", job, user_id="u")
        if snap["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)
    assert snap["status"] == "completed"
    assert is_untranslated(snap["result_bundle"]["pages"][1]) is still_empty
    assert ("not translated: page 2." in snap["message"]) is still_empty
    assert ("first time: page 2" in snap["result_bundle"]["studio_ai_job_result"]["detail"]) is not still_empty
