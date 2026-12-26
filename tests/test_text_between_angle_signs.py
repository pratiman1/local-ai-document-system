"""A second attempt keeps the text between "<" and ">", and symbols of the source need no second attempt."""

import threading
import time

from services.book_cost_budget import BookBudget
from services.budget_book_translator import BATCH_PAGES, translate_book_within_budget
from services.publishing_pipeline import _without_prompt_parts, run_literary_copy_editor_pass
from translation.script_guard import without_model_notes

SOURCE = "If a < b, the first set is smaller. The membrane is thin here. If c > d, the second set is larger."
DIRTY = "यदि a < b, तो पहला समुच्चय छोटा है। यहाँ membrane पतली है। यदि c > d, तो दूसरा समुच्चय बड़ा है।"
CLEAN = "यदि a < b, तो पहला समुच्चय छोटा है। यहाँ झिल्ली पतली है। यदि c > d, तो दूसरा समुच्चय बड़ा है।"


def _translate(source, answers):
    asked = []

    def model(payload):
        asked.append(payload["messages"][-1]["content"])
        return answers[min(len(asked), len(answers)) - 1]

    page = run_literary_copy_editor_pass(
        [{"page_number": 1, "original_text": source, "translated_text": ""}], source_lang="eng", target_lang="hin",
        mode="publisher_transcreation", model_name="m", transport_fn=model,
    )["pages"][0]
    return page["translated_text"], asked


def test_second_attempt_keeps_the_text_between_the_signs():
    text, asked = _translate(SOURCE, [DIRTY, CLEAN])
    assert text == CLEAN and len(asked) == 2


def test_repeated_parts_of_the_prompt_are_removed():
    assert _without_prompt_parts(f"<source_text>{SOURCE}</source_text>\n<page_to_polish>{CLEAN}</page_to_polish>") == CLEAN


def test_a_unit_of_the_source_asks_for_no_second_attempt():
    text = "झिल्ली केवल 5 nm मोटी है और प्रोटीन का भार 40 kDa है।"
    assert _translate("The membrane is only 5 nm thick and the protein weighs 40 kDa.", [text]) == (text, _ANY_ONE)


class _One:
    def __eq__(self, asked):
        return len(asked) == 1


_ANY_ONE = _One()


def test_remark_about_the_source_is_removed():
    assert without_model_notes("x = 0", "x = 0 (Note: Source says 0, but 1 is meant)") == "x = 0"
    kept = "देखें (Note 5 of the source)"
    assert without_model_notes("See (Note 5 of the source)", kept) == kept


def _book(parallel_groups, transport):
    pages = [
        {"page_number": n, "original_text": "The girls went to the old school.", "translated_text": ""}
        for n in range(1, 4 * BATCH_PAGES + 1)
    ]
    done = []
    result = translate_book_within_budget(
        pages, source_lang="eng", target_lang="hin", budget=BookBudget(0.0), transport_fn=transport, max_workers=2,
        parallel_groups=parallel_groups, spend_to_limit=False, on_pages_done=lambda _new, count: done.append(count),
    )
    return result["pages"], done


def test_groups_of_pages_are_translated_side_by_side():
    lock, now, most = threading.Lock(), [0], [0]

    def model(payload):
        with lock:
            now[0] += 1
            most[0] = max(most[0], now[0])
        time.sleep(0.005)
        with lock:
            now[0] -= 1
        return '{"corrections": [], "missing": []}' if "proofreader" in payload["messages"][0]["content"] else "लड़कियाँ पुराने स्कूल गईं।"

    pages, done = _book(4, model)
    assert [p["page_number"] for p in pages] == list(range(1, 4 * BATCH_PAGES + 1))
    assert all(p["translated_text"] and p.get("literary_polished") for p in pages)
    assert done == [BATCH_PAGES * n for n in (1, 2, 3, 4)] and most[0] > 2
