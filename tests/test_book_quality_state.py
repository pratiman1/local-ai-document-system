"""A book whose polish failed must not look ready anywhere the score is shown."""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.book_quality_benchmark import run_book_deliverable_benchmark
from services.book_quality_state import describe_open_pages, open_page_numbers, page_state, summarize_book_quality
from services.file_naming import resolve_stage_token
from services.local_ai_formatter import compute_book_quality_scorecard, run_complete_book_ai_pipeline
from services.publishing_pipeline import apply_polish_result_to_payload, run_literary_copy_editor_pass
from services.studio_guided_assistant import build_book_publish_summary
from web.session_persistence import build_signoff_report_from_lang_bundle

SOURCE = "The fort was built in 1756 and it still stands today."
DRAFT = "किला 1756 में बनाया गया और वह आज भी खड़ा है।"
POLISHED = "यह किला 1756 में बना और आज भी शान से खड़ा है।"


def _pages(count, translated=DRAFT):
    return [{"page_number": n, "original_text": SOURCE, "translated_text": translated} for n in range(1, count + 1)]


def _no_balance(_payload):
    raise RuntimeError("HTTP 402 Payment Required")


def _polish(pages, reply, mode="publisher_transcreation"):
    return run_literary_copy_editor_pass(
        pages, target_lang="hin", mode=mode, transport_fn=reply if callable(reply) else lambda _p: reply, max_workers=1
    )


def _bundle(pages):
    return {
        "target_lang": "hin",
        "pages": pages,
        "step_translation_checked": True,
        "step_grammar_checked": True,
        "step_aligned_to_input": True,
        "step_human_polished": True,
        "proofreading_complete": True,
    }


def test_312_page_book_without_ai_balance_does_not_look_ready():
    result = _polish(_pages(312), _no_balance)

    assert result["polished_pages"] == 0
    assert result["text_readability_score"] >= 99  # what used to be shown as the book's score
    assert result["average_readability_score"] == 60
    assert result["flagged_pages"] == 312

    # The AI pipelines tick `approved` on every page, which must not hide the failure.
    bundle = _bundle([{**p, "approved": True} for p in result["pages"]])
    card = compute_book_quality_scorecard(bundle)
    assert card["human_readability"] == 60
    assert card["steps_done"]["humanize"] is False
    benchmark = run_book_deliverable_benchmark(bundle, use_ai_critic=False)
    assert benchmark["passed"] is False
    assert benchmark["overall_score"] < 85
    assert len(benchmark["flagged_page_numbers"]) == 312
    assert resolve_stage_token(bundle) != "HUMAN-CERTIFIED"
    assert build_book_publish_summary(bundle)["ready_for_final"] is False
    signoff = build_signoff_report_from_lang_bundle(bundle)
    assert signoff["signoff_ready"] is False
    assert signoff["average_fluency_score"] == 60


def test_fully_polished_book_is_ready():
    result = _polish(_pages(5), POLISHED)
    assert result["polished_pages"] == 5
    assert result["flagged_pages"] == 0
    assert result["average_readability_score"] == 100
    assert resolve_stage_token(_bundle(result["pages"])) == "HUMAN-CERTIFIED"


def test_one_open_page_keeps_a_long_book_below_ready():
    pages = _pages(200)
    pages[7]["needs_manual_review"] = True
    summary = summarize_book_quality(pages, [100] * 200)
    assert summary["open_pages"] == [8]
    assert summary["book_score"] == 84
    assert not summary["is_ready"]


@pytest.mark.parametrize("mode", ["all_pages", "smart_flagged", "publisher_transcreation"])
def test_polish_that_never_ran_is_counted(mode, monkeypatch):
    monkeypatch.setattr("services.publishing_pipeline.check_local_llm_health", lambda **_k: {"available": False})
    result = run_literary_copy_editor_pass(
        _pages(3, "किला defended fort kingdom 1756 में बनाया गया"), target_lang="hin", mode=mode, base_url="http://127.0.0.1:9"
    )
    assert result["llm_available"] is False
    assert result["book_quality"]["not_polished_pages"] == 3
    assert result["average_readability_score"] <= 75


def test_pages_beyond_the_smart_polish_limit_are_counted():
    result = run_literary_copy_editor_pass(
        _pages(4, "किला defended fort kingdom 1756 में बनाया गया"),
        target_lang="hin",
        mode="smart_flagged",
        max_polish_pages=1,
        transport_fn=lambda _p: DRAFT,
    )
    assert result["polished_pages"] == 1
    assert result["book_quality"]["not_polished_pages"] == 3


def test_score_saved_by_the_worker_is_replaced_after_the_later_polish():
    payload = {
        "pages": _pages(3),
        "step_human_polished": True,
        "publishing_quality": {"average_readability_score": 99.1, "polished_pages": 0, "flagged_pages": 0, "ocr_repairs": 4},
    }
    apply_polish_result_to_payload(payload, _polish(payload["pages"], _no_balance))
    assert payload["publishing_quality"]["average_readability_score"] == 60
    assert payload["publishing_quality"]["flagged_pages"] == 3
    assert payload["publishing_quality"]["ocr_repairs"] == 4
    assert payload["step_human_polished"] is False


def test_native_digits_no_longer_reject_a_polish_but_a_wrong_year_does():
    good = _polish(_pages(1), POLISHED.replace("1756", "१७५६"))
    assert good["polished_pages"] == 1 and good["flagged_pages"] == 0
    bad = _polish(_pages(1), POLISHED.replace("1756", "१७६५"))
    assert bad["polished_pages"] == 0
    assert bad["pages"][0]["manual_review_reason"] == "number_mismatch"
    assert bad["pages"][0]["translated_text"] == DRAFT


def test_a_page_with_a_wrong_number_is_translated_once_more_with_the_number_named():
    wrong, prompts = POLISHED.replace("1756", "1765"), []

    def answer(payload, replies):
        prompts.append(payload["messages"][1]["content"])
        return replies[min(len(prompts), len(replies)) - 1]

    fixed = _polish(_pages(1), lambda p: answer(p, [wrong, POLISHED]), mode="publisher_transcreation")["pages"][0]
    assert fixed["translated_text"] == POLISHED and page_state(fixed) == "ok"
    assert len(prompts) == 2 and "missing 1756" in prompts[1] and "missing 1756" not in prompts[0]

    prompts.clear()
    bad = _polish(_pages(1), lambda p: answer(p, [wrong]), mode="publisher_transcreation")["pages"][0]
    assert len(prompts) == 2
    assert bad["manual_review_reason"] == "number_mismatch" and "1756" in bad["number_problem"]


@pytest.mark.parametrize("mode", ["all_pages", "publisher_transcreation"])
def test_polish_may_not_invent_a_number(mode):
    result = _polish(_pages(1), POLISHED + " यहाँ 99 तोपें थीं।", mode=mode)
    assert result["pages"][0]["translated_text"] == DRAFT
    assert result["pages"][0]["needs_manual_review"] is True


def test_open_pages_close_after_a_successful_polish_or_a_human_decision():
    failed = _polish(_pages(3), _no_balance)["pages"]
    assert open_page_numbers(failed) == [1, 2, 3]

    failed[0]["review_approved"] = True
    failed[1]["is_human_locked"] = True
    assert open_page_numbers(failed) == [3]

    retried = _polish(failed, POLISHED)["pages"]
    assert open_page_numbers(retried) == []


def test_studio_run_polishes_open_pages_even_when_their_text_looks_clean():
    bundle = _bundle(_polish(_pages(2), _no_balance)["pages"])
    run_complete_book_ai_pipeline(bundle, transport_fn=lambda _p: POLISHED, skip_clean_pages=True)
    assert open_page_numbers(bundle["pages"]) == []
    assert compute_book_quality_scorecard(bundle)["human_readability"] >= 92


@pytest.mark.parametrize(
    "reason,expected",
    [
        ("Local LLM is disabled [cloud AI: HTTP 402 Payment Required]", "balance is empty"),
        ("cloud AI: Monthly AI budget limit ($5.00) reached for `ann`", "monthly AI budget was used up"),
        ("transport_error: TimeoutError", "did not give a usable answer"),
        ("number_mismatch", "changed or lost a number"),
    ],
)
def test_message_names_the_cause(reason, expected):
    pages = [{**p, "needs_manual_review": True, "manual_review_reason": reason} for p in _pages(4)]
    text = describe_open_pages(summarize_book_quality(pages))
    assert "not ready to publish" in text
    assert "4 of 4 pages" in text
    assert expected in text
