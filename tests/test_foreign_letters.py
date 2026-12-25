"""AI models sometimes put a word of a third language into a sentence. Such a page must not count as ready."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.book_quality_state import describe_open_pages, page_state
from services.publishing_pipeline import run_literary_copy_editor_pass
from translation.script_guard import has_invented_table, without_model_notes, words_in_foreign_letters

SOURCE = "The idea of the fort was born in 1756 and it still stands today."
DRAFT = "किले का विचार 1756 में आया और वह आज भी खड़ा है।"
SPOILED = "किले का アイडिया 1756 में आया और वह आज भी खड़ा है।"


def _polish(answers):
    page = {"page_number": 1, "original_text": SOURCE, "translated_text": DRAFT, "approved": True}
    replies, prompts = iter(answers), []

    def transport(payload):
        prompts.append(str(payload))
        return next(replies)

    result = run_literary_copy_editor_pass(
        [page], target_lang="hin", mode="publisher_transcreation", transport_fn=transport, source_lang="eng"
    )
    return result, prompts


def test_only_letters_of_a_third_script_are_foreign():
    text = "यह アイडिया, «США» और حتی शब्द; DNA, café, β-किरण, µ और ℓ ठीक हैं।"
    assert words_in_foreign_letters("", text, "hin") == ["アイडिया", "США", "حتی"]
    assert words_in_foreign_letters("The USSR was called СССР.", "СССР कहलाया", "hin") == []
    assert words_in_foreign_letters("", "دہلی में", "urd") == ["में"]
    assert words_in_foreign_letters("", "ఇది ఒక పుస్తకం।", "tel") == []


def test_page_with_a_foreign_word_is_translated_once_more():
    result, prompts = _polish([SPOILED, DRAFT])
    assert "アイडिया" in prompts[1]
    assert result["pages"][0]["translated_text"] == DRAFT
    assert page_state(result["pages"][0]) == "ok"


def test_page_that_keeps_the_foreign_word_stays_open():
    result, _ = _polish([SPOILED, SPOILED])
    page = result["pages"][0]
    assert page["foreign_words"] == ["アイडिया"] and result["human_review_pages"] == [1]
    assert "letters of another language" in describe_open_pages(result["book_quality"])


def test_notes_of_the_model_are_left_out():
    note = " (no stray English\u2014final only)"
    assert without_model_notes(SOURCE, DRAFT + note) == DRAFT
    assert without_model_notes(SOURCE, "किला [no Korean stray! rewrite] खड़ा है।") == "किला खड़ा है।"
    result, _ = _polish([DRAFT + note])
    assert result["pages"][0]["translated_text"] == DRAFT


def test_brackets_that_belong_to_the_book_stay():
    for text in ("(translated into English by A. Rao)", "(final draft, हिंदी output)", "(Oxford English Dictionary, 1989)"):
        assert without_model_notes("translated into English by A. Rao", text) == text


def test_page_is_kept_when_the_second_try_gets_no_answer():
    result, prompts = _polish([SPOILED])
    page = result["pages"][0]
    assert len(prompts) == 2 and page["translated_text"] == SPOILED and page["foreign_words"] == ["アイडिया"]


def test_page_with_leftover_english_is_still_proofread():
    from services.publishing_pipeline import _only_leftover_words

    assert _only_leftover_words("G10 leftover Latin: Colon")
    assert not _only_leftover_words("") and not _only_leftover_words("number_mismatch")
    assert not _only_leftover_words("G10 leftover Latin: Colon, number_mismatch")


def test_asterisks_of_a_chat_reply_are_left_out():
    assert without_model_notes("A list.", "* **पहला** शब्द\n*दूसरा* शब्द") == "पहला शब्द\nदूसरा शब्द"
    assert without_model_notes("A note* here.", "यहाँ टिप्पणी* है") == "यहाँ टिप्पणी* है"


def test_bold_marks_go_also_when_the_source_has_stars_of_its_own():
    source = "Table 3* Results\nIncome 0.45** 0.32**\n* p < .05"
    assert without_model_notes(source, "**आय** और (**कुल योग**) 0.45** 0.32**\n* p < .05") == (
        "आय और (कुल योग) 0.45** 0.32**\n* p < .05"
    )
    assert without_model_notes(source, "**तालिका 3*** परिणाम") == "तालिका 3* परिणाम"
    assert without_model_notes(source, r"| **कुल\*\*** | .45\* |") == "| कुल** | .45* |"
    statistics = "आय .999**\n** प < .05\nयोग** = 9.99 और ** प = 9.99"
    assert without_model_notes("Income .999**\n** p < .05", statistics) == statistics
    assert without_model_notes("A **bold** word*", "एक **मोटा** शब्द*") == "एक **मोटा** शब्द*"


def test_a_markdown_table_is_translated_again_and_otherwise_marked():
    source = "Item | Share\n\nFirst thing | 12\n\nSecond thing | 15"
    plain = "वस्तु | हिस्सा\n\nपहली चीज़ | 12\n\nदूसरी चीज़ | 15"
    markdown = "| वस्तु | हिस्सा |\n|---|---:|\n| पहली चीज़ | 12 | दूसरी चीज़ | 15 |"
    prompts = []

    def translate(*replies):
        def answer(payload):
            prompts.append(payload["messages"][1]["content"])
            return replies[min(len(prompts), len(replies)) - 1]

        prompts.clear()
        pages = [{"page_number": 1, "original_text": source, "translated_text": ""}]
        result = run_literary_copy_editor_pass(
            pages, target_lang="hin", source_lang="eng", mode="publisher_transcreation", transport_fn=answer
        )
        return result["pages"][0]

    assert not has_invented_table(source, plain) and has_invented_table(source, markdown)
    page = translate(markdown, plain)
    assert page["translated_text"] == plain and page_state(page) == "ok" and "Markdown table" in prompts[1]
    page = translate(markdown)
    assert page["translated_text"] and page_state(page) == "needs_review"
    assert page["manual_review_reason"] == "invented_table"
