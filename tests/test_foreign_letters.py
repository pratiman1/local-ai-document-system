"""AI models sometimes put a word of a third language into a sentence. Such a page must not count as ready."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.book_quality_state import describe_open_pages, page_state
from services.publishing_pipeline import run_literary_copy_editor_pass
from translation.script_guard import words_in_foreign_letters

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
