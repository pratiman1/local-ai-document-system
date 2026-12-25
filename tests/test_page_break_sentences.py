"""A sentence that runs over a page break is translated once, on the page where it begins. All replies are mocked."""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.book_cost_budget import BookBudget
from services.budget_book_translator import translate_book_within_budget
from services.page_break_sentences import sources_with_whole_sentences
from services.publishing_pipeline import extract_book_bible_entities

BEGINNING = "The gardeners were tired. At noon they all went home because the heat was"
REST = "far too strong for them."
NEXT = "In the evening they came back."


def _pages(*texts):
    return [{"page_number": n, "original_text": text, "translated_text": ""} for n, text in enumerate(texts, start=1)]


@pytest.mark.parametrize("header", ["", "27\n", "The Old Garden\n27\n"])
def test_the_rest_of_a_sentence_moves_to_the_page_where_it_began(header):
    first, second = sources_with_whole_sentences(_pages(BEGINNING, f"{header}{REST} {NEXT}"))
    assert first == f"{BEGINNING}\n{REST}"
    assert second == header + NEXT


@pytest.mark.parametrize(
    "first,second",
    [
        (BEGINNING + " strong.", f"{REST} {NEXT}"),  # the sentence is complete
        ("Contents", f"{REST} {NEXT}"),  # a heading, not a sentence
        (BEGINNING, NEXT),  # the next page starts a new sentence
        (BEGINNING, REST),  # nothing would be left on the next page
        (BEGINNING, "x" * 800 + f". {NEXT}"),  # too long to be the rest of a sentence
    ],
)
def test_other_page_breaks_stay_as_they_are(first, second):
    assert sources_with_whole_sentences(_pages(first, second)) == [first, second]


def test_a_title_is_not_the_end_of_a_sentence_and_locked_pages_keep_their_text():
    rest = "opened by Dr. Rao last year."
    assert sources_with_whole_sentences(_pages(BEGINNING, f"{rest} {NEXT}"))[1] == NEXT
    locked = _pages(BEGINNING, f"{rest} {NEXT}")
    locked[0]["is_human_locked"] = True
    assert sources_with_whole_sentences(locked) == [p["original_text"] for p in locked]


def test_a_compound_word_split_over_two_lines_keeps_its_first_half():
    assert sources_with_whole_sentences(_pages("the rules of non-\nWestern countries."))[0] == "the rules of non-Western countries."


def test_the_whole_sentence_is_sent_once_and_the_pages_keep_their_own_source():
    sent = []

    def model(payload):
        if "proofreader" in payload["messages"][0]["content"]:
            return '{"corrections": [], "missing": [], "naturalness": 5}'
        sent.append(payload["messages"][1]["content"].split("<source_text>")[1].split("</source_text>")[0].strip())
        return "माली थक गए थे और दोपहर में सब घर चले गए। शाम को वे फिर लौट आए।"

    pages = _pages(BEGINNING, f"{REST} {NEXT}")
    result = translate_book_within_budget(
        pages, source_lang="eng", target_lang="hin", budget=BookBudget(1.0), stronger_model="", transport_fn=model
    )
    assert sorted(sent) == sorted([f"{BEGINNING}\n{REST}", NEXT])
    assert [p["original_text"] for p in result["pages"]] == [p["original_text"] for p in pages]


def test_ordinary_words_at_the_start_of_sentences_are_not_names():
    text = "People came. People sang. Mohan met people there, and people met Mohan. Some people left."
    assert [e["term"] for e in extract_book_bible_entities(_pages(text))] == ["Mohan"]


@pytest.mark.parametrize("header", ["The Old Garden 27\n\n", "27 The Old Garden\n\n", "27\n\nThe Old Garden\n\n", "The Old Garden\n\n"])
def test_a_title_in_one_line_does_not_hide_the_rest_of_the_sentence(header):
    first, second = sources_with_whole_sentences(_pages("The Old Garden\n\n" + BEGINNING, f"{header}{REST}\n\n{NEXT}\n\nMore."))
    assert first.endswith(f"{BEGINNING} {REST}") and second == f"{header}{NEXT}\n\nMore."


def test_a_number_moves_with_its_sentence():
    first, second = sources_with_whole_sentences(_pages(BEGINNING, f"above 40 degrees on 6 Nov. 1951. {NEXT}"))
    assert first.endswith("above 40 degrees on 6 Nov. 1951.") and second == NEXT


def test_a_word_cut_by_the_page_break_is_made_whole():
    first, second = sources_with_whole_sentences(_pages(BEGINNING + " unbear-", f"able that day. {NEXT}"))
    assert first.endswith("was unbearable that day.") and second == NEXT
    long_rest = "and so on " * 80 + f"it went. {NEXT}"
    first, second = sources_with_whole_sentences(_pages(BEGINNING + " unbear-", f"able {long_rest}"))
    assert first.endswith("was unbearable") and second == long_rest


def test_a_colon_before_a_new_paragraph_ends_the_rest_and_the_number_of_the_next_item_stays():
    first, second = sources_with_whole_sentences(_pages(BEGINNING, f"above what is said here:\n\n{NEXT}"))
    assert first.endswith("above what is said here:") and second == NEXT
    first, second = sources_with_whole_sentences(_pages(BEGINNING, "too strong (at noon); 2. The rain came later. It stayed."))
    assert first.endswith("too strong (at noon);") and second.startswith("2. The rain")
