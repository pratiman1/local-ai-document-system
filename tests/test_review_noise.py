"""Correct pages are not marked for review: running headers, symbols of science, and numbers a scan misread."""

import pytest

from exporters.universal_exact_exporter import translate_leftover_headers
from services.number_fidelity import compare_numbers
from translation.script_guard import check_strict_script_and_latin_purity, source_symbols

HEADER = "The Living River"


def _page(number, translated, header=HEADER, **more):
    return {"page_number": number, "original_text": f"{header}\n\nText {number}.\n\n{number}", "translated_text": translated, **more}


def test_header_gets_the_translation_of_the_other_pages():
    pages = [
        _page(1, "जीवित नदी\n\nपाठ।"),
        _page(2, "जीवित नदी\n\nपाठ।"),
        _page(3, "The Living River 3\n\nपाठ।"),
        _page(4, "4\n\nThe Living River\n\nपाठ The Living River।"),
        _page(5, "The Living River\n\nपाठ।", is_human_locked=True),
    ]
    assert translate_leftover_headers(pages, "hin", lambda _: pytest.fail("the book has the translation")) == 2
    assert pages[2]["translated_text"] == "जीवित नदी 3\n\nपाठ।"
    assert pages[3]["translated_text"] == "4\n\nजीवित नदी\n\nपाठ The Living River।"
    assert pages[4]["translated_text"].startswith(HEADER)


def test_header_without_any_translation_is_asked_for_once():
    pages, asked = [_page(n, f"{HEADER}\n\nपाठ।") for n in range(1, 6)], []
    assert translate_leftover_headers(pages, "hin", lambda text: asked.append(text) or "जीवित नदी") == 5
    assert asked == [HEADER]


@pytest.mark.parametrize("answer", ["", "The Living नदी"])
def test_header_stays_when_there_is_no_good_translation(answer):
    pages = [_page(n, f"{HEADER}\n\nपाठ।") for n in range(1, 6)]
    assert translate_leftover_headers(pages, "hin", lambda _: answer) == 0
    assert pages[0]["translated_text"].startswith(HEADER)


def test_a_line_of_two_pages_is_no_header():
    pages = [_page(1, f"{HEADER}\n\nपाठ।"), _page(2, f"{HEADER}\n\nपाठ।"), _page(3, "पाठ।", header="Other")]
    assert translate_leftover_headers(pages, "hin", lambda _: "जीवित नदी") == 0


def _open(source, translated):
    found = check_strict_script_and_latin_purity(translated, "hin", extra_latin_allow=source_symbols(source))
    return [hit["char"] for hit in found["foreign_chars"]] + found["latin_leftovers"]


def test_symbols_of_the_source_are_not_left_over():
    source = "Escherichia coli (E. coli) mRNA of 5 kDa and 3 nm (30 Å), with α-helix and NaCl."
    assert _open(source, "Escherichia coli का mRNA 5 kDa, 3 nm (30 Å), α-हेलिक्स, NaCl।") == []


def test_words_and_symbols_that_the_source_does_not_have_are_left_over():
    source = "Vitamin A. the membrane of Smith holds λόγος."
    assert _open(source, "membrane Smith the 5 kDa β") == ["β", "membrane", "Smith", "the", "kDa"]
    assert _open(source, "λόγος")


def test_numbers_that_a_scan_misread_are_the_same():
    assert compare_numbers("about l00 cells and 2l4 more", "लगभग 100 कोशिकाएँ और 214 अन्य") == ([], [])
    assert compare_numbers("complex 11/111 of the chain", "श्रृंखला का कॉम्प्लेक्स II/III") == ([], [])
    assert compare_numbers("about l00 cells", "लगभग 200 कोशिकाएँ") != ([], [])
    assert compare_numbers("a flask of 5l", "5 लीटर का फ्लास्क") == ([], [])
