"""The AI can only keep the paragraphs of a page when the text that it gets shows where they end."""

import pymupdf

from ocr.page_paragraphs import page_text_in_paragraphs
from services.page_break_sentences import sources_with_whole_sentences
from services.publishing_pipeline import run_literary_copy_editor_pass, with_paragraph_breaks

BODY = "The library of the town was opened by its readers and it still lends every book for free. "
SOURCE = "The Library\n\nThe library opened early.\n\nThe Readers\n\nThey came every day."
WHOLE = "पुस्तकालय\n\nपुस्तकालय जल्दी खुला।\n\nपाठक\n\nवे हर दिन आते थे।"


def _page():
    page = pymupdf.open().new_page(width=420, height=600)
    page.insert_text((40, 50), "12", fontsize=9)
    page.insert_text((40, 90), "The Library", fontsize=16)
    page.insert_textbox(pymupdf.Rect(40, 110, 380, 200), BODY * 3, fontsize=11)
    page.insert_textbox(pymupdf.Rect(40, 220, 380, 300), BODY * 2, fontsize=11)
    return page


def test_paragraphs_of_a_page_are_separated_and_unwrapped():
    page = _page()
    parts = page_text_in_paragraphs(page, page.get_text()).split("\n\n")
    assert parts == ["12", "The Library", (BODY * 3).strip(), (BODY * 2).strip()]


def test_header_and_footer_stand_at_the_ends_of_the_text_however_the_pdf_stores_them():
    page = pymupdf.open().new_page(width=420, height=600)
    page.insert_text((180, 560), "Printed in the town", fontsize=9)
    page.insert_textbox(pymupdf.Rect(40, 110, 380, 200), BODY * 3, fontsize=11)
    page.insert_textbox(pymupdf.Rect(40, 220, 380, 300), BODY * 2, fontsize=11)
    page.insert_text((180, 50), "Town Books", fontsize=9)
    parts = page_text_in_paragraphs(page, page.get_text()).split("\n\n")
    assert parts == ["Town Books", (BODY * 3).strip(), (BODY * 2).strip(), "Printed in the town"]


def test_rest_of_a_sentence_is_found_below_the_header():
    first = f"The Library\n\n{BODY * 2}and nobody knew who had"
    second = "Town Books\n\n13\n\nwritten the letter. The letter was old.\n\nAnother paragraph."
    texts = sources_with_whole_sentences([{"original_text": first}, {"original_text": second}])
    assert texts[0].endswith("nobody knew who had written the letter.")
    assert texts[1] == "Town Books\n\n13\n\nThe letter was old.\n\nAnother paragraph."


def _translate(answers):
    replies, prompts = iter(answers), []

    def transport(payload):
        prompts.append(str(payload))
        return next(replies)

    page = {"page_number": 20, "original_text": SOURCE, "translated_text": ""}
    result = run_literary_copy_editor_pass(
        [page], target_lang="hin", mode="publisher_transcreation", transport_fn=transport, source_lang="eng"
    )
    return result["pages"][0]["translated_text"], prompts


def test_page_in_one_block_is_translated_once_more():
    text, prompts = _translate([WHOLE.replace("\n\n", " "), WHOLE])
    assert text == WHOLE and "1 instead of 4" in prompts[1]


def test_first_answer_stays_when_the_second_is_no_better():
    joined = WHOLE.replace("\n\n", " ")
    text, prompts = _translate([joined, joined])
    assert text == joined and len(prompts) == 2


def test_single_lines_become_paragraphs():
    assert with_paragraph_breaks(SOURCE, WHOLE.replace("\n\n", "\n")) == WHOLE
    assert with_paragraph_breaks("One paragraph.", "एक\nदो") == "एक\nदो"
    text, prompts = _translate([WHOLE.replace("\n\n", "\n")])
    assert text == WHOLE and len(prompts) == 1


def test_word_with_two_hyphens_keeps_the_one_at_the_line_end():
    from ocr.paragraph_structure import _join_lines

    assert _join_lines(["the intellect-in-", "action of a reader"]) == "the intellect-in-action of a reader"
    assert _join_lines(["a well-known trans-", "lation"]) == "a well-known translation"
