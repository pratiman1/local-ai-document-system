import pymupdf as fitz

from extractors.block_preparer import (
    PreparedBlock,
    _join_across_page_break,
    build_document_translation_units,
)


def _para(text, kind="paragraph"):
    return PreparedBlock(type=kind, text=text, page=2, bbox=[72, 72, 500, 200], font_size=11.0,
                         is_bold=False, order=1, is_translatable=True)


def test_only_the_rest_of_the_sentence_moves_back():
    last = _para("The council should improve")
    body = _para("environmental service for the people. Further local self govt. should work with them.")
    _join_across_page_break(last, [body], 1)
    assert last.text == "The council should improve environmental service for the people."
    assert body.text == "Further local self govt. should work with them."
    assert body.is_translatable


def test_abbreviation_does_not_end_the_sentence():
    last = _para("They asked the local self")
    body = _para("govt. should help. Officials agreed.")
    _join_across_page_break(last, [body], 1)
    assert last.text.endswith("govt. should help.")
    assert body.text == "Officials agreed."


def test_a_page_is_never_left_without_text():
    last = _para("The council should improve")
    body = _para("environmental service for the people of emerging India")
    _join_across_page_break(last, [body], 1)
    assert body.is_translatable
    assert last.text == "The council should improve"


def test_short_fragment_still_moves_when_the_page_has_more_text():
    last = _para("The council should improve")
    fragment, other = _para("environmental service."), _para("A new topic starts here.")
    _join_across_page_break(last, [fragment, other], 1)
    assert last.text.endswith("environmental service.")
    assert not fragment.is_translatable


def test_page_that_is_one_continued_paragraph_keeps_its_text():
    doc = fitz.open()
    for lines in (
        ["The council should improve"],
        ["environmental service for the people.", "A growing awareness must be created."],
    ):
        page = doc.new_page()
        for n, line in enumerate(lines):
            page.insert_text((72, 200 + 14 * n), line, fontsize=11)
    units = build_document_translation_units(doc)["pages"]
    second = " ".join(u["english_text"] for u in units["2"] if u["is_translatable"])
    assert "A growing awareness must be created." in second
