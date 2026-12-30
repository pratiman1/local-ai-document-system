"""A formula has nothing to translate. It stays on the page as printed, and only the words go to the AI."""

import pymupdf
import pytest

from exporters.universal_exact_exporter import _without_formula_lines, export_exact_pdf_copy
from extractors.formulas import _is_loose_sign, readable_signs, split_formulas, with_readable_signs
from extractors.index_pages import read_index_page
from ocr.hybrid_page_router import extract_digital_page_layout
from ocr.page_paragraphs import page_text_in_paragraphs
from tests.formula_page import FOURIER, JOINED, MATRIX, TRANSFORM, blocks_of, pdf_of


def _words(blocks):
    return [" ".join("".join(s["text"] for s in ln["spans"]) for ln in b["lines"]) for b in blocks]


@pytest.mark.parametrize("page, prose", [(FOURIER, 2), (MATRIX, 2), (JOINED, 1), (TRANSFORM, 1)])
def test_only_the_paragraphs_are_left(page, prose):
    left, formulas = split_formulas(blocks_of(page))
    assert len(left) == prose and all(len(text) > 60 for text in _words(left)), _words(left)
    assert formulas and all(f["bbox"][3] - f["bbox"][1] < 80 for f in formulas)


def test_a_paragraph_loses_the_signs_that_share_its_block():
    left, _ = split_formulas(blocks_of(JOINED))
    assert _words(left)[0].startswith("Substituting") and left[0]["bbox"][1] == 441.2


def _block(rows):
    lines = [
        {"bbox": (x, y, x + 6.0 * len(t), y + 12.0), "dir": (1.0, 0.0), "spans": [{"text": t, "size": 10.0, "font": "F"}]}
        for x, y, t in rows
    ]
    return {"type": 0, "bbox": (0, 0, 500, 500), "lines": lines}


@pytest.mark.parametrize("rows", [
    # a table of figures, with a sign in one heading
    [(72, 100, "Year"), (150, 100, "n = 20"), (230, 100, "n"), *[(x, y, "12.5") for y in (114, 128, 142, 156) for x in (72, 150, 230)]],
    # a list with bullets of the Symbol font
    [(72, y, "\uf0b7") for y in (100, 114, 128)] + [(90, y, "The first thing to remember") for y in (100, 114, 128)],
    # numbers of a list, a page number, the letter of an index
    [(72, 100, "1."), (72, 114, "2."), (72, 128, "3."), (300, 700, "142"), (72, 300, "B")],
    [(72, 100, "p < 0.05"), (72, 300, "E = mass")],
])  # fmt: skip
def test_tables_and_lists_are_no_formulas(rows):
    blocks = [_block(rows)]
    assert split_formulas(blocks) == (blocks, [])


def test_a_formula_on_one_line_stays_too():
    left, formulas = split_formulas([_block([(72, 100, "y = 2x + 1"), (72, 160, "is the line that we are looking for")])])
    assert [f["text"] for f in formulas] == ["y = 2x + 1"] and len(left) == 1


def test_a_page_of_formulas_is_no_index():
    page = pymupdf.open(stream=pdf_of(TRANSFORM), filetype="pdf")[0]
    assert read_index_page(page.get_text("dict")) is None


def test_signs_of_the_symbol_font_become_letters_that_every_font_has():
    assert readable_signs("0 \uf0a3 x \uf0a3 L") == "0 ≤ x ≤ L" and readable_signs("\uf0b7") == "\uf0b7"


def test_the_ai_gets_only_the_words():
    page = pymupdf.open(stream=pdf_of(FOURIER), filetype="pdf")[0]
    parts = page_text_in_paragraphs(page, page.get_text()).split("\n\n")
    assert len(parts) == 2 and parts[0].startswith("Note that") and parts[1].startswith("Finally")


def _ink(page, box):
    return page.get_pixmap(clip=pymupdf.Rect(box), dpi=100, alpha=False).samples


@pytest.mark.parametrize("source", [FOURIER, MATRIX])
def test_the_formula_looks_the_same_in_the_finished_pdf(source):
    data = pdf_of(source)
    printed = pymupdf.open(stream=data, filetype="pdf")
    formula = next(g for g in extract_digital_page_layout(printed[0], 1)["graphics"] if g["kind"] == "formula")
    text = "यह पहला अनुच्छेद है जो समीकरण के ऊपर छपा हुआ है और कई शब्दों का है।\n\nयह दूसरा अनुच्छेद है जो समीकरण के नीचे छपा हुआ है।"
    pages = [{"page_number": 1, "original_text": "", "translated_text": text}]
    result = export_exact_pdf_copy(data, translated_pages=pages, source_lang="eng", target_lang="hin")
    finished = pymupdf.open(stream=result["bytes"], filetype="pdf")
    assert _ink(finished[0], formula["bbox"]) == _ink(printed[0], formula["bbox"])
    # Above and below the formula stand the two paragraphs, in a size that can be read.
    assert not result["very_small_type_pages"] and not result["missing_text_pages"]
    assert not result["table_mismatch_pages"] and not result["unsorted_index_pages"]


def test_small_figures_keep_their_place():
    def span(text, size=11.0, y=100.0):
        return {"text": text, "size": size, "origin": (0, y), "font": "F"}

    spans = [span("where 1+x"), span("2", 7.0, 95.0), span(" and y"), span("1", 7.0, 103.0), span("(t) for 10"), span("5", 7.0, 95.0),
             span(" readers"), span("12", 7.0, 95.0)]  # fmt: skip
    line = with_readable_signs([{"type": 0, "lines": [{"spans": spans}]}])[0]["lines"][0]
    assert "".join(s["text"] for s in line["spans"]) == "where 1+x² and y₁(t) for 10⁵ readers12"


def test_signs_and_small_figures_reach_the_finished_pdf():
    doc = pymupdf.open()
    doc.new_page(width=420, height=300).insert_textbox(
        pymupdf.Rect(40, 60, 380, 200), "The solution is found for all values of the variable between zero and the end. " * 2, fontsize=11
    )
    text = "हल सभी मानों 0 ≤ x ≤ L के लिए मिलता है, जहाँ y₁(t) और x² + 10⁵ → ∞ दिए हुए हैं, और यही हल अंत तक सही रहता है।"
    result = export_exact_pdf_copy(
        doc.tobytes(), translated_pages=[{"page_number": 1, "original_text": "", "translated_text": text}],
        source_lang="eng", target_lang="hin",
    )  # fmt: skip
    page = pymupdf.open(stream=result["bytes"], filetype="pdf")[0]
    assert all(sign in page.get_text() for sign in "≤₁²⁵→∞")


def test_an_older_translation_does_not_print_the_formula_twice():
    data = pdf_of(FOURIER)
    text = "यह पहला अनुच्छेद है जो समीकरण के ऊपर है।\n\ng ( x ) =\n\nB sin\nn=1\n\nयह दूसरा अनुच्छेद है जो समीकरण के नीचे है।"
    pages = [{"page_number": 1, "original_text": "", "translated_text": text}]
    result = export_exact_pdf_copy(data, translated_pages=pages, source_lang="eng", target_lang="hin")
    drawn = "\n".join(result["translated_regions"].values())
    assert "अनुच्छेद" in drawn and "sin" not in drawn and "g ( x )" not in drawn


def test_a_real_table_with_a_few_equations_stays_a_table():
    rows = [
        ("Bond", "Bonds broken", "Bond", "Bonds formed"), ("C-H (4)", "4 × 413", "C = O (4)", "4 × 799"),
        ("O = O (2.5)", "2.5 × 494", "O-H (6)", "6 × 463"), ("Hydrogen", "1652 joules", "Oxygen", "3196 joules"),
        ("Total energy", "2887 joules", "Total energy", "5974 joules"),
    ]  # fmt: skip
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    for y, row in zip(range(100, 200, 16), rows):
        for x, cell in zip((72, 190, 310, 430), row):
            page.insert_text((x, y), cell, fontsize=10)
    layout = extract_digital_page_layout(page, 1)
    assert not [g for g in layout["graphics"] if g["kind"] == "formula"]
    assert sum("table_row" in r for r in layout["text_regions"]) == 20


def test_a_sentence_with_an_equation_goes_to_the_ai():
    page = pymupdf.open().new_page(width=612, height=792)
    page.insert_text((72, 100), "The roots of this are x = 4 + i. The general solution is", fontsize=11)
    page.insert_text((72, 200), "Note that x = 1/2 ± 3", fontsize=11)
    layout = extract_digital_page_layout(page, 1)
    assert [r["text"][:8] for r in layout["text_regions"]] == ["The root", "Note tha"]


def test_numerators_and_loose_signs_belong_to_the_formula():
    rows = [(100, 300, "y"), (110, 300, "\uf03d"), (122, 300, "3x"), (122, 288, "1"), (124, 311, "s"), (300, 420, "n"), (72, 500, "b.")]
    left, formulas = split_formulas([_block(rows)])
    assert _words(left) == ["b."] and len(formulas) == 2


def test_signs_on_the_line_of_a_sentence_belong_to_the_sentence():
    rows = [
        (72, 100, "The values"), (136, 100, "y"), (145, 100, "\uf03d"), (154, 100, "u"), (163, 100, "and"), (184, 100, "x"),
        (192, 100, "are given here."), (72, 115, "Both follow from the first equation."),
        (200, 160, "y"), (210, 160, "\uf03d"), (222, 160, "x"),
    ]  # fmt: skip
    left, formulas = split_formulas([_block(rows)])
    assert _words(left) == ["The values y \uf03d u and x are given here. Both follow from the first equation."]
    assert [f["text"] for f in formulas] == ["y = x"]


def test_a_fraction_in_a_sentence_stays_as_printed():
    rows = [(72, 100, "The value"), (130, 100, "y"), (140, 100, "\uf03d"), (152, 93, "1"), (152, 106, "2"), (166, 100, "is given.")]
    left, formulas = split_formulas([_block(rows)])
    assert _words(left) == ["The value is given."] and len(formulas) == 1 and len(formulas[0]["pieces"]) == 4


def test_short_names_of_variables_are_no_words():
    rows = [(72, 100, "f"), (82, 100, "\uf03d"), (94, 100, "sin(at)"), (140, 100, "+ cos(an)"), (72, 200, "As"), (72, 300, "3.")]
    left, formulas = split_formulas([_block(rows)])
    assert _words(left) == ["As 3."] and "sin(at)" in formulas[0]["text"]


def test_the_number_of_an_item_stays_text():
    rows = [(72, 100, "3."), (92, 100, "y"), (102, 100, "\uf03d"), (114, 100, "x")]
    left, formulas = split_formulas([_block(rows)])
    assert _words(left) == ["3."] and len(formulas) == 1


def test_a_paragraph_ends_where_a_formula_stands():
    rows = [(72, 100, "The first part of the text stands here,"), (120, 130, "y"), (130, 130, "\uf03d"), (142, 130, "x"),
            (72, 160, "and the second part follows below.")]  # fmt: skip
    left, _ = split_formulas([_block(rows)])
    assert _words(left) == ["The first part of the text stands here,", "and the second part follows below."]


def _signs(page, box):
    area = pymupdf.Rect(box)
    chars = [c for b in page.get_text("rawdict")["blocks"] for ln in b.get("lines", []) for s in ln["spans"] for c in s["chars"]]
    return sorted((c["c"], round(c["origin"][0]), round(c["origin"][1])) for c in chars if pymupdf.Point(c["origin"]) in area)


def test_no_sign_is_erased_with_the_sentence_beside_it():
    doc = pymupdf.open()
    page = doc.new_page(width=420, height=300)
    # Written in this order the PDF holds the signs as lines of their own.
    page.insert_text((60, 100), "The value of the whole sum is", fontsize=11)
    page.insert_text((60, 115), "and the next line of the paragraph runs below the fraction, close to it.", fontsize=11)
    page.insert_text((250, 100), "for all readers of this book", fontsize=11)
    page.insert_text((236, 107), "b", fontsize=11, fontname="tiit")
    page.insert_text((215, 100), "y =", fontsize=11, fontname="tiit")
    page.insert_text((236, 93), "a", fontsize=11, fontname="tiit")
    data = doc.tobytes()
    formulas = [g for g in extract_digital_page_layout(page, 1)["graphics"] if g["kind"] == "formula"]
    assert formulas
    text = "पूरे योग का मान सभी पाठकों के लिए दिया गया है और अनुच्छेद नीचे चलता है।"
    result = export_exact_pdf_copy(
        data, translated_pages=[{"page_number": 1, "original_text": "", "translated_text": text}], source_lang="eng", target_lang="hin"
    )
    finished = pymupdf.open(stream=result["bytes"], filetype="pdf")[0]
    for formula in formulas:
        for piece in formula["pieces"]:
            assert set(_signs(page, piece)) <= set(_signs(finished, piece))
    assert "paragraph" not in finished.get_text() and "sentence" not in finished.get_text()


def test_figures_of_an_older_translation_go_and_table_figures_stay():
    text = "7\nपहला अनुच्छेद\n1\n2\n\uf03d\n\uf0e6\ny \uf03d x + 1\n12.5\n21\nदूसरा अनुच्छेद"
    kept = _without_formula_lines(text, ["y = x + 1", "2 . 5"], [{"text": "12.5"}])
    assert kept.split("\n") == ["7", "पहला अनुच्छेद", "12.5", "दूसरा अनुच्छेद"]


def test_an_equation_that_is_not_printed_as_a_formula_stays():
    text = "पहला अनुच्छेद\nx = y + 11\n2x = 1 + y\nदूसरा अनुच्छेद"
    kept = _without_formula_lines(text, ["y = x + 1", "2 x = 1 + y"], [{"text": "(3) 2x = 1 + y"}])
    assert kept == text


def test_an_equation_with_small_figures_stays():
    text = "पहला अनुच्छेद\nH2O + H2O = H3O+ (aq)\nदूसरा अनुच्छेद"
    assert _without_formula_lines(text, ["2 H 2 O + H 3 O + a q = O"], [{"text": "H₂O + H₂O = H₃O⁺ (aq)"}]) == text


def test_a_variable_that_looks_like_a_word_stays_in_its_function():
    rows = [(72, 100, "f"), (82, 100, "\uf03d"), (94, 100, "sin("), (119, 100, "at dt"), (150, 100, ")"), (72, 200, "at")]
    left, formulas = split_formulas([_block(rows)])
    assert _words(left) == ["at"] and "at dt" in formulas[0]["text"]


def test_a_lone_word_does_not_draw_a_formula_into_a_sentence():
    rows = [(72, 100, "y"), (82, 100, "\uf03d"), (94, 100, "x"), (105, 100, "and"), (126, 100, "0"), (136, 100, "\uf0a3"), (148, 100, "x")]
    left, formulas = split_formulas([_block(rows)])
    assert _words(left) == ["and"] and sum(len(f["pieces"]) for f in formulas) == 6


def test_variables_that_look_like_a_word_do_not_part_an_equation():
    rows = [(72, 100, "ay"), (87, 100, "+"), (96, 100, "by"), (111, 100, "+ cy = 0"), (72, 200, "y"), (82, 200, "\uf03d"), (94, 200, "x")]
    left, _ = split_formulas([_block(rows)])
    assert _words(left) == ["ay + by + cy = 0"]


def test_the_arrow_of_a_vector_does_not_make_a_sign_too_long():
    assert _is_loose_sign("e\uf06c\uf068\uf072") and not _is_loose_sign("\uf0b7 a b c")


def test_the_next_cell_of_a_table_is_no_part_of_a_sentence():
    rows = [(72, 100, "Bond energy"), (147, 100, "x \uf03d 2"), (72, 130, "Unit cost"), (127, 130, "153"), (72, 200, "y"), (82, 200, "\uf03d"), (94, 200, "x")]
    left, _ = split_formulas([_block(rows)])
    texts = [t for b in left for t in ("".join(s["text"] for s in ln["spans"]) for ln in b["lines"])]
    assert "Bond energy" in texts and "Unit cost" in texts
