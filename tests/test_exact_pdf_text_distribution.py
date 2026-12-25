"""Page text shared across PDF regions must follow region size, or small regions render in tiny text."""

from __future__ import annotations

import pymupdf

from exporters.layout_math import _render_region_as_html_paragraphs
from exporters.universal_exact_exporter import _is_stacked_fraction, export_exact_pdf_copy
from exporters.text_sharing import split_text_by_region_size

SENTENCE = "यह एक वाक्य है।"


def test_share_follows_region_size():
    out = split_text_by_region_size([" ".join([SENTENCE] * 20)], ["x" * 100, "x" * 100, "x" * 800])
    assert [chunk.count("।") for chunk in out] == [2, 2, 16]


def test_extra_paragraphs_are_not_dumped_into_the_last_region():
    out = split_text_by_region_size([SENTENCE] * 10, ["x" * 500, "x" * 500])
    assert [chunk.count("।") for chunk in out] == [5, 5]


def test_nothing_is_lost_and_order_is_kept():
    paragraphs = [f"वाक्य {i} है।" for i in range(9)]
    out = split_text_by_region_size(paragraphs, ["x" * 10, "x" * 300, "x" * 40, "x" * 5])
    assert " ".join(out).split() == " ".join(paragraphs).split()
    assert all(out)


def test_fewer_sentences_than_regions_leaves_trailing_regions_empty():
    assert split_text_by_region_size([SENTENCE], ["a", "b", "c"]) == [SENTENCE, "", ""]


def test_headings_keep_their_place_when_the_page_text_lacks_the_header():
    long_sentence = "जो व्यक्ति सत्य की खोज करता है उसे पहले धैर्य सीखना चाहिए और हर उत्तर को ध्यान से समझना चाहिए।"
    body, longer = " ".join([long_sentence] * 2), " ".join([long_sentence] * 4)
    regions = ["THE RUNNING HEADER", "First heading", "x" * 190 + ".", "Second heading", "x" * 370 + "."]
    text = ["पहला शीर्षक", body, "दूसरा शीर्षक", longer]
    assert split_text_by_region_size(text, regions) == ["", *text]


def test_paragraph_split_across_two_boxes_is_divided_and_not_crammed_into_one():
    sentence = " ".join(["शब्द"] * 80)
    first, second = split_text_by_region_size([sentence], ["x" * 200, "x" * 200])
    assert f"{first} {second}" == sentence
    assert 150 < len(first) < 250


def test_region_without_letters_receives_no_page_text():
    doc = pymupdf.open()
    page = doc.new_page(width=432, height=648)
    page.insert_text((60, 100), "The principles of the law are explained here. " * 1, fontsize=10)
    page.insert_text((60, 200), "1 = 1/2 + 1/4 + 1/8 + 1/16", fontsize=10)
    page.insert_text((60, 300), "Jurists have interpreted them over time.", fontsize=10)
    source = doc.tobytes()

    result = export_exact_pdf_copy(
        source,
        translated_pages=[{"page_number": 1, "translated_text": " ".join([SENTENCE] * 6)}],
        target_lang="hin",
    )

    with pymupdf.open(stream=result["bytes"], filetype="pdf") as out:
        equation_band = out[0].get_text("text", clip=pymupdf.Rect(0, 185, 432, 210))
    assert "1/16" in equation_band
    assert "वाक्य" not in equation_band


def test_stacked_fraction_is_detected_only_with_a_rule_inside_it():
    region = {"bbox": [200, 300, 400, 380], "text": "There is no God\nbut God\n1\n2"}
    rule = {"kind": "vector_graphic", "bbox": [210, 330, 390, 332]}
    assert _is_stacked_fraction(region, [rule])
    assert not _is_stacked_fraction(region, [])
    prose = {"bbox": [200, 300, 400, 380], "text": "A heading\nand an ordinary sentence of running text here."}
    assert not _is_stacked_fraction(prose, [rule])


def test_a_page_marked_to_keep_stays_as_printed():
    doc = pymupdf.open()
    for text in ("The first chapter begins here.", "Published by Example House, New Delhi."):
        doc.new_page().insert_text((72, 100), text, fontsize=12)
    pages = [
        {"page_number": 1, "translated_text": SENTENCE},
        {"page_number": 2, "translated_text": SENTENCE, "keep_original": True},
    ]
    result = export_exact_pdf_copy(doc.tobytes(), translated_pages=pages, source_lang="eng", target_lang="hin")
    data = next(v for v in result.values() if isinstance(v, bytes) and v[:4] == b"%PDF")
    with pymupdf.open(stream=data, filetype="pdf") as out:
        assert "first chapter" not in out[0].get_text()
        assert out[1].get_text().split() == "Published by Example House, New Delhi.".split()
    assert 2 not in result["truncated_pages"]


def test_a_reference_on_its_own_line_joins_the_text_of_a_one_line_box():
    page = pymupdf.open().new_page()
    drawn = _render_region_as_html_paragraphs(
        page, [72, 90, 450, 106], "Read in the name of your Lord.\n(96:5)", source_paragraphs=None,
        font_size=11.0, bold=False, color_rgb=[0, 0, 0], target_lang="hin", alignment="left",
    )
    words = {word[4]: round(word[3]) for word in page.get_text("words")}
    assert drawn and words["(96:5)"] == words["Read"]
