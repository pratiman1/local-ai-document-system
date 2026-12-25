"""Translated page text finds its regions by order, numbers and paragraph ends, and pages keep their first lines."""

from __future__ import annotations

import pymupdf
import pytest

from exporters.page_openings import _cut_before, _pause_after, _without_repeated_end, _word_weights, restore_page_openings
from exporters.text_sharing import align_with_regions, share_among_regions, share_table_rows, split_text_by_region_size
from extractors.block_preparer import build_document_translation_units
from extractors.table_cells import TABLE_ROW

BODY = "The old library had three rooms, and in each of them a lamp was burning until the last reader went home."
BODY_HI = "पुराने पुस्तकालय में तीन कमरे थे और हर कमरे में अंतिम पाठक के घर जाने तक एक दीपक जलता रहता था।"
OPEN = "The keeper of the lamps walked slowly along the shelves every evening, and when the last bell had rung he"
REST = "closed the heavy doors behind him and carried the keys up to the small room under the roof of the tower."
OPEN_HI = "दीपकों का रखवाला हर शाम अलमारियों के साथ धीरे धीरे चलता था और जब अंतिम घंटी बज चुकी होती तब वह"
REST_HI = "अपने पीछे भारी दरवाजे बंद करके चाबियाँ मीनार की छत के नीचे वाले छोटे कमरे तक ले जाता था।"


def _region(name, text, y, x0=60, x1=380, **more):
    return {"region_id": name, "text": text, "bbox": [x0, y, x1, y + 12], "font_size": 11.0, **more}


def test_narrow_headings_saved_at_the_page_end_return_to_their_place():
    regions = [
        _region("a", " ".join([BODY] * 3), 100),
        _region("h1", "Reading rooms", 180, x1=140),
        _region("b", " ".join([BODY] * 4), 200),
        _region("h2", "Lamps", 300, x1=100),
        _region("c", " ".join([BODY] * 2), 320),
    ]
    blocks = [[" ".join([BODY_HI] * n)] for n in (3, 4, 2)] + [["वाचनालय कक्ष"], ["दीपक"]]

    shares, _ = align_with_regions(blocks, regions)

    assert shares["h1"] == "वाचनालय कक्ष" and shares["h2"] == "दीपक"
    assert [shares[k].count("।") for k in "abc"] == [3, 4, 2]


def test_a_paragraph_does_not_swallow_the_heading_below_it():
    text = [" ".join([BODY_HI] * 3), "वाचनालय कक्ष", " ".join([BODY_HI] * 2)]
    sources = [" ".join([BODY] * 4), "Reading rooms", " ".join([BODY] * 2)]
    assert split_text_by_region_size(text, sources) == text


def test_numbers_decide_between_texts_of_one_length():
    text = ["अध्याय 7 देखें", "अध्याय 9 देखें"]
    assert split_text_by_region_size(text, ["See chapter 7", "See chapter 8", "See chapter 9"]) == [text[0], "", text[1]]


def test_title_in_two_regions_translated_as_one_line_fills_both():
    regions = [
        _region("t1", "The Keeper of the", 80, font_size=18.0),
        _region("t2", "Lamps and the Tower", 100, font_size=18.0),
        _region("b", " ".join([BODY] * 3), 140),
    ]
    shares, _ = align_with_regions([["दीपकों का रखवाला और पुरानी मीनार"], [" ".join([BODY_HI] * 3)]], regions)
    assert shares["t1"] and shares["t2"]
    assert f"{shares['t1']} {shares['t2']}" == "दीपकों का रखवाला और पुरानी मीनार"


def test_table_saved_with_one_line_for_each_cell():
    rows = [("Lamp", "Tower", "12"), ("Reading room", "First floor", "9"), ("Door", "Ground floor", "31")]
    cells = [
        [_region(f"{r}{c}", text, 200 + 20 * r, x0=60 + 110 * c, x1=160 + 110 * c, **{TABLE_ROW: r}) for c, text in enumerate(row)]
        for r, row in enumerate(rows)
    ]
    lines = ["दीपक", "मीनार", "12", "वाचनालय कक्ष", "पहली मंजिल", "9", "द्वार", "भूतल", "31"]
    before = _region("p", " ".join([BODY] * 3), 100)
    regions = [before, *(cell for row in cells for cell in row if cell["text"][0].isalpha())]

    shares = share_among_regions([[" ".join([BODY_HI] * 3)], *([line] for line in lines)], regions, cells)

    assert [shares[f"{r}{c}"] for r in range(3) for c in range(2)] == [ln for ln in lines if not ln.isdigit()]
    assert shares["p"].count("।") == 3


def _book() -> pymupdf.Document:
    doc = pymupdf.open()
    for texts in ([BODY] * 3 + [OPEN], [REST] + [BODY] * 3):
        page = doc.new_page(width=432, height=648)
        for i, text in enumerate(texts):
            page.insert_textbox(pymupdf.Rect(60, 90 + 80 * i, 380, 160 + 80 * i), text, fontsize=11)
    return doc


FIRST_WHOLE = "\n\n".join([BODY_HI] * 3 + [f"{OPEN_HI} {REST_HI}"])
FIRST_OWN = "\n\n".join([BODY_HI] * 3 + [OPEN_HI])
SECOND_CUT = "\n\n".join([BODY_HI] * 3)
SECOND_WHOLE = f"{REST_HI}\n\n{SECOND_CUT}"


def test_opening_lost_in_the_second_step_comes_back_from_the_first_translation():
    texts = {1: FIRST_OWN, 2: SECOND_CUT}
    assert restore_page_openings(_book(), texts, {1: FIRST_WHOLE}) == ([], [2])
    assert texts[1] == FIRST_OWN
    assert len(texts[2]) - len(SECOND_CUT) > 0.6 * len(REST_HI) and texts[2].split("\n\n")[0] in FIRST_WHOLE


def test_page_break_follows_the_polished_wording():
    polished = OPEN_HI.replace("धीरे धीरे चलता था", "आराम से टहलता था")
    texts = {1: FIRST_OWN.replace(OPEN_HI, polished), 2: SECOND_CUT}
    restore_page_openings(_book(), texts, {1: FIRST_WHOLE})
    assert texts[2] == f"{REST_HI}\n\n{SECOND_CUT}"


def test_opening_that_is_there_in_other_words_is_not_doubled():
    reworded = REST_HI.replace("अपने पीछे भारी दरवाजे बंद करके", "पीछे के भारी द्वार बंद कर")
    texts = {1: FIRST_OWN, 2: f"{reworded} {SECOND_CUT}"}
    assert restore_page_openings(_book(), texts, {1: FIRST_WHOLE}) == ([], [])


def test_paragraph_saved_whole_on_its_first_page_is_divided():
    texts = {1: FIRST_WHOLE, 2: SECOND_CUT}
    assert restore_page_openings(_book(), texts, {}) == ([2], [])
    assert f"{texts[1]} {texts[2]}".split() == f"{FIRST_WHOLE} {SECOND_CUT}".split()
    assert texts[2] != SECOND_CUT


def test_pages_that_have_their_opening_or_an_editor_stay_as_they_are():
    texts = {1: FIRST_OWN, 2: SECOND_WHOLE}
    assert restore_page_openings(_book(), texts, {1: FIRST_WHOLE}) == ([], [])
    texts = {1: FIRST_OWN, 2: SECOND_CUT}
    assert restore_page_openings(_book(), texts, {1: FIRST_WHOLE}, keep=[2]) == ([], [])
    assert texts[2] == SECOND_CUT


def test_a_narrow_heading_is_no_margin_note_but_a_text_beside_the_page_is():
    doc = pymupdf.open()
    page = doc.new_page(width=432, height=648)
    page.insert_textbox(pymupdf.Rect(150, 90, 390, 160), BODY, fontsize=11)
    page.insert_text((60, 110), "Lamps burn", fontsize=9)
    page.insert_text((60, 220), "Reading rooms", fontsize=11)
    page.insert_textbox(pymupdf.Rect(60, 240, 390, 320), BODY, fontsize=11)
    units = build_document_translation_units(doc)["pages"]["1"]
    kinds = {u["english_text"]: u["block_type"] for u in units}
    assert kinds["Lamps burn"] == "side_box" and kinds["Reading rooms"] != "side_box"
    assert [u["english_text"] for u in units].index("Reading rooms") == 1


def test_table_rows_are_paired_by_their_figures_when_the_heading_has_other_cells():
    rows = [["Points", "for each lamp"], ["1", "Oil", "42"], ["2", "Wick", "7"], ["3", "Glass", "19"]]
    regions = [[_region(f"{r}{c}", t, 100 + 20 * r, **{TABLE_ROW: r}) for c, t in enumerate(row)] for r, row in enumerate(rows)]
    text = [["बिंदु | हर | दीपक के लिए"], ["1 | तेल | 42"], ["2 | बत्ती | 7"], ["3 | काँच | 19"], ["अंत"]]
    shares, left = share_table_rows(text, regions)
    assert [shares[f"{r}1"] for r in (1, 2, 3)] == ["तेल", "बत्ती", "काँच"]
    assert f"{shares['00']} {shares['01']}" == "बिंदु हर दीपक के लिए" and left == [["अंत"]]


@pytest.mark.parametrize("second_opening", [REST_HI, REST_HI.replace("अपने पीछे भारी दरवाजे बंद करके", "पीछे के भारी द्वार बंद कर")])
def test_words_that_the_next_page_repeats_are_cut_from_the_first(second_opening):
    texts = {1: FIRST_WHOLE, 2: f"{second_opening}\n\n{SECOND_CUT}"}
    second = texts[2]
    assert restore_page_openings(_book(), texts, {}) == ([], [])
    # In other words the place of the cut is not exact.
    assert texts[2] == second and texts[1].startswith(FIRST_OWN)
    assert len(texts[1].split()) - len(FIRST_OWN.split()) <= (0 if second_opening == REST_HI else 3)


def test_end_that_the_next_page_says_inside_its_first_paragraph_is_not_moved_there():
    reworded = REST_HI.replace("अपने पीछे भारी दरवाजे बंद करके", "पीछे के भारी द्वार बंद कर")
    texts = {1: FIRST_WHOLE, 2: f"{reworded} {SECOND_CUT}"}
    second = texts[2]
    assert restore_page_openings(_book(), texts, {}) == ([], [])
    assert texts[2] == second and texts[1].startswith(FIRST_OWN)
    assert len(texts[1].split()) - len(FIRST_OWN.split()) <= 3


@pytest.mark.parametrize("closing", ["", "”", "”[12]", ")"])
def test_no_single_word_of_the_next_sentence_stays_at_the_page_end(closing):
    first = BODY_HI + closing
    whole = f"{first} तदनंतर {REST_HI}"
    weights = _word_weights([whole, REST_HI])
    share = len(BODY_HI) / len(whole)
    assert _without_repeated_end(whole, REST_HI, REST_HI, share, weights) == first
    assert _without_repeated_end(whole, OPEN_HI, OPEN_HI, share, weights) is None
    assert _without_repeated_end(f"तदनंतर {REST_HI}", REST_HI, REST_HI, 0.1, weights) == ""


def test_the_next_page_begins_after_a_few_words_that_follow_a_comma():
    before = "उसका हाथ बीमार था। वैद्यों ने कहा कि उसे काटना होगा। वह इस पर राज़ी न था, इसलिए"
    after = "उन्होंने वैसा ही किया और बाद में उसे पता चला कि हाथ कट चुका है।"
    whole = f"{before} उसके शिष्यों ने सलाह दी कि प्रार्थना के समय का इंतज़ार किया जाए। {after}"
    next_text = f"उसके शिष्यों ने सलाह दी कि जब वह ध्यान में डूब जाए तब यह काम हो। {after}"
    weights = _word_weights([whole, next_text])
    assert _without_repeated_end(whole, next_text, next_text, 0.5, weights) == before


def test_a_paragraph_that_the_next_page_says_again_from_its_start_is_not_printed_twice():
    again = "दूसरों की बढ़ती बुराई को समय रहते न भाँपा हो और उसे रोकने का कोई उचित उपाय न किया हो।"
    price = "अब उन्हें इस चूक की कीमत चुकानी पड़ती है।"
    whole = f"इस संदर्भ में भाग्य दो रूपों में दिखता है, पीड़ितों ने {again} {price} यह बात उस दशा में भी सही है कि"
    next_text = (
        f"इस संदर्भ में भाग्य दो प्रकार से सामने आता है, जिन्होंने दुख झेला उन्होंने {again} {price} "
        "यही नियम घर और देश के जीवन पर लागू होता है।"
    )
    weights = _word_weights([whole, next_text])
    assert _without_repeated_end(whole, next_text, next_text, 0.46, weights) == ""


def test_a_sentence_that_the_next_page_does_not_have_stays():
    only_here = "उस रात नदी के पार किसी ने एक पुरानी बाँसुरी बजाई।"
    after = "फिर उसने खिड़की खोलकर ठंडी हवा को भीतर आने दिया।"
    weights = _word_weights([f"{BODY_HI} {only_here} {REST_HI} {after}", f"{REST_HI} {after}"])
    share = len(BODY_HI) / len(f"{BODY_HI} {only_here} {REST_HI} {after}")
    for rest in (f"{only_here} {REST_HI} {after}", f"{REST_HI} {only_here} {after}"):
        next_text = f"{REST_HI} {after}"
        kept = _without_repeated_end(f"{BODY_HI} {rest}", next_text, next_text, share, weights)
        assert kept.startswith(BODY_HI) and kept.endswith(only_here), "in its order, with nothing after it"


@pytest.mark.parametrize("name", ["मोहन बाबू चुपचाप", "मोहन बाबू (Mohan Babu) चुपचाप"])
def test_a_page_does_not_end_with_the_first_words_of_a_clause(name):
    clause = f"{name} सीढ़ियाँ उतरकर बगीचे की ओर चले गए।"
    whole, next_text = f"{BODY_HI} {clause} {REST_HI}", f"सीढ़ियाँ उतरकर बगीचे की ओर चले गए। {REST_HI}"
    weights = _word_weights([whole, next_text])
    share = (len(BODY_HI.split()) + len(name.split())) / len(whole.split())
    assert _cut_before(whole, next_text, share, weights)[0] == f"{BODY_HI} {name}"
    assert _without_repeated_end(whole, next_text, next_text, share, weights) == f"{BODY_HI} {clause}"


def test_a_decimal_number_is_no_sentence_end():
    words = ("end.", "end.”", "end.12", "end।[4]", "3.14", "3.", "then,", "then")
    assert [_pause_after(w) for w in words] == [1.5, 1.5, 1.5, 1.5, 0, 1.5, 1.0, 0]


def test_large_title_in_two_lines_with_a_short_translation_leaves_no_line_in_english():
    regions = [
        _region("t1", "The Alphabetical Book of the", 80, font_size=20.0),
        _region("t2", "Lamps", 104, font_size=20.0),
        _region("b", " ".join([BODY] * 4), 140),
    ]
    shares, _ = align_with_regions([["दीपकों की अकारादि पुस्तक"], [" ".join([BODY_HI] * 4)]], regions)
    assert shares["t1"] and shares["t2"] and f"{shares['t1']} {shares['t2']}" == "दीपकों की अकारादि पुस्तक"
