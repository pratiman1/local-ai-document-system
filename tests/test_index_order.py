"""A translated index must stand in the order of its own alphabet, with every page number kept."""

import re

import pymupdf
import pytest

from exporters.index_matching import match_index
from exporters.index_order import collation_key, find_index_pages
from exporters.universal_exact_exporter import export_exact_pdf_copy
from extractors.block_preparer import BlockPreparer
from extractors.index_pages import IndexEntry, read_index_page

# English entry, level, Hindi
ENTRIES = [
    ("army, 12, 40-44", 0, "सेना"),
    ("bridge, 7", 0, "पुल"),
    ("canal, 18, 55", 0, "नहर"),
    ("in dry years, 21", 1, "सूखे वर्षों में"),
    ("of the north, 23", 1, "उत्तर की"),
    ("court, 29", 0, "दरबार"),
    ("daughter, 31, 62-66", 0, "बेटी"),
    ("forest, 50", 0, "वन"),
    ("garden, 52", 0, "उद्यान"),
    ("island, 67, 104", 0, "द्वीप"),
    ("lamp, 76", 0, "दीपक"),
    ("market, 88", 0, "बाज़ार"),
    ("river, 114", 0, "नदी"),
    ("water, 139, 176", 0, "जल"),
]


def _index_pdf(entries=ENTRIES, per_column=5, title="Index", size=9):
    doc = pymupdf.open()
    for start in range(0, len(entries), 2 * per_column):
        page = doc.new_page(width=432, height=648)
        if start == 0:
            page.insert_text((54, 50), title, fontsize=16)
        for column in range(2):
            at = start + column * per_column
            for row, (text, level, _) in enumerate(entries[at : at + per_column]):
                page.insert_text((54 + 170 * column + 10 * level, 90 + 11 * row), text, fontsize=size)
    return doc


def _hindi(entry):
    return entry[2] + entry[0][re.search(r",?\s*\d", entry[0]).start() :]


def _pages(joined="\n", per_column=5):
    per_page = 2 * per_column
    return [
        {"page_number": n + 1, "translated_text": joined.join(_hindi(e) for e in ENTRIES[at : at + per_page])}
        for n, at in enumerate(range(0, len(ENTRIES), per_page))
    ]


def _drawn(result, page):
    regions = result["translated_regions"]
    return [regions[k].splitlines() for k in regions if re.fullmatch(rf"p{page}_index\d+", k)]


@pytest.mark.parametrize("joined", ["\n", "\n\n", " "])
def test_index_is_sorted_in_the_target_language(joined):
    result = export_exact_pdf_copy(_index_pdf().tobytes(), translated_pages=_pages(joined), target_lang="hin")

    lines = [line for page in (1, 2) for column in _drawn(result, page) for line in column]
    assert [re.split(r",?\s*\d", line)[0] for line in lines] == [
        "उद्यान", "जल", "दरबार", "दीपक", "द्वीप", "नदी", "नहर", "उत्तर की", "सूखे वर्षों में",
        "पुल", "बाज़ार", "बेटी", "वन", "सेना",
    ]
    assert sorted(lines) == sorted(_hindi(e) for e in ENTRIES)
    assert result["unsorted_index_pages"] == [] and result["missing_text_pages"] == []
    with pymupdf.open(stream=result["bytes"], filetype="pdf") as out:
        text = "".join(page.get_text() for page in out)
    assert "army" not in text and "river" not in text


def test_right_to_left_index_starts_in_the_right_hand_column():
    words = ["آم", "بیل", "تالا", "چاند", "دریا", "زمین", "شہر", "قلم", "گھر", "ندی"]
    entries = [(f"{chr(97 + i)}word, {i + 10}", 0, word) for i, word in enumerate(reversed(words))]
    text = "\n".join(_hindi(e) for e in entries)

    result = export_exact_pdf_copy(
        _index_pdf(entries).tobytes(), translated_pages=[{"page_number": 1, "translated_text": text}], target_lang="urd"
    )

    lines = [line.split("،")[0].split(",")[0] for column in _drawn(result, 1) for line in column]
    assert lines == words
    with pymupdf.open(stream=result["bytes"], filetype="pdf") as out:
        boxes = {word: out[0].search_for(word) for word in ("آم", "ندی")}
    assert boxes["آم"][0].x0 > boxes["ندی"][0].x0


def test_an_entry_nobody_translated_is_reported_and_the_rest_is_sorted():
    pages = _pages()
    pages[0]["translated_text"] = pages[0]["translated_text"].replace(_hindi(ENTRIES[2]) + "\n", "")

    result = export_exact_pdf_copy(_index_pdf().tobytes(), translated_pages=pages, target_lang="hin")

    lines = [line for page in (1, 2) for column in _drawn(result, page) for line in column]
    # Its sub-entries stay with it.
    assert [line.split(",")[0] for line in lines[-3:]] == ["canal", "उत्तर की", "सूखे वर्षों में"]
    assert result["unsorted_index_pages"] == []
    assert "entries of page(s) 1 have no translation" in result["truncation_warning"]


def test_an_index_without_translations_keeps_its_order_and_repeats_no_number():
    pages = _pages()
    kept = [_hindi(e) for e in ENTRIES[:10] if e[2] not in ("पुल", "दरबार", "बेटी")]
    pages[0]["translated_text"] = "\n".join(kept)

    result = export_exact_pdf_copy(_index_pdf().tobytes(), translated_pages=pages, target_lang="hin")

    assert result["unsorted_index_pages"] == [1, 2]
    assert "index on page(s) 1, 2" in result["truncation_warning"]
    assert [line for column in _drawn(result, 1) for line in column] == kept


def test_letters_above_the_groups_become_letters_of_the_target_language():
    entries = [("A", 0, ""), ENTRIES[0], ("B", 0, ""), ENTRIES[1], ("C", 0, ""), *ENTRIES[2:6]]
    text = "\n".join(_hindi(e) if e[2] else e[0] for e in entries)

    result = export_exact_pdf_copy(
        _index_pdf(entries, per_column=10).tobytes(),
        translated_pages=[{"page_number": 1, "translated_text": text}],
        target_lang="hin",
    )

    lines = [line for column in _drawn(result, 1) for line in column]
    assert [line for line in lines if len(line) == 1] == ["द", "न", "प", "स"]


def test_every_entry_is_translated_by_itself():
    doc = _index_pdf()
    blocks = BlockPreparer(doc).prepare_page(doc[0], page_number=1)

    assert [b.text for b in blocks if b.type == "index_entry"] == [e[0] for e in ENTRIES[:10]]
    assert "Index" in [b.text for b in blocks]


def test_entry_over_two_lines_is_one_entry():
    entries = [("administration of the old", 0, ""), ("towns, 4", 2, ""), *ENTRIES[1:8]]
    doc = _index_pdf(entries, per_column=10)
    # The first line fills its column, so that the second one is its rest and no sub-entry.
    page = doc[0]
    page.insert_text((54, 90 + 11 * 9), "waterways of the empire, 9, 10", fontsize=9)

    index = read_index_page(page.get_text("dict"))

    assert index.entries[0].text == "administration of the old towns, 4"


@pytest.mark.parametrize(
    "lines",
    [
        ["Preface, 7", "The First Towns, 12", "A Long Road, 40", "Water, 77", "Bread and Salt, 90", "Notes, 101"],
        ["Ames, R. A Study of Rivers. London, 1961", "Bell, T. Salt. Delhi, 1972", "Cole, V. Roads. Pune, 1980",
         "Dean, P. Towns. Paris, 1983", "Eden, W. Bread. Rome, 1990"],
        ["The town grew along the river in those years, and by", "then it had a market. It was the year when the bridge",
         "fell. A few of the houses", "were built again. In the end"],
    ],
)
def test_contents_bibliography_and_prose_are_no_index(lines):
    doc = pymupdf.open()
    page = doc.new_page(width=432, height=648)
    for row, line in enumerate(lines):
        page.insert_text((54, 90 + 12 * row), line, fontsize=10)

    assert find_index_pages(doc) == {}


def test_wrong_page_numbers_in_a_translation_are_put_right():
    doc = _index_pdf()
    entries = read_index_page(doc[0].get_text("dict")).entries
    text = "\n".join(_hindi(e) for e in ENTRIES[:10]).replace("29", "92")

    match = match_index([(1, e) for e in entries], {1: f"अनुक्रमणिका\n{text}"})

    assert match.texts[5] == "दरबार, 29"
    assert match.rest == {1: ["अनुक्रमणिका"]}


@pytest.mark.parametrize(
    ("language", "words"),
    [
        ("hin", ["अंक", "अकाल", "कंगन", "कमल", "क़लम", "काल", "किताब", "क्या", "क्षमा", "खेल", "जाल", "ज्ञान"]),
        ("tam", ["அக்பர்", "ஆடு", "கங்கை", "கல்", "காலம்", "சக்தி", "நகரம்", "ஜனவரி"]),
        ("mar", ["लता", "वन", "शहर", "हरी", "ळकार"]),
        ("urd", ["آم", "بات", "پانی", "تالا", "ٹوپی", "چاند", "دریا", "ڈاک", "گھر", "ہوا", "یاد"]),
        ("mal", ["അമ്മ", "കല്ല്", "കാട്", "രാജാവ്", "വനം", "ഹിമം", "ളോഹ", "ഴകാരം", "റാണി"]),
    ],
)
def test_words_sort_like_a_dictionary(language, words):
    assert sorted(reversed(words), key=lambda w: collation_key(w, language)) == words


def test_longer_title_keeps_its_type_size():
    doc = pymupdf.open()
    page = doc.new_page(width=432, height=648)
    page.insert_text((54, 80), "The Salt Trade", fontsize=16)
    page.insert_textbox((54, 120, 378, 300), "The town grew along the river in those years. " * 8, fontsize=10, align=3)

    result = export_exact_pdf_copy(
        doc.tobytes(),
        translated_pages=[{"page_number": 1, "translated_text": "नमक के व्यापार की लंबी कहानी\n\n" + "नगर नदी के किनारे बढ़ा। " * 8}],
        target_lang="hin",
    )

    with pymupdf.open(stream=result["bytes"], filetype="pdf") as out:
        title = out[0].get_pixmap(clip=pymupdf.Rect(0, 55, 432, 95), dpi=72, colorspace="gray")
    ink = [x for x in range(title.width) if any(title.pixel(x, y)[0] < 128 for y in range(title.height))]
    assert max(ink) - min(ink) > 140


# English lines as printed, Hindi heading
WRAPPED = [
    (["army, 12, 40, 44, 51,", "60, 71"], "सेना"),
    (["bridge, 7, 9"], "पुल"),
    (["canals and rivers of the", "north, 18, 55, 61"], "उत्तर की नहरें और नदियाँ"),
    (["court, 29, 33, 41, 42,", "57, 58"], "दरबार"),
    (["Delhi, 31, 62"], "दिल्ली"),
    (["Dhaka, 31, 62"], "ढाका"),
    (["forest, 50, 52"], "वन"),
    (["garden, 52, 53, 54, 55,", "56, 59"], "उद्यान"),
    (["island, 67, 104"], "द्वीप"),
    (["lamp, 76, 81"], "दीपक"),
]


def _wrapped_pdf(headers=True):
    """Two pages. The entry "garden" goes on at the top of the second one, below a page header."""
    printed = [line for lines, _ in WRAPPED for line in lines]
    cut = printed.index("56, 59")
    doc = pymupdf.open()
    for number, lines in enumerate((printed[:cut], printed[cut:])):
        page = doc.new_page(width=432, height=648)
        if headers:
            page.insert_text((54, 70), ["282", "Index"][number], fontsize=9)
            page.insert_text((200, 70), ["A Book of Towns", "283"][number], fontsize=9)
        for row, line in enumerate(lines):
            page.insert_text((54, 90 + 13.1 * row), line, fontsize=9)
    return doc


def _wrapped_text(order=None):
    """The translation in the printed lines: the first words, then the numbers of each line."""
    out = []
    for lines, hindi in WRAPPED:
        words = hindi.split()
        if not re.search(r"\d", lines[0]):
            out.append([" ".join(words[:3]), " ".join(words[3:]) + lines[1][lines[1].index(",") :]])
        else:
            out.append([hindi + lines[0][lines[0].index(",") :], *lines[1:]])
    if order:
        out = [out[i] for i in order]
    return out


def _sorted_wrapped(blocks, cut):
    doc = _wrapped_pdf()
    pages = [
        {"page_number": 1, "translated_text": "\n".join(line for b in blocks[:cut] for line in b)},
        {"page_number": 2, "translated_text": "\n".join(line for b in blocks[cut:] for line in b)},
    ]
    result = export_exact_pdf_copy(doc.tobytes(), translated_pages=pages, target_lang="hin")
    lines = [line for page in (1, 2) for column in _drawn(result, page) for line in column]
    return result, lines


@pytest.mark.parametrize("order", [None, [1, 0, 3, 2, 7, 5, 4, 6, 9, 8]])
def test_wrapped_and_moved_lines_find_their_entries(order):
    result, lines = _sorted_wrapped(_wrapped_text(order), 8)

    expected = [hindi + ", " + ", ".join(re.findall(r"\d+", " ".join(printed))) for printed, hindi in WRAPPED]
    assert sorted(lines) == sorted(expected)
    assert lines[0].startswith("उत्तर की नहरें")
    assert result["unsorted_index_pages"] == []
    with pymupdf.open(stream=result["bytes"], filetype="pdf") as out:
        text = "\n".join(page.get_text() for page in out)
    assert text.count("104") == 1 and text.count("71") == 1
    assert "282" in text and "283" in text


def test_index_keeps_the_line_distance_of_the_print():
    result, _ = _sorted_wrapped(_wrapped_text(), 8)

    with pymupdf.open(stream=result["bytes"], filetype="pdf") as out:
        lines = sorted({round(w[3]) for w in out[0].get_text("words") if w[1] > 78})
    steps = [b - a for a, b in zip(lines, lines[1:])]
    assert 12 <= sorted(steps)[len(steps) // 2] <= 14


@pytest.mark.parametrize("gap", [16, 17.5, 24])
def test_a_header_close_to_the_entries_is_no_entry(gap):
    doc = _wrapped_pdf(headers=False)
    page = doc[0]
    page.insert_text((54, 90 - gap), "Index", fontsize=10)
    page.insert_text((250, 90 - gap), "283", fontsize=10)

    assert read_index_page(page.get_text("dict")).entries[0].text.startswith("army, 12")


def test_page_headers_are_no_entries():
    entries = [e.text for page in find_index_pages(_wrapped_pdf()).values() for e in page.entries]

    assert not any("Towns" in e or e in ("282", "283", "Index") for e in entries)


def test_same_page_numbers_that_nothing_tells_apart_are_reported():
    blocks = _wrapped_text([1, 0, 3, 2, 7, 5, 4, 6, 9, 8])
    blocks = [["राजधानी, 31, 62"] if b[0].startswith("दिल्ली") else ["पुराना नगर, 31, 62"] if b[0].startswith("ढाका") else b for b in blocks]

    result, _ = _sorted_wrapped(blocks, 8)

    assert "may be exchanged" in result["truncation_warning"]


def test_entry_whose_two_lines_were_translated_far_apart_is_whole_again():
    def entry(*lines):
        text = " ".join(lines)
        return IndexEntry(**{**{f: getattr(sample, f) for f in sample.__dataclass_fields__}, "text": text,
                             "lines": list(lines)})  # fmt: skip

    sample = read_index_page(_wrapped_pdf(headers=False)[0].get_text("dict")).entries[0]
    entries = [entry("canal, 7, 9."), entry("lamp makers and the keepers of the", "towers, 65."), entry("river, 12, 40.")]
    text = "नहर, 7, 9।\nदीपक बनाने वाले और रखवाले\nनदी, 12, 40।\nमीनार, 65।"
    match = match_index([(1, e) for e in entries], {1: text})
    assert match.texts == ["नहर, 7, 9।", "दीपक बनाने वाले और रखवाले मीनार, 65।", "नदी, 12, 40।"]
    assert match.rest[1] == []


def test_letter_above_the_entries_is_not_taken_for_the_title():
    entries = [(9, IndexEntry("Canal, 7", lines=["Canal, 7"]))]
    assert match_index(entries, {9: "सूचकांक\nए.\nनहर, 7"}).rest == {9: ["सूचकांक"]}
