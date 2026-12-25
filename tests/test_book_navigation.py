"""Bookmarks, links, page labels and the contents page must lead to the translated headings."""

import pymupdf
import pytest

from exporters.book_navigation import fill_known_titles, translated_outline
from exporters.universal_exact_exporter import _is_contents_page, export_exact_pdf_copy

CHAPTERS = [("The River Towns", "नदी के नगर"), ("Salt and Silver", "नमक और चाँदी"), ("The Long Road", "लंबा रास्ता"),
            ("Bread for the Army", "सेना की रोटी"), ("A Year of Drought", "सूखे का साल")]
PROSE = "The town grew along the river in those years, and by then it had a market. " * 4
PROSE_HI = "उन वर्षों में नगर नदी के किनारे बढ़ा और तब तक वहाँ बाज़ार बन चुका था। " * 4


def _book(pages):
    doc = pymupdf.open()
    contents = doc.new_page(width=432, height=648)
    contents.insert_text((180, 70), "Contents", fontsize=16)
    toc = [[1, "Contents", 1]]
    for i, (title, _) in enumerate(CHAPTERS):
        contents.insert_text((54, 120 + 24 * i), title, fontsize=11)
        contents.insert_text((360, 120 + 24 * i), str(i + 2), fontsize=11)
    for i in range(pages - 1):
        page = doc.new_page(width=432, height=648)
        if i < len(CHAPTERS):
            page.insert_text((54, 90), CHAPTERS[i][0], fontsize=18)
            toc.append([1, f"{i + 1}. {CHAPTERS[i][0].upper()}", i + 2])
        page.insert_textbox((54, 130, 378, 400), PROSE, fontsize=10, align=3)
    contents = doc[0]
    for i in range(len(CHAPTERS)):
        target = {"kind": pymupdf.LINK_GOTO, "page": i + 1, "to": pymupdf.Point(0, 60)}
        contents.insert_link({**target, "from": pymupdf.Rect(54, 108 + 24 * i, 378, 124 + 24 * i)})
    doc.set_toc(toc)
    doc.set_page_labels([{"startpage": 0, "prefix": "", "style": "r", "firstpagenum": 1},
                         {"startpage": 1, "prefix": "", "style": "D", "firstpagenum": 1}])
    return doc


def _saved_pages(pages, contents_titles):
    rows = "\n\n".join(f"{title} {i + 2}" for i, title in enumerate(contents_titles))
    saved = [{"page_number": 1, "translated_text": f"विषय-सूची\n\n{rows}"}]
    for i in range(pages - 1):
        heading = f"{CHAPTERS[i][1]}\n\n" if i < len(CHAPTERS) else ""
        saved.append({"page_number": i + 2, "translated_text": heading + PROSE_HI})
    return saved


# Books of 16 pages and more are put together from parts.
@pytest.mark.parametrize("pages", [6, 20])
def test_reader_finds_the_way_in_the_translated_book(pages, monkeypatch):
    monkeypatch.setenv("LOCALAI_PARALLEL_PDF_WORKERS", "2")
    source = _book(pages)

    result = export_exact_pdf_copy(
        source.tobytes(), translated_pages=_saved_pages(pages, [hi for _, hi in CHAPTERS]), target_lang="hin"
    )

    with pymupdf.open(stream=result["bytes"], filetype="pdf") as out:
        assert out.get_toc() == [
            [1, "विषय-सूची", 1], *([1, f"{i + 1}. {hi}", i + 2] for i, (_, hi) in enumerate(CHAPTERS))
        ]
        assert [link["page"] for link in out[0].get_links()] == [1, 2, 3, 4, 5]
        assert [out[n].get_label() for n in range(3)] == ["i", "1", "2"]
        assert out.language == "hi"
    assert result["untranslated_bookmarks"] == []


def test_contents_page_uses_the_words_of_the_headings():
    other_words = ["नदी वाले शहर", "नमक तथा चाँदी", "लंबी सड़क", "सेना के लिए रोटी", "अकाल का एक साल"]

    result = export_exact_pdf_copy(_book(6).tobytes(), translated_pages=_saved_pages(6, other_words), target_lang="hin")

    drawn = result["translated_regions"]
    assert [text for text in drawn.values() if text in other_words] == []
    assert all(list(drawn.values()).count(hi) == 2 for _, hi in CHAPTERS)
    assert result["missing_text_pages"] == []


@pytest.mark.parametrize("number", ["1.", "1"])
def test_a_chapter_number_above_the_title_does_not_replace_it(number):
    doc = pymupdf.open()
    contents = doc.new_page(width=432, height=648)
    contents.insert_text((180, 70), "Contents", fontsize=16)
    for i, (title, _) in enumerate(CHAPTERS):
        contents.insert_text((54, 120 + 24 * i), f"{i + 1}. {title}", fontsize=11)
        contents.insert_text((360, 120 + 24 * i), str(i + 2), fontsize=11)
    page = doc.new_page(width=432, height=648)
    page.insert_text((210, 70), "1", fontsize=22)
    page.insert_text((150, 110), CHAPTERS[0][0], fontsize=20)
    page.insert_textbox((54, 150, 378, 420), PROSE, fontsize=10, align=3)
    doc.set_toc([[1, f"1. {CHAPTERS[0][0]}", 2]])
    title = CHAPTERS[0][1]
    rows = "\n\n".join(f"{i + 1}. {hi} {i + 2}" for i, (_, hi) in enumerate(CHAPTERS))
    pages = [
        {"page_number": 1, "translated_text": f"विषय-सूची\n\n{rows}"},
        {"page_number": 2, "translated_text": f"{number}\n\n{title}\n\n{PROSE_HI}"},
    ]

    result = export_exact_pdf_copy(doc.tobytes(), translated_pages=pages, target_lang="hin")

    with pymupdf.open(stream=result["bytes"], filetype="pdf") as out:
        assert out.get_toc() == [[1, f"1. {title}", 2]]
    drawn = list(result["translated_regions"].values())
    assert title in drawn and any(text.startswith(f"1. {title}") for text in drawn)


def test_numbering_is_not_repeated_in_a_bookmark():
    layout = [{"page_number": 1, "text_regions": [
        {"region_id": "a", "bbox": (0, 0, 9, 9), "text": "7. Salt", "font_size": 20.0}]}]

    assert translated_outline([[1, "7 Salt", 1]], layout, {"a": "7. नमक"})[0] == [[1, "7. नमक", 1]]


def test_a_table_of_figures_is_no_contents_page():
    def cell(x, y, text):
        return {"region_id": f"{x}{y}", "bbox": (x, y, x + 30, y + 10), "text": text}

    rows = [("Wheat", "40", "12"), ("Rice", "31", "80"), ("Salt", "9", "3"), ("Iron", "77", "5")]
    table = [cell(50 + 120 * c, 20 * r, text) for r, row in enumerate(rows) for c, text in enumerate(row)]

    assert not _is_contents_page({"text_regions": table})


def test_bookmarks_that_are_printed_nowhere_are_translated_or_reported():
    layout = [{"page_number": 1, "text_regions": [
        {"region_id": "a", "bbox": [50, 50, 90, 60], "text": "Chapter 3", "font_size": 12},
        {"region_id": "b", "bbox": [50, 80, 90, 90], "text": "Rivers", "font_size": 18},
    ]}]
    words = {"a": "अध्याय 3", "b": "नदियाँ"}
    toc = [[1, "Chapter 3: Rivers", 1], [1, "Back cover", 1], [1, "Index", 1]]
    standard = {"index": "अनुक्रमणिका"}

    outline, left = translated_outline(toc, layout, words, standard_titles=standard)
    assert [entry[1] for entry in outline] == ["अध्याय 3: नदियाँ", "Back cover", "अनुक्रमणिका"]
    assert left == ["Back cover"]

    outline, left = translated_outline(
        toc, layout, words, standard_titles=standard, translate=lambda texts: ["पिछला आवरण" for _ in texts]
    )
    assert outline[1][1] == "पिछला आवरण" and left == []


def test_heading_without_a_translation_takes_the_wording_of_the_contents():
    contents = {
        "page_number": 1,
        "text_regions": [
            {"region_id": "c", "bbox": [60, 80, 300, 200], "text": "Reading rooms 5\nThe tower 9", "font_size": 11.0}
        ],
    }
    page = {
        "page_number": 5,
        "text_regions": [
            {"region_id": "h", "bbox": [60, 80, 200, 95], "text": "2. The Tower", "font_size": 16.0},
            {"region_id": "code", "bbox": [60, 120, 200, 135], "text": "QA76.9", "font_size": 11.0},
        ],
    }
    texts = {"c": "वाचनालय कक्ष 5\nमीनार 9", "h": "", "code": ""}
    fill_known_titles([contents, page], texts, lambda layout: layout is contents)
    assert texts["h"] == "2. मीनार" and texts["code"] == ""

    texts = {"c": "", "h": "", "code": ""}
    fill_known_titles([page], texts, lambda layout: False, [("the tower", "मीनार")])
    assert texts["h"] == "2. मीनार"
