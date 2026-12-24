"""Running headers are found wherever they are printed, stay out of the page text, and are translated alike."""

from __future__ import annotations

from typing import Any, List

import pymupdf
import pytest

from extractors.hidden_text import visible_text
from extractors.block_preparer import build_document_translation_units_from_path
from exporters import page_openings
from ocr.hybrid_page_router import infer_block_alignment
from exporters.universal_exact_exporter import (
    _find_running_headers,
    _learn_header_translations,
    _share_page_text,
    export_exact_pdf_copy,
)
from scripts.run_gpu_worker import _repair_missing_lines_on_page
from tests.test_paragraph_over_page_break import _Translator, _words
from translation.page_joins import source_without_headers
from translation.translation_pipeline import run_translation_job

HEADER = "The Search For Truth"
OPEN = "The manager walked slowly through the long hall and looked at every one of the old paintings, and"
REST = "then she sat down beside the window to read. The letter had come that morning, and nobody else knew"
SENTENCE = "जो व्यक्ति सत्य की खोज करता है उसे पहले धैर्य सीखना चाहिए, क्योंकि प्रत्येक उत्तर देर से आता है।"
HEADER_HI = "सत्य की खोज"
HEADER_TOP, BODY_TOP = 115, 150


@pytest.fixture(autouse=True)
def desktop_mode(monkeypatch, tmp_path):
    monkeypatch.setenv("APP_EXECUTION_MODE", "desktop")
    monkeypatch.chdir(tmp_path)


def _book(headers: List[str]) -> bytes:
    """Pages with a header far below the paper edge, the page number beside it, and one running paragraph."""
    doc = pymupdf.open()
    for i, header in enumerate(headers):
        page = doc.new_page(width=612, height=792)
        page.insert_text((135, HEADER_TOP + 10), str(i + 14), fontsize=10)
        page.insert_text((355, HEADER_TOP + 10), header, fontsize=10)
        page.insert_textbox(pymupdf.Rect(135, BODY_TOP, 477, 400), OPEN if i % 2 == 0 else REST, fontsize=11)
    return doc.tobytes()


def _units(tmp_path, headers: List[str]):
    path = tmp_path / "book.pdf"
    path.write_bytes(_book(headers))
    return path, build_document_translation_units_from_path(str(path))["pages"]


def test_header_far_from_the_paper_edge_is_not_joined_to_the_page_before(tmp_path):
    _, pages = _units(tmp_path, [HEADER] * 4)
    for units in pages.values():
        assert [u["english_text"] for u in units if u["block_type"] == "header"] == [HEADER]
        assert all(HEADER not in u["english_text"] for u in units if u["block_type"] != "header")
    assert [u["english_text"] for u in pages["2"] if u["block_type"] == "page_number"] == ["15"]
    assert pages["1"][-1]["english_text"] == f"{OPEN} {REST}"


def test_header_of_a_short_chapter_is_found_by_its_place(tmp_path):
    _, pages = _units(tmp_path, [HEADER, HEADER, HEADER, "A Late Letter"])
    assert [u["english_text"] for u in pages["4"] if u["block_type"] == "header"] == ["A Late Letter"]


def test_number_that_belongs_to_the_header_stays_in_it(tmp_path):
    doc = pymupdf.open()
    for _ in range(4):
        page = doc.new_page(width=612, height=792)
        page.insert_text((135, HEADER_TOP + 10), "Chapter 3", fontsize=10)
        page.insert_textbox(pymupdf.Rect(135, BODY_TOP, 477, 400), REST, fontsize=11)
    path = tmp_path / "book.pdf"
    doc.save(path)
    pages = build_document_translation_units_from_path(str(path))["pages"]
    assert [u["english_text"] for u in pages["2"] if u["block_type"] == "header"] == ["Chapter 3"]


def test_titles_that_differ_on_every_page_stay_in_the_text(tmp_path):
    _, pages = _units(tmp_path, ["A Late Letter", "The Old Hall", "Snow In June"])
    assert not any(u["block_type"] == "header" for units in pages.values() for u in units)


def test_translated_page_text_has_no_header_and_keeps_its_translation(tmp_path):
    path, _ = _units(tmp_path, [HEADER] * 4)
    with pymupdf.open(path) as doc:
        pages = [{"page_number": i + 1, "text": page.get_text()} for i, page in enumerate(doc)]
    result: Any = run_translation_job(
        pages=pages,
        source_lang="eng",
        target_lang="hin",
        translator=_Translator(),
        pdf_path=str(path),
        resume_from_recovery=False,
    )["translated_pages"]
    first, second = (_words(result[i]["translated_text"]) for i in (0, 1))
    assert first + second == len(f"{OPEN} {REST}".split())
    headers = {u["translated_text"] for p in result for u in p["units"] if u["block_type"] == "header"}
    assert len(headers) == 1 and _words(headers.pop()) == len(HEADER.split())


def test_repair_step_does_not_put_the_header_into_the_page_text():
    units = [
        {"block_type": "page_number", "english_text": "15", "translated_text": "15", "is_translatable": False},
        {"block_type": "header", "english_text": HEADER, "translated_text": HEADER_HI, "is_translatable": True},
        {"block_type": "paragraph", "english_text": REST, "translated_text": "", "is_translatable": True},
    ]
    page = {"page_number": 2, "original_text": f"15\n{HEADER}\n{REST}", "translated_text": "", "units": units}
    assert _repair_missing_lines_on_page(page, translator=_Translator(), source_lang="eng", target_lang="hin")
    assert HEADER_HI not in page["translated_text"]
    assert _words(page["translated_text"]) == len(REST.split())


def test_source_keeps_a_number_inside_the_text():
    units = [
        {"block_type": "page_number", "english_text": "15"},
        {"block_type": "header", "english_text": HEADER},
        {"block_type": "paragraph", "english_text": REST},
    ]
    text = "\n".join([f"15 {HEADER}", "one", "two", "three", "15", "four", "five", "six", "seven"])
    assert source_without_headers(text, units) == "\n".join(text.splitlines()[1:])


def _export(headers: List[str], texts: List[str]) -> List[str]:
    """The header box of each page in the finished PDF."""
    result = export_exact_pdf_copy(
        _book(headers),
        translated_pages=[{"page_number": i + 1, "translated_text": t} for i, t in enumerate(texts)],
        target_lang="hin",
    )
    with pymupdf.open(stream=result["bytes"], filetype="pdf") as doc:
        box = pymupdf.Rect(300, HEADER_TOP - 5, 600, HEADER_TOP + 20)
        return [" ".join(page.get_text("text", clip=box).split()) for page in doc]


def test_header_missing_from_the_saved_text_takes_its_translation_from_other_pages():
    texts = [f"{HEADER_HI}\n\n{SENTENCE}"] * 3 + [SENTENCE]
    assert _export([HEADER] * 4, texts) == [HEADER_HI] * 4


def test_page_number_saved_with_a_header_is_not_printed_on_other_pages():
    texts = [f"{HEADER_HI} {n}\n\n{SENTENCE}" for n in ("284", "285", "२८६", "287")] + [SENTENCE]
    assert _export([HEADER] * 5, texts) == [HEADER_HI] * 5


def test_chapter_headings_do_not_outvote_the_header():
    def layout(n: int, first: str):
        return {"page_number": n, "text_regions": [
            {"region_id": f"h{n}", "text": HEADER, "bbox": [300, 115, 477, 130]},
            {"region_id": f"b{n}", "text": first, "bbox": [135, 150, 477, 170]},
            {"region_id": f"c{n}", "text": REST, "bbox": [135, 200, 477, 300]},
        ]}

    layouts = [layout(n, "Chapter" if n <= 5 else REST) for n in range(1, 8)]
    texts = {n: f"{'अध्याय' if n <= 5 else HEADER_HI}\n\n{SENTENCE}" for n in range(1, 8)}
    found = _find_running_headers(layouts, set())
    assert list(_learn_header_translations(layouts, texts, found).values()) == [HEADER_HI]


def test_header_seen_only_beside_headings_is_still_learned():
    layouts = [
        {"page_number": n, "text_regions": [
            {"region_id": f"h{n}", "text": HEADER, "bbox": [300, 115, 477, 130]},
            {"region_id": f"b{n}", "text": "Chapter", "bbox": [135, 150, 477, 170]},
        ]}
        for n in (1, 2, 3)
    ]
    texts = {n: f"{HEADER_HI}\n\n{SENTENCE}" for n in (1, 2, 3)}
    found = _find_running_headers(layouts, set())
    assert list(_learn_header_translations(layouts, texts, found).values()) == [HEADER_HI]


def test_header_and_page_number_in_one_box_keep_their_own_number():
    regions = [
        {"page_number": n, "text_regions": [
            {"region_id": f"h{n}", "text": f"{HEADER}\n{n + 170}", "bbox": [300, 115, 477, 140]},
            {"region_id": f"b{n}", "text": REST, "bbox": [135, 150, 477, 300]},
        ]}
        for n in range(1, 5)
    ]
    found = _find_running_headers(regions, set())
    assert sorted(found) == ["h1", "h2", "h3", "h4"]
    texts = {n: f"{HEADER_HI}\n\n{SENTENCE}" for n in (1, 2, 3)} | {4: SENTENCE}
    learned = _learn_header_translations(regions, texts, found)
    shares = [_share_page_text(texts[n], regions[n - 1], found, {}, learned) for n in texts]
    assert [s[f"h{n}"] for n, s in zip(texts, shares)] == [f"{HEADER_HI}   {n + 170}" for n in texts]
    assert [s[f"b{n}"] for n, s in zip(texts, shares)] == [SENTENCE] * 4


def test_heading_at_the_start_of_the_text_is_not_taken_for_the_header():
    texts = [f"{HEADER_HI}\n\n{SENTENCE}"] * 3 + [f"दूसरा अध्याय\n\n{SENTENCE}"]
    assert _export([HEADER] * 4, texts) == [HEADER_HI] * 4


@pytest.mark.parametrize("saved_header, drawn_header", [("", "विषय-सूची"), ("विषय सूची\n\n", "विषय सूची")])
def test_header_and_first_title_of_a_contents_page_are_told_apart(saved_header, drawn_header):
    doc = pymupdf.open(stream=_book([HEADER] * 3), filetype="pdf")
    page = doc.new_page(width=612, height=792)
    page.insert_text((440, HEADER_TOP + 10), "Contents", fontsize=10)
    for i in range(6):
        page.insert_text((135, 170 + i * 30), f"The {i} long chapter title about letters {i * 9 + 3}", fontsize=11)
    titles = "\n\n".join(f"पत्रों के बारे में अध्याय {i * 9 + 3}" for i in range(6))
    result = export_exact_pdf_copy(
        doc.tobytes(),
        translated_pages=[
            *({"page_number": n, "translated_text": f"{HEADER_HI}\n\n{SENTENCE}"} for n in (1, 2, 3)),
            {"page_number": 4, "translated_text": saved_header + titles},
        ],
        target_lang="hin",
    )
    with pymupdf.open(stream=result["bytes"], filetype="pdf") as out:
        words = out[3].get_text("text", clip=pymupdf.Rect(0, HEADER_TOP - 5, 612, HEADER_TOP + 20)).split()
        assert words == drawn_header.split()
        assert out[3].get_text().count("अध्याय") == 6


def test_title_that_repeats_the_header_and_was_translated_once_stays_with_the_title():
    layout = {"page_number": 9, "text_regions": [
        {"region_id": "h", "text": "Lamps", "bbox": [60, 40, 90, 50], "font_size": 9.0},
        {"region_id": "t", "text": "Lamps", "bbox": [60, 90, 120, 108], "font_size": 18.0},
        {"region_id": "b", "text": OPEN + " " + REST + ".", "bbox": [60, 130, 380, 200], "font_size": 11.0},
    ]}  # fmt: skip
    shares = _share_page_text(f"दीपक\n\n{SENTENCE} {SENTENCE}", layout, {"h": "top"}, {}, {})
    assert shares["h"] == shares["t"] == "दीपक"


def test_heading_at_the_top_of_a_page_is_not_taken_for_the_header():
    layout = {"page_number": 9, "text_regions": [
        {"region_id": "h", "text": "Introduction", "bbox": [60, 40, 120, 50], "font_size": 9.0},
        {"region_id": "t", "text": "Kinds of lamps", "bbox": [60, 90, 160, 104], "font_size": 11.0},
        {"region_id": "b", "text": OPEN + " " + REST + ".", "bbox": [60, 130, 380, 200], "font_size": 11.0},
    ]}  # fmt: skip
    shares = _share_page_text(f"दीपकों के प्रकार\n\n{SENTENCE} {SENTENCE}", layout, {"h": "top"}, {}, {})
    assert shares["t"] == "दीपकों के प्रकार" and shares["h"] == ""
    shares = _share_page_text(f"परिचय\n\nदीपकों के प्रकार\n\n{SENTENCE} {SENTENCE}", layout, {"h": "top"}, {}, {})
    assert shares["t"] == "दीपकों के प्रकार" and shares["h"] == "परिचय"


def test_header_saved_below_a_restored_opening_is_not_drawn_as_text():
    layout = {"page_number": 9, "text_regions": [
        {"region_id": "h", "text": "The Lamps", "bbox": [60, 40, 120, 50], "font_size": 9.0},
        {"region_id": "o", "text": REST + ".", "bbox": [60, 70, 380, 100], "font_size": 11.0},
        {"region_id": "t", "text": "Kinds of rooms", "bbox": [60, 110, 160, 124], "font_size": 11.0},
        {"region_id": "b", "text": OPEN + " " + REST + ".", "bbox": [60, 130, 380, 200], "font_size": 11.0},
    ]}  # fmt: skip
    text = f"{SENTENCE}\n\n{HEADER_HI}\n\nकमरों के प्रकार\n\n{SENTENCE} {SENTENCE}"
    shares = _share_page_text(text, layout, {"h": "top"}, {}, {"the lamps": HEADER_HI})
    assert shares == {"h": HEADER_HI, "o": SENTENCE, "t": "कमरों के प्रकार", "b": f"{SENTENCE} {SENTENCE}"}


@pytest.mark.parametrize("box_on_top", [True, False])
def test_text_under_a_white_box_stays_hidden(box_on_top):
    doc = pymupdf.open()
    page = doc.new_page(width=432, height=648)
    draw = [
        lambda: page.insert_text((36, 45), "Hidden header", fontsize=11),
        lambda: page.draw_rect(pymupdf.Rect(25, 28, 400, 58), color=None, fill=(1, 1, 1)),
    ]
    for step in draw if box_on_top else reversed(draw):
        step()
    page.insert_textbox(pymupdf.Rect(36, 100, 380, 200), OPEN, fontsize=11)
    text = page.parent.tobytes()
    with pymupdf.open(stream=text) as saved:
        words = str(visible_text(saved[0]))
    assert ("Hidden header" in words) != box_on_top and "manager" in words


def test_common_word_after_the_page_break_does_not_move_the_cut():
    pages = ["में और का", "में और है", "में का है", "में नदी", "और पहाड़"]
    whole = "पुराने घरों के नक्शे में देखना चाहिए। पाँच वर्ग हैं: रंग, रूप, नाम, स्थान में और समय में देखना;"
    own = "पुराने घरों के नक्शे में देखना चाहिए।"
    assert page_openings._cut_after(whole, own, 0.4, page_openings._word_weights([*pages, whole]))[1].startswith("पाँच वर्ग")


@pytest.mark.parametrize("opening", [False, True])
def test_header_saved_in_other_words_is_not_taken_for_the_heading(opening):
    layout = {"page_number": 9, "text_regions": [
        {"region_id": "h", "text": "The Hidden Roots of Lamps", "bbox": [60, 40, 220, 50], "font_size": 9.0},
        *([{"region_id": "o", "text": REST + ".", "bbox": [60, 70, 380, 100], "font_size": 11.0}] if opening else []),
        {"region_id": "t", "text": "Kinds of rooms", "bbox": [60, 110, 160, 124], "font_size": 11.0},
        {"region_id": "b", "text": OPEN + " " + REST + ".", "bbox": [60, 130, 380, 200], "font_size": 11.0},
    ]}  # fmt: skip
    text = f"दीपकों की छिपी हुई जड़ें\n\nकमरों के प्रकार\n\n{SENTENCE} {SENTENCE}"
    text = f"{SENTENCE}\n\n{text}" if opening else text
    learned = {"the hidden roots of lamps": "दीपकों के छिपे मूल"}
    shares = _share_page_text(text, layout, {"h": "top"}, {}, learned)
    assert shares["t"] == "कमरों के प्रकार" and shares["b"] == f"{SENTENCE} {SENTENCE}"
    assert "जड़ें" not in " ".join(shares.values())


def test_indented_paragraph_that_goes_on_overleaf_is_justified():
    assert infer_block_alignment((48, 0, 468, 24), 504, line_boxes=[(48, 0, 468, 11), (36, 13, 468, 24)]) == "justify"
    assert infer_block_alignment((300, 0, 468, 24), 504, line_boxes=[(300, 0, 468, 11), (380, 13, 468, 24)]) == "right"


@pytest.mark.parametrize("gap", ["\n\n", "\n"])
def test_header_above_the_saved_page_number_is_known_by_its_place(gap):
    layout = {"page_number": 117, "text_regions": [
        {"region_id": "h", "text": "Hidden Roots", "bbox": [60, 40, 220, 50], "font_size": 9.0},
        {"region_id": "n", "text": "109", "bbox": [360, 40, 380, 50], "font_size": 9.0},
        {"region_id": "o", "text": REST + ".", "bbox": [60, 70, 380, 100], "font_size": 11.0},
        {"region_id": "t", "text": "Search for the Roots", "bbox": [60, 110, 160, 124], "font_size": 11.0},
        {"region_id": "b", "text": OPEN + " " + REST + ".", "bbox": [60, 130, 380, 200], "font_size": 11.0},
    ]}  # fmt: skip
    text = f"{SENTENCE}\n\nअंतर्निहित आधार{gap}109{gap}आधारों की खोज\n\n{SENTENCE} {SENTENCE}"
    shares = _share_page_text(text, layout, {"h": "top"}, {}, {"hidden roots": "छिपे मूल"})
    assert shares["o"] == SENTENCE and shares["t"] == "आधारों की खोज" and shares["b"] == f"{SENTENCE} {SENTENCE}"
