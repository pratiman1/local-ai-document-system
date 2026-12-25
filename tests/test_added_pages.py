"""A page is only set as one column, with a page added, when its text cannot stay readable where the original has it."""

import sys
from pathlib import Path

import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from exporters import layout_math
from exporters.book_navigation import restore_navigation
from exporters.universal_exact_exporter import _final_page_numbers, export_exact_pdf_copy, find_pages_missing_text

SENTENCE = "बाग़ के माली शाम को काम पूरा करके धीरे धीरे अपने घर लौट आए। "
ENGLISH = "The gardeners finished their work in the evening and slowly went home again to rest. "


def _book():
    doc = pymupdf.open()
    for number in (1, 2, 3):
        page = doc.new_page(width=420, height=595)
        page.insert_text((50, 40), f"The Old Garden   {number}", fontsize=9)
        page.insert_textbox(pymupdf.Rect(50, 70, 370, 300), ENGLISH * 11, fontsize=11)
        page.insert_textbox(pymupdf.Rect(70, 310, 370, 540), ENGLISH * 10, fontsize=11)
    doc.set_toc([[1, "One", 1], [1, "Three", 3]])
    return doc.tobytes()


def _export(count):
    pages = [
        {"page_number": n, "translated_text": "\n\n".join([(SENTENCE * (count if n == 2 else 3)).strip()] * 2)}
        for n in (1, 2, 3)
    ]
    return export_exact_pdf_copy(_book(), translated_pages=pages, source_lang="eng", target_lang="hin", translate_images=False)


def test_a_page_whose_text_fits_with_slightly_smaller_type_keeps_its_place_and_header():
    result = _export(24)
    assert result["page_count"] == 3 and result["missing_text_pages"] == []
    with pymupdf.open(stream=result["bytes"], filetype="pdf") as out:
        assert "Garden" in out[1].get_text("text")


class _WideFont(pymupdf.Font):
    """Stands for a font with wide letters, for which the invisible text layer is made very small."""

    def text_length(self, *args, **kwargs):
        return 2.5 * super().text_length(*args, **kwargs)


def test_the_size_of_the_invisible_text_does_not_add_a_page(monkeypatch):
    script_font = _WideFont(fontfile=layout_math.resolve_script_font_path("hin"))
    monkeypatch.setitem(layout_math._PYMUPDF_FONT_OBJ_CACHE, "hin", script_font)
    result = _export(24)
    with pymupdf.open(stream=result["bytes"], filetype="pdf") as out:
        spans = [s for b in out[1].get_text("dict")["blocks"] for line in b.get("lines", ()) for s in line["spans"]]
        assert min(s["size"] for s in spans if s["text"].strip()) < 7.0
    assert result["page_count"] == 3


def test_the_regular_cut_of_a_font_is_preferred():
    names = ["NotoSansDevanagari-Black.ttf", "NotoSansDevanagari[wdth,wght].ttf", "NotoSansDevanagari-Regular.ttf"]
    ordered = sorted(map(Path, names), key=layout_math._plainest_first)
    assert [file.name for file in ordered] == [names[2], names[1], names[0]]


def test_an_added_page_moves_bookmarks_and_is_not_reported_as_missing_text():
    result = _export(60)
    assert result["page_count"] > 3 and result["missing_text_pages"] == []
    with pymupdf.open(stream=result["bytes"], filetype="pdf") as out:
        assert [entry[2] for entry in out.get_toc()] == [1, result["page_count"]]


def test_positions_after_added_pages():
    added = {"code": "WP1_CONTINUATION_PAGE_INSERTED", "page_number": 2}
    assert _final_page_numbers(4, [added, added, {"code": "OTHER", "page_number": 1}]) == {1: 1, 2: 2, 3: 5, 4: 6}


def test_links_lead_to_the_moved_page():
    source, target = pymupdf.open(), pymupdf.open()
    for _ in range(3):
        source.new_page()
    for _ in range(4):
        target.new_page()
    source[2].insert_link({"kind": pymupdf.LINK_GOTO, "from": pymupdf.Rect(10, 10, 50, 20), "page": 2})
    restore_navigation(source, target, [], positions={1: 1, 2: 2, 3: 4})
    assert [link["page"] for link in target[3].get_links()] == [3]
    assert find_pages_missing_text(target.tobytes(), {3: ""}, "hin", positions={1: 1, 2: 2, 3: 4}) == []
