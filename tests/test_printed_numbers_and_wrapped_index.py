"""A page number saved in the page text is not drawn twice, and an index whose lines were kept is still sorted."""

from exporters.index_matching import match_index
from exporters.universal_exact_exporter import _without_printed_numbers
from extractors.index_pages import IndexEntry, _drop_running_header


def _region(rid, text):
    return {"region_id": rid, "text": text}


def test_a_page_number_in_other_digits_is_left_out_of_the_page_text():
    regions = [_region("n", "242"), _region("b", "Body text of the page.")]
    assert _without_printed_numbers([["۲۴۲", "عنوان"], ["متن"]], regions, {}) == [["عنوان"], ["متن"]]


def test_a_number_that_is_not_printed_on_the_page_stays():
    regions = [_region("b", "Body text of the page.")]
    assert _without_printed_numbers([["1947"], ["متن"]], regions, {}) == [["1947"], ["متن"]]


def _entry(text):
    heading = text.split(",")[0]
    fields = {"text": text, "heading": heading}
    entry = IndexEntry.__new__(IndexEntry)
    for name in IndexEntry.__dataclass_fields__:
        object.__setattr__(entry, name, fields.get(name, () if name == "lines" else 0))
    return entry


def test_page_numbers_that_wrap_stay_with_their_entry():
    entries = [_entry("Jihad, 237, 246, 278."), _entry("Jinn, 24, 104.")]
    found = match_index([(1, entry) for entry in entries], {1: "جہاد، 237، 246،\n278۔\nجن، 24، 104۔"})
    assert found.texts == ["جہاد، 237، 246، 278۔", "جن، 24، 104۔"]


def test_a_running_header_is_not_the_heading_of_numbers_that_run_over():
    def line(text, x, bottom):
        return {"text": text, "bbox": (x, bottom - 10, x + 100, bottom)}

    left = [line("302", 118, 145), line("222, 261, 262,", 143, 165)]
    right = [line("Almighty God in Islam", 371, 145), line("161, 162, 179,", 329, 165)]
    _drop_running_header([left, right], 16.0)
    assert [ln["text"] for ln in right] == ["161, 162, 179,"]
    assert [ln["text"] for ln in left] == ["222, 261, 262,"]
