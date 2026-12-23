"""Page text shared across PDF regions must follow region size, or small regions render in tiny text."""

from __future__ import annotations

from exporters.universal_exact_exporter import _split_text_by_region_size

SENTENCE = "यह एक वाक्य है।"


def test_share_follows_region_size():
    out = _split_text_by_region_size([" ".join([SENTENCE] * 20)], ["x" * 100, "x" * 100, "x" * 800])
    assert [chunk.count("।") for chunk in out] == [2, 2, 16]


def test_extra_paragraphs_are_not_dumped_into_the_last_region():
    out = _split_text_by_region_size([SENTENCE] * 10, ["x" * 500, "x" * 500])
    assert [chunk.count("।") for chunk in out] == [5, 5]


def test_nothing_is_lost_and_order_is_kept():
    paragraphs = [f"वाक्य {i} है।" for i in range(9)]
    out = _split_text_by_region_size(paragraphs, ["x" * 10, "x" * 300, "x" * 40, "x" * 5])
    assert " ".join(out).split() == " ".join(paragraphs).split()
    assert all(out)


def test_fewer_sentences_than_regions_leaves_trailing_regions_empty():
    assert _split_text_by_region_size([SENTENCE], ["a", "b", "c"]) == [SENTENCE, "", ""]
