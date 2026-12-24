"""Contents rows and running headers must keep their columns; lone headings have fixed wording."""

import pymupdf

from exporters.universal_exact_exporter import export_exact_pdf_copy
from ocr.hybrid_page_router import extract_digital_page_layout


def _page_with(rows):
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    for x, y, text in rows:
        page.insert_text((x, y), text, fontsize=11)
    return doc


def test_contents_row_keeps_number_title_and_page_number_apart() -> None:
    doc = _page_with([(130, 300, "2."), (151, 300, "God Almighty, the Supreme Power"), (467, 300, "33")])

    regions = extract_digital_page_layout(doc[0], 1)["text_regions"]

    assert [r["text"] for r in regions] == ["2.", "God Almighty, the Supreme Power", "33"]
    assert len({r["region_id"] for r in regions}) == 3


def test_wrapped_prose_stays_one_block() -> None:
    doc = _page_with([(120, 300, "Reality is, therefore, essentially spirit. But there"),
                      (120, 313, "are degrees of spirit in the history of thought.")])

    assert len(extract_digital_page_layout(doc[0], 1)["text_regions"]) == 1


def test_lone_contents_heading_is_not_left_to_the_model() -> None:
    doc = _page_with([(118, 221, "Contents"), (151, 300, "God's Concept and His Existence in the Quran")])

    result = export_exact_pdf_copy(
        doc.tobytes(), translate_texts_fn=lambda texts: ["प्रस्तावना" for _ in texts], target_lang="hin"
    )

    assert "विषय-सूची" in result["translated_regions"].values()


def test_page_numbers_and_roman_folios_are_left_as_printed() -> None:
    doc = _page_with([(151, 298, "Preface to the second edition"), (466, 298, "vii"), (472, 322, "1")])

    result = export_exact_pdf_copy(
        doc.tobytes(), translate_texts_fn=lambda texts: ["प्रस्तावना का दूसरा संस्करण" for _ in texts], target_lang="hin"
    )

    with pymupdf.open(stream=result["bytes"], filetype="pdf") as out:
        words = out[0].get_text().split()
    assert "vii" in words and "1" in words


def test_quotation_ending_beside_its_verse_reference_is_not_cut() -> None:
    doc = _page_with([(151, 300, "There is the Scripture wherein there is guidance for"), (151, 313, "them."),
                      (440, 313, "(2: 2, 3)")])

    texts = [r["text"] for r in extract_digital_page_layout(doc[0], 1)["text_regions"]]

    assert any("guidance for" in t and "them." in t for t in texts)
