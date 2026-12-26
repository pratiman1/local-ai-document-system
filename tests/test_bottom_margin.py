"""Translated text is often longer than the source. It may use empty space below, but not the bottom margin."""

import pymupdf

from exporters.layout_math import _lowest_text_y
from exporters.universal_exact_exporter import export_exact_pdf_copy

WIDTH, HEIGHT = 420, 600


def test_long_translation_stays_above_the_bottom_margin(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = pymupdf.open()
    page = source.new_page(width=WIDTH, height=HEIGHT)
    english = "The servants of God keep the law and the law keeps them in every age. "
    page.insert_textbox(pymupdf.Rect(50, 300, 370, 535), english * 8, fontsize=11)
    source.save("src.pdf")
    source.close()
    urdu = "خدا کے بندے قانون کی پابندی کرتے ہیں اور قانون ہر زمانے میں ان کی حفاظت کرتا ہے۔ "

    result = export_exact_pdf_copy(
        "src.pdf",
        translated_pages=[{"page_number": 1, "translated_text": urdu * 22}],
        source_lang="eng",
        target_lang="urd",
        tenant_id="local",
    )

    words = pymupdf.open(stream=result["bytes"], filetype="pdf")[0].get_text("words")
    assert words and all((w[1] + w[3]) / 2 <= HEIGHT * 0.92 for w in words)


def test_a_footnote_printed_low_keeps_its_place_and_a_folio_does_not_open_the_margin():
    page = pymupdf.open().new_page(width=WIDTH, height=HEIGHT)
    body = {"bbox": [50, 100, 370, 400], "text": "Body text."}
    folio = {"bbox": [200, 570, 220, 582], "text": "17"}
    footnote = {"bbox": [50, 560, 370, 575], "text": "See the preface."}

    assert _lowest_text_y(page, [body, folio]) == HEIGHT * 0.92
    assert _lowest_text_y(page, [body, footnote]) == 575
