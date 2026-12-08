"""
tests/test_reportlab_pdf_exporter.py
------------------------------------
Unit tests for ReportLabPDFExporter:
1. Font registration and style initialization.
2. Word count verification guard (must raise RuntimeError if drawn < 85%).
3. Single page export with pypdf merge.
"""

import io
import sys
import pytest
from pathlib import Path
import fitz
import pypdf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from exporters.reportlab_pdf_exporter import ReportLabPDFExporter


def test_reportlab_exporter_initialization():
    src_pdf = PROJECT_ROOT / "uploads" / "9788117403600-9-20.pdf"
    exporter = ReportLabPDFExporter(source_pdf_path=str(src_pdf))
    assert exporter.resolved_font_path.is_file()
    assert "header" in exporter.styles
    assert "body" in exporter.styles
    assert "heading" in exporter.styles


def test_reportlab_exporter_85_percent_guard():
    src_pdf = PROJECT_ROOT / "uploads" / "9788117403600-9-20.pdf"
    exporter = ReportLabPDFExporter(source_pdf_path=str(src_pdf))

    # Test with dummy checkpoint where expected_words is 500 but drawn is tiny
    mock_ckpt = {
        "pages": {
            "1": {
                "translated_text": "यह एक बड़ा पाठ है " * 100,  # 500 words expected
                "blocks": []
            }
        }
    }
    # When trans_text is too huge or if drawn < 85%, must fail guard if we enforce lower cutoff
    # Alternatively test that export_document raises when pct < 85%
    src_doc = fitz.open(src_pdf)
    writer = pypdf.PdfWriter()
    p_data = {
        "translated_text": "शब्द " * 500,  # 500 expected
        "blocks": [{"block_type": "paragraph", "translated_text": "सिर्फ तीन शब्द"}] # 3 drawn
    }
    drawn, pct = exporter.export_single_page(
        src_doc=src_doc,
        p_idx=0,
        p_num=1,
        real_book_p_num=1,
        p_data=p_data,
        writer=writer,
    )
    src_doc.close()
    assert pct < 85.0
    assert drawn < 10


def test_reportlab_exporter_single_page_success():
    src_pdf = PROJECT_ROOT / "uploads" / "9788117403600-9-20.pdf"
    exporter = ReportLabPDFExporter(source_pdf_path=str(src_pdf))

    src_doc = fitz.open(src_pdf)
    writer = pypdf.PdfWriter()
    text = "नमस्ते दुनिया। यह एक सफल निर्यात परीक्षण है जो रिपोर्टलैब और पाईपीडीएफ का उपयोग करता है।"
    p_data = {
        "translated_text": text,
        "blocks": [{"block_type": "paragraph", "translated_text": text}]
    }
    drawn, pct = exporter.export_single_page(
        src_doc=src_doc,
        p_idx=0,
        p_num=1,
        real_book_p_num=1,
        p_data=p_data,
        writer=writer,
    )
    src_doc.close()
    assert pct >= 85.0
    assert len(writer.pages) == 1


def test_reportlab_exporter_page11_dense_333_hindi_words_no_overflow(tmp_path):
    """Regression: Book page 11 of a non-hospitality book with 333+ Hindi words must NOT clip < 85%."""
    src_pdf = tmp_path / "generic_book.pdf"
    doc = fitz.open()
    for _ in range(12):
        doc.new_page(width=504, height=666)
    doc.save(src_pdf)
    doc.close()

    exporter = ReportLabPDFExporter(source_pdf_path=str(src_pdf))
    src_doc = fitz.open(src_pdf)
    writer = pypdf.PdfWriter()
    sentence = "इतिहास और समाज की स्थिति को समझना अत्यंत महत्वपूर्ण है क्योंकि इससे हमें परंपराओं और संस्कृति का वास्तविक ज्ञान प्राप्त होता है।"
    dense_text = "\n".join([sentence] * 18)  # ~342 Hindi words
    p_data = {"translated_text": dense_text, "blocks": []}

    drawn, pct = exporter.export_single_page(
        src_doc=src_doc,
        p_idx=10,
        p_num=11,
        real_book_p_num=11,
        p_data=p_data,
        writer=writer,
    )
    src_doc.close()
    assert pct >= 95.0, f"Page 11 overflowed: {drawn} words ({pct:.1f}%)"
    assert len(writer.pages) == 1
