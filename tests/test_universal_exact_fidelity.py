"""
tests/test_universal_exact_fidelity.py
--------------------------------------
100% offline end-to-end fidelity verification across ALL supported input formats:
  1. Digital PDF (embedded PNG picture + colored banner + text-over-banner + multi-column)
  2. Scanned PDF (image-only page)
  3. Uploaded Image (.png -> translated .png)
  4. DOCX (OOXML ZIP with embedded word/media/photo.png + header + body)
  5. PPTX (OOXML ZIP with embedded ppt/media/slide_pic.png + slide text)
  6. XLSX (OOXML ZIP with embedded xl/media/chart.png + sharedStrings + untouched formula)
  7. HTML (with <img> + CSS + RTL dir for Urdu)
  8. EPUB (with mimetype stored uncompressed + cover.png + XHTML chapter)
  9. Headless import guard (zero PySide6 / ui imports)
"""

from __future__ import annotations

import ast
import io
import sys
import zipfile
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pymupdf

from exporters.universal_exact_exporter import build_universal_exact_copy


def _make_sample_png_bytes() -> bytes:
    doc = pymupdf.open()
    p = doc.new_page(width=120, height=80)
    p.draw_rect(p.rect, color=(0.1, 0.5, 0.8), fill=(0.1, 0.5, 0.8))
    png = p.get_pixmap(dpi=72).tobytes("png")
    doc.close()
    return png


def _mock_hindi_batch(texts: List[str]) -> List[str]:
    return [f"हमारे होटल में स्वागत है ({idx + 1})।" for idx, _t in enumerate(texts)]


def _mock_urdu_batch(texts: List[str]) -> List[str]:
    return [f"ہمارے ہوٹل میں خوش آمدید ({idx + 1})۔" for idx, _t in enumerate(texts)]


def test_universal_exact_exporter_headless_no_pyside6_or_ui():
    tree = ast.parse((PROJECT_ROOT / "exporters/universal_exact_exporter.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("PySide6")
                assert not alias.name.startswith("ui.")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("PySide6")
            assert not node.module.startswith("ui.")


def test_digital_pdf_preserves_pictures_banners_and_deletes_old_english():
    png_bytes = _make_sample_png_bytes()
    doc = pymupdf.open()
    p = doc.new_page(width=595, height=842)
    # Colored header banner with white text directly on top
    p.draw_rect(pymupdf.Rect(40, 40, 555, 110), color=(0.15, 0.3, 0.55), fill=(0.15, 0.3, 0.55))
    p.insert_text(pymupdf.Point(60, 82), "Grand Hotel Handbook", fontsize=18, color=(1, 1, 1))
    # Embedded raster picture on the right
    p.insert_image(pymupdf.Rect(340, 150, 540, 290), stream=png_bytes)
    # Body paragraph on the left
    p.insert_text(pymupdf.Point(40, 180), "Welcome to our luxury hospitality guide.", fontsize=12)
    input_pdf = doc.tobytes()
    doc.close()

    res = build_universal_exact_copy(
        original_filename="handbook.pdf",
        original_file_bytes=input_pdf,
        translate_texts_fn=_mock_hindi_batch,
        source_lang="eng",
        target_lang="hin",
        doc_stem="handbook",
    )
    assert res["format_ext"] == ".pdf"
    assert res["page_count"] == 1
    assert res["collision_count"] == 0
    assert res["preserved_images"] >= 1

    with pymupdf.open(stream=res["bytes"], filetype="pdf") as out_doc:
        out_page = out_doc[0]
        # 100% picture preservation
        assert len(out_page.get_images(full=True)) == 1
        # Colored banner preserved
        assert len(out_page.get_drawings()) >= 1
        # Old English text truly deleted (zero ghost text) & Hindi present
        extracted = out_page.get_text("text")
        assert "Grand Hotel Handbook" not in extracted
        assert "luxury hospitality" not in extracted
        assert any("\u0900" <= ch <= "\u097f" for ch in extracted)


def test_scanned_pdf_and_png_image_exact_format_copies():
    png_bytes = _make_sample_png_bytes()

    # 1. Scanned image-only PDF
    sdoc = pymupdf.open()
    sp = sdoc.new_page(width=595, height=842)
    sp.insert_image(sp.rect, stream=png_bytes)
    scan_pdf_bytes = sdoc.tobytes()
    sdoc.close()

    res_scan = build_universal_exact_copy(
        original_filename="scan.pdf",
        original_file_bytes=scan_pdf_bytes,
        translated_pages=[{"page_number": 1, "translated_text": "हमारे होटल में आपका स्वागत है।"}],
        target_lang="hin",
        doc_stem="scan",
    )
    assert res_scan["format_ext"] == ".pdf"
    assert res_scan["page_count"] == 1
    assert res_scan["preserved_images"] == 1
    # Solid blue image-only page has 0 OCR blocks; KLINGUA keeps the photo 100% intact
    # (never paints a white box over it) and flags missing_text_pages rather than silently dropping text.
    assert 1 in (res_scan.get("missing_text_pages") or [])
    with pymupdf.open(stream=res_scan["bytes"], filetype="pdf") as od:
        assert len(od[0].get_images(full=True)) == 1

    # 2. Uploaded PNG image -> translated PNG image
    res_img = build_universal_exact_copy(
        original_filename="poster.png",
        original_file_bytes=png_bytes,
        translated_pages=[{"page_number": 1, "translated_text": "हमारे होटल में आपका स्वागत है।"}],
        target_lang="hin",
        doc_stem="poster",
    )
    assert res_img["format_ext"] == ".png"
    assert res_img["mime"] == "image/png"
    assert res_img["bytes"][:8] == b"\x89PNG\r\n\x1a\n"


def test_docx_ooxml_clone_preserves_pictures_and_translates_in_place():
    png_bytes = _make_sample_png_bytes()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "word/document.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p><w:r><w:t>Welcome to our hotel.</w:t></w:r></w:p></w:body></w:document>",
        )
        zf.writestr(
            "word/header1.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:p><w:r><w:t>Hotel Guide Header</w:t></w:r></w:p></w:hdr>",
        )
        zf.writestr("word/media/photo.png", png_bytes)

    res = build_universal_exact_copy(
        original_filename="guide.docx",
        original_file_bytes=buf.getvalue(),
        translate_texts_fn=_mock_urdu_batch,
        target_lang="urd",
        doc_stem="guide",
    )
    assert res["format_ext"] == ".docx"
    assert res["preserved_images"] == 1
    with zipfile.ZipFile(io.BytesIO(res["bytes"]), "r") as zout:
        assert zout.read("word/media/photo.png") == png_bytes
        doc_xml = zout.read("word/document.xml").decode("utf-8")
        hdr_xml = zout.read("word/header1.xml").decode("utf-8")
        assert "خوش آمدید" in doc_xml
        assert "خوش آمدید" in hdr_xml
        assert "bidi" in doc_xml


def test_pptx_and_xlsx_ooxml_clones_preserve_pictures_and_formulas():
    png_bytes = _make_sample_png_bytes()

    # PPTX
    pbuf = io.BytesIO()
    with zipfile.ZipFile(pbuf, "w") as zf:
        zf.writestr(
            "ppt/slides/slide1.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            "<p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Welcome Slide</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>",
        )
        zf.writestr("ppt/media/slide_pic.png", png_bytes)

    res_p = build_universal_exact_copy(
        original_filename="deck.pptx",
        original_file_bytes=pbuf.getvalue(),
        translate_texts_fn=_mock_hindi_batch,
        target_lang="hin",
        doc_stem="deck",
    )
    assert res_p["format_ext"] == ".pptx"
    assert res_p["preserved_images"] == 1
    with zipfile.ZipFile(io.BytesIO(res_p["bytes"]), "r") as zout:
        assert zout.read("ppt/media/slide_pic.png") == png_bytes
        assert "स्वागत" in zout.read("ppt/slides/slide1.xml").decode("utf-8")

    # XLSX (with embedded image + formula untouched!)
    xbuf = io.BytesIO()
    with zipfile.ZipFile(xbuf, "w") as zf:
        zf.writestr(
            "xl/sharedStrings.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            "<si><t>Guest Revenue</t></si></sst>",
        )
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            "<sheetData><row r='1'><c r='A1' t='s'><v>0</v></c><c r='B1'><f>SUM(C1:C5)</f><v>100</v></c></row></sheetData></worksheet>",
        )
        zf.writestr("xl/media/chart.png", png_bytes)

    res_x = build_universal_exact_copy(
        original_filename="report.xlsx",
        original_file_bytes=xbuf.getvalue(),
        translate_texts_fn=_mock_hindi_batch,
        target_lang="hin",
        doc_stem="report",
    )
    assert res_x["format_ext"] == ".xlsx"
    assert res_x["preserved_images"] == 1
    with zipfile.ZipFile(io.BytesIO(res_x["bytes"]), "r") as zout:
        assert zout.read("xl/media/chart.png") == png_bytes
        assert "स्वागत" in zout.read("xl/sharedStrings.xml").decode("utf-8")
        assert "<f>SUM(C1:C5)</f>" in zout.read("xl/worksheets/sheet1.xml").decode("utf-8")


def test_html_and_epub_preserve_images_css_and_translate_in_place():
    png_bytes = _make_sample_png_bytes()

    # HTML
    raw_html = (
        '<!DOCTYPE html><html><head><style>.hero{color:navy;}</style></head>'
        '<body><img src="photo.png" alt="pic"/><p class="hero">Welcome to our hotel.</p></body></html>'
    ).encode("utf-8")
    res_h = build_universal_exact_copy(
        original_filename="page.html",
        original_file_bytes=raw_html,
        translate_texts_fn=_mock_urdu_batch,
        target_lang="urd",
        doc_stem="page",
    )
    assert res_h["format_ext"] == ".html"
    assert res_h["preserved_images"] == 1
    out_h = res_h["bytes"].decode("utf-8")
    assert '<img src="photo.png" alt="pic"/>' in out_h
    assert ".hero{color:navy;}" in out_h
    assert 'dir="rtl"' in out_h
    assert "خوش آمدید" in out_h

    # EPUB
    ebuf = io.BytesIO()
    with zipfile.ZipFile(ebuf, "w") as zf:
        zf.writestr("mimetype", b"application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr("OEBPS/images/cover.png", png_bytes)
        zf.writestr(
            "OEBPS/ch1.xhtml",
            '<html><body><img src="images/cover.png"/><h1>Chapter One</h1><p>Welcome guest.</p></body></html>',
        )
    res_e = build_universal_exact_copy(
        original_filename="novel.epub",
        original_file_bytes=ebuf.getvalue(),
        translate_texts_fn=_mock_hindi_batch,
        target_lang="hin",
        doc_stem="novel",
    )
    assert res_e["format_ext"] == ".epub"
    assert res_e["preserved_images"] == 1
    with zipfile.ZipFile(io.BytesIO(res_e["bytes"]), "r") as zout:
        infos = zout.infolist()
        assert infos[0].filename == "mimetype"
        assert infos[0].compress_type == zipfile.ZIP_STORED
        assert zout.read("OEBPS/images/cover.png") == png_bytes
        ch1 = zout.read("OEBPS/ch1.xhtml").decode("utf-8")
        assert '<img src="images/cover.png"/>' in ch1
        assert "स्वागत" in ch1
