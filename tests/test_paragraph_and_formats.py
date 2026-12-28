"""
tests/test_paragraph_and_formats.py
-----------------------------------
100% offline verification for:
  1. Paragraph-aware extraction (first-line indents, dehyphenation, bullets, headings, justify).
  2. End-to-end PDF first-line indent preservation after translation.
  3. Zero-dependency OOXML DOCX writer (w:ind firstLine, w:jc both, w:bidi, embedded PNG).
  4. Zero-dependency OOXML XLSX writer (frozen header, wrapped text, Unicode sharedStrings).
  5. Cross-format Book Library `convert_saved_book_file` (PDF -> DOCX, XLSX, PDF, HTML, TXT, MD).
  6. Headless guard (zero PySide6 / ui imports).
"""

from __future__ import annotations

import ast
import io
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pymupdf

from exporters.format_writers import render_structured_document
from exporters.universal_exact_exporter import build_universal_exact_copy
from ocr.hybrid_page_router import HybridPageRouter
from ocr.paragraph_structure import extract_paragraphs
from services.local_document_loader import convert_saved_book_file
from services.storage_manager import StorageManager, atomic_write_bytes, resolve_within
from web_app import mint_job_context


def _make_sample_png() -> bytes:
    doc = pymupdf.open()
    p = doc.new_page(width=120, height=80)
    p.draw_rect(p.rect, color=(0.2, 0.5, 0.7), fill=(0.2, 0.5, 0.7))
    png = p.get_pixmap(dpi=72).tobytes("png")
    doc.close()
    return png


def _make_indented_pdf_with_image() -> bytes:
    png = _make_sample_png()
    doc = pymupdf.open()
    p = doc.new_page(width=460, height=620)
    para1 = (
        "The hospitality industry depends on thoughtful service, careful planning, and consistent "
        "quality across every guest touchpoint in the property today."
    )
    para2 = (
        "Front office teams coordinate arrivals, departures, and special requests while housekeeping "
        "prepares rooms for the next guests arriving that evening."
    )
    css = "div{font-family:sans-serif;font-size:11pt;line-height:1.35;text-align:justify}p{margin:0 0 8pt 0;text-indent:24pt}"
    p.insert_htmlbox(pymupdf.Rect(40, 40, 420, 300), f"<div><p>{para1}</p><p>{para2}</p></div>", css=css)
    p.insert_image(pymupdf.Rect(140, 340, 320, 460), stream=png)
    raw = doc.tobytes()
    doc.close()
    return raw


def test_new_modules_headless_no_pyside6_or_ui_imports():
    for rel in (
        "ocr/paragraph_structure.py",
        "services/document_model.py",
        "exporters/format_writers.py",
    ):
        tree = ast.parse((PROJECT_ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("PySide6")
                    assert not alias.name.startswith("ui.")
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("PySide6")
                assert not node.module.startswith("ui.")


def test_paragraph_structure_unwraps_dehyphenates_and_detects_indent():
    lines = [
        {"bbox": [64.0, 40.0, 380.0, 52.0], "spans": [{"text": "First indented line with a hy-", "size": 11.0, "flags": 0}]},
        {"bbox": [40.0, 54.0, 380.0, 66.0], "spans": [{"text": "phenated word that wraps cleanly.", "size": 11.0, "flags": 0}]},
        {"bbox": [64.0, 74.0, 380.0, 86.0], "spans": [{"text": "Second indented paragraph starts here.", "size": 11.0, "flags": 0}]},
        {"bbox": [40.0, 88.0, 260.0, 100.0], "spans": [{"text": "And finishes smoothly.", "size": 11.0, "flags": 0}]},
    ]
    paras = extract_paragraphs(lines, page_median_font=11.0)
    assert len(paras) == 2
    assert "hyphenated" in paras[0]["text"]
    assert paras[0]["first_line_indent_pt"] >= 20.0
    assert paras[1]["first_line_indent_pt"] >= 20.0
    assert paras[0]["alignment"] == "justify"


def test_exact_pdf_preserves_first_line_indent_and_image():
    src = _make_indented_pdf_with_image()
    routed = HybridPageRouter().route_pdf(src)
    assert any(
        p["first_line_indent_pt"] >= 18.0
        for reg in routed["pages"][0]["text_regions"]
        for p in reg.get("paragraphs", [])
    )

    hi_para = (
        "हमारे होटल में आपका स्वागत है। हम हर अतिथि को बेहतरीन सेवा और आरामदायक "
        "प्रवास देने के लिए प्रतिबद्ध हैं और हर छोटे विवरण का ध्यान रखते हैं।"
    )
    res = build_universal_exact_copy(
        original_filename="indented.pdf",
        original_file_bytes=src,
        translate_texts_fn=lambda texts: [hi_para for _ in texts],
        target_lang="hin",
        doc_stem="indented",
    )
    assert res["page_count"] == 1
    assert res["collision_count"] == 0

    with pymupdf.open(stream=res["bytes"], filetype="pdf") as out_doc:
        assert len(out_doc[0].get_images(full=True)) == 1
        words = out_doc[0].get_text("words")
        lines = {}
        for w in words:
            lines.setdefault(round(w[1] / 3), []).append(w)
        ordered_x0 = [min(w[0] for w in lines[y]) for y in sorted(lines)]
        # At least one paragraph first line must start strictly right of its continuation line
        assert len(ordered_x0) >= 2
        assert ordered_x0[0] > ordered_x0[1] + 10.0


def test_zero_dependency_docx_and_xlsx_writers_with_indents_rtl_and_images(tmp_path: Path):
    src_pdf = tmp_path / "src_img.pdf"
    src_pdf.write_bytes(_make_indented_pdf_with_image())

    pages_ur = [
        {
            "page_number": 1,
            "original_text": "Welcome to our hotel.",
            "translated_text": "ہمارے ہوٹل میں خوش آمدید۔\n\nہم آپ کو بہترین سروس فراہم کرتے ہیں۔",
            "alignment": "justify",
            "first_line_indent_em": 2.0,
            "font_size": 12.0,
            "line_spacing": 1.5,
            "show_header": True,
            "header_text": "Hotel Guide",
            "show_page_numbers": True,
        }
    ]
    docx_res = render_structured_document(
        pages_ur,
        output_format="docx",
        target_lang="urd",
        doc_stem="urdu_book",
        source_pdf_path=str(src_pdf),
    )
    assert docx_res["format_ext"] == ".docx"
    assert docx_res["preserved_images"] == 1
    with zipfile.ZipFile(io.BytesIO(docx_res["bytes"]), "r") as zf:
        names = zf.namelist()
        assert any(n.startswith("word/media/") for n in names)
        doc_xml = zf.read("word/document.xml").decode("utf-8")
        doc_root = ET.fromstring(doc_xml)  # valid XML
        assert 'w:jc w:val="both"' in doc_xml
        assert 'w:firstLine=' in doc_xml
        assert "<w:bidi/>" in doc_xml
        assert "خوش آمدید" in "".join(doc_root.itertext())

    xlsx_res = render_structured_document(
        pages_ur,
        output_format="xlsx",
        target_lang="urd",
        doc_stem="urdu_book",
    )
    assert xlsx_res["format_ext"] == ".xlsx"
    with zipfile.ZipFile(io.BytesIO(xlsx_res["bytes"]), "r") as zf:
        ss_xml = zf.read("xl/sharedStrings.xml").decode("utf-8")
        sheet_xml = zf.read("xl/worksheets/sheet1.xml").decode("utf-8")
        ET.fromstring(ss_xml)
        ET.fromstring(sheet_xml)
        assert "خوش آمدید" in ss_xml
        assert 'state="frozen"' in sheet_xml


def test_book_library_convert_saved_book_file_all_formats(tmp_path: Path):
    storage = StorageManager(base_dir=tmp_path / "storage")
    ctx = mint_job_context("tenant_fmt", "user_fmt", "job_fmt_1")

    saved_pdf = resolve_within(storage.get_tenant_root(ctx), "books", "my_book", "hin", "my_book_hin.pdf")
    saved_pdf.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(saved_pdf, _make_indented_pdf_with_image())

    for fmt in ("docx", "xlsx", "pdf", "html", "txt", "md"):
        conv = convert_saved_book_file(saved_pdf, fmt, ctx=ctx, storage_manager=storage)
        assert conv["format_ext"] == f".{fmt}"
        assert len(conv["bytes"]) > 50
        if fmt in ("docx", "html", "pdf"):
            assert conv["preserved_images"] == 1
