"""
tests/test_output_viewer_hitl.py
--------------------------------
100% offline deterministic tests for:
  - `services/output_viewer.py` (PDF single-page PNG rasterization, DOCX/XLSX/HTML/TXT preview)
  - `services/hitl_refiner.py` (HITL prompt correction, XSS-safe diff, safety gate, undo stack, live rebuild)
  - Headless AST guard (zero PySide6 / ui/ imports, zero shell=True)
"""

from __future__ import annotations

import ast
import io
from pathlib import Path

import pymupdf
from PIL import Image

from exporters.format_writers import render_structured_document
from services.hitl_refiner import (
    HitlRevisionHistory,
    apply_hitl_prompt_correction,
    build_xss_safe_word_diff_html,
    rebuild_validated_output,
)
from services.output_viewer import (
    extract_editable_pages_from_bytes,
    extract_structured_preview,
    get_output_preview_metadata,
    render_pdf_page_preview_png,
)


def _sample_pages():
    return [
        {
            "page_number": 1,
            "original_text": "In 1857, the uprising was led by brave soldiers across North India.",
            "translated_text": "1857 में, विद्रोह उत्तर भारत के बहादुर सैनिकों द्वारा किया गया था।",
        },
        {
            "page_number": 2,
            "original_text": "The Maurya Empire established strong administration across the subcontinent.",
            "translated_text": "मौर्य साम्राज्य ने उपमहाद्वीप में मजबूत प्रशासन स्थापित किया।",
        },
    ]


def test_pdf_single_page_preview_and_clamping():
    pdf_art = render_structured_document(
        _sample_pages(),
        output_format="pdf",
        target_lang="hin",
        doc_stem="history_book",
    )
    meta = get_output_preview_metadata(pdf_art["bytes"], pdf_art["filename"])
    assert meta["format_ext"] == ".pdf"
    assert meta["page_count"] == 2
    assert meta["supports_visual_pages"] is True

    # Page 2 preview renders a valid PNG image
    p2 = render_pdf_page_preview_png(pdf_art["bytes"], page_number=2, dpi=110)
    assert p2["page_number"] == 2
    assert p2["page_count"] == 2
    assert p2["png_bytes"].startswith(b"\x89PNG\r\n\x1a\n")
    im = Image.open(io.BytesIO(p2["png_bytes"]))
    assert im.width > 100 and im.height > 100
    assert "मजबूत" in p2["page_text"]
    assert "Page 2" in p2["page_text"]

    # Out-of-range page numbers clamp safely without crashing
    clamped = render_pdf_page_preview_png(pdf_art["bytes"], page_number=999, dpi=110)
    assert clamped["page_number"] == 2


def test_docx_xlsx_html_txt_structured_previews():
    pages = _sample_pages()

    docx_art = render_structured_document(pages, output_format="docx", target_lang="hin", doc_stem="book")
    docx_prev = extract_structured_preview(docx_art["bytes"], docx_art["filename"], page_number=1)
    assert docx_prev["kind"] == "docx"
    assert "1857" in docx_prev["text_preview"]

    xlsx_art = render_structured_document(pages, output_format="xlsx", target_lang="hin", doc_stem="book")
    xlsx_prev = extract_structured_preview(xlsx_art["bytes"], xlsx_art["filename"], page_number=1)
    assert xlsx_prev["kind"] == "xlsx"
    assert len(xlsx_prev["headers"]) == 5
    assert len(xlsx_prev["rows"]) >= 2

    html_art = render_structured_document(pages, output_format="html", target_lang="hin", doc_stem="book")
    html_prev = extract_structured_preview(html_art["bytes"], html_art["filename"], page_number=1)
    assert html_prev["kind"] == "html"
    assert "<html" in html_prev["html"].lower()

    txt_art = render_structured_document(pages, output_format="txt", target_lang="hin", doc_stem="book")
    txt_prev = extract_structured_preview(txt_art["bytes"], txt_art["filename"], page_number=1)
    assert txt_prev["kind"] == "text"
    assert "1857" in txt_prev["text_preview"]

    extracted = extract_editable_pages_from_bytes(docx_art["bytes"], docx_art["filename"])
    assert len(extracted) >= 1
    assert "1857" in extracted[0]["translated_text"]


def test_hitl_prompt_correction_diff_safety_and_xss_escaping():
    pages = _sample_pages()

    # Mock LLM that polishes Hindi naturally while preserving 1857
    def _mock_llm(_req):
        return "1857 में उत्तर भारत के वीर सैनिकों ने इस महासंग्राम का नेतृत्व किया।"

    res = apply_hitl_prompt_correction(
        pages,
        user_prompt="Make the Hindi more literary and avoid passive phrasing",
        page_numbers=[1],
        target_lang="hin",
        transport_fn=_mock_llm,
    )
    assert res["changed_pages"] == 1
    assert len(res["diffs"]) == 1
    d1 = res["diffs"][0]
    assert d1["page_number"] == 1
    assert d1["changed"] is True
    assert d1["safety_valid"] is True
    assert "महासंग्राम" in res["proposed_pages"][0]["translated_text"]
    # Page 2 must remain untouched when scope is [1]
    assert res["proposed_pages"][1]["translated_text"] == pages[1]["translated_text"]
    # Original input list must not be mutated
    assert "महासंग्राम" not in pages[0]["translated_text"]

    # XSS escaping test in word-level diff HTML
    xss_diff = build_xss_safe_word_diff_html("Hello <script>alert(1)</script>", "Hello <b>world</b>")
    assert "<script>" not in xss_diff
    assert "&lt;script&gt;" in xss_diff


def test_hitl_revision_history_undo_and_live_output_rebuild():
    pages_v1 = _sample_pages()
    hist = HitlRevisionHistory(max_revisions=5)
    assert hist.push(pages_v1, label="Initial") == 1
    assert hist.can_undo is False

    pages_v2 = [dict(p) for p in pages_v1]
    pages_v2[0]["translated_text"] = "1857 में उत्तर भारत के वीर सैनिकों ने ऐतिहासिक नेतृत्व किया।"
    assert hist.push(pages_v2, label="Prompt: Literary tone") == 2
    assert hist.can_undo is True
    assert len(hist.history_labels()) == 2

    # Rebuild PDF & DOCX from validated v2 pages
    rebuilt_pdf = rebuild_validated_output(
        pages_v2, output_format="pdf", target_lang="hin", doc_stem="validated_book"
    )
    with pymupdf.open(stream=rebuilt_pdf["bytes"], filetype="pdf") as doc:
        assert len(doc) == 2
        p1_txt = doc[0].get_text()
        assert "1857" in p1_txt and "वीर" in p1_txt

    rebuilt_docx = rebuild_validated_output(
        pages_v2, output_format="docx", target_lang="hin", doc_stem="validated_book"
    )
    docx_prev = extract_structured_preview(rebuilt_docx["bytes"], rebuilt_docx["filename"])
    assert "ऐतिहासिक" in docx_prev["text_preview"]

    # Undo restores v1 cleanly
    restored = hist.undo()
    assert restored is not None
    assert "द्वारा किया गया था" in restored[0]["translated_text"]
    assert hist.can_undo is False


def test_viewer_and_hitl_modules_are_headless_pure_python():
    root = Path(__file__).resolve().parents[1]
    for rel in ("services/output_viewer.py", "services/hitl_refiner.py"):
        tree = ast.parse((root / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("PySide6", "ui."))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith(("PySide6", "ui."))
            elif isinstance(node, ast.keyword) and node.arg == "shell":
                assert isinstance(node.value, ast.Constant) and node.value.value is False
