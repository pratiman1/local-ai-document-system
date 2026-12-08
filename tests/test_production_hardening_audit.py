"""
tests/test_production_hardening_audit.py
----------------------------------------
100% offline regression tests for production hardening fixes discovered during the
full codebase audit:
  1. `write_structured_pdf` empty-pages safety + bundled Indic/RTL font loading.
  2. `write_structured_xlsx` Excel 32,767-char cell cap safety.
  3. `translate_image_bytes` RGBA transparent PNG white-bg compositing & pixel bomb cap.
  4. `export_exact_docx_copy` stripping illegal XML 1.0 control chars (`\\x0c`, `\\x00`).
  5. `convert_saved_book_file` tenant path ownership enforcement on JSON `input_pdf_path`.
  6. `run_literary_copy_editor_pass` stripping echoed `<previous_page_ending>` tags.
  7. `indictrans_openai_bridge` 413 Payload Too Large & 400 Bad Request handling.
  8. `web_app.py` zero unsanitized raw `st.error(...exc/err...)` leaks.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import pymupdf
from PIL import Image, ImageDraw

from exporters.format_writers import write_structured_pdf, write_structured_xlsx
from exporters.image_text_translator import translate_image_bytes
from exporters.universal_exact_exporter import export_exact_docx_copy
from services.indictrans_openai_bridge import create_bridge_server
from services.local_document_loader import convert_saved_book_file
from services.publishing_pipeline import run_literary_copy_editor_pass
from services.storage_manager import StorageManager
from services.tenant_context import TenantJobContext


def test_write_structured_pdf_handles_empty_pages_and_indic_text():
    empty_pdf = write_structured_pdf([], target_lang="hin", book_title="Empty")
    with pymupdf.open(stream=empty_pdf, filetype="pdf") as doc:
        assert len(doc) == 1

    hi_pdf = write_structured_pdf(
        [
            {
                "page_number": 1,
                "width_pt": 595.0,
                "height_pt": 842.0,
                "margin_pt": 54.0,
                "blocks": [
                    {
                        "type": "paragraph",
                        "text": "भारत का इतिहास अत्यंत समृद्ध और विविधतापूर्ण है।",
                        "alignment": "justify",
                        "first_line_indent_pt": 18.0,
                        "font_size": 11.5,
                        "line_spacing": 1.45,
                        "space_after_pt": 6.0,
                    }
                ],
            }
        ],
        target_lang="hin",
        book_title="इतिहास",
    )
    with pymupdf.open(stream=hi_pdf, filetype="pdf") as doc:
        assert len(doc) == 1
        assert "भारत" in doc[0].get_text()


def test_write_structured_xlsx_caps_oversized_cell_strings():
    huge_text = "अ" * 40000
    xlsx_bytes = write_structured_xlsx(
        [
            {
                "page_number": 1,
                "original_text": huge_text,
                "translated_text": huge_text,
                "blocks": [{"type": "paragraph", "text": huge_text}],
            }
        ],
        target_lang="hin",
    )
    with zipfile.ZipFile(io.BytesIO(xlsx_bytes), "r") as zf:
        ss_xml = zf.read("xl/sharedStrings.xml").decode("utf-8")
        root = ET.fromstring(ss_xml)
        for t_el in root.iter():
            if t_el.tag.endswith("}t") and t_el.text:
                assert len(t_el.text) <= 32700


def test_rgba_transparent_diagram_preserves_white_bg_not_black():
    # Create an RGBA PNG with fully transparent corners and a text label in the center
    img = Image.new("RGBA", (320, 140), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.text((40, 55), "Flow Step", fill=(15, 23, 42, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    res = translate_image_bytes(
        buf.getvalue(),
        translate_texts_fn=lambda xs: ["प्रवाह चरण" for _ in xs],
        source_lang="eng",
        target_lang="hin",
        ocr_boxes_fn=lambda _im, _lg: [
            {"text": "Flow", "x0": 38, "y0": 50, "x1": 90, "y1": 75, "conf": 95.0},
            {"text": "Step", "x0": 95, "y0": 50, "x1": 150, "y1": 75, "conf": 95.0},
        ],
    )
    assert res["changed"] is True
    out = Image.open(io.BytesIO(res["bytes"])).convert("RGB")
    # Previously transparent corner (5, 5) MUST be white (255, 255, 255), NOT black (0, 0, 0)!
    r, g, b = out.getpixel((5, 5))
    assert r >= 245 and g >= 245 and b >= 245


def test_exact_docx_strips_illegal_xml_control_characters():
    docx_buf = io.BytesIO()
    with zipfile.ZipFile(docx_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "word/document.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p><w:r><w:t>Hello world</w:t></w:r></w:p></w:body></w:document>",
        )

    res = export_exact_docx_copy(
        docx_buf.getvalue(),
        translate_texts_fn=lambda xs: ["नमस्ते\x0cदुनिया\x00\x0b" for _ in xs],
        source_lang="eng",
        target_lang="hin",
    )
    with zipfile.ZipFile(io.BytesIO(res["bytes"]), "r") as zout:
        doc_xml = zout.read("word/document.xml").decode("utf-8")
        assert "\x0c" not in doc_xml
        assert "\x00" not in doc_xml
        assert "\x0b" not in doc_xml
        # Must parse cleanly as strict XML 1.0
        ET.fromstring(doc_xml)


def test_convert_saved_book_file_blocks_cross_tenant_pdf_reference(tmp_path: Path):
    sm = StorageManager(base_dir=tmp_path)
    ctx_a = TenantJobContext(tenant_id="tenant_a", user_id="u_a", job_id="job_a")
    ctx_b = TenantJobContext(tenant_id="tenant_b", user_id="u_b", job_id="job_b")

    # Create a secret PDF in tenant_b with an embedded image
    b_dir = sm.get_tenant_root(ctx_b) / "books" / "secret"
    b_dir.mkdir(parents=True, exist_ok=True)
    secret_pdf = b_dir / "secret.pdf"
    d = pymupdf.open()
    pg = d.new_page(width=300, height=300)
    im = Image.new("RGB", (80, 80), (255, 0, 0))
    ib = io.BytesIO()
    im.save(ib, format="PNG")
    pg.insert_image(pymupdf.Rect(20, 20, 100, 100), stream=ib.getvalue())
    d.save(str(secret_pdf))
    d.close()

    # Create a tampered JSON draft in tenant_a pointing input_pdf_path to tenant_b's PDF
    a_dir = sm.get_tenant_root(ctx_a) / "books" / "demo" / "hin"
    a_dir.mkdir(parents=True, exist_ok=True)
    draft = a_dir / "demo_hin_draft.json"
    draft.write_text(
        json.dumps(
            {
                "target_lang": "hin",
                "input_pdf_path": str(secret_pdf),
                "pages": [{"page_number": 1, "original_text": "Hi", "translated_text": "नमस्ते"}],
            }
        ),
        encoding="utf-8",
    )

    out = convert_saved_book_file(draft, "pdf", ctx=ctx_a, storage_manager=sm)
    # Cross-tenant PDF must be ignored so 0 images are leaked from tenant_b
    assert out["preserved_images"] == 0


def test_literary_copy_editor_strips_echoed_previous_page_ending_tag():
    pages = [
        {"page_number": 1, "original_text": "First page text.", "translated_text": "पहला पृष्ठ समाप्त हुआ।"},
        {
            "page_number": 2,
            "original_text": "In 1857 it was done by soldiers.",
            "translated_text": "1857 में यह सैनिकों द्वारा किया गया था।",
        },
    ]

    def _echoing_llm(_req):
        return (
            "<previous_page_ending>\nपहला पृष्ठ समाप्त हुआ।\n</previous_page_ending>\n"
            "<page_to_polish>1857 में सैनिकों ने इसे अंजाम दिया।</page_to_polish>"
        )

    res = run_literary_copy_editor_pass(
        pages,
        target_lang="hin",
        mode="all_pages",
        transport_fn=_echoing_llm,
    )
    p2 = res["pages"][1]["translated_text"]
    assert "<previous_page_ending>" not in p2
    assert "पहला पृष्ठ समाप्त हुआ" not in p2
    assert "1857" in p2


def test_indictrans_bridge_rejects_oversized_and_malformed_requests():
    srv = create_bridge_server(port=0)
    try:
        handler_cls = srv.RequestHandlerClass
        sent = []

        def _invoke(path: str, headers: dict, body: bytes):
            sent.clear()
            h = object.__new__(handler_cls)
            h.path = path
            h.headers = headers
            h.rfile = io.BytesIO(body)
            h._send_json = lambda status, payload: sent.append((status, payload))
            h.do_POST()
            return sent[-1]

        # 1. Malformed JSON -> 400
        status, payload = _invoke(
            "/v1/chat/completions",
            {"Content-Length": str(len(b"{bad json"))},
            b"{bad json",
        )
        assert status == 400
        assert "Malformed JSON" in payload["error"]["message"]

        # 2. Oversized Content-Length (> 4 MB) -> 413
        status2, payload2 = _invoke(
            "/v1/chat/completions",
            {"Content-Length": str(5 * 1024 * 1024)},
            b"{}",
        )
        assert status2 == 413
        assert "4 MB" in payload2["error"]["message"]
    finally:
        srv.server_close()


def test_web_app_has_zero_unsanitized_raw_st_error_leaks():
    src = (Path(__file__).resolve().parents[1] / "web_app.py").read_text(encoding="utf-8")
    leaks = []
    for idx, line in enumerate(src.splitlines(), 1):
        if "st.error(" in line and any(
            tok in line for tok in ("{exc}", "{err}", "{conv_exc}", "{dl_exc}", "{smoke_exc}", "str(exc)", "str(err)")
        ):
            if "sanitize_error_message" not in line:
                leaks.append(f"{idx}: {line.strip()}")
    assert leaks == [], f"Found unsanitized st.error leaks in web_app.py: {leaks}"
