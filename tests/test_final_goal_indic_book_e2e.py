"""
tests/test_final_goal_indic_book_e2e.py
---------------------------------------
Phase 5 End-to-End Indian-to-Indian Book & Picture-Text Stress Benchmark (100% Offline):
Tests 3 direct Indian/RTL pairs across both multi-column PDF (with embedded labeled diagram)
and in-place DOCX:
  1. Hindi (hin) -> Malayalam (mal)
  2. Tamil (tam) -> Telugu (tel)
  3. English (eng) -> Urdu (urd, RTL)
Verifies exact page count, 0 graphic overlap, adaptive gradient picture inpainting,
DOCX complex-script font hints & RTL bidi flags, and <2s single-image human re-render.
"""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pymupdf
import pytest
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from exporters.universal_exact_exporter import export_exact_docx_copy, export_exact_pdf_copy
from web.visual_qa_comparator import extract_pdf_page_images_for_qa, rerender_single_pdf_image_with_overrides


def _build_2col_book_pdf_with_diagram() -> bytes:
    grad = np.zeros((110, 220, 3), dtype=np.uint8)
    for x in range(220):
        grad[:, x, 0] = int((x / 219.0) * 220)
        grad[:, x, 1] = 100
        grad[:, x, 2] = int(((219 - x) / 219.0) * 220)
    ibuf = io.BytesIO()
    Image.fromarray(grad, mode="RGB").save(ibuf, format="PNG")

    doc = pymupdf.open()
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((50, 70), "Chapter 1: Monsoon Heritage", fontsize=14)
    p1.insert_text((50, 110), "Left column narrative text about Indian history in 1947.", fontsize=10)
    p1.insert_text((315, 110), "Right column parallel commentary on architecture.", fontsize=10)
    p1.insert_image(pymupdf.Rect(50, 170, 270, 280), stream=ibuf.getvalue())
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((50, 70), "Page 2 summary paragraph with exact dates 2025.", fontsize=11)
    raw = doc.tobytes()
    doc.close()
    return raw


def _build_indic_docx() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "word/document.xml",
            (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                "<w:body><w:p><w:r><w:t>Indian book body paragraph 1947.</w:t></w:r></w:p></w:body>"
                "</w:document>"
            ).encode("utf-8"),
        )
        zf.writestr("word/media/fig1.png", b"\x89PNG\r\n\x1a\nFIGDATA")
    return buf.getvalue()


@pytest.mark.parametrize(
    ("src_lang", "tgt_lang", "sample_out", "expected_docx_font"),
    [
        ("hin", "mal", "ഇന്ത്യൻ ചരിത്രത്തെക്കുറിച്ചുള്ള വിവർത്തനം 1947.", "Noto Sans Malayalam"),
        ("tam", "tel", "భారతీయ చరిత్ర గురించి అనువాదం 1947.", "Noto Sans Telugu"),
        ("eng", "urd", "ہندوستانی تاریخ کا ترجمہ 1947۔", "Noto Nastaliq Urdu"),
    ],
)
def test_indian_to_indian_pdf_and_docx_layout_picture_e2e(
    src_lang: str,
    tgt_lang: str,
    sample_out: str,
    expected_docx_font: str,
) -> None:
    pdf_bytes = _build_2col_book_pdf_with_diagram()

    def _mock_ocr(_img: Image.Image, _lang: str) -> List[Dict[str, Any]]:
        return [{"text": "Monsoon", "x0": 25, "y0": 25, "x1": 125, "y1": 55, "conf": 93.0}]

    # 1. Exact PDF export with picture-text translation ON
    pdf_res = export_exact_pdf_copy(
        pdf_bytes,
        translate_texts_fn=lambda xs: [sample_out for _ in xs],
        source_lang=src_lang,
        target_lang=tgt_lang,
        translate_images=True,
        ocr_boxes_fn=_mock_ocr,
    )
    assert pdf_res["page_count"] == 2
    assert pdf_res["collision_count"] == 0
    assert pdf_res["translated_images_count"] >= 1
    assert pdf_res["preserved_images"] >= 1

    # 2. Fast <2s single-image human override on translated PDF
    imgs = extract_pdf_page_images_for_qa(pdf_bytes, 1)
    assert len(imgs) == 1
    rr = rerender_single_pdf_image_with_overrides(
        pdf_bytes,
        pdf_res["bytes"],
        page_number=1,
        xref=imgs[0]["xref"],
        source_lang=src_lang,
        target_lang=tgt_lang,
        translate_texts_fn=lambda xs: [sample_out for _ in xs],
        label_overrides={0: sample_out},
        ocr_boxes_fn=_mock_ocr,
    )
    assert rr["ok"] is True
    assert rr["elapsed_ms"] < 2000.0
    assert rr["labels"][0]["bg_mode"] in ("cv2_telea", "bilinear_inpaint")

    # 3. Exact DOCX export with Indic font hint & RTL bidi for Urdu
    docx_res = export_exact_docx_copy(
        _build_indic_docx(),
        translate_texts_fn=lambda xs: [sample_out for _ in xs],
        source_lang=src_lang,
        target_lang=tgt_lang,
    )
    with zipfile.ZipFile(io.BytesIO(docx_res["bytes"]), "r") as zf:
        xml_txt = zf.read("word/document.xml").decode("utf-8")
        assert expected_docx_font in xml_txt
        assert sample_out in xml_txt
        if tgt_lang == "urd":
            assert "bidi" in xml_txt and "rtl" in xml_txt
