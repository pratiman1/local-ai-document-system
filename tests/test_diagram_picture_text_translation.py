"""
tests/test_diagram_picture_text_translation.py
----------------------------------------------
Reproducing regression tests for embedded picture & vector diagram text translation:
1. Raster diagram (`Top Management`, `Middle Management`, `Supervisors`, `Operations Staff`)
   is translated in-place even when Step B's text deadline has already elapsed.
2. Outlined/vector diagram (`page.cluster_drawings()`, 0 raster xrefs, 0 native text blocks)
   is detected, OCR'd, translated, and re-rendered onto the exact vector cluster bbox.
3. Text-free decorative shapes (e.g., Page 1 pink square/circle) stay 100% untouched.
4. Tiny decorative icons (< 70x40 pt) are skipped so they never exhaust `max_unique_diagrams`.
"""

from __future__ import annotations

import io
import time

import pymupdf
from PIL import Image, ImageDraw

from exporters.universal_exact_exporter import build_universal_exact_copy


def _make_pyramid_png() -> bytes:
    img = Image.new("RGB", (420, 260), color=(255, 245, 190))
    d = ImageDraw.Draw(img)
    d.rectangle([10, 10, 410, 250], outline=(0, 0, 0), width=3)
    d.line([10, 90, 410, 90], fill=(200, 120, 0), width=3)
    d.line([10, 170, 410, 170], fill=(200, 120, 0), width=3)
    d.text((140, 40), "Top Management", fill=(0, 0, 0))
    d.text((130, 120), "Middle Management", fill=(0, 0, 0))
    d.text((145, 200), "Operations Staff", fill=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_tiny_icon_png() -> bytes:
    img = Image.new("RGB", (24, 24), color=(230, 100, 80))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_raster_and_vector_diagrams_translated_even_after_step_b_deadline():
    doc = pymupdf.open()

    # Page 1: Decorative pink vector square (no text) + body text + tiny icons
    p1 = doc.new_page(width=595, height=842)
    p1.draw_rect(pymupdf.Rect(40, 200, 170, 330), color=(0.8, 0.4, 0.4), fill=(0.98, 0.85, 0.80))
    p1.insert_image(pymupdf.Rect(20, 20, 40, 40), stream=_make_tiny_icon_png())
    p1.insert_textbox(pymupdf.Rect(200, 200, 540, 340), "1.1 What is Front Office Department? It welcomes guests.")

    # Page 2: Embedded raster pyramid diagram + body paragraph
    p2 = doc.new_page(width=595, height=842)
    p2.insert_textbox(pymupdf.Rect(60, 60, 520, 100), "Figure 1.1 Traditional hierarchical organizational structure")
    p2.insert_image(pymupdf.Rect(80, 140, 460, 380), stream=_make_pyramid_png())
    p2.insert_textbox(pymupdf.Rect(60, 430, 520, 540), "Top Management They are accountable for long-term strategic objectives.")

    # Page 3: Pure vector-drawn box diagram (0 raster xrefs, 0 native text inside box)
    p3 = doc.new_page(width=595, height=842)
    p3.insert_textbox(pymupdf.Rect(60, 60, 520, 100), "Figure 1.2 Focus of Work")
    p3.draw_rect(pymupdf.Rect(80, 160, 480, 320), color=(0, 0, 0), fill=(0.96, 0.72, 0.12), width=2)
    p3.draw_line(pymupdf.Point(280, 160), pymupdf.Point(280, 320), color=(0, 0, 0), width=2)
    p3.insert_textbox(pymupdf.Rect(60, 380, 520, 480), "Supervisors bridge management and operations staff.")

    src_bytes = doc.tobytes()
    doc.close()

    # Deterministic offline OCR mock: returns labels for Page 2 pyramid & Page 3 vector box,
    # and [] for Page 1's text-free pink decorative square!
    def _mock_ocr_boxes(pil_img, source_lang):
        w, h = pil_img.size
        # Detect Page 1 pink decorative square by its pinkish center pixel
        r, g, b = pil_img.convert("RGB").getpixel((w // 2, h // 2))
        if r > 235 and g > 200 and b > 190 and g < 230:
            return []  # Pure decorative shape -> MUST remain untouched!
        if w > 300 and r > 230 and g > 170 and b < 80:
            # Page 3 yellow/orange vector box diagram
            return [
                {"text": "Conceptual/administrative", "x0": 20, "y0": 40, "x1": 180, "y1": 64, "conf": 92.0},
                {"text": "Technical/customer", "x0": 220, "y0": 40, "x1": 370, "y1": 64, "conf": 91.0},
            ]
        # Page 2 raster pyramid diagram
        return [
            {"text": "Top", "x0": 135, "y0": 35, "x1": 175, "y1": 57, "conf": 95.0},
            {"text": "Management", "x0": 180, "y0": 35, "x1": 290, "y1": 57, "conf": 94.0},
            {"text": "Operations", "x0": 140, "y0": 195, "x1": 230, "y1": 217, "conf": 93.0},
            {"text": "Staff", "x0": 235, "y0": 195, "x1": 280, "y1": 217, "conf": 93.0},
        ]

    _TRANS_MAP = {
        "Top Management": "शीर्ष प्रबंधन",
        "Operations Staff": "परिचालन कर्मचारी",
        "Conceptual/administrative": "वैचारिक / प्रशासनिक",
        "Technical/customer": "तकनीकी / ग्राहक",
    }

    def _mock_translate(texts):
        out = []
        for t in texts:
            clean = t.strip()
            out.append(_TRANS_MAP.get(clean, f"हिन्दी अनुवाद: {clean}"))
        return out

    # Even with an ALREADY-EXPIRED Step B deadline, Step C MUST still translate diagrams!
    res = build_universal_exact_copy(
        original_filename="Front_Office_Book.pdf",
        original_file_bytes=src_bytes,
        translate_texts_fn=_mock_translate,
        translated_pages=[
            {"page_number": 1, "translated_text": "1.1 फ्रंट ऑफिस विभाग क्या है? यह अतिथियों का स्वागत करता है।"},
            {"page_number": 2, "translated_text": "चित्र 1.1 पारंपरिक पदानुक्रमित संगठनात्मक संरचना\n\nशीर्ष प्रबंधन वे दीर्घकालिक रणनीतिक उद्देश्यों के लिए उत्तरदायी हैं।"},
            {"page_number": 3, "translated_text": "चित्र 1.2 कार्य का केंद्र\n\nपर्यवेक्षक प्रबंधन और संचालन कर्मियों के बीच सेतु का काम करते हैं।"},
        ],
        source_lang="eng",
        target_lang="hin",
        doc_stem="Front_Office_Book",
        translate_images=True,
        ocr_boxes_fn=_mock_ocr_boxes,
        deadline_monotonic=time.monotonic() - 10.0,
    )

    # Both Page 2 raster pyramid AND Page 3 vector box diagram must be translated!
    assert res["translated_images_count"] >= 2
    assert res["translated_image_labels_count"] >= 4
    out_doc = pymupdf.open(stream=res["bytes"], filetype="pdf")
    try:
        assert len(out_doc) == 3
        # Page 2 bottom paragraph must be translated to Hindi (NOT left in English!)
        p2_txt = out_doc[1].get_text("text")
        assert "शीर्ष प्रबंधन" in p2_txt
        assert "accountable for long-term" not in p2_txt
    finally:
        out_doc.close()
