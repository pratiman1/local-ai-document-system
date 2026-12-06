"""
tests/test_diagram_picture_translation.py
-----------------------------------------
100% offline, deterministic unit & integration tests for In-Image Diagram & Picture
Text Translation across PNG/JPEG, PDF, DOCX, and PPTX.
"""

from __future__ import annotations

import ast
import io
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import pymupdf
from PIL import Image, ImageDraw

from exporters.image_text_translator import (
    _parse_tesseract_tsv,
    group_ocr_words_into_labels,
    pick_contrast_ink_hex,
    sample_perimeter_bg_rgb,
    translate_image_bytes,
)
from exporters.universal_exact_exporter import (
    build_universal_exact_copy,
    export_exact_docx_copy,
    export_exact_pdf_copy,
)


def _make_synthetic_diagram_png() -> bytes:
    """
    Creates a 500x260 synthetic flowchart diagram with:
    - A light-blue left box (20..190, 60..190)
    - A red horizontal arrow in the middle (200..290, y=125)
    - A dark-navy right box (300..480, 60..190)
    - Mock text bars drawn inside each box
    """
    img = Image.new("RGB", (500, 260), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    # Left light-blue box
    draw.rectangle([20, 60, 190, 190], fill=(210, 235, 255), outline=(30, 64, 175), width=3)
    draw.text((42, 115), "Solar Energy", fill=(15, 23, 42))
    # Middle red arrow
    draw.line([(200, 125), (288, 125)], fill=(220, 38, 38), width=6)
    draw.polygon([(288, 125), (274, 115), (274, 135)], fill=(220, 38, 38))
    # Right dark-navy box
    draw.rectangle([300, 60, 480, 190], fill=(25, 42, 86), outline=(15, 23, 42), width=3)
    draw.text((330, 115), "Battery Storage", fill=(255, 255, 255))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _fake_diagram_ocr(_img: Image.Image, _lang: str) -> List[Dict[str, Any]]:
    return [
        {"text": "Solar", "x0": 40, "y0": 110, "x1": 90, "y1": 135, "conf": 92.0},
        {"text": "Energy", "x0": 98, "y0": 110, "x1": 165, "y1": 135, "conf": 90.0},
        # Separate right box across arrow gap (> 120px away)
        {"text": "Battery", "x0": 325, "y0": 110, "x1": 390, "y1": 135, "conf": 88.0},
        {"text": "Storage", "x0": 398, "y0": 110, "x1": 465, "y1": 135, "conf": 91.0},
        # Low-confidence noise on arrow that must be ignored
        {"text": "x", "x0": 240, "y0": 118, "x1": 248, "y1": 132, "conf": 20.0},
    ]


def _fake_hi_translator(texts: List[str]) -> List[str]:
    mapping = {
        "Solar Energy": "सौर ऊर्जा",
        "Battery Storage": "बैटरी भंडारण",
        "Diagram Title": "आरेख शीर्षक",
        "Figure 1: Renewable flow": "चित्र 1: नवीकरणीय प्रवाह",
    }
    return [mapping.get(t, f"अनुवाद: {t}") for t in texts]


def _fake_ur_translator(texts: List[str]) -> List[str]:
    mapping = {
        "Solar Energy": "شمسی توانائی",
        "Battery Storage": "بیٹری اسٹوریج",
    }
    return [mapping.get(t, f"ترجمہ: {t}") for t in texts]


def test_parse_tesseract_tsv_and_label_grouping():
    tsv = (
        "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
        "5\t1\t1\t1\t1\t1\t80\t220\t100\t50\t92\tSolar\n"
        "5\t1\t1\t1\t1\t2\t196\t220\t134\t50\t89\tEnergy\n"
        "5\t1\t2\t1\t1\t1\t650\t220\t130\t50\t88\tBattery\n"
        "5\t1\t2\t1\t1\t2\t796\t220\t134\t50\t91\tStorage\n"
        "5\t1\t3\t1\t1\t1\t400\t50\t12\t12\t30\tnoise\n"
    )
    words = _parse_tesseract_tsv(tsv, scale_x=2.0, scale_y=2.0, min_conf=55.0)
    assert len(words) == 4
    labels = group_ocr_words_into_labels(words, min_conf=55.0)
    assert [lbl["text"] for lbl in labels] == ["Solar Energy", "Battery Storage"]
    assert labels[0]["bbox"] == (40.0, 110.0, 165.0, 135.0)


def test_pure_photo_is_returned_untouched():
    photo = Image.new("RGB", (320, 200), (60, 130, 75))
    buf = io.BytesIO()
    photo.save(buf, format="PNG")
    orig_bytes = buf.getvalue()

    res = translate_image_bytes(
        orig_bytes,
        translate_texts_fn=_fake_hi_translator,
        target_lang="hin",
        ocr_boxes_fn=lambda _img, _lang: [],
    )
    assert res["changed"] is False
    assert res["translated_count"] == 0
    assert res["bytes"] == orig_bytes


def test_colored_diagram_translation_preserves_colors_and_arrow_hindi_and_urdu():
    diag_bytes = _make_synthetic_diagram_png()

    # Check perimeter background color sampling + contrast ink choice
    pil_diag = Image.open(io.BytesIO(diag_bytes)).convert("RGB")
    left_bg = sample_perimeter_bg_rgb(pil_diag, (40, 110, 165, 135))
    right_bg = sample_perimeter_bg_rgb(pil_diag, (325, 110, 465, 135))
    assert left_bg[2] > 230  # light blue
    assert right_bg[0] < 50 and right_bg[2] < 110  # dark navy
    assert pick_contrast_ink_hex(left_bg) == "#111827"
    assert pick_contrast_ink_hex(right_bg) == "#FFFFFF"

    for tgt_lang, tr_fn in (("hin", _fake_hi_translator), ("urd", _fake_ur_translator)):
        res = translate_image_bytes(
            diag_bytes,
            translate_texts_fn=tr_fn,
            source_lang="eng",
            target_lang=tgt_lang,
            ocr_boxes_fn=_fake_diagram_ocr,
        )
        assert res["changed"] is True
        assert res["translated_count"] == 2
        out_img = Image.open(io.BytesIO(res["bytes"])).convert("RGB")
        assert out_img.size == (500, 260)

        # Red arrow in the center must remain intact (high red, low green/blue)
        ar, ag, ab = out_img.getpixel((240, 125))
        assert ar > 180 and ag < 80 and ab < 80

        # Box interior away from text must keep original light-blue & dark-navy colors
        lr, lg, lb = out_img.getpixel((50, 80))
        assert lb > 220 and lr > 180
        rr, rg, rb = out_img.getpixel((350, 80))
        assert rr < 50 and rb < 110


def test_pdf_in_place_diagram_translation_toggle():
    diag_bytes = _make_synthetic_diagram_png()
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 80), "Figure 1: Renewable flow", fontsize=14)
    page.insert_image(pymupdf.Rect(50, 120, 550, 380), stream=diag_bytes)
    pdf_bytes = doc.tobytes()
    doc.close()

    # With translate_images=False: embedded diagram is untouched
    off_res = export_exact_pdf_copy(
        pdf_bytes,
        translate_texts_fn=_fake_hi_translator,
        source_lang="eng",
        target_lang="hin",
        translate_images=False,
        ocr_boxes_fn=_fake_diagram_ocr,
    )
    assert off_res["translated_images_count"] == 0

    # With translate_images=True: embedded diagram is translated & overlaid cleanly
    on_res = export_exact_pdf_copy(
        pdf_bytes,
        translate_texts_fn=_fake_hi_translator,
        source_lang="eng",
        target_lang="hin",
        translate_images=True,
        ocr_boxes_fn=_fake_diagram_ocr,
    )
    assert on_res["translated_images_count"] == 1
    assert on_res["translated_image_labels_count"] == 2

    with pymupdf.open(stream=on_res["bytes"], filetype="pdf") as out_doc:
        assert len(out_doc) == 1
        assert len(out_doc[0].get_images(full=True)) >= 1


def test_docx_and_standalone_image_diagram_translation():
    diag_bytes = _make_synthetic_diagram_png()

    # 1. Minimal DOCX with word/document.xml + word/media/diagram1.png
    docx_buf = io.BytesIO()
    with zipfile.ZipFile(docx_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "word/document.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p><w:r><w:t>Diagram Title</w:t></w:r></w:p></w:body></w:document>",
        )
        zf.writestr("word/media/diagram1.png", diag_bytes)

    docx_res = export_exact_docx_copy(
        docx_buf.getvalue(),
        translate_texts_fn=_fake_hi_translator,
        source_lang="eng",
        target_lang="hin",
        translate_images=True,
        ocr_boxes_fn=_fake_diagram_ocr,
    )
    assert docx_res["preserved_images"] == 1
    assert docx_res["translated_images_count"] == 1
    assert docx_res["translated_image_labels_count"] == 2
    with zipfile.ZipFile(io.BytesIO(docx_res["bytes"]), "r") as zout:
        assert "आरेख शीर्षक" in zout.read("word/document.xml").decode("utf-8")
        out_diag = zout.read("word/media/diagram1.png")
        assert out_diag != diag_bytes
        assert Image.open(io.BytesIO(out_diag)).size == (500, 260)

    # 2. Standalone PNG upload via build_universal_exact_copy
    img_res = build_universal_exact_copy(
        original_filename="flowchart.png",
        original_file_bytes=diag_bytes,
        translate_texts_fn=_fake_hi_translator,
        source_lang="eng",
        target_lang="hin",
        translate_images=True,
        ocr_boxes_fn=_fake_diagram_ocr,
    )
    assert img_res["format_ext"] == ".png"
    assert img_res["translated_images_count"] == 1
    assert img_res["translated_image_labels_count"] == 2


def test_headless_ast_and_no_shell_true():
    src_path = Path(__file__).resolve().parents[1] / "exporters" / "image_text_translator.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("PySide6")
                assert not alias.name.startswith("ui.")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("PySide6")
            assert not mod.startswith("ui.")
        elif isinstance(node, ast.keyword):
            if node.arg == "shell":
                assert isinstance(node.value, ast.Constant) and node.value.value is False
