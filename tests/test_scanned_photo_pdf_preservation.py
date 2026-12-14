"""
tests/test_scanned_photo_pdf_preservation.py
--------------------------------------------
End-to-end pixel-level verification for scanned/photo PDFs (e.g., ID cards,
photographed forms, book scans):
  1. `export_exact_pdf_copy(..., translate_images=True)` translates text inside the
     embedded photo IN-PLACE and NEVER paints a solid white rectangle over the photo.
  2. Portrait / non-text photo pixels are 100% preserved and `preserved_images >= 1`.
  3. `BackgroundJobRunner` with `enable_core_indic_refinement=True` NEVER overwrites
     an exact-layout / photo-preserving PDF with a blank white text-only PDF.
  4. `rebuild_validated_output(..., exact_pdf_mode=True)` preserves the embedded photo.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List

import pymupdf
from PIL import Image, ImageDraw

from exporters.universal_exact_exporter import export_exact_pdf_copy
from services.background_job_runner import BackgroundJobRunner
from services.hitl_refiner import rebuild_validated_output


def _make_id_card_photo_pdf() -> bytes:
    """Builds a 1-page PDF containing a single full-page photo of a colored ID card + portrait box."""
    im = Image.new("RGB", (600, 380), (15, 18, 22))
    draw = ImageDraw.Draw(im)
    # Cyan/blue card body
    draw.rectangle([30, 25, 570, 355], fill=(155, 205, 230))
    # Portrait photo block on bottom-right (distinct magenta/warm skin tone)
    draw.rectangle([420, 195, 530, 330], fill=(190, 80, 95))
    # Label areas on left
    draw.text((55, 45), "INCOME TAX DEPARTMENT", fill=(20, 20, 20))
    draw.text((340, 45), "GOVT. OF INDIA", fill=(20, 20, 20))
    draw.text((55, 120), "Permanent Account Number", fill=(10, 40, 120))

    img_buf = io.BytesIO()
    im.save(img_buf, format="JPEG", quality=92)
    img_bytes = img_buf.getvalue()

    doc = pymupdf.open()
    page = doc.new_page(width=600, height=380)
    page.insert_image(pymupdf.Rect(0, 0, 600, 380), stream=img_bytes)
    out = doc.tobytes(deflate=True)
    doc.close()
    return out


def _fake_ocr_boxes(_pil_img, _src_lang) -> List[Dict[str, Any]]:
    return [
        {"text": "INCOME", "x0": 50, "y0": 40, "x1": 120, "y1": 68, "conf": 95.0},
        {"text": "TAX", "x0": 125, "y0": 40, "x1": 170, "y1": 68, "conf": 95.0},
        {"text": "DEPARTMENT", "x0": 175, "y0": 40, "x1": 270, "y1": 68, "conf": 95.0},
        {"text": "GOVT.", "x0": 335, "y0": 40, "x1": 395, "y1": 68, "conf": 95.0},
        {"text": "INDIA", "x0": 405, "y0": 40, "x1": 470, "y1": 68, "conf": 95.0},
        {"text": "Permanent", "x0": 50, "y0": 115, "x1": 145, "y1": 143, "conf": 94.0},
        {"text": "Account", "x0": 150, "y0": 115, "x1": 230, "y1": 143, "conf": 94.0},
    ]


def test_scanned_photo_pdf_preserves_card_and_portrait_pixels_never_blank_white():
    src_pdf = _make_id_card_photo_pdf()
    res = export_exact_pdf_copy(
        src_pdf,
        translate_texts_fn=lambda xs: [f"हिन्दी-{i+1}" for i, _ in enumerate(xs)],
        translated_pages=[{"page_number": 1, "translated_text": "आयकर विभाग भारत सरकार स्थायी खाता संख्या"}],
        source_lang="eng",
        target_lang="hin",
        doc_stem="FF1531A6_ID_CARD",
        translate_images=True,
        ocr_boxes_fn=_fake_ocr_boxes,
    )
    assert res["preserved_images"] >= 1, "Must NEVER report Pictures preserved: 0 for a photo PDF!"
    assert res["translated_images_count"] >= 1
    assert res["translated_image_labels_count"] >= 3

    # Render page 1 of the output PDF to RGB image and verify it is NOT blank white!
    with pymupdf.open(stream=res["bytes"], filetype="pdf") as out_doc:
        pix = out_doc[0].get_pixmap(dpi=72, alpha=False)
        out_im = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

    # 1. Portrait photo region center (475, 260) MUST still be magenta/reddish (NOT white 255,255,255!)
    pr, pg, pb = out_im.getpixel((475, 260))
    assert pr > 150 and pg < 120 and pb < 130, f"Portrait photo was wiped/whited out! rgb={(pr, pg, pb)}"

    # 2. Card cyan background (300, 200) MUST still be cyan-blue (NOT white!)
    cr, cg, cb = out_im.getpixel((300, 200))
    assert cb > 190 and cr < 185, f"Card background was whited out! rgb={(cr, cg, cb)}"


def test_hitl_rebuild_preserves_photo_pdf_and_never_whites_out(tmp_path: Path):
    src_pdf = _make_id_card_photo_pdf()
    src_path = tmp_path / "id_card.pdf"
    src_path.write_bytes(src_pdf)

    rebuilt = rebuild_validated_output(
        [{"page_number": 1, "translated_text": "आयकर विभाग भारत सरकार"}],
        output_format="pdf",
        target_lang="hin",
        doc_stem="id_card",
        source_pdf_path=str(src_path),
        exact_pdf_mode=True,
        existing_bytes=src_pdf,
    )
    assert rebuilt["preserved_images"] >= 1
    with pymupdf.open(stream=rebuilt["bytes"], filetype="pdf") as out_doc:
        pix = out_doc[0].get_pixmap(dpi=72, alpha=False)
        out_im = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    pr, pg, pb = out_im.getpixel((475, 260))
    assert pr > 150 and pg < 120, f"HITL rebuild wiped out photo! rgb={(pr, pg, pb)}"


def test_background_job_runner_refinement_never_overwrites_exact_photo_artifact():
    src_pdf = _make_id_card_photo_pdf()
    exact_res = export_exact_pdf_copy(
        src_pdf,
        translate_texts_fn=lambda xs: [f"हिन्दी-{i+1}" for i, _ in enumerate(xs)],
        translated_pages=[{"page_number": 1, "translated_text": "आयकर विभाग"}],
        source_lang="eng",
        target_lang="hin",
        doc_stem="id_card",
        translate_images=True,
        ocr_boxes_fn=_fake_ocr_boxes,
    )
    exact_bytes_before = exact_res["bytes"]

    def _fake_runner(**kwargs):
        return {
            "languages": {
                "hin": {
                    "target_lang": "hin",
                    "pages": [{"page_number": 1, "text": "INCOME TAX DEPARTMENT", "translated_text": "आयकर विभाग."}],
                    "exact_copy_artifact": dict(exact_res),
                }
            }
        }

    runner = BackgroundJobRunner()
    jid = runner.start_job(
        tenant_id="ten_photo",
        user_id="admin",
        original_filename="FF1531A6.pdf",
        source_lang="eng",
        target_langs=["hin"],
        book_context="id_card",
        runner_fn=_fake_runner,
        enable_core_indic_refinement=True,
    )
    done = runner.wait_for_job("ten_photo", jid, timeout=15.0)
    assert done is True
    snap = runner.get_job("ten_photo", jid)
    assert snap is not None and snap["status"] == "completed"
    final_art = snap["result_bundle"]["languages"]["hin"]["exact_copy_artifact"]
    assert final_art["bytes"] == exact_bytes_before, "Refinement pass overwrote exact photo PDF with blank white PDF!"
    assert final_art["preserved_images"] >= 1
    assert "_PROOFREAD_" not in final_art["filename"]
