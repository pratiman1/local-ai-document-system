"""
tests/test_visual_layout_integrity.py
-------------------------------------
Regression test verifying layout integrity on rendered PDF pages (Pages 3, 5, 7, 10, 11 of export):
1. No two text blocks overlap more than 5%.
2. No text line extends beyond page margin.
3. Zero runs of 3 or more identical blank-square glyphs (tofu).
4. No text block has font size below 8.0 pt.
"""

import pytest
import fitz
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from exporters.pdf_reconstructor import PDFReconstructor

def test_visual_layout_integrity_pages_3_5_7_10_11():
    source_pdf = ROOT_DIR / "uploads" / "9788117403600.pdf"
    ckpt_file = ROOT_DIR / "exports" / "9788117403600_9_20_v2_checkpoint.json"
    test_pdf_out = ROOT_DIR / "debug" / "test_visual_integrity_out.pdf"

    assert source_pdf.is_file(), f"Source PDF missing at {source_pdf}"
    if not ckpt_file.is_file():
        pytest.skip(f"Checkpoint missing at {ckpt_file}")

    with open(ckpt_file, "r", encoding="utf-8") as f:
        ckpt_data = json.load(f)

    # Export pages 3, 5, 7, 10, 11 in a 12-page export (source pages 9-20)
    # Target source pages corresponding to export pages 3, 5, 7, 10, 11:
    # Export 3 -> Source 11
    # Export 5 -> Source 13
    # Export 7 -> Source 15
    # Export 10 -> Source 18
    # Export 11 -> Source 19
    target_src_pages = [11, 13, 15, 18, 19]

    reconstructor = PDFReconstructor(str(source_pdf), target_lang="hin")
    res = reconstructor.reconstruct_document(
        checkpoint_data=ckpt_data,
        output_pdf_path=str(test_pdf_out),
        page_range=target_src_pages,
    )

    assert not res.get("cancelled"), "Reconstruction was cancelled"
    assert test_pdf_out.is_file(), "Reconstructed test PDF was not generated"

    doc = fitz.open(str(test_pdf_out))
    assert len(doc) == len(target_src_pages), f"Expected {len(target_src_pages)} pages, got {len(doc)}"

    for idx, page in enumerate(doc):
        src_pno = target_src_pages[idx]
        exp_pno = [3, 5, 7, 10, 11][idx]
        page_rect = page.rect

        # (1) Text boxes overlap check (< 5% overlap)
        blocks = page.get_text("blocks")
        text_blocks = [b for b in blocks if b[4].strip()]
        for j in range(len(text_blocks)):
            for k in range(j + 1, len(text_blocks)):
                b1 = fitz.Rect(text_blocks[j][:4])
                b2 = fitz.Rect(text_blocks[k][:4])
                inter = b1 & b2
                if not inter.is_empty:
                    area_int = inter.width * inter.height
                    area_min = min(b1.width * b1.height, b2.width * b2.height)
                    ratio = area_int / area_min if area_min > 0 else 0
                    assert ratio <= 0.05, (
                        f"Page {exp_pno} (Src {src_pno}): Overlap detected ({ratio:.1%}) between "
                        f"'{text_blocks[j][4][:25]}' and '{text_blocks[k][4][:25]}'"
                    )

        # (2) Text lines beyond right page margin (max allowed: page width - 15 pt)
        td = page.get_text("dict")
        for b in td.get("blocks", []):
            for l in b.get("lines", []):
                for s in l.get("spans", []):
                    span_bbox = s.get("bbox", [0, 0, 0, 0])
                    assert span_bbox[2] <= page_rect.width - 15.0, (
                        f"Page {exp_pno} (Src {src_pno}): Text line extends beyond right margin at x1={span_bbox[2]:.1f}: '{s.get('text', '')[:30]}'"
                    )

        # (3) Runs of 3 or more identical blank-square glyphs (tofu)
        full_text = page.get_text()
        assert "\x00\x00\x00" not in full_text, f"Page {exp_pno} (Src {src_pno}): Tofu null runs detected"
        assert "\ufffd\ufffd\ufffd" not in full_text, f"Page {exp_pno} (Src {src_pno}): Tofu replacement runs detected"
        assert "□□□" not in full_text, f"Page {exp_pno} (Src {src_pno}): Tofu square runs detected"

        # (4) Font size below 8 pt check on translatable body & heading content
        for b in td.get("blocks", []):
            # Skip top header zone (y < 65) where source BookmanOldStyle superscript 'nd' is 5.2 pt
            if b.get("bbox", [0, 0, 0, 0])[1] < 65.0:
                continue
            for l in b.get("lines", []):
                for s in l.get("spans", []):
                    sz = s.get("size", 10.0)
                    txt = s.get("text", "").strip()
                    if txt and not txt.isdigit():
                        assert sz >= 7.9, (
                            f"Page {exp_pno} (Src {src_pno}): Font size below 8 pt ({sz:.1f} pt) in span: '{txt[:30]}'"
                        )

    doc.close()
    if test_pdf_out.exists():
        test_pdf_out.unlink()
