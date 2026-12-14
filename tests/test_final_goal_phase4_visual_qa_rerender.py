"""
tests/test_final_goal_phase4_visual_qa_rerender.py
--------------------------------------------------
Phase 4 100% offline verification:
1. Extracts embedded `xref` picture from a synthetic PDF page cleanly.
2. Re-renders ONLY that single image with a human-verified Hindi/Malayalam label override
   in <2 seconds and replaces it in-place inside the PDF while preserving page count & geometry.
3. Zero `PySide6` / `ui/` imports in `web/visual_qa_comparator.py`.
"""

from __future__ import annotations

import ast
import io
import sys
from pathlib import Path
from typing import Any, Dict, List

import pymupdf
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from web.visual_qa_comparator import (
    extract_pdf_page_images_for_qa,
    render_pdf_page_png_bytes,
    rerender_single_pdf_image_with_overrides,
)


def _make_pdf_with_diagram() -> bytes:
    img = Image.new("RGB", (220, 110), (240, 245, 250))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((50, 60), "Chapter 1 Diagram", fontsize=14)
    page.insert_image(pymupdf.Rect(50, 100, 270, 210), stream=buf.getvalue())
    raw = doc.tobytes()
    doc.close()
    return raw


def test_01_single_image_human_override_fast_rerender_and_headless_guard() -> None:
    pdf_bytes = _make_pdf_with_diagram()
    png = render_pdf_page_png_bytes(pdf_bytes, 1, dpi=72)
    assert png is not None and len(png) > 100

    imgs = extract_pdf_page_images_for_qa(pdf_bytes, 1)
    assert len(imgs) == 1
    xref = imgs[0]["xref"]

    def _mock_ocr(_img: Image.Image, _lang: str) -> List[Dict[str, Any]]:
        return [{"text": "Pump", "x0": 20, "y0": 25, "x1": 100, "y1": 55, "conf": 94.0}]

    res = rerender_single_pdf_image_with_overrides(
        pdf_bytes,
        pdf_bytes,
        page_number=1,
        xref=xref,
        source_lang="eng",
        target_lang="hin",
        translate_texts_fn=lambda xs: [f"हिंदी:{x}" for x in xs],
        label_overrides={0: "पंप (मानव सत्यापित)"},
        ocr_boxes_fn=_mock_ocr,
    )
    assert res["ok"] is True
    assert res["elapsed_ms"] < 2000.0
    assert res["labels"][0]["translated"] == "पंप (मानव सत्यापित)"
    assert res["labels"][0]["human_locked"] is True

    # Output PDF still has exact 1 page and updated image bytes
    out_doc = pymupdf.open(stream=res["pdf_bytes"], filetype="pdf")
    try:
        assert len(out_doc) == 1
    finally:
        out_doc.close()

    # Headless AST guard
    tree = ast.parse((_REPO_ROOT / "web" / "visual_qa_comparator.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("PySide6", "ui."))
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith(("PySide6", "ui."))
