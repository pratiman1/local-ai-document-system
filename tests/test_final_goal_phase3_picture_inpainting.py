"""
tests/test_final_goal_phase3_picture_inpainting.py
--------------------------------------------------
Phase 3 100% offline verification:
1. Variance-adaptive erasure selects `flat_fill` on solid diagrams and `bilinear_inpaint` / `cv2_telea`
   on gradient/textured illustrations without leaving a flat patch box.
2. Glossary terms are enforced verbatim on diagram labels.
3. Human `label_overrides` cleanly re-render a single diagram label and mark `human_locked=True`.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from exporters.image_text_translator import erase_text_region_adaptive, translate_image_bytes


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_01_adaptive_erasure_flat_vs_gradient_and_glossary_overrides() -> None:
    # A. Flat diagram -> uses `flat_fill`
    flat = Image.new("RGB", (240, 120), (245, 245, 245))
    _, mode_flat = erase_text_region_adaptive(flat, (40, 40, 160, 75))
    assert mode_flat == "flat_fill"

    # B. Gradient/textured image -> uses `cv2_telea` or `bilinear_inpaint` (NOT flat_fill!)
    grad_arr = np.zeros((120, 240, 3), dtype=np.uint8)
    for x in range(240):
        grad_arr[:, x, 0] = int((x / 239.0) * 240)
        grad_arr[:, x, 1] = 80
        grad_arr[:, x, 2] = int(((239 - x) / 239.0) * 240)
    grad_img = Image.fromarray(grad_arr, mode="RGB")

    def _mock_ocr(_img: Image.Image, _lang: str) -> List[Dict[str, Any]]:
        return [
            {"text": "Boiler", "x0": 30, "y0": 20, "x1": 110, "y1": 44, "conf": 92.0},
            {"text": "Turbine", "x0": 30, "y0": 70, "x1": 120, "y1": 94, "conf": 95.0},
        ]

    res = translate_image_bytes(
        _png_bytes(grad_img),
        translate_texts_fn=lambda xs: [f"हिंदी:{x}" for x in xs],
        source_lang="eng",
        target_lang="hin",
        ocr_boxes_fn=_mock_ocr,
        glossary={"Boiler": "बॉयलर (मानक)"},
        label_overrides={1: "टरबाइन (मानव सत्यापित)"},
    )
    assert res["changed"] is True
    assert res["translated_count"] == 2
    lbls = res["labels"]
    assert lbls[0]["translated"] == "बॉयलर (मानक)"
    assert lbls[0]["bg_mode"] in ("cv2_telea", "bilinear_inpaint")
    assert lbls[1]["translated"] == "टरबाइन (मानव सत्यापित)"
    assert lbls[1]["human_locked"] is True
