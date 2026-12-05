"""
tests/test_phase20_fft_scan_enhancer.py
---------------------------------------
Phase 20 automated offline verification for:
1. 2D FFT Skew Detection & Deskew (+5.0° rotated synthetic text page).
2. Homomorphic FFT Illumination / Gutter-Shadow Flattening.
3. 2D FFT Periodic Halftone / Moiré Notch Suppression (PSNR/MSE improvement).
4. Sharpness / Blur Detection & Continuous-Tone Photo Protection.
5. Digital Fast-Path Bypass (`0` FFT calls on native digital PDF) + Headless Import Guard.
"""

from __future__ import annotations

import builtins
import io
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFilter

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from ocr.fft_image_enhancer import (
    analyze_image_frequency_quality,
    deskew_image_fft,
    enhance_scanned_page_fft,
    estimate_skew_angle_fft,
    flatten_illumination_fft,
    suppress_periodic_noise_fft,
)
from ocr.hybrid_page_router import HybridPageRouter


def _make_synthetic_text_page(width: int = 480, height: int = 600) -> Image.Image:
    """Draws crisp horizontal text-like word blocks on white paper."""
    img = Image.new("L", (width, height), color=245)
    draw = ImageDraw.Draw(img)
    for row in range(16):
        y = 45 + row * 32
        x = 40
        for col in range(8):
            seg_w = 34 + ((row * 7 + col * 11) % 18)
            if x + seg_w < width - 40:
                draw.rectangle([x, y, x + seg_w, y + 7], fill=20)
            x += seg_w + 10
    return img


# ---------------------------------------------------------------------------
# 1. Skew Detection & Deskew Test
# ---------------------------------------------------------------------------

def test_01_fft_skew_detection_and_deskew() -> None:
    clean = _make_synthetic_text_page()
    tilted = clean.rotate(5.0, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=245)

    detected = estimate_skew_angle_fft(tilted, max_angle=15.0, step=0.25)
    assert abs(detected - 5.0) <= 0.75, f"Expected ~+5.0°, got {detected}°"

    deskewed, applied_angle = deskew_image_fft(tilted)
    assert abs(applied_angle - 5.0) <= 0.75
    residual = estimate_skew_angle_fft(deskewed, max_angle=15.0, step=0.25)
    assert abs(residual) <= 0.75, f"Expected residual near 0°, got {residual}°"


# ---------------------------------------------------------------------------
# 2. Homomorphic Illumination / Shadow Flattening Test
# ---------------------------------------------------------------------------

def test_02_homomorphic_shadow_flattening() -> None:
    clean = np.asarray(_make_synthetic_text_page(400, 480), dtype=np.float32)
    h, w = clean.shape
    # Strong left-to-right book-spine gutter shadow (0.38 -> 1.00)
    ramp = np.linspace(0.38, 1.0, w, dtype=np.float32)[None, :]
    shadowed_arr = np.clip(clean * ramp, 0.0, 255.0).astype(np.uint8)
    shadowed_img = Image.fromarray(shadowed_arr, mode="L")

    # Background strips (top & bottom margins with no text)
    before_left = float(np.mean(shadowed_arr[:30, 10:60]))
    before_right = float(np.mean(shadowed_arr[:30, w - 60 : w - 10]))
    before_gap = abs(before_right - before_left)
    assert before_gap > 100.0

    flat_img = flatten_illumination_fft(shadowed_img)
    flat_arr = np.asarray(flat_img, dtype=np.float32)
    after_left = float(np.mean(flat_arr[:30, 10:60]))
    after_right = float(np.mean(flat_arr[:30, w - 60 : w - 10]))
    after_gap = abs(after_right - after_left)

    assert after_gap < before_gap * 0.45, f"Shadow gap did not flatten enough: {before_gap:.1f} -> {after_gap:.1f}"


# ---------------------------------------------------------------------------
# 3. Periodic Halftone / Moiré Noise Suppression Test
# ---------------------------------------------------------------------------

def test_03_periodic_noise_notch_suppression() -> None:
    # Use mid-high paper background (205) so ±35 sinusoid does not clip at 255
    clean_arr = np.asarray(_make_synthetic_text_page(384, 384), dtype=np.float32) * (205.0 / 245.0)
    h, w = clean_arr.shape
    yy, xx = np.mgrid[:h, :w]

    # Add strong diagonal sinusoidal halftone/moiré interference
    noise = 35.0 * np.sin(2.0 * np.pi * (0.14 * xx + 0.11 * yy))
    noisy_arr = np.clip(clean_arr + noise, 0.0, 255.0).astype(np.uint8)
    noisy_img = Image.fromarray(noisy_arr, mode="L")

    mse_before = float(np.mean((noisy_arr.astype(np.float32) - clean_arr) ** 2))
    denoised_img, n_peaks = suppress_periodic_noise_fft(noisy_img)
    denoised_arr = np.asarray(denoised_img, dtype=np.float32)
    mse_after = float(np.mean((denoised_arr - clean_arr) ** 2))

    assert n_peaks >= 2, f"Expected symmetric periodic spikes notched, got {n_peaks}"
    assert mse_after < mse_before * 0.65, f"Expected MSE drop: before={mse_before:.1f}, after={mse_after:.1f}"


# ---------------------------------------------------------------------------
# 4. Blur Detection & Continuous-Tone Photo Protection Test
# ---------------------------------------------------------------------------

def test_04_blur_and_photo_quality_gate() -> None:
    sharp_img = _make_synthetic_text_page()
    blurry_img = sharp_img.filter(ImageFilter.GaussianBlur(radius=4.5))

    q_sharp = analyze_image_frequency_quality(sharp_img)
    q_blur = analyze_image_frequency_quality(blurry_img)
    assert q_sharp["sharpness_score"] > q_blur["sharpness_score"]
    assert q_blur["is_blurry"] is True

    # Smooth continuous-tone radial gradient photo -> flagged is_photo=True & protected
    yy, xx = np.mgrid[:320, :320]
    rad = np.sqrt((yy - 160.0) ** 2 + (xx - 160.0) ** 2)
    photo_arr = np.clip(220.0 * np.exp(-(rad ** 2) / (2.0 * 90.0 ** 2)) + 20.0, 0, 255).astype(np.uint8)
    photo_img = Image.fromarray(photo_arr, mode="L")
    res = enhance_scanned_page_fft(photo_img, deskew=True, deshadow=True, denoise_periodic=True)
    assert res["is_photo"] is True
    assert "homomorphic_deshadow" not in res["applied_steps"]


# ---------------------------------------------------------------------------
# 5. Digital Fast-Path Bypass & Headless Import Guard
# ---------------------------------------------------------------------------

def test_05_digital_fast_path_bypasses_fft_and_headless_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Headless guard: zero PySide6 / ui.*
    real_import = builtins.__import__

    def _blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "PySide6" or name.startswith("PySide6.") or name == "ui" or name.startswith("ui."):
            raise ImportError(f"Blocked forbidden GUI import: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)
    src = Path(_REPO_ROOT, "ocr", "fft_image_enhancer.py").read_text(encoding="utf-8")
    assert "import PySide6" not in src and "from PySide6" not in src
    assert "from ui." not in src and "import ui." not in src

    # Build a 2-page PDF: Page 1 = native digital text, Page 2 = scanned raster image only
    doc = pymupdf.open()
    p1 = doc.new_page(width=595, height=842)
    p1.insert_textbox(
        pymupdf.Rect(50, 80, 540, 220),
        "Native digital vector PDF text page that must completely bypass FFT processing.",
        fontsize=12,
        fontname="helv",
    )
    p2 = doc.new_page(width=595, height=842)
    scan_img = _make_synthetic_text_page(300, 400).convert("RGB")
    buf = io.BytesIO()
    scan_img.save(buf, format="PNG")
    p2.insert_image(pymupdf.Rect(60, 80, 520, 680), stream=buf.getvalue())
    pdf_bytes = doc.tobytes()
    doc.close()

    fft_calls = {"count": 0}

    def _counting_fft(img: Image.Image) -> dict[str, Any]:
        fft_calls["count"] += 1
        return enhance_scanned_page_fft(img)

    routed = HybridPageRouter().route_pdf(
        pdf_bytes,
        enable_fft_cleanup=True,
        fft_enhancer=_counting_fft,
    )
    assert routed["telemetry"]["digital_pages"] == 1
    assert routed["telemetry"]["ocr_pages"] == 1
    assert routed["telemetry"]["fft_pages_enhanced"] == 1
    assert fft_calls["count"] == 1
    assert "fft_telemetry" not in routed["pages"][0]
    assert "fft_telemetry" in routed["pages"][1]
