"""
ocr/fft_image_enhancer.py
-------------------------
Phase 20: Zero-Dependency 2D Fourier Transform (FFT) Spectral Scan Cleanup & Quality Gate.

Uses only `numpy.fft` and `Pillow` (already installed in `./venv`; zero `opencv`, zero `PySide6`,
zero `ui/` imports). Designed strictly for scanned PDFs and camera book photos (`ocr_path`),
adding 0 ms overhead to native digital PDFs (`digital_fast_path`).

Capabilities:
1. `estimate_skew_angle_fft` & `deskew_image_fft`: ±15° tilt detection via 2D FFT log-magnitude
   polar spectrum sweep (~15-25 ms on CPU).
2. `flatten_illumination_fft`: Homomorphic frequency-domain shadow/gutter lighting flattening.
3. `suppress_periodic_noise_fft`: Automatic off-axis 2D notch filter for halftone/moiré grids.
4. `analyze_image_frequency_quality`: High-frequency sharpness/blur gate + photo vs. text-scan check.
5. `enhance_scanned_page_fft`: Unified orchestrator returning enhanced PIL Image + telemetry.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image


def _to_grayscale_array(image: Image.Image, max_dim: int = 512) -> np.ndarray:
    gray = image.convert("L")
    w, h = gray.size
    longest = max(w, h)
    if longest > max_dim and longest > 0:
        scale = max_dim / float(longest)
        gray = gray.resize((max(16, int(w * scale)), max(16, int(h * scale))), Image.Resampling.BILINEAR)
    return np.asarray(gray, dtype=np.float32)


def estimate_skew_angle_fft(
    image: Image.Image,
    *,
    max_angle: float = 15.0,
    step: float = 0.25,
) -> float:
    """
    Estimates document tilt angle in degrees (positive = rotated counter-clockwise)
    using the 2D FFT log-magnitude spectrum. Runs in ~15-25 ms on CPU.
    """
    arr = _to_grayscale_array(image, max_dim=512)
    h, w = arr.shape
    if h < 24 or w < 24:
        return 0.0

    # Invert so dark ink is bright signal, subtract mean, apply 2D Hann window,
    # and zero-pad to square N x N so df_x == df_y (exact physical angle for any aspect ratio!)
    inv = 255.0 - arr
    inv -= float(np.mean(inv))
    if float(np.std(inv)) < 1.0:
        return 0.0

    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    win_img = inv * win
    n_sq = max(h, w)
    sq = np.zeros((n_sq, n_sq), dtype=np.float32)
    y_off = (n_sq - h) // 2
    x_off = (n_sq - w) // 2
    sq[y_off : y_off + h, x_off : x_off + w] = win_img

    spectrum = np.fft.fftshift(np.fft.fft2(sq))
    log_mag = np.log1p(np.abs(spectrum))

    cy, cx = n_sq // 2, n_sq // 2
    r_max = (n_sq // 2) - 2
    r_min = max(6, int(r_max * 0.05))
    if r_max <= r_min + 2:
        return 0.0

    # Sample radial indices along the normal to text lines: (cx + r*sin(a), cy + r*cos(a))
    radii_pos = np.arange(r_min, r_max, dtype=np.float32)
    radii = np.concatenate((-radii_pos, radii_pos))

    angles = np.arange(-abs(max_angle), abs(max_angle) + 1e-6, max(0.1, float(step)), dtype=np.float32)
    best_angle = 0.0
    best_score = -1.0

    for ang in angles:
        rad = math.radians(float(ang))
        xs = np.rint(cx + radii * math.sin(rad)).astype(np.int32)
        ys = np.rint(cy + radii * math.cos(rad)).astype(np.int32)
        valid = (xs >= 0) & (xs < n_sq) & (ys >= 0) & (ys < n_sq)
        if not np.any(valid):
            continue
        score = float(np.mean(log_mag[ys[valid], xs[valid]]))
        if score > best_score:
            best_score = score
            best_angle = float(ang)

    return round(best_angle, 2)


def deskew_image_fft(
    image: Image.Image,
    *,
    max_angle: float = 15.0,
    min_apply_angle: float = 0.4,
) -> Tuple[Image.Image, float]:
    """Detects skew via 2D FFT and rotates back to 0° when `|angle| >= min_apply_angle`."""
    angle = estimate_skew_angle_fft(image, max_angle=max_angle)
    if abs(angle) < float(min_apply_angle):
        return image, angle

    fill: Any = (255, 255, 255) if image.mode == "RGB" else (255, 255, 255, 255) if image.mode == "RGBA" else 255
    rotated = image.rotate(-angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=fill)
    return rotated, angle


def _flatten_luminance_channel(y_arr: np.ndarray, cutoff_ratio: float = 0.03) -> np.ndarray:
    h, w = y_arr.shape
    log_y = np.log1p(np.clip(y_arr, 0.0, 255.0).astype(np.float64))
    f_shift = np.fft.fftshift(np.fft.fft2(log_y))

    yy, xx = np.ogrid[:h, :w]
    cy, cx = h / 2.0, w / 2.0
    dist_sq = (yy - cy) ** 2 + (xx - cx) ** 2
    d0 = max(2.0, float(cutoff_ratio) * min(h, w))

    # Smooth Gaussian high-pass homomorphic filter: strips slow illumination gradients
    low_gain = 0.08
    high_pass = low_gain + (1.0 - low_gain) * (1.0 - np.exp(-dist_sq / (2.0 * d0 * d0)))
    filtered = np.fft.ifft2(np.fft.ifftshift(f_shift * high_pass))
    out = np.expm1(np.real(filtered))

    # Stretch contrast gently so paper background sits near white and dark ink stays crisp
    lo = float(np.percentile(out, 1.0))
    hi = float(np.percentile(out, 96.0))
    if hi > lo + 1e-4:
        out = (out - lo) * (242.0 / (hi - lo)) + 10.0
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def flatten_illumination_fft(image: Image.Image, *, cutoff_ratio: float = 0.03) -> Image.Image:
    """
    Removes uneven lighting and book-spine gutter shadows via homomorphic 2D FFT filtering.
    Preserves color channels by filtering only luminance (`Y` in `YCbCr`) for RGB images.
    """
    if image.mode == "L":
        arr = np.asarray(image, dtype=np.float32)
        return Image.fromarray(_flatten_luminance_channel(arr, cutoff_ratio=cutoff_ratio), mode="L")

    rgb = image.convert("RGB")
    ycbcr = rgb.convert("YCbCr")
    y_ch, cb_ch, cr_ch = ycbcr.split()
    y_flat = Image.fromarray(
        _flatten_luminance_channel(np.asarray(y_ch, dtype=np.float32), cutoff_ratio=cutoff_ratio),
        mode="L",
    )
    return Image.merge("YCbCr", (y_flat, cb_ch, cr_ch)).convert("RGB")


def _suppress_periodic_luminance(
    y_arr: np.ndarray,
    *,
    spike_sigma: float = 5.5,
    notch_radius: int = 4,
    max_peaks: int = 12,
) -> Tuple[np.ndarray, int]:
    h, w = y_arr.shape
    f_shift = np.fft.fftshift(np.fft.fft2(y_arr.astype(np.float64)))
    log_mag = np.log1p(np.abs(f_shift))

    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)

    # Protect DC center and main horizontal/vertical axes (where text lines & stems live)
    protected = (dist < max(10.0, 0.04 * min(h, w))) | (np.abs(yy - cy) <= 3) | (np.abs(xx - cx) <= 3)
    mag = np.abs(f_shift)
    outer_mag = mag[~protected]
    outer_log = log_mag[~protected]
    if outer_log.size < 64:
        return np.clip(y_arr, 0, 255).astype(np.uint8), 0

    med_log = float(np.median(outer_log))
    mad_log = float(np.median(np.abs(outer_log - med_log))) + 1e-6
    med_mag = float(np.median(outer_mag)) + 1e-6
    log_thresh = med_log + max(3.5, float(spike_sigma) * 0.72) * 1.4826 * mad_log

    # True periodic halftone/moiré spikes stand out dramatically in BOTH log & linear magnitude
    cand_mask = (~protected) & (log_mag > log_thresh) & (mag > 18.0 * med_mag)
    cand_coords = np.argwhere(cand_mask)
    if cand_coords.size == 0:
        return np.clip(y_arr, 0, 255).astype(np.uint8), 0

    # Sort strongest peaks descending and notch up to `max_peaks` isolated spikes
    peak_vals = log_mag[cand_coords[:, 0], cand_coords[:, 1]]
    order = np.argsort(-peak_vals)
    notch = np.ones((h, w), dtype=np.float64)
    chosen: List[Tuple[int, int]] = []
    r2 = float(max(2, notch_radius) ** 2)

    for idx in order:
        py, px = int(cand_coords[idx, 0]), int(cand_coords[idx, 1])
        if any((py - cy0) ** 2 + (px - cx0) ** 2 < r2 * 2.0 for cy0, cx0 in chosen):
            continue
        chosen.append((py, px))
        d2 = (yy - py) ** 2 + (xx - px) ** 2
        notch *= 1.0 - np.exp(-d2 / (2.0 * r2))
        if len(chosen) >= max_peaks:
            break

    cleaned = np.real(np.fft.ifft2(np.fft.ifftshift(f_shift * notch)))
    return np.clip(cleaned, 0.0, 255.0).astype(np.uint8), len(chosen)


def suppress_periodic_noise_fft(
    image: Image.Image,
    *,
    spike_sigma: float = 5.5,
    notch_radius: int = 4,
) -> Tuple[Image.Image, int]:
    """
    Suppresses periodic halftone/moiré/grid patterns via an automatic 2D spectral notch filter.
    Returns `(cleaned_image, notched_peak_count)`.
    """
    if image.mode == "L":
        out_arr, n_peaks = _suppress_periodic_luminance(
            np.asarray(image, dtype=np.float32),
            spike_sigma=spike_sigma,
            notch_radius=notch_radius,
        )
        return Image.fromarray(out_arr, mode="L"), n_peaks

    rgb = image.convert("RGB")
    ycbcr = rgb.convert("YCbCr")
    y_ch, cb_ch, cr_ch = ycbcr.split()
    out_arr, n_peaks = _suppress_periodic_luminance(
        np.asarray(y_ch, dtype=np.float32),
        spike_sigma=spike_sigma,
        notch_radius=notch_radius,
    )
    if n_peaks == 0:
        return image, 0
    return Image.merge("YCbCr", (Image.fromarray(out_arr, mode="L"), cb_ch, cr_ch)).convert("RGB"), n_peaks


def analyze_image_frequency_quality(image: Image.Image) -> Dict[str, Any]:
    """
    Measures high-frequency sharpness (blur detection) and axis-harmonic concentration
    (distinguishing printed text scans from smooth continuous-tone photographs).
    """
    arr = _to_grayscale_array(image, max_dim=512)
    h, w = arr.shape
    centered = arr - float(np.mean(arr))
    if float(np.std(centered)) < 1.0:
        return {
            "sharpness_score": 0.0,
            "axis_energy_ratio": 0.0,
            "is_blurry": True,
            "is_photo": True,
        }

    mag = np.abs(np.fft.fftshift(np.fft.fft2(centered)))
    energy = mag ** 2
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    r_max = max(1.0, float(min(cy, cx)))

    non_dc = dist >= 3.0
    total_energy = float(np.sum(energy[non_dc])) + 1e-9

    high_freq = dist >= (0.22 * r_max)
    high_ratio = float(np.sum(energy[high_freq])) / total_energy
    # Normalize smoothly into [0.0, 1.0]
    sharpness = round(min(1.0, high_ratio * 2.5), 4)

    mid_high = dist >= max(8.0, 0.10 * r_max)
    mid_high_energy = float(np.sum(energy[mid_high])) + 1e-9
    axis_mask = mid_high & ((np.abs(yy - cy) <= 4) | (np.abs(xx - cx) <= 4))
    axis_ratio = round(float(np.sum(energy[axis_mask])) / mid_high_energy, 4)

    is_blurry = sharpness < 0.12
    # Continuous-tone photos have smooth isotropic decay (very low mid/high-freq sharpness or low axis harmonics)
    is_photo = (sharpness < 0.05) or ((axis_ratio < 0.16) and (sharpness < 0.25))

    return {
        "sharpness_score": sharpness,
        "axis_energy_ratio": axis_ratio,
        "is_blurry": is_blurry,
        "is_photo": is_photo,
    }


def enhance_scanned_page_fft(
    image: Image.Image,
    *,
    deskew: bool = True,
    deshadow: bool = True,
    denoise_periodic: bool = True,
) -> Dict[str, Any]:
    """
    Orchestrates 2D FFT spectral scan cleanup on a scanned page / camera book photo.
    Protects continuous-tone photos from aggressive illumination/notch filtering.
    """
    t0 = time.perf_counter()
    quality = analyze_image_frequency_quality(image)
    out_img = image
    applied: List[str] = []
    skew_deg = 0.0
    notched_peaks = 0

    if deskew:
        out_img, skew_deg = deskew_image_fft(out_img)
        if abs(skew_deg) >= 0.4:
            applied.append(f"deskew({skew_deg:+.2f}°)")

    if denoise_periodic and not quality["is_photo"]:
        out_img, notched_peaks = suppress_periodic_noise_fft(out_img)
        if notched_peaks > 0:
            applied.append(f"notch_denoise({notched_peaks}_peaks)")

    if deshadow and not quality["is_photo"]:
        out_img = flatten_illumination_fft(out_img)
        applied.append("homomorphic_deshadow")

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "image": out_img,
        "skew_deg": skew_deg,
        "sharpness_score": quality["sharpness_score"],
        "axis_energy_ratio": quality["axis_energy_ratio"],
        "is_blurry": quality["is_blurry"],
        "is_photo": quality["is_photo"],
        "notched_peaks": notched_peaks,
        "applied_steps": applied,
        "elapsed_ms": elapsed_ms,
    }
