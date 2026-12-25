"""
exporters/image_text_translator.py
----------------------------------
In-Image Diagram & Picture Text Translation Engine.

Detects, extracts, translates, and seamlessly re-renders text labels embedded inside
diagrams, flowcharts, charts, maps, and labeled pictures while leaving arrows, lines,
icons, shapes, and pure photographs 100% untouched.

Pipeline:
1. Sparse-text OCR (`tesseract --psm 11 tsv` via `subprocess.run(..., shell=False)`)
   on 2x-upscaled diagrams (capped at 2400px for VPS RAM safety). Zero extra pip deps.
2. Pure-photo guard: discards low-confidence noise (`conf < 55`) and non-alphabetic
   tokens; images without valid labels are returned byte-for-byte untouched.
3. Line-aware phrase grouping: merges adjacent words on the same horizontal baseline
   into complete diagram labels while keeping separate boxes distinct.
4. Batch translation with optional per-tenant SQLite WAL `TranslationMemoryCache`.
5. Surgical 2px perimeter median RGB background fill + automatic luminance ink pick.
6. HarfBuzz-shaped Indic/RTL/Latin rendering via PyMuPDF `page.insert_htmlbox` on an
   exact-pixel 72-dpi canvas, preserving original image dimensions and format.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import html as html_lib
import io
import os
import re
import shutil
import statistics
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pymupdf
from PIL import Image

from exporters.layout_math import is_rtl_language, resolve_script_font_path, with_visible_full_stops
from services.language_grammar_checker import check_and_fix_language_grammar
from translation.batch_optimizer import (
    TranslationMemoryCache,
    compute_tm_key,
    normalize_segment_text,
)

# Minimum image dimensions to consider for embedded diagram OCR (skips tiny bullets/icons)
MIN_DIAGRAM_WIDTH_PX = 60
MIN_DIAGRAM_HEIGHT_PX = 30
MAX_OCR_DIMENSION_PX = 2400
MAX_DIAGRAM_PIXELS = 16_000_000  # ~4000x4000 VPS decompression-bomb safety cap


def _to_rgb_white_bg(pil_img: Image.Image) -> Image.Image:
    """
    Converts any PIL image (including RGBA, LA, or palette-with-transparency PNGs) to RGB
    by compositing transparent pixels over clean white instead of black.
    """
    if pil_img.mode in ("RGBA", "LA") or (pil_img.mode == "P" and "transparency" in pil_img.info):
        rgba = pil_img.convert("RGBA")
        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(white, rgba).convert("RGB")
    if pil_img.mode == "RGB":
        return pil_img.copy()
    return pil_img.convert("RGB")

_TESS_LANG_MAP: Dict[str, str] = {
    "eng": "eng",
    "en": "eng",
    "hin": "hin",
    "hi": "hin",
    "mar": "mar",
    "mr": "mar",
    "tam": "tam",
    "ta": "tam",
    "tel": "tel",
    "te": "tel",
    "ben": "ben",
    "bn": "ben",
    "guj": "guj",
    "gu": "guj",
    "kan": "kan",
    "kn": "kan",
    "mal": "mal",
    "ml": "mal",
    "pan": "pan",
    "pa": "pan",
    "ori": "ori",
    "or": "ori",
    "asm": "asm",
    "as": "asm",
    "nep": "nep",
    "ne": "nep",
    "san": "san",
    "sa": "san",
    "urd": "urd",
    "ur": "urd",
    "ara": "ara",
    "ar": "ara",
}

_NON_TRANSLATABLE_LABEL_RE = re.compile(
    r"^(?:[\d\s.,:%+\-–—/()\[\]{}#@*=<>!?।॥،؟$€£₹°]+|https?://\S+|www\.\S+|\S+@\S+\.\S+)$"
)


def _resolve_tesseract_lang(source_lang: str) -> str:
    key = (source_lang or "eng").strip().lower().split("_")[0].split("-")[0]
    if key in ("auto", ""):
        return "eng"
    return _TESS_LANG_MAP.get(key, "eng")


def _is_valid_diagram_label(text: str) -> bool:
    clean = (text or "").strip()
    if not clean:
        return False
    if _NON_TRANSLATABLE_LABEL_RE.match(clean):
        return False
    alpha_count = sum(1 for ch in clean if ch.isalpha())
    # Require at least 2 alphabetic characters so stray diagram ticks/arrows ("I", "O", "v")
    # are never misclassified as translatable text labels.
    return alpha_count >= 2


def _parse_tesseract_tsv(
    tsv_text: str,
    *,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    min_conf: float = 55.0,
) -> List[Dict[str, Any]]:
    """Parses Tesseract TSV stdout into original-pixel word bounding boxes."""
    if not tsv_text:
        return []
    lines = tsv_text.splitlines()
    if len(lines) < 2:
        return []

    header = lines[0].split("\t")
    col = {name.strip(): idx for idx, name in enumerate(header)}
    required = ("level", "left", "top", "width", "height", "conf", "text")
    if not all(k in col for k in required):
        return []

    words: List[Dict[str, Any]] = []
    for row_str in lines[1:]:
        parts = row_str.split("\t")
        if len(parts) <= col["text"]:
            continue
        try:
            level = int(parts[col["level"]])
            if level != 5:
                continue
            conf = float(parts[col["conf"]])
            if conf < min_conf:
                continue
            txt = parts[col["text"]].strip()
            if not txt:
                continue
            left = float(parts[col["left"]]) / scale_x
            top = float(parts[col["top"]]) / scale_y
            width = float(parts[col["width"]]) / scale_x
            height = float(parts[col["height"]]) / scale_y
            if width <= 1.0 or height <= 1.0:
                continue
            words.append(
                {
                    "text": txt,
                    "x0": left,
                    "y0": top,
                    "x1": left + width,
                    "y1": top + height,
                    "conf": conf,
                    "block_num": int(parts[col["block_num"]]) if "block_num" in col else 0,
                    "par_num": int(parts[col["par_num"]]) if "par_num" in col else 0,
                    "line_num": int(parts[col["line_num"]]) if "line_num" in col else 0,
                }
            )
        except (ValueError, IndexError) as _sup_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("exporters.image_text_translator", "line_182", _sup_exc, severity="debug")
            continue
    return words


def extract_diagram_word_boxes(
    pil_img: Image.Image,
    *,
    source_lang: str = "eng",
    min_conf: float = 55.0,
    timeout_sec: int = 25,
) -> List[Dict[str, Any]]:
    """
    Runs Tesseract CLI (`--psm 11` sparse text, TSV output) on a 2x-upscaled diagram image.
    Returns word boxes in original image pixel coordinates, or [] if Tesseract is unavailable.
    """
    tesseract_bin = shutil.which("tesseract")
    if not tesseract_bin:
        return []

    w, h = pil_img.size
    if w < MIN_DIAGRAM_WIDTH_PX or h < MIN_DIAGRAM_HEIGHT_PX:
        return []

    # Upscale 2x for small diagrams so tiny labels are read cleanly, capped for VPS RAM safety.
    scale = 2.0 if max(w, h) < 1200 else 1.0
    if max(w * scale, h * scale) > MAX_OCR_DIMENSION_PX:
        scale = MAX_OCR_DIMENSION_PX / float(max(w, h))
    scale = max(1.0, scale)

    rgb_img = pil_img.convert("RGB")
    if scale > 1.01:
        up_w = max(1, int(round(w * scale)))
        up_h = max(1, int(round(h * scale)))
        ocr_img = rgb_img.resize((up_w, up_h), Image.Resampling.LANCZOS)
        scale_x = up_w / float(w)
        scale_y = up_h / float(h)
    else:
        ocr_img = rgb_img
        scale_x = 1.0
        scale_y = 1.0

    tess_lang = _resolve_tesseract_lang(source_lang)

    with tempfile.TemporaryDirectory(prefix="localai_diag_ocr_") as tmp_dir:
        tmp_png = os.path.join(tmp_dir, "diagram.png")
        ocr_img.save(tmp_png, format="PNG")

        def _invoke(lang_code: str) -> Tuple[int, str]:
            proc = subprocess.run(
                [tesseract_bin, tmp_png, "stdout", "-l", lang_code, "--psm", "11", "tsv"],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
                shell=False,
            )
            return proc.returncode, proc.stdout or ""

        try:
            rc, out = _invoke(tess_lang)
            if rc != 0 and tess_lang != "eng":
                rc, out = _invoke("eng")
        except (OSError, subprocess.SubprocessError):
            return []

        words = (
            _parse_tesseract_tsv(out, scale_x=scale_x, scale_y=scale_y, min_conf=min_conf)
            if rc == 0 and out
            else []
        )

        # Second pass on a high-contrast black/white copy: dark labels printed on coloured
        # bands (yellow/orange pyramid tiers, shaded table rows) are often invisible to
        # Tesseract in colour. Only confident, non-overlapping real words are merged in.
        try:
            from PIL import ImageOps

            bw_img = ImageOps.autocontrast(ocr_img.convert("L")).point(lambda p: 0 if p < 120 else 255)
            tmp_bw = os.path.join(tmp_dir, "diagram_bw.png")
            bw_img.save(tmp_bw, format="PNG")
            proc_bw = subprocess.run(
                [tesseract_bin, tmp_bw, "stdout", "-l", tess_lang, "--psm", "11", "tsv"],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
                shell=False,
            )
            if proc_bw.returncode == 0 and proc_bw.stdout:
                bw_words = _parse_tesseract_tsv(
                    proc_bw.stdout, scale_x=scale_x, scale_y=scale_y, min_conf=max(min_conf, 70.0)
                )

                def _overlaps(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
                    ix = max(0.0, min(a["x1"], b["x1"]) - max(a["x0"], b["x0"]))
                    iy = max(0.0, min(a["y1"], b["y1"]) - max(a["y0"], b["y0"]))
                    inter = ix * iy
                    area_a = max(1.0, (a["x1"] - a["x0"]) * (a["y1"] - a["y0"]))
                    return inter >= 0.3 * area_a

                for bw in bw_words:
                    if sum(1 for ch in str(bw.get("text") or "") if ch.isalpha()) < 2:
                        continue
                    if not any(_overlaps(bw, wa) for wa in words):
                        words.append(bw)
        except (OSError, subprocess.SubprocessError, ValueError) as _sup_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("exporters.image_text_translator", "line_288", _sup_exc, severity="debug")

        return words


def group_ocr_words_into_labels(
    words: Sequence[Dict[str, Any]],
    *,
    min_conf: float = 55.0,
) -> List[Dict[str, Any]]:
    """
    Merges adjacent OCR words on the same horizontal baseline into clean diagram label phrases,
    while keeping words inside distinct boxes/callouts separate.
    """
    filtered: List[Dict[str, Any]] = []
    for raw in words:
        txt = str(raw.get("text") or "").strip()
        if not txt:
            continue
        conf = float(raw.get("conf", 100.0))
        if conf < min_conf:
            continue
        x0 = float(raw.get("x0", 0.0))
        y0 = float(raw.get("y0", 0.0))
        x1 = float(raw.get("x1", 0.0))
        y1 = float(raw.get("y1", 0.0))
        if x1 <= x0 or y1 <= y0:
            continue
        filtered.append(
            {
                "text": txt,
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
                "h": y1 - y0,
                "yc": 0.5 * (y0 + y1),
                "conf": conf,
            }
        )

    if not filtered:
        return []

    # Sort top-to-bottom, then left-to-right; cluster into horizontal line groups
    filtered.sort(key=lambda w: (w["yc"], w["x0"]))
    clusters: List[List[Dict[str, Any]]] = []

    for word in filtered:
        best_cluster: Optional[List[Dict[str, Any]]] = None
        best_gap = float("inf")
        for cl in clusters:
            # Check vertical alignment against the cluster's current vertical band
            cl_y0 = min(item["y0"] for item in cl)
            cl_y1 = max(item["y1"] for item in cl)
            cl_h = max(1.0, cl_y1 - cl_y0)
            min_h = max(1.0, min(word["h"], cl_h))
            v_overlap = min(word["y1"], cl_y1) - max(word["y0"], cl_y0)
            cl_yc = 0.5 * (cl_y0 + cl_y1)
            same_line = (v_overlap >= 0.42 * min_h) or (abs(word["yc"] - cl_yc) <= 0.50 * min_h)
            if not same_line:
                continue

            # Check horizontal proximity to the nearest word in the cluster
            avg_h = 0.5 * (word["h"] + cl_h)
            max_h_gap = max(1.8 * avg_h, 22.0)
            cl_x0 = min(item["x0"] for item in cl)
            cl_x1 = max(item["x1"] for item in cl)
            if word["x0"] >= cl_x1:
                h_gap = word["x0"] - cl_x1
            elif cl_x0 >= word["x1"]:
                h_gap = cl_x0 - word["x1"]
            else:
                h_gap = 0.0

            if h_gap <= max_h_gap and h_gap < best_gap:
                best_gap = h_gap
                best_cluster = cl

        if best_cluster is not None:
            best_cluster.append(word)
        else:
            clusters.append([word])

    labels: List[Dict[str, Any]] = []
    for cl in clusters:
        cl.sort(key=lambda item: item["x0"])
        phrase = " ".join(item["text"] for item in cl).strip()
        if not _is_valid_diagram_label(phrase):
            continue
        x0 = min(item["x0"] for item in cl)
        y0 = min(item["y0"] for item in cl)
        x1 = max(item["x1"] for item in cl)
        y1 = max(item["y1"] for item in cl)
        avg_conf = sum(item["conf"] for item in cl) / float(len(cl))
        labels.append(
            {
                "text": phrase,
                "bbox": (round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)),
                "word_count": len(cl),
                "avg_conf": round(avg_conf, 1),
            }
        )

    labels.sort(key=lambda item: (item["bbox"][1], item["bbox"][0]))
    return labels


def sample_perimeter_bg_rgb(
    pil_img: Image.Image,
    bbox: Sequence[float],
    *,
    ring_px: int = 3,
) -> Tuple[int, int, int]:
    """
    Samples a thin perimeter ring immediately outside `bbox` and returns the median (R, G, B)
    so colored diagram boxes and tinted callouts are matched seamlessly without skewing
    from adjacent arrows or dark borders.
    """
    rgb = pil_img if pil_img.mode == "RGB" else pil_img.convert("RGB")
    w, h = rgb.size
    x0 = max(0, int(round(bbox[0])))
    y0 = max(0, int(round(bbox[1])))
    x1 = min(w - 1, int(round(bbox[2])))
    y1 = min(h - 1, int(round(bbox[3])))

    rs: List[int] = []
    gs: List[int] = []
    bs: List[int] = []
    px = rgb.load()
    if px is None:
        return (255, 255, 255)

    step_x = max(1, (x1 - x0) // 24)
    step_y = max(1, (y1 - y0) // 12)

    for offset in range(1, ring_px + 1):
        ty = max(0, y0 - offset)
        by = min(h - 1, y1 + offset)
        for x in range(max(0, x0 - offset), min(w, x1 + offset + 1), step_x):
            for y in (ty, by):
                r, g, b = px[x, y]
                rs.append(r)
                gs.append(g)
                bs.append(b)
        lx = max(0, x0 - offset)
        rx = min(w - 1, x1 + offset)
        for y in range(max(0, y0), min(h, y1 + 1), step_y):
            for x in (lx, rx):
                r, g, b = px[x, y]
                rs.append(r)
                gs.append(g)
                bs.append(b)

    if not rs:
        return (255, 255, 255)

    return (
        int(round(statistics.median(rs))),
        int(round(statistics.median(gs))),
        int(round(statistics.median(bs))),
    )


def pick_contrast_ink_hex(bg_rgb: Tuple[int, int, int]) -> str:
    """Chooses crisp dark or white ink based on perceptual luminance of the label background."""
    r, g, b = bg_rgb
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    return "#111827" if luminance >= 135.0 else "#FFFFFF"


def _translate_diagram_labels(
    labels: Sequence[str],
    translate_texts_fn: Callable[[List[str]], List[str]],
    *,
    source_lang: str = "eng",
    target_lang: str = "hin",
    domain: str = "general",
    tenant_id: str = "default",
    tm_cache: Optional[TranslationMemoryCache] = None,
    glossary: Optional[Dict[str, str]] = None,
) -> List[str]:
    """Deduplicated, TM-cached batch translation for diagram label phrases with unified glossary enforcement."""
    if not labels:
        return []

    from translation.unified_glossary import resolve_unified_glossary

    ug = resolve_unified_glossary(
        source_lang=source_lang,
        target_lang=target_lang,
        domain_profile=domain,
        extra_glossary=glossary,
    )

    results: List[Optional[str]] = [None] * len(labels)
    key_to_indices: Dict[str, List[int]] = {}
    unique_to_translate: List[Tuple[str, str]] = []

    for idx, raw in enumerate(labels):
        s = str(raw or "").strip()
        if not _is_valid_diagram_label(s):
            results[idx] = s
            continue
        norm = normalize_segment_text(s)
        t_key = compute_tm_key(
            tenant_id=tenant_id,
            source_lang=source_lang,
            target_lang=target_lang,
            domain=domain,
            text=norm,
        )
        if tm_cache is not None:
            cached = tm_cache.get(t_key)
            if cached is not None:
                if ug.has_terms:
                    cached, _ = ug.enforce_deterministic(norm, cached)
                results[idx] = cached
                continue
        if t_key in key_to_indices:
            key_to_indices[t_key].append(idx)
        else:
            key_to_indices[t_key] = [idx]
            unique_to_translate.append((t_key, norm))

    newly_translated_pairs: List[Tuple[str, str]] = []
    if unique_to_translate:
        masked_pairs = [
            ug.mask_for_translation(item[1]) if ug.has_terms else (item[1], {})
            for item in unique_to_translate
        ]
        src_batch = [mp[0] for mp in masked_pairs]
        out_batch = translate_texts_fn(src_batch)
        if len(out_batch) != len(src_batch):
            raise RuntimeError(
                f"Diagram label translator returned {len(out_batch)} outputs for {len(src_batch)} inputs."
            )
        for (tk, src_norm), (_m_src, g_map), raw_tr in zip(unique_to_translate, masked_pairs, out_batch):
            restored_tr = str(raw_tr or "")
            if g_map:
                restored_tr, _ = ug.restore_from_translation(restored_tr, g_map)
            cleaned = check_and_fix_language_grammar(
                restored_tr, target_lang=target_lang
            )["corrected_text"]
            final_tr = (cleaned or restored_tr).strip()
            if ug.has_terms and final_tr:
                final_tr, _ = ug.enforce_deterministic(src_norm, final_tr)
            newly_translated_pairs.append((tk, final_tr))
            for orig_idx in key_to_indices[tk]:
                results[orig_idx] = final_tr

    if tm_cache is not None and newly_translated_pairs:
        tm_cache.put_many(tenant_id, newly_translated_pairs)

    return [r if r is not None else str(orig) for r, orig in zip(results, labels)]


def compute_wcag_contrast_ratio(fg_rgb: Tuple[int, int, int], bg_rgb: Tuple[int, int, int]) -> float:
    """Computes exact WCAG 2.1 contrast ratio between foreground and background sRGB triples."""
    def _rel_lum(rgb: Tuple[int, int, int]) -> float:
        vals = []
        for c in rgb[:3]:
            s = max(0.0, min(1.0, float(c) / 255.0))
            vals.append(s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4)
        return 0.2126 * vals[0] + 0.7152 * vals[1] + 0.0722 * vals[2]

    l1 = _rel_lum(fg_rgb)
    l2 = _rel_lum(bg_rgb)
    hi, lo = max(l1, l2), min(l1, l2)
    return round((hi + 0.05) / (lo + 0.05), 2)


def pick_wcag_compliant_ink(
    bg_rgb: Tuple[int, int, int],
    preferred_fg_rgb: Optional[Tuple[int, int, int]] = None,
    min_ratio: float = 4.5,
) -> Tuple[str, float]:
    """
    Preserves `preferred_fg_rgb` if it meets WCAG >= 4.5:1 against `bg_rgb`;
    otherwise selects crisp high-contrast dark (#111111) or light (#FFFFFF) ink.
    Returns `(hex_color, contrast_ratio)`.
    """
    if preferred_fg_rgb is not None:
        r = compute_wcag_contrast_ratio(preferred_fg_rgb, bg_rgb)
        if r >= min_ratio:
            return f"#{preferred_fg_rgb[0]:02x}{preferred_fg_rgb[1]:02x}{preferred_fg_rgb[2]:02x}", r
    dark = (17, 17, 17)
    light = (255, 255, 255)
    r_dark = compute_wcag_contrast_ratio(dark, bg_rgb)
    r_light = compute_wcag_contrast_ratio(light, bg_rgb)
    if r_dark >= r_light:
        return "#111111", r_dark
    return "#ffffff", r_light


def _verify_erased_region_ghost_free(
    pil_rgb: Image.Image,
    bbox: Tuple[float, float, float, float],
    bg_rgb: Tuple[int, int, int],
) -> bool:
    """
    Ghost-Text Post-OCR / Stroke Guard: verifies that the erased region has no sharp
    high-contrast residual glyph strokes before rendering translated Indic text.
    """
    import numpy as np

    w, h = pil_rgb.size
    x0 = max(0, int(round(bbox[0])))
    y0 = max(0, int(round(bbox[1])))
    x1 = min(w, int(round(bbox[2])))
    y1 = min(h, int(round(bbox[3])))
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return True
    crop = np.asarray(pil_rgb.crop((x0, y0, x1, y1)), dtype=np.float32)
    # High-frequency local gradient (sharp glyph edges) should be minimal after clean erasure
    gx = np.abs(np.diff(crop, axis=1)).mean(axis=-1)
    gy = np.abs(np.diff(crop, axis=0)).mean(axis=-1)
    sharp_ratio = float(max((gx > 35.0).mean(), (gy > 35.0).mean()))
    return sharp_ratio < 0.08


def erase_text_region_adaptive(
    pil_rgb: Image.Image,
    bbox: Tuple[float, float, float, float],
    *,
    pad_x: int = 3,
    pad_y: int = 2,
    variance_threshold: float = 14.0,
) -> Tuple[Tuple[int, int, int], str]:
    """
    Phase 3 Variance-Adaptive Text Erasure on `pil_rgb` (in-place):
    - Proportional mask dilation (+10-18% of box height) eliminates anti-aliased source halos.
    - Low perimeter variance (<= threshold, e.g. clean diagram box) -> crisp solid perimeter fill (`flat_fill`).
    - High perimeter variance (gradients, maps, photos) -> crop-only OpenCV Telea inpainting (`cv2_telea`)
      when `cv2` is installed, else zero-dependency NumPy bilinear boundary interpolation (`bilinear_inpaint`).
    Returns `(bg_rgb, bg_mode)`.
    """
    import numpy as np

    w, h = pil_rgb.size
    box_h = max(1.0, float(bbox[3]) - float(bbox[1]))
    dilate = max(2, min(8, int(round(box_h * 0.14))))
    eff_pad_x = max(int(pad_x), dilate)
    eff_pad_y = max(int(pad_y), dilate)
    x0 = max(0, int(round(bbox[0])) - eff_pad_x)
    y0 = max(0, int(round(bbox[1])) - eff_pad_y)
    x1 = min(w, int(round(bbox[2])) + eff_pad_x)
    y1 = min(h, int(round(bbox[3])) + eff_pad_y)
    bg_rgb = sample_perimeter_bg_rgb(pil_rgb, bbox)
    if x1 <= x0 or y1 <= y0:
        return bg_rgb, "flat_fill"

    arr = np.asarray(pil_rgb, dtype=np.uint8)
    # Collect 2px perimeter ring pixels to measure background texture/gradient variance
    ring_parts = []
    if y0 > 0:
        ring_parts.append(arr[max(0, y0 - 2) : y0, x0:x1].reshape(-1, 3))
    if y1 < h:
        ring_parts.append(arr[y1 : min(h, y1 + 2), x0:x1].reshape(-1, 3))
    if x0 > 0:
        ring_parts.append(arr[y0:y1, max(0, x0 - 2) : x0].reshape(-1, 3))
    if x1 < w:
        ring_parts.append(arr[y0:y1, x1 : min(w, x1 + 2)].reshape(-1, 3))
    std_val = float(np.std(np.concatenate(ring_parts, axis=0))) if ring_parts else 0.0

    if std_val <= float(variance_threshold):
        out = arr.copy()
        out[y0:y1, x0:x1] = np.array(bg_rgb, dtype=np.uint8)
        pil_rgb.paste(Image.fromarray(out[y0:y1, x0:x1]), (x0, y0))
        return bg_rgb, "flat_fill"

    # High-variance / gradient / photo background -> try OpenCV Telea inpainting first
    try:
        import cv2  # type: ignore[import-not-found]
        m_pad = 12
        cx0, cy0 = max(0, x0 - m_pad), max(0, y0 - m_pad)
        cx1, cy1 = min(w, x1 + m_pad), min(h, y1 + m_pad)
        crop = arr[cy0:cy1, cx0:cx1].copy()
        mask = np.zeros((cy1 - cy0, cx1 - cx0), dtype=np.uint8)
        mask[y0 - cy0 : y1 - cy0, x0 - cx0 : x1 - cx0] = 255
        inpainted = cv2.inpaint(crop, mask, 3, cv2.INPAINT_TELEA)
        pil_rgb.paste(Image.fromarray(inpainted[y0 - cy0 : y1 - cy0, x0 - cx0 : x1 - cx0]), (x0, y0))
        return bg_rgb, "cv2_telea"
    except Exception as _sup_exc:
        from services.runtime_incident_store import record_runtime_incident as _rec_inc
        _rec_inc("exporters.image_text_translator", "line_651", _sup_exc, severity="debug")

    # Zero-dependency NumPy bilinear boundary interpolation fallback (smoothly preserves gradients!)
    bh, bw = y1 - y0, x1 - x0
    top_row = arr[max(0, y0 - 1), x0:x1].astype(np.float32)
    bot_row = arr[min(h - 1, y1), x0:x1].astype(np.float32)
    left_col = arr[y0:y1, max(0, x0 - 1)].astype(np.float32)
    right_col = arr[y0:y1, min(w - 1, x1)].astype(np.float32)

    ty = np.linspace(0.0, 1.0, bh, dtype=np.float32)[:, None, None]
    tx = np.linspace(0.0, 1.0, bw, dtype=np.float32)[None, :, None]
    v_interp = (1.0 - ty) * top_row[None, :, :] + ty * bot_row[None, :, :]
    h_interp = (1.0 - tx) * left_col[:, None, :] + tx * right_col[:, None, :]
    blended = np.clip(0.5 * v_interp + 0.5 * h_interp, 0, 255).astype(np.uint8)
    pil_rgb.paste(Image.fromarray(blended), (x0, y0))
    return bg_rgb, "bilinear_inpaint"


def extract_diagram_candidate_labels(
    image_bytes: bytes,
    *,
    source_lang: str = "eng",
    min_conf: float = 55.0,
    ocr_boxes_fn: Optional[Callable[[Image.Image, str], List[Dict[str, Any]]]] = None,
) -> List[Dict[str, Any]]:
    """
    Thread-safe CPU/Tesseract OCR label extraction pass for parallel diagram pipelines.
    Returns grouped OCR label dicts (or `[]` for pure photos / tiny icons / oversized images).
    """
    if not image_bytes:
        return []
    try:
        with Image.open(io.BytesIO(image_bytes)) as pil_img:
            w0, h0 = pil_img.size
            if (w0 * h0) > MAX_DIAGRAM_PIXELS:
                return []
            if w0 < MIN_DIAGRAM_WIDTH_PX or h0 < MIN_DIAGRAM_HEIGHT_PX:
                return []
            pil_rgb = _to_rgb_white_bg(pil_img)
    except Exception:
        return []
    raw_words = (
        ocr_boxes_fn(pil_rgb, source_lang)
        if ocr_boxes_fn is not None
        else extract_diagram_word_boxes(pil_rgb, source_lang=source_lang, min_conf=min_conf)
    )
    return group_ocr_words_into_labels(raw_words, min_conf=min_conf)


def translate_image_bytes(
    image_bytes: bytes,
    *,
    translate_texts_fn: Callable[[List[str]], List[str]],
    source_lang: str = "eng",
    target_lang: str = "hin",
    domain: str = "general",
    tenant_id: str = "default",
    tm_cache: Optional[TranslationMemoryCache] = None,
    min_conf: float = 55.0,
    output_format: Optional[str] = None,
    ocr_boxes_fn: Optional[Callable[[Image.Image, str], List[Dict[str, Any]]]] = None,
    glossary: Optional[Dict[str, str]] = None,
    label_overrides: Optional[Dict[int, str]] = None,
    vlm_escalate_fn: Optional[Callable[[bytes, List[Dict[str, Any]], str], Dict[int, str]]] = None,
    vlm_conf_threshold: float = 75.0,
    pregrouped_labels: Optional[List[Dict[str, Any]]] = None,
    pretranslated_label_map: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    Translates text labels inside an embedded diagram or picture image in-place.

    Returns:
      {
        "bytes": bytes,             # Translated image bytes (or original untouched bytes)
        "changed": bool,            # True if at least one label was translated & re-rendered
        "label_count": int,         # Detected valid labels
        "translated_count": int,    # Labels actually replaced
        "labels": List[Dict],       # [{"source": ..., "translated": ..., "bbox": ...}]
      }
    """
    if not image_bytes:
        return {
            "bytes": image_bytes,
            "changed": False,
            "label_count": 0,
            "translated_count": 0,
            "labels": [],
        }

    try:
        with Image.open(io.BytesIO(image_bytes)) as pil_img:
            orig_format = (output_format or pil_img.format or "PNG").upper()
            if orig_format not in ("PNG", "JPEG", "JPG", "WEBP"):
                orig_format = "PNG"
            w0, h0 = pil_img.size
            if (w0 * h0) > MAX_DIAGRAM_PIXELS:
                return {
                    "bytes": image_bytes,
                    "changed": False,
                    "label_count": 0,
                    "translated_count": 0,
                    "labels": [],
                }
            # Phase D: Preserve original alpha channel (SMask/RGBA/LA) for PNG/WEBP re-injection
            # and normalize CMYK/palette images cleanly to RGB before OCR & inpainting.
            orig_alpha: Optional[Image.Image] = None
            if pil_img.mode in ("RGBA", "LA"):
                orig_alpha = pil_img.getchannel("A").copy()
            elif pil_img.mode == "P" and "transparency" in pil_img.info:
                orig_alpha = pil_img.convert("RGBA").getchannel("A").copy()
            pil_rgb = _to_rgb_white_bg(pil_img)
    except Exception:
        return {
            "bytes": image_bytes,
            "changed": False,
            "label_count": 0,
            "translated_count": 0,
            "labels": [],
        }

    w, h = pil_rgb.size
    if w < MIN_DIAGRAM_WIDTH_PX or h < MIN_DIAGRAM_HEIGHT_PX:
        return {
            "bytes": image_bytes,
            "changed": False,
            "label_count": 0,
            "translated_count": 0,
            "labels": [],
        }

    if pregrouped_labels is not None:
        grouped_labels = [dict(g) for g in pregrouped_labels]
    else:
        raw_words = (
            ocr_boxes_fn(pil_rgb, source_lang)
            if ocr_boxes_fn is not None
            else extract_diagram_word_boxes(pil_rgb, source_lang=source_lang, min_conf=min_conf)
        )
        grouped_labels = group_ocr_words_into_labels(raw_words, min_conf=min_conf)
    if not grouped_labels:
        return {
            "bytes": image_bytes,
            "changed": False,
            "label_count": 0,
            "translated_count": 0,
            "labels": [],
            "vlm_escalated_count": 0,
            "needs_human_review_count": 0,
        }

    # Phase D: Low-confidence (< 75%) full-context VLM escalation (full image + bbox coords)
    vlm_escalated_count = 0
    needs_human_review_count = 0
    low_conf_boxes: List[Dict[str, Any]] = []
    for idx_g, g_item in enumerate(grouped_labels):
        raw_c = float(g_item.get("avg_conf", g_item.get("conf", 100.0)))
        norm_c = raw_c * 100.0 if 0.0 < raw_c <= 1.0 else raw_c
        if norm_c < float(vlm_conf_threshold):
            low_conf_boxes.append({"index": idx_g, "bbox": g_item.get("bbox"), "text": g_item.get("text", ""), "conf": norm_c})
    if low_conf_boxes:
        vlm_fixes: Dict[int, str] = {}
        if callable(vlm_escalate_fn):
            try:
                vlm_fixes = dict(vlm_escalate_fn(image_bytes, low_conf_boxes, source_lang) or {})
            except Exception:
                vlm_fixes = {}
        for lcb in low_conf_boxes:
            g_i = int(lcb["index"])
            fixed_txt = str(vlm_fixes.get(g_i) or "").strip()
            if fixed_txt:
                grouped_labels[g_i]["text"] = fixed_txt
                grouped_labels[g_i]["vlm_escalated"] = True
                vlm_escalated_count += 1
            else:
                grouped_labels[g_i]["needs_human_review"] = True
                needs_human_review_count += 1

    source_texts = [item["text"] for item in grouped_labels]
    if pretranslated_label_map is not None and all(st in pretranslated_label_map for st in source_texts):
        translated_texts = [pretranslated_label_map[st] for st in source_texts]
    else:
        translated_texts = _translate_diagram_labels(
            source_texts,
            translate_texts_fn=translate_texts_fn,
            source_lang=source_lang,
            target_lang=target_lang,
            domain=domain,
            tenant_id=tenant_id,
            tm_cache=tm_cache,
            glossary=glossary,
        )

    # Check if any label actually changed (applying unified Unicode glossary & human label_overrides)
    from translation.unified_glossary import normalize_lookup_key, resolve_unified_glossary
    ug_lbl = resolve_unified_glossary(
        source_lang=source_lang,
        target_lang=target_lang,
        domain_profile=domain,
        extra_glossary=glossary,
    )
    norm_glossary = {normalize_lookup_key(k): v for k, v in ug_lbl.terms.items()}
    overrides = label_overrides or {}
    label_records: List[Dict[str, Any]] = []
    any_changed = False
    for idx_lbl, (item, tr_text) in enumerate(zip(grouped_labels, translated_texts)):
        src_l = item["text"]
        src_lk = normalize_lookup_key(src_l)
        if idx_lbl in overrides and str(overrides[idx_lbl]).strip():
            clean_tr = str(overrides[idx_lbl]).strip()
            human_locked = True
        elif src_lk in norm_glossary:
            clean_tr = norm_glossary[src_lk]
            human_locked = False
        else:
            clean_tr = (tr_text or "").strip()
            if ug_lbl.has_terms and clean_tr:
                clean_tr, _ = ug_lbl.enforce_deterministic(src_l, clean_tr)
            human_locked = False
        if clean_tr and clean_tr != src_l:
            any_changed = True
        label_records.append(
            {
                "label_index": idx_lbl,
                "source": src_l,
                "translated": clean_tr or src_l,
                "bbox": item["bbox"],
                "human_locked": human_locked,
                "bg_mode": "flat_fill",
            }
        )

    if not any_changed:
        return {
            "bytes": image_bytes,
            "changed": False,
            "label_count": len(label_records),
            "translated_count": 0,
            "labels": label_records,
        }

    # Phase 3 + Certification Guard: Variance-adaptive erasure + Ghost-Text verification
    bg_meta_by_idx: Dict[int, Tuple[Tuple[int, int, int], str]] = {}
    for rec in label_records:
        if rec["translated"] and rec["translated"] != rec["source"]:
            bg_rgb_i, bg_mode_i = erase_text_region_adaptive(pil_rgb, rec["bbox"])
            ghost_ok = _verify_erased_region_ghost_free(pil_rgb, rec["bbox"], bg_rgb_i)
            if not ghost_ok:
                # Auto-retry with clean solid perimeter median fill to wipe any residual strokes
                bg_rgb_i, bg_mode_i = erase_text_region_adaptive(
                    pil_rgb,
                    rec["bbox"],
                    variance_threshold=9999.0,
                )
                ghost_ok = _verify_erased_region_ghost_free(pil_rgb, rec["bbox"], bg_rgb_i)
            rec["bg_mode"] = bg_mode_i
            rec["ghost_check_passed"] = bool(ghost_ok)
            rec["needs_human_review"] = not bool(ghost_ok)
            bg_meta_by_idx[rec["label_index"]] = (bg_rgb_i, bg_mode_i)

    # Build exact-pixel 72-dpi PyMuPDF canvas so HarfBuzz shapes Indic/Urdu/Latin natively
    base_buf = io.BytesIO()
    pil_rgb.save(base_buf, format="PNG")
    base_png = base_buf.getvalue()

    font_path = resolve_script_font_path(target_lang)
    archive = None
    font_css_rule = ""
    font_family = "sans-serif"
    if font_path and Path(font_path).is_file():
        fp = Path(font_path)
        archive = pymupdf.Archive(str(fp.parent))
        font_css_rule = f"@font-face {{ font-family: 'LocalScript'; src: url('{fp.name}'); }}"
        font_family = "'LocalScript', sans-serif"

    rtl = is_rtl_language(target_lang)
    dir_attr = ' dir="rtl"' if rtl else ""

    canvas_doc = pymupdf.open()
    try:
        page = canvas_doc.new_page(width=float(w), height=float(h))
        page.insert_image(pymupdf.Rect(0.0, 0.0, float(w), float(h)), stream=base_png)

        translated_count = 0
        for rec in label_records:
            tr_txt = rec["translated"]
            if not tr_txt or tr_txt == rec["source"]:
                continue

            x0, y0, x1, y1 = rec["bbox"]
            pad_x = 3.0
            pad_y = 2.0
            rx0 = max(0.0, x0 - pad_x)
            ry0 = max(0.0, y0 - pad_y)
            rx1 = min(float(w), x1 + pad_x)
            ry1 = min(float(h), y1 + pad_y)
            box_w = max(8.0, rx1 - rx0)
            box_h = max(8.0, ry1 - ry0)

            bg_rgb, _bg_mode = bg_meta_by_idx.get(rec["label_index"], (sample_perimeter_bg_rgb(pil_rgb, (x0, y0, x1, y1)), "flat_fill"))
            ink_hex, contrast_ratio = pick_wcag_compliant_ink(bg_rgb)
            rec["contrast_ratio"] = contrast_ratio
            rect = pymupdf.Rect(rx0, ry0, rx1, ry1)

            # Allow a tiny bit of horizontal breathing room when rendering longer Indic strings
            # while staying strictly inside the canvas and box height.
            start_font = max(7.0, min(box_h * 0.78, 36.0))
            escaped = html_lib.escape(tr_txt)

            placed = False
            fs = start_font
            while fs >= 6.0:
                css = (
                    f"{font_css_rule} "
                    f"* {{ font-family: {font_family}; font-size: {fs:.2f}px; "
                    f"line-height: 1.15; color: {ink_hex}; margin: 0; padding: 0; }}"
                )
                markup = (
                    f"<div{dir_attr} style='width:100%; height:100%; text-align:center; "
                    f"overflow-wrap:break-word;'>{escaped}</div>"
                )
                try:
                    rc_val, _ = page.insert_htmlbox(rect, with_visible_full_stops(markup), css=css, archive=archive)
                except Exception:
                    rc_val = -1.0
                if rc_val >= 0.0:
                    placed = True
                    break
                fs *= 0.82

            if not placed:
                # Final fallback at compact font size with slightly expanded vertical clearance
                fallback_rect = pymupdf.Rect(
                    max(0.0, rx0 - 2.0),
                    max(0.0, ry0 - 2.0),
                    min(float(w), rx1 + 2.0),
                    min(float(h), ry1 + 4.0),
                )
                css = (
                    f"{font_css_rule} "
                    f"* {{ font-family: {font_family}; font-size: 6.5px; "
                    f"line-height: 1.1; color: {ink_hex}; margin: 0; padding: 0; }}"
                )
                markup = f"<div{dir_attr} style='text-align:center;'>{escaped}</div>"
                try:
                    page.insert_htmlbox(fallback_rect, with_visible_full_stops(markup), css=css, archive=archive)
                except Exception as _sup_exc:
                    from services.runtime_incident_store import record_runtime_incident as _rec_inc
                    _rec_inc("exporters.image_text_translator", "line_947", _sup_exc, severity="debug")
            translated_count += 1

        pix = page.get_pixmap(dpi=72, alpha=False)
        out_img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        if out_img.size != (w, h):
            out_img = out_img.resize((w, h), Image.Resampling.LANCZOS)
    finally:
        canvas_doc.close()

    out_buf = io.BytesIO()
    if orig_format in ("JPEG", "JPG"):
        out_img.save(out_buf, format="JPEG", quality=92)
    elif orig_format == "WEBP":
        if orig_alpha is not None and orig_alpha.size == out_img.size:
            out_img = out_img.convert("RGBA")
            out_img.putalpha(orig_alpha)
        out_img.save(out_buf, format="WEBP", quality=92)
    else:
        if orig_alpha is not None and orig_alpha.size == out_img.size:
            out_img = out_img.convert("RGBA")
            out_img.putalpha(orig_alpha)
        out_img.save(out_buf, format="PNG")

    return {
        "bytes": out_buf.getvalue(),
        "changed": translated_count > 0,
        "label_count": len(label_records),
        "translated_count": translated_count,
        "labels": label_records,
        "vlm_escalated_count": vlm_escalated_count,
        "needs_human_review_count": needs_human_review_count,
        "alpha_preserved": bool(orig_alpha is not None and orig_format not in ("JPEG", "JPG")),
    }
