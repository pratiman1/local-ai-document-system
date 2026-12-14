"""
invoiceflow/capture_and_extract.py
----------------------------------
Stage 1 & Stage 2 of Klingua InvoiceFlow AI:
  - SHA-256 tamper-evident hashing on raw captures
  - Pure-NumPy Laplacian blur/readability scoring (0-100)
  - 2D FFT deskew & shadow/glare normalization (reusing `ocr/fft_scan_enhancer.py`)
  - Structured Header + Tax + Line-Item JSON extraction (DO VLM / Offline OCR)
  - Vernacular-to-English ERP line-item normalization (`description_original` + `description_normalized_english`)
  - Interactive bounding-box highlight renderer for the Split-Screen Workbench

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageOps


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data or b"").hexdigest()


def compute_blur_score(pil_img: Image.Image) -> float:
    """
    Pure-NumPy Laplacian variance readability score mapped cleanly to [0.0, 100.0].
    Scores < 35 indicate a blurry/unreadable mobile capture.
    """
    gray = np.asarray(pil_img.convert("L"), dtype=np.float32)
    if gray.shape[0] < 4 or gray.shape[1] < 4:
        return 0.0
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    var = float(np.var(lap))
    # Map variance smoothly to 0-100 (typical sharp document scan >= 150)
    score = min(100.0, (var / 250.0) * 100.0)
    return round(max(0.0, score), 1)


def enhance_camera_capture(image_bytes: bytes) -> Dict[str, Any]:
    """
    Preserves raw SHA-256 hash, scores blur/readability, applies EXIF orientation +
    2D FFT deskew/deshadow (when available) + autocontrast normalization.
    """
    raw_hash = compute_sha256(image_bytes)
    with Image.open(io.BytesIO(image_bytes)) as im:
        oriented = ImageOps.exif_transpose(im).convert("RGB")
        blur = compute_blur_score(oriented)
        enhanced = ImageOps.autocontrast(oriented, cutoff=1)
        fft_applied = False
        try:
            from ocr.fft_scan_enhancer import enhance_scanned_image_fft
            res_fft = enhance_scanned_image_fft(enhanced)
            if isinstance(res_fft, dict) and isinstance(res_fft.get("image"), Image.Image):
                enhanced = res_fft["image"].convert("RGB")
                fft_applied = True
        except Exception:
            fft_applied = False

        out_buf = io.BytesIO()
        enhanced.save(out_buf, format="PNG")
        w, h = enhanced.size

    return {
        "sha256_hash": raw_hash,
        "blur_score": blur,
        "readable": blur >= 35.0,
        "fft_applied": fft_applied,
        "enhanced_bytes": out_buf.getvalue(),
        "width": w,
        "height": h,
    }


def draw_field_bbox_highlight(
    image_bytes: bytes,
    bbox: Optional[Sequence[float]],
    *,
    label: str = "",
) -> bytes:
    """
    Draws a high-visibility amber/blue bounding-box overlay on the invoice image
    for whichever field the user clicks in the Exception Workbench.
    Accepts normalized [0..1] or pixel [x1, y1, x2, y2] coordinates.
    """
    if not image_bytes or not bbox or len(bbox) < 4:
        return image_bytes
    with Image.open(io.BytesIO(image_bytes)) as im:
        base = im.convert("RGBA")
        w, h = base.size
        x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
        if max(x1, y1, x2, y2) <= 1.05:
            x1, x2 = x1 * w, x2 * w
            y1, y2 = y1 * h, y2 * h
        x1, x2 = max(0.0, min(w - 1, x1)), max(0.0, min(w - 1, x2))
        y1, y2 = max(0.0, min(h - 1, y1)), max(0.0, min(h - 1, y2))
        overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        draw.rectangle([x1, y1, x2, y2], fill=(255, 193, 7, 65), outline=(220, 38, 38, 255), width=4)
        if label:
            draw.rectangle([x1, max(0, y1 - 20), min(w, x1 + max(80, len(label) * 7)), y1], fill=(220, 38, 38, 230))
            draw.text((x1 + 4, max(0, y1 - 17)), label[:32], fill=(255, 255, 255, 255))
        merged = Image.alpha_composite(base, overlay).convert("RGB")
        buf = io.BytesIO()
        merged.save(buf, format="PNG")
        return buf.getvalue()


def _has_non_latin_script(text: str) -> bool:
    return any(ord(ch) >= 0x0900 for ch in (text or ""))


def _parse_invoice_from_plain_text(raw_text: str) -> Dict[str, Any]:
    """Deterministic offline regex parser for Indian GST/commercial invoices."""
    txt = raw_text or ""
    inv_no_m = re.search(r"(?:Invoice\s*(?:No|Number|#)|Bill\s*No|चालान\s*सं\.?)[:\s#\-]*([A-Z0-9/\-]{3,30})", txt, re.I)
    date_m = re.search(r"(?:Date|दिनांक)[:\s]*(\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4})", txt, re.I)
    po_m = re.search(r"(?:PO\s*(?:No|Number|#)|Purchase\s*Order)[:\s#\-]*([A-Z0-9/\-]{3,25})", txt, re.I)
    gstins = re.findall(r"\b[0-3][0-9][A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b", txt.upper())
    irn_m = re.search(r"\bIRN[:\s]*([a-f0-9]{64})\b", txt, re.I)
    cgst_m = re.search(r"CGST[^\d]{0,15}([\d,]+\.\d{2}|\d+)", txt, re.I)
    sgst_m = re.search(r"SGST[^\d]{0,15}([\d,]+\.\d{2}|\d+)", txt, re.I)
    igst_m = re.search(r"IGST[^\d]{0,15}([\d,]+\.\d{2}|\d+)", txt, re.I)
    sub_m = re.search(r"(?:Sub\s*Total|Taxable\s*Value|Subtotal)[^\d]{0,15}([\d,]+\.\d{2}|\d+)", txt, re.I)
    grand_m = re.search(r"(?:Grand\s*Total|Total\s*Amount|Net\s*Payable|कुल\s*राशि)[^\d]{0,15}([\d,]+\.\d{2}|\d+)", txt, re.I)
    ifsc_m = re.search(r"\b([A-Z]{4}0[A-Z0-9]{6})\b", txt.upper())

    def _f(m: Optional[re.Match[str]]) -> float:
        return float(m.group(1).replace(",", "")) if m else 0.0

    first_line = next((ln.strip() for ln in txt.splitlines() if ln.strip()), "Unknown Vendor")
    subtotal = _f(sub_m)
    cgst, sgst, igst = _f(cgst_m), _f(sgst_m), _f(igst_m)
    grand = _f(grand_m) or round(subtotal + cgst + sgst + igst, 2)
    return {
        "header": {
            "invoice_number": inv_no_m.group(1).strip() if inv_no_m else "",
            "invoice_date": date_m.group(1).strip() if date_m else "",
            "currency": "INR",
            "vendor_name": first_line[:80],
            "vendor_gstin": gstins[0] if len(gstins) >= 1 else "",
            "buyer_gstin": gstins[1] if len(gstins) >= 2 else "",
            "po_number": po_m.group(1).strip() if po_m else "",
            "irn": irn_m.group(1).strip() if irn_m else "",
            "ifsc": ifsc_m.group(1).strip() if ifsc_m else "",
            "subtotal": subtotal,
            "cgst_amount": cgst,
            "sgst_amount": sgst,
            "igst_amount": igst,
            "grand_total": grand,
        },
        "line_items": [
            {
                "line_number": 1,
                "description_original": first_line[:120],
                "description_normalized_english": first_line[:120],
                "quantity": 1.0,
                "unit_of_measure": "EA",
                "unit_price": subtotal or grand,
                "line_total": subtotal or grand,
                "confidence": 0.85,
            }
        ] if (subtotal or grand) else [],
        "field_confidence": {
            "invoice_number": 0.92 if inv_no_m else 0.50,
            "vendor_gstin": 0.95 if gstins else 0.55,
            "grand_total": 0.93 if grand_m else 0.60,
        },
        "field_bboxes": {},
    }


def extract_structured_invoice(
    image_bytes: bytes,
    *,
    source_lang: str = "auto",
    vlm_fn: Optional[Callable[[bytes], Dict[str, Any]]] = None,
    ocr_text_fn: Optional[Callable[[bytes], str]] = None,
    translate_to_en_fn: Optional[Callable[[List[str]], List[str]]] = None,
) -> Dict[str, Any]:
    """
    Runs structured extraction via VLM (if provided / configured) or Offline OCR regex fallback,
    then normalizes any vernacular Indian-script line-item descriptions into English for ERP posting
    while keeping `description_original` intact for statutory compliance.
    """
    extracted: Dict[str, Any] = {}
    engine_used = "offline_regex"

    if callable(vlm_fn):
        try:
            res = vlm_fn(image_bytes)
            if isinstance(res, dict) and res.get("header"):
                extracted = res
                engine_used = "vlm_structured"
        except Exception:
            extracted = {}

    if not extracted:
        raw_text = ""
        if callable(ocr_text_fn):
            raw_text = str(ocr_text_fn(image_bytes) or "")
        extracted = _parse_invoice_from_plain_text(raw_text)

    # Vernacular-to-English ERP normalization on line items
    lines = list(extracted.get("line_items") or [])
    vernacular_indices: List[int] = []
    vernacular_texts: List[str] = []
    for idx, li in enumerate(lines):
        orig = str(li.get("description_original") or li.get("description") or "").strip()
        li["description_original"] = orig
        norm_en = str(li.get("description_normalized_english") or "").strip()
        if orig and _has_non_latin_script(orig) and (not norm_en or norm_en == orig):
            vernacular_indices.append(idx)
            vernacular_texts.append(orig)
        elif not norm_en:
            li["description_normalized_english"] = orig

    if vernacular_texts and callable(translate_to_en_fn):
        try:
            translated = translate_to_en_fn(vernacular_texts)
            for idx, tr_txt in zip(vernacular_indices, translated):
                if str(tr_txt or "").strip():
                    lines[idx]["description_normalized_english"] = str(tr_txt).strip()
        except Exception:
            pass

    extracted["line_items"] = lines
    extracted["engine_used"] = engine_used
    return extracted
