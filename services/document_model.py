"""
services/document_model.py
--------------------------
Canonical structured-page model used to render a translated book into ANY output format
(DOCX, XLSX, PDF, HTML, TXT, MD) while keeping paragraph structure, first-line indents,
alignment, headings, lists and pictures.

Pipeline: bundle pages (`translated_text` + typography fields) -> `build_structured_pages()`
-> `exporters.format_writers.render_structured_document()`.

Also provides `extract_pdf_pages_structured()` to read a PDF into paragraph-aware pages
(used when a saved Book Library PDF is converted to another format).

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import re
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pymupdf

from ocr.paragraph_structure import extract_paragraphs

MARGIN_PRESET_PT: Dict[str, float] = {"narrow": 36.0, "normal": 54.0, "wide": 72.0}
RTL_LANGS = frozenset({"urd", "ara", "pus", "snd", "kas"})

_LIST_MARKER_RE = re.compile(r"^\s*((?:[•●▪◦‣·]|[-–*])|(?:\d{1,3}[.)])|(?:[A-Za-z][.)]))\s+")
_SENTENCE_END_RE = re.compile(r"[.!?।॥۔؟:,;”\"')]\s*$")
_BLANK_OR_LIST_SPLIT_RE = re.compile(
    r"\n\s*\n|\n(?=\s*(?:(?:[•●▪◦‣·]|[-–*])|(?:\d{1,3}[.)])|(?:[A-Za-z][.)]))\s+)"
)
_ALLOWED_IMAGE_EXTS = {"png", "jpg", "jpeg", "gif", "bmp"}


def is_rtl(target_lang: str) -> bool:
    return (target_lang or "").strip().lower() in RTL_LANGS


def split_paragraph_texts(text: str) -> List[str]:
    """Splits page text into paragraphs on blank lines and before list items; inner single newlines are kept."""
    raw = (text or "").replace("\r\n", "\n").strip()
    if not raw:
        return []
    parts = [p.strip("\n") for p in _BLANK_OR_LIST_SPLIT_RE.split(raw)]
    return [p for p in parts if p.strip()]


def _looks_like_heading(text: str, next_text: Optional[str], *, is_first: bool = False) -> bool:
    t = text.strip()
    if "\n" in t or len(t) > 90 or _LIST_MARKER_RE.match(t) or _SENTENCE_END_RE.search(t):
        return False
    if len(t.split()) > 10:
        return False
    if next_text is None:
        return bool(is_first and len(t) >= 3)
    nxt = next_text.strip()
    if len(nxt) >= 2 * max(len(t), 10):
        return True
    if is_first and (_LIST_MARKER_RE.match(nxt) or nxt.endswith(":")):
        return True
    return False


def summarize_layout_typography(layout: Dict[str, Any]) -> Tuple[float, bool]:
    """
    From a routed page layout, returns `(dominant_first_line_indent_em, is_justified)`
    computed over multi-line source paragraphs.
    """
    indents: List[float] = []
    just_cnt = 0
    multi_cnt = 0
    for reg in layout.get("text_regions", []) or []:
        for p in reg.get("paragraphs") or []:
            if int(p.get("line_count", 1)) >= 2:
                multi_cnt += 1
                indents.append(float(p.get("first_line_indent_em", 0.0) or 0.0))
                if p.get("alignment") == "justify":
                    just_cnt += 1
    if not multi_cnt:
        return 0.0, False
    indented = sorted(v for v in indents if v > 0.0)
    indent_em = 0.0
    if indented and len(indented) * 2 >= len(indents):
        indent_em = round(indented[len(indented) // 2], 3)
    return indent_em, (just_cnt * 2 >= multi_cnt)


def extract_pdf_pages_structured(pdf_path: str | Path) -> List[Dict[str, Any]]:
    """
    Reads a PDF into paragraph-aware pages:
    `[{page_number, text (paragraphs separated by blank lines), indent_em, justify, width_pt, height_pt}]`.
    Scanned pages with no native text fall back to plain `get_text`.
    """
    from exporters.layout_math import recursive_xy_cut_order
    from ocr.hybrid_page_router import HybridPageRouter

    pdf_path = str(pdf_path)
    routed_pages: Dict[int, Dict[str, Any]] = {}
    try:
        routed = HybridPageRouter().route_pdf(pdf_path)
        routed_pages = {int(pl["page_number"]): pl for pl in routed.get("pages", [])}
    except Exception:
        routed_pages = {}

    out: List[Dict[str, Any]] = []
    with pymupdf.open(pdf_path) as doc:
        for idx in range(len(doc)):
            pn = idx + 1
            page = doc[idx]
            layout = routed_pages.get(pn) or {}
            regs = layout.get("text_regions") or []
            text = ""
            indent_em, justify = 0.0, False
            if regs:
                ordered = recursive_xy_cut_order(regs)
                para_texts: List[str] = []
                for reg in ordered:
                    plist = reg.get("paragraphs") or []
                    if plist:
                        para_texts.extend(str(p["text"]) for p in plist if str(p.get("text", "")).strip())
                    elif str(reg.get("text", "")).strip():
                        para_texts.extend(s for s in str(reg["text"]).split("\n") if s.strip())
                text = "\n\n".join(para_texts)
                indent_em, justify = summarize_layout_typography(layout)
            if not text.strip():
                text = (page.get_text("text") or "").strip()
            out.append({
                "page_number": pn,
                "text": text,
                "indent_em": indent_em,
                "justify": justify,
                "width_pt": round(float(page.rect.width), 1),
                "height_pt": round(float(page.rect.height), 1),
            })
    return out


def _extract_page_images(
    doc: pymupdf.Document,
    page_index: int,
    *,
    byte_budget: List[int],
) -> List[Dict[str, Any]]:
    page = doc[page_index]
    pw, ph = float(page.rect.width), float(page.rect.height)
    page_area = max(1.0, pw * ph)
    found: List[Dict[str, Any]] = []
    seen_xrefs = set()
    try:
        if hasattr(page, "get_images") and not page.get_images(full=False):
            return []
        infos = page.get_image_info(xrefs=True)
    except Exception:
        infos = []
    for info in infos:
        xref = int(info.get("xref") or 0)
        bb = info.get("bbox")
        if xref <= 0 or not bb or xref in seen_xrefs:
            continue
        w_pt, h_pt = float(bb[2]) - float(bb[0]), float(bb[3]) - float(bb[1])
        if w_pt < 24.0 or h_pt < 24.0 or (w_pt * h_pt) / page_area >= 0.85:
            continue
        try:
            img = doc.extract_image(xref)
        except Exception:
            continue
        if not img:
            continue
        data, ext = img.get("image"), str(img.get("ext", "")).lower()
        if ext not in _ALLOWED_IMAGE_EXTS:
            try:
                pix = pymupdf.Pixmap(doc, xref)
                if pix.n - pix.alpha >= 4:
                    pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
                data, ext = pix.tobytes("png"), "png"
            except Exception:
                continue
        if not data or byte_budget[0] - len(data) < 0:
            continue
        byte_budget[0] -= len(data)
        seen_xrefs.add(xref)
        found.append({
            "data": data,
            "ext": "jpg" if ext == "jpeg" else ext,
            "width_pt": round(w_pt, 1),
            "height_pt": round(h_pt, 1),
            "y_frac": max(0.0, min(1.0, float(bb[1]) / max(ph, 1.0))),
        })
    found.sort(key=lambda im: im["y_frac"])
    return found


def build_structured_pages(
    pages: Sequence[Dict[str, Any]],
    *,
    target_lang: str = "hin",
    source_pdf_path: Optional[str] = None,
    include_images: bool = True,
    max_image_bytes: int = 30_000_000,
) -> List[Dict[str, Any]]:
    """
    Converts bundle pages into structured pages honoring Studio typography:
    `alignment`, `font_size`, `line_spacing`, `paragraph_spacing`, `margin_preset`,
    `first_line_indent_em` (or source `indent_em`), `justify`, header/footer, page numbers.
    """
    rtl = is_rtl(target_lang)
    structured: List[Dict[str, Any]] = []
    doc: Optional[pymupdf.Document] = None
    budget = [int(max_image_bytes)]
    if include_images and source_pdf_path and Path(str(source_pdf_path)).is_file():
        try:
            doc = pymupdf.open(str(source_pdf_path))
        except Exception:
            doc = None

    try:
        for seq, pg in enumerate(sorted(pages, key=lambda p: int(p.get("page_number", 0)))):
            pn = int(pg.get("page_number", seq + 1))
            font_size = float(pg.get("font_size", 11.5) or 11.5)
            line_spacing = float(pg.get("line_spacing", 1.4) or 1.4)
            para_space = float(pg.get("paragraph_spacing", 6) or 0)
            indent_em = pg.get("first_line_indent_em")
            if indent_em is None:
                indent_em = pg.get("indent_em", 0.0)
            indent_pt = max(0.0, float(indent_em or 0.0)) * font_size

            page_align = str(pg.get("alignment") or "left")
            if page_align == "left" and pg.get("justify"):
                page_align = "justify"
            if rtl and page_align == "left":
                page_align = "right"

            texts = split_paragraph_texts(str(pg.get("translated_text") or ""))
            blocks: List[Dict[str, Any]] = []
            for i, ptxt in enumerate(texts):
                nxt = texts[i + 1] if i + 1 < len(texts) else None
                marker = _LIST_MARKER_RE.match(ptxt)
                if marker:
                    blocks.append({
                        "type": "list_item",
                        "text": ptxt,
                        "marker": marker.group(1),
                        "alignment": "right" if rtl else "left",
                        "first_line_indent_pt": 0.0,
                        "space_after_pt": max(2.0, para_space / 2.0),
                        "font_size": font_size,
                        "line_spacing": line_spacing,
                    })
                elif _looks_like_heading(ptxt, nxt, is_first=(i == 0)):
                    blocks.append({
                        "type": "heading",
                        "text": ptxt,
                        "alignment": "right" if rtl else "left",
                        "first_line_indent_pt": 0.0,
                        "space_after_pt": para_space + 2.0,
                        "font_size": round(font_size * 1.25, 1),
                        "line_spacing": line_spacing,
                    })
                else:
                    blocks.append({
                        "type": "paragraph",
                        "text": ptxt,
                        "alignment": page_align,
                        "first_line_indent_pt": round(indent_pt, 2),
                        "space_after_pt": para_space,
                        "font_size": font_size,
                        "line_spacing": line_spacing,
                    })

            if doc is not None and 1 <= pn <= len(doc):
                images = _extract_page_images(doc, pn - 1, byte_budget=budget)
                n_text = len(blocks)
                for k, im in enumerate(images):
                    pos = int(round(im["y_frac"] * n_text)) if n_text else 0
                    pos = max(0, min(n_text, pos)) + k
                    blocks.insert(min(pos, len(blocks)), {
                        "type": "image",
                        "data": im["data"],
                        "ext": im["ext"],
                        "width_pt": im["width_pt"],
                        "height_pt": im["height_pt"],
                    })

            preset = str(pg.get("margin_preset") or "normal")
            structured.append({
                "page_number": pn,
                "width_pt": float(pg.get("width_pt", 595.0) or 595.0),
                "height_pt": float(pg.get("height_pt", 842.0) or 842.0),
                "margin_pt": MARGIN_PRESET_PT.get(preset, 54.0),
                "font_size": font_size,
                "line_spacing": line_spacing,
                "show_header": bool(pg.get("show_header", False)),
                "header_text": str(pg.get("header_text") or ""),
                "show_footer": bool(pg.get("show_footer", False)),
                "footer_text": str(pg.get("footer_text") or ""),
                "show_page_numbers": bool(pg.get("show_page_numbers", True)),
                "original_text": str(pg.get("original_text") or ""),
                "translated_text": str(pg.get("translated_text") or ""),
                "blocks": blocks,
            })
    finally:
        if doc is not None:
            doc.close()
    return structured
