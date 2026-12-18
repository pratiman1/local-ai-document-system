"""
exporters/indic_pdf_shaping.py
------------------------------
Phase 4B.1 Isolated Indic HarfBuzz Shaping Prototype.

Uses PyMuPDF / MuPDF's built-in HarfBuzz shaper (`pymupdf.Story` / `DocumentWriter`
and `page.insert_htmlbox`) together with MuPDF's bundled OFL Noto Indic/Arabic fonts
and Latin fallback fonts (`Nimbus Sans` / `Charis SIL`).

IMPORTANT:
- This module is an isolated Phase 4B.1 prototype and is intentionally NOT wired
  into production exporters (`pdf_reconstructor.py`, `reportlab_pdf_exporter.py`,
  `PDFExportWorkerThread`, or UI panels).
- Zero external font downloads, zero OS font path dependencies, 100% offline.
- Visual HarfBuzz shaping is verified separately from PDF text extraction
  (MuPDF's Story PDF writer does not attach `/ActualText` for GSUB ligatures).
"""

from __future__ import annotations

import html as html_lib
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import pymupdf

from translation.indictrans2_mapping import normalize_language_code

# Invisible formatting / artifact codepoints safe to strip (never strip ZWJ/ZWNJ!)
_STRIP_ARTIFACTS = (
    "\u200b",  # ZERO WIDTH SPACE
    "\ufeff",  # ZERO WIDTH NO-BREAK SPACE / BOM
    "\x00",    # NULL
)

ZWJ = "\u200d"
ZWNJ = "\u200c"


@dataclass(frozen=True)
class ScriptFontConfig:
    """Verified MuPDF built-in font & layout profile for a language/script."""

    lang_code: str
    script_name: str
    direction: str                  # "ltr" or "rtl"
    css_font_family: str            # CSS font-family stack resolved by MuPDF Story
    expected_mupdf_font: str        # Exact built-in MuPDF font name verified at runtime
    latin_fallback_font: str        # Built-in MuPDF Latin fallback font name
    default_line_height: float = 1.40


# Verified against PyMuPDF 2.1 / MuPDF 1.28.6 built-in font catalog.
# Using CSS generic `sans-serif` lets MuPDF select Nimbus Sans for Latin/digits/URLs
# while automatically selecting the matching bundled Noto Indic / Arabic OpenType
# font with full GSUB/GPOS HarfBuzz shaping for each script run.
_SCRIPT_FONT_CONFIGS: Dict[str, ScriptFontConfig] = {
    "eng": ScriptFontConfig(
        lang_code="eng",
        script_name="Latin",
        direction="ltr",
        css_font_family="sans-serif",
        expected_mupdf_font="Nimbus Sans Regular",
        latin_fallback_font="Nimbus Sans Regular",
        default_line_height=1.35,
    ),
    "hin": ScriptFontConfig(
        lang_code="hin",
        script_name="Devanagari",
        direction="ltr",
        css_font_family="sans-serif",
        expected_mupdf_font="Noto Serif Devanagari Regular",
        latin_fallback_font="Nimbus Sans Regular",
        default_line_height=1.42,
    ),
    "mar": ScriptFontConfig(
        lang_code="mar",
        script_name="Devanagari",
        direction="ltr",
        css_font_family="sans-serif",
        expected_mupdf_font="Noto Serif Devanagari Regular",
        latin_fallback_font="Nimbus Sans Regular",
        default_line_height=1.42,
    ),
    "mal": ScriptFontConfig(
        lang_code="mal",
        script_name="Malayalam",
        direction="ltr",
        css_font_family="sans-serif",
        expected_mupdf_font="Noto Serif Malayalam Regular",
        latin_fallback_font="Nimbus Sans Regular",
        default_line_height=1.45,
    ),
    "tam": ScriptFontConfig(
        lang_code="tam",
        script_name="Tamil",
        direction="ltr",
        css_font_family="sans-serif",
        expected_mupdf_font="Noto Serif Tamil Regular",
        latin_fallback_font="Nimbus Sans Regular",
        default_line_height=1.45,
    ),
    "tel": ScriptFontConfig(
        lang_code="tel",
        script_name="Telugu",
        direction="ltr",
        css_font_family="sans-serif",
        expected_mupdf_font="Noto Serif Telugu Regular",
        latin_fallback_font="Nimbus Sans Regular",
        default_line_height=1.45,
    ),
    "ben": ScriptFontConfig(
        lang_code="ben",
        script_name="Bengali",
        direction="ltr",
        css_font_family="sans-serif",
        expected_mupdf_font="Noto Serif Bengali Regular",
        latin_fallback_font="Nimbus Sans Regular",
        default_line_height=1.42,
    ),
    "asm": ScriptFontConfig(
        lang_code="asm",
        script_name="Bengali",
        direction="ltr",
        css_font_family="sans-serif",
        expected_mupdf_font="Noto Serif Bengali Regular",
        latin_fallback_font="Nimbus Sans Regular",
        default_line_height=1.42,
    ),
    "guj": ScriptFontConfig(
        lang_code="guj",
        script_name="Gujarati",
        direction="ltr",
        css_font_family="sans-serif",
        expected_mupdf_font="Noto Serif Gujarati Regular",
        latin_fallback_font="Nimbus Sans Regular",
        default_line_height=1.42,
    ),
    "pan": ScriptFontConfig(
        lang_code="pan",
        script_name="Gurmukhi",
        direction="ltr",
        css_font_family="sans-serif",
        expected_mupdf_font="Noto Serif Gurmukhi Regular",
        latin_fallback_font="Nimbus Sans Regular",
        default_line_height=1.42,
    ),
    "kan": ScriptFontConfig(
        lang_code="kan",
        script_name="Kannada",
        direction="ltr",
        css_font_family="sans-serif",
        expected_mupdf_font="Noto Serif Kannada Regular",
        latin_fallback_font="Nimbus Sans Regular",
        default_line_height=1.45,
    ),
    "ori": ScriptFontConfig(
        lang_code="ori",
        script_name="Oriya",
        direction="ltr",
        css_font_family="sans-serif",
        expected_mupdf_font="Noto Serif Oriya Regular",
        latin_fallback_font="Nimbus Sans Regular",
        default_line_height=1.45,
    ),
    "urd": ScriptFontConfig(
        lang_code="urd",
        script_name="Arabic",
        direction="rtl",
        css_font_family="sans-serif",
        expected_mupdf_font="Noto Nastaliq Urdu Regular",
        latin_fallback_font="Nimbus Sans Regular",
        default_line_height=1.60,
    ),
}


@dataclass
class BoxRenderTelemetry:
    """Telemetry for a single HarfBuzz-shaped HTML box rendered onto a page."""

    lang_code: str
    direction: str
    api_used: str
    spare_height: float
    scale_used: float
    overflow: bool
    input_char_count: int
    zwj_zwnj_count: int
    fonts_embedded: List[str] = field(default_factory=list)
    rendered_glyph_count: int = 0
    warnings: List[str] = field(default_factory=list)


@dataclass
class ShapedRenderTelemetry:
    """Aggregate telemetry for a shaped multi-page document render."""

    lang_code: str
    direction: str
    api_used: str
    pymupdf_version: str
    mupdf_version: str
    page_count: int
    box_count: int
    overflow_boxes: int
    min_scale: float
    fonts_embedded: List[str]
    unique_font_xrefs: int
    total_page_font_refs: int
    font_reused: bool
    input_char_count: int
    zwj_zwnj_preserved: int
    elapsed_seconds: float
    output_bytes: int
    output_path: str = ""
    warnings: List[str] = field(default_factory=list)


def get_runtime_capabilities() -> Dict[str, Any]:
    """Reports installed PyMuPDF / MuPDF shaping API availability."""
    ver = getattr(pymupdf, "version", ("unknown", "unknown", None))
    return {
        "pymupdf_version": str(ver[0]) if len(ver) > 0 else "unknown",
        "mupdf_version": str(ver[1]) if len(ver) > 1 else "unknown",
        "has_story": hasattr(pymupdf, "Story"),
        "has_document_writer": hasattr(pymupdf, "DocumentWriter"),
        "has_insert_htmlbox": hasattr(pymupdf.Page, "insert_htmlbox"),
        "supported_scripts": sorted(_SCRIPT_FONT_CONFIGS.keys()),
    }


def get_script_font_config(lang_code: str = "hin") -> ScriptFontConfig:
    """Resolves a language code/alias to its verified MuPDF built-in font profile."""
    norm = normalize_language_code(lang_code) or "eng"
    return _SCRIPT_FONT_CONFIGS.get(norm, _SCRIPT_FONT_CONFIGS["eng"])


def normalize_indic_text(text: str) -> str:
    """
    Safely normalizes Unicode text to NFC while strictly preserving ZWJ (U+200D)
    and ZWNJ (U+200C) required for Indic conjuncts, chillus, and half-forms.
    Strips zero-width space, BOM, and NULL artifacts.
    """
    if not text:
        return ""
    cleaned = text
    for ch in _STRIP_ARTIFACTS:
        if ch in cleaned:
            cleaned = cleaned.replace(ch, "")
    # Normalize line endings
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    # NFC preserves U+200C (ZWNJ) and U+200D (ZWJ) verbatim while canonically
    # ordering combining marks (nukta, virama, matras).
    return unicodedata.normalize("NFC", cleaned)


def escape_html_text(text: str, *, preserve_newlines: bool = True) -> str:
    """Escapes HTML/XML special characters (&, <, >, \", ') after NFC normalization."""
    normalized = normalize_indic_text(text)
    escaped = html_lib.escape(normalized, quote=True)
    if preserve_newlines:
        escaped = escaped.replace("\n", "<br/>")
    return escaped


def build_shaped_css(
    config: ScriptFontConfig,
    *,
    font_size: float = 11.0,
    line_height: Optional[float] = None,
    color: str = "#1e293b",
    align: str = "left",
    bold: bool = False,
) -> str:
    """Constructs CSS using MuPDF's built-in font stacks for HarfBuzz shaping."""
    lh = line_height if line_height is not None else config.default_line_height
    safe_align = align if align in ("left", "right", "center", "justify") else "left"
    weight = "bold" if bold else "normal"
    return (
        f"body {{\n"
        f"  font-family: {config.css_font_family};\n"
        f"  font-size: {font_size:.2f}pt;\n"
        f"  line-height: {lh:.2f};\n"
        f"  color: {color};\n"
        f"  text-align: {safe_align};\n"
        f"  font-weight: {weight};\n"
        f"  margin: 0;\n"
        f"  padding: 0;\n"
        f"}}\n"
        f"p {{ margin: 0 0 6pt 0; }}\n"
    )


def build_shaped_html(
    text: str,
    config: ScriptFontConfig,
    *,
    paragraphs: bool = True,
) -> str:
    """Builds clean, escaped HTML with language and direction attributes."""
    normalized = normalize_indic_text(text)
    dir_attr = f' dir="{config.direction}"'
    lang_attr = f' lang="{config.lang_code}"'
    if paragraphs:
        parts = [p for p in normalized.split("\n\n") if p.strip()]
        if not parts:
            return f"<div{lang_attr}{dir_attr}></div>"
        inner = "".join(
            f"<p>{escape_html_text(p, preserve_newlines=True)}</p>"
            for p in parts
        )
    else:
        inner = escape_html_text(normalized, preserve_newlines=True)
    return f"<div{lang_attr}{dir_attr}>{inner}</div>"


def render_shaped_box(
    page: pymupdf.Page,
    rect: Union[pymupdf.Rect, Tuple[float, float, float, float]],
    text: str,
    *,
    lang_code: str = "hin",
    font_size: float = 11.0,
    line_height: Optional[float] = None,
    bold: bool = False,
    align: str = "left",
    color: str = "#1e293b",
    scale_low: float = 0.65,
    paragraphs: bool = True,
) -> BoxRenderTelemetry:
    """
    Renders a single normalized/escaped multilingual text block onto a PyMuPDF page
    using `page.insert_htmlbox` (MuPDF HarfBuzz + built-in Noto fonts).
    """
    config = get_script_font_config(lang_code)
    normalized = normalize_indic_text(text)
    zw_count = normalized.count(ZWJ) + normalized.count(ZWNJ)
    target_rect = pymupdf.Rect(rect)

    if not normalized.strip():
        return BoxRenderTelemetry(
            lang_code=config.lang_code,
            direction=config.direction,
            api_used="page.insert_htmlbox",
            spare_height=target_rect.height,
            scale_used=1.0,
            overflow=False,
            input_char_count=0,
            zwj_zwnj_count=0,
            fonts_embedded=[],
            rendered_glyph_count=0,
        )

    css = build_shaped_css(
        config,
        font_size=font_size,
        line_height=line_height,
        color=color,
        align=align,
        bold=bold,
    )
    html = build_shaped_html(normalized, config, paragraphs=paragraphs)

    spare_h, scale = page.insert_htmlbox(
        target_rect,
        html,
        css=css,
        scale_low=scale_low,
    )

    overflow = spare_h < 0
    warnings: List[str] = []
    if overflow:
        warnings.append(
            f"Text overflowed box {tuple(round(v, 1) for v in target_rect)} "
            f"(spare_height={spare_h:.1f}, scale={scale:.2f})."
        )

    fonts = sorted({f[3] for f in page.get_fonts() if len(f) > 3 and f[3]})
    raw = page.get_text("rawdict", clip=target_rect)
    glyph_count = sum(
        len(s.get("chars", []))
        for b in raw.get("blocks", [])
        if b.get("type") == 0
        for ln in b.get("lines", [])
        for s in ln.get("spans", [])
    )

    return BoxRenderTelemetry(
        lang_code=config.lang_code,
        direction=config.direction,
        api_used="page.insert_htmlbox",
        spare_height=round(float(spare_h), 2),
        scale_used=round(float(scale), 3),
        overflow=overflow,
        input_char_count=len(normalized),
        zwj_zwnj_count=zw_count,
        fonts_embedded=fonts,
        rendered_glyph_count=glyph_count,
        warnings=warnings,
    )


def render_shaped_document(
    pages: Sequence[Union[str, Dict[str, Any]]],
    output_pdf_path: Union[str, Path],
    *,
    default_lang: str = "hin",
    page_width: float = 595.0,
    page_height: float = 842.0,
    margin: float = 48.0,
    font_size: float = 11.0,
    line_height: Optional[float] = None,
    use_story_writer: bool = True,
) -> ShapedRenderTelemetry:
    """
    Renders a multi-page synthetic PDF using MuPDF's HarfBuzz shaping engine.

    Each item in `pages` may be either:
    - a plain `str` (rendered with `default_lang`), or
    - a `dict` with keys `text` (str), optional `lang` (str), `font_size` (float),
      `bold` (bool), `align` (str), `width` (float), `height` (float).

    When `use_story_writer=True` (default), uses `pymupdf.Story` + `pymupdf.DocumentWriter`
    to stream pages directly to disk while reusing embedded font xrefs across pages.
    When `use_story_writer=False`, uses `page.insert_htmlbox` + `save(garbage=4, deflate=True)`.
    """
    t0 = time.perf_counter()
    out_path = Path(output_pdf_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.pdf")

    default_cfg = get_script_font_config(default_lang)
    caps = get_runtime_capabilities()

    total_chars = 0
    total_zw = 0
    box_count = 0
    overflow_boxes = 0
    min_scale = 1.0
    warnings: List[str] = []

    if use_story_writer:
        api_used = "pymupdf.Story+DocumentWriter"
        writer = pymupdf.DocumentWriter(str(tmp_path))
        try:
            for idx, entry in enumerate(pages, start=1):
                if isinstance(entry, str):
                    raw_text = entry
                    p_lang = default_lang
                    p_fs = font_size
                    p_bold = False
                    p_align = "left"
                    pw, ph = page_width, page_height
                else:
                    raw_text = str(entry.get("text", ""))
                    p_lang = str(entry.get("lang", default_lang))
                    p_fs = float(entry.get("font_size", font_size))
                    p_bold = bool(entry.get("bold", False))
                    p_align = str(entry.get("align", "left"))
                    pw = float(entry.get("width", page_width))
                    ph = float(entry.get("height", page_height))

                cfg = get_script_font_config(p_lang)
                normalized = normalize_indic_text(raw_text)
                total_chars += len(normalized)
                total_zw += normalized.count(ZWJ) + normalized.count(ZWNJ)

                mediabox = pymupdf.Rect(0, 0, pw, ph)
                where = pymupdf.Rect(margin, margin, pw - margin, ph - margin)
                dev = writer.begin_page(mediabox)
                if normalized.strip():
                    css = build_shaped_css(
                        cfg,
                        font_size=p_fs,
                        line_height=line_height,
                        align=p_align,
                        bold=p_bold,
                    )
                    html = build_shaped_html(normalized, cfg, paragraphs=True)
                    story = pymupdf.Story(html=html, user_css=css)
                    more, _filled = story.place(where)
                    story.draw(dev)
                    box_count += 1
                    if more:
                        overflow_boxes += 1
                        warnings.append(f"Page {idx} overflowed content rect.")
                writer.end_page()
            writer.close()
        except Exception:
            try:
                writer.close()
            except Exception as _sup_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                _rec_inc("exporters.indic_pdf_shaping", "line_497", _sup_exc, severity="debug")
            if tmp_path.exists():
                tmp_path.unlink()
            raise
    else:
        api_used = "page.insert_htmlbox"
        doc = pymupdf.open()
        try:
            for idx, entry in enumerate(pages, start=1):
                if isinstance(entry, str):
                    raw_text = entry
                    p_lang = default_lang
                    p_fs = font_size
                    p_bold = False
                    p_align = "left"
                    pw, ph = page_width, page_height
                else:
                    raw_text = str(entry.get("text", ""))
                    p_lang = str(entry.get("lang", default_lang))
                    p_fs = float(entry.get("font_size", font_size))
                    p_bold = bool(entry.get("bold", False))
                    p_align = str(entry.get("align", "left"))
                    pw = float(entry.get("width", page_width))
                    ph = float(entry.get("height", page_height))

                page = doc.new_page(width=pw, height=ph)
                where = pymupdf.Rect(margin, margin, pw - margin, ph - margin)
                bt = render_shaped_box(
                    page,
                    where,
                    raw_text,
                    lang_code=p_lang,
                    font_size=p_fs,
                    line_height=line_height,
                    bold=p_bold,
                    align=p_align,
                )
                total_chars += bt.input_char_count
                total_zw += bt.zwj_zwnj_count
                if bt.input_char_count > 0:
                    box_count += 1
                if bt.overflow:
                    overflow_boxes += 1
                    warnings.extend(bt.warnings)
                min_scale = min(min_scale, bt.scale_used)

            doc.save(str(tmp_path), garbage=4, deflate=True)
            doc.close()
        except Exception:
            doc.close()
            if tmp_path.exists():
                tmp_path.unlink()
            raise

    tmp_path.replace(out_path)
    elapsed = time.perf_counter() - t0

    # Inspect output PDF font resource reuse & page count
    unique_xrefs = set()
    font_names = set()
    total_refs = 0
    verify_doc = pymupdf.open(str(out_path))
    try:
        out_pages = len(verify_doc)
        for pg in verify_doc:
            for f in pg.get_fonts():
                unique_xrefs.add(f[0])
                if len(f) > 3 and f[3]:
                    font_names.add(f[3])
                total_refs += 1
    finally:
        verify_doc.close()

    font_reused = (out_pages > 1 and total_refs > 0 and len(unique_xrefs) < total_refs)

    return ShapedRenderTelemetry(
        lang_code=default_cfg.lang_code,
        direction=default_cfg.direction,
        api_used=api_used,
        pymupdf_version=caps["pymupdf_version"],
        mupdf_version=caps["mupdf_version"],
        page_count=out_pages,
        box_count=box_count,
        overflow_boxes=overflow_boxes,
        min_scale=round(min_scale, 3),
        fonts_embedded=sorted(font_names),
        unique_font_xrefs=len(unique_xrefs),
        total_page_font_refs=total_refs,
        font_reused=font_reused,
        input_char_count=total_chars,
        zwj_zwnj_preserved=total_zw,
        elapsed_seconds=round(elapsed, 4),
        output_bytes=out_path.stat().st_size,
        output_path=str(out_path),
        warnings=warnings,
    )


def inspect_rendered_page(
    pdf_path: Union[str, Path],
    page_index: int = 0,
    *,
    dpi: int = 144,
) -> Dict[str, Any]:
    """
    Inspects a rendered PDF page for both visual rendering evidence (pixmap dark pixels,
    embedded fonts, glyph positions/counts) and separately reports raw text extraction.
    """
    doc = pymupdf.open(str(pdf_path))
    try:
        page = doc[page_index]
        fonts = sorted({f[3] for f in page.get_fonts() if len(f) > 3 and f[3]})
        raw = page.get_text("rawdict")
        glyphs: List[Dict[str, Any]] = []
        for b in raw.get("blocks", []):
            if b.get("type") != 0:
                continue
            for ln in b.get("lines", []):
                for s in ln.get("spans", []):
                    s_font = s.get("font", "")
                    for c in s.get("chars", []):
                        glyphs.append({
                            "char": c["c"],
                            "codepoint": f"U+{ord(c['c']):04X}",
                            "x": round(float(c["origin"][0]), 2),
                            "y": round(float(c["origin"][1]), 2),
                            "bbox": [round(float(v), 2) for v in c["bbox"]],
                            "font": s_font,
                        })

        pix = page.get_pixmap(dpi=dpi, alpha=False)
        samples = pix.samples
        dark_pixels = 0
        for i in range(0, len(samples), 3):
            if samples[i] < 245 or samples[i + 1] < 245 or samples[i + 2] < 245:
                dark_pixels += 1

        extracted_text = page.get_text("text")
        has_tofu_chars = any(
            bad in extracted_text for bad in ("\ufffd", "\u25a1", "\x00")
        )

        return {
            "page_index": page_index,
            "width": round(float(page.rect.width), 2),
            "height": round(float(page.rect.height), 2),
            "fonts": fonts,
            "glyph_count": len(glyphs),
            "glyphs": glyphs,
            "pixmap_width": pix.width,
            "pixmap_height": pix.height,
            "dark_pixels": dark_pixels,
            "is_non_blank": dark_pixels > 0,
            "has_tofu_chars": has_tofu_chars,
            "extracted_text": extracted_text,
        }
    finally:
        doc.close()
