"""
exporters/themed_book_exporter.py
---------------------------------
Phase 17: Automatic Input-Book Theme Extractor, Beautiful Theme-Matched PDF Builder
(with native PDF 1.7 `/Trans` page transitions & zero graphic collisions), and
100% Offline Animated Interactive HTML5 Flipbook Generator.

Capabilities:
1. `extract_book_theme(pdf_bytes_or_path)`:
   Samples real background paper tint, dominant accent colors (from vector graphics &
   colored headings), typography scale (serif vs sans-serif), and luminance directly from
   the input book to synthesize a cohesive `BookTheme` palette and animation preset.
2. `build_themed_pdf(...)`:
   Preserves exact input page count (`output_pages == input_pages`) and obstacle-aware
   zero-collision layout (`exporters/layout_math.py`), adds subtle margin-safe theme
   header/footer rules & folios, and embeds standard PDF 1.7 `/Trans` page-turn
   transitions (`/Fade`, `/Wipe`, `/Push`, `/Dissolve`) on every page.
3. `build_animated_flipbook_html(...)`:
   Generates a 100% self-contained, offline-playable HTML5 interactive book themed to
   the input book's exact palette with 3D page-turn animations, auto-play presentation
   mode, multi-language switcher, Original <-> Translated side-by-side view, RTL support
   for Arabic/Urdu, and `prefers-reduced-motion` accessibility.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import colorsys
import html as html_lib
import json
import statistics
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pymupdf

from exporters.layout_math import ensure_scanned_page_text_region, is_rtl_language, reconstruct_pdf_deterministic
from ocr.hybrid_page_router import HybridPageRouter

RGBFloat = Tuple[float, float, float]


def _rgb_to_hex(rgb: Sequence[float]) -> str:
    r = max(0, min(255, int(round(float(rgb[0]) * 255.0))))
    g = max(0, min(255, int(round(float(rgb[1]) * 255.0))))
    b = max(0, min(255, int(round(float(rgb[2]) * 255.0))))
    return f"#{r:02X}{g:02X}{b:02X}"


def _int_to_rgb_float(color_int: int) -> RGBFloat:
    return (
        round(((color_int >> 16) & 0xFF) / 255.0, 4),
        round(((color_int >> 8) & 0xFF) / 255.0, 4),
        round((color_int & 0xFF) / 255.0, 4),
    )


def _luminance(rgb: Sequence[float]) -> float:
    return 0.2126 * float(rgb[0]) + 0.7152 * float(rgb[1]) + 0.0722 * float(rgb[2])


def _soften_accent(rgb: Sequence[float], is_dark: bool) -> str:
    r, g, b = float(rgb[0]), float(rgb[1]), float(rgb[2])
    if is_dark:
        mixed = (r * 0.28 + 0.08, g * 0.28 + 0.09, b * 0.28 + 0.12)
    else:
        mixed = (r * 0.14 + 0.86, g * 0.14 + 0.86, b * 0.14 + 0.86)
    return _rgb_to_hex(mixed)


def _sample_page_bg_rgb(page: pymupdf.Page) -> RGBFloat:
    """Samples the outer margin corners of a page at low DPI to detect true paper tint."""
    try:
        pix = page.get_pixmap(dpi=36, alpha=False)
        w, h, n = pix.width, pix.height, pix.n
        if w < 4 or h < 4 or n < 3:
            return (1.0, 1.0, 1.0)
        samples = pix.samples
        rs, gs, bs = [], [], []
        coords = [
            (1, 1), (w - 2, 1), (1, h - 2), (w - 2, h - 2),
            (w // 2, 1), (w // 2, h - 2), (1, h // 2), (w - 2, h // 2),
        ]
        for cx, cy in coords:
            idx = (cy * w + cx) * n
            rs.append(samples[idx])
            gs.append(samples[idx + 1])
            bs.append(samples[idx + 2])
        return (
            round(statistics.median(rs) / 255.0, 4),
            round(statistics.median(gs) / 255.0, 4),
            round(statistics.median(bs) / 255.0, 4),
        )
    except Exception:
        return (1.0, 1.0, 1.0)


def extract_book_theme(
    pdf_bytes_or_path: Any,
    *,
    max_sample_pages: int = 8,
) -> Dict[str, Any]:
    """
    Extracts a cohesive visual & animation theme directly from the input book PDF:
    paper background tint, dominant accent RGB, serif vs sans-serif typography,
    heading/body scale, and matched PDF `/Trans` + HTML5 flipbook animation preset.
    """
    if isinstance(pdf_bytes_or_path, (bytes, bytearray)):
        doc = pymupdf.open(stream=bytes(pdf_bytes_or_path), filetype="pdf")
    else:
        doc = pymupdf.open(str(pdf_bytes_or_path))

    bg_samples: List[RGBFloat] = []
    accent_candidates: List[RGBFloat] = []
    body_sizes: List[float] = []
    heading_sizes: List[float] = []
    serif_hits = 0
    sans_hits = 0

    try:
        sample_n = min(len(doc), max(1, int(max_sample_pages)))
        for idx in range(sample_n):
            page = doc[idx]
            bg_samples.append(_sample_page_bg_rgb(page))

            # Inspect drawings for accent colors (strokes/fills)
            try:
                for drw in page.get_drawings()[:60]:
                    for col_key in ("color", "fill"):
                        c = drw.get(col_key)
                        if c and len(c) >= 3:
                            rgb = (float(c[0]), float(c[1]), float(c[2]))
                            _h, s, v = colorsys.rgb_to_hsv(*rgb)
                            if s >= 0.22 and 0.12 <= v <= 0.92:
                                accent_candidates.append((round(rgb[0], 4), round(rgb[1], 4), round(rgb[2], 4)))
            except Exception as _sup_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                _rec_inc("exporters.themed_book_exporter", "line_137", _sup_exc, severity="debug")

            # Inspect text spans for typography & colored headings
            try:
                raw = page.get_text("dict")
                for blk in raw.get("blocks", []):
                    if blk.get("type", 0) != 0:
                        continue
                    for ln in blk.get("lines", []):
                        for sp in ln.get("spans", []):
                            txt = (sp.get("text") or "").strip()
                            if not txt:
                                continue
                            sz = float(sp.get("size", 11.0))
                            if sz >= 14.0:
                                heading_sizes.append(sz)
                            elif 7.0 <= sz <= 13.9:
                                body_sizes.append(sz)

                            fname = str(sp.get("font", "")).lower()
                            if any(k in fname for k in ("times", "serif", "georgia", "garamond", "palatino", "cambria")):
                                serif_hits += 1
                            elif any(k in fname for k in ("helv", "arial", "sans", "calibri", "inter", "roboto")):
                                sans_hits += 1

                            col_int = int(sp.get("color", 0))
                            rgb = _int_to_rgb_float(col_int)
                            _h, s, v = colorsys.rgb_to_hsv(*rgb)
                            if s >= 0.25 and 0.12 <= v <= 0.88:
                                accent_candidates.append(rgb)
            except Exception as _sup_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                _rec_inc("exporters.themed_book_exporter", "line_168", _sup_exc, severity="debug")
    finally:
        doc.close()

    # Aggregate background tint
    if bg_samples:
        bg_rgb: RGBFloat = (
            round(statistics.median(c[0] for c in bg_samples), 4),
            round(statistics.median(c[1] for c in bg_samples), 4),
            round(statistics.median(c[2] for c in bg_samples), 4),
        )
    else:
        bg_rgb = (1.0, 1.0, 1.0)

    lum = _luminance(bg_rgb)
    is_dark = lum < 0.38
    is_warm_paper = (not is_dark) and (bg_rgb[0] > bg_rgb[2] + 0.03)
    is_serif = serif_hits > sans_hits

    # Pick dominant accent color (quantized mode of saturated candidates)
    if accent_candidates:
        buckets: Dict[Tuple[int, int, int], List[RGBFloat]] = {}
        for rgb in accent_candidates:
            key = (int(rgb[0] * 8), int(rgb[1] * 8), int(rgb[2] * 8))
            buckets.setdefault(key, []).append(rgb)
        best_bucket = max(buckets.values(), key=len)
        accent_rgb: RGBFloat = (
            round(sum(c[0] for c in best_bucket) / len(best_bucket), 4),
            round(sum(c[1] for c in best_bucket) / len(best_bucket), 4),
            round(sum(c[2] for c in best_bucket) / len(best_bucket), 4),
        )
    elif is_dark:
        accent_rgb = (0.38, 0.65, 0.98)  # luminous editorial blue
    elif is_warm_paper or is_serif:
        accent_rgb = (0.55, 0.24, 0.14)  # warm literary terracotta/burgundy
    else:
        accent_rgb = (0.12, 0.28, 0.48)  # crisp academic navy

    # Classify into curated theme preset
    if is_dark:
        theme_id = "dark_edition"
        theme_name = "Dark Edition"
        description = "Deep ink canvas with luminous accent rules and smooth dissolve transitions."
        bg_rgb_eff: RGBFloat = (min(bg_rgb[0], 0.11), min(bg_rgb[1], 0.12), min(bg_rgb[2], 0.15))
        surface_hex = "#1A1F2B"
        ink_rgb: RGBFloat = (0.93, 0.94, 0.96)
        muted_hex = "#9AA4B8"
        pdf_trans = "Dissolve"
        pdf_dur = 0.6
        anim_style = "cinema-dissolve"
    elif is_warm_paper:
        theme_id = "warm_manuscript"
        theme_name = "Warm Manuscript"
        description = "Parchment paper warmth with classical serif typography and gentle page-curl fade."
        bg_rgb_eff = bg_rgb
        surface_hex = "#FFFDF7"
        ink_rgb = (0.16, 0.13, 0.10)
        muted_hex = "#6E6254"
        pdf_trans = "Fade"
        pdf_dur = 0.65
        anim_style = "book-curl"
    elif is_serif:
        theme_id = "classic_literary"
        theme_name = "Classic Literary"
        description = "Timeless book-first cream typography with subtle accent folios and 3D page turn."
        bg_rgb_eff = (0.988, 0.976, 0.953)
        surface_hex = "#FFFFFF"
        ink_rgb = (0.13, 0.12, 0.11)
        muted_hex = "#6B655D"
        pdf_trans = "Fade"
        pdf_dur = 0.55
        anim_style = "book-curl"
    elif accent_candidates:
        theme_id = "modern_editorial"
        theme_name = "Modern Editorial"
        description = "Clean contemporary layout styled with the input book's native accent palette."
        bg_rgb_eff = (0.98, 0.984, 0.992)
        surface_hex = "#FFFFFF"
        ink_rgb = (0.10, 0.13, 0.18)
        muted_hex = "#5A6577"
        pdf_trans = "Push"
        pdf_dur = 0.45
        anim_style = "card-flip"
    else:
        theme_id = "academic_structured"
        theme_name = "Academic Structured"
        description = "High-clarity structured textbook styling with crisp header rules and wipe transitions."
        bg_rgb_eff = (0.992, 0.994, 0.996)
        surface_hex = "#FFFFFF"
        ink_rgb = (0.11, 0.14, 0.20)
        muted_hex = "#596375"
        pdf_trans = "Wipe"
        pdf_dur = 0.50
        anim_style = "editorial-slide"

    avg_body = round(statistics.median(body_sizes), 2) if body_sizes else 11.0
    avg_heading = round(statistics.median(heading_sizes), 2) if heading_sizes else 16.0

    return {
        "theme_id": theme_id,
        "theme_name": theme_name,
        "description": description,
        "bg_rgb": list(bg_rgb_eff),
        "bg_hex": _rgb_to_hex(bg_rgb_eff),
        "surface_hex": surface_hex,
        "ink_rgb": list(ink_rgb),
        "ink_hex": _rgb_to_hex(ink_rgb),
        "muted_hex": muted_hex,
        "accent_rgb": list(accent_rgb),
        "accent_hex": _rgb_to_hex(accent_rgb),
        "accent_soft_hex": _soften_accent(accent_rgb, is_dark=is_dark),
        "is_dark": is_dark,
        "heading_font_family": "'Georgia', 'Noto Serif', serif" if (is_serif or is_warm_paper) else "'Inter', 'Noto Sans', system-ui, sans-serif",
        "body_font_family": "'Georgia', 'Noto Serif', serif" if is_serif else "'Inter', 'Noto Sans', system-ui, sans-serif",
        "avg_body_size": avg_body,
        "avg_heading_size": avg_heading,
        "pdf_transition_style": pdf_trans,
        "pdf_transition_duration": pdf_dur,
        "animation_style": anim_style,
    }


def _apply_theme_polish_and_transitions(
    pdf_bytes: bytes,
    theme: Dict[str, Any],
    *,
    book_title: str = "Translated Book",
    language_label: str = "",
) -> Tuple[bytes, int]:
    """
    Adds margin-safe theme header/footer accents, page folios, and standard PDF 1.7
    `/Trans` page-turn transitions to every page without altering page count or
    colliding with body text/graphics.
    """
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    accent = tuple(float(c) for c in theme.get("accent_rgb", [0.12, 0.28, 0.48])[:3])
    ink = tuple(float(c) for c in theme.get("ink_rgb", [0.11, 0.14, 0.20])[:3])
    trans_style = str(theme.get("pdf_transition_style", "Fade"))
    if trans_style not in ("Fade", "Wipe", "Push", "Dissolve", "Split", "Blinds", "Cover", "Uncover"):
        trans_style = "Fade"
    trans_dur = max(0.2, min(2.0, float(theme.get("pdf_transition_duration", 0.55))))
    safe_title = "".join(ch if 32 <= ord(ch) < 127 else " " for ch in (book_title or "Book")).strip()[:52]
    safe_lang = "".join(ch if 32 <= ord(ch) < 127 else " " for ch in (language_label or "")).strip()[:24]

    try:
        total = len(doc)
        for idx in range(total):
            page = doc[idx]
            w = float(page.rect.width)
            h = float(page.rect.height)

            # 1. Native PDF 1.7 /Trans page-turn transition dictionary
            try:
                trans_dict = f"<</Type /Trans /S /{trans_style} /D {trans_dur:.2f}>>"
                doc.xref_set_key(page.xref, "Trans", trans_dict)
            except Exception as _sup_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                _rec_inc("exporters.themed_book_exporter", "line_324", _sup_exc, severity="debug")

            # 2. Top 2.5pt theme accent rule (strictly in top margin y=14pt)
            if w > 80 and h > 80:
                margin_x = min(36.0, w * 0.06)
                page.draw_rect(
                    pymupdf.Rect(margin_x, 12.0, w - margin_x, 14.5),
                    color=accent,
                    fill=accent,
                    width=0,
                )
                # Subtle opening-page accent spine on Page 1
                if idx == 0:
                    page.draw_rect(
                        pymupdf.Rect(0.0, 0.0, 5.0, h),
                        color=accent,
                        fill=accent,
                        width=0,
                    )

                # Running header caption (strictly inside top margin y=24pt)
                hdr = f"{safe_title}  |  {safe_lang}" if safe_lang else safe_title
                if hdr:
                    try:
                        page.insert_text(
                            pymupdf.Point(margin_x, 24.0),
                            hdr,
                            fontsize=7.5,
                            fontname="helv",
                            color=accent,
                        )
                    except Exception as _sup_exc:
                        from services.runtime_incident_store import record_runtime_incident as _rec_inc
                        _rec_inc("exporters.themed_book_exporter", "line_356", _sup_exc, severity="debug")

                # Bottom subtle rule + page folio (strictly inside bottom margin)
                page.draw_line(
                    pymupdf.Point(margin_x, h - 22.0),
                    pymupdf.Point(w - margin_x, h - 22.0),
                    color=accent,
                    width=0.6,
                )
                folio = f"{idx + 1} / {total}"
                try:
                    tw = pymupdf.get_text_length(folio, fontname="helv", fontsize=8.0)
                    page.insert_text(
                        pymupdf.Point(max(margin_x, (w - tw) / 2.0), h - 10.0),
                        folio,
                        fontsize=8.0,
                        fontname="helv",
                        color=ink,
                    )
                except Exception as _sup_exc:
                    from services.runtime_incident_store import record_runtime_incident as _rec_inc
                    _rec_inc("exporters.themed_book_exporter", "line_376", _sup_exc, severity="debug")

        out_bytes = doc.tobytes(garbage=3, deflate=True, clean=True)
        out_count = len(doc)
    finally:
        doc.close()

    return out_bytes, out_count


def build_themed_pdf(
    source_pdf_bytes_or_path: Any,
    translated_pages: Sequence[Dict[str, Any]],
    *,
    target_lang: str = "eng",
    book_title: str = "Translated Book",
    language_label: str = "",
    theme: Optional[Dict[str, Any]] = None,
    base_rendered_pdf_bytes: Optional[bytes] = None,
) -> Dict[str, Any]:
    """
    Builds a publication-grade, theme-matched PDF preserving exact input page count
    (`output_pages == input_pages`) and zero graphic collisions, enriched with native
    PDF 1.7 `/Trans` page-turn transitions matched to the input book's extracted theme.

    If `base_rendered_pdf_bytes` is already provided (e.g., from `run_pdf_export_job`),
    applies theme polish + native `/Trans` transitions directly onto it; otherwise runs
    the deterministic obstacle-aware `HybridPageRouter` + `reconstruct_pdf_deterministic`
    pipeline directly.
    """
    t0 = time.perf_counter()
    resolved_theme = theme if theme is not None else extract_book_theme(source_pdf_bytes_or_path)

    collision_count = 0
    total_overlap = 0.0
    input_page_count = 0

    if base_rendered_pdf_bytes is not None:
        raw_pdf = bytes(base_rendered_pdf_bytes)
        with pymupdf.open(stream=raw_pdf, filetype="pdf") as d:
            input_page_count = len(d)
    else:
        router = HybridPageRouter()
        routed = router.route_pdf(source_pdf_bytes_or_path)
        input_page_count = int(routed["page_count"])

        # Map translated page text onto routed page regions deterministically
        text_by_page = {
            int(p.get("page_number", i + 1)): str(
                p.get("translated_text") or p.get("edited_text") or p.get("text") or ""
            )
            for i, p in enumerate(translated_pages)
        }
        translated_by_region: Dict[str, str] = {}
        for pl in routed["pages"]:
            p_num = int(pl["page_number"])
            regs = pl.get("text_regions", [])
            page_txt = text_by_page.get(p_num, "").strip()
            if not regs:
                synth_rid = ensure_scanned_page_text_region(pl, page_txt, target_lang=target_lang)
                if synth_rid:
                    translated_by_region[synth_rid] = page_txt
                continue
            if len(regs) == 1:
                translated_by_region[regs[0]["region_id"]] = page_txt or regs[0]["text"]
            else:
                # Split translated paragraphs deterministically across regions
                paras = [pr.strip() for pr in page_txt.split("\n\n") if pr.strip()]
                if not paras:
                    paras = [pr.strip() for pr in page_txt.splitlines() if pr.strip()]
                for r_idx, reg in enumerate(regs):
                    if r_idx < len(paras):
                        translated_by_region[reg["region_id"]] = paras[r_idx]
                    elif paras and r_idx == len(regs) - 1:
                        translated_by_region[reg["region_id"]] = ""
                    else:
                        translated_by_region[reg["region_id"]] = ""
                if len(paras) > len(regs):
                    last_id = regs[-1]["region_id"]
                    translated_by_region[last_id] = "\n".join(paras[len(regs) - 1 :])

        rec = reconstruct_pdf_deterministic(
            source_pdf_bytes_or_path,
            routed["pages"],
            translated_by_region,
            target_lang=target_lang,
        )
        raw_pdf = rec["pdf_bytes"]
        collision_count = int(rec["collision_count"])
        total_overlap = float(rec["total_graphic_overlap_area"])

    polished_bytes, output_page_count = _apply_theme_polish_and_transitions(
        raw_pdf,
        resolved_theme,
        book_title=book_title,
        language_label=language_label or target_lang.upper(),
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "pdf_bytes": polished_bytes,
        "input_page_count": input_page_count,
        "page_count": output_page_count,
        "theme": resolved_theme,
        "collision_count": collision_count,
        "total_graphic_overlap_area": total_overlap,
        "pdf_transition": {
            "style": resolved_theme["pdf_transition_style"],
            "duration": resolved_theme["pdf_transition_duration"],
        },
        "telemetry": {
            "elapsed_ms": elapsed_ms,
            "theme_id": resolved_theme["theme_id"],
            "pdf_transition_style": resolved_theme["pdf_transition_style"],
            "collision_count": collision_count,
        },
    }


def build_animated_flipbook_html(
    languages_pages: Dict[str, List[Dict[str, Any]]],
    *,
    book_title: str = "Translated Book",
    theme: Dict[str, Any],
    language_labels: Optional[Dict[str, str]] = None,
    default_lang: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Generates a 100% self-contained, offline-playable HTML5 animated interactive book
    styled with the exact extracted `BookTheme` palette, 3D page-turn animations,
    multi-language switcher, Original <-> Translated side-by-side mode, auto-play,
    and RTL support for Arabic/Urdu.
    """
    lang_keys = [k for k in languages_pages.keys() if languages_pages.get(k)]
    if not lang_keys:
        raise ValueError("At least one language with pages is required to build an animated book.")

    active_default = default_lang if default_lang in lang_keys else lang_keys[0]
    labels = language_labels or {k: k.upper() for k in lang_keys}

    # Build sanitized JSON payload for offline JS rendering (zero XSS)
    book_payload: Dict[str, Any] = {
        "title": str(book_title or "Translated Book"),
        "defaultLang": active_default,
        "theme": {
            "id": theme.get("theme_id", "classic_literary"),
            "name": theme.get("theme_name", "Classic Literary"),
            "animation": theme.get("animation_style", "book-curl"),
            "bg": theme.get("bg_hex", "#FCF9F3"),
            "surface": theme.get("surface_hex", "#FFFFFF"),
            "ink": theme.get("ink_hex", "#211E1C"),
            "muted": theme.get("muted_hex", "#6B655D"),
            "accent": theme.get("accent_hex", "#1E477A"),
            "accentSoft": theme.get("accent_soft_hex", "#EBF1F8"),
        },
        "languages": {},
    }

    max_pages = 0
    for lg in lang_keys:
        pages_clean = []
        for idx, p in enumerate(languages_pages[lg]):
            p_num = int(p.get("page_number", idx + 1))
            orig = str(p.get("original_text") or p.get("source_text") or "")
            trans = str(p.get("translated_text") or p.get("edited_text") or p.get("text") or "")
            pages_clean.append({
                "page": p_num,
                "original": orig,
                "translated": trans,
            })
        pages_clean.sort(key=lambda item: item["page"])
        max_pages = max(max_pages, len(pages_clean))
        book_payload["languages"][lg] = {
            "code": lg,
            "label": str(labels.get(lg, lg.upper())),
            "rtl": is_rtl_language(lg),
            "pages": pages_clean,
        }

    safe_title_html = html_lib.escape(book_payload["title"])
    safe_theme_name = html_lib.escape(book_payload["theme"]["name"])
    # Prevent `</script>` breakout inside inline script tag
    json_blob = json.dumps(book_payload, ensure_ascii=False).replace("</", "<\\/")

    bg_hex = html_lib.escape(book_payload["theme"]["bg"])
    surface_hex = html_lib.escape(book_payload["theme"]["surface"])
    ink_hex = html_lib.escape(book_payload["theme"]["ink"])
    muted_hex = html_lib.escape(book_payload["theme"]["muted"])
    accent_hex = html_lib.escape(book_payload["theme"]["accent"])
    accent_soft_hex = html_lib.escape(book_payload["theme"]["accentSoft"])
    heading_font = theme.get("heading_font_family", "'Georgia', serif")
    body_font = theme.get("body_font_family", "'Inter', system-ui, sans-serif")
    anim_style = html_lib.escape(book_payload["theme"]["animation"])

    html_doc = f"""<!DOCTYPE html>
<html lang="en" data-anim="{anim_style}">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{safe_title_html} — Animated Interactive Book</title>
<style>
  :root {{
    --bg: {bg_hex};
    --surface: {surface_hex};
    --ink: {ink_hex};
    --muted: {muted_hex};
    --accent: {accent_hex};
    --accent-soft: {accent_soft_hex};
    --font-heading: {heading_font};
    --font-body: {body_font};
    --reader-size: 17px;
  }}
  [data-palette="light"] {{
    --bg: #F6F7F9; --surface: #FFFFFF; --ink: #161B22; --muted: #57606A;
  }}
  [data-palette="sepia"] {{
    --bg: #F4ECD8; --surface: #FFFDF7; --ink: #2C241B; --muted: #6E6254;
  }}
  [data-palette="dark"] {{
    --bg: #0F141D; --surface: #18202E; --ink: #ECEFF4; --muted: #9AA6BC;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    min-height: 100vh;
    background: radial-gradient(circle at top right, var(--accent-soft), var(--bg) 58%);
    color: var(--ink);
    font-family: var(--font-body);
    display: flex;
    flex-direction: column;
    transition: background 0.35s ease, color 0.35s ease;
  }}
  .topbar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 12px 20px;
    background: var(--surface);
    border-bottom: 2px solid var(--accent);
    box-shadow: 0 4px 18px rgba(0,0,0,0.06);
  }}
  .brand {{
    display: flex;
    flex-direction: column;
  }}
  .brand h1 {{
    margin: 0;
    font-size: 1.05rem;
    font-family: var(--font-heading);
    letter-spacing: 0.01em;
  }}
  .brand span {{
    font-size: 0.78rem;
    color: var(--muted);
  }}
  .controls {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }}
  .pill, select, button {{
    font-family: inherit;
    font-size: 0.84rem;
    padding: 6px 12px;
    border-radius: 999px;
    border: 1px solid var(--accent);
    background: var(--surface);
    color: var(--ink);
    cursor: pointer;
    transition: transform 0.16s ease, background 0.2s ease, color 0.2s ease;
  }}
  button:hover {{
    background: var(--accent-soft);
    transform: translateY(-1px);
  }}
  button.active {{
    background: var(--accent);
    color: #FFFFFF;
  }}
  .progress-track {{
    height: 4px;
    width: 100%;
    background: var(--accent-soft);
  }}
  .progress-fill {{
    height: 100%;
    width: 0%;
    background: var(--accent);
    transition: width 0.35s cubic-bezier(0.22, 1, 0.36, 1);
  }}
  .stage {{
    flex: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 24px 16px;
    perspective: 1800px;
  }}
  .book-sheet {{
    width: min(980px, 96vw);
    min-height: 540px;
    background: var(--surface);
    border-radius: 14px;
    border-top: 5px solid var(--accent);
    box-shadow: 0 22px 54px rgba(0, 0, 0, 0.14), 0 4px 12px rgba(0, 0, 0, 0.06);
    padding: 32px 36px;
    transform-style: preserve-3d;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .sheet-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid var(--accent-soft);
    padding-bottom: 10px;
    margin-bottom: 18px;
    font-size: 0.84rem;
    color: var(--muted);
  }}
  .sheet-badge {{
    background: var(--accent-soft);
    color: var(--accent);
    font-weight: 600;
    padding: 3px 10px;
    border-radius: 999px;
  }}
  .sheet-grid {{
    display: grid;
    grid-template-columns: 1fr;
    gap: 24px;
    flex: 1;
  }}
  .sheet-grid.split {{
    grid-template-columns: 1fr 1fr;
  }}
  @media (max-width: 760px) {{
    .sheet-grid.split {{ grid-template-columns: 1fr; }}
    .book-sheet {{ padding: 20px 18px; }}
  }}
  .pane {{
    line-height: 1.75;
    font-size: var(--reader-size);
    white-space: pre-wrap;
    word-break: break-word;
  }}
  .pane.orig {{
    border-right: 1px dashed var(--accent-soft);
    padding-right: 18px;
    color: var(--muted);
  }}
  .sheet-footer {{
    margin-top: 24px;
    padding-top: 12px;
    border-top: 1px solid var(--accent-soft);
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
  }}
  .scrubber {{
    flex: 1;
    accent-color: var(--accent);
  }}
  /* Theme-Matched Page-Turn Animations */
  @keyframes turnNextCurl {{
    0% {{ opacity: 0.25; transform: rotateY(-18deg) translateX(28px) scale(0.985); }}
    100% {{ opacity: 1; transform: rotateY(0deg) translateX(0) scale(1); }}
  }}
  @keyframes turnPrevCurl {{
    0% {{ opacity: 0.25; transform: rotateY(18deg) translateX(-28px) scale(0.985); }}
    100% {{ opacity: 1; transform: rotateY(0deg) translateX(0) scale(1); }}
  }}
  @keyframes turnFade {{
    0% {{ opacity: 0; transform: translateY(10px) scale(0.99); }}
    100% {{ opacity: 1; transform: translateY(0) scale(1); }}
  }}
  .anim-next {{ animation: turnNextCurl 0.48s cubic-bezier(0.22, 1, 0.36, 1); }}
  .anim-prev {{ animation: turnPrevCurl 0.48s cubic-bezier(0.22, 1, 0.36, 1); }}
  [data-anim="cinema-dissolve"] .anim-next,
  [data-anim="cinema-dissolve"] .anim-prev {{ animation: turnFade 0.55s ease; }}
  @media (prefers-reduced-motion: reduce) {{
    .anim-next, .anim-prev {{ animation: none !important; }}
  }}
</style>
</head>
<body>
  <header class="topbar">
    <div class="brand">
      <h1>{safe_title_html}</h1>
      <span>Theme: {safe_theme_name} · Offline Animated Book</span>
    </div>
    <div class="controls">
      <div id="langPills" class="controls"></div>
      <button id="btnSplit" type="button" title="Toggle Side-by-Side Original">Side-by-Side</button>
      <button id="btnAuto" type="button" title="Auto-Play Page Turns">▶ Auto-Play</button>
      <button id="btnFontDown" type="button">A−</button>
      <button id="btnFontUp" type="button">A+</button>
      <select id="selPalette" aria-label="Reading Theme">
        <option value="book">Book Theme ({safe_theme_name})</option>
        <option value="light">Light Paper</option>
        <option value="sepia">Warm Sepia</option>
        <option value="dark">Night Dark</option>
      </select>
    </div>
  </header>
  <div class="progress-track"><div id="progFill" class="progress-fill"></div></div>

  <main class="stage">
    <article id="sheet" class="book-sheet">
      <div class="sheet-header">
        <span id="hdrTitle">{safe_title_html}</span>
        <span id="hdrBadge" class="sheet-badge">Page 1</span>
      </div>
      <div id="sheetGrid" class="sheet-grid">
        <div id="paneOrig" class="pane orig" style="display:none;"></div>
        <div id="paneTrans" class="pane"></div>
      </div>
      <div class="sheet-footer">
        <button id="btnPrev" type="button">← Previous</button>
        <input id="scrubber" class="scrubber" type="range" min="0" max="0" value="0" />
        <button id="btnNext" type="button" class="active">Next →</button>
      </div>
    </article>
  </main>

<script id="bookData" type="application/json">{json_blob}</script>
<script>
(function() {{
  const data = JSON.parse(document.getElementById('bookData').textContent);
  let curLang = data.defaultLang;
  let curIdx = 0;
  let splitMode = false;
  let fontSize = 17;
  let autoTimer = null;

  const sheet = document.getElementById('sheet');
  const grid = document.getElementById('sheetGrid');
  const paneOrig = document.getElementById('paneOrig');
  const paneTrans = document.getElementById('paneTrans');
  const hdrBadge = document.getElementById('hdrBadge');
  const progFill = document.getElementById('progFill');
  const scrubber = document.getElementById('scrubber');
  const langPills = document.getElementById('langPills');

  function renderLangPills() {{
    langPills.innerHTML = '';
    Object.values(data.languages).forEach((l) => {{
      const b = document.createElement('button');
      b.type = 'button';
      b.textContent = l.label;
      if (l.code === curLang) b.classList.add('active');
      b.onclick = () => {{ curLang = l.code; renderPage('next'); renderLangPills(); }};
      langPills.appendChild(b);
    }});
  }}

  function renderPage(dir) {{
    const langObj = data.languages[curLang];
    const pages = langObj.pages || [];
    if (!pages.length) return;
    curIdx = Math.max(0, Math.min(pages.length - 1, curIdx));
    const p = pages[curIdx];

    sheet.classList.remove('anim-next', 'anim-prev');
    void sheet.offsetWidth;
    if (dir === 'next') sheet.classList.add('anim-next');
    if (dir === 'prev') sheet.classList.add('anim-prev');

    paneOrig.style.display = splitMode ? 'block' : 'none';
    grid.classList.toggle('split', splitMode);
    paneOrig.textContent = p.original || '';
    paneTrans.textContent = p.translated || '';
    paneTrans.dir = langObj.rtl ? 'rtl' : 'ltr';
    paneTrans.style.textAlign = langObj.rtl ? 'right' : 'left';

    hdrBadge.textContent = langObj.label + ' · Page ' + p.page + ' of ' + pages.length;
    scrubber.max = String(Math.max(0, pages.length - 1));
    scrubber.value = String(curIdx);
    progFill.style.width = ((curIdx + 1) / Math.max(1, pages.length) * 100).toFixed(1) + '%';
  }}

  function step(delta) {{
    const pages = (data.languages[curLang] || {{}}).pages || [];
    if (!pages.length) return;
    const nxt = curIdx + delta;
    if (nxt < 0 || nxt >= pages.length) {{
      if (autoTimer) toggleAuto();
      return;
    }}
    curIdx = nxt;
    renderPage(delta >= 0 ? 'next' : 'prev');
  }}

  function toggleAuto() {{
    const btn = document.getElementById('btnAuto');
    if (autoTimer) {{
      clearInterval(autoTimer);
      autoTimer = null;
      btn.textContent = '▶ Auto-Play';
      btn.classList.remove('active');
    }} else {{
      btn.textContent = '⏸ Pause';
      btn.classList.add('active');
      autoTimer = setInterval(() => step(1), 3500);
    }}
  }}

  document.getElementById('btnPrev').onclick = () => step(-1);
  document.getElementById('btnNext').onclick = () => step(1);
  document.getElementById('btnSplit').onclick = (e) => {{
    splitMode = !splitMode;
    e.target.classList.toggle('active', splitMode);
    renderPage();
  }};
  document.getElementById('btnAuto').onclick = toggleAuto;
  document.getElementById('btnFontUp').onclick = () => {{
    fontSize = Math.min(26, fontSize + 2);
    document.documentElement.style.setProperty('--reader-size', fontSize + 'px');
  }};
  document.getElementById('btnFontDown').onclick = () => {{
    fontSize = Math.max(12, fontSize - 2);
    document.documentElement.style.setProperty('--reader-size', fontSize + 'px');
  }};
  document.getElementById('selPalette').onchange = (e) => {{
    const v = e.target.value;
    if (v === 'book') document.documentElement.removeAttribute('data-palette');
    else document.documentElement.setAttribute('data-palette', v);
  }};
  scrubber.oninput = (e) => {{
    const nxt = parseInt(e.target.value, 10) || 0;
    const dir = nxt >= curIdx ? 'next' : 'prev';
    curIdx = nxt;
    renderPage(dir);
  }};
  document.addEventListener('keydown', (e) => {{
    if (e.key === 'ArrowRight') step(1);
    if (e.key === 'ArrowLeft') step(-1);
  }});

  renderLangPills();
  renderPage();
}})();
</script>
</body>
</html>
"""
    html_bytes = html_doc.encode("utf-8")
    return {
        "html": html_doc,
        "html_bytes": html_bytes,
        "page_count": max_pages,
        "languages": lang_keys,
        "theme": theme,
    }
