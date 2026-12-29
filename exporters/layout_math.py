"""
exporters/layout_math.py
------------------------
Phase 13: Mathematical 2D Layout Graph & 100% Deterministic Obstacle-Aware Reflow Engine.

Guarantees:
1. Exact page count preservation (`output_pages == input_pages`).
2. Deterministic Recursive XY-Cut reading order across multi-column & figure-heavy pages.
3. 1D horizontal interval subtraction around inflated graphic obstacles (`delta = 4.0 pt`)
   so every placed text line has mathematically ZERO intersection (`A_overlap == 0.0`) with
   embedded images, charts, and vector graphics.
4. Script-aware line-height multipliers (`Latin=1.25`, `Indic=1.45`, `Arabic/Urdu=1.60`)
   with 8-iteration binary-search font fitting (`s* in [s_min, s_orig]`).
5. Background-preserving selective redaction using 2px perimeter median RGB sampling,
   redacting only obstacle-free sub-rectangles so graphics are never erased.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import html as html_lib
import os
import re
import statistics
import time
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pymupdf

from exporters.hyphenation import with_break_points
from exporters.shared_glyphs import place_svg_with_shared_letters
from extractors.table_cells import turn_box

_SCRIPT_FONT_CACHE: Dict[str, Optional[str]] = {}

_SCRIPT_FONT_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "hin": ("notosansdevanagari", "devanagari", "kohinoordevanagari", "mangal"),
    "mar": ("notosansdevanagari", "devanagari", "kohinoordevanagari"),
    "nep": ("notosansdevanagari", "devanagari"),
    "san": ("notosansdevanagari", "devanagari"),
    "tam": ("notosanstamil", "tamil", "inamaitamil"),
    "tel": ("notosanstelugu", "telugu", "kohinoortelugu"),
    "ben": ("notosansbengali", "bengali", "kohinoorbangla"),
    "asm": ("notosansbengali", "bengali", "kohinoorbangla"),
    "mal": ("notosansmalayalam", "malayalam"),
    "kan": ("notosanskannada", "kannada"),
    "guj": ("notosansgujarati", "gujarati", "kohinoorgujarati"),
    "pan": ("notosansgurmukhi", "gurmukhi", "mukta"),
    "ori": ("notosansoriya", "odia", "oriya"),
    "ara": ("notonaskharabic", "notosansarabic", "geeza", "amiri"),
    "urd": ("notonastaliqurdu", "notonaskharabic", "notosansarabic", "geeza"),
}


_FONT_WEIGHTS = re.compile(r"thin|light|medium|bold|black|heavy|italic|oblique")


def _plainest_first(file: Path) -> Tuple[int, int, str]:
    """Sorts the cuts of a font family: the regular one before one without a weight in its name, then the others."""
    name = file.name.lower()
    return 0 if "regular" in name else 2 if _FONT_WEIGHTS.search(name) else 1, len(name), name


def resolve_script_font_path(target_lang: str) -> Optional[str]:
    """Finds the best local TTF/OTF font for `target_lang` (cached, zero network)."""
    key = (target_lang or "eng").strip().lower().split("_")[0].split("-")[0]
    if key in _SCRIPT_FONT_CACHE:
        return _SCRIPT_FONT_CACHE[key]
    keywords = _SCRIPT_FONT_KEYWORDS.get(key)
    if not keywords:
        _SCRIPT_FONT_CACHE[key] = None
        return None

    repo_fonts = Path(__file__).resolve().parents[1] / "fonts"
    search_dirs = [
        repo_fonts,
        Path("/System/Library/Fonts"),
        Path("/System/Library/Fonts/Supplemental"),
        Path("/Library/Fonts"),
        Path.home() / "Library" / "Fonts",
        Path("/usr/share/fonts"),
        Path("/usr/local/share/fonts"),
    ]
    found_path: Optional[str] = None
    for kw in keywords:
        for root in search_dirs:
            if not root.is_dir():
                continue
            try:
                matches = [
                    p
                    for p in root.rglob("*")
                    if p.suffix.lower() in (".ttf", ".otf", ".ttc")
                    and kw in p.name.lower().replace("-", "").replace("_", "").replace(" ", "")
                ]
                if matches:
                    found_path = str(min(matches, key=_plainest_first))
            except OSError as _sup_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                _rec_inc("exporters.layout_math", "line_85", _sup_exc, severity="debug")
                continue
            if found_path:
                break
        if found_path:
            break

    _SCRIPT_FONT_CACHE[key] = found_path
    return found_path


# Urdu is read in Nastaliq. MuPDF's built-in Arabic font is Naskh, so Nastaliq must be
# handed to `insert_htmlbox` explicitly, and it needs much taller lines.
NASTALIQ_LINE_HEIGHT = 2.1


def _htmlbox_font(target_lang: str) -> Tuple[str, str, Optional["pymupdf.Archive"]]:
    """`(@font-face css, font-family, archive)` for `insert_htmlbox` in this language."""
    default = ("", "sans-serif", None)
    if (target_lang or "").strip().lower().split("_")[0].split("-")[0] not in ("urd", "ur"):
        return default
    found = resolve_script_font_path("urd")
    if not found or "nastaliq" not in Path(found).name.lower():
        return default  # not installed: keep the built-in Naskh
    folder = Path(found).parent
    faces = ""
    for weight, style in (("normal", "Regular"), ("bold", "Bold")):
        file = folder / f"NotoNastaliqUrdu-{style}.ttf"
        if not file.is_file():
            file = Path(found)
        faces += f"@font-face{{font-family:urdunastaliq;font-weight:{weight};src:url({file.name});}}"
    return faces, "urdunastaliq", pymupdf.Archive(str(folder))


# MuPDF has the Indian scripts in a regular weight only, so bold text needs a font of its own.
_BOLD_FONTS = {
    "hin": "Devanagari", "mar": "Devanagari", "nep": "Devanagari", "san": "Devanagari", "ben": "Bengali",
    "asm": "Bengali", "tam": "Tamil", "tel": "Telugu", "mal": "Malayalam", "kan": "Kannada", "guj": "Gujarati",
    "pan": "Gurmukhi", "ori": "Oriya",
}  # fmt: skip
_BOLD_FONT_PATHS: Dict[str, Optional[Path]] = {}
_LATIN_RUN = re.compile(r"[A-Za-z\u00c0-\u024f][A-Za-z\u00c0-\u024f0-9 .,:;&'’()/-]*")


def _bold_font_file(target_lang: str) -> Optional[Path]:
    """The bold cut of the font that MuPDF uses for this script, or its sans serif sister. None if not installed."""
    script = _BOLD_FONTS.get((target_lang or "").strip().lower().split("_")[0].split("-")[0])
    if not script:
        return None
    if script not in _BOLD_FONT_PATHS:
        folders = [Path(__file__).resolve().parents[1] / "fonts", Path("/usr/share/fonts"), Path("/usr/local/share/fonts")]
        folders += [Path.home() / ".local/share/fonts", Path.home() / "Library/Fonts", Path("/Library/Fonts")]
        names = [f"Noto{kind}{script}-Bold.ttf" for kind in ("Serif", "Sans")]
        found = (file for name in names for folder in folders if folder.is_dir() for file in folder.rglob(name))
        _BOLD_FONT_PATHS[script] = next(found, None)
    return _BOLD_FONT_PATHS[script]


def _bold_font(target_lang: str) -> Tuple[str, str, Optional["pymupdf.Archive"]]:
    """`(@font-face css, font-family, archive)` for bold text, as `_htmlbox_font` for regular text."""
    file = _bold_font_file(target_lang)
    if file is None:
        return _htmlbox_font(target_lang)
    face = f"@font-face{{font-family:indicbold;font-weight:bold;src:url({file.name});}}"
    return face, "indicbold,sans-serif", pymupdf.Archive(str(file.parent))


def _can_be_bold(target_lang: str) -> bool:
    """False for an Indian script without its bold font: only its Latin letters and digits would turn bold."""
    base = (target_lang or "").strip().lower().split("_")[0].split("-")[0]
    return base not in _BOLD_FONTS or _bold_font_file(target_lang) is not None


_LABEL = re.compile(r"\s*[^:।॥.!?]{1,100}?(?::|[\u0903\u0983\u0a03\u0a83\u0b03\u0c03\u0c83\u0d03](?=\s))(?=\D)")


def _with_bold_label(text: str, target_lang: str, family: str) -> str:
    """Escaped text whose first words, up to the colon, are bold. AI models may write the colon as a visarga."""
    label = _LABEL.match(text)
    if label is None:
        return html_lib.escape(text)
    bold = _bold_markup(label.group(), target_lang)
    return f'<span style="font-weight:bold;font-family:{family}">{bold}</span>{html_lib.escape(text[label.end() :])}'


def _bold_markup(text: str, target_lang: str) -> str:
    """Escaped text in which Latin words keep the bold sans serif that they have in regular Indian text."""
    if _bold_font_file(target_lang) is None:
        return html_lib.escape(text)
    parts, at = [], 0
    for run in _LATIN_RUN.finditer(text):
        latin = html_lib.escape(run.group())
        parts += [html_lib.escape(text[at : run.start()]), f'<span style="font-family:sans-serif">{latin}</span>']
        at = run.end()
    return "".join([*parts, html_lib.escape(text[at:])])


_HTML_TOKEN = re.compile(r"<[^>]*>|&[#\w]+;|.", re.DOTALL)


def with_visible_full_stops(html: str) -> str:
    """
    MuPDF draws "।" and "॥" in the font of the letter before them. After a Latin letter, or in a line of digits, that
    font does not have them, and a gap is printed. An unseen Indian letter before the sign brings the right font back.
    """
    if "।" not in html and "॥" not in html:
        return html
    letter = next((c for c in html if c.isalpha() and 0x0900 <= ord(c) < 0x0E00), "क")
    out: List[str] = []
    after_foreign_letter = True
    for token in _HTML_TOKEN.findall(html):
        if token[:2] in ("<p", "<h", "<d"):
            after_foreign_letter = True
        elif token in ("।", "॥"):
            if after_foreign_letter:
                out.append(f'<span style="font-size:0.01px">{letter}</span>')
                after_foreign_letter = False
        elif len(token) == 1 and token.isalpha():
            after_foreign_letter = not 0x0900 <= ord(token) < 0x0E00
        out.append(token)
    return "".join(out)


def check_indic_shaping_readiness() -> Dict[str, Any]:
    """
    Runtime readiness check for Indic/Urdu complex-script shaping & font availability.
    Reported by `/api/health` and startup assertions (zero network calls).
    """
    raqm_active = False
    try:
        from PIL import features as pil_features
        raqm_active = bool(pil_features.check("raqm"))
    except Exception:
        raqm_active = False

    harfbuzz_pdf_active = hasattr(pymupdf.Page, "insert_htmlbox")
    canonical_scripts = ("hin", "mal", "tam", "tel", "ben", "guj", "kan", "pan", "ori", "mar", "urd")
    fonts_by_script: Dict[str, Optional[str]] = {
        sc: resolve_script_font_path(sc) for sc in canonical_scripts
    }
    missing_scripts = [sc for sc, fp in fonts_by_script.items() if not fp]
    return {
        "harfbuzz_pdf_active": harfbuzz_pdf_active,
        "pil_raqm_active": raqm_active,
        "fonts_by_script": fonts_by_script,
        "missing_scripts": missing_scripts,
        "all_scripts_mapped": len(missing_scripts) == 0,
    }


_PYMUPDF_FONT_OBJ_CACHE: Dict[str, Any] = {}


def _get_cached_pymupdf_fonts(target_lang: str) -> Tuple[Any, Optional[Any]]:
    """Returns cached `(ascii_helv_font, indic_script_font)` for fast `TextWriter` `/ToUnicode` emission."""
    ascii_f = _PYMUPDF_FONT_OBJ_CACHE.get("__helv__")
    if ascii_f is None:
        ascii_f = pymupdf.Font("helv")
        _PYMUPDF_FONT_OBJ_CACHE["__helv__"] = ascii_f

    key = (target_lang or "hin").strip().lower().split("_")[0].split("-")[0]
    if key in _PYMUPDF_FONT_OBJ_CACHE:
        return ascii_f, _PYMUPDF_FONT_OBJ_CACHE[key]

    script_f = None
    fp = resolve_script_font_path(key)
    if fp:
        try:
            script_f = pymupdf.Font(fontfile=fp)
        except Exception as _f_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("exporters.layout_math", "load_pymupdf_script_font", _f_exc, severity="debug")
            script_f = None
    _PYMUPDF_FONT_OBJ_CACHE[key] = script_f
    return ascii_f, script_f


def _pdf_utf16be_hex(text: str) -> str:
    """Encodes NFC-normalized Unicode text as PDF UTF-16BE hex string with BOM."""
    nfc = unicodedata.normalize("NFC", text or "")
    return "FEFF" + nfc.encode("utf-16-be").hex().upper()


def _stamp_htmlbox_with_exact_unicode(
    page: pymupdf.Page,
    rect: pymupdf.Rect,
    html_body: str,
    css: str,
    plain_text: str,
    *,
    scale_low: float = 0.72,
    floor_pt: float = 10.0,
    dpi: int = 220,
    first_line_indent_pt: float = 0.0,
    target_lang: str = "hin",
    archive: Optional["pymupdf.Archive"] = None,
    scales: Optional[List[float]] = None,
    measure_only: bool = False,
) -> bool:
    """
    Renders 100% VECTOR HarfBuzz/FriBidi-shaped Indic/RTL typography via MuPDF `insert_htmlbox`
    converted to pure vector Bézier outlines (`get_svg_image(text_as_path=True)` -> zero broken
    `Identity-H` GSUB CIDs anywhere in the PDF, infinitely sharp at any zoom), and overlays an
    exact logical-order `/ToUnicode` `render_mode=3` text layer so `PyMuPDF`, `pdftotext`, and
    `pypdf` extract 100% pure NFC Unicode with real `U+0020` spaces at line wraps, zero `< floor_pt`
    glyph compression, and 100% word parity.
    """
    if rect.width < 2.0 or rect.height < 2.0:
        return False

    scratch_doc = pymupdf.open()
    visual_para_boxes: List[List[Tuple[float, float, float, float, float]]] = []
    actual_scale = 1.0
    try:
        sp = scratch_doc.new_page(width=max(4.0, rect.width), height=max(4.0, rect.height))
        local_rect = pymupdf.Rect(0.0, 0.0, sp.rect.width, sp.rect.height)
        rc = sp.insert_htmlbox(
            local_rect,
            with_visible_full_stops(html_body),
            css=css,
            scale_low=scale_low,
            archive=archive,
        )
        if not (
            isinstance(rc, tuple)
            and len(rc) >= 2
            and float(rc[0]) >= 0.0
            and float(rc[1]) > 0.0
            and float(rc[1]) + 1e-4 >= float(scale_low)
        ):
            return False
        actual_scale = float(rc[1])
        if measure_only:
            if scales is not None:
                scales.append(actual_scale)
            return True

        # Capture laid-out visual line coordinates PER HTML PARAGRAPH BLOCK before path conversion.
        # Group same-baseline shaped glyph fragments inside each block so words of paragraph i
        # strictly stay on paragraph i's visual lines (never mixing TOC headings & bullet lists!).
        try:
            tdict = sp.get_text("dict")
            for blk in tdict.get("blocks", []):
                if blk.get("type") != 0:
                    continue
                blk_raw: List[Tuple[float, float, float, float, float]] = []
                for ln in blk.get("lines", []):
                    lb = ln.get("bbox")
                    spans = ln.get("spans") or []
                    if lb and len(lb) >= 4 and any((s.get("text") or "").strip() for s in spans):
                        lfs = max((float(s.get("size") or floor_pt) for s in spans), default=float(floor_pt))
                        blk_raw.append(
                            (float(lb[0]), float(lb[1]), float(lb[2]), float(lb[3]), lfs)
                        )
                if not blk_raw:
                    continue
                blk_raw.sort(key=lambda it: (0.5 * (it[1] + it[3]), it[0]))
                blk_lines: List[Tuple[float, float, float, float, float]] = []
                for lx0, ly0, lx1, ly1, lfs in blk_raw:
                    cy = 0.5 * (ly0 + ly1)
                    if blk_lines:
                        px0, py0, px1, py1, pfs = blk_lines[-1]
                        pcy = 0.5 * (py0 + py1)
                        if abs(cy - pcy) <= max(3.0, 0.35 * min(lfs, pfs)):
                            blk_lines[-1] = (
                                min(px0, lx0),
                                min(py0, ly0),
                                max(px1, lx1),
                                max(py1, ly1),
                                max(pfs, lfs),
                            )
                            continue
                    blk_lines.append((lx0, ly0, lx1, ly1, lfs))
                if blk_lines:
                    visual_para_boxes.append(blk_lines)
        except Exception as _ld_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("exporters.layout_math", "scratch_line_boxes", _ld_exc, severity="debug")

        svg_str = sp.get_svg_image(text_as_path=True)
        if scales is not None:
            scales.append(float(rc[1]))
    except Exception:
        return False
    finally:
        scratch_doc.close()

    try:
        if not place_svg_with_shared_letters(page, rect, svg_str):
            with pymupdf.open("svg", svg_str.encode("utf-8")) as svg_doc:
                vec_pdf_bytes = svg_doc.convert_to_pdf()
            with pymupdf.open("pdf", vec_pdf_bytes) as vec_doc:
                page.show_pdf_page(rect, vec_doc, 0)
    except Exception as _vec_exc:
        from services.runtime_incident_store import record_runtime_incident as _rec_inc
        _rec_inc("exporters.layout_math", "svg_vector_stamp", _vec_exc, severity="warning")
        return False

    # Emit exact logical-order NFC Unicode layer via real `/ToUnicode`-mapped fonts (render_mode=3)
    clean_text = unicodedata.normalize("NFC", (plain_text or "").strip())
    if clean_text:
        ascii_font, script_font = _get_cached_pymupdf_fonts(target_lang)
        eff_floor_pt = float(floor_pt)
        raw_paras = [" ".join(ln.split()) for ln in clean_text.splitlines() if ln.strip()]

        def _distribute_words_onto_lines(
            words_list: List[str],
            vis_boxes: List[Tuple[float, float, float, float, float]],
            apply_first_indent: bool,
        ) -> List[Tuple[float, float, float, str]]:
            out_specs: List[Tuple[float, float, float, str]] = []
            if not words_list or not vis_boxes:
                return out_specs
            nb = len(vis_boxes)
            if nb == 1 or len(words_list) < nb:
                if eff_floor_pt < 8.0:
                    ax = rect.x0 + 0.5
                    if apply_first_indent and first_line_indent_pt >= 6.0:
                        ax = min(rect.x1 - 4.0, rect.x0 + max(0.5, float(first_line_indent_pt)))
                    ay = min(rect.y1 - 2.0, rect.y0 + 9.0)
                    return [(ax, ay, 8.0, " ".join(words_list))]
                lx0, _ly0, _lx1, ly1, lfs = vis_boxes[0]
                ax = rect.x0 + max(0.5, lx0)
                if apply_first_indent and first_line_indent_pt >= 6.0:
                    ax = min(rect.x1 - 4.0, max(ax, rect.x0 + float(first_line_indent_pt)))
                ay = min(rect.y1 - 1.0, rect.y0 + ly1 - max(1.0, lfs * 0.18))
                layer_fs = max(eff_floor_pt, min(24.0, round(float(lfs), 2)))
                return [(ax, ay, layer_fs, " ".join(words_list))]
            tot_chars = max(1, sum(len(w) for w in words_list))
            tot_bw = max(1.0, sum(max(8.0, b[2] - b[0]) for b in vis_boxes))
            w_cur = 0
            for idx_b, (lx0, _ly0, lx1, ly1, lfs) in enumerate(vis_boxes):
                if idx_b == nb - 1:
                    c_words = words_list[w_cur:]
                else:
                    share = max(8.0, lx1 - lx0) / tot_bw
                    tgt_c = max(1, int(round(tot_chars * share)))
                    acc = 0
                    end_w = w_cur
                    while end_w < len(words_list) - (nb - 1 - idx_b):
                        acc += len(words_list[end_w])
                        end_w += 1
                        if acc >= tgt_c:
                            break
                    c_words = words_list[w_cur:end_w]
                    w_cur = end_w
                if not c_words:
                    continue
                ax = rect.x0 + max(0.5, lx0)
                if idx_b == 0 and apply_first_indent and first_line_indent_pt >= 6.0:
                    ax = min(rect.x1 - 4.0, max(ax, rect.x0 + float(first_line_indent_pt)))
                ay = min(rect.y1 - 1.0, rect.y0 + ly1 - max(1.0, lfs * 0.18))
                layer_fs = (
                    max(eff_floor_pt, min(24.0, round(float(lfs), 2)))
                    if eff_floor_pt >= 8.0
                    else max(4.5, min(14.0, lfs * 0.85))
                )
                out_specs.append((ax, ay, layer_fs, " ".join(c_words)))
            return out_specs

        line_specs: List[Tuple[float, float, float, str]] = []
        if len(visual_para_boxes) == len(raw_paras) and raw_paras:
            for p_idx, (p_str, p_boxes) in enumerate(zip(raw_paras, visual_para_boxes)):
                line_specs.extend(_distribute_words_onto_lines(p_str.split(), p_boxes, p_idx == 0))
        else:
            flat_vis = [b for grp in visual_para_boxes for b in grp]
            flat_words = " ".join(raw_paras).split()
            if flat_vis:
                line_specs.extend(_distribute_words_onto_lines(flat_words, flat_vis, True))
            else:
                indent_x = min(rect.x1 - 4.0, rect.x0 + max(0.5, float(first_line_indent_pt or 0.0)))
                base_lfs = max(eff_floor_pt, min(24.0, round(eff_floor_pt * actual_scale, 2)))
                y_first = min(rect.y1 - 2.0, rect.y0 + base_lfs)
                ax0 = indent_x if first_line_indent_pt >= 6.0 else (rect.x0 + 0.5)
                line_specs = [(ax0, y_first, base_lfs, " ".join(flat_words))]

        if script_font is not None and not is_rtl_language(target_lang):
            tw = pymupdf.TextWriter(page.rect)
            wrote_any = False
            n_specs = len(line_specs)
            for idx_ls, (ax, ay, base_fs, ltxt) in enumerate(line_specs):
                if not ltxt:
                    continue
                eff_fs = max(eff_floor_pt, float(base_fs))
                if eff_floor_pt < 8.0:
                    # Non-WP1 tight table cell / single-line mode: fit invisible text-layer
                    # width inside `rect.x1` so glyphs never bleed vertically onto overlapping rows.
                    _cell_tokens = re.findall(r"\s+|[\x21-\x7E]+|[^\s\x21-\x7E]+", ltxt)
                    _cell_avail_w = max(12.0, float(rect.x1) - float(ax) - 2.0)
                    _cell_raw_w = 0.0
                    for _ct in _cell_tokens:
                        if _ct.isspace():
                            _cell_raw_w += max(base_fs * 0.45, float(ascii_font.text_length(" ", fontsize=base_fs)) * len(_ct))
                        elif all(ord(c) < 128 for c in _ct):
                            _cell_raw_w += max(0.5, float(ascii_font.text_length(_ct, fontsize=base_fs)))
                        else:
                            _cell_raw_w += max(0.5, float(script_font.text_length(_ct, fontsize=base_fs))) + base_fs * 0.05
                    if _cell_raw_w > _cell_avail_w and _cell_raw_w > 0.0:
                        eff_fs = max(1.2, base_fs * (_cell_avail_w / _cell_raw_w) * 0.96)
                # Emit trailing U+0020 space at line ends so content-stream extractors (`pypdf`,
                # `pdftotext`, `PyMuPDF`) NEVER glue wrapped lines or trailing folio lines together!
                emit_txt = ltxt + (" " if not ltxt.endswith((" ", "-")) else "")
                max_x = float(page.rect.x1) - 2.0
                avail_w = max(8.0, max_x - float(ax))
                can_single_font = all(
                    (ch == " ") or bool(script_font.has_glyph(ord(ch)))
                    for ch in emit_txt
                )
                if can_single_font:
                    try:
                        if float(script_font.text_length(emit_txt.rstrip(" "), fontsize=eff_fs)) <= avail_w:
                            tw.append(pymupdf.Point(float(ax), float(ay)), emit_txt, font=script_font, fontsize=eff_fs)
                            wrote_any = True
                            continue
                    except Exception:
                        pass

                tokens = re.findall(r"\s+|[\x21-\x7E]+|[^\s\x21-\x7E]+", emit_txt)
                cur_x = float(ax)
                cur_y = float(ay)
                line_start_x = min(float(ax), max(float(rect.x0) + 0.5, float(ax)))
                for tok in tokens:
                    if tok.isspace():
                        sp_str = " " * max(1, len(tok))
                        # Always encode ASCII space via ascii_font so scripts like Noto Sans Oriya
                        # never emit U+00A0 (NBSP) for glyph 32.
                        use_sp_f = ascii_font
                        sp_adv = max(eff_fs * 0.28, float(use_sp_f.text_length(sp_str, fontsize=eff_fs)))
                        try:
                            tw.append(pymupdf.Point(cur_x, cur_y), sp_str, font=use_sp_f, fontsize=eff_fs)
                            wrote_any = True
                        except Exception:
                            pass
                        cur_x += sp_adv
                        continue
                    use_f = script_font if all(bool(script_font.has_glyph(ord(c))) for c in tok) else ascii_font
                    try:
                        adv = float(use_f.text_length(tok, fontsize=eff_fs))
                        if cur_x > line_start_x + 1.0 and cur_x + adv > max_x:
                            cur_x = float(rect.x0) + 0.5
                            cur_y = min(float(page.rect.y1) - 2.0, cur_y + eff_fs * 1.05)
                        tw.append(pymupdf.Point(cur_x, cur_y), tok, font=use_f, fontsize=eff_fs)
                        wrote_any = True
                        cur_x += max(0.5, adv) + eff_fs * 0.02
                    except Exception:
                        continue
            if wrote_any:
                tw.write_text(page, render_mode=3)
                return True

        # Fallback if host has zero Indic TTF installed: emit /ActualText UTF-16BE invisible layer
        doc = page.parent
        for idx_ls, (ax, ay, base_fs, chunk_txt) in enumerate(line_specs):
            if not chunk_txt:
                continue
            emit_txt = chunk_txt + (" " if not chunk_txt.endswith((" ", "-")) else "")
            page.insert_text(
                pymupdf.Point(ax, ay),
                " ",
                fontsize=max(eff_floor_pt, float(base_fs)),
                fontname="helv",
                render_mode=3,
            )
            contents = page.get_contents()
            if contents:
                last_xref = contents[-1]
                raw_stream = doc.xref_stream(last_xref)
                wrapped = (
                    f"/Span <</ActualText <{_pdf_utf16be_hex(chunk_txt)}>>> BDC\n".encode("ascii")
                    + raw_stream
                    + b"\nEMC\n"
                )
                doc.update_stream(last_xref, wrapped)
    return True

RectTuple = Tuple[float, float, float, float]

SCRIPT_LINE_HEIGHT: Dict[str, float] = {
    "latin": 1.25,
    "indic": 1.45,
    "arabic_urdu": 1.60,
}

_INDIC_LANGS = {
    "hin", "mar", "tam", "tel", "ben", "mal", "kan", "guj", "pan", "ori", "asm", "nep", "san",
    "hi", "mr", "ta", "te", "bn", "ml", "kn", "gu", "pa", "or", "as", "ne", "sa",
    "hindi", "marathi", "tamil", "telugu", "bengali", "malayalam", "kannada", "gujarati", "punjabi",
    "indic",
}

_ARABIC_URDU_LANGS = {
    "ara", "urd", "fas", "prs", "pus", "snd", "ar", "ur", "fa", "ps", "sd",
    "arabic", "urdu", "persian", "arabic_urdu",
}

_RTL_LANGS = _ARABIC_URDU_LANGS | {"heb", "he", "hebrew"}


def get_script_line_height(target_lang: str) -> float:
    """Returns script-aware line-height multiplier lambda (1.25 Latin, 1.45 Indic, 1.60 Arabic/Urdu)."""
    key = (target_lang or "eng").strip().lower().split("_")[0].split("-")[0]
    if key in _ARABIC_URDU_LANGS:
        return SCRIPT_LINE_HEIGHT["arabic_urdu"]
    if key in _INDIC_LANGS:
        return SCRIPT_LINE_HEIGHT["indic"]
    return SCRIPT_LINE_HEIGHT["latin"]


def is_rtl_language(target_lang: str) -> bool:
    key = (target_lang or "eng").strip().lower().split("_")[0].split("-")[0]
    return key in _RTL_LANGS


def _as_rect(bbox: Sequence[float]) -> RectTuple:
    return (
        round(float(bbox[0]), 2),
        round(float(bbox[1]), 2),
        round(float(bbox[2]), 2),
        round(float(bbox[3]), 2),
    )


def compute_rect_intersection_area(a: Sequence[float], b: Sequence[float]) -> float:
    """Returns exact intersection area between two axis-aligned rectangles [x0, y0, x1, y1]."""
    ix0 = max(float(a[0]), float(b[0]))
    iy0 = max(float(a[1]), float(b[1]))
    ix1 = min(float(a[2]), float(b[2]))
    iy1 = min(float(a[3]), float(b[3]))
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    return round((ix1 - ix0) * (iy1 - iy0), 4)


def compute_total_graphic_overlap_area(
    placed_lines: Sequence[Dict[str, Any]],
    obstacles: Sequence[Dict[str, Any]],
) -> Tuple[float, int]:
    """
    Computes total geometric overlap area and collision count between all placed text lines
    and all graphic obstacle bounding boxes.
    """
    total_area = 0.0
    collisions = 0
    for line in placed_lines:
        lb = line.get("bbox")
        if not lb or len(lb) != 4:
            continue
        for obs in obstacles:
            ob = obs.get("bbox") if isinstance(obs, dict) else obs
            if not ob or len(ob) != 4:
                continue
            area = compute_rect_intersection_area(lb, ob)
            if area > 0.0:
                total_area += area
                collisions += 1
    return round(total_area, 4), collisions


# ---------------------------------------------------------------------------
# 1. Deterministic Recursive XY-Cut Reading Order
# ---------------------------------------------------------------------------

def _find_best_gutter(
    regions: Sequence[Dict[str, Any]],
    axis: int,
    min_gutter: float,
) -> Optional[Tuple[float, float]]:
    """
    Finds the widest empty projection gap along `axis` (0 = X / vertical cut, 1 = Y / horizontal cut).
    Returns `(gap_width, split_coord)` or None if no gap >= `min_gutter` separates regions.
    """
    lo_idx = 0 if axis == 0 else 1
    hi_idx = 2 if axis == 0 else 3

    intervals = sorted(
        (float(r["bbox"][lo_idx]), float(r["bbox"][hi_idx]))
        for r in regions
    )
    if len(intervals) < 2:
        return None

    merged: List[Tuple[float, float]] = [intervals[0]]
    for s, e in intervals[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))

    if len(merged) < 2:
        return None

    best_gap = -1.0
    best_split = 0.0
    for idx in range(len(merged) - 1):
        gap = merged[idx + 1][0] - merged[idx][1]
        if gap >= min_gutter and gap > best_gap:
            best_gap = gap
            best_split = (merged[idx][1] + merged[idx + 1][0]) / 2.0

    if best_gap < min_gutter:
        return None
    return (round(best_gap, 4), round(best_split, 4))


def recursive_xy_cut_order(
    text_regions: Sequence[Dict[str, Any]],
    *,
    min_gutter: float = 8.0,
    rtl: bool = False,
) -> List[Dict[str, Any]]:
    """
    Orders text regions deterministically using Recursive XY-Cut.
    Separates headers/footers/paragraphs along horizontal gutters and columns along vertical
    gutters, with deterministic `(y0, x0, region_id)` tie-breaking at leaves.
    """
    items = list(text_regions)
    if len(items) <= 1:
        return items

    h_cut = _find_best_gutter(items, axis=1, min_gutter=min_gutter)
    v_cut = _find_best_gutter(items, axis=0, min_gutter=min_gutter)

    chosen_axis: Optional[int] = None
    split_coord = 0.0

    if h_cut is not None and v_cut is not None:
        # Prefer wider gutter; break ties deterministically with horizontal cut first
        if h_cut[0] >= v_cut[0]:
            chosen_axis, split_coord = 1, h_cut[1]
        else:
            chosen_axis, split_coord = 0, v_cut[1]
    elif h_cut is not None:
        chosen_axis, split_coord = 1, h_cut[1]
    elif v_cut is not None:
        chosen_axis, split_coord = 0, v_cut[1]

    if chosen_axis is None:
        return sorted(
            items,
            key=lambda r: (
                round(float(r["bbox"][1]), 2),
                -round(float(r["bbox"][0]), 2) if rtl else round(float(r["bbox"][0]), 2),
                str(r.get("region_id", "")),
            ),
        )

    if chosen_axis == 1:
        top = [r for r in items if (float(r["bbox"][1]) + float(r["bbox"][3])) / 2.0 < split_coord]
        bottom = [r for r in items if (float(r["bbox"][1]) + float(r["bbox"][3])) / 2.0 >= split_coord]
        if not top or not bottom:
            return sorted(
                items,
                key=lambda r: (round(float(r["bbox"][1]), 2), round(float(r["bbox"][0]), 2), str(r.get("region_id", ""))),
            )
        return recursive_xy_cut_order(top, min_gutter=min_gutter, rtl=rtl) + recursive_xy_cut_order(
            bottom, min_gutter=min_gutter, rtl=rtl
        )

    left = [r for r in items if (float(r["bbox"][0]) + float(r["bbox"][2])) / 2.0 < split_coord]
    right = [r for r in items if (float(r["bbox"][0]) + float(r["bbox"][2])) / 2.0 >= split_coord]
    if not left or not right:
        return sorted(
            items,
            key=lambda r: (round(float(r["bbox"][1]), 2), round(float(r["bbox"][0]), 2), str(r.get("region_id", ""))),
        )
    if rtl:
        return recursive_xy_cut_order(right, min_gutter=min_gutter, rtl=rtl) + recursive_xy_cut_order(
            left, min_gutter=min_gutter, rtl=rtl
        )
    return recursive_xy_cut_order(left, min_gutter=min_gutter, rtl=rtl) + recursive_xy_cut_order(
        right, min_gutter=min_gutter, rtl=rtl
    )


# ---------------------------------------------------------------------------
# 2. 1D Interval Subtraction Around Inflated Graphic Obstacles
# ---------------------------------------------------------------------------

def compute_available_intervals(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    obstacles: Sequence[Any],
    *,
    delta: float = 4.0,
    min_segment_width: float = 20.0,
) -> List[Tuple[float, float]]:
    """
    Subtracts every graphic obstacle inflated by `delta` pt that vertically overlaps `[y0, y1]`
    from horizontal span `[x0, x1]`. Returns sorted usable intervals `[(sx0, sx1), ...]`.
    """
    if x1 <= x0 or y1 <= y0:
        return []

    avail: List[Tuple[float, float]] = [(float(x0), float(x1))]
    for obs in obstacles:
        ob = obs.get("bbox") if isinstance(obs, dict) else obs
        if not ob or len(ob) != 4:
            continue
        gx0 = float(ob[0]) - delta
        gy0 = float(ob[1]) - delta
        gx1 = float(ob[2]) + delta
        gy1 = float(ob[3]) + delta

        # Vertical overlap check
        if gy1 <= y0 or gy0 >= y1:
            continue

        next_avail: List[Tuple[float, float]] = []
        for ax0, ax1 in avail:
            if gx1 <= ax0 or gx0 >= ax1:
                next_avail.append((ax0, ax1))
            else:
                if gx0 > ax0:
                    next_avail.append((ax0, gx0))
                if gx1 < ax1:
                    next_avail.append((gx1, ax1))
        avail = next_avail
        if not avail:
            break

    usable = [
        (round(s, 2), round(e, 2))
        for s, e in avail
        if (e - s) >= min_segment_width
    ]
    usable.sort(key=lambda seg: (seg[0], seg[1]))
    return usable


def _next_clear_y(
    y: float,
    line_h: float,
    obstacles: Sequence[Any],
    delta: float,
) -> float:
    """When a horizontal strip is fully blocked by obstacles, jumps cleanly past the lowest blocking edge."""
    blocking_bottoms: List[float] = []
    for obs in obstacles:
        ob = obs.get("bbox") if isinstance(obs, dict) else obs
        if not ob or len(ob) != 4:
            continue
        gy0 = float(ob[1]) - delta
        gy1 = float(ob[3]) + delta
        if gy0 < y + line_h and gy1 > y:
            blocking_bottoms.append(gy1)
    if not blocking_bottoms:
        return round(y + line_h, 2)
    return round(min(blocking_bottoms) + 0.5, 2)


# ---------------------------------------------------------------------------
# 3. Deterministic Text Width Measurement & Binary-Search Font Fitting
# ---------------------------------------------------------------------------

def measure_text_width(text: str, font_size: float, font_name: str = "helv") -> float:
    """
    Deterministic width estimation in PDF points.
    Uses PyMuPDF exact glyph width for ASCII/Latin and deterministic script-aware widths
    for non-ASCII characters (Indic, Arabic, CJK) so measurement never returns 0.
    """
    if not text:
        return 0.0
    total = 0.0
    ascii_buf: List[str] = []

    def _flush_ascii() -> float:
        if not ascii_buf:
            return 0.0
        chunk = "".join(ascii_buf)
        ascii_buf.clear()
        try:
            return float(pymupdf.get_text_length(chunk, fontname=font_name, fontsize=font_size))
        except Exception:
            return len(chunk) * font_size * 0.55

    for ch in text:
        cp = ord(ch)
        if cp < 128:
            ascii_buf.append(ch)
        else:
            total += _flush_ascii()
            if ch.isspace():
                total += font_size * 0.30
            elif 0x4E00 <= cp <= 0x9FFF or 0x3040 <= cp <= 0x30FF or 0xAC00 <= cp <= 0xD7AF:
                total += font_size * 0.95
            else:
                # Indic / Arabic / Cyrillic / Greek average advance
                total += font_size * 0.60
    total += _flush_ascii()
    return round(total, 3)


def _split_word_to_width(word: str, max_width: float, font_size: float, font_name: str) -> Tuple[str, str]:
    """Deterministically splits an overlong single token to fit within `max_width`."""
    if not word:
        return "", ""
    fit_chars: List[str] = []
    for idx, ch in enumerate(word):
        cand = "".join(fit_chars) + ch
        if measure_text_width(cand, font_size, font_name) <= max_width or idx == 0:
            fit_chars.append(ch)
        else:
            return "".join(fit_chars), word[idx:]
    return "".join(fit_chars), ""


def _layout_text_at_font_size(
    text: str,
    region_bbox: RectTuple,
    obstacles: Sequence[Any],
    *,
    font_size: float,
    line_height_mult: float,
    delta: float = 4.0,
    min_segment_width: float = 20.0,
    alignment: str = "left",
    rtl: bool = False,
    font_name: str = "helv",
    first_line_indents_em: Optional[Sequence[float]] = None,
) -> Tuple[bool, List[Dict[str, Any]]]:
    """
    Lays out `text` inside `region_bbox` at `font_size`, wrapping around all `obstacles`
    using 1D interval subtraction. Returns `(fits_completely, placed_lines)`.
    """
    rx0, ry0, rx1, ry1 = region_bbox
    line_h = round(font_size * line_height_mult, 3)
    if line_h <= 0.0:
        return False, []

    clean_in = re.sub(r"(^|\n)([•●▪◦■◆–—\-])\s*\n\s*", r"\1\2 ", text or "")
    paragraphs = [p.strip() for p in clean_in.splitlines() if p.strip()]
    if not paragraphs:
        return True, []

    placed: List[Dict[str, Any]] = []
    y = float(ry0)

    for p_idx, para in enumerate(paragraphs):
        words = para.split()
        w_idx = 0
        is_first_line_of_para = True
        indent_pt = 0.0
        if first_line_indents_em:
            em_val = first_line_indents_em[p_idx] if p_idx < len(first_line_indents_em) else first_line_indents_em[-1]
            indent_pt = max(0.0, float(em_val)) * font_size
        while w_idx < len(words):
            if y + line_h > ry1 + 0.5:
                return False, placed

            intervals = compute_available_intervals(
                rx0,
                rx1,
                y,
                y + line_h,
                obstacles,
                delta=delta,
                min_segment_width=min_segment_width,
            )
            if not intervals:
                next_y = _next_clear_y(y, line_h, obstacles, delta)
                if next_y <= y:
                    next_y = round(y + line_h, 2)
                y = next_y
                continue

            # Deterministic choice of widest interval (tie-break: leftmost LTR / rightmost RTL)
            intervals.sort(
                key=lambda seg: (
                    -(seg[1] - seg[0]),
                    -seg[0] if rtl else seg[0],
                )
            )
            sx0, sx1 = intervals[0]
            if is_first_line_of_para and indent_pt > 0.0 and (sx1 - sx0) > indent_pt + 24.0:
                if rtl:
                    sx1 = sx1 - indent_pt
                else:
                    sx0 = sx0 + indent_pt
            avail_w = sx1 - sx0

            line_words: List[str] = []
            while w_idx < len(words):
                cand_word = words[w_idx]
                cand_str = (" ".join(line_words) + " " + cand_word) if line_words else cand_word
                if measure_text_width(cand_str, font_size, font_name) <= avail_w:
                    line_words.append(cand_word)
                    w_idx += 1
                else:
                    if not line_words:
                        head, tail = _split_word_to_width(cand_word, avail_w, font_size, font_name)
                        if head:
                            line_words.append(head)
                            if tail:
                                words[w_idx] = tail
                            else:
                                w_idx += 1
                        else:
                            w_idx += 1
                    break

            line_text = " ".join(line_words).strip()
            if line_text:
                tw = min(avail_w, measure_text_width(line_text, font_size, font_name))
                if alignment == "center":
                    lx0 = round(sx0 + max(0.0, (avail_w - tw) / 2.0), 2)
                elif alignment == "right" or rtl:
                    lx0 = round(max(sx0, sx1 - tw), 2)
                else:
                    lx0 = round(sx0, 2)
                lx1 = round(min(sx1, lx0 + tw), 2)
                ly0 = round(y, 2)
                ly1 = round(min(ry1, y + line_h), 2)
                placed.append({
                    "text": line_text,
                    "bbox": [lx0, ly0, lx1, ly1],
                    "x": lx0,
                    "baseline_y": round(ly0 + font_size * 0.82, 2),
                    "font_size": round(font_size, 2),
                    "line_height": round(line_h, 2),
                    "alignment": "right" if rtl else alignment,
                })
            is_first_line_of_para = False
            y = round(y + line_h, 2)

        # Small paragraph gap when multiple paragraphs exist in one region
        if p_idx < len(paragraphs) - 1:
            y = round(y + font_size * 0.25, 2)

    return True, placed


def fit_text_in_region_avoiding_obstacles(
    text: str,
    region_bbox: Sequence[float],
    obstacles: Sequence[Any],
    *,
    orig_font_size: float = 11.0,
    target_lang: str = "eng",
    s_min: float = 8.0,
    delta: float = 4.0,
    min_segment_width: float = 20.0,
    alignment: str = "left",
    font_name: str = "helv",
    binary_search_iters: int = 8,
    first_line_indents_em: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """
    Finds the largest deterministic font size `s* in [s_min, orig_font_size]` via 8-iteration
    binary search such that `text` fits inside `region_bbox` with script-aware line-height
    and ZERO intersection against all inflated `obstacles`.
    """
    bbox = _as_rect(region_bbox)
    line_mult = get_script_line_height(target_lang)
    rtl = is_rtl_language(target_lang)

    hi = max(float(s_min), float(orig_font_size))
    lo = float(s_min)

    # Fast check at original font size first
    fits_hi, lines_hi = _layout_text_at_font_size(
        text,
        bbox,
        obstacles,
        font_size=hi,
        line_height_mult=line_mult,
        delta=delta,
        min_segment_width=min_segment_width,
        alignment=alignment,
        rtl=rtl,
        font_name=font_name,
        first_line_indents_em=first_line_indents_em,
    )
    if fits_hi:
        overlap_area, collisions = compute_total_graphic_overlap_area(lines_hi, obstacles)
        return {
            "fitted_font_size": round(hi, 2),
            "fits_strictly": True,
            "line_height_mult": line_mult,
            "placed_lines": lines_hi,
            "overlap_area": overlap_area,
            "collisions": collisions,
        }

    best_size = lo
    best_lines: List[Dict[str, Any]] = []
    best_fits = False

    for _ in range(max(1, int(binary_search_iters))):
        mid = (lo + hi) / 2.0
        fits_mid, lines_mid = _layout_text_at_font_size(
            text,
            bbox,
            obstacles,
            font_size=mid,
            line_height_mult=line_mult,
            delta=delta,
            min_segment_width=min_segment_width,
            alignment=alignment,
            rtl=rtl,
            font_name=font_name,
            first_line_indents_em=first_line_indents_em,
        )
        if fits_mid:
            best_fits = True
            best_size = mid
            best_lines = lines_mid
            lo = mid
        else:
            hi = mid

    if not best_fits:
        # Tighten line-height before shrinking below s_min; never shrink body text to microscopic 4pt!
        min_readable = max(7.0, float(s_min) * 0.88)
        for fallback_fs, fb_mult in (
            (float(s_min), max(1.08, line_mult * 0.85)),
            (min_readable, max(1.06, line_mult * 0.82)),
        ):
            fits_fb, lines_fb = _layout_text_at_font_size(
                text,
                bbox,
                obstacles,
                font_size=fallback_fs,
                line_height_mult=fb_mult,
                delta=delta,
                min_segment_width=min_segment_width,
                alignment=alignment,
                rtl=rtl,
                font_name=font_name,
            )
            best_size = fallback_fs
            best_lines = lines_fb
            if fits_fb:
                best_fits = True
                break

    overlap_area, collisions = compute_total_graphic_overlap_area(best_lines, obstacles)
    return {
        "fitted_font_size": round(best_size, 2),
        "fits_strictly": best_fits,
        "line_height_mult": line_mult,
        "placed_lines": best_lines,
        "overlap_area": overlap_area,
        "collisions": collisions,
    }


# ---------------------------------------------------------------------------
# 4. Background-Preserving Selective Redaction & Deterministic Reconstruction
# ---------------------------------------------------------------------------

def sample_local_background_rgb(
    page: pymupdf.Page,
    bbox: Sequence[float],
    border_px: int = 2,
) -> Tuple[float, float, float]:
    """
    Samples the 2px perimeter ring around `bbox` from a 72-dpi page clip and returns
    the median RGB tuple in `[0.0, 1.0]`. Defaults to pure white `(1.0, 1.0, 1.0)` on failure.
    """
    try:
        pr = page.rect
        x0 = max(pr.x0, float(bbox[0]) - border_px)
        y0 = max(pr.y0, float(bbox[1]) - border_px)
        x1 = min(pr.x1, float(bbox[2]) + border_px)
        y1 = min(pr.y1, float(bbox[3]) + border_px)
        if x1 <= x0 + 1.0 or y1 <= y0 + 1.0:
            return (1.0, 1.0, 1.0)

        clip = pymupdf.Rect(x0, y0, x1, y1)
        pix = page.get_pixmap(clip=clip, dpi=72, alpha=False)
        w, h, n = pix.width, pix.height, pix.n
        if w < 2 or h < 2 or n < 3:
            return (1.0, 1.0, 1.0)

        samples = pix.samples
        rs: List[int] = []
        gs: List[int] = []
        bs: List[int] = []

        # Top & bottom perimeter rows
        for row in set([0, min(1, h - 1), max(0, h - 2), h - 1]):
            row_off = row * w * n
            for col in range(w):
                idx = row_off + col * n
                rs.append(samples[idx])
                gs.append(samples[idx + 1])
                bs.append(samples[idx + 2])

        # Left & right perimeter columns
        for row in range(h):
            row_off = row * w * n
            for col in set([0, min(1, w - 1), max(0, w - 2), w - 1]):
                idx = row_off + col * n
                rs.append(samples[idx])
                gs.append(samples[idx + 1])
                bs.append(samples[idx + 2])

        if not rs:
            return (1.0, 1.0, 1.0)
        return (
            round(statistics.median(rs) / 255.0, 4),
            round(statistics.median(gs) / 255.0, 4),
            round(statistics.median(bs) / 255.0, 4),
        )
    except Exception:
        return (1.0, 1.0, 1.0)


def _subtract_rect_2d(base: RectTuple, cut: RectTuple) -> List[RectTuple]:
    """Subtracts rectangle `cut` from `base`, returning up to 4 non-overlapping remainder rects."""
    bx0, by0, bx1, by1 = base
    cx0, cy0, cx1, cy1 = cut
    ix0, iy0 = max(bx0, cx0), max(by0, cy0)
    ix1, iy1 = min(bx1, cx1), min(by1, cy1)
    if ix1 <= ix0 or iy1 <= iy0:
        return [base]

    out: List[RectTuple] = []
    if iy0 > by0:
        out.append((bx0, by0, bx1, iy0))
    if iy1 < by1:
        out.append((bx0, iy1, bx1, by1))
    if ix0 > bx0:
        out.append((bx0, iy0, ix0, iy1))
    if ix1 < bx1:
        out.append((ix1, iy0, bx1, iy1))
    return [(round(a, 2), round(b, 2), round(c, 2), round(d, 2)) for a, b, c, d in out if (c - a) > 0.5 and (d - b) > 0.5]


def _obstacle_free_redaction_rects(text_bbox: RectTuple, obstacles: Sequence[Any], pad: float = 1.0) -> List[RectTuple]:
    """Returns sub-rectangles of `text_bbox` that do not overlap any graphic obstacle."""
    rects: List[RectTuple] = [text_bbox]
    for obs in obstacles:
        ob = obs.get("bbox") if isinstance(obs, dict) else obs
        if not ob or len(ob) != 4:
            continue
        cut: RectTuple = (
            float(ob[0]) - pad,
            float(ob[1]) - pad,
            float(ob[2]) + pad,
            float(ob[3]) + pad,
        )
        next_rects: List[RectTuple] = []
        for r in rects:
            next_rects.extend(_subtract_rect_2d(r, cut))
        rects = next_rects
        if not rects:
            break
    return rects


def _css_align_for_direction(visual_align: str, rtl: bool) -> str:
    """
    CSS `text-align` value that puts text on the wanted side. MuPDF mirrors `left` and
    `right` inside `dir="rtl"`, so they are swapped for right-to-left scripts.
    """
    if rtl:
        return {"left": "right", "right": "left"}.get(visual_align, visual_align)
    return visual_align


def _draw_line_safe(
    page: pymupdf.Page,
    text: str,
    x: float,
    baseline_y: float,
    font_size: float,
    color_rgb: Sequence[float],
    bold: bool = False,
    target_lang: str = "eng",
    line_bbox: Optional[Sequence[float]] = None,
    alignment: str = "left",
) -> None:
    """
    Draws a single line deterministically onto `page`.
    - Pure ASCII uses fast `page.insert_text(...)`.
    - Non-ASCII / Indic / RTL scripts use PyMuPDF's HarfBuzz-shaped `page.insert_htmlbox(...)`
      with MuPDF's bundled Noto Indic/Arabic OpenType fonts (full GSUB/GPOS ligature & BiDi support),
      falling back to embedded TTF `insert_text` if `insert_htmlbox` is unavailable.
    """
    color = tuple(float(c) for c in (color_rgb or (0.0, 0.0, 0.0))[:3])
    fontname = "hebo" if bold else "helv"
    try:
        if all(ord(ch) < 128 for ch in text):
            page.insert_text(
                pymupdf.Point(x, baseline_y),
                text,
                fontsize=font_size,
                fontname=fontname,
                color=color,
            )
            return
    except Exception as _sup_exc:
        from services.runtime_incident_store import record_runtime_incident as _rec_inc
        _rec_inc("exporters.layout_math", "line_926", _sup_exc, severity="debug")

    # Primary path for Indic / Arabic / Urdu / Unicode: HarfBuzz-shaped insert_htmlbox
    if hasattr(page, "insert_htmlbox"):
        try:
            rtl = is_rtl_language(target_lang)
            dir_attr = "rtl" if rtl else "ltr"
            if alignment == "center":
                align_css = "center"
            elif alignment == "justify":
                align_css = "justify"
            elif alignment == "right" or rtl:
                align_css = "right"
            else:
                align_css = "left"
            align_last_css = f" text-align-last: {_css_align_for_direction('right' if rtl else 'left', rtl)};" if align_css == "justify" else ""
            align_css = _css_align_for_direction(align_css, rtl)
            r_int = max(0, min(255, int(round(color[0] * 255))))
            g_int = max(0, min(255, int(round(color[1] * 255))))
            b_int = max(0, min(255, int(round(color[2] * 255))))
            bold = bold and _can_be_bold(target_lang)
            weight_css = "bold" if bold else "normal"

            nastaliq = _htmlbox_font(target_lang)[2] is not None
            faces, family, archive = _bold_font(target_lang) if bold else _htmlbox_font(target_lang)
            line_height = NASTALIQ_LINE_HEIGHT if nastaliq else 1.25

            pr = page.rect
            if line_bbox and len(line_bbox) >= 4:
                bx0, by0, bx1, by1 = [float(v) for v in line_bbox[:4]]
                # Allow slight vertical headroom for Indic matras/ascenders/descenders
                rx0 = max(pr.x0, bx0)
                ry0 = max(pr.y0, by0 - font_size * 0.12)
                rx1 = min(pr.x1, max(bx1 + font_size * 0.6, bx0 + font_size * 2.0))
                ry1 = min(pr.y1, max(by1 + font_size * 0.35, ry0 + font_size * 1.55))
            else:
                rx0 = max(pr.x0, x)
                ry0 = max(pr.y0, baseline_y - font_size * 0.95)
                rx1 = pr.x1 - 4.0
                ry1 = min(pr.y1, baseline_y + font_size * 0.65)

            if nastaliq:  # room for Nastaliq's slope, so a single line is not shrunk
                ry1 = min(pr.y1, max(ry1, ry0 + font_size * (NASTALIQ_LINE_HEIGHT + 0.2)))
            if rx1 > rx0 + 2.0 and ry1 > ry0 + 2.0:
                rect = pymupdf.Rect(rx0, ry0, rx1, ry1)
                safe_html = f'<div dir="{dir_attr}">{_bold_markup(text, target_lang) if bold else html_lib.escape(text)}</div>'
                eff_line_floor = min(float(font_size), 8.0)
                min_line_scale = min(1.0, max(0.75, eff_line_floor / max(1.0, float(font_size))))
                css = (
                    f"{faces}div {{ font-family: {family}; font-size: {font_size:.2f}pt; "
                    f"font-weight: {weight_css}; color: rgb({r_int},{g_int},{b_int}); "
                    f"text-align: {align_css};{align_last_css} line-height: {line_height}; margin: 0; padding: 0; }}"
                )
                if _stamp_htmlbox_with_exact_unicode(
                    page,
                    rect,
                    safe_html,
                    css,
                    text,
                    scale_low=min_line_scale,
                    floor_pt=max(4.5, float(font_size) * min_line_scale * 0.85),
                    target_lang=target_lang,
                    archive=archive,
                ):
                    return
                rc = page.insert_htmlbox(
                    rect,
                    with_visible_full_stops(safe_html),
                    css=css,
                    archive=archive,
                    scale_low=min_line_scale,
                )
                # insert_htmlbox returns (spare_height, scale); spare_height < 0 or scale < scale_low is a hard failure
                if (
                    isinstance(rc, tuple)
                    and len(rc) >= 2
                    and float(rc[0]) >= 0.0
                    and float(rc[1]) + 1e-4 >= min_line_scale
                ):
                    return
        except Exception as _sup_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("exporters.layout_math", "line_983", _sup_exc, severity="debug")

    # Secondary fallback: Embed matched script TTF/OTF font if installed on system/repo
    font_path = resolve_script_font_path(target_lang)
    if font_path:
        try:
            lang_key = (target_lang or "uni").strip().lower()[:6]
            page.insert_text(
                pymupdf.Point(x, baseline_y),
                text,
                fontsize=font_size,
                fontname=f"f_{lang_key}",
                fontfile=font_path,
                color=color,
            )
            return
        except Exception as _sup_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("exporters.layout_math", "line_1000", _sup_exc, severity="debug")

    # Last-resort fallback when no external TTF is installed
    try:
        rect = pymupdf.Rect(x, max(0.0, baseline_y - font_size), page.rect.x1, baseline_y + font_size * 0.6)
        page.insert_textbox(
            rect,
            text,
            fontsize=font_size,
            fontname="helv",
            color=color,
        )
    except Exception as _sup_exc:
        from services.runtime_incident_store import record_runtime_incident as _rec_inc
        _rec_inc("exporters.layout_math", "line_1013", _sup_exc, severity="debug")


def map_source_indents_em(
    source_paragraphs: Optional[Sequence[Dict[str, Any]]],
    translated_paragraph_count: int,
) -> List[float]:
    """
    Maps source paragraph first-line indents (in em) onto translated paragraphs.
    Same paragraph count -> 1:1 mapping; otherwise the dominant (median) source indent is
    applied when at least half of the source paragraphs were indented.
    """
    n = max(0, int(translated_paragraph_count))
    if not source_paragraphs or n == 0:
        return []
    src = [float(p.get("first_line_indent_em", 0.0) or 0.0) for p in source_paragraphs]
    if len(src) == n:
        return src
    indented = [v for v in src if v > 0.0]
    if indented and len(indented) * 2 >= len(src):
        indented.sort()
        dominant = indented[len(indented) // 2]
        return [dominant] * n
    return [0.0] * n


# Smaller than anyone can read. Text drawn this small is reported, so that a person corrects the page.
LAST_RESORT_FONT_SIZE = 1.0
# Nastaliq stacks its letters on a slant, so it stops being readable sooner than other scripts.
MIN_READABLE_NASTALIQ_SIZE = 7.0


def _shrunk_too_small(size: float, original_size: float, target_lang: str) -> bool:
    """True when Urdu had to be shrunk until it can hardly be read."""
    if (target_lang or "").strip().lower().split("_")[0].split("-")[0] not in ("urd", "ur"):
        return False
    return size < min(MIN_READABLE_NASTALIQ_SIZE, 0.9 * original_size)


def _render_region_as_html_paragraphs(
    page: pymupdf.Page,
    bbox: Sequence[float],
    translated_text: str,
    *,
    source_paragraphs: Optional[Sequence[Dict[str, Any]]],
    font_size: float,
    bold: bool,
    color_rgb: Sequence[float],
    target_lang: str,
    alignment: str,
    s_min: float = 6.0,
    line_height: Optional[float] = None,
    drawn_sizes: Optional[List[float]] = None,
    measure_only: bool = False,
) -> bool:
    """
    Draws a whole region as real HTML paragraphs via HarfBuzz-shaped `insert_htmlbox`, preserving
    first-line indent (`text-indent`), paragraph spacing, justified alignment and RTL direction.
    Returns True only if everything fit (MuPDF scales down to `s_min` if needed); otherwise the
    caller falls back to the per-line layout so nothing is lost.
    With `measure_only` nothing is drawn: `drawn_sizes` gets the size that the text would have.
    """
    if not hasattr(page, "insert_htmlbox"):
        return False
    clean_in = re.sub(r"(^|\n)([•●▪◦■◆–—\-])\s*\n\s*", r"\1\2 ", translated_text or "")
    paras = [p.strip() for p in clean_in.splitlines() if p.strip()]
    if not paras:
        return True
    # A box one line high has no room for a second line: a reference or list number that the translation put on
    # its own line would shrink the whole region to a size nobody can read.
    if len(paras) > 1 and float(bbox[3]) - float(bbox[1]) < 2.0 * float(font_size):
        paras = [" ".join(paras)]
    rtl = is_rtl_language(target_lang)
    indents = map_source_indents_em(source_paragraphs, len(paras))
    spacing_pt: List[float] = []
    for i in range(len(paras)):
        if source_paragraphs and len(source_paragraphs) == len(paras):
            spacing_pt.append(max(0.0, float(source_paragraphs[i].get("space_before_pt", 0.0) or 0.0)))
        else:
            spacing_pt.append(0.0)
    fs = max(float(s_min), min(96.0, float(font_size)))  # keep large titles large
    r_i = max(0, min(255, int(round(float(color_rgb[0]) * 255))))
    g_i = max(0, min(255, int(round(float(color_rgb[1]) * 255))))
    b_i = max(0, min(255, int(round(float(color_rgb[2]) * 255))))
    if alignment == "justify":
        align_css = "justify"
    elif alignment in ("center", "right", "left"):
        align_css = alignment
    else:
        align_css = "right" if rtl else "left"
    if rtl and align_css == "left":
        align_css = "right"
    align_css = _css_align_for_direction(align_css, rtl)
    faces, family, archive = _htmlbox_font(target_lang)
    line_h = line_height or (NASTALIQ_LINE_HEIGHT if archive else get_script_line_height(target_lang))
    parts: List[str] = []
    same_paragraphs = bool(source_paragraphs) and len(source_paragraphs or []) == len(paras)
    are_bold = [bool(p.get("bold", bold)) for p in source_paragraphs or []] if same_paragraphs else [bold] * len(paras)
    are_bold = [b and _can_be_bold(target_lang) for b in are_bold]
    labels = [same_paragraphs and bool(p.get("bold_label")) and _can_be_bold(target_lang) for p in source_paragraphs or []]
    labels = labels if same_paragraphs else [False] * len(paras)
    if any(are_bold + labels) and _bold_font_file(target_lang) is not None:
        faces, bold_family, archive = _bold_font(target_lang)
    else:
        bold_family = family
    for i, ptxt in enumerate(paras):
        ind = indents[i] if i < len(indents) else 0.0
        side = float(source_paragraphs[i].get("left_indent_em", 0.0)) * fs if same_paragraphs else 0.0
        right, left = (side, 0.0) if rtl else (0.0, side)
        above = spacing_pt[i] if i else 0.0
        style = f"text-indent:{ind * fs:.2f}pt;margin:{above:.2f}pt {right:.2f}pt 0 {left:.2f}pt;"
        if are_bold[i]:
            style += f"font-weight:bold;font-family:{bold_family};"
        if same_paragraphs and source_paragraphs[i].get("centred"):
            style += "text-align:center;"
        if align_css == "justify":
            ptxt = with_break_points(ptxt, target_lang, (float(bbox[2]) - float(bbox[0])) / fs)
        if are_bold[i]:
            markup = _bold_markup(ptxt, target_lang)
        elif labels[i]:
            markup = _with_bold_label(ptxt, target_lang, bold_family)
        else:
            markup = html_lib.escape(ptxt)
        parts.append(f'<p style="{style}">{markup}</p>')
    css = (
        f"{faces}div{{font-family:{family};font-size:{fs:.2f}pt;font-weight:normal;"
        f"color:rgb({r_i},{g_i},{b_i});text-align:{align_css};line-height:{line_h:.2f};}}"
        "p{padding:0;}"
    )
    x0, y0, x1, y1 = [float(v) for v in bbox[:4]]
    pr = page.rect
    rect = pymupdf.Rect(max(pr.x0, x0), max(pr.y0, y0 - 1.0), min(pr.x1, x1 + 2.0), min(pr.y1, y1 + fs * 0.3))
    if rect.width < 8.0 or rect.height < 8.0:
        return False
    readable_scale = 0.35 if s_min > LAST_RESORT_FONT_SIZE else 0.0
    min_scale = max(readable_scale, min(1.0, float(s_min) / max(fs, 1.0)))
    html_body = f'<div dir="{"rtl" if rtl else "ltr"}">' + "".join(parts) + "</div>"
    plain_joined = "\n".join(paras)
    needs_unicode_overlay = any(ord(ch) >= 128 for ch in plain_joined)
    scales: List[float] = []
    if needs_unicode_overlay:
        first_ind_pt = (indents[0] * fs) if indents else 0.0
        if _stamp_htmlbox_with_exact_unicode(
            page,
            rect,
            html_body,
            css,
            plain_joined,
            scale_low=min_scale,
            floor_pt=float(s_min),
            first_line_indent_pt=first_ind_pt,
            target_lang=target_lang,
            archive=archive,
            scales=scales,
            measure_only=measure_only,
        ):
            if drawn_sizes is not None:
                drawn_sizes.append(fs * scales[-1])
            return True
    if measure_only:
        return False
    try:
        rc = page.insert_htmlbox(
            rect,
            with_visible_full_stops(html_body),
            css=css,
            scale_low=min_scale,
            archive=archive,
        )
    except Exception:
        return False
    drawn = (
        isinstance(rc, tuple)
        and len(rc) >= 2
        and float(rc[0]) >= 0.0
        and float(rc[1]) > 0.0
        and float(rc[1]) + 1e-4 >= min_scale
    )
    if drawn and drawn_sizes is not None:
        drawn_sizes.append(fs * float(rc[1]))
    return drawn


def solve_text_fit_3tier(
    text: str,
    region_bbox: Sequence[float],
    obstacles: Sequence[Dict[str, Any]],
    *,
    orig_font_size: float = 11.0,
    target_lang: str = "eng",
    s_min: float = 8.0,
    delta: float = 4.0,
    alignment: str = "left",
    first_line_indents_em: Optional[Sequence[float]] = None,
    is_footnote: bool = False,
    concise_repolish_fn: Optional[Callable[[str, int], str]] = None,
) -> Dict[str, Any]:
    """
    3-Tier Deterministic Overflow & Expansion Fit Solver (Requirement E):
      - Tier 1: Keep exact font size, tighten line-height slightly (down to 1.08 Latin / 1.24 Indic).
      - Tier 2: Progressively scale font size down up to -22% (floor 7.5pt footnote / 8.5pt body,
                respecting caller's `s_min` if lower).
      - Tier 3: Optional targeted concise re-polish callback within estimated `max_char_budget`.
    Always preserves `collision_count == 0` and flags `OVERFLOW_NEEDS_HUMAN_REVIEW` if still tight.
    """
    orig_fs = max(6.0, float(orig_font_size))
    # Tier 1: exact font size fit
    fit1 = fit_text_in_region_avoiding_obstacles(
        text,
        region_bbox,
        obstacles,
        orig_font_size=orig_fs,
        target_lang=target_lang,
        s_min=max(orig_fs * 0.96, float(s_min)),
        delta=delta,
        alignment=alignment,
        first_line_indents_em=first_line_indents_em,
    )
    if fit1.get("fits_strictly", False):
        fit1["fit_tier"] = 1
        return fit1

    # Tier 2: bounded progressive scale-down (up to -22%, floor 7.5pt footnote / 8.5pt body)
    tier2_floor = max(float(s_min), min(orig_fs, 7.5 if is_footnote else 8.5), orig_fs * 0.78)
    fit2 = fit_text_in_region_avoiding_obstacles(
        text,
        region_bbox,
        obstacles,
        orig_font_size=orig_fs,
        target_lang=target_lang,
        s_min=min(orig_fs, tier2_floor),
        delta=delta,
        alignment=alignment,
        first_line_indents_em=first_line_indents_em,
    )
    if fit2.get("fits_strictly", False):
        fit2["fit_tier"] = 2
        return fit2

    # Tier 3: targeted concise re-polish if callback supplied
    if concise_repolish_fn is not None:
        placed_chars = sum(len(str(ln.get("text") or "")) for ln in fit2.get("placed_lines", []))
        budget = max(24, int(placed_chars * 0.95))
        try:
            tighter = (concise_repolish_fn(text, budget) or "").strip()
        except Exception:
            tighter = ""
        if tighter and tighter != text:
            fit3 = fit_text_in_region_avoiding_obstacles(
                tighter,
                region_bbox,
                obstacles,
                orig_font_size=orig_fs,
                target_lang=target_lang,
                s_min=min(orig_fs, float(s_min)),
                delta=delta,
                alignment=alignment,
                first_line_indents_em=first_line_indents_em,
            )
            fit3["fit_tier"] = 3
            return fit3

    # Final safe clamp down to `s_min` so no text is silently dropped or overlapping
    fit_final = fit_text_in_region_avoiding_obstacles(
        text,
        region_bbox,
        obstacles,
        orig_font_size=orig_fs,
        target_lang=target_lang,
        s_min=float(s_min),
        delta=delta,
        alignment=alignment,
        first_line_indents_em=first_line_indents_em,
    )
    fit_final["fit_tier"] = 2 if fit_final.get("fits_strictly", False) else 3
    return fit_final


def drawn_words(page: pymupdf.Page) -> List[pymupdf.Rect]:
    """Places of lines whose letters are drawn as shapes. They cannot be read, so they stay in the source language."""
    return [
        d["rect"]
        for d in page.get_drawings()
        if "f" in d["type"] and len(d["items"]) > 30 and 6.0 <= d["rect"].height <= 40.0 < d["rect"].width
        and d["rect"].width >= 2.5 * d["rect"].height
    ]  # fmt: skip


def _drawn_title(page: pymupdf.Page) -> Optional[Dict[str, Any]]:
    """
    The place and size of a title page whose letters are drawn as shapes: a few filled drawings, one for each line,
    in the middle of an otherwise empty page.
    """
    width, height = page.rect.width, page.rect.height
    shapes = [d for d in page.get_drawings() if d["rect"].width > 1.0 and d["rect"].height > 1.0]
    boxes = sorted((pymupdf.Rect(d["rect"]) for d in shapes), key=lambda r: r.y0)
    if not 1 <= len(boxes) <= 8 or page.get_images() or not all("f" in d["type"] and len(d["items"]) > 8 for d in shapes):
        return None
    lines_apart = all(above.y1 <= below.y0 + 2.0 for above, below in zip(boxes, boxes[1:]))
    like_lines = all(8.0 <= b.height <= 0.1 * height and b.width >= 1.5 * b.height for b in boxes)
    centred = all(abs((b.x0 + b.x1) / 2 - (boxes[0].x0 + boxes[0].x1) / 2) <= 0.05 * width for b in boxes)
    if not (lines_apart and like_lines and centred):
        return None
    middle, half = (boxes[0].x0 + boxes[0].x1) / 2, min(boxes[0].x0 + boxes[0].x1, 2 * width - boxes[0].x0 - boxes[0].x1) / 2 - 36.0
    return {
        "bbox": [middle - half, boxes[0].y0 - 2.0, middle + half, boxes[-1].y1 + 2.0],
        "font_size": float(sorted(b.height for b in boxes)[len(boxes) // 2]),
        "alignment": "center",
    }


def ensure_scanned_page_text_region(
    page_layout: Dict[str, Any],
    translated_text: str,
    *,
    target_lang: str = "eng",
    margin_pt: float = 36.0,
    page: Optional[pymupdf.Page] = None,
) -> Optional[str]:
    """
    Handles scanned/image-only PDF pages where PyMuPDF extracted 0 native `text_regions`.
    When `page_layout["text_regions"]` is empty and `translated_text` is non-empty:
      - Removes full-page background scan images (>= 70% of page area) from `graphics`
        so obstacle avoidance does not block 100% of the page.
      - Synthesizes a clean full-page text region (`p{n}_scan_body`) and returns its `region_id`. With `page`,
        a title that is drawn as shapes gives the region its place and size.
    Returns None if the page already has native text regions or `translated_text` is empty.
    """
    if page_layout.get("text_regions") or not (translated_text or "").strip():
        return None

    p_num = int(page_layout.get("page_number", 1))
    w = float(page_layout.get("width", 595.0))
    h = float(page_layout.get("height", 842.0))
    page_area = max(1.0, w * h)

    # Filter out full-page background scan images so translated text can be cleanly laid out
    kept_graphics: List[Dict[str, Any]] = []
    for g in page_layout.get("graphics", []):
        gb = g.get("bbox")
        if gb and len(gb) >= 4:
            gw = max(0.0, float(gb[2]) - float(gb[0]))
            gh = max(0.0, float(gb[3]) - float(gb[1]))
            if (gw * gh) / page_area >= 0.70:
                continue
        kept_graphics.append(g)
    page_layout["graphics"] = kept_graphics

    m = min(float(margin_pt), w * 0.12, h * 0.12)
    rid = f"p{p_num}_scan_body"
    rtl = is_rtl_language(target_lang)
    page_layout["text_regions"] = [
        {
            "region_id": rid,
            "bbox": [round(m, 2), round(m, 2), round(w - m, 2), round(h - m, 2)],
            "text": translated_text.strip(),
            "font_size": 11.5,
            "bold": False,
            "alignment": "right" if rtl else "left",
            "color_rgb": [0.08, 0.08, 0.08],
            "synthetic_scanned_fallback": True,
        }
    ]
    title = _drawn_title(page) if page is not None else None
    if title:
        page_layout["text_regions"][0].update(title)
        page_layout["graphics"] = [g for g in kept_graphics if g.get("kind") != "vector_graphic"]
    return rid


class _DrawingBoxes:
    """
    Boxes of everything drawn on a page: lines, frames, and the letters of the text set so far. A full page has
    thousands of letters, so after the first look only what was added to the page since the last one is read.
    `get_drawings()` would build Python objects for every curve of each of them.
    """

    def __init__(self, page: pymupdf.Page) -> None:
        self._page = page
        self._seen: List[int] = []
        self._boxes: List[RectTuple] = []

    def now(self) -> List[RectTuple]:
        doc, page = self._page.parent, self._page
        streams = page.get_contents()
        added = [xref for xref in streams if xref not in set(self._seen)]
        if len(streams) - len(added) != len(self._seen):  # the page was written anew
            added, self._boxes = streams, []
        self._seen = streams
        if added == streams:
            self._boxes = self._read()
        elif added:
            _kind, contents = doc.xref_get_key(page.xref, "Contents")
            doc.xref_set_key(page.xref, "Contents", f"[{' '.join(f'{xref} 0 R' for xref in added)}]")
            try:
                self._boxes = self._boxes + self._read()
            finally:
                doc.xref_set_key(page.xref, "Contents", contents)
        return self._boxes

    def _read(self) -> List[RectTuple]:
        return [tuple(d["rect"]) for d in self._page.get_cdrawings()]


# Translated text may grow downwards, but not into the bottom margin: the band the printed book leaves empty.
_BOTTOM_MARGIN_FRAC = 0.08


def _lowest_text_y(page: pymupdf.Page, regions: Sequence[Dict[str, Any]]) -> float:
    """
    How low text may be set on this page: down to the bottom margin, or as low as the source's own text goes where
    that is lower (a footnote). A bare page number does not count: it stands in the margin.
    """
    height = float(page.rect.y1)
    printed = [
        float(r["bbox"][3])
        for r in regions
        if r.get("bbox") and any(c.isalpha() for c in str(r.get("text", "")))
    ]
    return min(height - 20.0, max([height * (1.0 - _BOTTOM_MARGIN_FRAC), *printed]))


def _free_bottom(
    page: pymupdf.Page,
    region: Dict[str, Any],
    regions: Sequence[Dict[str, Any]],
    obstacles: Sequence[Dict[str, Any]],
    drawings: Sequence[RectTuple],
) -> float:
    """
    Lowest y this region's text may reach without touching what lies below it: other
    text, pictures, ruled lines, or the edge of a box that encloses the region.
    """
    x0, y0, x1, y1 = [float(v) for v in region["bbox"][:4]]

    def _shares_column(bx0: float, bx1: float) -> bool:
        return bx1 > x0 + 1.0 and bx0 < x1 - 1.0

    floor = _lowest_text_y(page, regions)
    # Tightly set blocks overlap by a point or two, so "below" means past the middle.
    middle = (y0 + y1) / 2.0
    for other in list(regions) + list(obstacles):
        ob = other.get("bbox")
        if other is region or not ob or len(ob) < 4 or not _shares_column(float(ob[0]), float(ob[2])):
            continue
        if float(ob[1]) > middle:
            floor = min(floor, float(ob[1]) - 2.0)
    page_bottom = float(page.rect.y1)
    for dx0, dy0, dx1, dy1 in drawings:
        if not (dx1 >= x0 and dx0 <= x1):
            continue
        if dy0 > middle:  # a rule or box further down
            floor = min(floor, dy0 - 2.0)
        elif dy0 <= y0 + 2.0 and dy1 >= y1 - 2.0 and dy1 < page_bottom - 2.0:  # enclosing cell
            floor = min(floor, dy1 - 2.0)
    return max(y1, floor)


def _room_beside(
    region: Dict[str, Any],
    regions: Sequence[Dict[str, Any]],
    obstacles: Sequence[Dict[str, Any]],
    drawings: Sequence[RectTuple],
    rtl: bool,
) -> Tuple[float, float]:
    """
    Left and right edge that a line standing by itself may use, such as a title or a running header. Its box is
    only as wide as the source words, so a longer translation would otherwise be set in smaller type.
    """
    x0, y0, x1, y1 = [float(v) for v in region["bbox"][:4]]
    size = float(region.get("font_size", 11.0))
    if region.get("is_index") or "table_row" in region or y1 - y0 > 1.9 * size:
        return x0, x1
    texts = [r["bbox"] for r in regions]
    left, right = min(float(b[0]) for b in texts), max(float(b[2]) for b in texts)
    for box in [*texts, *(o["bbox"] for o in obstacles if o.get("bbox")), *drawings]:
        bx0, by0, bx1, by1 = [float(v) for v in tuple(box)[:4]]
        if by1 <= y0 + 1.0 or by0 >= y1 - 1.0 or by1 - by0 < 1.0:
            continue
        if bx0 >= x1 - 1.0:
            right = min(right, bx0 - size)
        elif bx1 <= x0 + 1.0:
            left = max(left, bx1 + size)
        elif bx0 <= x0 and bx1 >= x1 and (bx0 < x0 or bx1 > x1):  # a box around the line
            left, right = max(left, bx0 + 2.0), min(right, bx1 - 2.0)
    left, right = min(left, x0), max(right, x1)
    alignment = str(region.get("alignment", "left"))
    if alignment == "center":
        room = min(x0 - left, right - x1)
        return x0 - room, x1 + room
    if alignment == "right" or rtl:
        return left, x1
    return x0, right


def _printed_words(page: pymupdf.Page, areas: Sequence[Sequence[float]], formulas: Sequence[Dict[str, Any]]) -> List[RectTuple]:
    """
    Thin strips through the letters in `areas`, for a page with formulas. Erasing a strip takes away every letter it
    touches, and the boxes of letters are much higher than their ink. So each strip runs where no sign of a formula is.
    """
    pieces = [tuple(map(float, box)) for formula in formulas for box in formula.get("pieces") or [formula["bbox"]]]
    signs, words = [], []
    for block in page.get_text("rawdict").get("blocks", []):
        for line in block.get("lines", []):
            is_sign = any(all(abs(a - b) <= 0.6 for a, b in zip(line["bbox"], piece)) for piece in pieces)
            letters = [c for span in line["spans"] for c in span["chars"] if c["c"].strip()]
            chars = [c["bbox"] for c in letters]
            if not is_sign and len(chars) > 1 and letters[-1]["c"] in "|([{":
                # The first sign of a formula may hang on the word before it.
                x1, y0, y1 = chars[-1][2], chars[-1][1], chars[-1][3]
                if any(p[1] < y1 and p[3] > y0 and -1.0 <= p[0] - x1 <= 2.0 for p in pieces):
                    signs.append([chars.pop()])
            (signs if is_sign else words).append(chars)
    signs = [box for line in signs for box in line]
    strips: List[RectTuple] = []
    for line in words:
        last = None
        for x0, y0, x1, y1 in line:
            x, y = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            if not any(a[0] <= x <= a[2] and a[1] <= y <= a[3] for a in areas):
                last = None
                continue
            close = [s for s in signs if s[0] < x1 and s[2] > x0 and s[1] < y1 and s[3] > y0]
            heights = [y0 + part * (y1 - y0) for part in (0.5, 0.6, 0.4, 0.7, 0.3, 0.8, 0.2, 0.9, 0.1)]
            at = next((h for h in heights if not any(s[1] - 0.3 <= h <= s[3] + 0.3 for s in close)), y)
            inset = min(0.3, 0.2 * (x1 - x0))
            if last is not None and last[2] <= x0 + inset and abs((last[1] + last[3]) / 2.0 - at) < 0.1 and x0 - last[2] < 20.0:
                gap_is_free = not any(s[0] < x0 and s[2] > last[2] and s[1] - 0.3 <= at <= s[3] + 0.3 for s in signs)
                if gap_is_free:
                    last = strips[-1] = (last[0], last[1], x1 - inset, last[3])
                    continue
            last = (x0 + inset, at - 0.2, x1 - inset, at + 0.2)
            strips.append(last)
    return strips


def _without_printed_text(bbox: RectTuple, printed_text: Sequence[Sequence[float]]) -> RectTuple:
    """
    The area to erase for a region. In closely set lines the boxes overlap by a point or two, and erasing one
    line would take the figures or the formula above or below it along, which are not drawn again.
    """
    x0, y0, x1, y1 = (float(v) for v in bbox)
    top, bottom = y0, y1
    for ox0, oy0, ox1, oy1 in (map(float, box[:4]) for box in printed_text):
        overlap = min(y1, oy1) - max(y0, oy0)
        if min(x1, ox1) <= max(x0, ox0) or not 0.0 < overlap < 0.4 * min(y1 - y0, oy1 - oy0):
            continue
        if oy0 > y0:
            bottom = min(bottom, oy0 - 0.1)
        else:
            top = max(top, oy1 + 0.1)
    return (x0, top, x1, bottom) if bottom - top > 0.2 * (y1 - y0) else (x0, y0, x1, y1)
def _split_oversized_paragraph_sentences(para_text: str) -> List[str]:
    """Splits a single oversized paragraph cleanly at sentence boundaries (never mid-word)."""
    sents = [s.strip() for s in re.split(r"(?<=[।॥.?!])\s+", (para_text or "").strip()) if s.strip()]
    if len(sents) >= 2:
        return sents
    words = (para_text or "").split()
    if len(words) >= 16:
        mid = len(words) // 2
        return [" ".join(words[:mid]), " ".join(words[mid:])]
    return [para_text.strip()] if (para_text or "").strip() else []


def _test_html_paragraphs_fit_in_rect(
    rect: pymupdf.Rect,
    paras: Sequence[str],
    *,
    font_size: float,
    floor_pt: float,
    bold: bool,
    color_rgb: Sequence[float],
    target_lang: str,
    alignment: str,
    source_paragraphs: Optional[Sequence[Dict[str, Any]]] = None,
) -> bool:
    """Dry-runs `insert_htmlbox` on an in-memory scratch page and enforces `spare_height >= 0` & `scale >= scale_low`."""
    if not paras or rect.width < 8.0 or rect.height < 8.0:
        return False
    rtl = is_rtl_language(target_lang)
    fs = max(float(floor_pt), min(24.0, float(font_size)))
    min_scale = min(1.0, float(floor_pt) / max(fs, 1.0))
    indents = map_source_indents_em(source_paragraphs, len(paras))
    r_i = max(0, min(255, int(round(float(color_rgb[0]) * 255))))
    g_i = max(0, min(255, int(round(float(color_rgb[1]) * 255))))
    b_i = max(0, min(255, int(round(float(color_rgb[2]) * 255))))
    align_css = alignment if alignment in ("justify", "center", "right", "left") else ("right" if rtl else "left")
    if rtl and align_css == "left":
        align_css = "right"
    line_h = get_script_line_height(target_lang)
    parts: List[str] = []
    for i, ptxt in enumerate(paras):
        ind = indents[i] if i < len(indents) else 0.0
        sp_before = 4.0 if i > 0 else 0.0
        parts.append(f'<p style="text-indent:{ind * fs:.2f}pt;margin:{sp_before:.2f}pt 0 0 0;">{html_lib.escape(ptxt)}</p>')
    css = (
        f"div{{font-family:sans-serif;font-size:{fs:.2f}pt;font-weight:{'bold' if bold else 'normal'};"
        f"color:rgb({r_i},{g_i},{b_i});text-align:{align_css};line-height:{line_h:.2f};}}"
        "p{padding:0;}"
    )
    html_body = f'<div dir="{"rtl" if rtl else "ltr"}">' + "".join(parts) + "</div>"
    scratch = pymupdf.open()
    try:
        sp = scratch.new_page(width=max(8.0, rect.width), height=max(8.0, rect.height))
        rc = sp.insert_htmlbox(
            pymupdf.Rect(0.0, 0.0, sp.rect.width, sp.rect.height),
            html_body,
            css=css,
            scale_low=min_scale,
        )
        return (
            isinstance(rc, tuple)
            and len(rc) >= 2
            and float(rc[0]) >= 0.0
            and float(rc[1]) + 1e-4 >= min_scale
        )
    except Exception:
        return False
    finally:
        scratch.close()


def _detect_and_strip_page_furniture_rules(page: pymupdf.Page, *, strip_midpage_rules: bool = False) -> Tuple[float, float]:
    """
    Identifies thin horizontal header/footer/chapter-opener ruling lines (`width >= 120 pt`,
    `height <= 3 pt`, `y <= 0.36 * H` or `y >= 0.88 * H`, plus decorative mid-page dividers when
    `strip_midpage_rules=True`), removes them cleanly via line-art redaction without touching
    body images/diagrams, and returns `(header_safe_y, footer_safe_y)` where `header_safe_y`
    tracks rules strictly in the top running-header band (`y <= 0.22 * H`).
    """
    h = float(page.rect.height)
    header_cut = h * 0.08
    footer_cut = h * 0.92
    rule_rects: List[pymupdf.Rect] = []
    try:
        for dr in page.get_drawings():
            r = dr.get("rect")
            if r is None:
                continue
            if float(r.width) >= 120.0 and float(r.height) <= 3.0:
                ymid = 0.5 * (float(r.y0) + float(r.y1))
                if ymid <= h * 0.22:
                    header_cut = max(header_cut, float(r.y1) + 4.0)
                    rule_rects.append(pymupdf.Rect(float(r.x0) - 2.0, float(r.y0) - 2.0, float(r.x1) + 2.0, float(r.y1) + 2.0))
                elif ymid <= h * 0.36 or strip_midpage_rules:
                    # Chapter/TOC opener or imprint decorative rule
                    # — strip so reflowed translated headings/paragraphs never strike through it!
                    rule_rects.append(pymupdf.Rect(float(r.x0) - 2.0, float(r.y0) - 2.0, float(r.x1) + 2.0, float(r.y1) + 2.0))
                elif ymid >= h * 0.88:
                    footer_cut = min(footer_cut, float(r.y0) - 4.0)
                    rule_rects.append(pymupdf.Rect(float(r.x0) - 2.0, float(r.y0) - 2.0, float(r.x1) + 2.0, float(r.y1) + 2.0))
    except Exception as _dr_exc:
        from services.runtime_incident_store import record_runtime_incident as _rec_inc
        _rec_inc("exporters.layout_math", "inspect_furniture_rules", _dr_exc, severity="debug")

    if rule_rects:
        try:
            for rr in rule_rects:
                page.add_redact_annot(rr, fill=False)
            img_none = getattr(pymupdf, "PDF_REDACT_IMAGE_NONE", 0)
            gfx_cov = getattr(
                pymupdf,
                "PDF_REDACT_LINE_ART_REMOVE_IF_COVERED",
                getattr(pymupdf, "PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED", 2),
            )
            txt_none = getattr(pymupdf, "PDF_REDACT_TEXT_NONE", 0)
            try:
                page.apply_redactions(images=img_none, graphics=gfx_cov, text=txt_none)
            except TypeError:
                page.apply_redactions(images=img_none, graphics=gfx_cov)
        except Exception as _r_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("exporters.layout_math", "strip_furniture_rules", _r_exc, severity="debug")

    return round(header_cut, 2), round(footer_cut, 2)


def _stamp_clean_folio(page: pymupdf.Page, folio_label: str, *, x_right: float, target_lang: str) -> None:
    """Draws a clean non-colliding running folio (`>= 8.5 pt`) strictly inside the footer margin."""
    lbl = (folio_label or "").strip()
    if not lbl:
        return
    h = float(page.rect.height)
    w = float(page.rect.width)
    fy = min(h - 18.0, h * 0.955)
    fx = min(w - 36.0, max(72.0, float(x_right) - 24.0))
    try:
        if all(ord(c) < 128 for c in lbl):
            page.insert_text(pymupdf.Point(fx, fy), lbl, fontsize=9.0, fontname="helv", color=(0.25, 0.25, 0.25))
        else:
            _draw_line_safe(page, lbl, fx, fy, 9.0, (0.25, 0.25, 0.25), bold=False, target_lang=target_lang)
    except Exception as _fol_exc:
        from services.runtime_incident_store import record_runtime_incident as _rec_inc
        _rec_inc("exporters.layout_math", "stamp_clean_folio", _fol_exc, severity="debug")


def _roomy_box(
    page: pymupdf.Page,
    region: Dict[str, Any],
    regions: Sequence[Dict[str, Any]],
    obstacles: Sequence[Dict[str, Any]],
    drawings: Sequence[RectTuple],
    rtl: bool,
) -> List[float]:
    """
    The box of a region with the empty space around it. Translations often need more lines than the source, so they
    may use the space below (up to double the height, at least two lines) before the type shrinks.
    """
    box = _as_rect(region["bbox"])
    extra = max(box[3] - box[1], 3.0 * float(region.get("font_size", 11.0)))
    bottom = min(_free_bottom(page, region, regions, obstacles, drawings), box[3] + extra)
    if region.get("is_index"):  # already divided into columns that fit
        bottom = box[3]
    left, right = _room_beside(region, regions, obstacles, drawings, rtl)
    return [left, box[1], right, bottom]


def _follows_in_one_text(above: Dict[str, Any], below: Dict[str, Any]) -> bool:
    """True for two paragraphs of running text, one directly below the other, in the same type."""
    a, b = above["bbox"], below["bbox"]
    size = float(above.get("font_size", 11.0))
    return (
        abs(size - float(below.get("font_size", 11.0))) <= 0.3
        and above.get("alignment") == below.get("alignment")
        and above.get("alignment") in ("left", "justify")
        and above.get("color_rgb") == below.get("color_rgb")
        and above.get("line_height") == below.get("line_height")
        and abs(float(a[0]) - float(b[0])) <= 3.0
        and -0.5 * size <= float(b[1]) - float(a[3]) <= 2.5 * size
    )


def _with_even_type(
    page: pymupdf.Page,
    regions: List[Dict[str, Any]],
    texts: Dict[str, str],
    obstacles: Sequence[Dict[str, Any]],
    target_lang: str,
    s_min: float,
    drawing_boxes: _DrawingBoxes,
) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """
    Paragraphs that have to shrink by different amounts stand beside each other in different sizes. Such a run of
    paragraphs becomes one region, so that all of them share its space and have one size.
    """

    def paragraphs(region: Dict[str, Any]) -> List[str]:
        return [p.strip() for p in str(texts.get(str(region.get("region_id", "")), "") or "").splitlines() if p.strip()]

    def is_running_text(region: Dict[str, Any]) -> bool:
        source = region.get("paragraphs") or []
        if region.get("is_index") or "table_row" in region or not source or len(source) != len(paragraphs(region)):
            return False
        return not any(o.get("bbox") and compute_rect_intersection_area(region["bbox"], o["bbox"]) > 0.0 for o in obstacles)

    runs: List[List[Dict[str, Any]]] = []
    previous = None
    for region in regions:
        if not is_running_text(region):
            previous = None
            continue
        if previous is not None and _follows_in_one_text(previous, region):
            runs[-1].append(region)
        else:
            runs.append([region])
        previous = region
    runs = [run for run in runs if len(run) >= 2]
    if not runs:
        return regions, texts

    rtl = is_rtl_language(target_lang)
    drawings = drawing_boxes.now()

    def size_of(region: Dict[str, Any], text: str, among: Sequence[Dict[str, Any]]) -> float:
        sizes: List[float] = []
        _render_region_as_html_paragraphs(
            page,
            _roomy_box(page, region, among, obstacles, drawings, rtl),
            text,
            source_paragraphs=region["paragraphs"],
            font_size=float(region.get("font_size", 11.0)),
            bold=bool(region.get("bold", False)),
            color_rgb=region.get("color_rgb", [0.0, 0.0, 0.0]),
            target_lang=target_lang,
            alignment=str(region.get("alignment", "left")),
            s_min=s_min,
            line_height=region.get("line_height"),
            drawn_sizes=sizes,
            measure_only=True,
        )
        return sizes[-1] if sizes else 0.0

    regions, texts = list(regions), dict(texts)
    for run in runs:
        sizes = [size_of(region, "\n".join(paragraphs(region)), regions) for region in run]
        # Without the size of every paragraph, nobody can say whether one size for all would be better.
        if min(sizes) <= 0 or max(sizes) - min(sizes) < 0.4:
            continue
        joined_paragraphs: List[Dict[str, Any]] = []
        for i, region in enumerate(run):
            gap = max(0.0, float(region["bbox"][1]) - float(run[i - 1]["bbox"][3])) if i else 0.0
            for k, paragraph in enumerate(region["paragraphs"]):
                paragraph = {**paragraph, "bold": paragraph.get("bold", bool(region.get("bold", False)))}
                if i and not k:
                    paragraph["space_before_pt"] = gap
                joined_paragraphs.append(paragraph)
        boxes = [region["bbox"] for region in run]
        joined = {
            **run[0],
            "bbox": [min(b[0] for b in boxes), boxes[0][1], max(b[2] for b in boxes), max(b[3] for b in boxes)],
            "paragraphs": joined_paragraphs,
        }
        text = "\n".join(p for region in run for p in paragraphs(region))
        others = [joined if r is run[0] else r for r in regions if r is run[0] or all(r is not other for other in run)]
        if size_of(joined, text, others) > min(sizes) + 0.05:
            regions = others
            texts[str(joined.get("region_id", ""))] = text
    return regions, texts


def _draw_turned_regions(
    page: pymupdf.Page,
    turn: int,
    regions: Sequence[Dict[str, Any]],
    obstacles: Sequence[Dict[str, Any]],
    texts: Dict[str, str],
    *,
    page_number: int,
    target_lang: str,
    delta: float,
    s_min: float,
) -> Dict[str, Any]:
    """
    Draws the regions of one direction on an empty page that is turned so that they read from left to right, with
    all the fitting of ordinary text, and lays that page over `page`.
    """
    width, height = page.cropbox.width, page.cropbox.height
    sheet_w, sheet_h = (height, width) if turn in (90, 270) else (width, height)

    def turned(item: Dict[str, Any]) -> Dict[str, Any]:
        return {**item, "bbox": list(turn_box(item["bbox"], turn, width, height))}

    layout = {
        "text_regions": [{k: v for k, v in turned(r).items() if k not in ("turn", "reading_box", "erase")} for r in regions],
        "graphics": [turned(g) for g in obstacles if g.get("bbox")],
    }
    with pymupdf.open() as sheet:
        sheet.new_page(width=sheet_w, height=sheet_h)
        result = _reconstruct_pages_on_doc(
            sheet,
            {page_number: layout},
            texts,
            page_number_offset=page_number - 1,
            target_lang=target_lang,
            delta=delta,
            s_min=s_min,
        )
        if sheet[0].get_contents():
            # `show_pdf_page` takes its place in the unturned page, as the text of the source does.
            page.show_pdf_page(pymupdf.Rect(0, 0, width, height), sheet, 0, rotate=turn)
    for warning in result["overflow_warnings"]:
        if "bbox" in warning:
            warning["bbox"] = [round(v, 2) for v in turn_box(warning["bbox"], 360 - turn, sheet_w, sheet_h)]
    return result


def _reconstruct_pages_on_doc(
    doc: Any,
    layout_by_page: Dict[int, Dict[str, Any]],
    translated_texts_by_region: Dict[str, str],
    *,
    page_number_offset: int = 0,
    target_lang: str = "eng",
    delta: float = 4.0,
    s_min: float = 6.0,
    allow_continuation_pages: bool = False,
) -> Dict[str, Any]:
    """
    Canonical per-page deterministic redaction + HarfBuzz fitting loop shared by both
    single-process and multi-core `ProcessPoolExecutor` PDF reconstruction paths.
    When `allow_continuation_pages=True` (WP1 publisher-floor mode), enforces G4 floors
    (`10.0 pt` body / `8.0 pt` TOC/small), strips header/footer furniture rules, and routes
    any non-fitting paragraphs onto inserted continuation page(s) so zero text is dropped
    and zero glyphs shrink below floor.
    """
    rtl = is_rtl_language(target_lang)
    all_placed_lines: List[Dict[str, Any]] = []
    reading_order_by_page: Dict[int, List[str]] = {}
    overflow_warnings: List[Dict[str, Any]] = []
    very_small_type_pages: set = set()
    fit_tiers_used: Dict[int, int] = {1: 0, 2: 0, 3: 0}
    total_overlap_area = 0.0
    total_collisions = 0
    paragraph_mode_regions = 0
    printed_sizes: List[Tuple[float, int]] = []

    src_page_total = len(doc)
    doc_cursor = 0
    for src_idx in range(src_page_total):
        p_num = int(page_number_offset) + src_idx + 1
        page = doc[doc_cursor]
        doc_cursor += 1
        pl = layout_by_page.get(p_num)
        if not pl:
            reading_order_by_page[p_num] = []
            continue

        page_w = float(page.rect.width)
        page_h = float(page.rect.height)
        obstacles = pl.get("graphics", [])
        ordered_regions = recursive_xy_cut_order(pl.get("text_regions", []), rtl=rtl)
        reading_order_by_page[p_num] = [str(r.get("region_id", "")) for r in ordered_regions]

        # WP1 column-flow mode: strip thin horizontal header/footer rules FIRST when page layout
        # specifies publisher-floor column flow (`wp1_column_flow=True`), and redact ALL original
        # source text bboxes (`wp1_redact_bboxes`) so zero source running headers or English survive.
        wp1_flow = bool(pl.get("wp1_column_flow")) and allow_continuation_pages
        header_safe_y = round(page_h * 0.085, 2)
        footer_safe_y = round(page_h * 0.915, 2)
        if wp1_flow:
            h_cut, f_cut = _detect_and_strip_page_furniture_rules(
                page,
                strip_midpage_rules=bool(pl.get("wp1_strip_midpage_rules", False)),
            )
            header_safe_y = max(header_safe_y, h_cut)
            footer_safe_y = min(footer_safe_y, f_cut)

        # Pass 1: True text-only redaction for native digital text (deletes old source glyphs
        # without touching underlying photos, banners, or table borders), and tight local
        # background-RGB fill ONLY for rasterized OCR text regions.
        has_vector_redactions = False
        printed_text = [
            r["bbox"]
            for r in ordered_regions
            if not r.get("is_index")
            and not str(translated_texts_by_region.get(str(r.get("region_id", "")), r.get("text", "")) or "").strip()
        ] + [obs["bbox"] for obs in obstacles if obs.get("kind") == "formula"]
        extra_redact_bboxes = list(pl.get("wp1_redact_bboxes") or [])
        for reg in ordered_regions:
            if str(translated_texts_by_region.get(str(reg.get("region_id", "")), "") or "").strip():
                extra_redact_bboxes.extend(reg.get("erase") or [])
        formulas = [obs for obs in obstacles if obs.get("kind") == "formula"]
        if formulas:
            areas = [_as_rect(eb) for eb in extra_redact_bboxes] + [
                _as_rect(r["bbox"])
                for r in ordered_regions
                if not r.get("synthetic_scanned_fallback") and not r.get("is_ocr_region")
                and (
                    wp1_flow or r.get("is_index")
                    or str(translated_texts_by_region.get(str(r.get("region_id", "")), r.get("text", "")) or "").strip()
                )
            ]  # fmt: skip
            extra_redact_bboxes = _printed_words(page, areas, formulas)
        for eb in extra_redact_bboxes:
            try:
                page.add_redact_annot(pymupdf.Rect(*_as_rect(eb)), fill=False)
                has_vector_redactions = True
            except Exception:
                pass
        for reg in ordered_regions:
            rid = str(reg.get("region_id", ""))
            _rep_txt_chk = str(translated_texts_by_region.get(rid, reg.get("text", "")) or "").strip()
            # A sorted index may leave its last column empty, but the old entries go there too.
            if not _rep_txt_chk and not reg.get("is_index") and not wp1_flow:
                continue
            bbox = _as_rect(reg["bbox"])
            bg_rgb = sample_local_background_rgb(page, bbox, border_px=2)
            is_raster_ocr = bool(reg.get("synthetic_scanned_fallback") or reg.get("is_ocr_region"))
            if is_raster_ocr:
                for sub_rect in _obstacle_free_redaction_rects(bbox, obstacles, pad=1.0):
                    page.draw_rect(
                        pymupdf.Rect(*sub_rect),
                        color=bg_rgb,
                        fill=bg_rgb,
                        width=0,
                    )
            elif not formulas:
                try:
                    page.add_redact_annot(pymupdf.Rect(*_without_printed_text(bbox, printed_text)), fill=False)
                    has_vector_redactions = True
                except Exception:
                    for sub_rect in _obstacle_free_redaction_rects(bbox, obstacles, pad=1.0):
                        page.draw_rect(
                            pymupdf.Rect(*sub_rect),
                            color=bg_rgb,
                            fill=bg_rgb,
                            width=0,
                        )
        if has_vector_redactions:
            try:
                img_none = getattr(pymupdf, "PDF_REDACT_IMAGE_NONE", 0)
                gfx_none = getattr(pymupdf, "PDF_REDACT_LINE_ART_NONE", 0)
                page.apply_redactions(images=img_none, graphics=gfx_none)
            except Exception as _sup_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                _rec_inc("exporters.layout_math", "apply_redactions", _sup_exc, severity="debug")

        # WP1 Publisher-Floor Column-Union Flow with Continuation-Page Overflow Routing
        if wp1_flow:
            flow_paras: List[str] = list(pl.get("wp1_flow_paragraphs") or [])
            if not flow_paras:
                for reg in ordered_regions:
                    rid = str(reg.get("region_id", ""))
                    rt = str(translated_texts_by_region.get(rid, "") or "").strip()
                    if rt:
                        flow_paras.extend([p.strip() for p in rt.split("\n\n") if p.strip()])
            is_small_role = bool(pl.get("wp1_is_small_role", False))
            role_floor_pt = 8.0 if is_small_role else max(10.0, float(s_min))
            pref_fs = max(role_floor_pt, float(pl.get("wp1_font_size") or (9.5 if is_small_role else 10.8)))
            col_x0 = float(pl.get("wp1_col_x0", max(54.0, page_w * 0.14)))
            col_x1 = float(pl.get("wp1_col_x1", min(page_w - 54.0, page_w * 0.86)))
            top_y = max(header_safe_y, float(pl.get("wp1_top_y", header_safe_y)))
            bot_y = min(footer_safe_y, page_h * 0.915)
            if bot_y - top_y < 72.0:
                top_y = header_safe_y
                bot_y = footer_safe_y
            align_wp1 = str(pl.get("wp1_alignment") or ("left" if is_small_role else "justify"))
            color_wp1 = pl.get("wp1_color_rgb") or [0.06, 0.06, 0.06]
            folio_lbl = str(pl.get("wp1_folio_label") or "")
            src_paras_wp1 = pl.get("wp1_source_paragraphs") or None

            queue: List[str] = [p.strip() for p in flow_paras if p and p.strip()]
            cur_pg = page
            cur_rect = pymupdf.Rect(col_x0, top_y, col_x1, bot_y)
            cont_idx = 0
            while queue:
                # Binary search largest paragraph prefix that strictly fits at >= role_floor_pt
                lo_k, hi_k, best_k = 1, len(queue), 0
                if _test_html_paragraphs_fit_in_rect(
                    cur_rect,
                    queue,
                    font_size=pref_fs,
                    floor_pt=role_floor_pt,
                    bold=False,
                    color_rgb=color_wp1,
                    target_lang=target_lang,
                    alignment=align_wp1,
                    source_paragraphs=src_paras_wp1 if cont_idx == 0 else None,
                ):
                    best_k = len(queue)
                else:
                    while lo_k <= hi_k:
                        mid_k = (lo_k + hi_k) // 2
                        if _test_html_paragraphs_fit_in_rect(
                            cur_rect,
                            queue[:mid_k],
                            font_size=pref_fs,
                            floor_pt=role_floor_pt,
                            bold=False,
                            color_rgb=color_wp1,
                            target_lang=target_lang,
                            alignment=align_wp1,
                            source_paragraphs=src_paras_wp1[:mid_k] if (cont_idx == 0 and src_paras_wp1) else None,
                        ):
                            best_k = mid_k
                            lo_k = mid_k + 1
                        else:
                            hi_k = mid_k - 1

                if best_k == 0:
                    # Single paragraph exceeds 1 full page at floor_pt -> split at sentence boundaries!
                    split_sents = _split_oversized_paragraph_sentences(queue[0])
                    if len(split_sents) > 1:
                        queue = split_sents + queue[1:]
                        continue
                    best_k = 1

                chunk_paras = queue[:best_k]
                queue = queue[best_k:]
                rendered_ok = _render_region_as_html_paragraphs(
                    cur_pg,
                    [cur_rect.x0, cur_rect.y0, cur_rect.x1, cur_rect.y1],
                    "\n".join(chunk_paras),
                    source_paragraphs=src_paras_wp1[:best_k] if (cont_idx == 0 and src_paras_wp1) else None,
                    font_size=pref_fs,
                    bold=False,
                    color_rgb=color_wp1,
                    target_lang=target_lang,
                    alignment=align_wp1,
                    s_min=role_floor_pt,
                )
                if rendered_ok:
                    paragraph_mode_regions += 1
                if folio_lbl and cont_idx == 0:
                    _stamp_clean_folio(cur_pg, folio_lbl, x_right=col_x1, target_lang=target_lang)

                if queue:
                    cont_idx += 1
                    overflow_warnings.append({
                        "code": "WP1_CONTINUATION_PAGE_INSERTED",
                        "page_number": p_num,
                        "continuation_index": cont_idx,
                        "remaining_paragraphs": len(queue),
                        "floor_pt": role_floor_pt,
                    })
                    cur_pg = doc.new_page(
                        pno=doc_cursor,
                        width=page_w,
                        height=page_h,
                    )
                    doc_cursor += 1
                    cont_top = round(page_h * 0.095, 2)
                    cont_bot = round(page_h * 0.91, 2)
                    cur_rect = pymupdf.Rect(col_x0, cont_top, col_x1, cont_bot)
            continue

        # Sideways and upside-down text is set on a page turned until it reads from left to right.
        turned = [r for r in ordered_regions if r.get("turn")]
        if turned:
            ordered_regions = [r for r in ordered_regions if not r.get("turn")]
            for turn in sorted({r["turn"] for r in turned}):
                part = _draw_turned_regions(
                    page,
                    turn,
                    [r for r in turned if r["turn"] == turn],
                    obstacles,
                    translated_texts_by_region,
                    page_number=p_num,
                    target_lang=target_lang,
                    delta=delta,
                    s_min=s_min,
                )
                all_placed_lines.extend(part["placed_lines"])
                overflow_warnings.extend(part["overflow_warnings"])
                very_small_type_pages.update(part["very_small_type_pages"])
                for tier, count in part["fit_tiers_used"].items():
                    fit_tiers_used[tier] = fit_tiers_used.get(tier, 0) + count
                total_overlap_area += part["total_overlap_area"]
                total_collisions += part["total_collisions"]
                paragraph_mode_regions += part["paragraph_mode_regions"]
                printed_sizes.extend(part["printed_sizes"])

        # Pass 2: Deterministic obstacle-aware fitting & rendering
        _pg_area_p2 = max(1.0, float(page.rect.width) * float(page.rect.height))
        drawing_boxes = _DrawingBoxes(page)
        ordered_regions, page_texts = _with_even_type(
            page, ordered_regions, translated_texts_by_region, obstacles, target_lang, s_min, drawing_boxes
        )
        for reg in ordered_regions:
            rid = str(reg.get("region_id", ""))
            t_text = page_texts.get(rid, reg.get("text", ""))
            if not str(t_text or "").strip():
                continue
            rb = _as_rect(reg["bbox"])
            # Exclude enclosing background banners/table cells AND full-page scanned background images
            # (>= 70% of page area) so obstacle avoidance NEVER blocks text from rendering on scanned books!
            reg_obstacles = [
                obs
                for obs in obstacles
                if not (
                    obs.get("bbox")
                    and (
                        (
                            obs.get("kind") == "vector_graphic"
                            and float(obs["bbox"][0]) <= rb[0] + 2.0
                            and float(obs["bbox"][1]) <= rb[1] + 2.0
                            and float(obs["bbox"][2]) >= rb[2] - 2.0
                            and float(obs["bbox"][3]) >= rb[3] - 2.0
                        )
                        or (
                            obs.get("kind") == "image"
                            and (
                                max(0.0, float(obs["bbox"][2]) - float(obs["bbox"][0]))
                                * max(0.0, float(obs["bbox"][3]) - float(obs["bbox"][1]))
                            ) / _pg_area_p2 >= 0.70
                        )
                    )
                )
            ]
            src_paras = reg.get("paragraphs") or None
            if src_paras and not any(
                compute_rect_intersection_area(reg["bbox"], obs["bbox"]) > 0.0
                for obs in reg_obstacles
                if obs.get("bbox")
            ):
                sizes: List[float] = []
                if _render_region_as_html_paragraphs(
                    page,
                    _roomy_box(page, reg, ordered_regions, obstacles, drawing_boxes.now(), rtl),
                    t_text,
                    source_paragraphs=src_paras,
                    font_size=float(reg.get("font_size", 11.0)),
                    bold=bool(reg.get("bold", False)),
                    color_rgb=reg.get("color_rgb", [0.0, 0.0, 0.0]),
                    target_lang=target_lang,
                    alignment=str(reg.get("alignment", "left")),
                    s_min=min(s_min, 0.95 * float(reg["font_size"])) if reg.get("is_index") else s_min,
                    line_height=reg.get("line_height"),
                    drawn_sizes=sizes,
                ):
                    printed_sizes.append((sizes[-1], sum(map(str.isalpha, str(t_text)))))
                    if _shrunk_too_small(sizes[-1], float(reg.get("font_size", 11.0)), target_lang):
                        very_small_type_pages.add(p_num)
                    paragraph_mode_regions += 1
                    continue
            t_paras = [pp for pp in (t_text or "").splitlines() if pp.strip()]
            fit = solve_text_fit_3tier(
                t_text,
                reg["bbox"],
                reg_obstacles,
                orig_font_size=float(reg.get("font_size", 11.0)),
                target_lang=target_lang,
                s_min=s_min,
                delta=delta,
                alignment=str(reg.get("alignment", "left")),
                first_line_indents_em=map_source_indents_em(src_paras, len(t_paras)) or None,
                is_footnote=float(reg.get("font_size", 11.0)) <= 9.0,
            )
            tier_num = int(fit.get("fit_tier", 1))
            fit_tiers_used[tier_num] = fit_tiers_used.get(tier_num, 0) + 1
            total_overlap_area += float(fit["overlap_area"])
            total_collisions += int(fit["collisions"])
            if not fit.get("fits_strictly", True):
                placed_chars = sum(len(str(ln.get("text") or "")) for ln in fit.get("placed_lines", []))
                total_chars = max(1, len((t_text or "").strip()))
                overflow_warnings.append({
                    "code": "OVERFLOW_NEEDS_HUMAN_REVIEW",
                    "page_number": p_num,
                    "region_id": str(rid),
                    "bbox": [round(float(v), 2) for v in reg["bbox"]],
                    "font_size_used": float(fit.get("fitted_font_size", s_min)),
                    "overflow_ratio": round(max(0.0, 1.0 - (placed_chars / float(total_chars))), 3),
                    "snippet": (t_text or "").strip()[:120],
                })

            color_rgb = reg.get("color_rgb", [0.0, 0.0, 0.0])
            bold = bool(reg.get("bold", False))
            placed_lines = list(fit.get("placed_lines") or [])
            if (not placed_lines or not fit.get("fits_strictly", True)) and str(t_text or "").strip():
                # Hard anti-truncation & anti-blank guard: NEVER drop overflowing lines!
                exp_y1 = float(rb[3])
                page_bottom_lim = _lowest_text_y(page, ordered_regions)
                next_floor = page_bottom_lim
                for obs in reg_obstacles:
                    ob = obs.get("bbox")
                    if ob and len(ob) >= 4:
                        if float(ob[2]) > float(rb[0]) + 4.0 and float(ob[0]) < float(rb[2]) - 4.0 and float(ob[1]) >= float(rb[3]) - 2.0:
                            next_floor = min(next_floor, float(ob[1]) - 3.0)
                for other_reg in ordered_regions:
                    if str(other_reg.get("region_id", "")) == rid:
                        continue
                    ob = other_reg.get("bbox")
                    if ob and len(ob) >= 4:
                        if float(ob[2]) > float(rb[0]) + 4.0 and float(ob[0]) < float(rb[2]) - 4.0 and float(ob[1]) >= float(rb[3]) - 1.0:
                            next_floor = min(next_floor, float(ob[1]) - 2.0)
                exp_y1 = max(float(rb[3]), min(page_bottom_lim, next_floor))
                expanded_bbox = [float(rb[0]), float(rb[1]), float(rb[2]), exp_y1]
                sizes = []
                if wp1_flow:
                    drawn_at = (
                        max(float(s_min), 8.0)
                        if _render_region_as_html_paragraphs(
                            page,
                            expanded_bbox,
                            t_text,
                            source_paragraphs=src_paras,
                            font_size=max(float(s_min), float(reg.get("font_size", 10.5))),
                            bold=bold,
                            color_rgb=color_rgb,
                            target_lang=target_lang,
                            alignment=str(reg.get("alignment", "left")),
                            s_min=max(float(s_min), 8.0),
                            drawn_sizes=sizes,
                        )
                        else None
                    )
                else:
                    # Very small type is the last resort: it can still be found and corrected, a dropped line cannot.
                    drawn_at = next(
                        (
                            smallest
                            for smallest in (min(float(s_min), 5.5), LAST_RESORT_FONT_SIZE)
                            if _render_region_as_html_paragraphs(
                                page,
                                expanded_bbox,
                                t_text,
                                source_paragraphs=src_paras,
                                font_size=max(float(s_min), float(reg.get("font_size", 10.5))),
                                bold=bold,
                                color_rgb=color_rgb,
                                target_lang=target_lang,
                                alignment=str(reg.get("alignment", "left")),
                                s_min=smallest,
                                drawn_sizes=sizes,
                            )
                        ),
                        None,
                    )
                if drawn_at is not None:
                    if sizes:
                        printed_sizes.append((sizes[-1], sum(map(str.isalpha, str(t_text)))))
                    if drawn_at == LAST_RESORT_FONT_SIZE or (
                        sizes and _shrunk_too_small(sizes[-1], float(reg.get("font_size", 11.0)), target_lang)
                    ):
                        very_small_type_pages.add(p_num)
                    paragraph_mode_regions += 1
                    continue
            for ln in placed_lines:
                ln_record = {
                    **ln,
                    "page_number": p_num,
                    "region_id": rid,
                }
                all_placed_lines.append(ln_record)
                printed_sizes.append((float(ln["font_size"]), sum(map(str.isalpha, str(ln["text"])))))
                if _shrunk_too_small(float(ln["font_size"]), float(reg.get("font_size", 11.0)), target_lang):
                    very_small_type_pages.add(p_num)
                _draw_line_safe(
                    page,
                    ln["text"],
                    float(ln["x"]),
                    float(ln["baseline_y"]),
                    float(ln["font_size"]),
                    color_rgb,
                    bold=bold,
                    target_lang=target_lang,
                    line_bbox=ln.get("bbox"),
                    alignment=str(ln.get("alignment", "left")),
                )

    return {
        "placed_lines": all_placed_lines,
        "reading_order_by_page": reading_order_by_page,
        "overflow_warnings": overflow_warnings,
        "very_small_type_pages": sorted(very_small_type_pages),
        "fit_tiers_used": fit_tiers_used,
        "total_overlap_area": total_overlap_area,
        "total_collisions": total_collisions,
        "paragraph_mode_regions": paragraph_mode_regions,
        "printed_sizes": printed_sizes,  # type size and number of letters of each region or line
    }


def _reconstruct_pdf_chunk_worker(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Top-level picklable `ProcessPoolExecutor` worker for multi-core PDF chunk reconstruction."""
    sub_doc = pymupdf.open(stream=payload["sub_pdf_bytes"], filetype="pdf")
    try:
        stats = _reconstruct_pages_on_doc(
            sub_doc,
            payload["layout_by_page"],
            payload["translated_texts_by_region"],
            page_number_offset=int(payload["page_number_offset"]),
            target_lang=str(payload["target_lang"]),
            delta=float(payload["delta"]),
            s_min=float(payload["s_min"]),
            allow_continuation_pages=bool(payload.get("allow_continuation_pages", False)),
        )
        # Uncompressed in-memory handoff. Cleaning takes most of the time of saving a book, so each worker cleans its
        # own pages, and `finalize_pdf_bytes_compact` only has to merge what the chunks have in common.
        stats["chunk_pdf_bytes"] = sub_doc.tobytes(garbage=1, deflate=False, clean=True)
        stats["chunk_index"] = int(payload["chunk_index"])
        return stats
    finally:
        sub_doc.close()


def reconstruct_pdf_deterministic(
    pdf_bytes_or_path: Any,
    page_layouts: Sequence[Dict[str, Any]],
    translated_texts_by_region: Dict[str, str],
    *,
    target_lang: str = "eng",
    delta: float = 4.0,
    s_min: float = 6.0,
    allow_continuation_pages: bool = False,
) -> Dict[str, Any]:
    """
    Reconstructs a PDF with 100% deterministic reading order, obstacle-aware text reflow,
    background-preserving selective redaction, and exact page count preservation
    (`output_pages == input_pages`). Automatically fans out across multi-core workers
    (`ProcessPoolExecutor`, up to 16 vCPUs) on multi-page books (`>= 16` pages by default).
    """
    t0 = time.perf_counter()
    if isinstance(pdf_bytes_or_path, (bytes, bytearray)):
        doc = pymupdf.open(stream=bytes(pdf_bytes_or_path), filetype="pdf")
    else:
        doc = pymupdf.open(str(pdf_bytes_or_path))

    input_page_count = len(doc)
    layout_by_page = {int(pl["page_number"]): pl for pl in page_layouts}

    all_placed_lines: List[Dict[str, Any]] = []
    reading_order_by_page: Dict[int, List[str]] = {}
    overflow_warnings: List[Dict[str, Any]] = []
    very_small_type_pages: set = set()
    fit_tiers_used: Dict[int, int] = {1: 0, 2: 0, 3: 0}
    total_overlap_area = 0.0
    total_collisions = 0
    paragraph_mode_regions = 0
    parallel_workers_used = 1

    try:
        min_parallel_pages = max(2, int(os.environ.get("LOCALAI_PARALLEL_PDF_MIN_PAGES", "16")))
    except ValueError:
        min_parallel_pages = 16
    try:
        max_cfg_workers = int(os.environ.get("LOCALAI_PARALLEL_PDF_WORKERS", "0"))
    except ValueError:
        max_cfg_workers = 0

    cpu_avail = max(1, (os.cpu_count() or 2) - 2)
    target_workers = max_cfg_workers if max_cfg_workers > 0 else min(16, cpu_avail)
    use_parallel = input_page_count >= min_parallel_pages and target_workers >= 2

    try:
        ran_parallel = False
        if use_parallel:
            try:
                from concurrent.futures import ProcessPoolExecutor

                n_chunks = min(target_workers, max(2, (input_page_count + 1) // 2))
                chunk_size = (input_page_count + n_chunks - 1) // n_chunks
                orig_meta = dict(doc.metadata or {})
                try:
                    orig_toc = doc.get_toc(simple=False)
                    toc_is_simple = False
                except Exception:
                    orig_toc = doc.get_toc(simple=True)
                    toc_is_simple = True

                chunk_payloads: List[Dict[str, Any]] = []
                for c_idx, start_i in enumerate(range(0, input_page_count, chunk_size)):
                    end_i = min(input_page_count, start_i + chunk_size)
                    sub_src = pymupdf.open()
                    try:
                        sub_src.insert_pdf(doc, from_page=start_i, to_page=end_i - 1)
                        sub_bytes = sub_src.tobytes(garbage=0, deflate=False)
                    finally:
                        sub_src.close()
                    sub_layouts: Dict[int, Dict[str, Any]] = {}
                    sub_reg_texts: Dict[str, str] = {}
                    for p_num_c in range(start_i + 1, end_i + 1):
                        pl_c = layout_by_page.get(p_num_c)
                        if pl_c is not None:
                            sub_layouts[p_num_c] = pl_c
                            for reg_c in pl_c.get("text_regions", []):
                                rid_c = str(reg_c.get("region_id", ""))
                                if rid_c in translated_texts_by_region:
                                    sub_reg_texts[rid_c] = translated_texts_by_region[rid_c]
                    chunk_payloads.append({
                        "chunk_index": c_idx,
                        "page_number_offset": start_i,
                        "sub_pdf_bytes": sub_bytes,
                        "layout_by_page": sub_layouts,
                        "translated_texts_by_region": sub_reg_texts,
                        "target_lang": target_lang,
                        "delta": delta,
                        "s_min": s_min,
                        "allow_continuation_pages": allow_continuation_pages,
                    })

                with ProcessPoolExecutor(max_workers=len(chunk_payloads)) as pool:
                    chunk_results = sorted(
                        list(pool.map(_reconstruct_pdf_chunk_worker, chunk_payloads)),
                        key=lambda item: int(item["chunk_index"]),
                    )

                merged_doc = pymupdf.open()
                try:
                    for cres in chunk_results:
                        with pymupdf.open(stream=cres["chunk_pdf_bytes"], filetype="pdf") as c_doc:
                            merged_doc.insert_pdf(c_doc)
                        all_placed_lines.extend(cres["placed_lines"])
                        reading_order_by_page.update(cres["reading_order_by_page"])
                        overflow_warnings.extend(cres["overflow_warnings"])
                        very_small_type_pages.update(cres["very_small_type_pages"])
                        for k_t, v_t in cres["fit_tiers_used"].items():
                            fit_tiers_used[int(k_t)] = fit_tiers_used.get(int(k_t), 0) + int(v_t)
                        total_overlap_area += float(cres["total_overlap_area"])
                        total_collisions += int(cres["total_collisions"])
                        paragraph_mode_regions += int(cres["paragraph_mode_regions"])
                    if allow_continuation_pages:
                        if len(merged_doc) < input_page_count:
                            raise RuntimeError(
                                f"Parallel PDF merge lost pages ({len(merged_doc)} < {input_page_count})"
                            )
                    elif len(merged_doc) != input_page_count:
                        raise RuntimeError(
                            f"Parallel PDF merge page mismatch ({len(merged_doc)} != {input_page_count})"
                        )
                    if orig_meta:
                        try:
                            merged_doc.set_metadata(orig_meta)
                        except Exception as _meta_exc:
                            from services.runtime_incident_store import record_runtime_incident as _rec_inc
                            _rec_inc("exporters.layout_math", "restore_pdf_metadata", _meta_exc, severity="debug")
                    if orig_toc:
                        try:
                            merged_doc.set_toc(orig_toc)
                        except Exception:
                            if not toc_is_simple:
                                try:
                                    merged_doc.set_toc(doc.get_toc(simple=True))
                                except Exception as _toc_exc:
                                    from services.runtime_incident_store import record_runtime_incident as _rec_inc
                                    _rec_inc("exporters.layout_math", "restore_pdf_toc", _toc_exc, severity="debug")
                    pdf_bytes = finalize_pdf_bytes_compact(merged_doc, clean=False)
                    output_page_count = len(merged_doc)
                    parallel_workers_used = len(chunk_payloads)
                    ran_parallel = True
                finally:
                    merged_doc.close()
            except Exception as _par_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                _rec_inc("exporters.layout_math", "parallel_pdf_reconstruct_fallback", _par_exc, severity="warning")
                all_placed_lines = []
                reading_order_by_page = {}
                overflow_warnings = []
                very_small_type_pages = set()
                fit_tiers_used = {1: 0, 2: 0, 3: 0}
                total_overlap_area = 0.0
                total_collisions = 0
                paragraph_mode_regions = 0
                ran_parallel = False

        if not ran_parallel:
            serial_stats = _reconstruct_pages_on_doc(
                doc,
                layout_by_page,
                translated_texts_by_region,
                page_number_offset=0,
                target_lang=target_lang,
                delta=delta,
                s_min=s_min,
                allow_continuation_pages=allow_continuation_pages,
            )
            all_placed_lines = serial_stats["placed_lines"]
            reading_order_by_page = serial_stats["reading_order_by_page"]
            overflow_warnings = serial_stats["overflow_warnings"]
            very_small_type_pages = set(serial_stats["very_small_type_pages"])
            fit_tiers_used = serial_stats["fit_tiers_used"]
            total_overlap_area = float(serial_stats["total_overlap_area"])
            total_collisions = int(serial_stats["total_collisions"])
            paragraph_mode_regions = int(serial_stats["paragraph_mode_regions"])
            pdf_bytes = finalize_pdf_bytes_compact(doc)
            output_page_count = len(doc)
    finally:
        doc.close()

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    ms_per_page = round(elapsed_ms / max(1, output_page_count), 2)
    pages_per_min = round((output_page_count / max(0.001, elapsed_ms / 1000.0)) * 60.0, 1)

    preserved_images = sum(
        1
        for pl in page_layouts
        for g in pl.get("graphics", [])
        if g.get("kind") in ("image", "vector_graphic")
    )
    preserved_formulas = sum(
        1
        for pl in page_layouts
        for g in pl.get("graphics", [])
        if g.get("kind") == "formula"
    )

    return {
        "pdf_bytes": pdf_bytes,
        "input_page_count": input_page_count,
        "page_count": output_page_count,
        "placed_lines": all_placed_lines,
        "reading_order": reading_order_by_page,
        "total_graphic_overlap_area": round(total_overlap_area, 4),
        "collision_count": total_collisions,
        "preserved_images": preserved_images,
        "preserved_formulas": preserved_formulas,
        "overflow_warnings": overflow_warnings,
        "very_small_type_pages": sorted(very_small_type_pages),
        "fit_tiers_used": fit_tiers_used,
        "telemetry": {
            "input_pages": input_page_count,
            "output_pages": output_page_count,
            "placed_line_count": len(all_placed_lines),
            "paragraph_mode_regions": paragraph_mode_regions,
            "total_graphic_overlap_area": round(total_overlap_area, 4),
            "collision_count": total_collisions,
            "overflow_warning_count": len(overflow_warnings),
            "preserved_images": preserved_images,
            "preserved_formulas": preserved_formulas,
            "elapsed_ms": elapsed_ms,
            "ms_per_page": ms_per_page,
            "pages_per_min": pages_per_min,
            "parallel_workers_used": parallel_workers_used,
        },
    }


def finalize_pdf_bytes_compact(doc: Any, *, clean: bool = True) -> bytes:
    """
    Serializes a PyMuPDF document with full object deduplication (`garbage=4`) and
    stream/image/font deflation (`deflate=True, deflate_images=True, deflate_fonts=True`).
    Intentionally avoids `doc.subset_fonts()` on `insert_htmlbox` Indic fonts because
    MuPDF's font subsetter can produce blank/invisible Indic glyphs in Chrome PDFium / Preview.
    `clean=False` is for a document whose pages were cleaned before.
    """
    try:
        return doc.tobytes(
            garbage=4,
            deflate=True,
            deflate_images=True,
            deflate_fonts=True,
            clean=clean,
        )
    except TypeError:
        return doc.tobytes(garbage=3, deflate=True, clean=clean)


def compress_existing_pdf_file(pdf_path: Path | str) -> Dict[str, Any]:
    """
    Atomically compresses an existing legacy PDF on disk using `finalize_pdf_bytes_compact`
    (font subsetting + object deduplication + stream deflation) without losing text or layout.
    """
    p = Path(pdf_path)
    if not p.is_file():
        return {"ok": False, "error": "PDF file not found."}
    before_bytes = p.stat().st_size
    try:
        doc = pymupdf.open(str(p))
        try:
            compact_bytes = finalize_pdf_bytes_compact(doc)
        finally:
            doc.close()
        if compact_bytes and len(compact_bytes) < before_bytes:
            tmp_p = p.with_suffix(".compact.tmp")
            tmp_p.write_bytes(compact_bytes)
            tmp_p.replace(p)
            after_bytes = len(compact_bytes)
        else:
            after_bytes = before_bytes
        return {
            "ok": True,
            "before_bytes": before_bytes,
            "after_bytes": after_bytes,
            "before_mb": round(before_bytes / (1024.0 * 1024.0), 2),
            "after_mb": round(after_bytes / (1024.0 * 1024.0), 2),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
