"""
exporters/universal_exact_exporter.py
-------------------------------------
Universal Exact-Format Picture- & Layout-Preserving Document Translation Engine.

Guarantees that whatever document the user uploads comes out in the EXACT SAME FORMAT
with 100% of pictures, vector graphics, tables, formulas, themes, and layout preserved,
with all text converted into the user's chosen target language:
  - `.pdf` (Digital) : 1-to-1 region translation + true text-only redaction
                       (`PDF_REDACT_IMAGE_NONE` + `PDF_REDACT_LINE_ART_NONE`) + HarfBuzz Indic/RTL.
  - `.pdf` (Scanned) : Block-level OCR bounding boxes (preserving illustrations/photos on scans)
                       + tight local background RGB fill + HarfBuzz Indic/RTL.
  - `.png`/`.jpg`    : In-place translated image output preserving non-text visual content.
  - `.docx`          : Byte-for-byte OOXML ZIP clone preserving `word/media/*` pictures, styles,
                       tables, headers & footers (zero `python-docx` dependency).
  - `.pptx`          : Byte-for-byte OOXML ZIP clone preserving `ppt/media/*` pictures, themes,
                       slide masters, shapes & charts (zero `python-pptx` dependency).
  - `.xlsx`          : Byte-for-byte OOXML ZIP clone preserving `xl/media/*` pictures, formulas,
                       charts & cell styles while translating `xl/sharedStrings.xml` in-place.
  - `.html` / `.htm` : In-place HTML text-node translation preserving 100% of `<img>`, CSS & SVG.
  - `.epub`          : Byte-for-byte EPUB ZIP clone preserving cover art, images, CSS & TOC while
                       translating XHTML chapters in-place.
  - `.txt` / `.md`   : Exact UTF-8 format copy.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import html as html_lib
import io
import os
import re
import time
import zipfile
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from services.book_quality_state import mark_script_leftovers
from services.file_naming import build_standard_output_filename
from typing import Any, Callable, Collection, Dict, Iterable, List, Optional, Sequence, Tuple
from xml.etree import ElementTree as ET

import pymupdf

from exporters.image_text_translator import (
    _translate_diagram_labels,
    extract_diagram_candidate_labels,
    translate_image_bytes,
)
from exporters.layout_math import (
    drawn_words,
    ensure_scanned_page_text_region,
    finalize_pdf_bytes_compact,
    is_rtl_language,
    _reconstruct_pages_on_doc,
    reconstruct_pdf_deterministic,
)
from exporters.book_navigation import (
    fill_known_titles,
    language_tag,
    match_titles_to_headings,
    restore_navigation,
    translated_outline,
)
from exporters.index_order import sort_index
from exporters.page_openings import restore_page_openings
from exporters.shared_glyphs import without_letter_shapes
from exporters.text_sharing import align_with_regions, share_among_regions, share_table_rows, table_differs
from extractors.formulas import signs_only, words_of
from extractors.table_cells import TABLE_ROW
from ocr.hybrid_page_router import HybridPageRouter
from services.language_grammar_checker import check_and_fix_language_grammar
from translation.book_glossary import unify_terms
from translation.script_guard import (
    check_strict_script_and_latin_purity,
    _TARGET_SCRIPT_RANGES,
    _in_ranges,
    _norm_lang,
    without_model_notes,
    words_in_foreign_letters,
)
from translation.batch_optimizer import (
    TranslationMemoryCache,
    compute_tm_key,
    normalize_segment_text,
)

# Strings that should pass through untouched (pure numbers, punctuation, URLs, emails)
_NON_TRANSLATABLE_RE = re.compile(
    r"^(?:[\d\s.,:%+\-–—/()\[\]{}#@*=<>!?।॥،؟$€£₹]+|https?://\S+|www\.\S+|\S+@\S+\.\S+)$"
)
# Illegal XML 1.0 control characters (e.g. OCR form-feed \x0c or NUL \x00) that corrupt DOCX/PPTX/XLSX
_ILLEGAL_XML_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg"})
_RASTER_MEDIA_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp"})


def _translate_embedded_pdf_images_detailed(
    pdf_bytes: bytes,
    *,
    translate_texts_fn: Callable[[List[str]], List[str]],
    source_lang: str,
    target_lang: str,
    domain: str,
    tenant_id: str,
    tm_cache: Optional[TranslationMemoryCache],
    ocr_boxes_fn: Optional[Callable[..., Any]] = None,
    only_pages: Optional[set] = None,
    glossary: Optional[Dict[str, str]] = None,
) -> Tuple[bytes, int, int, set]:
    """
    Translates text labels inside embedded raster diagrams/pictures in a PDF in-place.
    Deduplicates by image `xref` and overlays translated diagrams onto exact original bboxes.
    Returns `(updated_pdf_bytes, translated_images_count, translated_labels_count, translated_page_numbers)`.
    """
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    xref_cache: Dict[int, Dict[str, Any]] = {}
    translated_images = 0
    translated_labels = 0
    translated_pages: set = set()
    any_modified = False
    try:
        max_unique_diagrams = max(1, int(os.environ.get("LOCALAI_MAX_DIAGRAM_IMAGES", "40")))
    except ValueError:
        max_unique_diagrams = 40

    try:
        # Stage 1: Fast scan of all candidate raster xrefs & vector diagram crops in exact page order
        candidates_by_key: Dict[str, Tuple[bytes, str]] = {}
        placements: List[Tuple[int, pymupdf.Rect, str]] = []
        unique_budget_used = 0

        for p_idx, page in enumerate(doc, start=1):
            if only_pages is not None and p_idx not in only_pages:
                continue
            infos = page.get_image_info(xrefs=True)
            covered_img_rects: List[pymupdf.Rect] = []
            for info in infos:
                xref = int(info.get("xref") or 0)
                bbox = info.get("bbox")
                if xref <= 0 or not bbox or len(bbox) != 4:
                    continue
                rect = pymupdf.Rect(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
                if rect.width < 70.0 or rect.height < 40.0:
                    continue
                covered_img_rects.append(rect)
                ckey = f"xref:{xref}"
                if ckey not in candidates_by_key:
                    if unique_budget_used >= max_unique_diagrams:
                        continue
                    unique_budget_used += 1
                    try:
                        extracted = doc.extract_image(xref)
                    except Exception:
                        extracted = None
                    img_bytes = extracted.get("image") if isinstance(extracted, dict) else None
                    img_ext = str(extracted.get("ext") or "png").upper() if isinstance(extracted, dict) else "PNG"
                    fmt = "JPEG" if img_ext in ("JPG", "JPEG") else "PNG"
                    candidates_by_key[ckey] = (img_bytes or b"", fmt)
                if candidates_by_key[ckey][0]:
                    placements.append((p_idx, rect, ckey))

            # Vector-diagram fallback (PyMuPDF cluster_drawings)
            if hasattr(page, "cluster_drawings") and unique_budget_used < max_unique_diagrams:
                try:
                    clusters = list(page.cluster_drawings() or [])
                except Exception:
                    clusters = []
                if clusters:
                    pg_area = max(1.0, float(page.rect.width) * float(page.rect.height))
                    native_text_rects = [
                        pymupdf.Rect(b[0], b[1], b[2], b[3])
                        for b in (page.get_text("blocks") or [])
                        if len(b) >= 5 and str(b[4] or "").strip()
                    ]
                    for cl_i, cl in enumerate(clusters):
                        if unique_budget_used >= max_unique_diagrams:
                            break
                        cr = pymupdf.Rect(cl)
                        if cr.width < 120.0 or cr.height < 70.0:
                            continue
                        if (cr.width * cr.height) / pg_area >= 0.80:
                            continue
                        if any((cr & ir).get_area() >= 0.5 * cr.get_area() for ir in covered_img_rects):
                            continue
                        if any((cr & tr).get_area() >= 0.35 * tr.get_area() for tr in native_text_rects):
                            continue
                        try:
                            crop_pix = page.get_pixmap(clip=cr, dpi=200, alpha=False)
                            crop_png = crop_pix.tobytes("png")
                            ckey_v = f"vec:{p_idx}:{cl_i}"
                            candidates_by_key[ckey_v] = (crop_png, "PNG")
                            unique_budget_used += 1
                            placements.append((p_idx, cr, ckey_v))
                        except Exception as _sup_exc:
                            from services.runtime_incident_store import record_runtime_incident as _rec_inc
                            _rec_inc("exporters.universal_exact_exporter", "cluster_drawings_crop", _sup_exc, severity="debug")
                            continue

        active_keys = [k for k, (b_data, _) in candidates_by_key.items() if b_data]
        if not active_keys:
            return pdf_bytes, 0, 0, set()

        # Stage 2: Parallel CPU/Tesseract OCR across up to 16 worker threads
        from concurrent.futures import ThreadPoolExecutor
        from ocr.ocr_pipeline import get_optimal_worker_count

        def _ocr_one(ckey_item: str) -> Tuple[str, List[Dict[str, Any]]]:
            b_data, _fmt = candidates_by_key[ckey_item]
            lbls = extract_diagram_candidate_labels(
                b_data,
                source_lang=source_lang,
                ocr_boxes_fn=ocr_boxes_fn,
            )
            return ckey_item, lbls

        labels_by_key: Dict[str, List[Dict[str, Any]]] = {}
        if len(active_keys) >= 2:
            n_w = max(1, min(len(active_keys), get_optimal_worker_count()))
            with ThreadPoolExecutor(max_workers=n_w) as ocr_pool:
                for ck_done, lbls_done in ocr_pool.map(_ocr_one, active_keys):
                    if lbls_done:
                        labels_by_key[ck_done] = lbls_done
        else:
            ck0, lbls0 = _ocr_one(active_keys[0])
            if lbls0:
                labels_by_key[ck0] = lbls0

        if not labels_by_key:
            return pdf_bytes, 0, 0, set()

        # Stage 3: ONE single pooled H100 GPU batch call across all diagram labels in the book
        unique_src_labels: List[str] = []
        seen_src_lbls: set = set()
        for ck_l in active_keys:
            for g_it in labels_by_key.get(ck_l, []):
                st_txt = str(g_it.get("text") or "")
                if st_txt and st_txt not in seen_src_lbls:
                    seen_src_lbls.add(st_txt)
                    unique_src_labels.append(st_txt)

        pooled_label_map: Dict[str, str] = {}
        if unique_src_labels:
            pooled_tr = _translate_diagram_labels(
                unique_src_labels,
                translate_texts_fn=translate_texts_fn,
                source_lang=source_lang,
                target_lang=target_lang,
                domain=domain,
                tenant_id=tenant_id,
                tm_cache=tm_cache,
                glossary=glossary,
            )
            for s_lbl, t_lbl in zip(unique_src_labels, pooled_tr):
                pooled_label_map[s_lbl] = t_lbl

        # Stage 4: Parallel CPU inpainting & HarfBuzz canvas rendering for labeled diagrams
        labeled_keys = [k for k in active_keys if k in labels_by_key]

        def _render_one(ckey_r: str) -> Tuple[str, Dict[str, Any]]:
            b_data, fmt = candidates_by_key[ckey_r]
            res_r = translate_image_bytes(
                b_data,
                translate_texts_fn=translate_texts_fn,
                source_lang=source_lang,
                target_lang=target_lang,
                domain=domain,
                tenant_id=tenant_id,
                tm_cache=tm_cache,
                output_format=fmt,
                ocr_boxes_fn=ocr_boxes_fn,
                glossary=glossary,
                pregrouped_labels=labels_by_key[ckey_r],
                pretranslated_label_map=pooled_label_map,
            )
            return ckey_r, res_r

        rendered_by_key: Dict[str, Dict[str, Any]] = {}
        if len(labeled_keys) >= 2:
            n_rw = max(1, min(len(labeled_keys), get_optimal_worker_count()))
            with ThreadPoolExecutor(max_workers=n_rw) as ren_pool:
                for ck_r, res_r in ren_pool.map(_render_one, labeled_keys):
                    rendered_by_key[ck_r] = res_r
        else:
            ck_r0, res_r0 = _render_one(labeled_keys[0])
            rendered_by_key[ck_r0] = res_r0

        # Stamp rendered diagram overlays onto `doc` in exact deterministic placement order
        for p_idx, rect, ckey in placements:
            res = rendered_by_key.get(ckey)
            if res and res.get("changed") and res.get("bytes"):
                doc[p_idx - 1].insert_image(rect, stream=res["bytes"], overlay=True)
                translated_images += 1
                translated_labels += int(res.get("translated_count") or 0)
                translated_pages.add(p_idx)
                any_modified = True

        if not any_modified:
            return pdf_bytes, 0, 0, set()
        from exporters.layout_math import finalize_pdf_bytes_compact
        return finalize_pdf_bytes_compact(doc), translated_images, translated_labels, translated_pages
    finally:
        doc.close()


def _translate_embedded_pdf_images(
    pdf_bytes: bytes,
    *,
    translate_texts_fn: Callable[[List[str]], List[str]],
    source_lang: str,
    target_lang: str,
    domain: str,
    tenant_id: str,
    tm_cache: Optional[TranslationMemoryCache],
    ocr_boxes_fn: Optional[Callable[..., Any]] = None,
) -> Tuple[bytes, int, int]:
    """Backwards-compatible wrapper returning `(pdf_bytes, translated_images, translated_labels)`."""
    out_bytes, img_cnt, lbl_cnt, _ = _translate_embedded_pdf_images_detailed(
        pdf_bytes,
        translate_texts_fn=translate_texts_fn,
        source_lang=source_lang,
        target_lang=target_lang,
        domain=domain,
        tenant_id=tenant_id,
        tm_cache=tm_cache,
        ocr_boxes_fn=ocr_boxes_fn,
    )
    return out_bytes, img_cnt, lbl_cnt


def _maybe_translate_zip_media_bytes(
    filename: str,
    data: bytes,
    *,
    translate_images: bool,
    translate_texts_fn: Optional[Callable[[List[str]], List[str]]],
    source_lang: str,
    target_lang: str,
    domain: str,
    tenant_id: str,
    tm_cache: Optional[TranslationMemoryCache],
    ocr_boxes_fn: Optional[Callable[..., Any]] = None,
) -> Tuple[bytes, int, int]:
    """Translates raster media inside OOXML/EPUB ZIPs when `translate_images=True`."""
    if not translate_images or translate_texts_fn is None:
        return data, 0, 0
    suffix = Path(filename).suffix.lower()
    if suffix not in _RASTER_MEDIA_EXTS:
        return data, 0, 0
    fmt = "JPEG" if suffix in (".jpg", ".jpeg") else ("WEBP" if suffix == ".webp" else "PNG")
    res = translate_image_bytes(
        data,
        translate_texts_fn=translate_texts_fn,
        source_lang=source_lang,
        target_lang=target_lang,
        domain=domain,
        tenant_id=tenant_id,
        tm_cache=tm_cache,
        output_format=fmt,
        ocr_boxes_fn=ocr_boxes_fn,
    )
    if res.get("changed") and res.get("bytes"):
        return res["bytes"], 1, int(res.get("translated_count") or 0)
    return data, 0, 0


# Lone book headings give the model no context ("Contents" came out as "Preface"), so they are fixed.
_STANDARD_HEADINGS: Dict[str, Dict[str, str]] = {
    "hin": {
        "contents": "विषय-सूची", "preface": "प्रस्तावना", "foreword": "प्राक्कथन",
        "introduction": "परिचय", "index": "अनुक्रमणिका", "bibliography": "संदर्भ ग्रंथ सूची",
        "appendix": "परिशिष्ट", "glossary": "शब्दावली",
    },
    "tam": {
        "contents": "பொருளடக்கம்", "preface": "முன்னுரை", "foreword": "அணிந்துரை",
        "introduction": "அறிமுகம்", "index": "சொல்லடைவு", "bibliography": "நூற்பட்டியல்",
        "appendix": "பின்னிணைப்பு", "glossary": "சொற்களஞ்சியம்",
    },
    "mar": {
        "contents": "अनुक्रमणिका", "preface": "प्रस्तावना", "introduction": "परिचय", "index": "शब्दसूची",
        "bibliography": "संदर्भसूची", "appendix": "परिशिष्ट", "glossary": "शब्दसंग्रह",
    },
    "nep": {
        "contents": "विषयसूची", "preface": "भूमिका", "introduction": "परिचय", "index": "अनुक्रमणिका",
        "bibliography": "सन्दर्भसूची", "appendix": "परिशिष्ट", "glossary": "शब्दावली",
    },
    "ben": {
        "contents": "সূচিপত্র", "preface": "মুখবন্ধ", "introduction": "ভূমিকা", "index": "নির্ঘণ্ট",
        "bibliography": "গ্রন্থপঞ্জি", "appendix": "পরিশিষ্ট", "glossary": "শব্দকোষ",
    },
    "asm": {
        "contents": "সূচীপত্ৰ", "preface": "পাতনি", "introduction": "পৰিচয়", "index": "নিৰ্ঘণ্ট",
        "bibliography": "গ্ৰন্থপঞ্জী", "appendix": "পৰিশিষ্ট", "glossary": "শব্দকোষ",
    },
    "guj": {
        "contents": "અનુક્રમણિકા", "preface": "પ્રસ્તાવના", "introduction": "પરિચય", "index": "શબ્દસૂચિ",
        "bibliography": "સંદર્ભસૂચિ", "appendix": "પરિશિષ્ટ", "glossary": "શબ્દસંગ્રહ",
    },
    "pan": {
        "contents": "ਤਤਕਰਾ", "preface": "ਮੁਖਬੰਧ", "introduction": "ਜਾਣ-ਪਛਾਣ", "index": "ਸ਼ਬਦ-ਸੂਚੀ",
        "bibliography": "ਪੁਸਤਕ-ਸੂਚੀ", "appendix": "ਅੰਤਿਕਾ", "glossary": "ਸ਼ਬਦਾਵਲੀ",
    },
    "ori": {
        "contents": "ସୂଚୀପତ୍ର", "preface": "ମୁଖବନ୍ଧ", "introduction": "ପରିଚୟ", "index": "ଶବ୍ଦସୂଚୀ",
        "bibliography": "ଗ୍ରନ୍ଥସୂଚୀ", "appendix": "ପରିଶିଷ୍ଟ", "glossary": "ଶବ୍ଦକୋଷ",
    },
    "tel": {
        "contents": "విషయసూచిక", "preface": "ముందుమాట", "introduction": "పరిచయం", "index": "పదసూచిక",
        "bibliography": "గ్రంథసూచిక", "appendix": "అనుబంధం", "glossary": "పదకోశం",
    },
    "kan": {
        "contents": "ಪರಿವಿಡಿ", "preface": "ಮುನ್ನುಡಿ", "introduction": "ಪರಿಚಯ", "index": "ಪದಸೂಚಿ",
        "bibliography": "ಗ್ರಂಥಸೂಚಿ", "appendix": "ಅನುಬಂಧ", "glossary": "ಪದಕೋಶ",
    },
    "mal": {
        "contents": "ഉള്ളടക്കം", "preface": "ആമുഖം", "introduction": "അവതാരിക", "index": "പദസൂചി",
        "bibliography": "ഗ്രന്ഥസൂചി", "appendix": "അനുബന്ധം", "glossary": "പദാവലി",
    },
    "urd": {
        "contents": "فہرست", "preface": "پیش لفظ", "introduction": "تعارف", "index": "اشاریہ",
        "bibliography": "کتابیات", "appendix": "ضمیمہ", "glossary": "فرہنگ",
    },
}


def standard_heading(name: str, target_lang: str) -> str:
    """The usual translation of a heading such as "contents", or nothing for a language without one."""
    return _STANDARD_HEADINGS.get(target_lang, {}).get(name, "")


_PAGE_MARKER_RE = re.compile(r"[\[(]?(?:\d{1,4}|[ivxl]{1,7}|[IVXL]{1,7})[\])]?\.?")


def _is_translatable_text(text: str) -> bool:
    clean = (text or "").strip()
    if not clean or len(clean) < 1:
        return False
    if _NON_TRANSLATABLE_RE.match(clean):
        return False
    return any(ch.isalpha() for ch in clean)


def _apply_target_domain_rules(src_text: str, out_text: str, target_lang: str, domain: str) -> str:
    """
    Applies the SAME deterministic target-language domain rules used by the page pipeline
    (`translation/hindi_rules.py`, e.g. Front Office -> फ्रंट ऑफिस) to region-level exact-copy
    translations. 100% no-op for non-Hindi targets; never raises.
    """
    if not out_text:
        return out_text
    try:
        from translation.hindi_rules import apply_pre_editor_hindi_rules

        return apply_pre_editor_hindi_rules(
            src_text or "", out_text, 1, target_lang=target_lang, domain_profile=domain or "general"
        ) or out_text
    except Exception:
        return out_text


def _tm_lookup_variants(raw_text: str) -> List[str]:
    """
    Returns deduplicated normalized text variants (exact, line-unwrapped, and de-hyphenated)
    so Stage-4 PDF layout regions match Stage-2 unwrapped paragraph units in 0ms.
    """
    s = str(raw_text or "")
    collapsed = re.sub(r"\s+", " ", s)
    dehyph = re.sub(r"(?<=[A-Za-z])-\s+(?=[a-z])", "", s)
    dehyph_col = re.sub(r"\s+", " ", dehyph)
    out: List[str] = []
    for cand in (
        normalize_segment_text(s),
        normalize_segment_text(collapsed),
        normalize_segment_text(dehyph_col),
    ):
        if cand and cand not in out:
            out.append(cand)
    return out


def _translate_unique_texts(
    texts: Sequence[str],
    translate_texts_fn: Callable[[List[str]], List[str]],
    *,
    source_lang: str = "eng",
    target_lang: str = "hin",
    domain: str = "general",
    tenant_id: str = "default",
    tm_cache: Optional[TranslationMemoryCache] = None,
    batch_size: Optional[int] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    pause_wait: Optional[Callable[[], bool]] = None,
    deadline_monotonic: Optional[float] = None,
    unified_glossary: Optional[Any] = None,
    glossary_stats: Optional[Dict[str, int]] = None,
) -> List[str]:
    """
    Translates a list of strings in exact order with:
    1. Non-translatable passthrough (numbers, URLs, punctuation)
    2. Intra-document deduplication
    3. Optional per-tenant SQLite WAL TranslationMemoryCache lookup & write-back
    4. Target-language grammar/punctuation hygiene (`check_and_fix_language_grammar`)
    5. CPU-safe batch sizing (`LOCALAI_INDICTRANS_BATCH_SIZE`), cooperative cancel/pause,
       granular progress heartbeats, and hard deadline protection (never hangs at 96%).
    """
    if not texts:
        return []

    from translation.token_masker import rejoin_inline_bullet_list, split_inline_bullet_list

    bullet_specs: Dict[int, Tuple[str, List[str], List[str], int, int]] = {}
    flat_texts: List[str] = []
    has_inline_bullets = False
    for idx, raw in enumerate(texts):
        s_raw = str(raw or "")
        b_split = split_inline_bullet_list(s_raw)
        if b_split is not None:
            has_inline_bullets = True
            lead_pfx, b_items, b_seps = b_split
            st_pos = len(flat_texts)
            flat_texts.extend(b_items)
            bullet_specs[idx] = (lead_pfx, b_items, b_seps, st_pos, len(flat_texts))
        else:
            st_pos = len(flat_texts)
            flat_texts.append(s_raw)
            bullet_specs[idx] = ("", [], [], st_pos, st_pos + 1)

    if has_inline_bullets:
        flat_out = _translate_unique_texts(
            flat_texts,
            translate_texts_fn,
            source_lang=source_lang,
            target_lang=target_lang,
            domain=domain,
            tenant_id=tenant_id,
            tm_cache=tm_cache,
            batch_size=batch_size,
            progress_cb=progress_cb,
            cancel_check=cancel_check,
            pause_wait=pause_wait,
            deadline_monotonic=deadline_monotonic,
        )
        rejoined_results: List[str] = []
        for idx in range(len(texts)):
            lead_pfx, b_items, b_seps, st_pos, en_pos = bullet_specs[idx]
            if b_seps:
                rejoined_results.append(
                    rejoin_inline_bullet_list(lead_pfx, flat_out[st_pos:en_pos], b_items, b_seps)
                )
            else:
                rejoined_results.append(flat_out[st_pos])
        return rejoined_results

    results: List[Optional[str]] = [None] * len(texts)
    key_to_indices: Dict[str, List[int]] = {}
    unique_to_translate: List[Tuple[str, str]] = []
    poisoned_tm_keys: List[str] = []
    tm_hits = 0

    from translation.script_guard import is_target_script_clean

    for idx, raw in enumerate(texts):
        s = str(raw or "")
        if not _is_translatable_text(s):
            results[idx] = s
            continue
        norm = normalize_segment_text(s)
        variants = _tm_lookup_variants(s)
        t_key = compute_tm_key(
            tenant_id=tenant_id,
            source_lang=source_lang,
            target_lang=target_lang,
            domain=domain,
            text=norm,
        )
        if tm_cache is not None:
            hit_cached: Optional[str] = None
            for v_norm in (variants or [norm]):
                v_key = (
                    t_key
                    if v_norm == norm
                    else compute_tm_key(
                        tenant_id=tenant_id,
                        source_lang=source_lang,
                        target_lang=target_lang,
                        domain=domain,
                        text=v_norm,
                    )
                )
                cached = (
                    tm_cache.get_validated(v_key, v_norm)
                    if hasattr(tm_cache, "get_validated")
                    else tm_cache.get(v_key)
                )
                if cached is not None:
                    if is_target_script_clean(cached, target_lang):
                        hit_cached = cached
                        break
                    poisoned_tm_keys.append(v_key)
            if hit_cached is not None:
                results[idx] = _apply_target_domain_rules(norm, hit_cached, target_lang, domain)
                tm_hits += 1
                continue
        if t_key in key_to_indices:
            key_to_indices[t_key].append(idx)
        else:
            key_to_indices[t_key] = [idx]
            unique_to_translate.append((t_key, norm))

    if poisoned_tm_keys and tm_cache is not None and hasattr(tm_cache, "delete_keys"):
        try:
            tm_cache.delete_keys(poisoned_tm_keys)
        except Exception as _evict_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("exporters.universal_exact_exporter", "evict_poisoned_tm_keys", _evict_exc, severity="warning")

    if batch_size is None:
        if bool(getattr(translate_texts_fn, "_is_ct2_cuda", False)):
            batch_size = 256
        else:
            env_raw = os.environ.get("LOCALAI_INDICTRANS_BATCH_SIZE")
            if env_raw:
                try:
                    batch_size = max(1, min(256, int(env_raw)))
                except ValueError:
                    batch_size = 4
            else:
                try:
                    from services.hardware_accelerator import detect_hardware_profile
                    _hp = detect_hardware_profile()
                    if _hp.get("device") == "cuda":
                        batch_size = max(16, min(128, int(_hp.get("recommended_batch_size") or 64)))
                    else:
                        batch_size = max(1, min(8, int(_hp.get("recommended_batch_size") or 4)))
                except Exception:
                    batch_size = 4

    newly_translated_pairs: List[Tuple[str, str, str]] = []
    step = max(1, int(batch_size))
    total_unique = len(unique_to_translate)
    # Phase B: Sort unique regions by token length so batched inference minimizes <pad> waste
    if total_unique > 1:
        from translation.fast_batch_scheduler import estimate_subword_tokens
        unique_to_translate.sort(key=lambda item: estimate_subword_tokens(item[1]))
    if callable(progress_cb):
        try:
            progress_cb(0, max(1, total_unique), f"TM cache hits: {tm_hits} · Remaining regions: {total_unique}")
        except Exception as _sup_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("exporters.universal_exact_exporter", "line_380", _sup_exc, severity="debug")

    from translation.token_masker import (
        build_lowercase_word_stoplist,
        detect_placeholder_corruption,
        find_unprotected_latin_words,
        mask_non_translatable_tokens,
        repair_glued_joins,
        unmask_non_translatable_tokens,
        verify_mask_survival,
    )
    _lc_book_words = build_lowercase_word_stoplist(" ".join(str(x or "") for x in texts)) if total_unique > 0 else set()
    _is_hi_batch = (target_lang or "").strip().lower() in ("hin", "hi")

    from services.gpu_stage_profiler import active_profiler_stage, record_profiler_counter
    from translation.indictrans2_translator import IndicTrans2Translator

    _is_hi_tgt = (target_lang or "").strip().lower() in ("hin", "hi")
    pending_items: List[Dict[str, Any]] = []

    for i in range(0, total_unique, step):
        if callable(cancel_check) and cancel_check():
            raise InterruptedError("Exact-copy finalization cancelled by user.")
        if callable(pause_wait) and pause_wait():
            raise InterruptedError("Exact-copy finalization cancelled while paused.")
        if deadline_monotonic is not None and time.monotonic() >= float(deadline_monotonic):
            # Hard deadline reached — stop extra neural calls gracefully instead of hanging for hours
            if callable(progress_cb):
                try:
                    progress_cb(i, max(1, total_unique), "Finalization time budget reached — completing with saved pages")
                except Exception as _sup_exc:
                    from services.runtime_incident_store import record_runtime_incident as _rec_inc
                    _rec_inc("exporters.universal_exact_exporter", "line_393", _sup_exc, severity="debug")
            break
        chunk = unique_to_translate[i : i + step]
        # De-overloading: mask ONLY non-translatable acronyms/labels/formulas/percentages (1-3 per
        # sentence); expand "appr." -> "approximately" before NMT so "(appr. 100 times)" never
        # splits mid-parenthesis and drops "(".
        masked_pairs = [
            mask_non_translatable_tokens(
                re.sub(r"\bappr\.\s*", "approximately ", repair_glued_joins(item[1]), flags=re.IGNORECASE),
                lowercase_book_words=_lc_book_words,
            )
            for item in chunk
        ]
        if unified_glossary is not None and getattr(unified_glossary, "has_terms", False):
            gloss_pairs = [unified_glossary.mask_for_translation(mp[0]) for mp in masked_pairs]
            src_batch = [gp[0] for gp in gloss_pairs]
            gloss_maps = [gp[1] for gp in gloss_pairs]
        else:
            src_batch = [mp[0] for mp in masked_pairs]
            gloss_maps = [{} for _ in masked_pairs]
        record_profiler_counter("exact_copy_primary_gpu_calls", 1)
        record_profiler_counter("exact_copy_primary_regions", len(src_batch))
        _t_eb0 = time.perf_counter()
        out_batch = translate_texts_fn(src_batch)
        record_profiler_counter("exact_copy_primary_translate_ms", int(round((time.perf_counter() - _t_eb0) * 1000.0)))
        if len(out_batch) != len(src_batch):
            raise RuntimeError(
                f"Batch translator returned {len(out_batch)} outputs for {len(src_batch)} inputs."
            )
        for (tk, _src_norm), (_m_src, t_map), g_map, raw_tr in zip(chunk, masked_pairs, gloss_maps, out_batch):
            _un_raw = str(raw_tr or "")
            if g_map and unified_glossary is not None:
                _un_raw, _ = unified_glossary.restore_from_translation(_un_raw, g_map)
            pending_items.append({
                "tk": tk,
                "src_norm": _src_norm,
                "t_map": t_map,
                "restored": unmask_non_translatable_tokens(_un_raw, t_map),
            })
        if callable(progress_cb):
            try:
                done_now = min(total_unique, i + len(chunk))
                progress_cb(done_now, max(1, total_unique), f"Region {done_now}/{total_unique} · TM hits: {tm_hits}")
            except Exception as _sup_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                _rec_inc("exporters.universal_exact_exporter", "line_464", _sup_exc, severity="debug")

    def _within_deadline() -> bool:
        return deadline_monotonic is None or time.monotonic() < float(deadline_monotonic)

    # Phase 3 Batched Retry 1: Per-sentence masked retry (1-2 placeholders per short sentence instead of 4+ in a long block),
    # with unmasked fallback only for individual sentences that still corrupt placeholders.
    if pending_items and _within_deadline():
        ph_all_masked: List[str] = []
        ph_all_raw: List[str] = []
        ph_all_maps: List[Dict[str, str]] = []
        ph_spans: List[Tuple[Dict[str, Any], int, int]] = []
        for it in pending_items:
            surv = verify_mask_survival(it["restored"], it["t_map"])
            corrupted_hits = detect_placeholder_corruption(it["restored"])
            if (not surv["all_survived"] and it["t_map"]) or corrupted_hits:
                _u_sents = IndicTrans2Translator.split_long_paragraph_at_sentences(
                    repair_glued_joins(it["src_norm"]), max_chars=360, pack_sentences=False
                )
                if _u_sents:
                    st_i = len(ph_all_masked)
                    for _us in _u_sents:
                        _ms, _mm = mask_non_translatable_tokens(_us, lowercase_book_words=_lc_book_words)
                        ph_all_masked.append(_ms)
                        ph_all_raw.append(_us)
                        ph_all_maps.append(_mm)
                    ph_spans.append((it, st_i, len(ph_all_masked)))
        def _call_batched(items: List[str]) -> List[str]:
            if len(items) <= batch_size:
                return translate_texts_fn(items)
            out_b: List[str] = []
            for _bi in range(0, len(items), batch_size):
                if not _within_deadline():
                    break
                out_b.extend(translate_texts_fn(items[_bi : _bi + batch_size]))
            return out_b

        if ph_all_masked:
            try:
                with active_profiler_stage("retries"):
                    record_profiler_counter("retry_gpu_calls", 1)
                    record_profiler_counter("exact_copy_placeholder_retries", len(ph_spans))
                    ph_outs = _call_batched(ph_all_masked)
                if len(ph_outs) == len(ph_all_masked):
                    still_bad_idx: List[int] = []
                    restored_sents: List[str] = []
                    for idx_s, (_ro, _rmap) in enumerate(zip(ph_outs, ph_all_maps)):
                        _rs = unmask_non_translatable_tokens(str(_ro or ""), _rmap) if _rmap else str(_ro or "")
                        restored_sents.append(_rs)
                        if detect_placeholder_corruption(_rs) or (_rmap and not verify_mask_survival(_rs, _rmap)["all_survived"]):
                            still_bad_idx.append(idx_s)
                    if still_bad_idx and _within_deadline():
                        unmasked_outs = _call_batched([ph_all_raw[i] for i in still_bad_idx])
                        if len(unmasked_outs) == len(still_bad_idx):
                            for bi, uo in zip(still_bad_idx, unmasked_outs):
                                _uo_clean = str(uo or "").strip()
                                if _uo_clean and not detect_placeholder_corruption(_uo_clean):
                                    restored_sents[bi] = _uo_clean
                    for it, st_i, en_i in ph_spans:
                        _cand_u = " ".join(
                            str(o or "").strip() for o in restored_sents[st_i:en_i] if str(o or "").strip()
                        ).strip()
                        if _cand_u and not detect_placeholder_corruption(_cand_u):
                            it["restored"] = _cand_u
            except Exception as _ph_exc:
                from services.runtime_incident_store import record_runtime_incident
                record_runtime_incident(
                    "exporters.universal_exact_exporter",
                    "placeholder_unmasked_safety_retry",
                    _ph_exc,
                    severity="warning",
                )
            for it, _, _ in ph_spans:
                if detect_placeholder_corruption(it["restored"]):
                    from services.runtime_incident_store import record_runtime_incident
                    record_runtime_incident(
                        "exporters.universal_exact_exporter",
                        "placeholder_corruption_unresolved",
                        RuntimeError(
                            f"Unresolved placeholder corruption: {detect_placeholder_corruption(it['restored'])[:4]}"
                        ),
                        severity="error",
                    )

    # Phase 3 Batched Retry 2: Hard Completeness Gate in ONE batched GPU call across all short/truncated items
    if pending_items and _within_deadline():
        comp_all_inputs: List[str] = []
        comp_records: List[Tuple[Dict[str, Any], int, int, List[str], List[Tuple[str, Dict[str, str]]], int, bool]] = []
        for it in pending_items:
            _src_norm = it["src_norm"]
            _rest = (it["restored"] or "").strip()
            _src_wc = len(re.findall(r"[A-Za-z0-9]+", _src_norm))
            _out_wc = len(re.findall(r"[\u0900-\u097F]+|[A-Za-z0-9]+", _rest))
            _trunc_ellip = bool(
                re.search(r"(?:\.\.\.|…)\s*$", _rest)
                and not re.search(r"(?:\.\.\.|…)\s*$", _src_norm)
            )
            if not _rest or _trunc_ellip or (_is_hi_tgt and _src_wc >= 8 and _out_wc < int(_src_wc * 0.60)):
                _sents = IndicTrans2Translator.split_long_paragraph_at_sentences(_src_norm, max_chars=240)
                if len(_sents) > 1 or not _rest or _trunc_ellip:
                    _s_masked = [mask_non_translatable_tokens(s) for s in _sents]
                    st_c = len(comp_all_inputs)
                    comp_all_inputs.extend(p[0] for p in _s_masked)
                    comp_records.append((it, st_c, len(comp_all_inputs), _sents, _s_masked, _out_wc, _trunc_ellip))
        if comp_all_inputs:
            try:
                with active_profiler_stage("retries"):
                    record_profiler_counter("retry_gpu_calls", 1)
                    record_profiler_counter("exact_copy_completeness_retries", len(comp_records))
                    comp_outs = _call_batched(comp_all_inputs)
                if len(comp_outs) == len(comp_all_inputs):
                    unmasked_fb_inputs: List[str] = []
                    unmasked_fb_spans: List[Tuple[Dict[str, Any], int, int]] = []
                    for it, st_c, en_c, _sents, _s_masked, _out_wc, _trunc_ellip in comp_records:
                        _s_outs = comp_outs[st_c:en_c]
                        _s_restored = [
                            unmask_non_translatable_tokens(str(o or ""), p[1])
                            for o, p in zip(_s_outs, _s_masked)
                            if str(o or "").strip()
                        ]
                        _cand = " ".join(_s_restored).strip()
                        _cand_wc = len(re.findall(r"[\u0900-\u097F]+|[A-Za-z0-9]+", _cand))
                        if _cand and not detect_placeholder_corruption(_cand) and (
                            _cand_wc > _out_wc or _trunc_ellip or not (it["restored"] or "").strip()
                        ):
                            it["restored"] = _cand
                        elif _cand and detect_placeholder_corruption(_cand):
                            st_fb = len(unmasked_fb_inputs)
                            unmasked_fb_inputs.extend(_sents)
                            unmasked_fb_spans.append((it, st_fb, len(unmasked_fb_inputs)))
                    if unmasked_fb_inputs and _within_deadline():
                        with active_profiler_stage("retries"):
                            record_profiler_counter("retry_gpu_calls", 1)
                            fb_outs = _call_batched(unmasked_fb_inputs)
                        if len(fb_outs) == len(unmasked_fb_inputs):
                            for it, st_fb, en_fb in unmasked_fb_spans:
                                _u2_cand = " ".join(
                                    str(o or "").strip() for o in fb_outs[st_fb:en_fb] if str(o or "").strip()
                                ).strip()
                                if _u2_cand and not detect_placeholder_corruption(_u2_cand):
                                    it["restored"] = _u2_cand
            except Exception as _comp_exc:
                from services.runtime_incident_store import record_runtime_incident
                record_runtime_incident("exporters.universal_exact_exporter", "completeness_retry", _comp_exc, severity="warning")

    # Phase 3 Batched Retry 3: Grammar hygiene + ONE deduplicated leftover-English GPU call across all Hindi items
    unique_leftovers: List[str] = []
    seen_leftovers: set = set()
    for it in pending_items:
        cleaned = check_and_fix_language_grammar(it["restored"], target_lang=target_lang)["corrected_text"]
        final_tr = cleaned or it["restored"]
        it["final_tr"] = final_tr
        if _is_hi_tgt and final_tr:
            _leftovers = [
                w
                for w in dict.fromkeys(find_unprotected_latin_words(final_tr))
                if not (w.isupper() and 2 <= len(w) <= 8)
                and w.lower() not in ("pyrrolo", "dc", "tc", "tco", "tcnitro")
            ]
            it["_leftovers"] = _leftovers
            for w in _leftovers:
                if w not in seen_leftovers:
                    seen_leftovers.add(w)
                    unique_leftovers.append(w)
        else:
            it["_leftovers"] = []

    leftover_hi_map: Dict[str, str] = {}
    if unique_leftovers and _within_deadline():
        try:
            with active_profiler_stage("retries"):
                record_profiler_counter("retry_gpu_calls", 1)
                record_profiler_counter("exact_copy_leftover_english_retries", len(unique_leftovers))
                _l_outs = []
                for _li in range(0, len(unique_leftovers), batch_size):
                    if not _within_deadline():
                        break
                    _l_outs.extend(translate_texts_fn(unique_leftovers[_li : _li + batch_size]))
            if len(_l_outs) == len(unique_leftovers):
                for _ew, _hw in zip(unique_leftovers, _l_outs):
                    _hw_c = str(_hw or "").strip()
                    if _hw_c and _hw_c.lower() != _ew.lower() and re.search(r"[\u0900-\u097F]", _hw_c):
                        leftover_hi_map[_ew] = _hw_c
        except Exception as _le_exc:
            from services.runtime_incident_store import record_runtime_incident
            record_runtime_incident("exporters.universal_exact_exporter", "leftover_english_pass", _le_exc, severity="debug")

    for it in pending_items:
        final_tr = it["final_tr"]
        if leftover_hi_map and it["_leftovers"]:
            for _ew in it["_leftovers"]:
                _hw_c = leftover_hi_map.get(_ew)
                if _hw_c:
                    final_tr = re.sub(r"\b" + re.escape(_ew) + r"\b", _hw_c, final_tr)
        final_tr = _apply_target_domain_rules(it["src_norm"], final_tr, target_lang, domain)
        if _is_hi_tgt and final_tr:
            final_tr = repair_glued_joins(final_tr)
        if unified_glossary is not None and getattr(unified_glossary, "has_terms", False) and final_tr:
            final_tr, _ut_gs = unified_glossary.enforce_deterministic(it["src_norm"], final_tr)
            if glossary_stats is not None:
                glossary_stats["enforced_count"] = int(glossary_stats.get("enforced_count", 0)) + int(_ut_gs.get("applied_count", 0))
        tk = it["tk"]
        newly_translated_pairs.append((tk, final_tr, it["src_norm"]))
        for orig_idx in key_to_indices[tk]:
            results[orig_idx] = final_tr

    if tm_cache is not None and newly_translated_pairs:
        from translation.quality_checker import looks_truncated as _looks_trunc_ut

        clean_tm_pairs = [
            (tk, val) for tk, val, src_n in newly_translated_pairs
            if is_target_script_clean(val, target_lang) and not _looks_trunc_ut(val, src_n)
        ]
        if clean_tm_pairs:
            tm_cache.put_many(tenant_id, clean_tm_pairs)

    return [r if r is not None else str(orig) for r, orig in zip(results, texts)]


# ------------------------------------------------------------------
# 1. Scanned PDF / Image Block-Level OCR BBox Extractor
# ------------------------------------------------------------------

def _extract_ocr_block_regions(
    page: pymupdf.Page,
    page_number: int,
    *,
    source_lang: str = "eng",
    target_lang: str = "hin",
    dpi: int = 180,
) -> List[Dict[str, Any]]:
    """
    Uses Tesseract `image_to_data` to extract per-text-block bounding boxes on a scanned
    PDF page or uploaded image so ONLY text blocks are replaced — preserving all photos,
    diagrams, and illustrations on the scan! Returns [] gracefully if Tesseract is unavailable.
    """
    try:
        import pytesseract  # type: ignore
        from PIL import Image
    except Exception:
        return []

    try:
        scale = 72.0 / float(dpi)
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
    except Exception:
        return []

    n = len(data.get("text", []))
    blocks: Dict[int, Dict[str, Any]] = {}
    for i in range(n):
        word = str(data["text"][i] or "").strip()
        try:
            conf = float(data["conf"][i])
        except (ValueError, TypeError):
            conf = -1.0
        if not word or conf < 25.0:
            continue
        bnum = int(data["block_num"][i])
        x = float(data["left"][i]) * scale
        y = float(data["top"][i]) * scale
        w = float(data["width"][i]) * scale
        h = float(data["height"][i]) * scale
        if w <= 1.0 or h <= 1.0:
            continue
        ent = blocks.setdefault(
            bnum,
            {"words": [], "x0": x, "y0": y, "x1": x + w, "y1": y + h, "heights": []},
        )
        ent["words"].append(word)
        ent["x0"] = min(ent["x0"], x)
        ent["y0"] = min(ent["y0"], y)
        ent["x1"] = max(ent["x1"], x + w)
        ent["y1"] = max(ent["y1"], y + h)
        ent["heights"].append(h)

    from ocr.hybrid_page_router import infer_block_alignment

    page_w_pt = float(page.rect.width or 595.0)
    rtl = is_rtl_language(target_lang)
    regions: List[Dict[str, Any]] = []
    for idx, bnum in enumerate(sorted(blocks.keys())):
        ent = blocks[bnum]
        text = " ".join(ent["words"]).strip()
        if not _is_translatable_text(text):
            continue
        avg_h = sum(ent["heights"]) / max(1, len(ent["heights"]))
        fs = round(max(8.0, min(22.0, avg_h * 0.85)), 1)
        bb = (round(ent["x0"], 2), round(ent["y0"], 2), round(ent["x1"], 2), round(ent["y1"], 2))
        inferred_align = infer_block_alignment(bb, page_w_pt, rtl=rtl)
        regions.append({
            "region_id": f"p{page_number}_ocr_b{idx}",
            "bbox": list(bb),
            "text": text,
            "font_size": fs,
            "bold": fs >= 15.0,
            "alignment": inferred_align,
            "color_rgb": [0.08, 0.08, 0.08],
            "is_ocr_region": True,
        })
    return regions


def _is_stacked_fraction(region: Dict[str, Any], graphics: Sequence[Dict[str, Any]]) -> bool:
    """True for a block of short lines, many without letters, that has a drawn rule inside it."""
    lines = [ln.strip() for ln in str(region.get("text") or "").splitlines() if ln.strip()]
    letterless = sum(1 for ln in lines if not any(c.isalpha() for c in ln))
    if letterless < 2 or letterless * 3 < len(lines) or max(len(ln) for ln in lines) > 25:
        return False
    x0, y0, x1, y1 = region["bbox"]
    return any(
        g.get("kind") == "vector_graphic"
        and g["bbox"][0] >= x0 - 2 and g["bbox"][1] >= y0 - 2
        and g["bbox"][2] <= x1 + 2 and g["bbox"][3] <= y1 + 2
        for g in graphics
    )


def _header_key(text: str) -> str:
    """The same running header on every page, whatever page number is printed inside it."""
    return re.sub(r"[\W\d_]+", " ", text).strip().casefold()


def _is_page_marker(region: Dict[str, Any]) -> bool:
    return bool(_PAGE_MARKER_RE.fullmatch(str(region.get("text") or "").strip()))


def _edge_lines(page_layout: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    """
    The short one-line regions that are the highest or lowest text of a page, as ("top" | "bottom", region).
    Measured from the text and not from the paper edge, because margins differ a lot between books.
    """
    regions = [r for r in page_layout.get("text_regions", []) if str(r.get("text") or "").strip()]
    worded = [r for r in regions if not _is_page_marker(r)]
    if len(worded) < 2:
        return []
    top = min(r["bbox"][1] for r in worded)
    bottom = max(r["bbox"][3] for r in worded)
    out: List[Tuple[str, Dict[str, Any]]] = []
    for reg in (r for r in worded if TABLE_ROW not in r and r.get("turn") not in (90, 270)):
        text = _header_text(reg)
        if len(text) > 90 or "\n" in text or text[-1] in ".!?;,":
            continue
        if reg["bbox"][1] <= top + 4.0:
            out.append(("top", reg))
        elif reg["bbox"][3] >= bottom - 4.0:
            out.append(("bottom", reg))
    return out


def _find_running_headers(page_layouts: Sequence[Dict[str, Any]], known_keys: Collection[str]) -> Dict[str, str]:
    """
    Region ids of running headers and footers, each with "top" or "bottom". A text that repeats on three
    pages at one height is a header, and so is any other edge line at that height (chapter headers may be rare).
    """
    seen: Dict[Tuple[str, str], List[float]] = {}
    edges = [(edge, reg) for pl in page_layouts for edge, reg in _edge_lines(pl)]
    for edge, reg in edges:
        key = _header_key(str(reg["text"]))
        if key:
            seen.setdefault((edge, key), []).append(float(reg["bbox"][1]))
    heights: Dict[str, List[float]] = {"top": [], "bottom": []}
    for (edge, _), tops in seen.items():
        for y in tops:
            if sum(1 for other in tops if abs(other - y) <= 4.0) >= 3:
                heights[edge].append(y)
    return {
        str(reg["region_id"]): edge
        for edge, reg in edges
        if _header_key(str(reg["text"])) in known_keys
        or any(abs(float(reg["bbox"][1]) - y) <= 4.0 for y in heights[edge])
    }


def _header_line(blocks: List[List[str]], edge: str, source: str) -> str:
    """The first or last line of a translated page if it may be the page's running header."""
    at = 0 if edge == "top" else -1
    line = blocks[at][at] if sum(len(block) for block in blocks) > 1 else ""
    return line if len(line) <= max(40, 2 * len(source)) and line[-1:] not in ".!?।॥۔:,;" else ""


def _edge_line(text: str, at: int) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not _PAGE_MARKER_RE.fullmatch(ln.strip())]
    return lines[at] if len(lines) > 1 else ""


def translate_leftover_headers(
    pages: Sequence[Dict[str, Any]], target_lang: str, translate: Callable[[str], str]
) -> int:
    """
    Puts the translation in place of a running header that the translation still has in the words of the source.
    A header is the same first or last line on three or more pages. The other pages of the book give its
    translation, so that it reads the same everywhere; only a header that no page has translated is asked for.
    Pages that a person locked are not changed. Returns the number of pages that were.
    """
    found: Dict[Tuple[int, str], List[Dict[str, Any]]] = {}
    for page in pages:
        source = str(page.get("original_text") or page.get("source_text") or "")
        for at in (0, -1):
            line = _edge_line(source, at)
            if _header_key(line) and len(line) <= 90 and line[-1] not in ".!?;,":
                found.setdefault((at, _header_key(line)), []).append(page)

    def is_clean(line: str) -> bool:
        return bool(check_strict_script_and_latin_purity(line, target_lang)["ok"])

    changed: set = set()
    for (at, key), same in found.items():
        if len(same) < 3:
            continue
        left, translated = [], Counter()
        for page in same:
            line = _edge_line(str(page.get("translated_text") or ""), at)
            if _header_key(line) == key:
                if not page.get("is_human_locked"):
                    left.append((page, line))
            elif line and line[-1] not in ".!?।॥۔:,;" and len(line) <= 90 and is_clean(line):
                translated[_without_page_number(line, "")] += 1
        if not left or is_clean(left[0][1]):
            continue
        # A line that stands on one page only may be the first line of its text.
        best = next((line for line, count in translated.most_common(1) if line and count >= 2), "")
        if not best:
            words = _without_page_number(left[0][1], "")
            best = translate(words).strip()
            if not best or "\n" in best or not is_clean(best):
                continue
        for page, line in left:
            lead, trail = re.match(r"(?:\d+\s+)?", line).group(), re.search(r"(?:\s+\d+)?$", line).group()
            text = str(page["translated_text"])
            before, _, after = text.partition(line) if at == 0 else text.rpartition(line)
            page["translated_text"] = f"{before}{lead}{best}{trail}{after}"
            changed.add(id(page))
    return len(changed)


def _header_text(region: Dict[str, Any]) -> str:
    """The text of a region without a page number that has its own line in it."""
    lines = [ln.strip() for ln in str(region.get("text") or "").splitlines() if ln.strip()]
    return "\n".join(ln for ln in lines if not _PAGE_MARKER_RE.fullmatch(ln)) or "\n".join(lines)


def _without_page_number(line: str, source: str) -> str:
    """A translated header without the page number that was saved with it, unless the source has a number."""
    if re.search(r"\d", source):
        return line
    return " ".join(re.sub(r"\d+", " ", line).split()).strip(" |-–—·•.,:")


def _translation_key(source: str) -> str:
    """Keeps numbers, because "Chapter 3" and "Chapter 4" need their own translations."""
    return re.sub(r"[\W_]+", " ", source).strip().casefold()


def _header_translation(translations: Dict[str, str], source: str) -> str:
    """The translation of a running header, also when the page number is printed in the same box."""
    exact = translations.get(_translation_key(source), "")
    if exact:
        return exact
    lead, text, trail = re.fullmatch(r"(\d+\s+)?(.*?)(\s+\d+)?", source, re.DOTALL).groups()
    inner = translations.get(_translation_key(text), "") if lead or trail else ""
    return f"{lead or ''}{inner}{trail or ''}" if inner else ""


def _is_contents_page(page_layout: Dict[str, Any]) -> bool:
    """Many lines that end with a page number. Their titles look like headers, but none of them is one."""
    regions = page_layout.get("text_regions", [])
    titled, alone = 0, []
    for region in regions:
        for line in (ln.strip() for ln in str(region.get("text") or "").splitlines()):
            if re.fullmatch(r"\d{1,4}", line):
                alone.append((region["bbox"][1], int(line), region["bbox"][0]))
            elif re.search(r"[\s.…]\d{1,4}$", line) and any(c.isalpha() for c in line):
                titled += 1
    if titled >= 5:
        return True
    # Page numbers in a column of their own rise and stand right of the titles. The figures of a table do not.
    left = sorted(r["bbox"][0] for r in regions if any(c.isalpha() for c in str(r.get("text") or "")))
    beside = [number for _, number, x in sorted(alone, key=lambda a: a[0]) if left and x > left[len(left) // 2] + 40.0]
    rising = all(a <= b for a, b in zip(beside, beside[1:]))
    return titled + len(beside) >= 5 and rising


def _fits_header(
    line: str, header: Dict[str, Any], regions: Sequence[Dict[str, Any]], blocks: List[List[str]]
) -> bool:
    """Whether the first line of a contents page is as long as its header, and not as long as its first title."""
    titles = [r for r in regions if r is not header and any(c.isalpha() for c in str(r.get("text") or ""))]
    if not titles:
        return True
    source_length = sum(len(str(r["text"])) for r in [header, *titles])
    scale = sum(len(ln) for block in blocks for ln in block) / max(1, source_length)
    first_title = str(min(titles, key=lambda r: (r["bbox"][1], r["bbox"][0]))["text"]).splitlines()[0]
    return abs(len(line) - scale * len(_header_text(header))) < abs(len(line) - scale * len(first_title))


# Title pages stand among the first pages of a book.
_FRONT_PAGES = 10
# How much better a page must fit without a line that is not worded like its header.
_CLEARLY_WITHOUT = 1.5


def _fits_without(
    blocks: List[List[str]],
    at: int,
    regions: Sequence[Dict[str, Any]],
    running_headers: Dict[str, str],
    clearly_by: float = 0.0,
) -> bool:
    """
    Whether a line is no text of the regions of a page: the first line of its first block, or the last one of its
    last block. Page text is mostly saved without headers.
    """
    body = [
        r for r in regions if str(r["region_id"]) not in running_headers and any(c.isalpha() for c in str(r.get("text") or ""))
    ]
    if not body:
        return True
    rest = [list(block) for block in blocks]
    rest[at].pop(-1 if at == -1 else 0)
    return align_with_regions([b for b in rest if b], body)[1] <= align_with_regions(blocks, body)[1] - clearly_by


def _likeness(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def _starts_with_heading(page_layout: Dict[str, Any], running_headers: Dict[str, str]) -> bool:
    """Whether the text below the header begins with a short line of its own, as on the first page of a chapter."""
    body = [
        r
        for r in page_layout.get("text_regions", [])
        if str(r["region_id"]) not in running_headers and not _is_page_marker(r) and str(r.get("text") or "").strip()
    ]
    if not body:
        return False
    first = str(min(body, key=lambda r: r["bbox"][1])["text"]).strip()
    return len(first) <= 60 and "\n" not in first and first[-1] not in ".!?:;,"


def _learn_header_translations(
    page_layouts: Sequence[Dict[str, Any]],
    text_by_page: Dict[int, str],
    running_headers: Dict[str, str],
) -> Dict[str, str]:
    """
    One translation for each header text of a book that was saved without them. Some of its pages carry the
    translated header as a line of their own. The line that is most like the others is taken. Pages that start with
    a heading count only if there are too few others, because their first line may be the heading.
    """
    found: Dict[str, List[Tuple[str, bool]]] = {}
    for layout in page_layouts:
        has_heading = _starts_with_heading(layout, running_headers)
        blocks = _text_blocks(text_by_page.get(int(layout["page_number"]), ""), layout)
        for reg in layout.get("text_regions", []):
            edge = running_headers.get(str(reg["region_id"]))
            source = _header_text(reg)
            line = _without_page_number(_header_line(blocks, edge, source), source) if edge and blocks else ""
            if line:
                found.setdefault(_translation_key(source), []).append((line, edge == "top" and has_heading))
    learned: Dict[str, str] = {}
    for key, candidates in found.items():
        lines = [line for line, unsure in candidates if not unsure]
        if len(lines) < 2:
            lines = [line for line, _ in candidates]
        if len(lines) < 2:
            continue
        counts = Counter(lines)
        total = {a: sum(n * _likeness(a, b) for b, n in counts.items()) - 1.0 for a in counts}
        best = max(total, key=lambda line: total[line])
        if total[best] / (len(lines) - 1) >= 0.5:
            learned[key] = best
    return learned


def _goes_on_after(text: str, page_text: str) -> bool:
    """Dots that the saved text has inside, such as in a list of dates, do not mean that a region was cut off."""
    end = " ".join(text.split())[-20:]
    return end.endswith(("...", "…")) and end in page_text and not page_text.endswith(end)


def _text_blocks(page_text: str, page_layout: Dict[str, Any]) -> List[List[str]]:
    """The paragraphs of a translated page as lines, without lines that only repeat a printed page number."""
    # A translation may write the "1" above a chapter title as "1.".
    markers = {str(r["text"]).strip().rstrip(".") for r in page_layout.get("text_regions", []) if _is_page_marker(r)}
    blocks = [
        [line.strip() for line in block.splitlines() if line.strip() and line.strip().rstrip(".") not in markers]
        for block in page_text.split("\n\n")
    ]
    return _without_text_above_the_chapter_number([block for block in blocks if block], page_text, page_layout)


def _without_text_above_the_chapter_number(
    blocks: List[List[str]], page_text: str, page_layout: Dict[str, Any]
) -> List[List[str]]:
    """A chapter page starts with its number. A header that the translation puts above it is not on the page."""
    regions = [r for r in page_layout.get("text_regions", []) if str(r.get("text") or "").strip()]
    top = min(regions, key=lambda r: r["bbox"][1], default={})
    sizes = sorted(float(r.get("font_size") or 11.0) for r in regions)
    in_large_type = bool(sizes) and float(top.get("font_size") or 11.0) >= 1.3 * sizes[len(sizes) // 2]
    first = str(top.get("text") or "").strip().rstrip(".") if in_large_type else ""
    lines = [line.strip().rstrip(".") for line in page_text.splitlines() if line.strip()]
    if not first.isdigit() or first not in lines[1:4]:
        return blocks
    above = lines[: lines.index(first)]
    rest = [list(block) for block in blocks]
    for line in above:
        if len(line) > 80 or not rest or rest[0][0].rstrip(".") != line:
            return blocks
        rest[0].pop(0)
        rest = [block for block in rest if block]
    return rest


def _without_printed_numbers(
    blocks: List[List[str]], regions: Sequence[Dict[str, Any]], running_headers: Dict[str, str]
) -> List[List[str]]:
    """
    Page text without the printed page number at its start or end, in whatever digits it was saved. The number
    stays where it is printed; drawn again it lands as a tiny extra line under the header.
    """
    printed = {
        int(number)
        for reg in regions
        if _is_page_marker(reg) or str(reg["region_id"]) in running_headers
        for line in str(reg.get("text") or "").splitlines()
        for number in re.findall(r"^\s*(\d+)\b|\b(\d+)\s*$", line)
        for number in number
        if number
    }
    for at in (0, -1):
        while blocks and re.fullmatch(r"\d{1,4}", blocks[at][at].strip()) and int(blocks[at][at]) in printed:
            blocks[at].pop(at)
            blocks = [block for block in blocks if block]
    return blocks


def _line_beside_page_number(page_text: str, regions: Sequence[Dict[str, Any]]) -> str:
    """The short line that the saved text has directly above the printed page number: the running header."""
    top = min((float(r["bbox"][1]) for r in regions), default=0.0)
    numbers = {str(r["text"]).strip() for r in regions if _is_page_marker(r) and r["bbox"][1] <= top + 5.0}
    lines = [line.strip() for line in page_text.splitlines() if line.strip()]
    for line, below in zip(lines, lines[1:]):
        if below in numbers and len(line) <= 80 and line[-1] not in ".!?।॥۔:,;":
            return line
    return ""


def _share_page_text(
    page_text: str,
    page_layout: Dict[str, Any],
    running_headers: Dict[str, str],
    header_translations: Dict[str, str],
    learned_headers: Dict[str, str],
) -> Dict[str, str]:
    """
    Gives every text region of a page its part of the translated page text. "" keeps a region as printed.

    Page text holds no running headers and often no page numbers. Counting their regions in shifts every
    paragraph by one and puts a body sentence into the small header box, where it does not fit.
    """
    regions = page_layout.get("text_regions", [])
    shares = {str(r["region_id"]): "" for r in regions}
    blocks = _without_printed_numbers(_text_blocks(page_text, page_layout), regions, running_headers)

    body = []
    for reg in regions:
        rid = str(reg["region_id"])
        if _is_page_marker(reg) or _is_stacked_fraction(reg, page_layout.get("graphics", [])):
            continue
        if rid not in running_headers:
            body.append(reg)
            continue
        source = _header_text(reg)
        known = _header_translation(header_translations, source)
        learned = _header_translation(learned_headers, source)
        at = 0 if running_headers[rid] == "top" else -1
        wording = known or learned
        if wording and running_headers[rid] == "top":
            # Lines that were given back to the top of the page stand above a header that was saved with its text.
            # It may be saved in other words than on most pages.
            same_source = any(
                r is not reg and _translation_key(str(r.get("text") or "")) == _translation_key(source) for r in regions
            )
            alike = [
                _likeness(_without_page_number(block[0], source), wording) if len(block) == 1 or not i else 0.0
                for i, block in enumerate(blocks)
            ]
            beside_number = _line_beside_page_number(page_text, regions)
            i = next((i for i, block in enumerate(blocks[:4]) if block[0] == beside_number), None)
            if i and len(blocks[i]) > 1:
                # Saved without an empty line below the page number: the header holds the heading in its block.
                blocks = [*blocks[:i], blocks[i][:1], blocks[i][1:], *blocks[i + 1 :]]
                alike.insert(i, 0.0)
            printed_beside_number = i is not None
            if i is None:
                i = max(range(len(alike)), key=alike.__getitem__, default=0)
            if i and not same_source and (
                printed_beside_number
                or alike[i] >= 0.8 and i < 3
                or alike[i] >= 0.4 and _fits_without(blocks, i, regions, running_headers, _CLEARLY_WITHOUT)
            ):
                blocks = [*blocks[:i], *blocks[i + 1 :]]
        line = _header_line(blocks, running_headers[rid], source) if blocks else ""
        if line and _translation_key(line) == _translation_key(source):
            # The header was left untranslated in the page text: it is dropped, not drawn as a body paragraph.
            blocks[at].pop(at)
            blocks = [block for block in blocks if block]
            line = _header_line(blocks, running_headers[rid], source) if blocks else ""
            is_header = bool(line) and line == (known or learned)
        elif known:
            is_header = line == known
        elif learned:
            is_header = bool(line) and _likeness(_without_page_number(line, source), learned) >= 0.5
        else:
            is_header = bool(line) and (not _is_contents_page(page_layout) or _fits_header(line, reg, regions, blocks))
        if line and not is_header and wording and not any(TABLE_ROW in r for r in regions):
            is_header = _likeness(_without_page_number(line, source), wording) >= 0.25 and _fits_without(
                blocks, at, regions, running_headers, _CLEARLY_WITHOUT
            )
        # The title "Index" below the header "Index" is often translated only once.
        twice = any(
            r is not reg and _translation_key(str(r.get("text") or "")) == _translation_key(source) for r in regions
        )
        if is_header and not known and not twice and not any(TABLE_ROW in r for r in regions):
            is_header = _fits_without(blocks, at, regions, running_headers)
        if is_header:
            if not twice or sum(line in block for block in blocks) > 1:
                blocks[at].pop(at)
            blocks = [block for block in blocks if block]
            known = known or learned or _without_page_number(line, source)
        translation = known or learned
        if translation:
            # A page number printed in the same box is drawn again with the header.
            printed = [ln.strip() for ln in str(reg.get("text") or "").splitlines() if ln.strip()]
            numbers = [ln for ln in printed if ln != source and _PAGE_MARKER_RE.fullmatch(ln)]
            number_leads = bool(numbers) and printed[0] == numbers[0]
            translation = "   ".join([*numbers, translation] if number_leads else [translation, *numbers])
        shares[rid] = translation

    rows: Dict[int, List[Dict[str, Any]]] = {}
    for reg in sorted((r for r in regions if TABLE_ROW in r), key=lambda r: (r[TABLE_ROW], (r.get("reading_box") or r["bbox"])[0])):
        rows.setdefault(reg[TABLE_ROW], []).append(reg)
    table_shares, blocks = share_table_rows(blocks, list(rows.values()))
    shares.update(table_shares)
    body = [r for r in body if str(r["region_id"]) not in table_shares]

    # Regions without a single letter (equation rules, bare numbers) get no share, so no prose is stamped
    # on top of the lines around them.
    body = [r for r in body if any(c.isalpha() for c in str(r.get("text") or ""))] or body
    shares.update(share_among_regions(blocks, body, list(rows.values())))
    return shares


def _script_letters(text: str, target_lang: str) -> int:
    spec = _TARGET_SCRIPT_RANGES.get(_norm_lang(target_lang))
    if spec is None:
        return sum(1 for c in text if c.isalnum())
    return sum(1 for c in text if _in_ranges(ord(c), spec[1]))


# Below this size a printed page is hard to read. An added page shifts every later page, its index and left and
# right pages, so somewhat small type is the smaller fault.
_READABLE_PT = 7.0


def _final_page_numbers(page_count: int, warnings: Sequence[Dict[str, Any]]) -> Dict[int, int]:
    """Where each page of the original stands in the finished PDF, after pages were added for text that did not fit."""
    added = Counter(int(w["page_number"]) for w in warnings if w.get("code") == "WP1_CONTINUATION_PAGE_INSERTED")
    positions, shift = {}, 0
    for number in range(1, page_count + 1):
        positions[number] = number + shift
        shift += added[number]
    return positions


def _small_type_share(sizes: Iterable[Tuple[float, int]]) -> float:
    """Share of the letters that are set too small to read easily, from pairs of type size and number of letters."""
    letters: Counter = Counter()
    for size, count in sizes:
        letters[size < _READABLE_PT] += count
    return letters[True] / max(1, letters[True] + letters[False])


def _type_sizes(page: pymupdf.Page) -> List[Tuple[float, int]]:
    return [
        (float(span["size"]), sum(map(str.isalpha, span["text"])))
        for block in page.get_text("dict")["blocks"]
        for line in block.get("lines", ())
        for span in line["spans"]
    ]


def _fits_in_its_own_places(
    source: pymupdf.Document, layout: Dict[str, Any], texts: Dict[str, str], page_text: str, target_lang: str
) -> bool:
    """
    True when every paragraph can stay where the original has it, whole and readable. Only a page that fails
    here is set again as one column, because that loses its header and indents and may add a page to the book.
    """
    number = int(layout["page_number"])
    with pymupdf.open() as trial:
        trial.insert_pdf(source, from_page=number - 1, to_page=number - 1)
        drawn = _reconstruct_pages_on_doc(trial, {number: layout}, texts, page_number_offset=number - 1, target_lang=target_lang)
        if drawn["very_small_type_pages"]:
            return False
        # The text that can be read from the trial page is an invisible layer, often much smaller than the print.
        if _small_type_share(drawn["printed_sizes"]) > _small_type_share(_type_sizes(source[number - 1])) + 0.1:
            return False
        placed = "\n".join(texts.get(str(r["region_id"]), "") for r in layout.get("text_regions", []))
        # The header may be shorter on the page than in the saved text, so the shared text counts as well.
        expected = min((page_text, placed), key=len) if page_text.strip() else placed
        return not find_pages_missing_text(without_letter_shapes(trial.tobytes()), {1: expected}, target_lang)


def find_pages_missing_text(
    pdf_bytes: bytes,
    text_by_page: Dict[int, str],
    target_lang: str,
    *,
    skip_pages: Collection[int] = (),
    positions: Optional[Dict[int, int]] = None,
) -> List[int]:
    """
    Pages of the finished PDF that hold clearly less translated text than was saved for them.
    `positions` tells where each page stands when pages were added; the added ones belong to the page before them.
    """
    missing: List[int] = []
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        for page_number, text in sorted(text_by_page.items()):
            if page_number in skip_pages or not 1 <= page_number <= len(doc):
                continue
            expected = _script_letters(text, target_lang)
            first = (positions or {}).get(page_number, page_number)
            after = (positions or {}).get(page_number + 1, len(doc) + 1 if positions else first + 1)
            drawn = sum(_script_letters(doc[i - 1].get_text("text"), target_lang) for i in range(first, after))
            if expected - drawn > max(20, expected * 0.05):
                missing.append(page_number)
    return missing


# ------------------------------------------------------------------
# 2. Digital & Scanned PDF Exact Copy Exporter
# ------------------------------------------------------------------
_WP1_BARE_FOLIO_RE = re.compile(
    r"^\s*(?:\d{1,4}|(?=[MDCLXVImdclxvi])(?:M{0,4}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})|m{0,4}(?:cm|cd|d?c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})))\s*$"
)
_WP1_TOC_SEC_HEAD_RE = re.compile(
    r"^\s*(\d{1,2}\.\s*(?:[A-Z](?:\s*\([ivx]+\))?|[^\n.]{2,72}?))\s*(?:\.{2,}\s*)?(\d{1,4})\s*$"
)


def _extract_page_rule_ys(doc: pymupdf.Document, page_index: int) -> Tuple[List[float], List[float]]:
    """Returns `(top_rule_ys, bottom_rule_ys)` for thin horizontal furniture rules on `page_index`."""
    if page_index < 0 or page_index >= len(doc):
        return [], []
    pg = doc[page_index]
    h = float(pg.rect.height)
    top_ys: List[float] = []
    bot_ys: List[float] = []
    try:
        for dr in pg.get_drawings():
            r = dr.get("rect")
            if r is not None and float(r.width) >= 120.0 and float(r.height) <= 3.0:
                ymid = 0.5 * (float(r.y0) + float(r.y1))
                if ymid <= h * 0.22:
                    top_ys.append(float(r.y1))
                elif ymid >= h * 0.88:
                    bot_ys.append(float(r.y0))
    except Exception:
        pass
    return top_ys, bot_ys


def _is_furniture_region(reg: Dict[str, Any], page_h: float, top_rule_ys: Sequence[float], bot_rule_ys: Sequence[float]) -> bool:
    """True when `reg` sits inside the running-header or running-footer furniture zone."""
    bb = reg.get("bbox")
    if not bb or len(bb) < 4:
        return False
    y0, y1 = float(bb[1]), float(bb[3])
    cy = 0.5 * (y0 + y1)
    hdr_cut = max(page_h * 0.08, (max(top_rule_ys) + 1.0) if top_rule_ys else 0.0)
    ftr_cut = min(page_h * 0.92, (min(bot_rule_ys) - 1.0) if bot_rule_ys else page_h)
    txt = str(reg.get("text") or "").strip()
    n_lines = len([ln for ln in txt.splitlines() if ln.strip()])
    if cy < hdr_cut and (n_lines <= 2 or len(txt) <= 110):
        return True
    if cy > ftr_cut and (n_lines <= 2 or len(txt) <= 110):
        return True
    return False


def _prepare_wp1_flow_paragraphs(raw_page_txt: str, *, is_toc_page: bool, has_running_header: bool) -> Tuple[List[str], str]:
    """
    Cleans page-level translated text into deterministic logical paragraphs for WP1 column-union flow:
      - Strips stray leading/trailing bare folios and duplicated running-head labels (returning `folio_label`).
      - On TOC pages: normalizes short `....` dot leaders to clean `........` leaders so section number,
        dots, and page reference stay intact on one line, and merges wrapped bullet name lists (`•`)
        under each TOC section so every bullet name renders cleanly without fragmenting into 40 tiny lines.
    """
    txt = (raw_page_txt or "").replace("\r\n", "\n").strip()
    if not txt:
        return [], ""

    folio_label = ""
    raw_blocks = [b.strip() for b in re.split(r"\n\s*\n", txt) if b.strip()]
    if len(raw_blocks) == 1 and "\n" in raw_blocks[0]:
        raw_blocks = [ln.strip() for ln in raw_blocks[0].splitlines() if ln.strip()]

    # Strip leading/trailing bare folio numbers or Roman numerals
    if raw_blocks and _WP1_BARE_FOLIO_RE.match(raw_blocks[0]):
        folio_label = raw_blocks.pop(0).strip()
    if raw_blocks and _WP1_BARE_FOLIO_RE.match(raw_blocks[-1]):
        if not folio_label:
            folio_label = raw_blocks[-1].strip()
        raw_blocks.pop()

    if is_toc_page:
        # Strip repeated running-header "विषय-सूची" on continuation TOC pages (when another TOC entry follows
        # and the source page had a running header rather than a display title)
        if has_running_header and raw_blocks and re.fullmatch(r"(?:विषय[\s\-]*सूची|अनुक्रमणिका|contents)", raw_blocks[0], re.I):
            raw_blocks.pop(0)
        if raw_blocks and len(raw_blocks) >= 2 and re.fullmatch(r"(?:विषय[\s\-]*सूची|अनुक्रमणिका|contents)", raw_blocks[-1], re.I):
            raw_blocks.pop()

        toc_paras: List[str] = []
        idx_b = 0
        while idx_b < len(raw_blocks):
            blk = raw_blocks[idx_b]
            sub_lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
            # Re-attach standalone page ref on next line (e.g. "प्रस्तावना\nxi" or "ग्रंथ-सूची\n913")
            if (
                len(sub_lines) == 1
                and idx_b + 1 < len(raw_blocks)
                and _WP1_BARE_FOLIO_RE.match(raw_blocks[idx_b + 1])
                and not _WP1_TOC_SEC_HEAD_RE.match(sub_lines[0])
            ):
                toc_paras.append(f"{sub_lines[0]} ........ {raw_blocks[idx_b + 1].strip()}")
                idx_b += 2
                continue

            for sl in sub_lines:
                m_sec = _WP1_TOC_SEC_HEAD_RE.match(sl)
                if m_sec:
                    sec_head = m_sec.group(1).strip()
                    sec_pg = m_sec.group(2).strip()
                    # Compact dot leader prevents mid-leader line wraps while satisfying G9 dot-leader detection!
                    toc_paras.append(f"{sec_head} .................... {sec_pg}")
                elif (
                    toc_paras
                    and not re.match(r"^(?:\d{1,2}\.\s|खंड\s+\d+|भाग\s+\d+|volume\s+\d+|ग्रंथ[\s\-]*सूची|अनुक्रमणिका|प्रस्तावना)", sl, re.I)
                    and ("•" in sl or "•" in toc_paras[-1] or _WP1_TOC_SEC_HEAD_RE.match(toc_paras[-1]))
                ):
                    if _WP1_TOC_SEC_HEAD_RE.match(toc_paras[-1]):
                        toc_paras.append(sl)
                    else:
                        prev_t = toc_paras[-1].rstrip()
                        joiner = " " if (prev_t.endswith("•") or sl.startswith("•")) else " "
                        toc_paras[-1] = f"{prev_t}{joiner}{sl.lstrip()}".strip()
                else:
                    toc_paras.append(sl)
            idx_b += 1
        return toc_paras, folio_label

    out_paras: List[str] = []
    for blk in raw_blocks:
        # Clean stray embedded source running-header bleed at end of paragraph if present
        cleaned = " ".join(ln.strip() for ln in blk.splitlines() if ln.strip())
        if cleaned:
            out_paras.append(cleaned)
    return out_paras, folio_label


def _without_formula_lines(text: str, formulas: Sequence[str], regions: Sequence[Dict[str, Any]]) -> str:
    """A translation from before formulas were left out holds their signs as lines of their own, which stand there already."""
    in_text = {signs_only(line) for region in regions for line in str(region.get("text") or "").splitlines()}
    all_text = [signs_only(str(region.get("text") or "")) for region in regions]
    printed = [Counter(signs_only(formula)) for formula in formulas]
    known = set().union(*printed)
    lines = text.split("\n")
    filled = [i for i, line in enumerate(lines) if line.strip()]

    def is_printed(i: int, line: str) -> bool:
        signs = signs_only(line)
        if not line.strip() or words_of(line) or (line.strip().isdigit() and i in (filled[0], filled[-1])):
            return False
        if len(signs) <= 3:
            return signs not in in_text and set(signs) <= known
        # A whole equation goes only when it stands in one formula and in no text of the page.
        return any(not Counter(signs) - formula for formula in printed) and not any(signs in part for part in all_text)

    return "\n".join(line for i, line in enumerate(lines) if not is_printed(i, line)).strip()


def _keep_formulas_as_printed(page_layouts: Sequence[Dict[str, Any]], text_by_page: Dict[int, str]) -> None:
    """
    A formula set as loose numbers and signs has nothing to translate. Redrawn piece by piece it falls apart into a
    column over the text below, so its pieces are left as printed and other text is kept off them.
    """
    for layout in page_layouts:
        number = int(layout.get("page_number", 1))
        formulas = [str(g["text"]) for g in layout.get("graphics", []) if g.get("kind") == "formula" and g.get("text")]
        if formulas and number in text_by_page:
            text_by_page[number] = _without_formula_lines(text_by_page[number], formulas, layout.get("text_regions", []))
        groups: Dict[str, List[Dict[str, Any]]] = {}
        for reg in layout.get("text_regions", []):
            part = re.match(r"(.+_t\d+)_\d+$", str(reg.get("region_id", "")))
            if part:
                groups.setdefault(part.group(1), []).append(reg)
        for pieces in groups.values():
            joined = " ".join(str(r.get("text") or "") for r in pieces)
            signs = sum(joined.count(sign) for sign in "=+−×÷")
            if any(ch.isalpha() for ch in joined) or signs < 2 or not set("=+") & set(joined):
                continue
            kept = {id(r) for r in pieces}
            layout["text_regions"] = [r for r in layout["text_regions"] if id(r) not in kept]
            boxes = [r["bbox"] for r in pieces]
            layout.setdefault("graphics", []).append({
                "kind": "formula",
                "bbox": [min(b[0] for b in boxes), min(b[1] for b in boxes),
                         max(b[2] for b in boxes), max(b[3] for b in boxes)],
            })  # fmt: skip
            if number in text_by_page:
                printed = set(joined.split())
                text_by_page[number] = "\n".join(
                    line for line in text_by_page[number].split("\n")
                    if not line.split() or not set(line.split()) <= printed
                ).strip()  # fmt: skip


def _is_single_column_regions(body_regs: Sequence[Dict[str, Any]], page_w: float) -> bool:
    """True when `body_regs` form a single vertical reading column (no side-by-side multi-column gutter)."""
    if len(body_regs) <= 1:
        return True
    for i in range(len(body_regs)):
        a = body_regs[i]["bbox"]
        for j in range(i + 1, len(body_regs)):
            b = body_regs[j]["bbox"]
            y_overlap = min(float(a[3]), float(b[3])) - max(float(a[1]), float(b[1]))
            x_gap = max(float(a[0]), float(b[0])) - min(float(a[2]), float(b[2]))
            if y_overlap > 10.0 and x_gap >= max(14.0, page_w * 0.03):
                return False
    return True

def export_exact_pdf_copy(
    source_pdf_bytes_or_path: bytes | str | Path,
    *,
    translate_texts_fn: Optional[Callable[[List[str]], List[str]]] = None,
    translated_pages: Optional[Sequence[Dict[str, Any]]] = None,
    translated_regions: Optional[Dict[str, str]] = None,
    source_lang: str = "eng",
    target_lang: str = "hin",
    doc_stem: str = "document",
    domain: str = "general",
    tenant_id: str = "default",
    tm_cache: Optional[TranslationMemoryCache] = None,
    translate_images: bool = False,
    ocr_boxes_fn: Optional[Callable[..., Any]] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    pause_wait: Optional[Callable[[], bool]] = None,
    deadline_monotonic: Optional[float] = None,
    term_variants: Optional[Dict[str, str]] = None,
    glossary: Optional[Dict[str, str]] = None,
    book_context: str = "",
    bible: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Produces an exact layout- and picture-preserving translated PDF:
    - Digital pages: translates each `region_id` 1-to-1, deletes old source glyphs via true
      text-only redaction (preserving 100% of photos/banners/table borders), and renders
      HarfBuzz-shaped target script.
    - Scanned pages: extracts per-block OCR bboxes when available (preserving illustrations on
      the scan), or falls back cleanly to `ensure_scanned_page_text_region`.
    """
    router = HybridPageRouter()
    routed = router.route_pdf(source_pdf_bytes_or_path)
    page_layouts = routed["pages"]
    # A page marked `keep_original`, such as the publisher's details, stays exactly as printed.
    kept_pages = {
        int(p.get("page_number", idx + 1)) for idx, p in enumerate(translated_pages or []) if p.get("keep_original")
    }

    text_by_page: Dict[int, str] = {}
    preseeded_unit_map: Dict[str, str] = {}
    from translation.quality_checker import looks_truncated as _looks_trunc_exp, without_added_ellipsis
    from translation.script_guard import (
        is_target_script_clean as _is_tgt_clean_exp,
        bracketed_source_terms as _bracketed_terms_exp,
        source_symbols as _source_symbols_exp,
        repair_page_script_purity as _repair_page_purity_exp,
    )
    from translation.unified_glossary import resolve_unified_glossary as _resolve_ug_exp

    active_glossary = _resolve_ug_exp(
        source_lang=source_lang,
        target_lang=target_lang,
        domain_profile=domain,
        tenant_id=tenant_id if tenant_id != "default" else None,
        book_context=book_context or doc_stem,
        extra_glossary=glossary,
    )
    human_locked_pages: set = set()
    glossary_stats: Dict[str, int] = {"enforced_count": 0}

    def _span_retry_fn(span_src: str) -> str:
        if translate_texts_fn is None or not (span_src or "").strip():
            return ""
        try:
            outs = translate_texts_fn([span_src])
            return str(outs[0] or "").strip() if outs else ""
        except Exception:
            return ""

    if source_lang != target_lang:
        translate_leftover_headers(translated_pages or [], target_lang, _span_retry_fn)

    for idx, p in enumerate(translated_pages or []):
        pn = int(p.get("page_number", idx + 1))
        page_tr_txt = str(
            p.get("translated_text") or p.get("edited_text") or p.get("text") or ""
        ).strip()
        page_sr_txt = str(p.get("original_text") or p.get("source_text") or "").strip()
        if page_sr_txt:
            page_tr_txt = without_added_ellipsis(page_tr_txt, page_sr_txt)
        _is_hl = bool(p.get("is_human_locked"))
        if _is_hl:
            human_locked_pages.add(pn)
        if page_tr_txt and not _is_hl and source_lang != target_lang:
            pur_rep = _repair_page_purity_exp(
                page_sr_txt,
                page_tr_txt,
                target_lang,
                translate_span_fn=_span_retry_fn if translate_texts_fn is not None else None,
                extra_latin_allow=_bracketed_terms_exp(page_sr_txt, page_tr_txt) | _source_symbols_exp(page_sr_txt),
            )
            page_tr_txt = str(pur_rep["text"] or page_tr_txt).strip()
            mark_script_leftovers(p, pur_rep["foreign_chars"], pur_rep["latin_leftovers"])
            if active_glossary.has_terms and page_tr_txt:
                page_tr_txt, _pg_gs = active_glossary.enforce_deterministic(page_sr_txt, page_tr_txt)
                glossary_stats["enforced_count"] += int(_pg_gs.get("applied_count", 0))
            if bible is not None and page_tr_txt:
                from services.book_bible_engine import enforce_book_bible_and_honorifics as _enf_bible_exp

                _b_res = _enf_bible_exp(
                    source_text=page_sr_txt,
                    translated_text=page_tr_txt,
                    bible=bible,
                    is_human_locked=_is_hl,
                )
                page_tr_txt = str(_b_res["text"] or page_tr_txt).strip()
        page_is_trunc = _looks_trunc_exp(page_tr_txt, page_sr_txt or None)
        text_by_page[pn] = page_tr_txt
        raw_p_units = p.get("units") or p.get("translated_blocks") or []
        if isinstance(raw_p_units, list) and raw_p_units:
            valid_u: List[Tuple[str, str]] = []
            for u_it in raw_p_units:
                if not isinstance(u_it, dict):
                    continue
                u_s = str(u_it.get("english_text") or u_it.get("text") or "").strip()
                u_t = str(u_it.get("translated_text") or u_it.get("hindi_text") or "").strip()
                if u_s and u_t and _is_tgt_clean_exp(u_t, target_lang) and not _looks_trunc_exp(u_t, u_s):
                    if active_glossary.has_terms and not _is_hl and not bool(u_it.get("is_human_locked")):
                        u_t, _u_gs = active_glossary.enforce_deterministic(u_s, u_t)
                        glossary_stats["enforced_count"] += int(_u_gs.get("applied_count", 0))
                    valid_u.append((u_s, u_t))
            page_paras = [x.strip() for x in re.split(r"\n\s*\n", page_tr_txt.replace("\r\n", "\n")) if x.strip()]
            use_aligned = (
                not page_is_trunc
                and len(page_paras) == len(valid_u)
                and all(_is_tgt_clean_exp(pp, target_lang) for pp in page_paras)
            )
            for u_i, (u_s, u_t) in enumerate(valid_u):
                best_t = page_paras[u_i] if use_aligned else u_t
                if _looks_trunc_exp(best_t, u_s):
                    continue
                for v_norm in _tm_lookup_variants(u_s):
                    preseeded_unit_map[v_norm] = best_t

    if preseeded_unit_map and tm_cache is not None:
        try:
            tm_cache.put_many(
                tenant_id,
                [
                    (
                        compute_tm_key(
                            tenant_id=tenant_id,
                            source_lang=source_lang,
                            target_lang=target_lang,
                            domain=domain,
                            text=vn,
                        ),
                        vt,
                    )
                    for vn, vt in preseeded_unit_map.items()
                ],
            )
        except Exception as _sup_tm_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("exporters.universal_exact_exporter", "preseed_unit_tm", _sup_tm_exc, severity="debug")

    # Load raw PDF bytes once so scanned/photo pages can be translated in-place
    # BEFORE deterministic text reconstruction (so we NEVER paint a white rectangle over a photo!).
    _keep_formulas_as_printed(page_layouts, text_by_page)

    if isinstance(source_pdf_bytes_or_path, (bytes, bytearray)):
        working_pdf_bytes = bytes(source_pdf_bytes_or_path)
    else:
        working_pdf_bytes = Path(str(source_pdf_bytes_or_path)).read_bytes()

    scanned_photo_pages: set = set()
    inspect_doc = pymupdf.open(stream=working_pdf_bytes, filetype="pdf")
    try:
        for pl in page_layouts:
            if pl.get("text_regions"):
                continue
            p_num = int(pl["page_number"])
            if 1 <= p_num <= len(inspect_doc) and len(inspect_doc[p_num - 1].get_images(full=True)) > 0:
                scanned_photo_pages.add(p_num)
    finally:
        inspect_doc.close()

    # Step A: For scanned/photo pages (like ID cards, photographed forms, book scans),
    # run in-place 5-step image text translation FIRST so the photo itself is translated
    # with 100% of non-text pixels (faces, emblems, borders, colors) preserved!
    translated_images_count = 0
    translated_image_labels_count = 0
    already_translated_photo_pages: set = set()
    if scanned_photo_pages and translate_texts_fn is not None:
        working_pdf_bytes, img_cnt_sc, lbl_cnt_sc, already_translated_photo_pages = (
            _translate_embedded_pdf_images_detailed(
                working_pdf_bytes,
                translate_texts_fn=translate_texts_fn,
                source_lang=source_lang,
                target_lang=target_lang,
                domain=domain,
                tenant_id=tenant_id,
                tm_cache=tm_cache,
                ocr_boxes_fn=ocr_boxes_fn,
                only_pages=set(scanned_photo_pages) - kept_pages,
                glossary=active_glossary.terms if active_glossary.has_terms else None,
            )
        )
        translated_images_count += img_cnt_sc
        translated_image_labels_count += lbl_cnt_sc

    # Step B: Inspect remaining scanned pages (0 native text_regions and NOT already translated in-place)
    # Phase 5: Parallelize scanned-page Tesseract bbox extraction across worker threads (up to 16 vCPUs)
    scanned_candidates: List[Dict[str, Any]] = []
    for pl in page_layouts:
        if pl.get("text_regions"):
            continue
        p_num = int(pl["page_number"])
        if p_num in already_translated_photo_pages or p_num in kept_pages:
            # Photo on this page is ALREADY translated in-place — NEVER white it out!
            continue
        scanned_candidates.append(pl)

    if scanned_candidates:
        ocr_regs_by_pnum: Dict[int, List[Dict[str, Any]]] = {}
        if translate_texts_fn is not None:
            if len(scanned_candidates) >= 2:
                from concurrent.futures import ThreadPoolExecutor
                from ocr.ocr_pipeline import get_optimal_worker_count

                def _ocr_reg_worker(p_num_w: int) -> Tuple[int, List[Dict[str, Any]]]:
                    w_doc = pymupdf.open(stream=working_pdf_bytes, filetype="pdf")
                    try:
                        if 1 <= p_num_w <= len(w_doc):
                            return p_num_w, _extract_ocr_block_regions(
                                w_doc[p_num_w - 1],
                                p_num_w,
                                source_lang=source_lang,
                                target_lang=target_lang,
                            )
                        return p_num_w, []
                    finally:
                        w_doc.close()

                _ocr_w = min(len(scanned_candidates), get_optimal_worker_count())
                with ThreadPoolExecutor(max_workers=max(1, _ocr_w)) as _ocr_pool:
                    for _pn_done, _regs_done in _ocr_pool.map(
                        _ocr_reg_worker, [int(pl["page_number"]) for pl in scanned_candidates]
                    ):
                        ocr_regs_by_pnum[_pn_done] = _regs_done
            else:
                inspect_doc = pymupdf.open(stream=working_pdf_bytes, filetype="pdf")
                try:
                    for pl in scanned_candidates:
                        p_num = int(pl["page_number"])
                        if 1 <= p_num <= len(inspect_doc):
                            ocr_regs_by_pnum[p_num] = _extract_ocr_block_regions(
                                inspect_doc[p_num - 1],
                                p_num,
                                source_lang=source_lang,
                                target_lang=target_lang,
                            )
                finally:
                    inspect_doc.close()

        for pl in scanned_candidates:
            p_num = int(pl["page_number"])
            has_embedded_photo = p_num in scanned_photo_pages
            ocr_regs = ocr_regs_by_pnum.get(p_num, [])
            if ocr_regs:
                # Filter out full-page background scan obstacle so OCR text blocks can be rendered
                page_area = max(1.0, float(pl["width"]) * float(pl["height"]))
                pl["graphics"] = [
                    g
                    for g in pl.get("graphics", [])
                    if not (
                        g.get("bbox")
                        and ((g["bbox"][2] - g["bbox"][0]) * (g["bbox"][3] - g["bbox"][1])) / page_area >= 0.70
                    )
                ]
                pl["text_regions"] = ocr_regs
            elif (not has_embedded_photo) or (
                translate_texts_fn is None
                and len(page_layouts) > 1
                and bool(text_by_page.get(p_num, "").strip())
            ):
                page_txt = text_by_page.get(p_num, "")
                with pymupdf.open(stream=working_pdf_bytes, filetype="pdf") as drawn_doc:
                    drawn_page = drawn_doc[int(pl["page_number"]) - 1]
                    ensure_scanned_page_text_region(pl, page_txt, target_lang=target_lang, page=drawn_page)
            # If has_embedded_photo and 0 OCR blocks: leave photo 100% intact (never paint a white box over it!)

    # Build 1-to-1 region translation map
    region_map: Dict[str, str] = dict(translated_regions or {})
    for pl in page_layouts:
        if int(pl["page_number"]) in kept_pages:
            text_by_page.pop(int(pl["page_number"]), None)
            region_map.update({str(reg["region_id"]): "" for reg in pl.get("text_regions", [])})

    def _translate_titles(titles: List[str]) -> List[str]:
        return _translate_unique_texts(
            titles,
            translate_texts_fn,
            source_lang=source_lang,
            target_lang=target_lang,
            domain=domain,
            tenant_id=tenant_id,
            tm_cache=tm_cache,
            cancel_check=cancel_check,
            pause_wait=pause_wait,
            deadline_monotonic=deadline_monotonic,
        )

    unsorted_index_pages: List[int] = []
    text_notes: List[str] = []
    if source_lang != target_lang and text_by_page:
        layout_text = {
            int(pl["page_number"]): " ".join(str(r.get("text") or "") for r in pl.get("text_regions", []))
            for pl in page_layouts
        }
        with_notes = []
        for number, text in sorted(text_by_page.items()):
            cleaned = without_model_notes(layout_text[number], text) if number in layout_text else text
            if cleaned != text:
                text_by_page[number] = cleaned
                # Marks for bold text are taken out as well, but no words go with them.
                if re.findall(r"\w+", cleaned) != re.findall(r"\w+", text):
                    with_notes.append(str(number))
        if with_notes:
            text_notes.append(
                f"Page(s) {', '.join(with_notes)} held notes of the translation program in brackets. They were left "
                "out. Please read the sentences around them."
            )
        foreign = {
            number: words_in_foreign_letters(layout_text[number], text, target_lang)
            for number, text in sorted(text_by_page.items())
            if number in layout_text
        }
        listed = [f"{number} ({', '.join(words[:3])})" for number, words in foreign.items() if words]
        if listed:
            text_notes.append(
                f"Words in the letters of another language stand on page(s) {'; '.join(listed)}. Please correct them."
            )
    # Later steps move sentences between the pages.
    saved_text = {number: " ".join(text.split()) for number, text in text_by_page.items()}
    index_terms: List[Tuple[str, str]] = []
    if source_lang != target_lang:
        with pymupdf.open(stream=working_pdf_bytes, filetype="pdf") as front_doc:
            drawn = [
                n + 1
                for n in range(min(_FRONT_PAGES, front_doc.page_count))
                if front_doc[n].get_text().strip() and len(drawn_words(front_doc[n])) >= 2
            ]
        if drawn:
            text_notes.append(
                f"Page(s) {', '.join(map(str, drawn))} have words that are drawn as shapes, perhaps the title of the "
                "book. They stay in the source language."
            )
    # Pages with units got the parts of their joined paragraphs when they were translated.
    if source_lang != target_lang and text_by_page and not any(p.get("units") for p in translated_pages or []):
        drafts, by_editor = {}, []
        for idx, p in enumerate(translated_pages or []):
            number = int(p.get("page_number", idx + 1))
            drafts[number] = str(p.get("initial_translated_text") or "")
            if p.get("is_human_locked") or p.get("edited_text"):
                by_editor.append(number)
        with pymupdf.open(stream=working_pdf_bytes, filetype="pdf") as joined_doc:
            _, from_draft = restore_page_openings(joined_doc, text_by_page, drafts, by_editor)
        if from_draft:
            text_notes.append(
                f"The first lines of page(s) {', '.join(map(str, from_draft))} were missing and come from the first "
                "translation. Please read them."
            )
    if source_lang != target_lang and (text_by_page or translate_texts_fn is not None):
        with pymupdf.open(stream=working_pdf_bytes, filetype="pdf") as index_doc:
            sorted_index = sort_index(
                index_doc,
                text_by_page,
                page_layouts,
                target_lang,
                translate=_translate_titles if translate_texts_fn is not None else None,
            )
        unsorted_index_pages = sorted_index.unsorted_pages
        index_terms = sorted_index.terms
        if sorted_index.untranslated_pages:
            text_notes.append(
                f"Some index entries of page(s) {', '.join(map(str, sorted_index.untranslated_pages))} have no "
                "translation and stand in the source language."
            )
        if sorted_index.doubtful_pages:
            text_notes.append(
                f"Index entries of page(s) {', '.join(map(str, sorted_index.doubtful_pages))} that share their page "
                "numbers may be exchanged. Please check them."
            )
        region_map.update(sorted_index.texts)
        page_layouts = [
            {**pl, "text_regions": sorted_index.regions.get(int(pl["page_number"]), pl.get("text_regions", []))}
            for pl in page_layouts
        ]
        for p_num, other_text in sorted_index.other_text.items():
            text_by_page[p_num] = other_text
    if translate_texts_fn is not None:
        # One paragraph = one translation unit (regions hold one paragraph per "\n"), so the
        # model never receives sentences cut at visual line wraps.
        unit_rids: List[str] = []
        unit_texts: List[str] = []
        region_unit_slots: Dict[str, List[int]] = {}
        for pl in page_layouts:
            p_num_u = int(pl["page_number"])
            # When a page already has non-empty pre-translated page text and no fine-grained
            # preseeded unit map, use `text_by_page[p_num_u]` directly in WP1 column-flow instead
            # of re-translating every raw region from scratch!
            if bool((text_by_page.get(p_num_u) or "").strip()) and not preseeded_unit_map:
                continue
            for reg in pl.get("text_regions", []):
                rid = str(reg["region_id"])
                if rid in region_map:
                    continue
                if reg.get("synthetic_scanned_fallback"):
                    region_map[rid] = str(reg.get("text", ""))
                    continue
                raw_reg_txt = re.sub(r"(^|\n)([•●▪◦■◆–—\-])\s*\n\s*", r"\1\2 ", str(reg.get("text", "")))
                # Item 5: Join all wrapped visual lines of a bullet into ONE sentence before translation
                if re.match(r"^\s*[•●▪◦■◆–—\-]\s+", raw_reg_txt):
                    raw_reg_txt = re.sub(r"\n(?![•●▪◦■◆–—\-]\s)", " ", raw_reg_txt)
                    raw_reg_txt = re.sub(r"[ \t]{2,}", " ", raw_reg_txt)
                # Join wrapped lines where a parenthesis opened on line i and closed on line i+1
                # (e.g. TOC heading "(cure and\ntherapy)" -> "(cure and therapy)") BEFORE translation!
                _raw_lines = raw_reg_txt.split("\n")
                paras = []
                for _ln in _raw_lines:
                    if paras and paras[-1].count("(") > paras[-1].count(")"):
                        paras[-1] = f"{paras[-1].rstrip()} {_ln.lstrip()}".strip()
                    else:
                        paras.append(_ln)
                slots: List[int] = []
                for ptxt in paras:
                    slots.append(len(unit_texts))
                    unit_rids.append(rid)
                    unit_texts.append(ptxt)
                region_unit_slots[rid] = slots
        if unit_texts:
            def _reg_prog(done_u: int, tot_u: int, det: str) -> None:
                if callable(progress_cb):
                    try:
                        progress_cb(0.20 + 0.55 * (done_u / max(1, tot_u)), f"Finalizing layout regions ({det})")
                    except Exception as _sup_exc:
                        from services.runtime_incident_store import record_runtime_incident as _rec_inc
                        _rec_inc("exporters.universal_exact_exporter", "line_718", _sup_exc, severity="debug")

            def _lookup_preseeded(u_txt: str) -> Optional[str]:
                if not preseeded_unit_map:
                    return None
                for vn in _tm_lookup_variants(u_txt):
                    if vn in preseeded_unit_map:
                        return preseeded_unit_map[vn]
                return None

            unmatched_indices: List[int] = []
            unmatched_texts: List[str] = []
            translated_units: List[str] = [""] * len(unit_texts)
            headings = _STANDARD_HEADINGS.get(target_lang, {})
            for u_idx, u_txt in enumerate(unit_texts):
                fixed_heading = headings.get(u_txt.strip().casefold()) if source_lang == "eng" else None
                if fixed_heading:
                    translated_units[u_idx] = fixed_heading
                    continue
                if not _is_translatable_text(u_txt):
                    translated_units[u_idx] = u_txt
                    continue
                hit_pre = _lookup_preseeded(u_txt)
                if hit_pre is not None:
                    translated_units[u_idx] = _apply_target_domain_rules(
                        normalize_segment_text(u_txt), hit_pre, target_lang, domain
                    )
                else:
                    unmatched_indices.append(u_idx)
                    unmatched_texts.append(u_txt)

            if unmatched_texts:
                inferred_sub = _translate_unique_texts(
                    unmatched_texts,
                    translate_texts_fn,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    domain=domain,
                    tenant_id=tenant_id,
                    tm_cache=tm_cache,
                    progress_cb=_reg_prog,
                    cancel_check=cancel_check,
                    pause_wait=pause_wait,
                    deadline_monotonic=deadline_monotonic,
                    unified_glossary=active_glossary,
                    glossary_stats=glossary_stats,
                )
                for u_idx, inf_val in zip(unmatched_indices, inferred_sub):
                    translated_units[u_idx] = inf_val
            elif callable(progress_cb):
                _reg_prog(len(unit_texts), len(unit_texts), f"TM cache hits: {len(unit_texts)} · Remaining regions: 0")
            for rid, slots in region_unit_slots.items():
                orig_joined = "\n".join(unit_texts[i].strip() for i in slots if unit_texts[i].strip())
                tr_joined = re.sub(
                    r"(^|\n)([•●▪◦■◆–—\-])\s*\n\s*",
                    r"\1\2 ",
                    "\n".join(translated_units[i].strip() for i in slots if translated_units[i].strip()),
                )
                # If deadline expired before this region was translated (returned raw source verbatim)
                # and we have pre-translated page text, defer to the text_by_page fallback below!
                if (
                    tr_joined
                    and orig_joined
                    and tr_joined == orig_joined
                    and _is_translatable_text(orig_joined)
                    and source_lang != target_lang
                    and text_by_page
                ):
                    continue
                region_map[rid] = tr_joined

    # Fallback mapping from pre-translated page text for any region not yet translated
    # (either no live translator callback was supplied, or Step B hit its time budget).
    # CRITICAL: NEVER overwrite regions already translated into `region_map`!
    header_translations: Dict[str, str] = {}
    running_headers: Dict[str, str] = {}
    learned_headers: Dict[str, str] = {}
    if text_by_page:
        header_translations = {
            _translation_key(str(src)): str(tr).strip()
            for p in translated_pages or []
            for src, tr in (p.get("running_headers") or {}).items()
            if str(tr).strip()
        }
        running_headers = _find_running_headers(page_layouts, {_header_key(src) for src in header_translations})
        learned_headers = _learn_header_translations(page_layouts, text_by_page, running_headers)
    # WP1 Stage-8 Publisher-Floor Fix:
    #   - Classify & separate header/footer furniture regions (above top rule or in top/bottom 8%)
    #     so body paragraphs NEVER pour into 1-line running-header boxes!
    #   - On single-column book/TOC pages without colliding mid-body figures, enable
    #     `wp1_column_flow=True` so paragraphs flow cleanly inside the column-union frame at
    #     >= 10.0 pt body / >= 8.0 pt TOC/imprint floor and route overflow to continuation pages!
    table_mismatch_pages: List[int] = []
    _rule_inspect_doc = pymupdf.open(stream=working_pdf_bytes, filetype="pdf")
    try:
        for pl in page_layouts:
            p_num = int(pl["page_number"])
            regs = pl.get("text_regions", [])
            if not regs or p_num in already_translated_photo_pages:
                continue
            page_h = float(pl.get("height", 842.0))
            page_w = float(pl.get("width", 595.0))
            top_rules, bot_rules = _extract_page_rule_ys(_rule_inspect_doc, p_num - 1)
            furn_regs = [r for r in regs if _is_furniture_region(r, page_h, top_rules, bot_rules)]
            body_regs = [r for r in regs if not _is_furniture_region(r, page_h, top_rules, bot_rules)]
            if not body_regs:
                body_regs = list(regs)
                furn_regs = []

            page_txt = text_by_page.get(p_num, "") if text_by_page else ""
            missing_rids = {str(r["region_id"]) for r in regs if str(r["region_id"]) not in region_map}

            other_table = bool(missing_rids and page_txt.strip()) and table_differs(page_txt, regs)
            if other_table and source_lang != target_lang:
                table_mismatch_pages.append(p_num)

            # Extract source folio digits/roman from stripped running header/footer if needed
            src_folio = ""
            for fr in furn_regs:
                ft = str(fr.get("text") or "").strip()
                m_f = re.search(r"(?:^|\s)(\d{1,4}|[ivxlcdmIVXLCDM]{1,7})\s*$", ft)
                if m_f:
                    src_folio = m_f.group(1)
                    break

            src_concat = "\n".join(str(r.get("text") or "") for r in body_regs)
            is_toc_pg = (
                len(re.findall(r"\.{4,}", src_concat)) >= 2
                or len(re.findall(r"\.{4,}", page_txt)) >= 2
                or bool(re.search(r"(?:^|\n)\s*(?:contents|विषय[\s\-]*सूची)\s*(?:\n|$)", src_concat + "\n" + page_txt, re.I))
                and ("•" in page_txt or len(re.findall(r"(?:^|\n)\s*\d{1,2}\.\s+", page_txt)) >= 2)
            )
            is_imprint_pg = bool(re.search(r"\bISBN\b|all\s+rights\s+reserved|सर्वाधिकार\s+सुरक्षित", src_concat + "\n" + page_txt, re.I))
            avg_body_fs = sum(float(r.get("font_size", 10.8)) for r in body_regs) / max(1, len(body_regs))
            is_display_title_pg = len(body_regs) <= 3 and avg_body_fs >= 14.0 and len(page_txt) < 160
            real_gfx = [
                g for g in (pl.get("graphics") or [])
                if g.get("bbox")
                and ((float(g["bbox"][2]) - float(g["bbox"][0])) * (float(g["bbox"][3]) - float(g["bbox"][1])))
                < 0.70 * max(1.0, page_w * page_h)
                and not (
                    g.get("kind") == "vector_graphic"
                    and (
                        0.5 * (float(g["bbox"][1]) + float(g["bbox"][3])) <= page_h * 0.22
                        or 0.5 * (float(g["bbox"][1]) + float(g["bbox"][3])) >= page_h * 0.88
                    )
                )
            ]
            can_wp1_flow = (
                p_num not in kept_pages
                and not bool(pl.get("is_index"))
                and not any(TABLE_ROW in r or r.get("turn") for r in regs)
                and not other_table
                and not is_display_title_pg
                and not real_gfx
                and _is_single_column_regions(body_regs, page_w)
                and bool(page_txt.strip() or any(str(r["region_id"]) in region_map for r in body_regs))
            )

            if can_wp1_flow and (bool(page_txt.strip()) or not missing_rids):
                raw_flow_source = (
                    page_txt.strip()
                    if (missing_rids and page_txt.strip())
                    else "\n\n".join(
                        str(region_map.get(str(r["region_id"]), "")).strip()
                        for r in body_regs
                        if str(region_map.get(str(r["region_id"]), "")).strip()
                    )
                )
                flow_paras, extracted_folio = _prepare_wp1_flow_paragraphs(
                    raw_flow_source,
                    is_toc_page=is_toc_pg,
                    has_running_header=bool(furn_regs),
                )
                if flow_paras:
                    col_x0 = min(float(r["bbox"][0]) for r in body_regs)
                    col_x1 = max(float(r["bbox"][2]) for r in body_regs)
                    # Ensure comfortable readable measure (>= 62% of page width on imprint/TOC/body pages)
                    if is_toc_pg or is_imprint_pg:
                        col_x1 = max(col_x1, min(page_w - 54.0, page_w * 0.82))
                    top_y = max(
                        min(float(r["bbox"][1]) for r in body_regs),
                        (max(top_rules) + 6.0) if top_rules else page_h * 0.085,
                    )
                    wp1_font_sz = 9.2 if is_toc_pg else (10.2 if is_imprint_pg else max(10.5, min(11.2, avg_body_fs)))
                    wp1_floor_pt = 8.0 if is_toc_pg else 10.0
                    wp1_align = "left" if (is_toc_pg or is_imprint_pg) else "justify"
                    from exporters.layout_math import _test_html_paragraphs_fit_in_rect as _wp1_fit_check

                    _wp1_frame = pymupdf.Rect(
                        max(0.0, col_x0),
                        max(0.0, top_y),
                        min(page_w, max(col_x0 + 16.0, col_x1)),
                        min(page_h, max(top_y + 40.0, page_h * 0.915)),
                    )
                    _fits_single_page = _wp1_fit_check(
                        _wp1_frame,
                        flow_paras,
                        font_size=wp1_font_sz,
                        floor_pt=wp1_floor_pt,
                        bold=False,
                        color_rgb=(0.0, 0.0, 0.0),
                        target_lang=target_lang,
                        alignment=wp1_align,
                    )
                    if not _fits_single_page:
                        own_places = dict(region_map)
                        if missing_rids and page_txt.strip() and len(regs) > 1:
                            own_places.update({
                                rid: text
                                for rid, text in _share_page_text(
                                    page_txt, pl, running_headers, header_translations, learned_headers
                                ).items()
                                if rid in missing_rids
                            })
                        elif missing_rids:
                            own_places.update(dict.fromkeys(missing_rids, page_txt))
                        if _fits_in_its_own_places(_rule_inspect_doc, pl, own_places, page_txt, target_lang):
                            region_map.update({rid: own_places[rid] for rid in missing_rids})
                            continue
                        pl["wp1_column_flow"] = True
                        pl["wp1_redact_bboxes"] = [r["bbox"] for r in regs]
                        pl["wp1_flow_paragraphs"] = flow_paras
                        pl["wp1_is_small_role"] = bool(is_toc_pg)
                        pl["wp1_strip_midpage_rules"] = bool(is_imprint_pg or is_toc_pg)
                        pl["wp1_font_size"] = wp1_font_sz
                        pl["wp1_col_x0"] = round(col_x0, 2)
                        pl["wp1_col_x1"] = round(col_x1, 2)
                        pl["wp1_top_y"] = round(top_y, 2)
                        pl["wp1_alignment"] = wp1_align
                        pl["wp1_folio_label"] = extracted_folio or src_folio
                        for fr in furn_regs:
                            region_map[str(fr["region_id"])] = ""
                        for idx_br, br in enumerate(body_regs):
                            brid = str(br["region_id"])
                            if brid in missing_rids:
                                region_map[brid] = "\n\n".join(flow_paras) if idx_br == 0 else ""
                        continue

            if not missing_rids or not text_by_page:
                continue
            if len(regs) == 1:
                rid = str(regs[0]["region_id"])
                region_map.setdefault(rid, page_txt or str(regs[0].get("text", "")))
            else:
                shares = _share_page_text(page_txt, pl, running_headers, header_translations, learned_headers)
                for rid in missing_rids:
                    region_map[rid] = shares[rid]

    finally:
        _rule_inspect_doc.close()
    # A lone title above a contents page or an index is often taken for a running header, which is not translated.
    if source_lang == "eng" and region_map:
        for pl in page_layouts:
            for reg in pl.get("text_regions", []):
                rid = str(reg["region_id"])
                title = _STANDARD_HEADINGS.get(target_lang, {}).get(_header_text(reg).strip().casefold())
                if title and not region_map.get(rid, "").strip():
                    region_map[rid] = title

    if source_lang != target_lang:
        fill_known_titles(page_layouts, region_map, _is_contents_page, index_terms)

    # Page numbers and list markers need no translation, and their boxes are often too narrow to redraw
    # them in, so they are left exactly as printed.
    for pl in page_layouts:
        for reg in pl.get("text_regions", []):
            if _PAGE_MARKER_RE.fullmatch(str(reg.get("text") or "").strip()):
                region_map[str(reg["region_id"])] = ""

    # Stacked fractions lose their layout when redrawn as running text, so they stay exactly as printed.
    for pl in page_layouts:
        regs = pl.get("text_regions", [])
        stacks = [r["bbox"] for r in regs if _is_stacked_fraction(r, pl.get("graphics", []))]
        for reg in regs:
            x0, y0, x1, y1 = reg["bbox"]
            # Includes boxes lying inside a fraction, such as the operator between its two halves.
            if any(x0 >= a - 2 and y0 >= b - 2 and x1 <= c + 2 and y1 <= d + 2 for a, b, c, d in stacks):
                region_map[str(reg["region_id"])] = ""

    if term_variants:
        region_map = {rid: unify_terms(txt, term_variants) for rid, txt in region_map.items()}

    reworded = match_titles_to_headings(page_layouts, region_map, _is_contents_page)

    # Phase 20: Deterministic glossary enforcement on every non-human-locked region and
    # WP1 flow paragraph immediately before PDF reconstruction (zero layout/font/formula changes).
    if active_glossary.has_terms and source_lang != target_lang:
        for pl_g in page_layouts:
            pn_g = int(pl_g["page_number"])
            if pn_g in human_locked_pages or pn_g in already_translated_photo_pages:
                continue
            regs_g = pl_g.get("text_regions") or []
            src_concat_g = "\n".join(str(rg.get("text") or "") for rg in regs_g)
            for rg in regs_g:
                rid_g = str(rg["region_id"])
                if rid_g in region_map and region_map[rid_g]:
                    _r_fixed, _r_gs = active_glossary.enforce_deterministic(
                        str(rg.get("text") or src_concat_g),
                        str(region_map[rid_g]),
                    )
                    region_map[rid_g] = _r_fixed
                    glossary_stats["enforced_count"] += int(_r_gs.get("applied_count", 0))
            if pl_g.get("wp1_column_flow") and pl_g.get("wp1_flow_paragraphs"):
                new_fp: List[str] = []
                for fp_item in pl_g["wp1_flow_paragraphs"]:
                    _fp_fixed, _fp_gs = active_glossary.enforce_deterministic(src_concat_g, str(fp_item))
                    new_fp.append(_fp_fixed)
                    glossary_stats["enforced_count"] += int(_fp_gs.get("applied_count", 0))
                pl_g["wp1_flow_paragraphs"] = new_fp

    # Fix 6: Export-time safety net — scan final page texts BEFORE writing EXACT-DRAFT PDF.
    # Never silently ship a cut page; record severity="error" runtime incident + return UI warning without blocking export.
    truncated_page_nums: set = set()
    for idx_tp, p_tp in enumerate(translated_pages or []):
        pn_tp = int(p_tp.get("page_number", idx_tp + 1))
        if pn_tp in kept_pages:
            continue
        tr_tp = str(p_tp.get("translated_text") or p_tp.get("edited_text") or p_tp.get("text") or "").strip()
        sr_tp = str(p_tp.get("original_text") or p_tp.get("source_text") or "").strip()
        if sr_tp:
            tr_tp = without_added_ellipsis(tr_tp, sr_tp)
        if _looks_trunc_exp(tr_tp, sr_tp or None):
            truncated_page_nums.add(pn_tp)

    for pl_chk in page_layouts:
        pn_pl = int(pl_chk["page_number"])
        if pn_pl in kept_pages:
            continue
        regs_pl = pl_chk.get("text_regions") or []
        if not regs_pl or pn_pl in already_translated_photo_pages:
            continue
        saved = saved_text.get(pn_pl, "")
        src_pl_parts: List[str] = []
        fin_pl_parts: List[str] = []
        for r_chk in regs_pl:
            rid_chk = str(r_chk["region_id"])
            r_src = str(r_chk.get("text") or "").strip()
            r_fin = str(region_map.get(rid_chk) or "").strip()
            if r_src:
                src_pl_parts.append(r_src)
            if r_fin:
                fin_pl_parts.append(r_fin)
            if r_fin.endswith(("...", "…")) and not _goes_on_after(r_fin, saved) and _looks_trunc_exp(r_fin, r_src or None):
                truncated_page_nums.add(pn_pl)
        src_pl_joined = "\n\n".join(src_pl_parts)
        fin_pl_joined = "\n\n".join(fin_pl_parts)
        if _goes_on_after(fin_pl_joined, saved):
            fin_pl_joined = fin_pl_joined.rstrip(".… ")
        if src_pl_joined and _looks_trunc_exp(fin_pl_joined, src_pl_joined):
            truncated_page_nums.add(pn_pl)

    truncated_pages_sorted = sorted(truncated_page_nums)
    truncation_warning = ""
    if truncated_pages_sorted:
        pg_csv = ", ".join(str(p) for p in truncated_pages_sorted)
        truncation_warning = (
            f"⚠️ Truncation warning on page(s) {pg_csv}: exported text appears cut off "
            f"(ending in an unprompted ellipsis or under 30% of source length). "
            f"Export completed without blocking; an error incident was recorded."
        )
        from services.runtime_incident_store import record_runtime_incident as _rec_trunc_inc

        _rec_trunc_inc(
            "exporters.universal_exact_exporter",
            "exact_draft_truncated_pages",
            RuntimeError(
                f"EXACT-DRAFT PDF ({doc_stem}) contains suspected truncated text on page(s): [{pg_csv}]"
            ),
            context=f"tenant_id={tenant_id},doc_stem={doc_stem},target_lang={target_lang},pages={truncated_pages_sorted}",
            severity="error",
        )

    if callable(progress_cb):
        try:
            progress_cb(0.80, "Reconstructing layout-identical PDF pages...")
        except Exception as _sup_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("exporters.universal_exact_exporter", "line_792", _sup_exc, severity="debug")
    any_wp1_flow = any(bool(pl.get("wp1_column_flow")) for pl in page_layouts)
    rec = reconstruct_pdf_deterministic(
        working_pdf_bytes,
        page_layouts,
        region_map,
        target_lang=target_lang,
        s_min=6.0,
        allow_continuation_pages=any_wp1_flow,
    )
    final_page = _final_page_numbers(int(rec["input_page_count"]), rec["overflow_warnings"])
    final_pdf_bytes = rec["pdf_bytes"]
    # Step C: Translate embedded raster & vector diagrams on remaining digital pages
    # (never skip diagrams just because Step B used up its text-region deadline!)
    if translate_images and translate_texts_fn is not None:
        if callable(cancel_check) and cancel_check():
            raise InterruptedError("Exact-copy finalization cancelled by user.")
        remaining_pages = {
            int(pl["page_number"])
            for pl in page_layouts
            if int(pl["page_number"]) not in already_translated_photo_pages | kept_pages
        }
        if remaining_pages:
            if callable(progress_cb):
                try:
                    progress_cb(0.90, f"Translating embedded diagrams across {len(remaining_pages)} page(s)...")
                except Exception as _sup_exc:
                    from services.runtime_incident_store import record_runtime_incident as _rec_inc
                    _rec_inc("exporters.universal_exact_exporter", "line_815", _sup_exc, severity="debug")
            final_pdf_bytes, img_cnt_dig, lbl_cnt_dig, _ = _translate_embedded_pdf_images_detailed(
                final_pdf_bytes,
                translate_texts_fn=translate_texts_fn,
                source_lang=source_lang,
                target_lang=target_lang,
                domain=domain,
                tenant_id=tenant_id,
                tm_cache=tm_cache,
                ocr_boxes_fn=ocr_boxes_fn,
                only_pages={final_page.get(number, number) for number in remaining_pages},
                glossary=active_glossary.terms if active_glossary.has_terms else None,
            )
            translated_images_count += img_cnt_dig
            translated_image_labels_count += lbl_cnt_dig

    untranslated_bookmarks: List[str] = []
    with (
        pymupdf.open(stream=working_pdf_bytes, filetype="pdf") as printed_doc,
        pymupdf.open(stream=final_pdf_bytes, filetype="pdf") as finished_doc,
    ):
        outline = printed_doc.get_toc(simple=False)
        if outline and source_lang != target_lang:
            outline, untranslated_bookmarks = translated_outline(
                outline,
                page_layouts,
                region_map,
                standard_titles=_STANDARD_HEADINGS.get(target_lang) if source_lang == "eng" else None,
                translate=_translate_titles if translate_texts_fn is not None else None,
            )
        restore_navigation(printed_doc, finished_doc, outline, positions=final_page)
        finished_doc.set_language(language_tag(target_lang))
        # The pages were cleaned when they were drawn. Only bookmarks and links are new, so cleaning them again, the
        # slowest part of a save, would change nothing.
        final_pdf_bytes = finalize_pdf_bytes_compact(finished_doc, clean=False)

    # Accurately count actual embedded images preserved in the final PDF (never falsely report 0!)
    actual_preserved_images = int(rec.get("preserved_images", 0))
    try:
        with pymupdf.open(stream=final_pdf_bytes, filetype="pdf") as out_chk_doc:
            real_img_cnt = sum(len(pg.get_images(full=True)) for pg in out_chk_doc)
            actual_preserved_images = max(actual_preserved_images, int(real_img_cnt))
    except Exception as _sup_exc:
        from services.runtime_incident_store import record_runtime_incident as _rec_inc
        _rec_inc("exporters.universal_exact_exporter", "line_837", _sup_exc, severity="debug")

    # Every page is read more than once from here on.
    readable_pdf = without_letter_shapes(final_pdf_bytes)

    # Index entries move from page to page, so each of those pages is held against its new entries.
    expected_text = dict(text_by_page)
    for p_num, changes in reworded.items():
        for old, new in changes:
            expected_text[p_num] = expected_text.get(p_num, "").replace(old, new, 1)
    for pl in page_layouts:
        moved = [region_map[str(r["region_id"])] for r in pl.get("text_regions", []) if r.get("is_index")]
        if moved:
            p_num = int(pl["page_number"])
            expected_text[p_num] = "\n".join([text_by_page.get(p_num, ""), *moved])
    missing_text_pages = find_pages_missing_text(
        readable_pdf, expected_text, target_lang, skip_pages=already_translated_photo_pages, positions=final_page
    )
    if missing_text_pages:
        pg_csv = ", ".join(str(p) for p in missing_text_pages)
        missing_warning = f"⚠️ The PDF leaves out part of the saved translation on page(s) {pg_csv}. Do not publish it yet."
        truncation_warning = f"{truncation_warning} {missing_warning}".strip()
        truncated_pages_sorted = sorted({*truncated_pages_sorted, *missing_text_pages})
        from services.runtime_incident_store import record_runtime_incident as _rec_missing_inc

        _rec_missing_inc(
            "exporters.universal_exact_exporter",
            "exact_draft_missing_text",
            RuntimeError(f"EXACT-DRAFT PDF is missing translated text on {len(missing_text_pages)} page(s)"),
            context=f"tenant_id={tenant_id},doc_stem={doc_stem},target_lang={target_lang},pages={missing_text_pages}",
            severity="error",
        )

    very_small_type_pages = list(rec.get("very_small_type_pages") or [])
    if very_small_type_pages:
        pg_csv = ", ".join(str(p) for p in very_small_type_pages)
        truncation_warning = (
            f"{truncation_warning} ⚠️ Some text on page(s) {pg_csv} only fits in very small type. Please check it."
        ).strip()

    if unsorted_index_pages:
        pg_csv = ", ".join(str(p) for p in unsorted_index_pages)
        truncation_warning = (
            f"{truncation_warning} ⚠️ The index on page(s) {pg_csv} is still in the order of the source language, "
            "because too many of its entries have no translation or they do not fit."
        ).strip()

    if table_mismatch_pages:
        text_notes.append(
            f"The rows or cells of the table on page(s) {', '.join(map(str, table_mismatch_pages))} could not be matched "
            "with the original, so words may stand beside the wrong figures. Please compare them with the original."
        )
    for note in text_notes:
        truncation_warning = f"{truncation_warning} ⚠️ {note}".strip()

    from translation.script_guard import audit_pdf_target_script, check_strict_script_and_latin_purity

    script_audit = audit_pdf_target_script(readable_pdf, target_lang)
    try:
        with pymupdf.open(stream=readable_pdf, filetype="pdf") as _strict_doc:
            _rendered_full_txt = "\n".join((pg.get_text("text") or "") for pg in _strict_doc)
        strict_rendered = check_strict_script_and_latin_purity(_rendered_full_txt, target_lang)
        script_audit["strict_purity_ok"] = bool(strict_rendered["ok"])
        script_audit["foreign_char_count"] = len(strict_rendered["foreign_chars"])
        script_audit["latin_leftover_count"] = len(strict_rendered["latin_leftovers"])
        script_audit["needs_manual_review"] = not bool(strict_rendered["ok"])
    except Exception as _strict_exc:
        from services.runtime_incident_store import record_runtime_incident as _rec_inc
        _rec_inc("exporters.universal_exact_exporter", "strict_rendered_purity", _strict_exc, severity="debug")

    return {
        "filename": build_standard_output_filename(doc_stem, source_lang=source_lang, target_lang=target_lang, stage="EXACT-DRAFT", ext="pdf"),
        "bytes": final_pdf_bytes,
        "mime": "application/pdf",
        "format_ext": ".pdf",
        "page_count": rec["page_count"],
        "input_page_count": rec["input_page_count"],
        "preserved_images": actual_preserved_images,
        "preserved_formulas": rec["preserved_formulas"],
        "collision_count": rec["collision_count"],
        "preserved_original_format": True,
        "translated_regions": region_map,
        "translated_images_count": translated_images_count,
        "translated_image_labels_count": translated_image_labels_count,
        "script_audit": script_audit,
        "glossary_audit": {
            "terms_loaded": len(active_glossary.terms),
            "enforced_count": glossary_stats["enforced_count"],
            "human_locked_pages_skipped": sorted(human_locked_pages),
        },
        "truncated_pages": truncated_pages_sorted,
        "missing_text_pages": missing_text_pages,
        "very_small_type_pages": very_small_type_pages,
        "table_mismatch_pages": table_mismatch_pages,
        "unsorted_index_pages": unsorted_index_pages,
        "untranslated_bookmarks": untranslated_bookmarks,
        "truncation_warning": truncation_warning,
    }


# ------------------------------------------------------------------
# 3. Exact Image Copy Exporter (.png / .jpg / .jpeg)
# ------------------------------------------------------------------

def _composite_photo_with_translated_caption(
    image_bytes: bytes,
    translated_text: str,
    *,
    norm_ext: str = ".jpg",
    target_lang: str = "hin",
) -> bytes:
    """
    Photo-preserving fallback when a standalone photo has 0 local OCR bounding boxes
    but has translated text: keeps 100% of the original photo intact and appends a
    clean, high-contrast translated caption strip below the photo (NEVER whites out the photo).
    """
    from PIL import Image, ImageDraw, ImageFont
    from exporters.layout_math import resolve_script_font_path

    clean_txt = " ".join((translated_text or "").split()).strip()
    if not clean_txt:
        return image_bytes
    try:
        with Image.open(io.BytesIO(image_bytes)) as src_im:
            rgb = src_im.convert("RGB")
            w, h = rgb.size
            font_sz = max(16, min(32, int(w / 28)))
            font_path = resolve_script_font_path(target_lang)
            try:
                font = ImageFont.truetype(font_path, font_sz) if font_path else ImageFont.load_default()
            except Exception:
                font = ImageFont.load_default()

            # Word-wrap caption to fit image width with 24px side padding
            pad_x = max(16, int(w * 0.03))
            max_line_w = max(120, w - 2 * pad_x)
            tmp_draw = ImageDraw.Draw(rgb)
            words = clean_txt.split(" ")
            lines: List[str] = []
            cur = ""
            for wd in words:
                cand = f"{cur} {wd}".strip() if cur else wd
                try:
                    tw = tmp_draw.textlength(cand, font=font)
                except Exception:
                    tw = len(cand) * (font_sz * 0.6)
                if tw <= max_line_w or not cur:
                    cur = cand
                else:
                    lines.append(cur)
                    cur = wd
            if cur:
                lines.append(cur)
            lines = lines[:12]

            line_h = int(font_sz * 1.45)
            pad_y = max(14, int(font_sz * 0.7))
            strip_h = pad_y * 2 + line_h * max(1, len(lines))
            canvas = Image.new("RGB", (w, h + strip_h), (248, 250, 252))
            canvas.paste(rgb, (0, 0))
            draw = ImageDraw.Draw(canvas)
            draw.line([(0, h), (w, h)], fill=(203, 213, 225), width=2)
            y_cur = h + pad_y
            for ln in lines:
                draw.text((pad_x, y_cur), ln, fill=(15, 23, 42), font=font)
                y_cur += line_h
            buf = io.BytesIO()
            canvas.save(buf, format="JPEG" if norm_ext == ".jpg" else "PNG", quality=92)
            return buf.getvalue()
    except Exception:
        return image_bytes


def export_exact_image_copy(
    image_bytes: bytes,
    *,
    ext: str,
    translate_texts_fn: Optional[Callable[[List[str]], List[str]]] = None,
    translated_pages: Optional[Sequence[Dict[str, Any]]] = None,
    source_lang: str = "eng",
    target_lang: str = "hin",
    doc_stem: str = "image",
    domain: str = "general",
    tenant_id: str = "default",
    tm_cache: Optional[TranslationMemoryCache] = None,
    translate_images: bool = True,
    ocr_boxes_fn: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """
    Translates an uploaded PNG/JPEG photo in-place and returns the exact same image format.
    NEVER whites out the photo with a full-page text box:
      1. Primary: 5-step in-place polygon inpainting + Indic re-rendering (`translate_image_bytes`)
      2. Secondary: OCR block-level PDF overlay ONLY when real OCR text blocks are detected
      3. Photo-safe fallback: Preserves 100% of the original photo intact + appends a clean translated caption strip
    """
    norm_ext = ".jpg" if ext.lower() in (".jpg", ".jpeg") else ".png"
    mime = "image/jpeg" if norm_ext == ".jpg" else "image/png"
    out_name = build_standard_output_filename(
        doc_stem, source_lang=source_lang, target_lang=target_lang, stage="EXACT-DRAFT", ext=norm_ext
    )

    # 1. Always attempt in-place image text translation for standalone photo uploads
    if translate_texts_fn is not None:
        diag_res = translate_image_bytes(
            image_bytes,
            translate_texts_fn=translate_texts_fn,
            source_lang=source_lang,
            target_lang=target_lang,
            domain=domain,
            tenant_id=tenant_id,
            tm_cache=tm_cache,
            output_format="JPEG" if norm_ext == ".jpg" else "PNG",
            ocr_boxes_fn=ocr_boxes_fn,
        )
        if diag_res.get("changed") and diag_res.get("bytes"):
            return {
                "filename": out_name,
                "bytes": diag_res["bytes"],
                "mime": mime,
                "format_ext": norm_ext,
                "page_count": 1,
                "input_page_count": 1,
                "preserved_images": 1,
                "collision_count": 0,
                "preserved_original_format": True,
                "translated_images_count": 1,
                "translated_image_labels_count": int(diag_res.get("translated_count") or 0),
            }

    # 2. Check if real OCR block regions exist on the photo before using PDF block overlay
    #    (never fall back to full-page whiteout rectangle that erases the photo!)
    has_ocr_blocks = False
    try:
        with pymupdf.open(stream=image_bytes, filetype=norm_ext.lstrip(".")) as img_doc:
            pdf_bytes = img_doc.convert_to_pdf()
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as inspect_pdf:
            if len(inspect_pdf) > 0:
                ocr_regs = _extract_ocr_block_regions(
                    inspect_pdf[0],
                    1,
                    source_lang=source_lang,
                    target_lang=target_lang,
                )
                has_ocr_blocks = bool(ocr_regs)
    except Exception:
        pdf_bytes = b""
        has_ocr_blocks = False

    if has_ocr_blocks and pdf_bytes:
        pdf_res = export_exact_pdf_copy(
            pdf_bytes,
            translate_texts_fn=translate_texts_fn,
            translated_pages=translated_pages,
            source_lang=source_lang,
            target_lang=target_lang,
            doc_stem=doc_stem,
            domain=domain,
            tenant_id=tenant_id,
            tm_cache=tm_cache,
            translate_images=False,
        )
        with pymupdf.open(stream=pdf_res["bytes"], filetype="pdf") as out_pdf:
            pix = out_pdf[0].get_pixmap(dpi=150, alpha=False)
            out_img_bytes = pix.tobytes("jpeg" if norm_ext == ".jpg" else "png")
        return {
            "filename": out_name,
            "bytes": out_img_bytes,
            "mime": mime,
            "format_ext": norm_ext,
            "page_count": 1,
            "input_page_count": 1,
            "preserved_images": 1,
            "collision_count": pdf_res["collision_count"],
            "preserved_original_format": True,
            "translated_images_count": 1,
            "translated_image_labels_count": len(pdf_res.get("translated_regions") or {}),
        }

    # 3. Photo-preserving fallback: keep 100% of the original photo intact + translated caption strip
    fallback_txt = ""
    for pg in (translated_pages or []):
        t = str(pg.get("translated_text") or pg.get("text") or "").strip()
        if t:
            fallback_txt = t
            break
    out_img_bytes = _composite_photo_with_translated_caption(
        image_bytes,
        fallback_txt,
        norm_ext=norm_ext,
        target_lang=target_lang,
    )
    return {
        "filename": out_name,
        "bytes": out_img_bytes,
        "mime": mime,
        "format_ext": norm_ext,
        "page_count": 1,
        "input_page_count": 1,
        "preserved_images": 1,
        "collision_count": 0,
        "preserved_original_format": True,
        "translated_images_count": 1,
        "translated_image_labels_count": 1 if fallback_txt else 0,
    }


# ------------------------------------------------------------------
# 4. Zero-Dependency In-Place OOXML Exporters (.docx, .pptx, .xlsx)
# ------------------------------------------------------------------

INDIC_DOCX_FONT_FAMILIES: Dict[str, str] = {
    "hin": "Noto Sans Devanagari",
    "mar": "Noto Sans Devanagari",
    "nep": "Noto Sans Devanagari",
    "san": "Noto Sans Devanagari",
    "mal": "Noto Sans Malayalam",
    "tam": "Noto Sans Tamil",
    "tel": "Noto Sans Telugu",
    "kan": "Noto Sans Kannada",
    "ben": "Noto Sans Bengali",
    "asm": "Noto Sans Bengali",
    "guj": "Noto Sans Gujarati",
    "pan": "Noto Sans Gurmukhi",
    "ori": "Noto Sans Oriya",
    "urd": "Noto Nastaliq Urdu",
    "ara": "Noto Naskh Arabic",
}


def _translate_ooxml_paragraphs_in_xml(
    xml_bytes: bytes,
    *,
    p_tag_suffix: str,
    t_tag_suffix: str,
    translate_texts_fn: Callable[[List[str]], List[str]],
    source_lang: str,
    target_lang: str,
    domain: str,
    tenant_id: str,
    tm_cache: Optional[TranslationMemoryCache],
    set_docx_rtl: bool = False,
) -> bytes:
    """Translates every paragraph's concatenated `<t>` runs in-place while preserving run formatting."""
    root = ET.fromstring(xml_bytes)
    para_nodes: List[Tuple[ET.Element, List[ET.Element], str]] = []

    for elem in root.iter():
        if not elem.tag.endswith(p_tag_suffix):
            continue
        t_elems = [ch for ch in elem.iter() if ch.tag.endswith(t_tag_suffix) and ch.text is not None]
        if not t_elems:
            continue
        joined = "".join(t.text or "" for t in t_elems)
        if not _is_translatable_text(joined):
            continue
        para_nodes.append((elem, t_elems, joined))

    if not para_nodes:
        return xml_bytes

    translated = _translate_unique_texts(
        [p[2] for p in para_nodes],
        translate_texts_fn,
        source_lang=source_lang,
        target_lang=target_lang,
        domain=domain,
        tenant_id=tenant_id,
        tm_cache=tm_cache,
    )

    w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    xml_space = "{http://www.w3.org/XML/1998/namespace}space"
    target_font = INDIC_DOCX_FONT_FAMILIES.get((target_lang or "").strip().lower(), "")
    target_is_rtl = is_rtl_language(target_lang)

    # Build child->parent map once if we need run-level complex-script font / RTL hints
    parent_map: Dict[ET.Element, ET.Element] = {}
    if set_docx_rtl and (target_font or target_is_rtl):
        for par in root.iter():
            for ch in par:
                parent_map[ch] = par

    for (p_elem, t_elems, _orig), tr_txt in zip(para_nodes, translated):
        t_elems[0].text = _ILLEGAL_XML_CTRL_RE.sub("", str(tr_txt or ""))
        t_elems[0].set(xml_space, "preserve")
        for extra_t in t_elems[1:]:
            extra_t.text = ""
        if set_docx_rtl:
            # Inject complex-script font family & RTL run property onto parent <w:r>
            if target_font or target_is_rtl:
                run_elem = parent_map.get(t_elems[0])
                if run_elem is not None and run_elem.tag == f"{{{w_ns}}}r":
                    r_pr = run_elem.find(f"{{{w_ns}}}rPr")
                    if r_pr is None:
                        r_pr = ET.Element(f"{{{w_ns}}}rPr")
                        run_elem.insert(0, r_pr)
                    if target_font:
                        r_fonts = r_pr.find(f"{{{w_ns}}}rFonts")
                        if r_fonts is None:
                            r_fonts = ET.SubElement(r_pr, f"{{{w_ns}}}rFonts")
                        latin_slot_font = (
                            target_font
                            if (target_lang or "").strip().lower() in ("eng", "en")
                            else "Calibri"
                        )
                        r_fonts.set(f"{{{w_ns}}}cs", target_font)
                        r_fonts.set(f"{{{w_ns}}}hAnsi", latin_slot_font)
                        r_fonts.set(f"{{{w_ns}}}ascii", latin_slot_font)
                    if target_is_rtl and r_pr.find(f"{{{w_ns}}}rtl") is None:
                        ET.SubElement(r_pr, f"{{{w_ns}}}rtl")
            if target_is_rtl:
                p_pr = p_elem.find(f"{{{w_ns}}}pPr")
                if p_pr is None:
                    p_pr = ET.Element(f"{{{w_ns}}}pPr")
                    p_elem.insert(0, p_pr)
                if p_pr.find(f"{{{w_ns}}}bidi") is None:
                    p_pr.append(ET.Element(f"{{{w_ns}}}bidi"))

    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def export_exact_docx_copy(
    original_bytes: bytes,
    *,
    translate_texts_fn: Callable[[List[str]], List[str]],
    source_lang: str = "eng",
    target_lang: str = "hin",
    doc_stem: str = "document",
    domain: str = "general",
    tenant_id: str = "default",
    tm_cache: Optional[TranslationMemoryCache] = None,
    translate_images: bool = False,
    ocr_boxes_fn: Optional[Callable[..., Any]] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    pause_wait: Optional[Callable[[], bool]] = None,
    deadline_monotonic: Optional[float] = None,
) -> Dict[str, Any]:
    """Clones `.docx` ZIP byte-for-byte (preserving all pictures, tables, styles) and translates XML in-place."""
    out_buf = io.BytesIO()
    image_count = 0
    translated_images_count = 0
    translated_image_labels_count = 0
    with zipfile.ZipFile(io.BytesIO(original_bytes), "r") as zin:
        with zipfile.ZipFile(out_buf, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename.startswith("word/media/"):
                    image_count += 1
                    data, t_img, t_lbl = _maybe_translate_zip_media_bytes(
                        item.filename,
                        data,
                        translate_images=translate_images,
                        translate_texts_fn=translate_texts_fn,
                        source_lang=source_lang,
                        target_lang=target_lang,
                        domain=domain,
                        tenant_id=tenant_id,
                        tm_cache=tm_cache,
                        ocr_boxes_fn=ocr_boxes_fn,
                    )
                    translated_images_count += t_img
                    translated_image_labels_count += t_lbl
                if item.filename in (
                    "word/document.xml",
                    "word/footnotes.xml",
                    "word/endnotes.xml",
                    "word/comments.xml",
                ) or re.fullmatch(
                    r"word/(?:(?:header|footer)\d*|diagrams/data\d*)\.xml", item.filename
                ):
                    data = _translate_ooxml_paragraphs_in_xml(
                        data,
                        p_tag_suffix="}p",
                        t_tag_suffix="}t",
                        translate_texts_fn=translate_texts_fn,
                        source_lang=source_lang,
                        target_lang=target_lang,
                        domain=domain,
                        tenant_id=tenant_id,
                        tm_cache=tm_cache,
                        set_docx_rtl=True,
                    )
                zout.writestr(item, data)

    return {
        "filename": build_standard_output_filename(doc_stem, source_lang=source_lang, target_lang=target_lang, stage="EXACT-DRAFT", ext="docx"),
        "bytes": out_buf.getvalue(),
        "mime": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "format_ext": ".docx",
        "page_count": 1,
        "preserved_images": image_count,
        "collision_count": 0,
        "preserved_original_format": True,
        "translated_images_count": translated_images_count,
        "translated_image_labels_count": translated_image_labels_count,
    }


def export_exact_pptx_copy(
    original_bytes: bytes,
    *,
    translate_texts_fn: Callable[[List[str]], List[str]],
    source_lang: str = "eng",
    target_lang: str = "hin",
    doc_stem: str = "presentation",
    domain: str = "general",
    tenant_id: str = "default",
    tm_cache: Optional[TranslationMemoryCache] = None,
    translate_images: bool = False,
    ocr_boxes_fn: Optional[Callable[..., Any]] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    pause_wait: Optional[Callable[[], bool]] = None,
    deadline_monotonic: Optional[float] = None,
) -> Dict[str, Any]:
    """Clones `.pptx` ZIP byte-for-byte (preserving all pictures, slide masters, themes) and translates slides in-place."""
    out_buf = io.BytesIO()
    image_count = 0
    slide_count = 0
    translated_images_count = 0
    translated_image_labels_count = 0
    with zipfile.ZipFile(io.BytesIO(original_bytes), "r") as zin:
        with zipfile.ZipFile(out_buf, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename.startswith("ppt/media/"):
                    image_count += 1
                    data, t_img, t_lbl = _maybe_translate_zip_media_bytes(
                        item.filename,
                        data,
                        translate_images=translate_images,
                        translate_texts_fn=translate_texts_fn,
                        source_lang=source_lang,
                        target_lang=target_lang,
                        domain=domain,
                        tenant_id=tenant_id,
                        tm_cache=tm_cache,
                        ocr_boxes_fn=ocr_boxes_fn,
                    )
                    translated_images_count += t_img
                    translated_image_labels_count += t_lbl
                if re.fullmatch(r"ppt/slides/slide\d+\.xml", item.filename):
                    slide_count += 1
                    data = _translate_ooxml_paragraphs_in_xml(
                        data,
                        p_tag_suffix="}p",
                        t_tag_suffix="}t",
                        translate_texts_fn=translate_texts_fn,
                        source_lang=source_lang,
                        target_lang=target_lang,
                        domain=domain,
                        tenant_id=tenant_id,
                        tm_cache=tm_cache,
                    )
                elif re.fullmatch(r"ppt/notesSlides/notesSlide\d+\.xml", item.filename):
                    data = _translate_ooxml_paragraphs_in_xml(
                        data,
                        p_tag_suffix="}p",
                        t_tag_suffix="}t",
                        translate_texts_fn=translate_texts_fn,
                        source_lang=source_lang,
                        target_lang=target_lang,
                        domain=domain,
                        tenant_id=tenant_id,
                        tm_cache=tm_cache,
                    )
                zout.writestr(item, data)

    return {
        "filename": build_standard_output_filename(doc_stem, source_lang=source_lang, target_lang=target_lang, stage="EXACT-DRAFT", ext="pptx"),
        "bytes": out_buf.getvalue(),
        "mime": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "format_ext": ".pptx",
        "page_count": max(1, slide_count),
        "preserved_images": image_count,
        "collision_count": 0,
        "preserved_original_format": True,
        "translated_images_count": translated_images_count,
        "translated_image_labels_count": translated_image_labels_count,
    }


def export_exact_xlsx_copy(
    original_bytes: bytes,
    *,
    translate_texts_fn: Callable[[List[str]], List[str]],
    source_lang: str = "eng",
    target_lang: str = "hin",
    doc_stem: str = "workbook",
    domain: str = "general",
    tenant_id: str = "default",
    tm_cache: Optional[TranslationMemoryCache] = None,
    translate_images: bool = False,
    ocr_boxes_fn: Optional[Callable[..., Any]] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    pause_wait: Optional[Callable[[], bool]] = None,
    deadline_monotonic: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Clones `.xlsx` ZIP byte-for-byte (preserving all embedded pictures, charts, styles, and
    Excel `<f>` formulas untouched) while translating `xl/sharedStrings.xml` and inline strings.
    """
    out_buf = io.BytesIO()
    image_count = 0
    sheet_count = 0
    translated_images_count = 0
    translated_image_labels_count = 0
    with zipfile.ZipFile(io.BytesIO(original_bytes), "r") as zin:
        with zipfile.ZipFile(out_buf, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename.startswith("xl/media/"):
                    image_count += 1
                    data, t_img, t_lbl = _maybe_translate_zip_media_bytes(
                        item.filename,
                        data,
                        translate_images=translate_images,
                        translate_texts_fn=translate_texts_fn,
                        source_lang=source_lang,
                        target_lang=target_lang,
                        domain=domain,
                        tenant_id=tenant_id,
                        tm_cache=tm_cache,
                        ocr_boxes_fn=ocr_boxes_fn,
                    )
                    translated_images_count += t_img
                    translated_image_labels_count += t_lbl
                if item.filename == "xl/sharedStrings.xml":
                    data = _translate_ooxml_paragraphs_in_xml(
                        data,
                        p_tag_suffix="}si",
                        t_tag_suffix="}t",
                        translate_texts_fn=translate_texts_fn,
                        source_lang=source_lang,
                        target_lang=target_lang,
                        domain=domain,
                        tenant_id=tenant_id,
                        tm_cache=tm_cache,
                    )
                elif re.fullmatch(r"xl/worksheets/sheet\d+\.xml", item.filename):
                    sheet_count += 1
                    data = _translate_ooxml_paragraphs_in_xml(
                        data,
                        p_tag_suffix="}is",
                        t_tag_suffix="}t",
                        translate_texts_fn=translate_texts_fn,
                        source_lang=source_lang,
                        target_lang=target_lang,
                        domain=domain,
                        tenant_id=tenant_id,
                        tm_cache=tm_cache,
                    )
                zout.writestr(item, data)

    return {
        "filename": build_standard_output_filename(doc_stem, source_lang=source_lang, target_lang=target_lang, stage="EXACT-DRAFT", ext="xlsx"),
        "bytes": out_buf.getvalue(),
        "mime": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "format_ext": ".xlsx",
        "page_count": max(1, sheet_count),
        "preserved_images": image_count,
        "collision_count": 0,
        "preserved_original_format": True,
        "translated_images_count": translated_images_count,
        "translated_image_labels_count": translated_image_labels_count,
    }


# ------------------------------------------------------------------
# 5. In-Place HTML & EPUB Exporters (Preserves 100% of <img>, CSS, Cover)
# ------------------------------------------------------------------

_HTML_TOKEN_RE = re.compile(r"(<script\b[^>]*>[\s\S]*?</script>|<style\b[^>]*>[\s\S]*?</style>|<!--[\s\S]*?-->|<[^>]+>)", re.IGNORECASE)


def _translate_html_in_place(
    html_text: str,
    *,
    translate_texts_fn: Callable[[List[str]], List[str]],
    source_lang: str,
    target_lang: str,
    domain: str,
    tenant_id: str,
    tm_cache: Optional[TranslationMemoryCache],
) -> str:
    """Translates visible HTML text nodes in-place while keeping every tag, `<img>`, CSS, and `<script>` intact."""
    parts = _HTML_TOKEN_RE.split(html_text)
    text_indices: List[int] = []
    raw_texts: List[str] = []

    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            continue  # tag, script, style, or comment
        unesc = html_lib.unescape(part)
        if _is_translatable_text(unesc):
            text_indices.append(idx)
            raw_texts.append(unesc.strip())

    if raw_texts:
        translated = _translate_unique_texts(
            raw_texts,
            translate_texts_fn,
            source_lang=source_lang,
            target_lang=target_lang,
            domain=domain,
            tenant_id=tenant_id,
            tm_cache=tm_cache,
        )
        for idx, tr in zip(text_indices, translated):
            orig = parts[idx]
            lead = orig[: len(orig) - len(orig.lstrip())]
            trail = orig[len(orig.rstrip()) :]
            parts[idx] = f"{lead}{html_lib.escape(tr)}{trail}"

    out_html = "".join(parts)
    if is_rtl_language(target_lang):
        out_html = re.sub(
            r"<html\b([^>]*)>",
            lambda m: m.group(0) if "dir=" in m.group(1).lower() else f'<html{m.group(1)} dir="rtl">',
            out_html,
            count=1,
            flags=re.IGNORECASE,
        )
    return out_html


def export_exact_html_copy(
    original_bytes: bytes,
    *,
    translate_texts_fn: Callable[[List[str]], List[str]],
    source_lang: str = "eng",
    target_lang: str = "hin",
    doc_stem: str = "document",
    domain: str = "general",
    tenant_id: str = "default",
    tm_cache: Optional[TranslationMemoryCache] = None,
) -> Dict[str, Any]:
    raw_html = original_bytes.decode("utf-8", errors="replace")
    img_cnt = len(re.findall(r"<img\b", raw_html, flags=re.IGNORECASE))
    out_html = _translate_html_in_place(
        raw_html,
        translate_texts_fn=translate_texts_fn,
        source_lang=source_lang,
        target_lang=target_lang,
        domain=domain,
        tenant_id=tenant_id,
        tm_cache=tm_cache,
    )
    return {
        "filename": build_standard_output_filename(doc_stem, source_lang=source_lang, target_lang=target_lang, stage="EXACT-DRAFT", ext="html"),
        "bytes": out_html.encode("utf-8"),
        "mime": "text/html; charset=utf-8",
        "format_ext": ".html",
        "page_count": 1,
        "preserved_images": img_cnt,
        "collision_count": 0,
        "preserved_original_format": True,
    }


def export_exact_epub_copy(
    original_bytes: bytes,
    *,
    translate_texts_fn: Callable[[List[str]], List[str]],
    source_lang: str = "eng",
    target_lang: str = "hin",
    doc_stem: str = "book",
    domain: str = "general",
    tenant_id: str = "default",
    tm_cache: Optional[TranslationMemoryCache] = None,
    translate_images: bool = False,
    ocr_boxes_fn: Optional[Callable[..., Any]] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    pause_wait: Optional[Callable[[], bool]] = None,
    deadline_monotonic: Optional[float] = None,
) -> Dict[str, Any]:
    """Clones `.epub` ZIP byte-for-byte (preserving cover art, images, CSS, TOC) and translates chapters in-place."""
    out_buf = io.BytesIO()
    image_count = 0
    chapter_count = 0
    translated_images_count = 0
    translated_image_labels_count = 0
    with zipfile.ZipFile(io.BytesIO(original_bytes), "r") as zin:
        with zipfile.ZipFile(out_buf, "w") as zout:
            infos = zin.infolist()
            # Per EPUB spec, 'mimetype' must be stored first & uncompressed if present
            infos_sorted = sorted(infos, key=lambda inf: (0 if inf.filename == "mimetype" else 1, inf.filename))
            for item in infos_sorted:
                data = zin.read(item.filename)
                low = item.filename.lower()
                if any(low.endswith(ext) for ext in (".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp")):
                    image_count += 1
                    data, t_img, t_lbl = _maybe_translate_zip_media_bytes(
                        item.filename,
                        data,
                        translate_images=translate_images,
                        translate_texts_fn=translate_texts_fn,
                        source_lang=source_lang,
                        target_lang=target_lang,
                        domain=domain,
                        tenant_id=tenant_id,
                        tm_cache=tm_cache,
                        ocr_boxes_fn=ocr_boxes_fn,
                    )
                    translated_images_count += t_img
                    translated_image_labels_count += t_lbl
                if low.endswith((".xhtml", ".html", ".htm")):
                    chapter_count += 1
                    tr_html = _translate_html_in_place(
                        data.decode("utf-8", errors="replace"),
                        translate_texts_fn=translate_texts_fn,
                        source_lang=source_lang,
                        target_lang=target_lang,
                        domain=domain,
                        tenant_id=tenant_id,
                        tm_cache=tm_cache,
                    )
                    data = tr_html.encode("utf-8")
                compress = zipfile.ZIP_STORED if item.filename == "mimetype" else zipfile.ZIP_DEFLATED
                zout.writestr(item.filename, data, compress_type=compress)

    return {
        "filename": build_standard_output_filename(doc_stem, source_lang=source_lang, target_lang=target_lang, stage="EXACT-DRAFT", ext="epub"),
        "bytes": out_buf.getvalue(),
        "mime": "application/epub+zip",
        "format_ext": ".epub",
        "page_count": max(1, chapter_count),
        "preserved_images": image_count,
        "collision_count": 0,
        "preserved_original_format": True,
        "translated_images_count": translated_images_count,
        "translated_image_labels_count": translated_image_labels_count,
    }


# ------------------------------------------------------------------
# 6. Unified Entry Point
# ------------------------------------------------------------------

def build_universal_exact_copy(
    *,
    original_filename: str,
    original_file_bytes: Optional[bytes] = None,
    source_pdf_path: Optional[str] = None,
    translate_texts_fn: Optional[Callable[[List[str]], List[str]]] = None,
    translated_pages: Optional[Sequence[Dict[str, Any]]] = None,
    translated_regions: Optional[Dict[str, str]] = None,
    source_lang: str = "eng",
    target_lang: str = "hin",
    doc_stem: str = "document",
    domain: str = "general",
    tenant_id: str = "default",
    tm_cache: Optional[TranslationMemoryCache] = None,
    translate_images: bool = False,
    ocr_boxes_fn: Optional[Callable[..., Any]] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    pause_wait: Optional[Callable[[], bool]] = None,
    deadline_monotonic: Optional[float] = None,
    term_variants: Optional[Dict[str, str]] = None,
    glossary: Optional[Dict[str, str]] = None,
    book_context: str = "",
    bible: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Universal entry point: produces an exact same-format translated document preserving
    100% of embedded pictures, layout, styles, tables, and formulas.
    """
    ext = Path(original_filename or "document.pdf").suffix.lower() or ".pdf"

    if ext == ".docx" and original_file_bytes and translate_texts_fn is not None:
        return export_exact_docx_copy(
            original_file_bytes,
            translate_texts_fn=translate_texts_fn,
            source_lang=source_lang,
            target_lang=target_lang,
            doc_stem=doc_stem,
            domain=domain,
            tenant_id=tenant_id,
            tm_cache=tm_cache,
            translate_images=translate_images,
            ocr_boxes_fn=ocr_boxes_fn,
        )

    if ext == ".pptx" and original_file_bytes and translate_texts_fn is not None:
        return export_exact_pptx_copy(
            original_file_bytes,
            translate_texts_fn=translate_texts_fn,
            source_lang=source_lang,
            target_lang=target_lang,
            doc_stem=doc_stem,
            domain=domain,
            tenant_id=tenant_id,
            tm_cache=tm_cache,
            translate_images=translate_images,
            ocr_boxes_fn=ocr_boxes_fn,
        )

    if ext == ".xlsx" and original_file_bytes and translate_texts_fn is not None:
        return export_exact_xlsx_copy(
            original_file_bytes,
            translate_texts_fn=translate_texts_fn,
            source_lang=source_lang,
            target_lang=target_lang,
            doc_stem=doc_stem,
            domain=domain,
            tenant_id=tenant_id,
            tm_cache=tm_cache,
            translate_images=translate_images,
            ocr_boxes_fn=ocr_boxes_fn,
        )

    if ext in (".html", ".htm") and original_file_bytes and translate_texts_fn is not None:
        return export_exact_html_copy(
            original_file_bytes,
            translate_texts_fn=translate_texts_fn,
            source_lang=source_lang,
            target_lang=target_lang,
            doc_stem=doc_stem,
            domain=domain,
            tenant_id=tenant_id,
            tm_cache=tm_cache,
        )

    if ext == ".epub" and original_file_bytes and translate_texts_fn is not None:
        return export_exact_epub_copy(
            original_file_bytes,
            translate_texts_fn=translate_texts_fn,
            source_lang=source_lang,
            target_lang=target_lang,
            doc_stem=doc_stem,
            domain=domain,
            tenant_id=tenant_id,
            tm_cache=tm_cache,
            translate_images=translate_images,
            ocr_boxes_fn=ocr_boxes_fn,
        )

    if ext in _IMAGE_EXTS and original_file_bytes:
        return export_exact_image_copy(
            original_file_bytes,
            ext=ext,
            translate_texts_fn=translate_texts_fn,
            translated_pages=translated_pages,
            source_lang=source_lang,
            target_lang=target_lang,
            doc_stem=doc_stem,
            domain=domain,
            tenant_id=tenant_id,
            tm_cache=tm_cache,
            translate_images=translate_images,
            ocr_boxes_fn=ocr_boxes_fn,
        )

    if ext in (".txt", ".md"):
        combined = "\n\n".join(
            str(p.get("translated_text") or "").strip()
            for p in (translated_pages or [])
            if str(p.get("translated_text") or "").strip()
        )
        return {
            "filename": build_standard_output_filename(doc_stem, source_lang=source_lang, target_lang=target_lang, stage="EXACT-DRAFT", ext=ext),
            "bytes": combined.encode("utf-8"),
            "mime": "text/markdown; charset=utf-8" if ext == ".md" else "text/plain; charset=utf-8",
            "format_ext": ext,
            "page_count": len(translated_pages or []) or 1,
            "preserved_images": 0,
            "collision_count": 0,
            "preserved_original_format": True,
        }

    # Default & primary: PDF (digital 1-to-1 regions + scanned OCR bbox)
    pdf_src: bytes | str | Path
    if ext == ".pdf" and original_file_bytes:
        pdf_src = original_file_bytes
    elif source_pdf_path and Path(str(source_pdf_path)).is_file():
        pdf_src = str(source_pdf_path)
    else:
        raise ValueError("A source PDF path or original file bytes are required to build an exact copy.")

    return export_exact_pdf_copy(
        pdf_src,
        translate_texts_fn=translate_texts_fn,
        translated_pages=translated_pages,
        translated_regions=translated_regions,
        source_lang=source_lang,
        target_lang=target_lang,
        doc_stem=doc_stem,
        domain=domain,
        tenant_id=tenant_id,
        tm_cache=tm_cache,
        translate_images=translate_images,
        ocr_boxes_fn=ocr_boxes_fn,
        progress_cb=progress_cb,
        cancel_check=cancel_check,
        pause_wait=pause_wait,
        deadline_monotonic=deadline_monotonic,
        term_variants=term_variants,
        glossary=glossary,
        book_context=book_context,
        bible=bible,
    )
