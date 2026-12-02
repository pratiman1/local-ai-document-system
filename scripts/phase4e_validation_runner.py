"""
scripts/phase4e_validation_runner.py
------------------------------------
Phase 4E Isolated Real-World Multilingual PDF Validation & Benchmark Runner.

STRICT ISOLATION:
- Read-only usage of Phase 4D (`exporters/experimental_pdf_unicode_hardened.py`)
  and Phase 4B.2 (`exporters/experimental_multilingual_pdf_exporter.py`).
- Does NOT modify any existing project files, production exporters, or UI.
- Uses ONLY synthetic PDFs created in temporary directories.
- Zero network calls, zero downloads, zero customer data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import resource
import subprocess
import sys
import tempfile
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pymupdf
import pypdf
from PIL import Image, ImageChops

# Ensure project root is importable when run as a script
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from exporters.experimental_multilingual_pdf_exporter import (  # noqa: E402
    ExperimentalMultilingualPDFExporter,
    TranslatableRegion,
)
from exporters.experimental_pdf_unicode_hardened import (  # noqa: E402
    export_hardened_multipage_overlay,
    extract_page_all_engines,
)


# =========================================================================
# Synthetic Asset Generators
# =========================================================================

def _make_synthetic_png_bytes(width: int = 120, height: int = 80) -> bytes:
    """Creates a deterministic synthetic RGB PNG image (striped badge)."""
    img = Image.new("RGB", (width, height), (240, 245, 255))
    px = img.load()
    for y in range(height):
        for x in range(width):
            if 10 <= x < width - 10 and 10 <= y < height - 10:
                if (x // 12 + y // 12) % 2 == 0:
                    px[x, y] = (30, 64, 175)
                else:
                    px[x, y] = (14, 165, 233)
            elif x < 4 or x >= width - 4 or y < 4 or y >= height - 4:
                px[x, y] = (15, 23, 42)
    import io
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _render_page_png(pdf_path: Path, page_idx: int, dpi: int = 144) -> Image.Image:
    doc = pymupdf.open(str(pdf_path))
    try:
        pix = doc[page_idx].get_pixmap(dpi=dpi, alpha=False)
        return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    finally:
        doc.close()


def _region_nonwhite_ratio(img: Image.Image, page_rect: pymupdf.Rect, bbox: Tuple[float, float, float, float], dpi: int = 144) -> float:
    scale = dpi / 72.0
    x0 = max(0, int(bbox[0] * scale))
    y0 = max(0, int(bbox[1] * scale))
    x1 = min(img.width, int(bbox[2] * scale))
    y1 = min(img.height, int(bbox[3] * scale))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    crop = img.crop((x0, y0, x1, y1)).convert("L")
    hist = crop.histogram()
    total = crop.width * crop.height
    dark = sum(hist[:245])
    return round(dark / max(1, total), 5)


def _region_pixel_exact_match(
    img_a: Image.Image,
    img_b: Image.Image,
    bbox: Tuple[float, float, float, float],
    dpi: int = 144,
) -> Tuple[bool, float]:
    if img_a.size != img_b.size:
        return False, 1.0
    scale = dpi / 72.0
    box = (
        max(0, int(bbox[0] * scale)),
        max(0, int(bbox[1] * scale)),
        min(img_a.width, int(bbox[2] * scale)),
        min(img_a.height, int(bbox[3] * scale)),
    )
    ca = img_a.crop(box)
    cb = img_b.crop(box)
    diff = ImageChops.difference(ca, cb)
    bbox_diff = diff.getbbox()
    if bbox_diff is None:
        return True, 0.0
    gray = diff.convert("L")
    hist = gray.histogram()
    total = gray.width * gray.height
    changed = total - hist[0]
    return False, round(changed / max(1, total), 6)


def _create_base_page_source(
    pdf_path: Path,
    *,
    header_text: str,
    footer_text: str,
    page_num_text: str,
    placeholder_blocks: Sequence[Tuple[Tuple[float, float, float, float], str]],
    page_size: Tuple[float, float] = (595.0, 842.0),
) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=page_size[0], height=page_size[1])
    w, h = page_size
    # Header & vector divider
    page.insert_text((45, 34), header_text, fontsize=9, color=(0.25, 0.3, 0.4))
    page.draw_line((45, 42), (w - 45, 42), color=(0.7, 0.75, 0.85), width=0.8)
    # Placeholder source English text inside translatable regions
    for bbox, txt in placeholder_blocks:
        page.insert_textbox(pymupdf.Rect(bbox), txt, fontsize=10, color=(0.2, 0.2, 0.2))
    # Footer & page number
    page.draw_line((45, h - 46), (w - 45, h - 46), color=(0.7, 0.75, 0.85), width=0.8)
    page.insert_text((45, h - 30), footer_text, fontsize=9, color=(0.3, 0.35, 0.45))
    page.insert_text((w - 95, h - 30), page_num_text, fontsize=9, color=(0.3, 0.35, 0.45))
    doc.save(str(pdf_path))
    doc.close()


# =========================================================================
# Experiment B: Forensic Per-Engine Unicode Analyzer
# =========================================================================

def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s or "")


def _reverse_rtl_words(phrase: str) -> str:
    """Visual reversal heuristic matching PDFium's LTR-ordered RTL extraction."""
    return phrase[::-1]


def analyze_engine_extraction(
    *,
    engine: str,
    extracted_raw: str,
    expected_tokens: Sequence[Dict[str, str]],
) -> Dict[str, Any]:
    """
    Compares extracted text from one engine against expected NFC tokens and
    categorizes every outcome transparently into the 7 Phase 4E categories.

    Each item in `expected_tokens` is:
      {"token": "<expected NFC>", "lang": "hin|mal|tam|tel|urd|eng|currency", "category": "..."}
    """
    ext_nfc = _nfc(extracted_raw)
    ext_compact = re.sub(r"\s+", " ", ext_nfc).strip()
    ext_nospace = re.sub(r"\s+", "", ext_nfc)

    exact_matches: List[str] = []
    missing_characters: List[Dict[str, str]] = []
    duplicated_characters: List[Dict[str, str]] = []
    reordered_matras: List[Dict[str, str]] = []
    incorrect_ligatures: List[Dict[str, str]] = []
    rtl_ordering_differences: List[Dict[str, str]] = []
    unsupported_or_unmapped_glyphs: List[Dict[str, str]] = []

    # Check global replacement/PUA/control artifacts in extracted text
    bad_glyph_chars = [
        ch for ch in ext_nfc
        if ch == "\ufffd" or (0xE000 <= ord(ch) <= 0xF8FF) or (ord(ch) < 32 and ch not in "\n\r\t")
    ]

    for item in expected_tokens:
        tok = _nfc(item["token"])
        lang = item["lang"]
        tag = item.get("category", "")

        # 1. Exact substring match in extracted NFC text?
        # Watch out for PyMuPDF duplication bug where `प्रस्थान` appears as `प्रस्थानथान`!
        # So verify bounded token match, not just prefix match inside a duplicated word.
        bounded_pat = r"(?<!\w)" + re.escape(tok) + r"(?!\w)"
        if lang in ("hin", "mal", "tam", "tel", "urd"):
            # For scripts with combining marks, check whitespace/punctuation boundaries explicitly
            ws_tokens = [t.strip(".,;:!?()[]{}\"'।-") for t in ext_compact.split()]
            if tok in ws_tokens:
                exact_matches.append(tok)
                continue
            # Check if duplicated suffix/characters exist around the exact token (MuPDF pdf_show_char quirk)
            dup_candidates = [w for w in ws_tokens if tok in w and len(w) > len(tok)]
            if dup_candidates:
                duplicated_characters.append({
                    "expected": tok,
                    "observed": dup_candidates[0],
                    "lang": lang,
                    "detail": "Token matched only with extra duplicated trailing/adjacent characters.",
                })
                continue
        else:
            if tok in ext_compact:
                exact_matches.append(tok)
                continue

        # 2. Urdu RTL visual reversal check (PDFium reverses RTL /ActualText)
        if lang == "urd":
            rev = _reverse_rtl_words(tok)
            if rev in ext_compact or rev.replace(" ", "") in ext_nospace:
                rtl_ordering_differences.append({
                    "expected": tok,
                    "observed": rev,
                    "lang": lang,
                    "detail": "Extracted in visual RTL-reversed character order instead of logical NFC order.",
                })
                continue

        # 3. Reordered matras or NFD-split vowel signs (e.g. `कि` -> `ि क`, `கொ` -> `கெ ா`, `കേരളം` -> `കേ രളം`)
        nfd_tok = unicodedata.normalize("NFD", tok)
        if tok in ext_nospace or nfd_tok in ext_nospace:
            reordered_matras.append({
                "expected": tok,
                "observed_context": _find_near_snippet(ext_compact, tok),
                "lang": lang,
                "detail": "Characters present only when spaces/NFD split vowel signs are collapsed.",
            })
            continue

        # Check character-multiset match with different ordering (reordered pre-base matra / split vowel)
        tok_chars = sorted(tok)
        matched_reordered = False
        for w in ext_compact.split():
            w_clean = w.strip(".,;:!?()[]{}\"'।-")
            if sorted(w_clean) == tok_chars and w_clean != tok:
                reordered_matras.append({
                    "expected": tok,
                    "observed": w_clean,
                    "lang": lang,
                    "detail": "Same codepoints extracted in reordered sequence.",
                })
                matched_reordered = True
                break
        if matched_reordered:
            continue

        # Check multi-token window for split/reordered matras (e.g., `कृ षि`, `क े`, `கெ ா`)
        words = ext_compact.split()
        matched_window = False
        for i in range(len(words)):
            joined2 = "".join(words[i : i + 2]).strip(".,;:!?()[]{}\"'।-")
            if len(joined2) >= len(tok) and (
                sorted(joined2) == tok_chars
                or sorted(unicodedata.normalize("NFD", joined2)) == sorted(nfd_tok)
            ):
                reordered_matras.append({
                    "expected": tok,
                    "observed": " ".join(words[i : i + 2]),
                    "lang": lang,
                    "detail": "Matra or split vowel sign separated by whitespace and/or reordered.",
                })
                matched_window = True
                break
        if matched_window:
            continue

        # 4. Classify remaining misses: incorrect ligature vs missing chars vs unmapped glyph
        present_chars = [c for c in tok if c in ext_nfc]
        missing_ch = [c for c in tok if c not in ext_nfc]
        if tag in ("conjunct", "ligature", "chillu", "gunintalu", "split_vowel") and missing_ch:
            incorrect_ligatures.append({
                "expected": tok,
                "missing_codepoints": "".join(missing_ch),
                "lang": lang,
                "detail": f"Shaped {tag} cluster did not recover expected Unicode sequence.",
            })
            unsupported_or_unmapped_glyphs.append({
                "expected": tok,
                "lang": lang,
                "detail": f"Unmapped or remapped shaped glyph(s) for '{tok}' in {engine}.",
            })
        else:
            missing_characters.append({
                "expected": tok,
                "missing_codepoints": "".join(missing_ch) if missing_ch else tok,
                "lang": lang,
                "detail": f"Expected token '{tok}' not recovered cleanly by {engine}.",
            })
            if not present_chars:
                unsupported_or_unmapped_glyphs.append({
                    "expected": tok,
                    "lang": lang,
                    "detail": f"Zero codepoints of '{tok}' recovered by {engine}.",
                })

    return {
        "engine": engine,
        "total_checked_tokens": len(expected_tokens),
        "exact_match_count": len(exact_matches),
        "exact_matches": exact_matches,
        "missing_characters": missing_characters,
        "duplicated_characters": duplicated_characters,
        "reordered_matras": reordered_matras,
        "incorrect_ligatures": incorrect_ligatures,
        "rtl_ordering_differences": rtl_ordering_differences,
        "unsupported_or_unmapped_glyphs": unsupported_or_unmapped_glyphs,
        "global_pua_or_replacement_chars_count": len(bad_glyph_chars),
    }


def _find_near_snippet(text: str, tok: str) -> str:
    if not tok:
        return ""
    idx = text.find(tok[0])
    if idx < 0:
        return text[:60]
    return text[max(0, idx - 6) : min(len(text), idx + len(tok) + 12)]


# =========================================================================
# Corpus Construction & Validation
# =========================================================================

def build_and_run_all_experiments(
    work_dir: Path,
    *,
    preview_dir: Optional[Path] = None,
    run_scale_benchmarks: bool = True,
) -> Dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)

    results: Dict[str, Any] = {
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "pymupdf": pymupdf.__version__,
            "pypdf": pypdf.__version__,
        },
        "experiment_a_corpus": [],
        "experiment_b_unicode": {},
        "experiment_b_unicode_aligned": {},
        "experiment_c_visual": {},
        "experiment_d_structure": {},
        "experiment_e_performance": {},
        "experiment_f_viewers": {},
    }

    # ---------------------------------------------------------------------
    # Corpus 01: Hindi multi-paragraph + long wrapped + mixed English + currency + bold/italic/sizes
    # ---------------------------------------------------------------------
    c1_src = work_dir / "corpus_01_hindi.pdf"
    c1_out = work_dir / "corpus_01_hindi_out.pdf"
    c1_blocks = [
        ((45, 58, 550, 96), "Heading placeholder for Hindi document"),
        ((45, 108, 550, 260), "Paragraph 1 placeholder for long wrapped Hindi paragraph"),
        ((45, 272, 550, 415), "Paragraph 2 placeholder for mixed English currency bold italic"),
        ((45, 430, 550, 560), "Paragraph 3 placeholder for Hindi conjuncts and matras"),
    ]
    _create_base_page_source(
        c1_src,
        header_text="SYNTHETIC CORPUS 01 — HINDI MULTIPARAGRAPH REPORT",
        footer_text="Confidential Synthetic Test Asset (Phase 4E)",
        page_num_text="Page 1 of 1",
        placeholder_blocks=c1_blocks,
    )
    c1_p1_html = (
        '<div style="font-size:16pt;"><b>वार्षिक प्रशासनिक प्रतिवेदन 2026</b> — '
        '<i>Annual Report</i></div>'
    )
    c1_p2_text = (
        "भारत के विद्यालय और विश्वविद्यालय शिक्षा क्षेत्र में कृषि, विज्ञान तथा प्रशासन के नए "
        "मानक स्थापित किए जा रहे हैं। इस विस्तृत अनुच्छेद का उद्देश्य यह जांचना है कि लंबा पाठ "
        "अनेक पंक्तियों में मुड़ने पर भी कि, की, क्ष, कार्य और प्रस्थान जैसे जटिल अक्षरों को "
        "बिना किसी त्रुटि के सुरक्षित रखता है या नहीं।"
    )
    c1_p3_html = (
        '<div style="font-size:11pt;">परियोजना बजट <b>₹1,25,000</b> '
        '(<i>USD $1,500 / EUR €1,380</i>) स्वीकृत किया गया है। '
        '<span style="font-size:8.5pt;">छोटे अक्षरों में टिप्पणी:</span> '
        'अधिक जानकारी के लिए <b>portal.example.org/hin</b> देखें।</div>'
    )
    c1_p4_text = "कठिन शब्द परीक्षण: क्ष प्रस्थान कृषि कार्य कि की विद्यालय प्रशासन श्री"
    c1_rep = export_hardened_multipage_overlay(
        c1_src,
        {
            1: [
                {"bbox": c1_blocks[0][0], "lang_code": "hin", "font_size": 16.0, "html": c1_p1_html},
                {"bbox": c1_blocks[1][0], "lang_code": "hin", "font_size": 11.0, "translated_text": c1_p2_text},
                {"bbox": c1_blocks[2][0], "lang_code": "hin", "font_size": 11.0, "html": c1_p3_html},
                {"bbox": c1_blocks[3][0], "lang_code": "hin", "font_size": 11.0, "translated_text": c1_p4_text},
            ]
        },
        c1_out,
        default_lang="hin",
    )
    c1_tokens = [
        {"token": "वार्षिक", "lang": "hin", "category": "reph"},
        {"token": "प्रशासनिक", "lang": "hin", "category": "conjunct"},
        {"token": "प्रतिवेदन", "lang": "hin", "category": "conjunct"},
        {"token": "विद्यालय", "lang": "hin", "category": "conjunct"},
        {"token": "कृषि", "lang": "hin", "category": "matra"},
        {"token": "क्ष", "lang": "hin", "category": "conjunct"},
        {"token": "प्रस्थान", "lang": "hin", "category": "conjunct"},
        {"token": "कार्य", "lang": "hin", "category": "reph"},
        {"token": "कि", "lang": "hin", "category": "matra"},
        {"token": "की", "lang": "hin", "category": "matra"},
        {"token": "श्री", "lang": "hin", "category": "conjunct"},
        {"token": "₹1,25,000", "lang": "currency", "category": "currency"},
        {"token": "$1,500", "lang": "currency", "category": "currency"},
        {"token": "€1,380", "lang": "currency", "category": "currency"},
        {"token": "Annual", "lang": "eng", "category": "english"},
        {"token": "portal.example.org/hin", "lang": "eng", "category": "english"},
    ]
    c1_ext = extract_page_all_engines(c1_out, 0)
    results["experiment_b_unicode"]["hindi"] = {
        eng: analyze_engine_extraction(engine=eng, extracted_raw=c1_ext[eng], expected_tokens=c1_tokens)
        for eng in ("pdfium", "pymupdf", "pypdf")
    }
    results["experiment_a_corpus"].append({
        "id": "corpus_01_hindi",
        "languages": ["hin", "eng"],
        "features": ["multi-paragraph", "long wrapped", "bold/italic", "mixed font sizes", "₹/$/€", "header/footer/page-num"],
        "pages": 1,
        "pages_aligned": c1_rep.unicode_report.pages_aligned,
        "pages_failed_closed": c1_rep.unicode_report.pages_failed_closed,
        "actualtext_spans": c1_rep.unicode_report.total_actualtext_spans,
    })

    # ---------------------------------------------------------------------
    # Corpus 02: Malayalam (all 5 atomic chillus + conjuncts + long wrapped + mixed Eng/₹)
    # ---------------------------------------------------------------------
    c2_src = work_dir / "corpus_02_malayalam.pdf"
    c2_out = work_dir / "corpus_02_malayalam_out.pdf"
    c2_blocks = [
        ((45, 58, 550, 96), "Malayalam heading placeholder"),
        ((45, 110, 550, 275), "Malayalam long wrapped paragraph placeholder"),
        ((45, 290, 550, 410), "Malayalam chillus and conjuncts placeholder"),
    ]
    _create_base_page_source(
        c2_src,
        header_text="SYNTHETIC CORPUS 02 — MALAYALAM CHILLU & CONJUNCT TEST",
        footer_text="Confidential Synthetic Test Asset (Phase 4E)",
        page_num_text="Page 1 of 1",
        placeholder_blocks=c2_blocks,
    )
    c2_p1_html = '<div style="font-size:15pt;"><b>കേരളം വിദ്യാലയം വാർഷിക റിപ്പോർട്ട്</b> — <i>Summary</i></div>'
    c2_p2_text = (
        "കേരളം സംസ്ഥാനത്തിലെ വിദ്യാലയം പദ്ധതിക്ക് ആകെ ₹85,000 അനുവദിച്ചു. "
        "ഈ ദീർഘമായ ഖണ്ഡികയിൽ മലയാളം അക്ഷരങ്ങളും ചില്ലക്ഷരങ്ങളും കൂട്ടക്ഷരങ്ങളും "
        "പല വരികളിലായി വിന്യസിക്കുമ്പോൾ ദൃശ്യരൂപവും യൂണിക്കോഡ് വേർതിരിച്ചെടുക്കലും "
        "കൃത്യമായി നിലനിൽക്കുന്നുണ്ടോ എന്ന് പരിശോധിക്കുന്നു."
    )
    c2_p3_text = "ചില്ലുകൾ: അവൻ അവർ പാൽ അവൾ കൺ ൻ ർ ൽ ൾ ൺ | കൂട്ടക്ഷരങ്ങൾ: ക്ഷണം സ്ത്രീ പ്രസ്താവന"
    c2_rep = export_hardened_multipage_overlay(
        c2_src,
        {
            1: [
                {"bbox": c2_blocks[0][0], "lang_code": "mal", "font_size": 15.0, "html": c2_p1_html},
                {"bbox": c2_blocks[1][0], "lang_code": "mal", "font_size": 11.0, "translated_text": c2_p2_text},
                {"bbox": c2_blocks[2][0], "lang_code": "mal", "font_size": 11.0, "translated_text": c2_p3_text},
            ]
        },
        c2_out,
        default_lang="mal",
    )
    c2_tokens = [
        {"token": "കേരളം", "lang": "mal", "category": "matra"},
        {"token": "വിദ്യാലയം", "lang": "mal", "category": "conjunct"},
        {"token": "അവൻ", "lang": "mal", "category": "chillu"},
        {"token": "അവർ", "lang": "mal", "category": "chillu"},
        {"token": "പാൽ", "lang": "mal", "category": "chillu"},
        {"token": "അവൾ", "lang": "mal", "category": "chillu"},
        {"token": "കൺ", "lang": "mal", "category": "chillu"},
        {"token": "ൻ", "lang": "mal", "category": "chillu"},
        {"token": "ർ", "lang": "mal", "category": "chillu"},
        {"token": "ൽ", "lang": "mal", "category": "chillu"},
        {"token": "ൾ", "lang": "mal", "category": "chillu"},
        {"token": "ൺ", "lang": "mal", "category": "chillu"},
        {"token": "ക്ഷണം", "lang": "mal", "category": "conjunct"},
        {"token": "സ്ത്രീ", "lang": "mal", "category": "conjunct"},
        {"token": "പ്രസ്താവന", "lang": "mal", "category": "conjunct"},
        {"token": "₹85,000", "lang": "currency", "category": "currency"},
        {"token": "Summary", "lang": "eng", "category": "english"},
    ]
    c2_ext = extract_page_all_engines(c2_out, 0)
    results["experiment_b_unicode"]["malayalam"] = {
        eng: analyze_engine_extraction(engine=eng, extracted_raw=c2_ext[eng], expected_tokens=c2_tokens)
        for eng in ("pdfium", "pymupdf", "pypdf")
    }
    results["experiment_a_corpus"].append({
        "id": "corpus_02_malayalam",
        "languages": ["mal", "eng"],
        "features": ["5 atomic chillus", "conjuncts", "long wrapped", "mixed English/₹", "header/footer"],
        "pages": 1,
        "pages_aligned": c2_rep.unicode_report.pages_aligned,
        "pages_failed_closed": c2_rep.unicode_report.pages_failed_closed,
        "actualtext_spans": c2_rep.unicode_report.total_actualtext_spans,
    })

    # ---------------------------------------------------------------------
    # Corpus 03: Tamil (split vowels கொ/கோ/கௌ + ஸ்ரீ + long wrapped + mixed Eng/₹)
    # ---------------------------------------------------------------------
    c3_src = work_dir / "corpus_03_tamil.pdf"
    c3_out = work_dir / "corpus_03_tamil_out.pdf"
    c3_blocks = [
        ((45, 58, 550, 96), "Tamil heading placeholder"),
        ((45, 110, 550, 275), "Tamil long wrapped paragraph placeholder"),
        ((45, 290, 550, 410), "Tamil split vowels and Grantha placeholder"),
    ]
    _create_base_page_source(
        c3_src,
        header_text="SYNTHETIC CORPUS 03 — TAMIL SPLIT VOWEL & GRANTHA TEST",
        footer_text="Confidential Synthetic Test Asset (Phase 4E)",
        page_num_text="Page 1 of 1",
        placeholder_blocks=c3_blocks,
    )
    c3_p1_html = '<div style="font-size:15pt;"><b>தமிழ் பல்கலைக்கழகம் ஆண்டு அறிக்கை</b> — <i>2026</i></div>'
    c3_p2_text = (
        "சென்னை மற்றும் ஸ்ரீரங்கம் கல்வி மையங்களுக்கு ₹64,500 நிதி ஒதுக்கீடு செய்யப்பட்டது. "
        "இந்த நீண்ட பத்தியில் தமிழ் மொழியின் கொடை, கோவில், கௌரவம் மற்றும் ஸ்ரீ போன்ற "
        "எழுத்துகள் பல வரிகளில் மடங்கும்போது சரியாக வடிவமைக்கப்பட்டு மீட்டெடுக்கப்படுகிறதா "
        "என்பதைச் சரிபார்க்கிறோம்."
    )
    c3_p3_text = "சிறப்பு எழுத்துகள்: கொ கோ கௌ கொடை கோவில் கௌரவம் ஸ்ரீ ஸ்ரீரங்கம் தமிழ் விளக்கம்"
    c3_rep = export_hardened_multipage_overlay(
        c3_src,
        {
            1: [
                {"bbox": c3_blocks[0][0], "lang_code": "tam", "font_size": 15.0, "html": c3_p1_html},
                {"bbox": c3_blocks[1][0], "lang_code": "tam", "font_size": 11.0, "translated_text": c3_p2_text},
                {"bbox": c3_blocks[2][0], "lang_code": "tam", "font_size": 11.0, "translated_text": c3_p3_text},
            ]
        },
        c3_out,
        default_lang="tam",
    )
    c3_tokens = [
        {"token": "தமிழ்", "lang": "tam", "category": "word"},
        {"token": "பல்கலைக்கழகம்", "lang": "tam", "category": "word"},
        {"token": "சென்னை", "lang": "tam", "category": "matra"},
        {"token": "ஸ்ரீ", "lang": "tam", "category": "ligature"},
        {"token": "ஸ்ரீரங்கம்", "lang": "tam", "category": "ligature"},
        {"token": "கொ", "lang": "tam", "category": "split_vowel"},
        {"token": "கோ", "lang": "tam", "category": "split_vowel"},
        {"token": "கௌ", "lang": "tam", "category": "split_vowel"},
        {"token": "கொடை", "lang": "tam", "category": "split_vowel"},
        {"token": "கோவில்", "lang": "tam", "category": "split_vowel"},
        {"token": "கௌரவம்", "lang": "tam", "category": "split_vowel"},
        {"token": "விளக்கம்", "lang": "tam", "category": "word"},
        {"token": "₹64,500", "lang": "currency", "category": "currency"},
        {"token": "2026", "lang": "eng", "category": "english"},
    ]
    c3_ext = extract_page_all_engines(c3_out, 0)
    results["experiment_b_unicode"]["tamil"] = {
        eng: analyze_engine_extraction(engine=eng, extracted_raw=c3_ext[eng], expected_tokens=c3_tokens)
        for eng in ("pdfium", "pymupdf", "pypdf")
    }
    results["experiment_a_corpus"].append({
        "id": "corpus_03_tamil",
        "languages": ["tam", "eng"],
        "features": ["split vowels கொ/கோ/கௌ", "Grantha ஸ்ரீ", "long wrapped", "mixed English/₹"],
        "pages": 1,
        "pages_aligned": c3_rep.unicode_report.pages_aligned,
        "pages_failed_closed": c3_rep.unicode_report.pages_failed_closed,
        "actualtext_spans": c3_rep.unicode_report.total_actualtext_spans,
    })

    # ---------------------------------------------------------------------
    # Corpus 04: Telugu (gunintalu + conjuncts + long wrapped + mixed Eng/₹)
    # ---------------------------------------------------------------------
    c4_src = work_dir / "corpus_04_telugu.pdf"
    c4_out = work_dir / "corpus_04_telugu_out.pdf"
    c4_blocks = [
        ((45, 58, 550, 96), "Telugu heading placeholder"),
        ((45, 110, 550, 275), "Telugu long wrapped paragraph placeholder"),
        ((45, 290, 550, 410), "Telugu gunintalu and conjuncts placeholder"),
    ]
    _create_base_page_source(
        c4_src,
        header_text="SYNTHETIC CORPUS 04 — TELUGU GUNINTALU & CONJUNCT TEST",
        footer_text="Confidential Synthetic Test Asset (Phase 4E)",
        page_num_text="Page 1 of 1",
        placeholder_blocks=c4_blocks,
    )
    c4_p1_html = '<div style="font-size:15pt;"><b>తెలుగు విద్యార్థులు వార్షిక నివేదిక</b> — <i>Report</i></div>'
    c4_p2_text = (
        "తెలుగు సాహిత్యం మరియు శాస్త్ర పరిశోధన కోసం ₹92,400 నిధిని కేటాయించారు. "
        "ఈ సుదీర్ఘ పేరాలో గుణింతాలు, ఒత్తులు మరియు సంయుక్తాక్షరాలు అనేక పంక్తులలో "
        "అమర్చబడినప్పుడు దృశ్య నాణ్యత మరియు యూనికోడ్ సమాచారం సరిగ్గా నిలుస్తుందా "
        "అని పరిశీలిస్తున్నాము."
    )
    c4_p3_text = "గుణింతాలు: కి కీ కు కూ కె కే కొ కో | సంయుక్తాక్షరాలు: కృష్ణ స్త్రీ ప్రస్థానం సమాచారం"
    c4_rep = export_hardened_multipage_overlay(
        c4_src,
        {
            1: [
                {"bbox": c4_blocks[0][0], "lang_code": "tel", "font_size": 15.0, "html": c4_p1_html},
                {"bbox": c4_blocks[1][0], "lang_code": "tel", "font_size": 11.0, "translated_text": c4_p2_text},
                {"bbox": c4_blocks[2][0], "lang_code": "tel", "font_size": 11.0, "translated_text": c4_p3_text},
            ]
        },
        c4_out,
        default_lang="tel",
    )
    c4_tokens = [
        {"token": "తెలుగు", "lang": "tel", "category": "gunintalu"},
        {"token": "విద్యార్థులు", "lang": "tel", "category": "conjunct"},
        {"token": "కి", "lang": "tel", "category": "gunintalu"},
        {"token": "కీ", "lang": "tel", "category": "gunintalu"},
        {"token": "కు", "lang": "tel", "category": "gunintalu"},
        {"token": "కూ", "lang": "tel", "category": "gunintalu"},
        {"token": "కె", "lang": "tel", "category": "gunintalu"},
        {"token": "కే", "lang": "tel", "category": "gunintalu"},
        {"token": "కొ", "lang": "tel", "category": "gunintalu"},
        {"token": "కో", "lang": "tel", "category": "gunintalu"},
        {"token": "కృష్ణ", "lang": "tel", "category": "conjunct"},
        {"token": "స్త్రీ", "lang": "tel", "category": "conjunct"},
        {"token": "ప్రస్థానం", "lang": "tel", "category": "conjunct"},
        {"token": "సమాచారం", "lang": "tel", "category": "word"},
        {"token": "₹92,400", "lang": "currency", "category": "currency"},
        {"token": "Report", "lang": "eng", "category": "english"},
    ]
    c4_ext = extract_page_all_engines(c4_out, 0)
    results["experiment_b_unicode"]["telugu"] = {
        eng: analyze_engine_extraction(engine=eng, extracted_raw=c4_ext[eng], expected_tokens=c4_tokens)
        for eng in ("pdfium", "pymupdf", "pypdf")
    }
    results["experiment_a_corpus"].append({
        "id": "corpus_04_telugu",
        "languages": ["tel", "eng"],
        "features": ["gunintalu కి/కీ/కొ/కో", "conjuncts కృష్ణ/స్త్రీ/ప్రస్థానం", "long wrapped", "mixed English/₹"],
        "pages": 1,
        "pages_aligned": c4_rep.unicode_report.pages_aligned,
        "pages_failed_closed": c4_rep.unicode_report.pages_failed_closed,
        "actualtext_spans": c4_rep.unicode_report.total_actualtext_spans,
    })

    # ---------------------------------------------------------------------
    # Corpus 05: Urdu Nastaliq RTL + long wrapped + mixed English/currency
    # ---------------------------------------------------------------------
    c5_src = work_dir / "corpus_05_urdu.pdf"
    c5_out = work_dir / "corpus_05_urdu_out.pdf"
    c5_blocks = [
        ((45, 58, 550, 105), "Urdu heading placeholder"),
        ((45, 118, 550, 310), "Urdu long wrapped paragraph placeholder"),
        ((45, 325, 550, 445), "Urdu mixed currency and English placeholder"),
    ]
    _create_base_page_source(
        c5_src,
        header_text="SYNTHETIC CORPUS 05 — URDU NASTALIQ RTL TEST",
        footer_text="Confidential Synthetic Test Asset (Phase 4E)",
        page_num_text="Page 1 of 1",
        placeholder_blocks=c5_blocks,
    )
    c5_p1_text = "اردو زبان اور ثقافت کا تعارف"
    c5_p2_text = (
        "یہ دستاویز جدید نظام کی جانچ کے لیے تیار کی گئی ہے تاکہ نستعلیق رسم الخط میں "
        "طویل عبارت اور متعدد سطور کی درست نمائش اور یونیکوڈ متن کی بازیابی کا جائزہ "
        "لیا جا سکے"
    )
    c5_p3_text = "منصوبہ بجٹ ₹50,000 اور سال 2026 PDF رپورٹ"
    c5_rep = export_hardened_multipage_overlay(
        c5_src,
        {
            1: [
                {"bbox": c5_blocks[0][0], "lang_code": "urd", "font_size": 14.0, "translated_text": c5_p1_text},
                {"bbox": c5_blocks[1][0], "lang_code": "urd", "font_size": 11.0, "translated_text": c5_p2_text},
                {"bbox": c5_blocks[2][0], "lang_code": "urd", "font_size": 11.0, "translated_text": c5_p3_text},
            ]
        },
        c5_out,
        default_lang="urd",
    )
    c5_tokens = [
        {"token": "اردو", "lang": "urd", "category": "rtl"},
        {"token": "زبان", "lang": "urd", "category": "rtl"},
        {"token": "ثقافت", "lang": "urd", "category": "rtl"},
        {"token": "تعارف", "lang": "urd", "category": "rtl"},
        {"token": "دستاویز", "lang": "urd", "category": "rtl"},
        {"token": "نستعلیق", "lang": "urd", "category": "rtl"},
        {"token": "یونیکوڈ", "lang": "urd", "category": "rtl"},
        {"token": "رپورٹ", "lang": "urd", "category": "rtl"},
        {"token": "₹50,000", "lang": "currency", "category": "currency"},
        {"token": "2026", "lang": "eng", "category": "english"},
        {"token": "PDF", "lang": "eng", "category": "english"},
    ]
    c5_ext = extract_page_all_engines(c5_out, 0)
    results["experiment_b_unicode"]["urdu"] = {
        eng: analyze_engine_extraction(engine=eng, extracted_raw=c5_ext[eng], expected_tokens=c5_tokens)
        for eng in ("pdfium", "pymupdf", "pypdf")
    }
    results["experiment_a_corpus"].append({
        "id": "corpus_05_urdu",
        "languages": ["urd", "eng"],
        "features": ["Nastaliq RTL", "multi-paragraph", "long wrapped", "mixed English/₹"],
        "pages": 1,
        "pages_aligned": c5_rep.unicode_report.pages_aligned,
        "pages_failed_closed": c5_rep.unicode_report.pages_failed_closed,
        "actualtext_spans": c5_rep.unicode_report.total_actualtext_spans,
    })

    # ---------------------------------------------------------------------
    # Corpus 06: Multi-Column Table (4 columns x 4 rows, vector borders, 4 Indic scripts + currency)
    # ---------------------------------------------------------------------
    c6_src = work_dir / "corpus_06_table.pdf"
    c6_out = work_dir / "corpus_06_table_out.pdf"
    doc6 = pymupdf.open()
    p6 = doc6.new_page(width=595, height=842)
    p6.insert_text((45, 34), "SYNTHETIC CORPUS 06 — MULTILINGUAL TABLE", fontsize=9, color=(0.25, 0.3, 0.4))
    p6.insert_text((45, 812), "Synthetic Footer — Table Layout Test", fontsize=9, color=(0.3, 0.35, 0.45))
    p6.insert_text((500, 812), "Page 1 of 1", fontsize=9, color=(0.3, 0.35, 0.45))

    col_xs = [45, 165, 315, 445, 550]
    row_ys = [80, 125, 185, 245, 305]
    # Draw crisp vector table grid
    for y in row_ys:
        p6.draw_line((col_xs[0], y), (col_xs[-1], y), color=(0.15, 0.2, 0.3), width=1.0)
    for x in col_xs:
        p6.draw_line((x, row_ys[0]), (x, row_ys[-1]), color=(0.15, 0.2, 0.3), width=1.0)

    table_data = [
        [("eng", "Language"), ("eng", "Region / Term"), ("eng", "Complex Cluster"), ("eng", "Budget")],
        [("hin", "हिन्दी"), ("hin", "विद्यालय कृषि"), ("hin", "क्ष प्रस्थान"), ("eng", "₹45,000")],
        [("mal", "മലയാളം"), ("mal", "കേരളം അവൻ"), ("mal", "ക്ഷണം സ്ത്രീ"), ("eng", "$540.00")],
        [("tam", "தமிழ்"), ("tam", "சென்னை கொடை"), ("tam", "ஸ்ரீ கோவில்"), ("eng", "€495.00")],
    ]
    c6_regions: List[Dict[str, Any]] = []
    for r_idx, row in enumerate(table_data):
        for c_idx, (lc, txt) in enumerate(row):
            # Inset cell rect by 4pt so border lines remain completely untouched
            cell_rect = (col_xs[c_idx] + 4, row_ys[r_idx] + 4, col_xs[c_idx + 1] - 4, row_ys[r_idx + 1] - 4)
            p6.insert_textbox(pymupdf.Rect(cell_rect), f"src_{r_idx}_{c_idx}", fontsize=9)
            c6_regions.append({
                "bbox": cell_rect,
                "lang_code": lc,
                "font_size": 10.0,
                "translated_text": txt,
            })

    # Second table below: intentionally tight cell (height=18pt) with long text to probe Phase 4D overflow handling!
    tight_rect = (45, 360, 220, 380)
    p6.draw_rect(pymupdf.Rect(tight_rect), color=(0.7, 0.1, 0.1), width=1.0)
    p6.insert_textbox(pymupdf.Rect(tight_rect), "Tight cell source", fontsize=9)

    doc6.save(str(c6_src))
    doc6.close()

    c6_rep = export_hardened_multipage_overlay(c6_src, {1: c6_regions}, c6_out, default_lang="hin")
    c6_ext = extract_page_all_engines(c6_out, 0)
    c6_tokens = [
        {"token": "हिन्दी", "lang": "hin", "category": "word"},
        {"token": "क्ष", "lang": "hin", "category": "conjunct"},
        {"token": "प्रस्थान", "lang": "hin", "category": "conjunct"},
        {"token": "മലയാളം", "lang": "mal", "category": "word"},
        {"token": "ക്ഷണം", "lang": "mal", "category": "conjunct"},
        {"token": "தமிழ்", "lang": "tam", "category": "word"},
        {"token": "ஸ்ரீ", "lang": "tam", "category": "ligature"},
        {"token": "கோவில்", "lang": "tam", "category": "split_vowel"},
        {"token": "₹45,000", "lang": "currency", "category": "currency"},
        {"token": "$540.00", "lang": "currency", "category": "currency"},
        {"token": "€495.00", "lang": "currency", "category": "currency"},
    ]
    results["experiment_b_unicode"]["table_multilingual"] = {
        eng: analyze_engine_extraction(engine=eng, extracted_raw=c6_ext[eng], expected_tokens=c6_tokens)
        for eng in ("pdfium", "pymupdf", "pypdf")
    }
    results["experiment_a_corpus"].append({
        "id": "corpus_06_table",
        "languages": ["hin", "mal", "tam", "eng"],
        "features": ["4x4 vector-bordered table", "multi-script cells", "currency symbols"],
        "pages": 1,
        "pages_aligned": c6_rep.unicode_report.pages_aligned,
        "pages_failed_closed": c6_rep.unicode_report.pages_failed_closed,
        "actualtext_spans": c6_rep.unicode_report.total_actualtext_spans,
    })

    # ---------------------------------------------------------------------
    # Corpus 07: Full Structure Preservation (Portrait/Landscape/Letter, Metadata, Nested TOC,
    # Hyperlinks, Annotations, Raster Image, Vector Graphics, Existing Marked Content)
    # ---------------------------------------------------------------------
    c7_src = work_dir / "corpus_07_structure.pdf"
    c7_out = work_dir / "corpus_07_structure_out.pdf"
    png_bytes = _make_synthetic_png_bytes(140, 90)
    doc7 = pymupdf.open()
    # Page 1: Portrait A4 with image, vector chart, hyperlink, sticky note, non-empty + empty Artifact BMC
    p7_1 = doc7.new_page(width=595, height=842)
    p7_1.insert_text((45, 34), "HEADER PORTRAIT A4", fontsize=9)
    p7_1.insert_textbox(pymupdf.Rect(45, 65, 540, 180), "Portrait source paragraph text.", fontsize=11)
    img_rect = pymupdf.Rect(45, 220, 185, 310)
    p7_1.insert_image(img_rect, stream=png_bytes)
    # Vector bar chart next to image
    p7_1.draw_rect(pymupdf.Rect(220, 220, 520, 310), color=(0.2, 0.3, 0.5), width=1.0)
    p7_1.draw_rect(pymupdf.Rect(240, 260, 275, 305), fill=(0.15, 0.4, 0.8), color=None)
    p7_1.draw_rect(pymupdf.Rect(295, 240, 330, 305), fill=(0.1, 0.65, 0.55), color=None)
    p7_1.draw_circle((430, 265), 28, color=(0.8, 0.3, 0.1), width=1.5)
    # Hyperlink (external URI); internal GoTo link added after page 2 is created
    p7_1.insert_link({"kind": pymupdf.LINK_URI, "from": pymupdf.Rect(45, 340, 240, 360), "uri": "https://example.org/phase4e"})
    p7_1.insert_text((45, 355), "External Link: example.org/phase4e", fontsize=10, color=(0.0, 0.2, 0.8))
    p7_1.insert_text((280, 355), "Jump to Page 2", fontsize=10, color=(0.0, 0.2, 0.8))
    # Sticky-note annotation
    p7_1.add_text_annot(pymupdf.Point(530, 350), "Reviewer note: preserve annotations")
    # Inject existing non-empty marked-content sequence + empty marked-content sequence
    c_xrefs = p7_1.get_contents()
    orig_st = doc7.xref_stream(c_xrefs[0]).decode("latin1")
    extra_mc = (
        "\n/Artifact << /Type /Pagination >> BDC\n"
        "q 0.5 0.5 0.5 RG 45 790 m 540 790 l S Q\n"
        "EMC\n"
        "/Artifact BMC\nEMC\n"
    )
    doc7.update_stream(c_xrefs[0], (orig_st + extra_mc).encode("latin1"))

    # Page 2: Landscape A4
    p7_2 = doc7.new_page(width=842, height=595)
    p7_2.insert_text((45, 34), "HEADER LANDSCAPE A4", fontsize=9)
    p7_2.insert_textbox(pymupdf.Rect(45, 65, 780, 200), "Landscape source paragraph text.", fontsize=11)

    # Page 3: US Letter
    p7_3 = doc7.new_page(width=612, height=792)
    p7_3.insert_text((45, 34), "HEADER US LETTER", fontsize=9)
    p7_3.insert_textbox(pymupdf.Rect(45, 65, 560, 200), "Letter source paragraph text.", fontsize=11)

    # Now add internal GoTo link from Page 1 -> Page 2 (re-fetch doc7[0] after new_page calls)
    doc7[0].insert_link({"kind": pymupdf.LINK_GOTO, "from": pymupdf.Rect(280, 340, 460, 360), "page": 1, "to": pymupdf.Point(45, 45)})

    # Metadata & nested TOC
    doc7.set_metadata({
        "title": "Phase 4E Structure Validation Corpus",
        "author": "Synthetic Test Harness",
        "subject": "Multilingual PDF Preservation",
        "keywords": "Hindi, Malayalam, Tamil, Telugu, Urdu",
        "creator": "Local AI Document System Synthetic Builder",
    })
    nested_toc = [
        [1, "Chapter 1: Portrait Overview", 1],
        [2, "Section 1.1: Media & Links", 1],
        [1, "Chapter 2: Landscape Layout", 2],
        [2, "Section 2.1: Wide Content", 2],
        [3, "Subsection 2.1.1: Letter Appendix", 3],
    ]
    doc7.set_toc(nested_toc)
    doc7.save(str(c7_src))
    doc7.close()

    c7_rep = export_hardened_multipage_overlay(
        c7_src,
        {
            1: [{"bbox": (45, 65, 540, 180), "lang_code": "hin", "font_size": 11.5,
                 "translated_text": "चित्र, वेक्टर ग्राफिक्स, हाइपरलिंक और टिप्पणियाँ पूरी तरह सुरक्षित रहनी चाहिए।"}],
            2: [{"bbox": (45, 65, 780, 200), "lang_code": "mal", "font_size": 11.5,
                 "translated_text": "ലാൻഡ്‌സ്‌കേപ്പ് പേജിൽ കേരളം വിദ്യാലയം ക്ഷണം അവൻ കൃത്യമായി ദൃശ്യമാകണം."}],
            3: [{"bbox": (45, 65, 560, 200), "lang_code": "tel", "font_size": 11.5,
                 "translated_text": "లెటర్ పరిమాణం పేజీలో తెలుగు కృష్ణ స్త్రీ ప్రస్థానం స్పష్టంగా కనిపించాలి."}],
        },
        c7_out,
        default_lang="hin",
    )

    # Inspect structure before vs after (Experiment D)
    s7_before = pymupdf.open(str(c7_src))
    s7_after = pymupdf.open(str(c7_out))
    try:
        p1_st_after = s7_after[0].read_contents().decode("latin1", errors="replace")
        # Compare embedded PNG bytes directly
        imgs_before = s7_before[0].get_images(full=True)
        imgs_after = s7_after[0].get_images(full=True)
        img_hash_before = hashlib.sha256(s7_before.extract_image(imgs_before[0][0])["image"]).hexdigest()
        img_hash_after = hashlib.sha256(s7_after.extract_image(imgs_after[0][0])["image"]).hexdigest() if imgs_after else ""

        results["experiment_d_structure"]["corpus_07_structure"] = {
            "page_count_before": len(s7_before),
            "page_count_after": len(s7_after),
            "page_dimensions_before": [(round(p.rect.width, 2), round(p.rect.height, 2)) for p in s7_before],
            "page_dimensions_after": [(round(p.rect.width, 2), round(p.rect.height, 2)) for p in s7_after],
            "metadata_preserved": all(
                s7_after.metadata.get(k) == s7_before.metadata.get(k)
                for k in ("title", "author", "subject", "keywords", "creator")
            ),
            "metadata_after": {k: s7_after.metadata.get(k) for k in ("title", "author", "subject", "keywords", "creator")},
            "toc_before": s7_before.get_toc(),
            "toc_after": s7_after.get_toc(),
            "toc_exact_match": s7_before.get_toc() == s7_after.get_toc(),
            "links_before_count": len(s7_before[0].get_links()),
            "links_after_count": len(s7_after[0].get_links()),
            "links_uris_after": [lk.get("uri") for lk in s7_after[0].get_links() if lk.get("uri")],
            "links_goto_pages_after": [lk.get("page") for lk in s7_after[0].get_links() if lk.get("kind") == pymupdf.LINK_GOTO],
            "annots_before_count": len(list(s7_before[0].annots() or [])),
            "annots_after_count": len(list(s7_after[0].annots() or [])),
            "annot_contents_after": [a.info.get("content") for a in (s7_after[0].annots() or [])],
            "images_before_count": len(imgs_before),
            "images_after_count": len(imgs_after),
            "image_payload_sha256_identical": (img_hash_before == img_hash_after and bool(img_hash_before)),
            "drawings_before_count": len(s7_before[0].get_drawings()),
            "drawings_after_count": len(s7_after[0].get_drawings()),
            "nonempty_artifact_mc_preserved": bool(
                re.search(r"/Artifact\s*<<\s*/Type\s*/Pagination\s*>>\s*BDC", p1_st_after)
            ),
            "empty_artifact_mc_preserved": "/Artifact BMC\nEMC" in p1_st_after,
            "unique_font_xrefs_after": c7_rep.unique_font_xrefs,
            "total_page_font_refs_after": c7_rep.total_page_font_refs,
            "content_stream_counts_after": [len(p.get_contents()) for p in s7_after],
            "pages_aligned": c7_rep.unicode_report.pages_aligned,
            "pages_failed_closed": c7_rep.unicode_report.pages_failed_closed,
        }
    finally:
        s7_before.close()
        s7_after.close()

    results["experiment_a_corpus"].append({
        "id": "corpus_07_structure",
        "languages": ["hin", "mal", "tel", "eng"],
        "features": ["Portrait+Landscape+Letter", "metadata", "nested TOC", "URI+GoTo links", "annotations", "PNG image", "vector graphics", "marked content"],
        "pages": 3,
        "pages_aligned": c7_rep.unicode_report.pages_aligned,
        "pages_failed_closed": c7_rep.unicode_report.pages_failed_closed,
        "actualtext_spans": c7_rep.unicode_report.total_actualtext_spans,
    })

    # ---------------------------------------------------------------------
    # Corpus 08: Rotated Pages (0, 90, 180, 270 degrees) — Empirical Probe!
    # ---------------------------------------------------------------------
    c8_src = work_dir / "corpus_08_rotated.pdf"
    c8_out = work_dir / "corpus_08_rotated_out.pdf"
    doc8 = pymupdf.open()
    rotations = [0, 90, 180, 270]
    for rot in rotations:
        pg = doc8.new_page(width=595, height=842)
        pg.set_rotation(rot)
        # Note: after set_rotation(90/270), pg.rect becomes (0, 0, 842, 595) in visual coords
        pg.draw_rect(pymupdf.Rect(40, 40, pg.rect.width - 40, pg.rect.height - 40), color=(0.2, 0.4, 0.7), width=1.2)
        pg.insert_text((55, 70), f"ROTATION {rot} DEG HEADER", fontsize=11, color=(0.1, 0.2, 0.5))
        pg.insert_textbox(pymupdf.Rect(55, 100, 450, 220), f"Source text on rotated {rot} page.", fontsize=11)
    doc8.save(str(c8_src))
    doc8.close()

    c8_spec = {
        i + 1: [{
            "bbox": (55, 100, 450, 220),
            "lang_code": "hin",
            "font_size": 12.0,
            "translated_text": f"घुमाया गया पृष्ठ {rot} डिग्री: हिन्दी क्ष प्रस्थान कृषि।",
        }]
        for i, rot in enumerate(rotations)
    }
    c8_rep = export_hardened_multipage_overlay(c8_src, c8_spec, c8_out, default_lang="hin")

    d8_after = pymupdf.open(str(c8_out))
    rotated_findings: List[Dict[str, Any]] = []
    try:
        for i, rot in enumerate(rotations):
            pg = d8_after[i]
            # Check where text words actually landed in visual coordinates vs expected bbox (55, 100, 450, 220)
            words = pg.get_text("words")
            # Filter out header words ("ROTATION", str(rot), "DEG", "HEADER")
            hindi_words = [w for w in words if w[4] not in ("ROTATION", str(rot), "DEG", "HEADER")]
            if hindi_words:
                min_x = round(min(w[0] for w in hindi_words), 1)
                min_y = round(min(w[1] for w in hindi_words), 1)
                max_x = round(max(w[2] for w in hindi_words), 1)
                max_y = round(max(w[3] for w in hindi_words), 1)
                in_expected_bbox = (min_x >= 45 and min_y >= 90 and max_x <= 465 and max_y <= 235)
            else:
                min_x = min_y = max_x = max_y = -1.0
                in_expected_bbox = False
            # Also check text orientation via rawdict/dict line dir
            td = pg.get_text("dict")
            line_dirs = []
            for b in td.get("blocks", []):
                for ln in b.get("lines", []):
                    txt_l = "".join(s.get("text", "") for s in ln.get("spans", []))
                    if "ROTATION" not in txt_l and txt_l.strip():
                        line_dirs.append([round(ln["dir"][0], 2), round(ln["dir"][1], 2)])
            ext8 = extract_page_all_engines(c8_out, i)
            rotated_findings.append({
                "page": i + 1,
                "rotation": pg.rotation,
                "visual_rect": [round(pg.rect.width, 1), round(pg.rect.height, 1)],
                "expected_bbox": [55, 100, 450, 220],
                "actual_text_bbox": [min_x, min_y, max_x, max_y],
                "landed_in_expected_bbox": in_expected_bbox,
                "text_line_dirs": line_dirs[:3],
                "pdfium_extracted_exact_hin": ("क्ष" in _nfc(ext8["pdfium"]) and "प्रस्थान" in _nfc(ext8["pdfium"])),
            })
    finally:
        d8_after.close()

    results["experiment_d_structure"]["corpus_08_rotated_pages"] = {
        "pages_aligned": c8_rep.unicode_report.pages_aligned,
        "pages_failed_closed": c8_rep.unicode_report.pages_failed_closed,
        "per_page": rotated_findings,
    }
    results["experiment_a_corpus"].append({
        "id": "corpus_08_rotated_pages",
        "languages": ["hin", "eng"],
        "features": ["rotation 0/90/180/270"],
        "pages": 4,
        "pages_aligned": c8_rep.unicode_report.pages_aligned,
        "pages_failed_closed": c8_rep.unicode_report.pages_failed_closed,
        "actualtext_spans": c8_rep.unicode_report.total_actualtext_spans,
    })

    # ---------------------------------------------------------------------
    # Corpus 09: Real-World Edge Cases & Failure-Mode Probes!
    # Page 1: Long text overflowing tight bbox (does Phase 4D clip + fail closed?)
    # Page 2: Hyphenated Indic compound (`भारत-वर्ष`), slash (`हिन्दी/தமிழ்`), inline `<b>` split inside word
    # Page 3: Mixed Indic + Devanagari danda (`।`) + Devanagari digits (`२०२६`) + quotes (`"क्ष"`)
    # ---------------------------------------------------------------------
    c9_src = work_dir / "corpus_09_edge_cases.pdf"
    c9_out = work_dir / "corpus_09_edge_cases_out.pdf"
    doc9 = pymupdf.open()
    for p_label in ("Page 1: Tight BBox Overflow", "Page 2: Punctuation/Hyphen/Inline Tag Splits", "Page 3: Danda/Digits/Quotes"):
        pg = doc9.new_page(width=595, height=842)
        pg.insert_text((45, 34), f"SYNTHETIC CORPUS 09 — {p_label}", fontsize=9)
        pg.draw_rect(pymupdf.Rect(45, 80, 260, 118), color=(0.8, 0.2, 0.2), width=0.8)
        pg.insert_textbox(pymupdf.Rect(45, 80, 520, 240), "Edge case placeholder", fontsize=11)
    doc9.save(str(c9_src))
    doc9.close()

    c9_rep = export_hardened_multipage_overlay(
        c9_src,
        {
            # Page 1: Deliberately tiny 38pt-tall bbox with 6-line paragraph
            1: [{
                "bbox": (45, 80, 260, 118),
                "lang_code": "hin",
                "font_size": 12.0,
                "translated_text": (
                    "यह बहुत लंबा अनुच्छेद जानबूझकर छोटे बक्से में रखा गया है ताकि यह देखा जा सके कि "
                    "ओवरफ्लो होने पर क्या पाठ कट जाता है और क्या यूनिकोड संरेखण फेल-क्लोज्ड हो जाता है।"
                ),
            }],
            # Page 2: Hyphenated Indic word + slash mixed-script + mid-word bold tag
            2: [{
                "bbox": (45, 80, 520, 220),
                "lang_code": "hin",
                "font_size": 11.5,
                "html": '<div>भारत-वर्ष और उत्तर-प्रदेश में <b>हिन्दी</b>/<span>தமிழ்</span> तथा वि<b>द्या</b>लय परीक्षण।</div>',
            }],
            # Page 3: Devanagari danda (।), Devanagari digits (२०२६), quotes around Indic
            3: [{
                "bbox": (45, 80, 520, 220),
                "lang_code": "hin",
                "font_size": 11.5,
                "translated_text": 'वर्ष २०२६ में "क्ष" तथा "प्रस्थान" शब्दों का परीक्षण पूरा हुआ।',
            }],
        },
        c9_out,
        default_lang="hin",
    )
    c9_page_details = []
    for pr in c9_rep.unicode_report.page_reports:
        ext9 = extract_page_all_engines(c9_out, pr.page_number - 1)
        c9_page_details.append({
            "page": pr.page_number,
            "source_indic_runs": pr.source_indic_runs,
            "stream_indic_runs": pr.stream_indic_runs,
            "aligned": pr.aligned,
            "script_verified": pr.script_verified,
            "actualtext_spans_injected": pr.actualtext_spans_injected,
            "warnings": pr.warnings,
            "pdfium_text": _nfc(ext9["pdfium"]).strip(),
            "pymupdf_text": _nfc(ext9["pymupdf"]).strip(),
        })
    results["experiment_d_structure"]["corpus_09_edge_cases"] = {
        "pages_aligned": c9_rep.unicode_report.pages_aligned,
        "pages_failed_closed": c9_rep.unicode_report.pages_failed_closed,
        "per_page": c9_page_details,
    }
    results["experiment_a_corpus"].append({
        "id": "corpus_09_edge_cases",
        "languages": ["hin", "tam"],
        "features": ["tight-bbox overflow", "hyphenated Indic", "mid-word <b> split", "danda/Devanagari digits/quotes"],
        "pages": 3,
        "pages_aligned": c9_rep.unicode_report.pages_aligned,
        "pages_failed_closed": c9_rep.unicode_report.pages_failed_closed,
        "actualtext_spans": c9_rep.unicode_report.total_actualtext_spans,
    })

    # ---------------------------------------------------------------------
    # Experiment C: Matched-DPI (144 DPI) Visual Validation & Optional PNG Previews
    # ---------------------------------------------------------------------
    visual_checks: Dict[str, Any] = {}
    visual_targets = [
        ("hindi", c1_src, c1_out, 0, c1_blocks, (45, 18, 550, 44), (45, 795, 550, 825)),
        ("malayalam", c2_src, c2_out, 0, c2_blocks, (45, 18, 550, 44), (45, 795, 550, 825)),
        ("tamil", c3_src, c3_out, 0, c3_blocks, (45, 18, 550, 44), (45, 795, 550, 825)),
        ("telugu", c4_src, c4_out, 0, c4_blocks, (45, 18, 550, 44), (45, 795, 550, 825)),
        ("urdu", c5_src, c5_out, 0, c5_blocks, (45, 18, 550, 44), (45, 795, 550, 825)),
    ]
    for name, sp, op, p_idx, blks, hdr_box, ftr_box in visual_targets:
        orig_img = _render_page_png(sp, p_idx, dpi=144)
        exp_img = _render_page_png(op, p_idx, dpi=144)
        if preview_dir is not None:
            orig_img.save(str(preview_dir / f"{name}_orig.png"))
            exp_img.save(str(preview_dir / f"{name}_exported.png"))

        hdr_exact, hdr_diff = _region_pixel_exact_match(orig_img, exp_img, hdr_box, dpi=144)
        ftr_exact, ftr_diff = _region_pixel_exact_match(orig_img, exp_img, ftr_box, dpi=144)

        # Inspect font rendering and paragraph bounding boxes (check vertical overlap & clipping)
        d_exp = pymupdf.open(str(op))
        try:
            pg = d_exp[p_idx]
            fonts = sorted({f[3] for f in pg.get_fonts(full=True)})
            # Check Urdu RTL glyph x-progression if urdu
            rtl_ok = None
            if name == "urdu":
                raw_d = pg.get_text("rawdict")
                for b in raw_d.get("blocks", []):
                    for ln in b.get("lines", []):
                        for spn in ln.get("spans", []):
                            if "Nastaliq" in spn.get("font", "") or "Urdu" in spn.get("font", ""):
                                chars = spn.get("chars", [])
                                if len(chars) >= 2:
                                    rtl_ok = chars[0]["origin"][0] > chars[-1]["origin"][0]
                                    break
            # Check gap between consecutive rendered blocks (no overlapping paragraphs)
            block_dark_ratios = [
                _region_nonwhite_ratio(exp_img, pg.rect, b[0], dpi=144) for b in blks
            ]
            # Check bold/italic fonts embedded (does Indic get a bold font or only Regular?)
            indic_bold_fonts = [fn for fn in fonts if "Bold" in fn and any(s in fn for s in ("Devanagari", "Malayalam", "Tamil", "Telugu", "Urdu"))]
            latin_bold_italic = [fn for fn in fonts if ("Bold" in fn or "Italic" in fn) and "Nimbus" in fn]
        finally:
            d_exp.close()

        visual_checks[name] = {
            "dpi": 144,
            "same_pixel_dimensions": (orig_img.size == exp_img.size),
            "dimensions_px": list(exp_img.size),
            "header_pixel_identical": hdr_exact,
            "header_diff_ratio": hdr_diff,
            "footer_and_pagenum_pixel_identical": ftr_exact,
            "footer_diff_ratio": ftr_diff,
            "region_ink_ratios": block_dark_ratios,
            "all_regions_non_blank": all(r > 0.005 for r in block_dark_ratios),
            "fonts_embedded": fonts,
            "indic_bold_fonts_embedded": indic_bold_fonts,
            "latin_bold_italic_fonts_embedded": latin_bold_italic,
            "urdu_rtl_glyph_order_verified": rtl_ok,
        }

    # Visual check for Corpus 06 (table), Corpus 07 (image+vector), Corpus 08 (rotated 90), Corpus 09 (overflow)
    for label, sp, op, p_idx in [
        ("table", c6_src, c6_out, 0),
        ("structure_p1", c7_src, c7_out, 0),
        ("rotated_90", c8_src, c8_out, 1),
        ("edge_overflow_p1", c9_src, c9_out, 0),
    ]:
        orig_img = _render_page_png(sp, p_idx, dpi=144)
        exp_img = _render_page_png(op, p_idx, dpi=144)
        if preview_dir is not None:
            orig_img.save(str(preview_dir / f"{label}_orig.png"))
            exp_img.save(str(preview_dir / f"{label}_exported.png"))
        extra_v: Dict[str, Any] = {
            "dpi": 144,
            "same_pixel_dimensions": (orig_img.size == exp_img.size),
            "dimensions_px": list(exp_img.size),
        }
        if label == "structure_p1":
            img_match, img_diff = _region_pixel_exact_match(orig_img, exp_img, (45, 220, 185, 310), dpi=144)
            vec_match, vec_diff = _region_pixel_exact_match(orig_img, exp_img, (220, 220, 520, 310), dpi=144)
            extra_v["raster_image_pixel_identical"] = img_match
            extra_v["raster_image_diff_ratio"] = img_diff
            extra_v["vector_diagram_pixel_identical"] = vec_match
            extra_v["vector_diagram_diff_ratio"] = vec_diff
        visual_checks[label] = extra_v

    results["experiment_c_visual"] = visual_checks

    # ---------------------------------------------------------------------
    # Experiment B (Aligned Control): Same 5 scripts WITHOUT ₹-in-Indic-run
    # and WITHOUT Urdu dy>=8.25pt trigger so Phase 4D aligns 100% and we can
    # measure true per-engine extraction of the hardened /ActualText + CMap!
    # ---------------------------------------------------------------------
    aligned_controls = [
        (
            "hindi",
            "hin",
            "वार्षिक प्रशासनिक प्रतिवेदन 2026: विद्यालय कृषि क्ष प्रस्थान कार्य कि की प्रशासन श्री Annual Report",
            [
                {"token": "वार्षिक", "lang": "hin", "category": "reph"},
                {"token": "प्रशासनिक", "lang": "hin", "category": "conjunct"},
                {"token": "प्रतिवेदन", "lang": "hin", "category": "conjunct"},
                {"token": "विद्यालय", "lang": "hin", "category": "conjunct"},
                {"token": "कृषि", "lang": "hin", "category": "matra"},
                {"token": "क्ष", "lang": "hin", "category": "conjunct"},
                {"token": "प्रस्थान", "lang": "hin", "category": "conjunct"},
                {"token": "कार्य", "lang": "hin", "category": "reph"},
                {"token": "कि", "lang": "hin", "category": "matra"},
                {"token": "की", "lang": "hin", "category": "matra"},
                {"token": "श्री", "lang": "hin", "category": "conjunct"},
                {"token": "Annual", "lang": "eng", "category": "english"},
            ],
        ),
        (
            "malayalam",
            "mal",
            "കേരളം വിദ്യാലയം അവൻ അവർ പാൽ അവൾ കൺ ൻ ർ ൽ ൾ ൺ ക്ഷണം സ്ത്രീ പ്രസ്താവന Summary",
            [
                {"token": "കേരളം", "lang": "mal", "category": "matra"},
                {"token": "വിദ്യാലയം", "lang": "mal", "category": "conjunct"},
                {"token": "അവൻ", "lang": "mal", "category": "chillu"},
                {"token": "അവർ", "lang": "mal", "category": "chillu"},
                {"token": "പാൽ", "lang": "mal", "category": "chillu"},
                {"token": "അവൾ", "lang": "mal", "category": "chillu"},
                {"token": "കൺ", "lang": "mal", "category": "chillu"},
                {"token": "ൻ", "lang": "mal", "category": "chillu"},
                {"token": "ർ", "lang": "mal", "category": "chillu"},
                {"token": "ൽ", "lang": "mal", "category": "chillu"},
                {"token": "ൾ", "lang": "mal", "category": "chillu"},
                {"token": "ൺ", "lang": "mal", "category": "chillu"},
                {"token": "ക്ഷണം", "lang": "mal", "category": "conjunct"},
                {"token": "സ്ത്രീ", "lang": "mal", "category": "conjunct"},
                {"token": "പ്രസ്താവന", "lang": "mal", "category": "conjunct"},
                {"token": "Summary", "lang": "eng", "category": "english"},
            ],
        ),
        (
            "tamil",
            "tam",
            "தமிழ் பல்கலைக்கழகம் சென்னை கொ கோ கௌ கொடை கோவில் கௌரவம் ஸ்ரீ ஸ்ரீரங்கம் விளக்கம் 2026",
            [
                {"token": "தமிழ்", "lang": "tam", "category": "word"},
                {"token": "பல்கலைக்கழகம்", "lang": "tam", "category": "word"},
                {"token": "சென்னை", "lang": "tam", "category": "matra"},
                {"token": "ஸ்ரீ", "lang": "tam", "category": "ligature"},
                {"token": "ஸ்ரீரங்கம்", "lang": "tam", "category": "ligature"},
                {"token": "கொ", "lang": "tam", "category": "split_vowel"},
                {"token": "கோ", "lang": "tam", "category": "split_vowel"},
                {"token": "கௌ", "lang": "tam", "category": "split_vowel"},
                {"token": "கொடை", "lang": "tam", "category": "split_vowel"},
                {"token": "கோவில்", "lang": "tam", "category": "split_vowel"},
                {"token": "கௌரவம்", "lang": "tam", "category": "split_vowel"},
                {"token": "விளக்கம்", "lang": "tam", "category": "word"},
                {"token": "2026", "lang": "eng", "category": "english"},
            ],
        ),
        (
            "telugu",
            "tel",
            "తెలుగు విద్యార్థులు కి కీ కు కూ కె కే కొ కో కృష్ణ స్త్రీ ప్రస్థానం సమాచారం Report",
            [
                {"token": "తెలుగు", "lang": "tel", "category": "gunintalu"},
                {"token": "విద్యార్థులు", "lang": "tel", "category": "conjunct"},
                {"token": "కి", "lang": "tel", "category": "gunintalu"},
                {"token": "కీ", "lang": "tel", "category": "gunintalu"},
                {"token": "కు", "lang": "tel", "category": "gunintalu"},
                {"token": "కూ", "lang": "tel", "category": "gunintalu"},
                {"token": "కె", "lang": "tel", "category": "gunintalu"},
                {"token": "కే", "lang": "tel", "category": "gunintalu"},
                {"token": "కొ", "lang": "tel", "category": "gunintalu"},
                {"token": "కో", "lang": "tel", "category": "gunintalu"},
                {"token": "కృష్ణ", "lang": "tel", "category": "conjunct"},
                {"token": "స్త్రీ", "lang": "tel", "category": "conjunct"},
                {"token": "ప్రస్థానం", "lang": "tel", "category": "conjunct"},
                {"token": "సమాచారం", "lang": "tel", "category": "word"},
                {"token": "Report", "lang": "eng", "category": "english"},
            ],
        ),
        (
            "urdu",
            "urd",
            "اردو زبان اور ثقافت کا تعارف جدید نظام سال 2026 PDF رپورٹ",
            [
                {"token": "اردو", "lang": "urd", "category": "rtl"},
                {"token": "زبان", "lang": "urd", "category": "rtl"},
                {"token": "ثقافت", "lang": "urd", "category": "rtl"},
                {"token": "تعارف", "lang": "urd", "category": "rtl"},
                {"token": "جدید", "lang": "urd", "category": "rtl"},
                {"token": "نظام", "lang": "urd", "category": "rtl"},
                {"token": "رپورٹ", "lang": "urd", "category": "rtl"},
                {"token": "2026", "lang": "eng", "category": "english"},
                {"token": "PDF", "lang": "eng", "category": "english"},
            ],
        ),
    ]
    for cname, lc, ctext, ctoks in aligned_controls:
        asrc = work_dir / f"aligned_{cname}.pdf"
        aout = work_dir / f"aligned_{cname}_out.pdf"
        _create_base_page_source(
            asrc,
            header_text=f"ALIGNED CONTROL — {cname.upper()}",
            footer_text="Synthetic Aligned Control (Phase 4E)",
            page_num_text="Page 1 of 1",
            placeholder_blocks=[((45, 70, 550, 260), "placeholder")],
        )
        arep = export_hardened_multipage_overlay(
            asrc,
            {1: [{"bbox": (45, 70, 550, 260), "lang_code": lc, "font_size": 11.0, "translated_text": ctext}]},
            aout,
            default_lang=lc,
        )
        aext = extract_page_all_engines(aout, 0)
        results["experiment_b_unicode_aligned"][cname] = {
            "pages_aligned": arep.unicode_report.pages_aligned,
            "pages_failed_closed": arep.unicode_report.pages_failed_closed,
            "actualtext_spans": arep.unicode_report.total_actualtext_spans,
            "engines": {
                eng: analyze_engine_extraction(engine=eng, extracted_raw=aext[eng], expected_tokens=ctoks)
                for eng in ("pdfium", "pymupdf", "pypdf")
            },
        }

    # ---------------------------------------------------------------------
    # Experiment E: Controlled 10-page, 100-page, and 300-page Scale Benchmarks
    # (Isolated child process per run for unpolluted Peak RSS measurement!)
    # ---------------------------------------------------------------------
    if run_scale_benchmarks:
        bench_results: Dict[str, Any] = {}
        for page_n in (10, 100, 300):
            bench_results[f"{page_n}_pages"] = {}
            for mode in ("phase4d_hardened_with_rupee", "phase4d_hardened_aligned", "phase4b2_baseline"):
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--bench-worker",
                    "--pages",
                    str(page_n),
                    "--mode",
                    mode,
                ]
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    check=True,
                    cwd=str(PROJECT_ROOT),
                )
                bench_results[f"{page_n}_pages"][mode] = json.loads(proc.stdout.strip())
        results["experiment_e_performance"] = bench_results

    # ---------------------------------------------------------------------
    # Experiment F: Installed Desktop Viewers & Headless Environment Check
    # ---------------------------------------------------------------------
    viewers = {
        "macOS Preview": Path("/System/Applications/Preview.app").exists(),
        "Google Chrome": Path("/Applications/Google Chrome.app").exists(),
        "Microsoft Edge": Path("/Applications/Microsoft Edge.app").exists(),
        "Adobe Acrobat Reader": (
            Path("/Applications/Adobe Acrobat Reader.app").exists()
            or Path("/Applications/Adobe Acrobat Reader DC.app").exists()
        ),
    }
    results["experiment_f_viewers"] = {
        "installed_applications": viewers,
        "interactive_gui_available": False,
        "interactive_gui_tested": False,
        "note": (
            "Agent execution environment is headless / non-interactive GUI. "
            "Desktop viewer copy-paste in macOS Preview and Google Chrome was NOT interactively tested; "
            "only the embedded C++ PDFium engine (via PySide6.QtPdf), PyMuPDF, and pypdf were tested."
        ),
    }

    return results


# =========================================================================
# Isolated Benchmark Subprocess Worker (Experiment E)
# =========================================================================

_SCALE_SAMPLES_RUPEE = [
    ("hin", "भारत के विद्यालय और कृषि प्रशासन में क्ष प्रस्थान कार्य कि की तथा ₹12,500 का विवरण।"),
    ("mal", "കേരളം വിദ്യാലയം ക്ഷണം സ്ത്രീ അവൻ അവർ പാൽ അവൾ കൺ ₹18,400 പദ്ധതി."),
    ("tam", "தமிழ் சென்னை கொடை கோவில் கௌரவம் ஸ்ரீ ஸ்ரீரங்கம் ₹22,000 அறிக்கை."),
    ("tel", "తెలుగు విద్యార్థులు కి కీ కృష్ణ స్త్రీ ప్రస్థానం ₹31,000 సమాచారం."),
    ("urd", "اردو زبان اور ثقافت کا تعارف جدید نظام ₹15,000 رپورٹ 2026"),
]

_SCALE_SAMPLES_ALIGNED = [
    ("hin", "भारत के विद्यालय और कृषि प्रशासन में क्ष प्रस्थान कार्य कि की तथा INR 12,500 का विवरण।"),
    ("mal", "കേരളം വിദ്യാലയം ക്ഷണം സ്ത്രീ അവൻ അവർ പാൽ അവൾ കൺ INR 18,400 പദ്ധതി."),
    ("tam", "தமிழ் சென்னை கொடை கோவில் கௌரவம் ஸ்ரீ ஸ்ரீரங்கம் INR 22,000 அறிக்கை."),
    ("tel", "తెలుగు విద్యార్థులు కి కీ కృష్ణ స్త్రీ ప్రస్థానం INR 31,000 సమాచారం."),
    ("urd", "اردو زبان اور ثقافت کا تعارف جدید نظام INR 15,000 رپورٹ 2026"),
]


def _run_bench_worker(pages: int, mode: str) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"phase4e_bench_{mode}_{pages}_") as td:
        td_path = Path(td)
        src_pdf = td_path / f"src_{pages}p.pdf"
        out_pdf = td_path / f"out_{mode}_{pages}p.pdf"

        samples = _SCALE_SAMPLES_RUPEE if mode == "phase4d_hardened_with_rupee" else _SCALE_SAMPLES_ALIGNED

        # Generate identical synthetic N-page source PDF
        t_gen0 = time.perf_counter()
        sdoc = pymupdf.open()
        pages_spec_4d: Dict[int, List[Dict[str, Any]]] = {}
        pages_spec_4b2: Dict[int, List[TranslatableRegion]] = {}

        for i in range(pages):
            p_num = i + 1
            pg = sdoc.new_page(width=595, height=842)
            pg.insert_text((45, 34), f"BENCHMARK HEADER — PAGE {p_num}/{pages}", fontsize=9)
            pg.draw_line((45, 42), (550, 42), color=(0.7, 0.7, 0.75), width=0.6)
            pg.insert_textbox(pymupdf.Rect(45, 70, 545, 220), f"Paragraph 1 source text page {p_num}.", fontsize=11)
            pg.insert_textbox(pymupdf.Rect(45, 240, 545, 390), f"Paragraph 2 source text page {p_num}.", fontsize=11)
            pg.insert_text((45, 812), f"Synthetic Footer Page {p_num}", fontsize=9)

            lc, sample = samples[i % len(samples)]
            txt1 = f"{sample} (Page {p_num} — Section A)"
            txt2 = f"{sample} (Page {p_num} — Section B)"
            pages_spec_4d[p_num] = [
                {"bbox": (45, 70, 545, 220), "lang_code": lc, "font_size": 11.0, "translated_text": txt1},
                {"bbox": (45, 240, 545, 390), "lang_code": lc, "font_size": 11.0, "translated_text": txt2},
            ]
            pages_spec_4b2[p_num] = [
                TranslatableRegion(region_id=f"p{p_num}_r1", bbox=(45, 70, 545, 220), translated_text=txt1, lang_code=lc, font_size=11.0),
                TranslatableRegion(region_id=f"p{p_num}_r2", bbox=(45, 240, 545, 390), translated_text=txt2, lang_code=lc, font_size=11.0),
            ]
        sdoc.save(str(src_pdf))
        sdoc.close()
        gen_sec = round(time.perf_counter() - t_gen0, 4)

        if mode in ("phase4d_hardened_with_rupee", "phase4d_hardened_aligned"):
            rep = export_hardened_multipage_overlay(
                src_pdf,
                pages_spec_4d,
                out_pdf,
                default_lang="hin",
                enable_unicode_hardening=True,
            )
            ru = resource.getrusage(resource.RUSAGE_SELF)
            peak_rss_mb = round(ru.ru_maxrss / (1024 * 1024), 2) if sys.platform == "darwin" else round(ru.ru_maxrss / 1024, 2)
            return {
                "mode": mode,
                "pages": rep.page_count,
                "source_gen_seconds": gen_sec,
                "render_seconds": rep.render_seconds,
                "unicode_postprocess_seconds": rep.unicode_postprocess_seconds,
                "merge_save_seconds": rep.merge_save_seconds,
                "total_export_seconds": rep.total_seconds,
                "output_bytes": rep.output_bytes,
                "output_kb": round(rep.output_bytes / 1024.0, 2),
                "peak_rss_mb": peak_rss_mb,
                "unique_font_xrefs": rep.unique_font_xrefs,
                "total_page_font_refs": rep.total_page_font_refs,
                "font_reused": rep.font_reused,
                "actualtext_spans": rep.unicode_report.total_actualtext_spans,
                "pages_aligned": rep.unicode_report.pages_aligned,
                "failed_page_count": rep.unicode_report.pages_failed_closed,
                "cmap_syntax_valid": rep.unicode_report.cmap_syntax_valid,
                "temp_dir_cleaned": rep.temp_dir_cleaned,
            }
        elif mode == "phase4b2_baseline":
            exporter = ExperimentalMultilingualPDFExporter(src_pdf, target_lang="hin")
            rep = exporter.export_document(pages_spec_4b2, out_pdf)
            ru = resource.getrusage(resource.RUSAGE_SELF)
            peak_rss_mb = round(ru.ru_maxrss / (1024 * 1024), 2) if sys.platform == "darwin" else round(ru.ru_maxrss / 1024, 2)
            return {
                "mode": mode,
                "pages": rep.page_count,
                "source_gen_seconds": gen_sec,
                "render_seconds": None,
                "unicode_postprocess_seconds": 0.0,
                "merge_save_seconds": None,
                "total_export_seconds": rep.elapsed_seconds,
                "output_bytes": rep.output_bytes,
                "output_kb": round(rep.output_bytes / 1024.0, 2),
                "peak_rss_mb": peak_rss_mb,
                "unique_font_xrefs": rep.unique_font_xrefs,
                "total_page_font_refs": rep.total_page_font_refs,
                "font_reused": rep.font_reused,
                "actualtext_spans": 0,
                "pages_aligned": 0,
                "failed_page_count": 0,
                "overflow_regions": rep.total_overflow_regions,
                "temp_dir_cleaned": rep.temp_dir_cleaned,
            }
        raise ValueError(f"Unknown mode: {mode}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4E Isolated Validation Runner")
    parser.add_argument("--bench-worker", action="store_true")
    parser.add_argument("--pages", type=int, default=10)
    parser.add_argument("--mode", type=str, default="phase4d_hardened")
    parser.add_argument("--preview-dir", type=str, default="")
    parser.add_argument("--json-out", type=str, default="")
    parser.add_argument("--skip-scale", action="store_true")
    args = parser.parse_args()

    if args.bench_worker:
        res = _run_bench_worker(args.pages, args.mode)
        print(json.dumps(res, ensure_ascii=False))
        return

    with tempfile.TemporaryDirectory(prefix="phase4e_corpus_") as td:
        pdir = Path(args.preview_dir) if args.preview_dir else None
        report = build_and_run_all_experiments(
            Path(td),
            preview_dir=pdir,
            run_scale_benchmarks=not args.skip_scale,
        )
        out_json = json.dumps(report, indent=2, ensure_ascii=False)
        if args.json_out:
            Path(args.json_out).write_text(out_json, encoding="utf-8")
        print(out_json)


if __name__ == "__main__":
    main()
