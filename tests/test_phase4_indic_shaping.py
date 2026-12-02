"""
tests/test_phase4_indic_shaping.py
----------------------------------
Phase 4B.1 Synthetic Multilingual HarfBuzz Shaping Verification Suite.

100% synthetic, 100% offline, zero customer PDFs, zero network calls,
and zero modification to existing production PDF export paths.

Verifies:
1. MuPDF / PyMuPDF runtime capabilities and built-in Noto font discovery.
2. Safe NFC normalization, ZWJ/ZWNJ preservation, and HTML/XML escaping.
3. Visual & glyph-level HarfBuzz shaping for Hindi, Malayalam (incl. chillus),
   Tamil (incl. split vowel signs & ஸ்ரீ), Telugu (incl. gunintalu & ottulu),
   English/mixed-script runs, numerals/punctuation/URLs, and Urdu RTL.
4. Separate text extraction / ToUnicode limitation audit (never conflated with
   visual shaping success).
5. 10-page and 100-page synthetic performance & font-resource reuse benchmarks.
"""

from __future__ import annotations

import sys
import tracemalloc
from pathlib import Path
from typing import Dict, List

import pymupdf
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from exporters.indic_pdf_shaping import (
    ZWNJ,
    ZWJ,
    escape_html_text,
    get_runtime_capabilities,
    get_script_font_config,
    inspect_rendered_page,
    normalize_indic_text,
    render_shaped_box,
    render_shaped_document,
)


def _render_single_word(tmp_path: Path, name: str, word: str, lang: str) -> Dict:
    out_pdf = tmp_path / f"{name}.pdf"
    telemetry = render_shaped_document(
        [{"text": word, "lang": lang, "font_size": 16.0}],
        out_pdf,
        default_lang=lang,
        page_width=320.0,
        page_height=96.0,
        margin=12.0,
        use_story_writer=True,
    )
    assert telemetry.page_count == 1
    assert telemetry.overflow_boxes == 0
    info = inspect_rendered_page(out_pdf, page_index=0, dpi=144)
    assert info["is_non_blank"] is True, f"Blank raster for {lang} word {word!r}"
    assert info["dark_pixels"] > 40, f"Too few dark pixels ({info['dark_pixels']}) for {word!r}"
    assert info["has_tofu_chars"] is False, f"Tofu glyph detected for {word!r}"
    return info


# =========================================================================
# 1. Runtime Capabilities, Normalization & HTML Escaping
# =========================================================================

def test_01_mupdf_runtime_capabilities_and_normalization():
    caps = get_runtime_capabilities()
    assert caps["has_story"] is True
    assert caps["has_document_writer"] is True
    assert caps["has_insert_htmlbox"] is True

    # NFC normalization canonically normalizes Indic sequences while preserving ZWJ & ZWNJ:
    # - Tamil split vowel sequence U+0BC6 + U+0BBE composes to NFC U+0BCA (ொ)
    # - Malayalam split vowel sequence U+0D46 + U+0D3E composes to NFC U+0D4A (ൊ)
    # - Devanagari composition-excluded precomposed QA (U+0958) normalizes to canonical KA + NUKTA
    assert normalize_indic_text("\u0bc6\u0bbe") == "\u0bca"
    assert normalize_indic_text("\u0d46\u0d3e") == "\u0d4a"
    assert normalize_indic_text("\u0958") == "\u0915\u093c"

    mal_with_zwj = f"ന\u0d4d{ZWJ} & <tag> \"quoted\" 's' \u200b\ufeff"
    norm = normalize_indic_text(mal_with_zwj)
    assert ZWJ in norm
    assert "\u200b" not in norm
    assert "\ufeff" not in norm

    dev_with_zwnj = f"क्{ZWNJ}ष"
    assert ZWNJ in normalize_indic_text(dev_with_zwnj)

    escaped = escape_html_text("A & B < C > \"D\" 'E'\nLine 2")
    assert "&amp;" in escaped
    assert "&lt;" in escaped
    assert "&gt;" in escaped
    assert "&quot;" in escaped
    assert "&#x27;" in escaped
    assert "<br/>" in escaped

    # Verified script font mappings
    assert get_script_font_config("hi").expected_mupdf_font == "Noto Serif Devanagari Regular"
    assert get_script_font_config("ml").expected_mupdf_font == "Noto Serif Malayalam Regular"
    assert get_script_font_config("ta").expected_mupdf_font == "Noto Serif Tamil Regular"
    assert get_script_font_config("te").expected_mupdf_font == "Noto Serif Telugu Regular"
    assert get_script_font_config("en").expected_mupdf_font == "Nimbus Sans Regular"
    assert get_script_font_config("ur").expected_mupdf_font == "Noto Nastaliq Urdu Regular"
    assert get_script_font_config("ur").direction == "rtl"


# =========================================================================
# 2. Hindi / Devanagari Shaping Verification
# =========================================================================

def test_02_hindi_devanagari_shaping(tmp_path):
    # कि: pre-base short-i matra MUST be visually placed LEFT of base consonant क
    ki = _render_single_word(tmp_path, "hi_ki", "कि", "hin")
    assert "Noto Serif Devanagari Regular" in ki["fonts"]
    ka_glyph = next(g for g in ki["glyphs"] if g["char"] == "क")
    matra_glyph = next(g for g in ki["glyphs"] if g["char"] != "क")
    assert matra_glyph["x"] < ka_glyph["x"], f"Pre-base matra not reordered left of क: {ki['glyphs']}"

    # कृषि: short-i matra MUST appear LEFT of ष (x_matra < x_ssa)
    krishi = _render_single_word(tmp_path, "hi_krishi", "कृषि", "hin")
    ssa_glyph = next(g for g in krishi["glyphs"] if g["char"] == "ष")
    # Matra glyph appears at x < ssa_glyph["x"]
    assert any(g["x"] < ssa_glyph["x"] and g["char"] not in ("क", "ष") for g in krishi["glyphs"])

    # क्ष (3 codepoints: क + ् + ष) MUST collapse into 1 conjunct ligature glyph
    ksha = _render_single_word(tmp_path, "hi_ksha", "क्ष", "hin")
    assert ksha["glyph_count"] == 1, f"Expected single conjunct glyph for क्ष, got {ksha['glyphs']}"

    # प्रस्थान (8 codepoints) MUST shape conjuncts (प्र + स्त) -> strictly fewer than 8 glyphs
    prasthan = _render_single_word(tmp_path, "hi_prasthan", "प्रस्थान", "hin")
    assert prasthan["glyph_count"] < len("प्रस्थान"), f"No conjunct shaping for प्रस्थान: {prasthan['glyphs']}"

    # कार्य (5 codepoints): reph shaped -> strictly fewer than 5 glyphs
    karya = _render_single_word(tmp_path, "hi_karya", "कार्य", "hin")
    assert karya["glyph_count"] < len("कार्य"), f"No reph shaping for कार्य: {karya['glyphs']}"

    # विद्यालय (8 codepoints): pre-base ि left of व + द्य conjunct shaping
    vidyalaya = _render_single_word(tmp_path, "hi_vidyalaya", "विद्यालय", "hin")
    va_glyph = next(g for g in vidyalaya["glyphs"] if g["char"] == "व")
    assert any(g["x"] < va_glyph["x"] for g in vidyalaya["glyphs"])
    assert vidyalaya["glyph_count"] < len("विद्यालय")


# =========================================================================
# 3. Malayalam Shaping & Atomic Chillu Verification
# =========================================================================

def test_03_malayalam_shaping_and_chillus(tmp_path):
    # കേരളം: pre-base vowel sign േ MUST appear LEFT of ക
    keralam = _render_single_word(tmp_path, "ml_keralam", "കേരളം", "mal")
    assert "Noto Serif Malayalam Regular" in keralam["fonts"]
    ka_g = next(g for g in keralam["glyphs"] if g["char"] == "ക")
    ee_g = next(g for g in keralam["glyphs"] if g["char"] == "േ")
    assert ee_g["x"] < ka_g["x"], f"Malayalam േ not placed left of ക: {keralam['glyphs']}"

    # സ്ത്രീ (6 codepoints): conjunct/ra-sign shaping -> fewer than 6 glyphs
    sthree = _render_single_word(tmp_path, "ml_sthree", "സ്ത്രീ", "mal")
    assert sthree["glyph_count"] < len("സ്ത്രീ"), f"Malayalam സ്ത്രീ unshaped: {sthree['glyphs']}"

    # ക്ഷണം (5 codepoints): ക്ഷ (3 codepoints) collapses into 1 conjunct glyph -> 3 glyphs total
    kshanam = _render_single_word(tmp_path, "ml_kshanam", "ക്ഷണം", "mal")
    assert kshanam["glyph_count"] == 3, f"Expected 3 shaped glyphs for ക്ഷണം, got {kshanam['glyphs']}"

    # All 5 atomic Malayalam chillu letters MUST render cleanly in Noto Serif Malayalam (zero tofu)
    chillus = ["ൻ", "ർ", "ൽ", "ൾ", "ൺ"]
    for idx, ch in enumerate(chillus):
        c_info = _render_single_word(tmp_path, f"ml_chillu_{idx}", ch, "mal")
        assert "Noto Serif Malayalam Regular" in c_info["fonts"]
        assert c_info["glyph_count"] == 1
        assert c_info["dark_pixels"] > 100

    # Combined chillu line
    all_chillus = _render_single_word(tmp_path, "ml_chillus_all", "ൻ ർ ൽ ൾ ൺ", "mal")
    assert "Noto Serif Malayalam Regular" in all_chillus["fonts"]


# =========================================================================
# 4. Tamil Split-Vowel & Ligature Shaping Verification
# =========================================================================

def test_04_tamil_shaping_split_vowels_and_sri(tmp_path):
    # தமிழ்: clean non-blank shaping with Noto Serif Tamil
    tamil = _render_single_word(tmp_path, "ta_tamil", "தமிழ்", "tam")
    assert "Noto Serif Tamil Regular" in tamil["fonts"]

    # Split two-part vowels: கொ (ெ + க + ா), கோ (ே + க + ா), கௌ (ெ + க + ௗ)
    for tag, word, left_ch, right_ch in [
        ("ko", "கொ", "ெ", "ா"),
        ("koo", "கோ", "ே", "ா"),
        ("kau", "கௌ", "ெ", "ௗ"),
    ]:
        info = _render_single_word(tmp_path, f"ta_{tag}", word, "tam")
        assert "Noto Serif Tamil Regular" in info["fonts"]
        assert info["glyph_count"] == 3, f"Tamil split vowel {word!r} did not decompose into 3 glyphs: {info['glyphs']}"
        g_left = next(g for g in info["glyphs"] if g["char"] == left_ch)
        g_base = next(g for g in info["glyphs"] if g["char"] == "க")
        g_right = next(g for g in info["glyphs"] if g["char"] == right_ch)
        assert g_left["x"] < g_base["x"] < g_right["x"], (
            f"Tamil split vowel ordering failed for {word!r}: {info['glyphs']}"
        )

    # ஸ்ரீ (4 codepoints: ஸ + ் + ர + ீ) MUST collapse into 1 single ஸ்ரீ ligature glyph
    sri = _render_single_word(tmp_path, "ta_sri", "ஸ்ரீ", "tam")
    assert sri["glyph_count"] == 1, f"Tamil ஸ்ரீ did not form single ligature: {sri['glyphs']}"


# =========================================================================
# 5. Telugu Gunintalu & Ottulu Shaping Verification
# =========================================================================

def test_05_telugu_shaping_gunintalu_and_ottulu(tmp_path):
    # తెలుగు (6 codepoints): తె forms gunintam ligature -> 5 shaped glyphs
    telugu = _render_single_word(tmp_path, "te_telugu", "తెలుగు", "tel")
    assert "Noto Serif Telugu Regular" in telugu["fonts"]
    assert telugu["glyph_count"] < len("తెలుగు"), f"Telugu తెలుగు unshaped: {telugu['glyphs']}"

    # కృష్ణ (5 codepoints): ష్ణ ottu conjunct -> fewer than 5 glyphs
    krishna = _render_single_word(tmp_path, "te_krishna", "కృష్ణ", "tel")
    assert krishna["glyph_count"] < len("కృష్ణ"), f"Telugu కృష్ణ unshaped: {krishna['glyphs']}"

    # స్త్రీ (6 codepoints): collapses into 2 shaped glyphs
    sthree = _render_single_word(tmp_path, "te_sthree", "స్త్రీ", "tel")
    assert sthree["glyph_count"] <= 2, f"Telugu స్త్రీ unshaped: {sthree['glyphs']}"

    # ప్రస్థానం (9 codepoints): conjuncts ప్ర + స్థా shape -> strictly fewer than 9 glyphs
    prasthanam = _render_single_word(tmp_path, "te_prasthanam", "ప్రస్థానం", "tel")
    assert prasthanam["glyph_count"] < len("ప్రస్థానం"), f"Telugu ప్రస్థానం unshaped: {prasthanam['glyphs']}"

    # కి and కీ (each 2 codepoints): MUST each form a single gunintam ligature glyph
    ki = _render_single_word(tmp_path, "te_ki", "కి", "tel")
    kii = _render_single_word(tmp_path, "te_kii", "కీ", "tel")
    assert ki["glyph_count"] == 1, f"Telugu కి did not form ligature: {ki['glyphs']}"
    assert kii["glyph_count"] == 1, f"Telugu కీ did not form ligature: {kii['glyphs']}"


# =========================================================================
# 6. Mixed English + Indic Fallback, Symbols, URLs & Urdu RTL
# =========================================================================

def test_06_mixed_english_indic_fallback_symbols_and_urdu_rtl(tmp_path):
    mixed_cases = [
        ("hin", "hi", "Noto Serif Devanagari Regular",
         "Invoice #2026: प्रस्थान कार्य विद्यालय — ₹1,250.50 (18%) & https://example.com/hi?a=1&b=2"),
        ("mal", "ml", "Noto Serif Malayalam Regular",
         "Report 42: കേരളം സ്ത്രീ ക്ഷണം ൻ ർ ൽ ൾ ൺ — <ok> & https://example.com/ml"),
        ("tam", "ta", "Noto Serif Tamil Regular",
         "Section 3.1: தமிழ் கொ கோ கௌ ஸ்ரீ (100%) — https://example.com/ta"),
        ("tel", "te", "Noto Serif Telugu Regular",
         "Chapter 4: తెలుగు కృష్ణ స్త్రీ ప్రస్థానం కి కీ — https://example.com/te"),
    ]

    for lang, url_slug, expected_indic_font, text in mixed_cases:
        out_pdf = tmp_path / f"mixed_{lang}.pdf"
        telemetry = render_shaped_document(
            [{"text": text, "lang": lang, "font_size": 12.0}],
            out_pdf,
            default_lang=lang,
        )
        assert telemetry.page_count == 1
        assert telemetry.overflow_boxes == 0
        info = inspect_rendered_page(out_pdf, page_index=0)
        assert info["is_non_blank"] is True
        assert info["has_tofu_chars"] is False
        # Both Latin AND Indic fonts MUST be embedded on the same page
        assert "Nimbus Sans Regular" in info["fonts"]
        assert expected_indic_font in info["fonts"]
        # URL & ASCII numerals remain cleanly extractable
        assert f"https://example.com/{url_slug}" in info["extracted_text"]

    # Also test single-box `render_shaped_box` (`page.insert_htmlbox`) path directly
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=400)
    bt = render_shaped_box(
        page,
        (40, 40, 555, 200),
        "English + हिन्दी (क्ष प्रस्थान) + മലയാളം (കേരളം ൻ) + தமிழ் (கொ ஸ்ரீ) + తెలుగు (కి కృష్ణ)",
        lang_code="hin",
        font_size=12.0,
    )
    assert bt.overflow is False
    assert bt.rendered_glyph_count > 30
    assert "Nimbus Sans Regular" in bt.fonts_embedded
    assert "Noto Serif Devanagari Regular" in bt.fonts_embedded
    assert "Noto Serif Malayalam Regular" in bt.fonts_embedded
    assert "Noto Serif Tamil Regular" in bt.fonts_embedded
    assert "Noto Serif Telugu Regular" in bt.fonts_embedded
    doc.close()

    # Urdu RTL check: with lang="urd" dir="rtl", MuPDF selects authentic Noto Nastaliq Urdu
    # and glyphs progress right-to-left (x decreases across sequence)
    urd_pdf = tmp_path / "urdu_rtl.pdf"
    render_shaped_document(
        [{"text": "اردو زبان", "lang": "urd", "font_size": 16.0}],
        urd_pdf,
        default_lang="urd",
        page_width=320.0,
        page_height=96.0,
        margin=12.0,
    )
    urd_info = inspect_rendered_page(urd_pdf, page_index=0)
    assert urd_info["is_non_blank"] is True
    assert "Noto Nastaliq Urdu Regular" in urd_info["fonts"]
    urdu_glyphs = [g for g in urd_info["glyphs"] if "NotoNastaliqUrdu" in g["font"]]
    assert len(urdu_glyphs) >= 4
    assert urdu_glyphs[0]["x"] > urdu_glyphs[-1]["x"], (
        f"Urdu RTL ordering not observed: {urdu_glyphs}"
    )


# =========================================================================
# 7. Separate Text Extraction & Accessibility Limitation Audit (Task 5)
# =========================================================================

def test_07_text_extraction_and_tounicode_limitation_audit(tmp_path):
    """
    Explicitly separates visual shaping verification from PDF text-extraction fidelity.
    Documents what extracts faithfully vs. MuPDF Story's known GSUB ToUnicode limitation.
    """
    out_pdf = tmp_path / "extraction_audit.pdf"
    render_shaped_document(
        [{
            "text": (
                "English URL https://example.org/test?id=42\n"
                "Malayalam chillus: ൻ ർ ൽ ൾ ൺ\n"
                "Shaped ligatures: क्ष ஸ்ரீ కి"
            ),
            "lang": "hin",
            "font_size": 13.0,
        }],
        out_pdf,
        default_lang="hin",
    )

    info = inspect_rendered_page(out_pdf, page_index=0)
    extracted = info["extracted_text"]

    # 1. Unligated ASCII, URLs, numerals, and Malayalam atomic chillus extract faithfully
    assert "https://example.org/test?id=42" in extracted
    for ch in ("ൻ", "ർ", "ൽ", "ൾ", "ൺ"):
        assert ch in extracted

    # 2. Verify absence of /ActualText in MuPDF Story output and confirm GSUB ligatures
    #    do NOT round-trip as original Unicode sequences via naive page.get_text().
    doc = pymupdf.open(str(out_pdf))
    stream_text = b"".join(
        doc.xref_stream(xref) for xref in doc[0].get_contents()
    ).decode("latin1", errors="replace")
    doc.close()

    assert "ActualText" not in stream_text
    assert "क्ष" not in extracted
    assert "ஸ்ரீ" not in extracted
    assert "కి" not in extracted


# =========================================================================
# 8. Performance & Font Reuse Benchmark: 10-Page & 100-Page Docs (Task 6)
# =========================================================================

def test_08_performance_benchmark_10_and_100_pages_font_reuse(tmp_path):
    sample_body = (
        "Synthetic Page {n}: English mixed with Indic scripts.\n\n"
        "Hindi: कि कृषि क्ष प्रस्थान कार्य विद्यालय।\n\n"
        "Malayalam: കേരളം സ്ത്രീ ക്ഷണം ൻ ർ ൽ ൾ ൺ.\n\n"
        "Tamil: தமிழ் கொ கோ கௌ ஸ்ரீ.\n\n"
        "Telugu: తెలుగు కృష్ణ స్త్రీ ప్రస్థానం కి కీ."
    )

    # 10-page benchmark
    pdf_10 = tmp_path / "bench_10p.pdf"
    pages_10 = [sample_body.format(n=i) for i in range(1, 11)]
    t10 = render_shaped_document(pages_10, pdf_10, default_lang="hin", use_story_writer=True)
    assert t10.page_count == 10
    assert t10.overflow_boxes == 0
    assert t10.font_reused is True
    assert t10.unique_font_xrefs <= 8
    assert t10.total_page_font_refs >= 50  # 5 fonts * 10 pages all sharing the same xrefs

    # 100-page text-only benchmark with tracemalloc peak measurement
    pdf_100 = tmp_path / "bench_100p.pdf"
    pages_100 = [sample_body.format(n=i) for i in range(1, 101)]
    tracemalloc.start()
    try:
        t100 = render_shaped_document(pages_100, pdf_100, default_lang="hin", use_story_writer=True)
        _cur_mem, peak_mem = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert t100.page_count == 100
    assert t100.overflow_boxes == 0
    assert t100.font_reused is True
    # Font xrefs stay constant (same 5 shared embedded font objects across 100 pages!)
    assert t100.unique_font_xrefs == t10.unique_font_xrefs
    assert t100.total_page_font_refs == t10.total_page_font_refs * 10
    assert t100.elapsed_seconds < 10.0
    assert peak_mem > 0

    # Verify first, middle, and last pages are non-blank
    for pidx in (0, 49, 99):
        pinfo = inspect_rendered_page(pdf_100, page_index=pidx, dpi=72)
        assert pinfo["is_non_blank"] is True
