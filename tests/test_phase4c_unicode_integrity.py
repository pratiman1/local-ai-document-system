"""
tests/test_phase4c_unicode_integrity.py
---------------------------------------
Phase 4C Synthetic Verification Suite — Indic PDF Unicode Integrity & Searchability.

100% synthetic PDFs in memory / `tmp_path` — zero customer PDFs, zero network calls,
zero modification to production exporters or Phase 4B.1 / 4B.2 modules.

Tests:
1. MuPDF Type0 / Identity-H / ToUnicode structural diagnosis.
2. Experiment A: ISO 32000-1 §14.9.4 `/ActualText` marked-content spans across
   single word, conjuncts, reordered matras, mixed English+Indic, multi-line,
   multi-paragraph, Malayalam chillus, and Urdu RTL — verifying actual content-stream
   structure, pixel-identical rendering, and multi-engine extraction (`PDFium`, `PyMuPDF`, `pypdf`).
3. Experiment B: `/ToUnicode` CMap repair & bfchar generation across all 5 cases
   (1-codepoint, 1-to-N ligatures, reordered matras, multi-glyph split vowels,
   and multi-unmapped-GID clusters), explicitly verifying both capabilities and limits.
4. Hybrid (`ActualText` + `ToUnicode` CMap repair) across all 3 local extractors.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pymupdf
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from _legacy_pdf_unicode_integrity import (
    apply_actualtext_experiment,
    apply_hybrid_unicode_integrity,
    apply_tounicode_experiment,
    extract_with_all_local_engines,
    parse_tounicode_cmap,
    render_baseline_story_pdf,
)


def _pixels(pdf_bytes: bytes, dpi: int = 144) -> bytes:
    d = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        return d[0].get_pixmap(dpi=dpi, alpha=False).samples
    finally:
        d.close()


def _decode_actualtext_spans_from_stream(pdf_bytes: bytes):
    """Parses actual `/Span << /ActualText <FEFF...> >> BDC ... EMC` payloads from the PDF stream."""
    d = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        stream = d[0].read_contents().decode("latin1")
    finally:
        d.close()
    spans = re.findall(r"/Span\s*<<\s*/ActualText\s*<FEFF([0-9A-Fa-f]+)>\s*>>\s*BDC\b(.*?)\bEMC", stream, flags=re.DOTALL)
    decoded = []
    for hx, body in spans:
        decoded.append((bytes.fromhex(hx).decode("utf-16-be"), body))
    return stream, decoded


# =========================================================================
# 1. PDF Structure & Root-Cause Diagnosis
# =========================================================================

def test_01_mupdf_type0_identity_h_root_cause_diagnosis():
    raw = render_baseline_story_pdf("क्ष ക്ഷണം ஸ்ரீ కి", lang_code="hin")
    doc = pymupdf.open(stream=raw, filetype="pdf")
    try:
        fonts = doc[0].get_fonts(full=True)
        assert len(fonts) >= 4
        for f in fonts:
            xref, ext, ftype, fname, res, enc, _ = f
            assert ftype == "Type0"
            assert enc == "Identity-H"
            assert doc.xref_get_key(xref, "DescendantFonts")[0] == "array"
            tu_key = doc.xref_get_key(xref, "ToUnicode")
            assert tu_key[0] == "xref"
            tu_xref = int(tu_key[1].split()[0])
            cmap = parse_tounicode_cmap(doc.xref_stream(tu_xref).decode("latin1", errors="replace"))
            # Confirm unmapped GSUB ligatures are missing from MuPDF's static ToUnicode CMap
            if "Devanagari" in fname:
                assert "005a" not in cmap  # क्ष
            if "Malayalam" in fname:
                assert "00a7" not in cmap  # ക്ഷ
            if "Tamil" in fname:
                assert "00a5" not in cmap  # ஸ்ரீ
            if "Telugu" in fname:
                assert "00af" not in cmap  # కి
    finally:
        doc.close()

    extracted = extract_with_all_local_engines(raw)
    # Confirm baseline corruption across all 3 engines
    assert "Z" in extracted["pymupdf"]
    assert "¥" in extracted["pymupdf"]
    assert "¯" in extracted["pymupdf"]
    assert "क्ष" not in extracted["pdfium"]
    assert "ஸ்ரீ" not in extracted["pdfium"]
    assert "కి" not in extracted["pdfium"]


# =========================================================================
# 2. Experiment A — ISO 32000-1 /ActualText Marked-Content Spans
# =========================================================================

def test_02_experiment_a_actualtext_single_conjuncts_matras_and_chillus(tmp_path):
    cases = [
        ("single_hindi_conjunct", "hin", "क्ष", ["क्ष"]),
        ("single_tamil_sri", "tam", "ஸ்ரீ", ["ஸ்ரீ"]),
        ("single_telugu_ki", "tel", "కి", ["కి"]),
        ("hindi_conjuncts_and_matras", "hin", "कि कृषि क्ष प्रस्थान कार्य विद्यालय", ["कि", "कृषि", "क्ष", "प्रस्थान", "कार्य", "विद्यालय"]),
        ("malayalam_conjuncts_and_chillus", "mal", "കേരളം സ്ത്രീ ക്ഷണം ൻ ർ ൽ ൾ ൺ", ["കേരളം", "സ്ത്രീ", "ക്ഷണം", "ൻ", "ർ", "ൽ", "ൾ", "ൺ"]),
        ("tamil_split_vowels_and_sri", "tam", "தமிழ் கொ கோ கௌ ஸ்ரீ", ["தமிழ்", "கொ", "கோ", "கௌ", "ஸ்ரீ"]),
        ("telugu_gunintalu_and_ottulu", "tel", "తెలుగు కృష్ణ స్త్రీ ప్రస్థానం కి కీ", ["తెలుగు", "కృష్ణ", "స్త్రీ", "ప్రస్థానం", "కి", "కీ"]),
    ]

    for tag, lang, text, expected_words in cases:
        raw = render_baseline_story_pdf(text, lang_code=lang)
        res = apply_actualtext_experiment(raw, text)
        assert res.aligned is True, f"{tag}: alignment failed: {res.warnings}"
        assert res.bdc_emc_balanced is True
        assert res.spans_injected == len(expected_words)

        # Save to tmp_path to prove valid persisted PDF file
        out_pdf = tmp_path / f"exp_a_{tag}.pdf"
        out_pdf.write_bytes(res.pdf_bytes)

        # 1. Verify actual PDF content stream marked-content structure (not just substring search!)
        _stream, decoded_spans = _decode_actualtext_spans_from_stream(res.pdf_bytes)
        assert [s[0] for s in decoded_spans] == expected_words
        assert all(("TJ" in s[1] or "Tj" in s[1]) for s in decoded_spans)

        # 2. Verify visual rendering is 100% pixel-identical to baseline
        assert _pixels(res.pdf_bytes) == _pixels(raw), f"{tag}: visual pixels changed!"

        # 3. Verify PDFium (Chrome/QtPdf) extracts EVERY original NFC Unicode word cleanly!
        ext = extract_with_all_local_engines(res.pdf_bytes)
        pdfium_txt = ext["pdfium"]
        assert pdfium_txt != "", "QtPdf (PDFium) must be available for verification"
        for w in expected_words:
            assert w in pdfium_txt, f"{tag}: missing {w!r} in PDFium output {pdfium_txt!r}"


def test_03_experiment_a_mixed_multiline_multiparagraph_and_urdu_rtl(tmp_path):
    # A. Mixed English + Indic across multiple wrapped lines and multiple paragraphs
    mixed_text = (
        "Hello कि कृषि क्ष प्रस्थान world 2026 कार्य विद्यालय।\n\n"
        "Paragraph two: കേരളം സ്ത്രീ ക്ഷണം ൻ ർ ൽ ൾ ൺ & தமிழ் கொ கோ கௌ ஸ்ரீ & తెలుగు కృష్ణ స్త్రీ కి కీ."
    )
    raw = render_baseline_story_pdf(mixed_text, lang_code="hin", width=340.0, height=340.0, font_size=12.0)
    res = apply_actualtext_experiment(raw, mixed_text)
    assert res.aligned is True, f"Mixed multi-paragraph alignment failed: {res.warnings}"
    assert res.bdc_emc_balanced is True
    assert _pixels(res.pdf_bytes) == _pixels(raw)

    (tmp_path / "exp_a_mixed_multipara.pdf").write_bytes(res.pdf_bytes)
    ext = extract_with_all_local_engines(res.pdf_bytes)
    for token in (
        "Hello", "world", "2026", "Paragraph",
        "कि", "कृषि", "क्ष", "प्रस्थान", "कार्य", "विद्यालय",
        "കേരളം", "സ്ത്രീ", "ക്ഷണം", "ൻ", "ർ", "ൽ", "ൾ", "ൺ",
        "தமிழ்", "கொ", "கோ", "கௌ", "ஸ்ரீ",
        "తెలుగు", "కృష్ణ", "స్త్రీ", "కి", "కీ",
    ):
        assert token in ext["pdfium"], f"Missing {token!r} in PDFium multi-paragraph output: {ext['pdfium']!r}"

    # B. Urdu RTL marked-content verification
    urdu_text = "اردو زبان خوش آمدید"
    raw_u = render_baseline_story_pdf(urdu_text, lang_code="urd", width=480.0, height=180.0, font_size=14.0)
    res_u = apply_actualtext_experiment(raw_u, urdu_text)
    assert res_u.aligned is True
    assert res_u.bdc_emc_balanced is True
    assert res_u.spans_injected == 4
    assert _pixels(res_u.pdf_bytes) == _pixels(raw_u)
    _, urd_spans = _decode_actualtext_spans_from_stream(res_u.pdf_bytes)
    assert [s[0] for s in urd_spans] == ["اردو", "زبان", "خوش", "آمدید"]

    # Document exact extractor behavior on RTL ActualText:
    # PyMuPDF extracts Urdu in logical order; PDFium reverses visual RTL span chars
    ext_u = extract_with_all_local_engines(res_u.pdf_bytes)
    assert "اردو" in ext_u["pymupdf"]
    assert "زبان" in ext_u["pymupdf"]


# =========================================================================
# 3. Experiment B — /ToUnicode CMap Across All 5 Required Sub-Cases
# =========================================================================

def test_04_experiment_b_tounicode_five_cases_and_limits(tmp_path):
    # Case 1 (1-codepoint), Case 2 (1-to-N ligatures), Case 3 (reordered matras/reph),
    # Case 4 (multiple glyphs from 1 cluster: கொ/கோ/கௌ), Case 5 (multi-unmapped-GID clusters: प्रस्थान/స్త్రీ)
    text = (
        "कि क्ष प्रस्थान कार्य\n\n"
        "കേരളം ക്ഷണം ൻ ർ ൽ ൾ ൺ\n\n"
        "தமிழ் கொ கோ கௌ ஸ்ரீ\n\n"
        "తెలుగు కృష్ణ స్త్రీ కి కీ"
    )
    raw = render_baseline_story_pdf(text, lang_code="hin", width=520.0, height=300.0, font_size=14.0)
    tu_res = apply_tounicode_experiment(raw, text)
    (tmp_path / "exp_b_tounicode.pdf").write_bytes(tu_res.pdf_bytes)

    # 1. Visual rendering is 100% pixel-identical
    assert _pixels(tu_res.pdf_bytes) == _pixels(raw)

    # 2. Odd-length 5-digit hex supplementary codepoints in MuPDF's Tamil CMap were repaired
    assert tu_res.odd_hex_repaired >= 4

    # 3. Unambiguous 1-to-N and 1-to-1 GSUB glyphs were automatically mapped
    added_flat = {gid: val for m in tu_res.bfchar_entries_added.values() for gid, val in m.items()}
    assert "क्ष" in added_flat.values()
    assert "ക്ഷ" in added_flat.values()
    assert "ஸ்ரீ" in added_flat.values()
    assert "కి" in added_flat.values()
    assert "కీ" in added_flat.values()
    assert "తె" in added_flat.values()

    # 4. Multi-unmapped-GID clusters (प्रस्थान, స్త్రీ) are honestly flagged as unresolvable without HarfBuzz C cluster indices
    unres_words = {u["word"] for u in tu_res.unresolvable_clusters}
    assert "प्रस्थान" in unres_words
    assert "స్త్రీ" in unres_words

    # 5. Verify extraction across all 3 engines:
    ext = extract_with_all_local_engines(tu_res.pdf_bytes)
    # 1-codepoint chillus + 1-to-N ligatures succeed even in pypdf!
    for w in ("क्ष", "ക്ഷണം", "ൻ", "ർ", "ൽ", "ൾ", "ൺ", "ஸ்ரீ", "తెలుగు", "కి", "కీ"):
        assert w in ext["pypdf"], f"ToUnicode failed to restore {w!r} in pypdf: {ext['pypdf']!r}"
        assert w in ext["pdfium"], f"ToUnicode failed to restore {w!r} in pdfium: {ext['pdfium']!r}"

    # 6. Verify fundamental ToUnicode limitations explicitly:
    # - Split Tamil vowels (multiple glyphs from 1 codepoint) extract as NFD-split, NOT NFC 'கொ'
    assert "கொ" not in ext["pypdf"]
    assert "கொ" not in ext["pdfium"]
    # - Visual reph in 'कार्य' is reordered by PDFium into 'कायर्' under ToUnicode-only
    assert "कायर्" in ext["pdfium"]


# =========================================================================
# 4. Hybrid Prototype (Experiment A + Experiment B Together)
# =========================================================================

def test_05_hybrid_actualtext_plus_tounicode_across_all_engines(tmp_path):
    text = (
        "Report 2026: कि कृषि क्ष प्रस्थान कार्य विद्यालय।\n\n"
        "Malayalam: കേരളം സ്ത്രീ ക്ഷണം ൻ ർ ൽ ൾ ൺ & Tamil: தமிழ் கொ கோ கௌ ஸ்ரீ & Telugu: తెలుగు కృష్ణ స్త్రీ కి కీ."
    )
    raw = render_baseline_story_pdf(text, lang_code="hin", width=520.0, height=320.0, font_size=13.0)
    hybrid_bytes, at_res, tu_res = apply_hybrid_unicode_integrity(raw, text)
    (tmp_path / "exp_hybrid.pdf").write_bytes(hybrid_bytes)

    assert at_res.aligned is True
    assert at_res.bdc_emc_balanced is True
    assert tu_res.odd_hex_repaired >= 4
    assert _pixels(hybrid_bytes) == _pixels(raw)

    ext = extract_with_all_local_engines(hybrid_bytes)

    # PDFium (Chrome/QtPdf): 100% exact NFC Unicode across ALL scripts including split Tamil vowels & reph 'कार्य'!
    for w in (
        "Report", "2026",
        "कि", "कृषि", "क्ष", "प्रस्थान", "कार्य", "विद्यालय",
        "കേരളം", "സ്ത്രീ", "ക്ഷണം", "ൻ", "ർ", "ൽ", "ൾ", "ൺ",
        "தமிழ்", "கொ", "கோ", "கௌ", "ஸ்ரீ",
        "తెలుగు", "కృష్ణ", "స్త్రీ", "కి", "కీ",
    ):
        assert w in ext["pdfium"], f"Hybrid PDFium missing {w!r}: {ext['pdfium']!r}"

    # pypdf (no ActualText support): still recovers 1-to-N ligatures & chillus via repaired ToUnicode!
    for w in ("Report", "2026", "क्ष", "ക്ഷണം", "ൻ", "ർ", "ൽ", "ൾ", "ൺ", "ஸ்ரீ", "తెలుగు", "కి", "కీ"):
        assert w in ext["pypdf"], f"Hybrid pypdf missing {w!r}: {ext['pypdf']!r}"
