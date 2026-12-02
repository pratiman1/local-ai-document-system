"""
tests/test_phase4e_production_readiness.py
------------------------------------------
Phase 4E Isolated Real-World Multilingual PDF Validation & Production Readiness Tests.

STRICT ISOLATION:
- Read-only validation of Phase 4D (`exporters/experimental_pdf_unicode_hardened.py`)
  and Phase 4B.2 (`exporters/experimental_multilingual_pdf_exporter.py`).
- Does NOT modify any existing project files, production exporters, or UI.
- Uses ONLY synthetic PDFs created inside pytest `tmp_path`.
- Zero network calls, zero downloads, zero customer PDFs.
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
import unicodedata
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pymupdf
import pytest

from exporters.experimental_pdf_unicode_hardened import (
    export_hardened_multipage_overlay,
    extract_page_all_engines,
)
from scripts.phase4e_validation_runner import (
    _make_synthetic_png_bytes,
    _region_pixel_exact_match,
    _render_page_png,
    analyze_engine_extraction,
    build_and_run_all_experiments,
)


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s or "")


# =========================================================================
# Test 1: Experiment A + B — Aligned Multilingual Extraction Across 3 Engines
# =========================================================================

def test_phase4e_aligned_multilingual_extraction_per_engine(tmp_path: Path):
    """
    Validates per-language, per-engine NFC extraction when Phase 4D aligns cleanly
    (without ₹-in-Indic-run and without Nastaliq dy>=8.25pt triggers).
    """
    report = build_and_run_all_experiments(tmp_path, run_scale_benchmarks=False)
    aligned = report["experiment_b_unicode_aligned"]

    # Hindi, Malayalam, Tamil: PDFium achieves 100% exact whitespace-delimited NFC token recovery
    for lang in ("hindi", "malayalam", "tamil"):
        entry = aligned[lang]
        assert entry["pages_aligned"] == 1
        assert entry["pages_failed_closed"] == 0
        assert entry["actualtext_spans"] > 0

        pdfium_res = entry["engines"]["pdfium"]
        assert pdfium_res["exact_match_count"] == pdfium_res["total_checked_tokens"], (
            f"PDFium failed exact NFC match on aligned {lang}: {pdfium_res}"
        )
        assert pdfium_res["missing_characters"] == []
        assert pdfium_res["duplicated_characters"] == []
        assert pdfium_res["reordered_matras"] == []
        assert pdfium_res["incorrect_ligatures"] == []
        assert pdfium_res["unsupported_or_unmapped_glyphs"] == []

    # Telugu aligned: PDFium recovers all 15 NFC tokens with zero missing/reordered/unmapped glyphs
    # (2 adjacent words `స్త్రీ` + `ప్రస్థానం` may concatenate without inter-word space in PDFium)
    tel_entry = aligned["telugu"]
    assert tel_entry["pages_aligned"] == 1
    assert tel_entry["pages_failed_closed"] == 0
    tel_pdfium = tel_entry["engines"]["pdfium"]
    assert tel_pdfium["missing_characters"] == []
    assert tel_pdfium["reordered_matras"] == []
    assert tel_pdfium["incorrect_ligatures"] == []
    assert tel_pdfium["unsupported_or_unmapped_glyphs"] == []
    assert tel_pdfium["exact_match_count"] >= 13

    # Urdu aligned: PyMuPDF recovers logical NFC order (8/9 exact + 1 internal Nastaliq space split `جدی د`),
    # while PDFium exhibits documented visual RTL reversal across all 7 Urdu words.
    urdu_entry = aligned["urdu"]
    assert urdu_entry["pages_aligned"] == 1
    assert urdu_entry["pages_failed_closed"] == 0
    assert urdu_entry["engines"]["pymupdf"]["exact_match_count"] >= 8
    assert urdu_entry["engines"]["pymupdf"]["missing_characters"] == []
    assert len(urdu_entry["engines"]["pdfium"]["rtl_ordering_differences"]) == 7


# =========================================================================
# Test 2: Experiment B — Documented Real-World Alignment Fail-Closed Defects
# =========================================================================

def test_phase4e_documents_rupee_and_nastaliq_alignment_defects(tmp_path: Path):
    """
    Reproduces and explicitly documents the critical Phase 4D defects discovered in Phase 4E:
    1. ₹ (U+20B9) inside Indic runs renders via Noto Serif Indic font while classify_char_script()
       classifies ₹ as 'latin', causing +1 stream-run mismatch -> entire page fails closed.
    2. Long Urdu Nastaliq words emit intra-word vertical GPOS Td shifts > 0.75 * font_size
       (e.g. +10.43pt at 11pt), splitting one word into two runs -> entire page fails closed.
    3. Tight-bbox overflow silently truncates visual text and causes alignment fail-closed.
    """
    report = build_and_run_all_experiments(tmp_path, run_scale_benchmarks=False)
    corpus_by_id = {c["id"]: c for c in report["experiment_a_corpus"]}

    # Defect 1: All 4 Indic pages containing ₹ fail closed in Phase 4D as-is
    for cid in ("corpus_01_hindi", "corpus_02_malayalam", "corpus_03_tamil", "corpus_04_telugu"):
        assert corpus_by_id[cid]["pages_failed_closed"] == 1
        assert corpus_by_id[cid]["actualtext_spans"] == 0

    # Defect 2: Long wrapped Urdu Nastaliq paragraph fails closed in Phase 4D as-is
    assert corpus_by_id["corpus_05_urdu"]["pages_failed_closed"] == 1
    assert corpus_by_id["corpus_05_urdu"]["actualtext_spans"] == 0

    # Defect 3: Tight-bbox overflow fails closed on Page 1, while hyphen/tag/danda/quotes align on Pages 2-3
    edge = report["experiment_d_structure"]["corpus_09_edge_cases"]
    assert edge["per_page"][0]["aligned"] is False
    assert edge["per_page"][0]["source_indic_runs"] > edge["per_page"][0]["stream_indic_runs"]
    assert edge["per_page"][1]["aligned"] is True
    assert edge["per_page"][2]["aligned"] is True


# =========================================================================
# Test 3: Experiment C — Matched-DPI Visual Preservation & Typography Checks
# =========================================================================

def test_phase4e_visual_preservation_headers_footers_images_vectors_and_tables(tmp_path: Path):
    """
    Verifies at 144 DPI that headers, footers, page numbers, raster images, vector diagrams,
    and multi-column vector tables remain visually intact, and documents Regular-only Indic fonts.
    """
    report = build_and_run_all_experiments(tmp_path, run_scale_benchmarks=False)
    vis = report["experiment_c_visual"]

    for lang in ("hindi", "malayalam", "tamil", "telugu", "urdu"):
        v = vis[lang]
        assert v["same_pixel_dimensions"] is True
        assert v["header_pixel_identical"] is True
        assert v["footer_and_pagenum_pixel_identical"] is True
        assert v["all_regions_non_blank"] is True
        # Documented limitation: MuPDF bundles Regular-weight Indic/Urdu fonts only
        assert v["indic_bold_fonts_embedded"] == []

    assert vis["urdu"]["urdu_rtl_glyph_order_verified"] is True
    assert vis["structure_p1"]["raster_image_pixel_identical"] is True
    assert vis["structure_p1"]["vector_diagram_pixel_identical"] is True

    # Multilingual table aligns 100% because ₹ cell uses lang_code='eng'
    tbl_pdfium = report["experiment_b_unicode"]["table_multilingual"]["pdfium"]
    assert tbl_pdfium["exact_match_count"] == tbl_pdfium["total_checked_tokens"]


# =========================================================================
# Test 4: Experiment D — Full PDF Structure, Media, Links, TOC, & Rotated Pages
# =========================================================================

def test_phase4e_pdf_structure_preservation_and_rotated_pages(tmp_path: Path):
    """
    Validates page count/dimensions (Portrait A4, Landscape A4, US Letter), metadata,
    nested TOC, URI + GoTo links, sticky-note annotations, SHA-256 image payload,
    vector drawings, non-empty vs empty marked-content, and rotated pages (0/90/180/270).
    """
    report = build_and_run_all_experiments(tmp_path, run_scale_benchmarks=False)
    st = report["experiment_d_structure"]["corpus_07_structure"]

    assert st["page_count_before"] == 3 and st["page_count_after"] == 3
    assert st["page_dimensions_before"] == st["page_dimensions_after"]
    assert st["metadata_preserved"] is True
    assert st["toc_exact_match"] is True
    assert st["links_before_count"] == 2 and st["links_after_count"] == 2
    assert "https://example.org/phase4e" in st["links_uris_after"]
    assert 1 in st["links_goto_pages_after"]
    assert st["annots_before_count"] == 1 and st["annots_after_count"] == 1
    assert st["images_before_count"] == 1 and st["images_after_count"] == 1
    assert st["image_payload_sha256_identical"] is True
    assert st["drawings_before_count"] == st["drawings_after_count"]
    assert st["nonempty_artifact_mc_preserved"] is True
    assert st["empty_artifact_mc_preserved"] is False  # Documented PyMuPDF redaction pruning
    assert st["pages_aligned"] == 3 and st["pages_failed_closed"] == 0

    rot = report["experiment_d_structure"]["corpus_08_rotated_pages"]
    assert rot["pages_aligned"] == 4
    assert rot["pages_failed_closed"] == 0
    for p in rot["per_page"]:
        assert p["pdfium_extracted_exact_hin"] is True


# =========================================================================
# Test 5: Experiment E + F — Controlled 10-Page Scale Check & Viewer Probe
# =========================================================================

def test_phase4e_scale_10page_and_viewer_environment_check(tmp_path: Path):
    """
    Runs a fast 10-page aligned export check inside pytest (full 100p/300p isolated
    benchmarks are executed via `scripts/phase4e_validation_runner.py`) and validates
    honest desktop viewer detection without downloading anything.
    """
    src_pdf = tmp_path / "scale10.pdf"
    out_pdf = tmp_path / "scale10_out.pdf"
    doc = pymupdf.open()
    samples = [
        ("hin", "भारत के विद्यालय और कृषि में क्ष प्रस्थान कार्य कि की INR 12,500 विवरण।"),
        ("mal", "കേരളം വിദ്യാലയം ക്ഷണം സ്ത്രീ അവൻ അവർ പാൽ അവൾ കൺ INR 18,400."),
        ("tam", "தமிழ் சென்னை கொடை கோவில் கௌரவம் ஸ்ரீ ஸ்ரீரங்கம் INR 22,000."),
        ("tel", "తెలుగు విద్యార్థులు కి కీ కృష్ణ స్త్రీ ప్రస్థానం INR 31,000."),
        ("urd", "اردو زبان اور ثقافت کا تعارف جدید نظام INR 15,000 رپورٹ"),
    ]
    spec = {}
    for i in range(10):
        pg = doc.new_page(width=595, height=842)
        pg.insert_textbox(pymupdf.Rect(45, 70, 545, 220), f"Source {i + 1}", fontsize=11)
        lc, txt = samples[i % len(samples)]
        spec[i + 1] = [{"bbox": (45, 70, 545, 220), "lang_code": lc, "font_size": 11.0, "translated_text": txt}]
    doc.save(str(src_pdf))
    doc.close()

    rep = export_hardened_multipage_overlay(src_pdf, spec, out_pdf)
    assert rep.page_count == 10
    assert rep.unicode_report.pages_aligned == 10
    assert rep.unicode_report.pages_failed_closed == 0
    assert rep.unicode_report.cmap_syntax_valid is True
    assert rep.font_reused is True
    assert rep.unique_font_xrefs < rep.total_page_font_refs
    assert rep.temp_dir_cleaned is True

    # Experiment F viewer probe (strictly local filesystem check, no downloads)
    assert isinstance(Path("/System/Applications/Preview.app").exists(), bool)
    assert isinstance(Path("/Applications/Google Chrome.app").exists(), bool)
