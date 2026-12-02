"""
tests/test_phase4d_unicode_hardening.py
---------------------------------------
Phase 4D Hardening, Complex HTML, PDF Structure, Failure Safety & Cross-Engine
Validation Suite.

100% synthetic PDFs in `tmp_path` — zero customer PDFs, zero network calls,
zero modification to production exporters or Phase 4B.1 / 4B.2 / 4C files.
"""

from __future__ import annotations

import hashlib
import io
import os
import re
import sys
from pathlib import Path

import pymupdf
import pytest
from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from exporters.experimental_pdf_unicode_hardened import (
    build_chunked_bfchar_blocks,
    encode_tounicode_utf16be_hex,
    export_hardened_multipage_overlay,
    extract_page_all_engines,
    fix_tounicode_odd_hex_entries,
    harden_pdf_unicode_integrity,
    parse_tounicode_cmap,
    validate_cmap_syntax,
)


def _make_png(w: int = 160, h: int = 90) -> bytes:
    img = Image.new("RGB", (w, h), (40, 120, 200))
    px = img.load()
    for y in range(h):
        for x in range(w):
            if ((x // 16) + (y // 16)) % 2 == 0:
                px[x, y] = (235, 165, 50)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _render_multipage_html_story(pages_html, width=480.0, height=340.0) -> bytes:
    buf = io.BytesIO()
    wr = pymupdf.DocumentWriter(buf)
    css = "body { font-family: sans-serif; font-size: 11.5pt; line-height: 1.42; margin: 0; padding: 0; } p { margin: 0 0 6pt 0; }"
    for html_str in pages_html:
        dev = wr.begin_page(pymupdf.Rect(0, 0, width, height))
        st = pymupdf.Story(html=html_str, user_css=css)
        st.place(pymupdf.Rect(20, 20, width - 20, height - 20))
        st.draw(dev)
        wr.end_page()
    wr.close()
    return buf.getvalue()


def _page_pixels(pdf_bytes: bytes, page_index: int = 0, dpi: int = 120) -> bytes:
    d = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        return d[page_index].get_pixmap(dpi=dpi, alpha=False).samples
    finally:
        d.close()


# =========================================================================
# 1. Complex HTML, Mixed Scripts, Multi-Line, Multi-Paragraph, Multi-Page & LTR+RTL
# =========================================================================

def test_01_complex_html_multiline_multipage_and_mixed_ltr_rtl(tmp_path):
    p1_html = (
        '<div lang="hin">'
        '<p><b>Bold</b><i>AdjacentItalic</i> and <i>Italic</i> [कि] (क्ष) '
        'https://example.com/a?b=1&amp;c=2 ₹1,250.50 ($99.00, 18%) — '
        'प्रस्थान कार्य विद्यालय कृषि।</p>'
        '<p>Long wrapped paragraph: होटल और आतिथ्य प्रबंधन में फ्रंट ऑफिस विभाग '
        'अतिथियों के स्वागत, आरक्षण, पंजीकरण और संचार के लिए कार्य करता है। '
        'Mixed: കേരളം സ്ത്രീ ക്ഷണം ൻ ർ ൽ ൾ ൺ &amp; தமிழ் கொ கோ கௌ ஸ்ரீ &amp; '
        'తెలుగు కృష్ణ స్త్రీ ప్రస్థానం కి కీ.</p>'
        '</div>'
    )
    p2_html = (
        '<div lang="hin">'
        '<p>Page 2 mixed LTR and RTL: English prefix कि क्ष '
        '<span dir="rtl" lang="urd">اردو زبان</span> English suffix 2026.</p>'
        '<p>Second page Malayalam: കേരളം ൻ ർ ൽ ൾ ൺ and Tamil: கொ கோ கௌ ஸ்ரீ.</p>'
        '</div>'
    )

    raw_bytes = _render_multipage_html_story([p1_html, p2_html], width=460.0, height=340.0)
    out_pdf = tmp_path / "complex_html_hardened.pdf"

    hard_bytes, rep = harden_pdf_unicode_integrity(
        raw_bytes,
        {1: (p1_html, True), 2: (p2_html, True)},
        output_pdf_path=out_pdf,
    )

    assert out_pdf.is_file()
    assert not out_pdf.with_suffix(".tmp.pdf").exists()
    assert rep.page_count == 2
    assert rep.pages_aligned == 2
    assert rep.pages_failed_closed == 0
    assert rep.cmap_syntax_valid is True
    assert rep.total_actualtext_spans >= 30
    assert all(pr.bdc_emc_balanced and pr.script_verified for pr in rep.page_reports)

    # Pixel-identical visual rendering on BOTH pages
    assert _page_pixels(hard_bytes, 0) == _page_pixels(raw_bytes, 0)
    assert _page_pixels(hard_bytes, 1) == _page_pixels(raw_bytes, 1)

    # Cross-engine validation on Page 1 & Page 2
    ext1 = extract_page_all_engines(out_pdf, page_index=0)
    for tok in (
        "Bold", "AdjacentItalic", "Italic", "https://example.com/a?b=1&c=2", "₹1,250.50",
        "कि", "क्ष", "प्रस्थान", "कार्य", "विद्यालय", "कृषि",
        "केंद्र" if False else "प्रबंधन",
        "കേരളം", "സ്ത്രീ", "ക്ഷണം", "ൻ", "ർ", "ൽ", "ൾ", "ൺ",
        "தமிழ்", "கொ", "கோ", "கௌ", "ஸ்ரீ",
        "తెలుగు", "కృష్ణ", "స్త్రీ", "ప్రస్థానం", "కి", "కీ",
    ):
        assert tok in ext1["pdfium"], f"PDFium P1 missing {tok!r}: {ext1['pdfium']!r}"

    # Verify pypdf recovers 1-to-N ligatures & chillus via repaired ToUnicode (no Z/¥/¯/§)
    for tok in ("क्ष", "ക്ഷണം", "ൻ", "ർ", "ൽ", "ൾ", "ൺ", "ஸ்ரீ", "తెలుగు", "కి", "కీ"):
        assert tok in ext1["pypdf"], f"pypdf P1 missing {tok!r}: {ext1['pypdf']!r}"

    ext2 = extract_page_all_engines(out_pdf, page_index=1)
    for tok in ("English", "कि", "क्ष", "2026", "കേരളം", "ൻ", "கொ", "கோ", "கௌ", "ஸ்ரீ"):
        assert tok in ext2["pdfium"], f"PDFium P2 missing {tok!r}: {ext2['pdfium']!r}"
    # PyMuPDF extracts Urdu RTL in logical order
    assert "اردو" in ext2["pymupdf"]
    assert "زبان" in ext2["pymupdf"]


# =========================================================================
# 2. Multiple Content Streams, Compressed Streams & Nested Marked-Content Safety
# =========================================================================

def test_02_multiple_content_streams_and_existing_marked_content(tmp_path):
    raw_bytes = _render_multipage_html_story(['<div lang="hin"><p>क्ष प्रस्थान</p></div>'], width=420, height=200)
    doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
    page = doc[0]
    cx0 = page.get_contents()[0]
    st0 = doc.xref_stream(cx0).decode("latin1")

    # Wrap an existing /Artifact BMC...EMC around graphics AND add an existing /ActualText span
    # in content stream 1, then attach a SECOND compressed content stream on the same page!
    wrapped_st0 = (
        "/Artifact BMC\nq 0.9 0.9 0.9 rg 10 10 100 12 re f Q\nEMC\n"
        + st0
    )
    doc.update_stream(cx0, wrapped_st0.encode("latin1"), compress=True)

    # Create a second compressed content stream containing an already-present /ActualText span
    # reusing F0 (Devanagari) so we verify: (a) multi-stream parsing, (b) no double ActualText wrapping!
    stream2_xref = doc.get_new_xref()
    stream2_body = (
        "1 0 0 -1 0 200 cm\n"
        "BT\n"
        "/Span << /ActualText <FEFF0915094D0937> >> BDC\n"
        "/F0 11.5 Tf\n"
        "1 0 0 -1 20 90 Tm\n"
        "[<005a>]TJ\n"
        "EMC\n"
        "ET\n"
    )
    doc.update_object(stream2_xref, "<<>>")
    doc.update_stream(stream2_xref, stream2_body.encode("latin1"), compress=True)
    doc.xref_set_key(page.xref, "Contents", f"[{cx0} 0 R {stream2_xref} 0 R]")
    multi_stream_bytes = doc.tobytes(deflate=True)
    doc.close()

    # Source has 3 Devanagari runs across the 2 streams: 'क्ष', 'प्रस्थान' (stream 1), 'क्ष' (stream 2, already wrapped)
    hard_bytes, rep = harden_pdf_unicode_integrity(
        multi_stream_bytes,
        {1: "क्ष प्रस्थान क्ष"},
    )
    assert rep.pages_aligned == 1
    pr = rep.page_reports[0]
    assert pr.content_stream_count == 2
    assert pr.source_indic_runs == 3
    assert pr.stream_indic_runs == 3
    assert pr.actualtext_spans_injected == 2   # Only stream 1's two runs wrapped!
    assert pr.skipped_existing_actualtext == 1  # Stream 2's pre-existing /ActualText NOT double-wrapped!
    assert pr.bdc_emc_balanced is True
    assert _page_pixels(hard_bytes, 0) == _page_pixels(multi_stream_bytes, 0)

    # Verify /Artifact BMC ... EMC survived untouched
    d2 = pymupdf.open(stream=hard_bytes, filetype="pdf")
    try:
        s0_after = d2.xref_stream(d2[0].get_contents()[0]).decode("latin1")
        assert "/Artifact BMC" in s0_after
        assert "EMC" in s0_after
    finally:
        d2.close()


# =========================================================================
# 3. Hardened /ToUnicode Validation, Conflict Rejection & Surrogate Pairs
# =========================================================================

def test_03_tounicode_cmap_validation_conflicts_and_surrogate_pairs():
    # A. Independent CMap chunking (<= 100 entries/block) and supplementary surrogate pair encoding
    entries = {f"{i:04x}": "क" for i in range(1, 136)}
    entries["0200"] = "\U0001133c"  # Supplementary Grantha nukta > U+FFFF
    blocks = build_chunked_bfchar_blocks(entries, max_per_block=100)
    assert "100 beginbfchar" in blocks
    assert "36 beginbfchar" in blocks
    assert "<0200> <d804df3c>" in blocks

    full_cmap = (
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
        "/CIDSystemInfo <</Registry(Adobe)/Ordering(UCS)/Supplement 0>> def\n"
        "/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n"
        "1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n"
        + blocks
        + "endcmap\n"
    )
    ok, errs = validate_cmap_syntax(full_cmap)
    assert ok is True, f"Valid CMap failed validation: {errs}"
    parsed = parse_tounicode_cmap(full_cmap)
    assert parsed["0200"] == "\U0001133c"

    # Invalid CMap with > 100 entries or odd hex MUST fail validation
    bad_cmap = full_cmap.replace("100 beginbfchar", "120 beginbfchar")
    bad_ok, bad_errs = validate_cmap_syntax(bad_cmap)
    assert bad_ok is False
    assert any("> 100" in e for e in bad_errs)

    odd_repaired, n_fix = fix_tounicode_odd_hex_entries("<00aa> <1133c>\n<00ab> <0915094d0937>\n")
    assert n_fix == 1
    assert "<d804df3c>" in odd_repaired
    assert "<0915094d0937>" in odd_repaired  # Multi-codepoint BMP entry untouched!

    # B. Conflict detection: explicit override conflicting with existing CMap entry ('0037' -> 'क') MUST be rejected!
    raw_bytes = _render_multipage_html_story(['<div lang="hin"><p>क क्ष</p></div>'])
    hard_bytes, rep = harden_pdf_unicode_integrity(
        raw_bytes,
        {1: "क क्ष"},
        explicit_gid_overrides={
            "Devanagari": {
                "0037": "ख",  # Conflicts with existing CMap '0037' -> 'क'!
                "005a": "गलत", # Conflicts with inferred '005a' -> 'क्ष'!
            }
        },
    )
    assert rep.cmap_syntax_valid is True
    assert len(rep.tounicode_conflicts_rejected) == 2
    # Existing valid mapping 'क' MUST remain intact in pypdf!
    ext = extract_page_all_engines(hard_bytes, 0)
    assert "क" in ext["pypdf"]
    assert "गलत" not in ext["pypdf"]
    assert "ख" not in ext["pypdf"]


# =========================================================================
# 4. Rich PDF Structure Preservation (Annotations, Links, Bookmarks, Metadata, Images, Vectors)
# =========================================================================

def test_04_pdf_structure_resources_and_show_pdf_page_actualtext(tmp_path):
    src_pdf = tmp_path / "rich_structure_src.pdf"
    out_pdf = tmp_path / "rich_structure_out.pdf"
    png_bytes = _make_png(160, 90)
    img_rect = pymupdf.Rect(380, 120, 540, 210)

    # Build a 3-page synthetic PDF with metadata, bookmarks/TOC, hyperlinks, annotations,
    # raster images, vector graphics, and existing /Artifact marked content!
    doc = pymupdf.open()
    for p_num in range(1, 4):
        p = doc.new_page(width=595, height=842)
        p.insert_text((48, 34), f"Protected Header P{p_num}", fontsize=9)
        p.insert_text((500, 815), f"{p_num}", fontsize=9)
        p.draw_rect(pymupdf.Rect(48, 118, 360, 222), color=(0.1, 0.2, 0.7), width=1.2)
        p.insert_image(img_rect, stream=png_bytes)
        p.insert_textbox(pymupdf.Rect(54, 124, 354, 216), f"Original English body on page {p_num}", fontsize=11)
        # Add hyperlink & sticky note annotation
        p.insert_link({
            "kind": pymupdf.LINK_URI,
            "from": pymupdf.Rect(48, 760, 260, 780),
            "uri": f"https://example.org/page/{p_num}",
        })
        p.add_text_annot((48, 700), f"Reviewer note on page {p_num}")
        # Add existing non-empty /Artifact BMC ... EMC to page 1 source stream
        if p_num == 1:
            cx = p.get_contents()[0]
            st = doc.xref_stream(cx).decode("latin1")
            doc.update_stream(
                cx,
                ("/Artifact BMC\nq 0.95 0.95 0.95 rg 48 16 120 4 re f Q\nEMC\n" + st).encode("latin1"),
            )

    doc.set_metadata({
        "title": "Synthetic Multilingual Structure Test",
        "author": "Antigravity Phase 4D",
        "subject": "PDF Integrity",
        "keywords": "Hindi,Malayalam,Tamil,Telugu",
    })
    doc.set_toc([
        [1, "Chapter 1: Hindi", 1],
        [1, "Chapter 2: Malayalam & Tamil", 2],
        [2, "Section 2.1: Telugu", 3],
    ])
    doc.save(str(src_pdf), deflate=True)
    doc.close()

    src_sha_before = hashlib.sha256(src_pdf.read_bytes()).hexdigest()
    d_orig = pymupdf.open(str(src_pdf))
    orig_img_pix = d_orig[0].get_pixmap(dpi=120, clip=img_rect, alpha=False).samples
    orig_draw_counts = [len(d_orig[i].get_drawings()) for i in range(3)]
    d_orig.close()

    pages_spec = {
        1: [{
            "bbox": (54, 124, 354, 216),
            "lang_code": "hin",
            "font_size": 11.0,
            "html": '<div lang="hin"><p><b>Hindi:</b> कि कृषि क्ष प्रस्थान कार्य विद्यालय।</p></div>',
        }],
        2: [{
            "bbox": (54, 124, 354, 216),
            "lang_code": "mal",
            "font_size": 10.5,
            "html": '<div lang="mal"><p>Malayalam: കേരളം സ്ത്രീ ക്ഷണം ൻ ർ ൽ ൾ ൺ &amp; Tamil: தமிழ் கொ கோ கௌ ஸ்ரீ.</p></div>',
        }],
        3: [{
            "bbox": (54, 124, 354, 216),
            "lang_code": "tel",
            "font_size": 11.0,
            "html": '<div lang="tel"><p>Telugu: తెలుగు కృష్ణ స్త్రీ ప్రస్థానం కి కీ (2026).</p></div>',
        }],
    }

    rep = export_hardened_multipage_overlay(src_pdf, pages_spec, out_pdf)
    assert rep.page_count == 3
    assert rep.temp_dir_cleaned is True
    assert rep.font_reused is True
    assert rep.unicode_report.pages_aligned == 3
    assert rep.unicode_report.cmap_syntax_valid is True

    # Source PDF was NEVER modified
    assert hashlib.sha256(src_pdf.read_bytes()).hexdigest() == src_sha_before

    # Re-open saved PDF and verify EVERY unrelated PDF object survived intact!
    d_out = pymupdf.open(str(out_pdf))
    try:
        assert len(d_out) == 3
        meta = d_out.metadata
        assert meta["title"] == "Synthetic Multilingual Structure Test"
        assert meta["author"] == "Antigravity Phase 4D"
        assert d_out.get_toc() == [
            [1, "Chapter 1: Hindi", 1],
            [1, "Chapter 2: Malayalam & Tamil", 2],
            [2, "Section 2.1: Telugu", 3],
        ]
        # Verify existing /Artifact BMC survived across page 1 content streams
        p1_stream = d_out[0].read_contents().decode("latin1")
        assert "/Artifact BMC" in p1_stream

        # Verify links, annotations, images (pixel-exact!), vectors, and headers on all 3 pages
        for idx in range(3):
            pg = d_out[idx]
            links = pg.get_links()
            assert any(lk.get("uri") == f"https://example.org/page/{idx+1}" for lk in links)
            annots = list(pg.annots() or [])
            assert len(annots) >= 1
            assert len(pg.get_images(full=True)) == 1
            assert len(pg.get_drawings()) == orig_draw_counts[idx]
            assert f"Protected Header P{idx+1}" in pg.get_text("text")

        assert d_out[0].get_pixmap(dpi=120, clip=img_rect, alpha=False).samples == orig_img_pix
    finally:
        d_out.close()

    # CRITICAL: Verify PDFium extracts exact NFC Indic Unicode through show_pdf_page() Form XObjects!
    e1 = extract_page_all_engines(out_pdf, 0)["pdfium"]
    e2 = extract_page_all_engines(out_pdf, 1)["pdfium"]
    e3 = extract_page_all_engines(out_pdf, 2)["pdfium"]
    for tok in ("Protected Header P1", "Hindi:", "कि", "कृषि", "क्ष", "प्रस्थान", "कार्य", "विद्यालय"):
        assert tok in e1, f"Merged Form XObject P1 PDFium missing {tok!r}: {e1!r}"
    for tok in ("Protected Header P2", "കേരളം", "സ്ത്രീ", "ക്ഷണം", "ൻ", "ർ", "ൽ", "ൾ", "ൺ", "தமிழ்", "கொ", "கோ", "கௌ", "ஸ்ரீ"):
        assert tok in e2, f"Merged Form XObject P2 PDFium missing {tok!r}: {e2!r}"
    for tok in ("Protected Header P3", "తెలుగు", "కృష్ణ", "స్త్రీ", "ప్రస్థానం", "కి", "కీ", "2026"):
        assert tok in e3, f"Merged Form XObject P3 PDFium missing {tok!r}: {e3!r}"


# =========================================================================
# 5. Failure, Malformed Streams & Safety Handling (Task 7)
# =========================================================================

def test_05_failure_safety_malformed_streams_and_mismatch_fail_closed(tmp_path):
    raw_bytes = _render_multipage_html_story(['<div lang="hin"><p>क्ष प्रस्थान</p></div>'])

    # A. Wrong run count -> fails closed without mutating stream
    out_cnt, rep_cnt = harden_pdf_unicode_integrity(raw_bytes, {1: "क्ष"})
    assert rep_cnt.pages_failed_closed == 1
    assert rep_cnt.total_actualtext_spans == 0
    assert _page_pixels(out_cnt, 0) == _page_pixels(raw_bytes, 0)

    # B. Same run count (2) but WRONG script (Malayalam passed for Devanagari PDF) -> fails closed!
    out_scr, rep_scr = harden_pdf_unicode_integrity(raw_bytes, {1: "കേരളം ക്ഷണം"})
    assert rep_scr.pages_failed_closed == 1
    assert rep_scr.page_reports[0].script_verified is False
    assert rep_scr.total_actualtext_spans == 0

    # C. Malformed PDF content stream (unbalanced BT / BDC) -> fails closed cleanly with warning!
    d = pymupdf.open(stream=raw_bytes, filetype="pdf")
    cx = d[0].get_contents()[0]
    bad_stream = "/Span << /ActualText <FEFF0915> >> BDC\nBT\n" + d.xref_stream(cx).decode("latin1")
    d.update_stream(cx, bad_stream.encode("latin1"))
    malformed_bytes = d.tobytes()
    d.close()

    _out_mal, rep_mal = harden_pdf_unicode_integrity(malformed_bytes, {1: "क्ष प्रस्थान"})
    assert rep_mal.pages_failed_closed == 1
    assert rep_mal.page_reports[0].bdc_emc_balanced is False
    assert any("Unbalanced" in w for w in rep_mal.warnings)
