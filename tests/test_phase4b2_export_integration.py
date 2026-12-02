"""
tests/test_phase4b2_export_integration.py
-----------------------------------------
Phase 4B.2 Synthetic Integration Test Suite for ExperimentalMultilingualPDFExporter.

100% synthetic PDFs generated in `tmp_path` — zero customer PDFs, zero network calls,
zero modification to production PDF export paths (`pdf_reconstructor.py`,
`reportlab_pdf_exporter.py`, `indic_pdf_shaping.py`, `PDFExportWorkerThread`, UI).
"""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import List, Tuple

import pymupdf
import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from exporters.experimental_multilingual_pdf_exporter import (
    ExperimentalMultilingualPDFExporter,
    TranslatableRegion,
    detect_table_cell_rects,
)
from exporters.indic_pdf_shaping import inspect_rendered_page


def _make_synthetic_png_bytes(width: int = 160, height: int = 100, rgb: Tuple[int, int, int] = (30, 110, 190)) -> bytes:
    """Generates a deterministic synthetic checkerboard PNG in memory."""
    img = Image.new("RGB", (width, height), rgb)
    px = img.load()
    for y in range(height):
        for x in range(width):
            if ((x // 16) + (y // 16)) % 2 == 0:
                px[x, y] = (230, 140, 40)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _count_dark_pixels_in_clip(page: pymupdf.Page, rect: pymupdf.Rect, dpi: int = 144) -> int:
    pix = page.get_pixmap(dpi=dpi, clip=rect, alpha=False)
    samples = pix.samples
    return sum(
        1
        for i in range(0, len(samples), 3)
        if samples[i] < 245 or samples[i + 1] < 245 or samples[i + 2] < 245
    )


def _get_glyphs_in_rect(page: pymupdf.Page, rect: pymupdf.Rect) -> List[dict]:
    raw = page.get_text("rawdict", clip=rect)
    out = []
    for b in raw.get("blocks", []):
        if b.get("type") != 0:
            continue
        for ln in b.get("lines", []):
            for s in ln.get("spans", []):
                for c in s.get("chars", []):
                    out.append({
                        "char": c["c"],
                        "x": round(float(c["origin"][0]), 2),
                        "y": round(float(c["origin"][1]), 2),
                        "bbox": [round(float(v), 2) for v in c["bbox"]],
                        "font": s.get("font", ""),
                    })
    return out


# =========================================================================
# 1. Mixed Page Geometry, Page Count & Page Order (A4 Portrait, A4 Landscape, Letter)
# =========================================================================

def test_01_mixed_page_geometry_count_and_order(tmp_path):
    src_pdf = tmp_path / "mixed_geometry_src.pdf"
    out_pdf = tmp_path / "mixed_geometry_out.pdf"

    geometries = [
        ("A4 Portrait", 595.0, 842.0),
        ("A4 Landscape", 842.0, 595.0),
        ("US Letter", 612.0, 792.0),
        ("A4 Portrait Blank", 595.0, 842.0),
    ]

    doc = pymupdf.open()
    for idx, (label, w, h) in enumerate(geometries, start=1):
        p = doc.new_page(width=w, height=h)
        p.insert_text((36, 30), f"HEADER-{idx}-{label}", fontsize=9)
        p.insert_text((w - 80, h - 24), f"Page {idx}", fontsize=9)
        if idx < 4:
            p.insert_textbox(pymupdf.Rect(50, 90, w - 50, 170), f"Original English body on page {idx}", fontsize=11)
    doc.save(str(src_pdf))
    doc.close()

    pages_regions = {
        1: [
            TranslatableRegion("p1_hdr", (30, 18, 280, 38), is_translatable=False, region_type="header"),
            TranslatableRegion("p1_ftr", (500, 800, 580, 830), is_translatable=False, region_type="page_number"),
            TranslatableRegion("p1_body", (50, 90, 545, 170), "पृष्ठ 1: कि कृषि क्ष प्रस्थान कार्य विद्यालय।", lang_code="hin"),
        ],
        2: [
            TranslatableRegion("p2_hdr", (30, 18, 280, 38), is_translatable=False, region_type="header"),
            TranslatableRegion("p2_ftr", (750, 555, 830, 585), is_translatable=False, region_type="page_number"),
            TranslatableRegion("p2_body", (50, 90, 792, 170), "Page 2: കേരളം സ്ത്രീ ക്ഷണം ൻ ർ ൽ ൾ ൺ.", lang_code="mal"),
        ],
        3: [
            TranslatableRegion("p3_hdr", (30, 18, 280, 38), is_translatable=False, region_type="header"),
            TranslatableRegion("p3_ftr", (520, 755, 600, 785), is_translatable=False, region_type="page_number"),
            TranslatableRegion("p3_body", (50, 90, 562, 170), "Page 3: தமிழ் கொ கோ கௌ ஸ்ரீ & తెలుగు కి కీ.", lang_code="tam"),
        ],
        4: [],
    }

    exporter = ExperimentalMultilingualPDFExporter(src_pdf, target_lang="hin")
    report = exporter.export_document(pages_regions, out_pdf)

    assert report.page_count == 4
    assert report.temp_dir_cleaned is True
    assert report.total_overflow_regions == 0
    assert report.font_reused is True
    assert out_pdf.is_file()

    out_doc = pymupdf.open(str(out_pdf))
    try:
        assert len(out_doc) == 4
        for idx, (label, exp_w, exp_h) in enumerate(geometries, start=1):
            pg = out_doc[idx - 1]
            assert abs(pg.rect.width - exp_w) < 0.1, f"Page {idx} width mismatch: {pg.rect.width} vs {exp_w}"
            assert abs(pg.rect.height - exp_h) < 0.1, f"Page {idx} height mismatch: {pg.rect.height} vs {exp_h}"
            txt = pg.get_text("text")
            # Exact page order & header/page-number preservation
            assert f"HEADER-{idx}-{label}" in txt
            assert f"Page {idx}" in txt
            if idx < 4:
                assert f"Original English body on page {idx}" not in txt
                assert _count_dark_pixels_in_clip(pg, pymupdf.Rect(50, 90, exp_w - 50, 170)) > 150
    finally:
        out_doc.close()


# =========================================================================
# 2. Images, Vector Drawings & Text Around Images (Pixel-Exact Image Preservation)
# =========================================================================

def test_02_images_vectors_and_image_collision_protection(tmp_path):
    src_pdf = tmp_path / "img_vec_src.pdf"
    out_pdf = tmp_path / "img_vec_out.pdf"
    png_bytes = _make_synthetic_png_bytes(160, 100)

    img_rect = pymupdf.Rect(340, 180, 500, 280)
    vec_rect = pymupdf.Rect(48, 178, 320, 282)

    doc = pymupdf.open()
    p = doc.new_page(width=595, height=842)
    p.insert_text((48, 34), "Protected Top Header", fontsize=9)
    p.insert_image(img_rect, stream=png_bytes)
    p.draw_rect(vec_rect, color=(0.1, 0.3, 0.7), width=1.5)
    p.draw_line((48, 320), (547, 320), color=(0.5, 0.5, 0.5), width=1.0)
    p.insert_textbox(pymupdf.Rect(48, 80, 547, 150), "Original English text above image", fontsize=11)
    p.insert_textbox(pymupdf.Rect(54, 184, 314, 276), "Original English text beside image", fontsize=11)
    p.insert_textbox(pymupdf.Rect(48, 340, 547, 420), "Original English text below image", fontsize=11)
    doc.save(str(src_pdf))
    doc.close()

    # Capture original image pixels BEFORE export
    orig_doc = pymupdf.open(str(src_pdf))
    orig_img_pix = orig_doc[0].get_pixmap(dpi=144, clip=img_rect, alpha=False).samples
    orig_img_count = len(orig_doc[0].get_images(full=True))
    orig_draw_count = len(orig_doc[0].get_drawings())
    orig_doc.close()

    pages_regions = {
        1: [
            TranslatableRegion("hdr", (40, 20, 250, 42), is_translatable=False, region_type="header"),
            TranslatableRegion("above", (48, 80, 547, 150), "चित्र के ऊपर: कि कृषि क्ष प्रस्थान कार्य विद्यालय।", lang_code="hin"),
            TranslatableRegion("beside", (54, 184, 314, 276), "चित्र के पास का पाठ: తెలుగు కృష్ణ స్త్రీ ప్రస్థానం।", lang_code="tel"),
            TranslatableRegion("below", (48, 340, 547, 420), "चित्र के नीचे: കേരളം സ്ത്രീ ക്ഷണം ൻ ർ ൽ ൾ ൺ.", lang_code="mal"),
            # Deliberate bad region overlapping the image -> exporter MUST refuse to draw over image!
            TranslatableRegion("bad_over_img", (350, 190, 490, 260), "MUST NOT COVER IMAGE", lang_code="eng"),
        ]
    }

    exporter = ExperimentalMultilingualPDFExporter(src_pdf, target_lang="hin")
    report = exporter.export_document(pages_regions, out_pdf)

    assert report.total_image_collision_skips == 1
    assert report.page_reports[0].image_count_before == orig_img_count == 1
    assert report.page_reports[0].image_count_after == orig_img_count == 1
    assert report.page_reports[0].drawing_count_before == orig_draw_count
    assert report.page_reports[0].drawing_count_after == orig_draw_count

    out_doc = pymupdf.open(str(out_pdf))
    try:
        out_p = out_doc[0]
        assert len(out_p.get_images(full=True)) == orig_img_count
        assert len(out_p.get_drawings()) == orig_draw_count

        # Pixel-level proof: image pixels are 100% identical before vs after export!
        after_img_pix = out_p.get_pixmap(dpi=144, clip=img_rect, alpha=False).samples
        assert after_img_pix == orig_img_pix, "Raster image pixels were altered or overwritten during export!"

        # Zero glyphs inside image rect
        assert _get_glyphs_in_rect(out_p, img_rect) == []

        # Original English removed in rendered regions; header preserved; translated regions non-blank
        full_txt = out_p.get_text("text")
        assert "Protected Top Header" in full_txt
        assert "Original English text above image" not in full_txt
        assert "Original English text beside image" not in full_txt
        assert "Original English text below image" not in full_txt
        assert "MUST NOT COVER IMAGE" not in full_txt
        assert _count_dark_pixels_in_clip(out_p, pymupdf.Rect(48, 80, 547, 150)) > 100
        assert _count_dark_pixels_in_clip(out_p, pymupdf.Rect(54, 184, 314, 276)) > 100
        assert _count_dark_pixels_in_clip(out_p, pymupdf.Rect(48, 340, 547, 420)) > 100
    finally:
        out_doc.close()


# =========================================================================
# 3. Synthetic Table Borders & Multi-Line Cell Boundaries (Zero Cross-Cell Bleeding)
# =========================================================================

def test_03_synthetic_table_borders_and_cell_containment(tmp_path):
    src_pdf = tmp_path / "table_src.pdf"
    out_pdf = tmp_path / "table_out.pdf"

    # Build a crisp 3x3 vector-bordered table on A4 portrait
    col_xs = [60.0, 210.0, 360.0, 530.0]
    row_ys = [120.0, 175.0, 245.0, 315.0]

    doc = pymupdf.open()
    p = doc.new_page(width=595, height=842)
    p.insert_text((60, 40), "Table Document Header", fontsize=10)
    # Draw outer and inner grid lines
    for y in row_ys:
        p.draw_line((col_xs[0], y), (col_xs[-1], y), color=(0.15, 0.15, 0.15), width=1.0)
    for x in col_xs:
        p.draw_line((x, row_ys[0]), (x, row_ys[-1]), color=(0.15, 0.15, 0.15), width=1.0)

    cell_bboxes = []
    for r in range(3):
        for c in range(3):
            bbox = (col_xs[c], row_ys[r], col_xs[c + 1], row_ys[r + 1])
            cell_bboxes.append((r, c, bbox))
            p.insert_textbox(
                pymupdf.Rect(bbox[0] + 4, bbox[1] + 4, bbox[2] - 4, bbox[3] - 4),
                f"OrigCell R{r+1}C{c+1}",
                fontsize=10,
            )
    doc.save(str(src_pdf))
    doc.close()

    # Verify PyMuPDF find_tables() discovers the synthetic 3x3 table cells
    chk = pymupdf.open(str(src_pdf))
    detected_tables = detect_table_cell_rects(chk[0])
    orig_drawings = len(chk[0].get_drawings())
    chk.close()
    assert len(detected_tables) == 1
    assert len(detected_tables[0]) == 9

    cell_translations = [
        ("hin", "शीर्षक 1 (Title)"),
        ("mal", "വിവരണം (Details)"),
        ("tam", "மதிப்பு (Value)"),
        ("hin", "प्रस्थान और विद्यालय का विस्तृत विवरण यहाँ दिया गया है।"),
        ("mal", "കേരളം സ്ത്രീ ക്ഷണം ൻ ർ ൽ ൾ ൺ — ₹500"),
        ("tam", "தமிழ் கொ கோ கௌ ஸ்ரீ (100%)"),
        ("tel", "తెలుగు కృష్ణ స్త్రీ ప్రస్థానం కి కీ"),
        ("eng", "Mixed: https://example.com/tbl?r=3&c=2"),
        ("hin", "अंतिम कक्ष: कृषि एवं कार्य — 2026"),
    ]

    regions = [
        TranslatableRegion("hdr", (55, 25, 260, 48), is_translatable=False, region_type="header"),
    ]
    for idx, (r, c, bbox) in enumerate(cell_bboxes):
        lang, txt = cell_translations[idx]
        regions.append(
            TranslatableRegion(
                region_id=f"cell_{r}_{c}",
                bbox=bbox,
                translated_text=txt,
                lang_code=lang,
                region_type="table_cell",
                font_size=10.0,
                min_font_size=7.0,
                bold=(r == 0),
                allow_expand=False,
                cell_padding=3.0,
            )
        )

    exporter = ExperimentalMultilingualPDFExporter(src_pdf, target_lang="hin")
    report = exporter.export_document({1: regions}, out_pdf)

    assert report.page_count == 1
    assert report.total_regions_rendered == 9
    assert report.total_overflow_regions == 0
    assert report.page_reports[0].drawing_count_after == orig_drawings

    out_doc = pymupdf.open(str(out_pdf))
    try:
        out_p = out_doc[0]
        full_txt = out_p.get_text("text")
        assert "Table Document Header" in full_txt
        assert len(out_p.get_drawings()) == orig_drawings

        for r, c, bbox in cell_bboxes:
            assert f"OrigCell R{r+1}C{c+1}" not in full_txt
            cell_rect = pymupdf.Rect(bbox)
            inner_rect = pymupdf.Rect(bbox[0] + 1.5, bbox[1] + 1.5, bbox[2] - 1.5, bbox[3] - 1.5)
            # Non-blank inside cell
            assert _count_dark_pixels_in_clip(out_p, inner_rect) > 40
            # Verify every glyph drawn inside this cell stays strictly inside cell borders!
            glyphs = _get_glyphs_in_rect(out_p, inner_rect)
            assert len(glyphs) > 0, f"No glyphs found in cell ({r}, {c})"
            for g in glyphs:
                gx0, gy0, gx1, gy1 = g["bbox"]
                assert gx0 >= cell_rect.x0 - 1.0 and gx1 <= cell_rect.x1 + 1.0, (
                    f"Horizontal cell bleed in ({r},{c}): glyph {g} outside {bbox}"
                )
                assert gy0 >= cell_rect.y0 - 1.0 and gy1 <= cell_rect.y1 + 2.0, (
                    f"Vertical cell bleed in ({r},{c}): glyph {g} outside {bbox}"
                )
    finally:
        out_doc.close()


# =========================================================================
# 4. Post-Merge HarfBuzz Shaping Across All 4 Indic Scripts + English/Symbols
# =========================================================================

def test_04_post_merge_indic_shaping_and_mixed_symbols(tmp_path):
    src_pdf = tmp_path / "shaping_src.pdf"
    out_pdf = tmp_path / "shaping_out.pdf"

    # Dedicated non-overlapping boxes for exact glyph-level verification after show_pdf_page()
    boxes = {
        "hi_ki": (40, 60, 180, 100),
        "hi_ksha": (200, 60, 340, 100),
        "ml_keralam": (40, 130, 220, 170),
        "ml_chillus": (240, 130, 480, 170),
        "ta_ko": (40, 200, 180, 240),
        "ta_sri": (200, 200, 340, 240),
        "te_ki": (40, 270, 180, 310),
        "te_sthree": (200, 270, 340, 310),
        "mixed_url": (40, 350, 540, 430),
    }

    doc = pymupdf.open()
    p = doc.new_page(width=595, height=842)
    for k, b in boxes.items():
        p.insert_textbox(pymupdf.Rect(b), f"SRC_{k}", fontsize=10)
    doc.save(str(src_pdf))
    doc.close()

    regions = [
        TranslatableRegion("hi_ki", boxes["hi_ki"], "कि", lang_code="hin", font_size=15.0),
        TranslatableRegion("hi_ksha", boxes["hi_ksha"], "क्ष", lang_code="hin", font_size=15.0),
        TranslatableRegion("ml_keralam", boxes["ml_keralam"], "കേരളം", lang_code="mal", font_size=15.0),
        TranslatableRegion("ml_chillus", boxes["ml_chillus"], "ൻ ർ ൽ ൾ ൺ", lang_code="mal", font_size=15.0),
        TranslatableRegion("ta_ko", boxes["ta_ko"], "கொ", lang_code="tam", font_size=15.0),
        TranslatableRegion("ta_sri", boxes["ta_sri"], "ஸ்ரீ", lang_code="tam", font_size=15.0),
        TranslatableRegion("te_ki", boxes["te_ki"], "కి", lang_code="tel", font_size=15.0),
        TranslatableRegion("te_sthree", boxes["te_sthree"], "స్త్రీ", lang_code="tel", font_size=15.0),
        TranslatableRegion(
            "mixed_url",
            boxes["mixed_url"],
            "Total: ₹1,250.50 / $99.00 (18%) — <ok> & https://example.com/mix?a=1&b=2 | प्रस्थान | ക്ഷണം | தமிழ் | తెలుగు",
            lang_code="hin",
            font_size=11.0,
        ),
    ]

    exporter = ExperimentalMultilingualPDFExporter(src_pdf, target_lang="hin")
    report = exporter.export_document({1: regions}, out_pdf)
    assert report.total_overflow_regions == 0
    for expected_font in (
        "Nimbus Sans Regular",
        "Noto Serif Devanagari Regular",
        "Noto Serif Malayalam Regular",
        "Noto Serif Tamil Regular",
        "Noto Serif Telugu Regular",
    ):
        assert expected_font in report.fonts_embedded

    out_doc = pymupdf.open(str(out_pdf))
    try:
        op = out_doc[0]

        # Hindi कि: pre-base matra LEFT of क
        g_hi_ki = _get_glyphs_in_rect(op, pymupdf.Rect(boxes["hi_ki"]))
        ka_g = next(g for g in g_hi_ki if g["char"] == "क")
        matra_g = next(g for g in g_hi_ki if g["char"] != "क")
        assert matra_g["x"] < ka_g["x"]

        # Hindi क्ष: 1 conjunct glyph
        g_hi_ksha = _get_glyphs_in_rect(op, pymupdf.Rect(boxes["hi_ksha"]))
        assert len(g_hi_ksha) == 1

        # Malayalam കേരളം: pre-base േ LEFT of ക
        g_ml_ker = _get_glyphs_in_rect(op, pymupdf.Rect(boxes["ml_keralam"]))
        ml_ka = next(g for g in g_ml_ker if g["char"] == "ക")
        ml_ee = next(g for g in g_ml_ker if g["char"] == "േ")
        assert ml_ee["x"] < ml_ka["x"]

        # Malayalam chillus non-blank & present
        g_ml_ch = _get_glyphs_in_rect(op, pymupdf.Rect(boxes["ml_chillus"]))
        ch_chars = {g["char"] for g in g_ml_ch}
        assert {"ൻ", "ർ", "ൽ", "ൾ", "ൺ"}.issubset(ch_chars)

        # Tamil கொ: split vowel ெ < க < ா
        g_ta_ko = _get_glyphs_in_rect(op, pymupdf.Rect(boxes["ta_ko"]))
        assert len(g_ta_ko) == 3
        assert next(g for g in g_ta_ko if g["char"] == "ெ")["x"] < next(g for g in g_ta_ko if g["char"] == "க")["x"] < next(g for g in g_ta_ko if g["char"] == "ா")["x"]

        # Tamil ஸ்ரீ: 1 ligature glyph
        g_ta_sri = _get_glyphs_in_rect(op, pymupdf.Rect(boxes["ta_sri"]))
        assert len(g_ta_sri) == 1

        # Telugu కి: 1 gunintam ligature glyph; స్త్రీ: <= 2 shaped glyphs
        assert len(_get_glyphs_in_rect(op, pymupdf.Rect(boxes["te_ki"]))) == 1
        assert len(_get_glyphs_in_rect(op, pymupdf.Rect(boxes["te_sthree"]))) <= 2

        # Mixed symbols & URL rendered cleanly
        mixed_txt = op.get_text("text", clip=pymupdf.Rect(boxes["mixed_url"]))
        assert "₹1,250.50" in mixed_txt
        assert "https://example.com/mix?a=1&b=2" in mixed_txt
        assert "<ok>" in mixed_txt
    finally:
        out_doc.close()


# =========================================================================
# 5. Long Paragraphs, Vertical Collision Avoidance, Overflow & Clipping
# =========================================================================

def test_05_long_paragraphs_collision_avoidance_and_strict_overflow_detection(tmp_path):
    src_pdf = tmp_path / "overflow_src.pdf"
    out_pdf = tmp_path / "overflow_out.pdf"

    doc = pymupdf.open()
    p = doc.new_page(width=595, height=842)
    p.insert_textbox(pymupdf.Rect(50, 80, 540, 120), "Short original paragraph 1", fontsize=11)
    p.insert_textbox(pymupdf.Rect(50, 260, 540, 320), "Short original paragraph 2", fontsize=11)
    p.insert_textbox(pymupdf.Rect(50, 500, 170, 526), "Tiny tight box", fontsize=10)
    p.insert_text((50, 810), "Footer Must Not Be Covered", fontsize=9)
    doc.save(str(src_pdf))
    doc.close()

    long_hindi = (
        "होटल और आतिथ्य प्रबंधन में फ्रंट ऑफिस विभाग अतिथियों के स्वागत, आरक्षण, पंजीकरण, "
        "संचार समन्वय और बिलिंग सेवाओं के लिए अत्यंत महत्वपूर्ण केंद्र के रूप में कार्य करता है। "
    ) * 4

    regions = [
        TranslatableRegion("ftr", (45, 795, 300, 825), is_translatable=False, region_type="footer"),
        # Paragraph 1 is much longer than its initial 40pt box -> shrinks/expands into free space above Paragraph 2
        TranslatableRegion("para1", (50, 80, 540, 120), long_hindi, lang_code="hin", font_size=11.0, min_font_size=8.0),
        TranslatableRegion("para2", (50, 260, 540, 320), "दूसरा अनुच्छेद: कृषि, विद्यालय और प्रस्थान के सभी नियम स्पष्ट हैं।", lang_code="hin", font_size=11.0),
        # Deliberately impossible tight box with allow_expand=False -> MUST report overflow & clip within box
        TranslatableRegion("tight_clip", (50, 500, 170, 526), long_hindi, lang_code="hin", font_size=10.0, min_font_size=7.0, allow_expand=False),
    ]

    exporter = ExperimentalMultilingualPDFExporter(src_pdf, target_lang="hin")
    report = exporter.export_document({1: regions}, out_pdf)

    by_id = {r.region_id: r for r in report.page_reports[0].region_reports}
    # para1 expanded cleanly into free space without overflowing or colliding with para2
    assert by_id["para1"].overflow is False
    assert by_id["para1"].filled_bbox is not None
    assert by_id["para2"].filled_bbox is not None
    assert by_id["para1"].filled_bbox[3] < by_id["para2"].placed_bbox[1], (
        f"para1 collided vertically with para2: {by_id['para1'].filled_bbox} vs {by_id['para2'].placed_bbox}"
    )

    # tight_clip MUST explicitly report overflow/clipped at min_font_size=7.0 and stay bounded
    assert by_id["tight_clip"].overflow is True
    assert by_id["tight_clip"].clipped is True
    assert by_id["tight_clip"].final_font_size == 7.0
    assert report.total_overflow_regions == 1

    out_doc = pymupdf.open(str(out_pdf))
    try:
        op = out_doc[0]
        assert "Footer Must Not Be Covered" in op.get_text("text")
        tight_glyphs = _get_glyphs_in_rect(op, pymupdf.Rect(50, 500, 170, 526))
        assert len(tight_glyphs) > 0
        # Nothing bled below tight box into [532..600]
        assert _get_glyphs_in_rect(op, pymupdf.Rect(50, 532, 220, 600)) == []
    finally:
        out_doc.close()


# =========================================================================
# 6. CRITICAL — Separate Unicode Text Extraction Audit on Merged Export
# =========================================================================

def test_06_unicode_extraction_audit_separate_from_visual_shaping(tmp_path):
    """
    Tests Unicode extraction AFTER DocumentWriter + show_pdf_page() merge.
    Explicitly confirms:
    - Protected headers/English/URLs/numerals and Malayalam atomic chillus extract faithfully.
    - No speculative /ActualText is emitted.
    - Shaped GSUB ligatures do NOT extract as original Unicode sequences via page.get_text(),
      documenting the exact Phase 4C blocker honestly.
    """
    src_pdf = tmp_path / "extract_src.pdf"
    out_pdf = tmp_path / "extract_out.pdf"

    doc = pymupdf.open()
    p = doc.new_page(width=595, height=842)
    p.insert_text((48, 36), "Unredacted English Header 2026", fontsize=10)
    p.insert_textbox(pymupdf.Rect(48, 80, 547, 500), "Placeholder source text", fontsize=11)
    doc.save(str(src_pdf))
    doc.close()

    regions = [
        TranslatableRegion("hdr", (40, 20, 320, 46), is_translatable=False, region_type="header"),
        TranslatableRegion(
            "body",
            (48, 80, 547, 500),
            (
                "English mixed paragraph with URL https://example.org/audit?v=4 and 2026.\n\n"
                "Hindi: कि कृषि क्ष प्रस्थान कार्य विद्यालय\n\n"
                "Malayalam: കേരളം സ്ത്രീ ക്ഷണം ൻ ർ ൽ ൾ ൺ\n\n"
                "Tamil: தமிழ் கொ கோ கௌ ஸ்ரீ\n\n"
                "Telugu: తెలుగు కృష్ణ స్త్రీ ప్రస్థానం కి కీ"
            ),
            lang_code="hin",
            font_size=12.0,
        ),
    ]

    exporter = ExperimentalMultilingualPDFExporter(src_pdf, target_lang="hin")
    report = exporter.export_document({1: regions}, out_pdf)
    assert report.total_overflow_regions == 0

    info = inspect_rendered_page(out_pdf, page_index=0)
    assert info["is_non_blank"] is True
    extracted = info["extracted_text"]

    # Faithful extraction subset
    assert "Unredacted English Header 2026" in extracted
    assert "https://example.org/audit?v=4" in extracted
    assert "2026" in extracted
    for chillu in ("ൻ", "ർ", "ൽ", "ൾ", "ൺ"):
        assert chillu in extracted

    # Confirm no speculative /ActualText injection and confirm GSUB ligatures do not round-trip
    out_doc = pymupdf.open(str(out_pdf))
    try:
        all_streams = b"".join(
            out_doc.xref_stream(xref) for xref in range(1, out_doc.xref_length())
            if out_doc.xref_is_stream(xref)
        ).decode("latin1", errors="replace")
    finally:
        out_doc.close()

    assert "ActualText" not in all_streams
    assert "क्ष" not in extracted
    assert "ஸ்ரீ" not in extracted
    assert "కి" not in extracted
    assert "స్త్రీ" not in extracted
    assert "ക്ഷണം" not in extracted


# =========================================================================
# 7. Performance, Font Reuse & Resource Cleanup (10p, 100p, Image-Heavy)
# =========================================================================

def test_07_performance_font_reuse_and_image_heavy_benchmarks(tmp_path):
    def _build_src_pdf(path: Path, n_pages: int, with_images: bool = False) -> Path:
        png_bytes = _make_synthetic_png_bytes(240, 140) if with_images else b""
        doc = pymupdf.open()
        for i in range(1, n_pages + 1):
            p = doc.new_page(width=595, height=842)
            p.insert_text((48, 34), f"Bench Header {i}", fontsize=9)
            p.insert_text((500, 815), f"{i}", fontsize=9)
            p.insert_textbox(pymupdf.Rect(48, 70, 547, 260), f"Original English paragraph {i}", fontsize=11)
            if with_images:
                p.insert_image(pymupdf.Rect(48, 300, 288, 440), stream=png_bytes)
                p.insert_image(pymupdf.Rect(307, 300, 547, 440), stream=png_bytes)
        doc.save(str(path))
        doc.close()
        return path

    sample_text = (
        "Page {n}: English + Hindi (कि कृषि क्ष प्रस्थान कार्य विद्यालय) | "
        "Malayalam (കേരളം സ്ത്രീ ക്ഷണം ൻ ർ ൽ ൾ ൺ) | "
        "Tamil (தமிழ் கொ கோ கௌ ஸ்ரீ) | Telugu (తెలుగు కృష్ణ స్త్రీ కి కీ)."
    )

    # A. 10-page synthetic export
    src_10 = _build_src_pdf(tmp_path / "src_10.pdf", 10, with_images=False)
    out_10 = tmp_path / "out_10.pdf"
    reg_10 = {
        i: [
            TranslatableRegion("hdr", (40, 20, 240, 44), is_translatable=False, region_type="header"),
            TranslatableRegion("body", (48, 70, 547, 260), sample_text.format(n=i), lang_code="hin"),
        ]
        for i in range(1, 11)
    }
    r10 = ExperimentalMultilingualPDFExporter(src_10).export_document(reg_10, out_10)
    assert r10.page_count == 10
    assert r10.font_reused is True
    assert r10.temp_dir_cleaned is True
    assert r10.unique_font_xrefs <= 8
    assert not out_10.with_suffix(".tmp.pdf").exists()

    # B. 100-page synthetic export
    src_100 = _build_src_pdf(tmp_path / "src_100.pdf", 100, with_images=False)
    out_100 = tmp_path / "out_100.pdf"
    reg_100 = {
        i: [
            TranslatableRegion("hdr", (40, 20, 240, 44), is_translatable=False, region_type="header"),
            TranslatableRegion("body", (48, 70, 547, 260), sample_text.format(n=i), lang_code="hin"),
        ]
        for i in range(1, 101)
    }
    r100 = ExperimentalMultilingualPDFExporter(src_100).export_document(reg_100, out_100)
    assert r100.page_count == 100
    assert r100.font_reused is True
    assert r100.temp_dir_cleaned is True
    # Same shared embedded font xrefs across 100 pages as across 10 pages!
    assert r100.unique_font_xrefs == r10.unique_font_xrefs
    assert r100.elapsed_seconds < 15.0

    # C. Image-heavy synthetic 10-page export (20 raster images total)
    src_img = _build_src_pdf(tmp_path / "src_img.pdf", 10, with_images=True)
    out_img = tmp_path / "out_img.pdf"
    r_img = ExperimentalMultilingualPDFExporter(src_img).export_document(reg_10, out_img)
    assert r_img.page_count == 10
    assert r_img.font_reused is True
    assert r_img.temp_dir_cleaned is True
    assert r_img.total_image_collision_skips == 0
    for pr in r_img.page_reports:
        assert pr.image_count_before == 2
        assert pr.image_count_after == 2
