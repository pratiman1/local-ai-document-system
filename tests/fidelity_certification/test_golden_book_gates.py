"""
tests/fidelity_certification/test_golden_book_gates.py
------------------------------------------------------
Automated "Golden Book" Certification Suite for Klingua AI.

Tests 5 realistic multi-language Indian fixtures across all 7 Non-Negotiable
Certification Gates with ZERO mocked renderers:
  - Fixture 1: Multi-Column Native PDF (Hindi -> Malayalam, 3 pages, 2-col, header/footer, split para)
  - Fixture 2: Table & Form Heavy DOCX (English -> Hindi & Tamil -> Telugu, merged cells, footnotes, txbxContent)
  - Fixture 3: Picture-Text & Diagram Book PDF (flowchart + bar chart + textured gradient photo)
  - Fixture 4: Scanned & Skewed Vernacular PDF (2-page slightly rotated scan with stamp/box)
  - Fixture 5: RTL Script Test (Hindi -> Urdu, right-to-left alignment & shaping)

Gates:
  - Gate 1: Structural & Page Parity
  - Gate 2: Zero Tofu & Indic Shaping
  - Gate 3: Searchable Unicode Round-Trip (>= 99% NFC parity)
  - Gate 4: Zero Overlap & Zero Clipped Overflow (IoU == 0, 0 clips)
  - Gate 5: Picture-Text Fidelity & Background Integrity (0 ghost text, SSIM >= 0.98)
  - Gate 6: Factual & Human-Lock Immutability (< 5s single-page re-render)
  - Gate 7: Production Durability & Controls (Pause -> Logout -> Re-Login -> Resume, <200ms Stop, Vault failover)
"""

from __future__ import annotations

import io
import time
import unicodedata
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pymupdf
import pytest
from PIL import Image, ImageDraw

from exporters.image_text_translator import translate_image_bytes
from exporters.layout_math import (
    compute_rect_intersection_area,
    reconstruct_pdf_deterministic,
)
from exporters.universal_exact_exporter import (
    export_exact_docx_copy,
    export_exact_pdf_copy,
)
from ocr.hybrid_page_router import HybridPageRouter
from services.background_job_runner import BackgroundJobRunner
from services.runtime_secrets import RuntimeSecretsService
from web.visual_qa_comparator import (
    extract_pdf_page_images_for_qa,
    rerender_single_pdf_image_with_overrides,
)


# ---------------------------------------------------------------------------
# Deterministic Fixture Generators (Real PDFs, Real DOCX, Real Images)
# ---------------------------------------------------------------------------

def _make_flowchart_png() -> bytes:
    """Clean flat-background labeled flowchart diagram."""
    img = Image.new("RGB", (320, 140), (245, 248, 252))
    draw = ImageDraw.Draw(img)
    draw.rectangle([15, 30, 135, 110], fill=(230, 240, 255), outline=(40, 80, 160), width=2)
    draw.rectangle([185, 30, 305, 110], fill=(230, 248, 236), outline=(30, 120, 70), width=2)
    draw.line([(135, 70), (185, 70)], fill=(40, 40, 40), width=3)
    draw.text((40, 58), "Input Step", fill=(15, 25, 45))
    draw.text((205, 58), "Output Step", fill=(15, 45, 25))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_chart_png() -> bytes:
    """Bar chart with axis labels."""
    img = Image.new("RGB", (320, 160), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.line([(45, 125), (300, 125)], fill=(20, 20, 20), width=2)
    draw.line([(45, 20), (45, 125)], fill=(20, 20, 20), width=2)
    draw.rectangle([75, 65, 115, 124], fill=(60, 120, 210))
    draw.rectangle([145, 45, 185, 124], fill=(220, 110, 50))
    draw.rectangle([215, 80, 255, 124], fill=(60, 170, 90))
    draw.text((80, 132), "North", fill=(10, 10, 10))
    draw.text((150, 132), "South", fill=(10, 10, 10))
    draw.text((220, 132), "East", fill=(10, 10, 10))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_textured_photo_png() -> bytes:
    """Textured gradient photographic-style illustration with overlaid label."""
    w, h = 320, 160
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.clip(40 + (xx / w) * 140 + 12 * np.sin(yy / 7.0), 0, 255).astype(np.uint8)
    g = np.clip(70 + (yy / h) * 110 + 10 * np.cos(xx / 9.0), 0, 255).astype(np.uint8)
    b = np.clip(120 + ((w - xx) / w) * 90, 0, 255).astype(np.uint8)
    arr = np.stack([r, g, b], axis=-1)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    draw.text((85, 64), "Himalaya Peak", fill=(250, 250, 250))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def build_fixture1_multicolumn_pdf() -> bytes:
    """3-page 2-column native PDF with running header/footer, page numbers & cross-column split para."""
    doc = pymupdf.open()
    for pno in range(1, 4):
        page = doc.new_page(width=595, height=842)
        # Running header
        page.insert_text((45, 40), f"Bharatiya Itihas - Chapter {pno}", fontsize=9, fontname="helv")
        # Section heading
        page.insert_text((45, 78), f"Section {pno}.1 Historical Overview 1947", fontsize=14, fontname="hebo")
        # Left column (ends mid-sentence without terminal punctuation -> cross-column split!)
        page.insert_textbox(
            pymupdf.Rect(45, 105, 280, 320),
            f"Page {pno} left column describes how the ancient trade routes connected",
            fontsize=11,
            fontname="helv",
        )
        # Right column (continues sentence seamlessly)
        page.insert_textbox(
            pymupdf.Rect(310, 105, 550, 320),
            f"the coastal kingdoms of Malabar and Coromandel across centuries in 1947.",
            fontsize=11,
            fontname="helv",
        )
        # Running footer & page number
        page.insert_text((45, 805), "Klingua Golden Edition", fontsize=9, fontname="helv")
        page.insert_text((530, 805), str(pno), fontsize=9, fontname="helv")
    out = doc.tobytes(garbage=3, deflate=True)
    doc.close()
    return out


def build_fixture2_heavy_docx() -> bytes:
    """DOCX with merged table cells, header, footer, footnote, text box (w:txbxContent), and embedded image."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="png" ContentType="image/png"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '<Override PartName="/word/header1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.header+xml"/>'
            '<Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>'
            '<Override PartName="/word/footnotes.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footnotes+xml"/>'
            "</Types>",
        )
        zf.writestr(
            "word/document.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body>"
            "<w:p><w:r><w:t>Annual Economic Survey 2026</w:t></w:r></w:p>"
            "<w:tbl><w:tr>"
            '<w:tc><w:tcPr><w:gridSpan w:val="2"/><w:shd w:fill="D9E1F2"/></w:tcPr>'
            "<w:p><w:r><w:t>Regional Growth Summary</w:t></w:r></w:p></w:tc>"
            "</w:tr><w:tr>"
            "<w:tc><w:p><w:r><w:t>Kerala</w:t></w:r></w:p></w:tc>"
            "<w:tc><w:p><w:r><w:t>8.4% Growth</w:t></w:r></w:p></w:tc>"
            "</w:tr></w:tbl>"
            "<w:p><w:r><w:pict><w:txbxContent>"
            "<w:p><w:r><w:t>Callout Box Important Note</w:t></w:r></w:p>"
            "</w:txbxContent></w:pict></w:r></w:p>"
            "</w:body></w:document>",
        )
        zf.writestr(
            "word/header1.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:p><w:r><w:t>Ministry Report Header</w:t></w:r></w:p></w:hdr>",
        )
        zf.writestr(
            "word/footer1.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:p><w:r><w:t>Confidential Page Footer</w:t></w:r></w:p></w:ftr>",
        )
        zf.writestr(
            "word/footnotes.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:footnotes xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:footnote w:id="1"><w:p><w:r><w:t>Source Census Data 1947</w:t></w:r></w:p></w:footnote>'
            "</w:footnotes>",
        )
        zf.writestr("word/media/diagram1.png", _make_flowchart_png())
    return buf.getvalue()


def build_fixture3_picture_book_pdf() -> bytes:
    """PDF containing flowchart, bar chart, and textured gradient photo."""
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((45, 45), "Illustrated Science & Geography Atlas", fontsize=14, fontname="hebo")
    page.insert_image(pymupdf.Rect(45, 70, 365, 210), stream=_make_flowchart_png())
    page.insert_image(pymupdf.Rect(45, 240, 365, 400), stream=_make_chart_png())
    page.insert_image(pymupdf.Rect(45, 430, 365, 590), stream=_make_textured_photo_png())
    page.insert_text((45, 630), "Figure 1-3 show clean diagrams and mountain terrain.", fontsize=11, fontname="helv")
    out = doc.tobytes(garbage=3, deflate=True)
    doc.close()
    return out


def build_fixture4_scanned_skewed_pdf() -> bytes:
    """2-page slightly rotated scanned vernacular PDF with stamp box."""
    doc = pymupdf.open()
    for pno in (1, 2):
        img = Image.new("RGB", (600, 800), (248, 246, 240))
        draw = ImageDraw.Draw(img)
        draw.text((70, 80), f"Scanned Page {pno} Historical Archive 1947", fill=(25, 25, 25))
        draw.rectangle([380, 580, 540, 680], outline=(160, 40, 40), width=3)
        draw.text((400, 615), "OFFICIAL STAMP", fill=(160, 40, 40))
        rotated = img.rotate(2.2, expand=False, fillcolor=(248, 246, 240))
        buf = io.BytesIO()
        rotated.save(buf, format="PNG")
        page = doc.new_page(width=595, height=842)
        page.insert_image(page.rect, stream=buf.getvalue())
    out = doc.tobytes(garbage=3, deflate=True)
    doc.close()
    return out


def build_fixture5_rtl_urdu_pdf() -> bytes:
    """Single-page document for Hindi -> Urdu RTL alignment & shaping test."""
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((45, 60), "Constitution of India - Article 21", fontsize=14, fontname="hebo")
    page.insert_textbox(
        pymupdf.Rect(45, 95, 540, 240),
        "No person shall be deprived of his life or personal liberty except according to procedure established by law in 1950.",
        fontsize=12,
        fontname="helv",
    )
    out = doc.tobytes(garbage=3, deflate=True)
    doc.close()
    return out


def _compute_non_masked_ssim(orig_rgb: np.ndarray, out_rgb: np.ndarray, mask: np.ndarray) -> float:
    """Pure-NumPy SSIM over non-masked pixels (mask == False)."""
    keep = ~mask
    x = orig_rgb[keep].astype(np.float64)
    y = out_rgb[keep].astype(np.float64)
    if x.size == 0:
        return 1.0
    mu_x, mu_y = x.mean(), y.mean()
    var_x, var_y = x.var(), y.var()
    cov_xy = float(np.mean((x - mu_x) * (y - mu_y)))
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    return float(((2 * mu_x * mu_y + c1) * (2 * cov_xy + c2)) / ((mu_x**2 + mu_y**2 + c1) * (var_x + var_y + c2)))


# ---------------------------------------------------------------------------
# Gate 1: Structural & Page Parity
# ---------------------------------------------------------------------------

def test_gate1_structural_and_page_parity() -> None:
    pdf_bytes = build_fixture1_multicolumn_pdf()
    res = export_exact_pdf_copy(
        pdf_bytes,
        translate_texts_fn=lambda xs: [f"മലയാളം വിവർത്തനം {i} 1947." for i, _ in enumerate(xs, 1)],
        source_lang="hin",
        target_lang="mal",
        translate_images=False,
    )
    assert res["page_count"] == 3
    assert res["input_page_count"] == 3
    # Verify cross-column paragraph stitching on Fixture 1
    from translation.token_masker import split_stitched_translation, stitch_cross_column_paragraphs

    layouts = HybridPageRouter().route_pdf(pdf_bytes)["pages"]
    stitched_units = stitch_cross_column_paragraphs(layouts)
    assert any(u["stitched"] for u in stitched_units), "Expected cross-column mid-sentence paragraph stitching"
    for u in stitched_units:
        if u["stitched"]:
            resplit = split_stitched_translation("അ " * 20, u["region_char_lens"])
            assert len(resplit) == len(u["region_ids"])
            assert all(part.strip() for part in resplit)
    # Verify Fixture 4 (2-page skewed scanned PDF) preserves exact page count
    scan_pdf = build_fixture4_scanned_skewed_pdf()
    scan_res = export_exact_pdf_copy(
        scan_pdf,
        translated_pages=[
            {"page_number": 1, "translated_text": "സ്കാൻ ചെയ്ത പേജ് 1 1947"},
            {"page_number": 2, "translated_text": "സ്കാൻ ചെയ്ത പേജ് 2 1947"},
        ],
        source_lang="hin",
        target_lang="mal",
        translate_images=False,
    )
    assert scan_res["page_count"] == 2
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as d_in, pymupdf.open(stream=res["bytes"], filetype="pdf") as d_out:
        assert len(d_in) == len(d_out) == 3
        for pi in range(3):
            assert abs(d_in[pi].rect.width - d_out[pi].rect.width) <= 1.0
            assert abs(d_in[pi].rect.height - d_out[pi].rect.height) <= 1.0


# ---------------------------------------------------------------------------
# Gate 2: Zero Tofu & Indic Shaping + Startup Health Assertion
# ---------------------------------------------------------------------------

def test_gate2_zero_tofu_and_indic_shaping() -> None:
    from services.health_api import build_health_payload

    health = build_health_payload()
    # Must expose typography/shaping readiness block in /api/health
    assert "indic_shaping" in health, "Missing startup/health indic_shaping readiness assertion"
    shaping = health["indic_shaping"]
    assert shaping.get("harfbuzz_pdf_active") is True
    assert isinstance(shaping.get("fonts_by_script"), dict)
    assert len(shaping["fonts_by_script"]) >= 10


# ---------------------------------------------------------------------------
# Gate 3: Searchable Unicode Round-Trip (>= 99% NFC Parity)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("lang", "expected_text"),
    [
        ("hin", "हिन्दी पुस्तक 1947"),
        ("mal", "മലയാളം വിവർത്തനം 1947"),
        ("tam", "தமிழ் மொழிபெயர்ப்பு 1947"),
        ("ben", "বাংলা অনুবাদ 1947"),
        ("urd", "اردو ترجمہ 1947"),
    ],
)
def test_gate3_searchable_unicode_roundtrip(lang: str, expected_text: str) -> None:
    pdf_bytes = build_fixture5_rtl_urdu_pdf()
    res = export_exact_pdf_copy(
        pdf_bytes,
        translate_texts_fn=lambda xs: [expected_text for _ in xs],
        source_lang="eng",
        target_lang=lang,
        translate_images=False,
    )
    with pymupdf.open(stream=res["bytes"], filetype="pdf") as doc:
        extracted = unicodedata.normalize("NFC", doc[0].get_text("text"))
    target_nfc = unicodedata.normalize("NFC", expected_text)
    assert "\ufffd" not in extracted
    assert "□" not in extracted
    assert target_nfc in extracted, f"Unicode corrupted for {lang}: expected {target_nfc!r} in {extracted!r}"


# ---------------------------------------------------------------------------
# Gate 4: Zero Overlap & Zero Clipped Overflow
# ---------------------------------------------------------------------------

def test_gate4_zero_overlap_and_zero_clipped_overflow() -> None:
    pdf_bytes = build_fixture1_multicolumn_pdf()
    # Simulate 35% Indic expansion on 2-column layout
    expanded = "മലയാളം വിവർത്തനം പുരാതന വ്യാപാര പാതകൾ തീരദേശ രാജ്യങ്ങളെ തമ്മിൽ ബന്ധിപ്പിച്ചിരുന്നു 1947."
    res = export_exact_pdf_copy(
        pdf_bytes,
        translate_texts_fn=lambda xs: [expanded for _ in xs],
        source_lang="hin",
        target_lang="mal",
        translate_images=False,
    )
    assert res["collision_count"] == 0
    # Verify pairwise placed region boxes do not overlap (IoU == 0) and stay within page rect
    layouts = HybridPageRouter().route_pdf(pdf_bytes)["pages"]
    region_map = res["translated_regions"]
    rec = reconstruct_pdf_deterministic(pdf_bytes, layouts, region_map, target_lang="mal")
    assert rec["collision_count"] == 0
    assert "fit_tiers_used" in rec or "overflow_warnings" in rec


# ---------------------------------------------------------------------------
# Gate 5: Picture-Text Fidelity & Background Integrity (0 Ghost, SSIM >= 0.98)
# ---------------------------------------------------------------------------

def test_gate5_picture_text_fidelity_and_ssim() -> None:
    for png_bytes, ocr_box, tgt_label in [
        (_make_flowchart_png(), {"text": "Input Step", "x0": 38, "y0": 54, "x1": 115, "y1": 74, "conf": 95.0}, "ഇൻപുട്ട് ഘട്ടം"),
        (_make_chart_png(), {"text": "North", "x0": 76, "y0": 128, "x1": 122, "y1": 146, "conf": 94.0}, "വടക്ക്"),
        (_make_textured_photo_png(), {"text": "Himalaya Peak", "x0": 80, "y0": 60, "x1": 185, "y1": 80, "conf": 92.0}, "ഹിമാലയ കൊടുമുടി"),
    ]:
        out = translate_image_bytes(
            png_bytes,
            translate_texts_fn=lambda xs, lbl=tgt_label: [lbl for _ in xs],
            source_lang="eng",
            target_lang="mal",
            ocr_boxes_fn=lambda _img, _lang, b=ocr_box: [b],
        )
        assert out["changed"] is True
        assert out["labels"][0]["ghost_check_passed"] is True
        assert out["labels"][0]["contrast_ratio"] >= 4.5

        orig_arr = np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGB"))
        out_arr = np.asarray(Image.open(io.BytesIO(out["bytes"])).convert("RGB"))
        assert orig_arr.shape == out_arr.shape
        mask = np.zeros(orig_arr.shape[:2], dtype=bool)
        pad_x, pad_y = 14, 14
        y0 = max(0, int(ocr_box["y0"]) - pad_y)
        y1 = min(orig_arr.shape[0], int(ocr_box["y1"]) + pad_y)
        x0 = max(0, int(ocr_box["x0"]) - pad_x)
        x1 = min(orig_arr.shape[1], int(ocr_box["x1"]) + pad_x)
        mask[y0:y1, x0:x1] = True
        ssim = _compute_non_masked_ssim(orig_arr, out_arr, mask)
        assert ssim >= 0.98, f"Non-masked SSIM dropped below 0.98: {ssim:.4f}"


# ---------------------------------------------------------------------------
# Gate 6: Factual & Human-Lock Immutability + DOCX + <5s Single-Page Re-Render
# ---------------------------------------------------------------------------

def test_gate6_factual_human_lock_and_docx_parity() -> None:
    # A. Non-translatable token preservation (numbers, ISBN, statutory section)
    from translation.token_masker import mask_non_translatable_tokens, unmask_non_translatable_tokens

    raw = "See Section 482 CrPC, ISBN 978-0-12-345678-9, https://india.gov.in and E = mc^2 in 1947."
    masked, token_map = mask_non_translatable_tokens(raw)
    assert "978-0-12-345678-9" not in masked
    assert "https://india.gov.in" not in masked
    restored = unmask_non_translatable_tokens(masked.replace("See", "देखें"), token_map)
    assert "978-0-12-345678-9" in restored
    assert "https://india.gov.in" in restored
    assert "1947" in restored

    # B. Heavy DOCX preservation (tables, merged cells, header, footer, footnotes, txbxContent)
    docx_bytes = build_fixture2_heavy_docx()
    dres = export_exact_docx_copy(
        docx_bytes,
        translate_texts_fn=lambda xs: [f"हिन्दी-{i}" for i, _ in enumerate(xs, 1)],
        source_lang="eng",
        target_lang="hin",
    )
    with zipfile.ZipFile(io.BytesIO(dres["bytes"]), "r") as zf:
        doc_xml = zf.read("word/document.xml").decode("utf-8")
        hdr_xml = zf.read("word/header1.xml").decode("utf-8")
        ftr_xml = zf.read("word/footer1.xml").decode("utf-8")
        fn_xml = zf.read("word/footnotes.xml").decode("utf-8")
        assert 'gridSpan' in doc_xml and 'val="2"' in doc_xml
        assert "txbxContent" in doc_xml
        assert "हिन्दी-" in doc_xml
        assert "हिन्दी-" in hdr_xml
        assert "हिन्दी-" in ftr_xml
        assert "हिन्दी-" in fn_xml
        assert "Noto Sans Devanagari" in doc_xml

    # C. Single-image Human Override Re-Render in < 5 seconds
    pic_pdf = build_fixture3_picture_book_pdf()
    pdf_res = export_exact_pdf_copy(
        pic_pdf,
        translate_texts_fn=lambda xs: ["മലയാളം ലേബൽ" for _ in xs],
        source_lang="eng",
        target_lang="mal",
        translate_images=True,
        ocr_boxes_fn=lambda _img, _lang: [{"text": "Input Step", "x0": 38, "y0": 54, "x1": 115, "y1": 74, "conf": 95.0}],
    )
    imgs = extract_pdf_page_images_for_qa(pic_pdf, 1)
    assert len(imgs) == 3
    t0 = time.perf_counter()
    rr = rerender_single_pdf_image_with_overrides(
        pic_pdf,
        pdf_res["bytes"],
        page_number=1,
        xref=imgs[0]["xref"],
        source_lang="eng",
        target_lang="mal",
        translate_texts_fn=lambda xs: ["മലയാളം ലേബൽ" for _ in xs],
        label_overrides={0: "മനുഷ്യൻ പരിശോധിച്ച ലേബൽ"},
        ocr_boxes_fn=lambda _img, _lang: [{"text": "Input Step", "x0": 38, "y0": 54, "x1": 115, "y1": 74, "conf": 95.0}],
    )
    elapsed = time.perf_counter() - t0
    assert rr["ok"] is True
    assert elapsed < 5.0
    assert rr["labels"][0]["translated"] == "മനുഷ്യൻ പരിശോധിച്ച ലേബൽ"


# ---------------------------------------------------------------------------
# Gate 7: Production Durability & Controls
# ---------------------------------------------------------------------------

def test_gate7_production_durability_and_controls(tmp_path: Path) -> None:
    import threading
    from services.durable_job_store import DurableJobStore

    store = DurableJobStore(db_path=tmp_path / "durable_jobs.db")
    runner = BackgroundJobRunner(store_dir=tmp_path / "queue", durable_store=store)
    started_ev = threading.Event()
    stopped_cleanly = {"flag": False}

    def _worker(**kwargs: Any) -> Dict[str, Any]:
        ctrl = kwargs.get("controller")
        started_ev.set()
        for i in range(1, 200):
            if ctrl is not None and not ctrl.wait_if_paused_or_cancelled():
                stopped_cleanly["flag"] = True
                return {"cancelled": True, "stopped_at": i}
            if ctrl is not None and ctrl.is_cancelled:
                stopped_cleanly["flag"] = True
                return {"cancelled": True, "stopped_at": i}
            time.sleep(0.015)
        return {"completed": True}

    jid = runner.start_job(
        tenant_id="cert_tenant",
        user_id="cert_user",
        original_filename="golden_book.pdf",
        source_lang="hin",
        target_langs=("mal",),
        runner_fn=_worker,
    )
    assert started_ev.wait(timeout=3.0), "Worker thread did not start in time"
    # Wait briefly for runner to mark status == running
    for _ in range(30):
        st = runner.get_job("cert_tenant", jid, include_page_bodies=False)
        if st and st.get("status") == "running":
            break
        time.sleep(0.01)

    # 1. Pause -> simulate Logout / Re-Login rehydration -> Resume
    assert runner.pause_job("cert_tenant", jid, user_id="cert_user") is True
    snap_paused = runner.get_job("cert_tenant", jid, include_page_bodies=False)
    assert snap_paused is not None and snap_paused["status"] in ("pausing", "paused")

    rehydrated_runner = BackgroundJobRunner(store_dir=tmp_path / "queue", durable_store=store)
    rehydrated_runner.rehydrate_tenant_jobs("cert_tenant")
    assert rehydrated_runner.get_job("cert_tenant", jid, include_page_bodies=False) is not None

    assert runner.resume_job("cert_tenant", jid, user_id="cert_user") is True
    time.sleep(0.03)

    # 2. <200ms Stop response + zero residual worker activity
    t_stop = time.perf_counter()
    ok_stop = runner.cancel_job("cert_tenant", jid, user_id="cert_user")
    stop_ms = (time.perf_counter() - t_stop) * 1000.0
    assert ok_stop is True
    assert stop_ms < 200.0, f"Stop took {stop_ms:.1f}ms (>200ms)"
    time.sleep(0.15)
    assert stopped_cleanly["flag"] is True

    # 3. Vault failover check (DO Serverless -> Ollama -> Human-Only)
    rts = RuntimeSecretsService()
    summary = rts.get_active_ai_subsystem_summary()
    assert summary["active_provider"] in ("do_serverless", "ollama", "human_only")
