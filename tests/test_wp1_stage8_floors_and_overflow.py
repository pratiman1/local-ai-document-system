"""
tests/test_wp1_stage8_floors_and_overflow.py
--------------------------------------------
WP1 (Stage 8 Short-Term Fix) failing-first regression tests:
1. G4 floors (10.0 pt body, 8.0 pt TOC/caption/folio) are strictly enforced; `insert_htmlbox`
   return tuple `(spare_height, scale)` treats `spare_height < 0` or `scale < scale_low` as a
   hard failure (zero `< 10pt` body glyphs, zero `1.2pt` compressed text-layer glyphs, zero
   drawn `"OVERFLOW"` markers).
2. Overflowing body prose is routed deterministically onto inserted continuation page(s) at
   clean paragraph or sentence boundaries with 100% text preservation (`0` dropped sentences).
3. Header/footer furniture regions and thin horizontal header/footer ruling lines are classified
   and stripped before body layout; body text never enters header/footer zones (`G5 == 0`,
   `rule_strike_through == 0`, `body_in_header_footer == 0`), and clean non-colliding folios
   (`>= 8.0 pt`) are regenerated outside body margins.
4. Text-layer emission (`_stamp_htmlbox_with_exact_unicode`) emits real trailing `U+0020` spaces
   at line wraps and preserves 100% word parity and `<= 0.1%` CER between `pdftotext` and
   `PyMuPDF` (`G6 == PASS`).
"""

from __future__ import annotations

import sys
import unicodedata
from pathlib import Path

import pymupdf

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from exporters.universal_exact_exporter import export_exact_pdf_copy
from tools.publish_gate import config as pg_config
from tools.publish_gate.extract import full_text, load_spans, page_rules, page_sizes
from tools.publish_gate.gates import g4_type_size, g5_collisions, g6_text_layer


def _build_two_page_book_with_header_rule_and_overflow() -> bytes:
    doc = pymupdf.open()
    try:
        # Page 1: Running header + horizontal header rule at y=155.7 + tight English body blocks
        p1 = doc.new_page(width=595.0, height=842.0)
        p1.insert_text((126.5, 149.0), "Biographical Encyclopaedia of Social Workers 2", fontsize=9.6)
        p1.draw_line(pymupdf.Point(126.5, 155.7), pymupdf.Point(468.5, 155.7), color=(0, 0, 0), width=0.6)
        p1.insert_textbox(
            pymupdf.Rect(126.5, 168.4, 468.5, 340.0),
            "Grace Abbott was an American social worker who worked in advancing child welfare. "
            "She served on several national committees for child labour reform.",
            fontsize=10.8,
        )
        p1.insert_textbox(
            pymupdf.Rect(126.5, 355.0, 468.5, 695.0),
            "Edith Abbott was an American economist, social worker, educator, and author. "
            "She graduated from Brownell Hall in 1893 and received a Ph.D. in 1905.",
            fontsize=10.8,
        )
        doc.close
        raw = doc.tobytes()
        return raw
    finally:
        doc.close()


def test_wp1_enforces_10pt_body_floor_routes_overflow_and_strips_header_rule(tmp_path: Path) -> None:
    src_bytes = _build_two_page_book_with_header_rule_and_overflow()
    # Build Hindi prose ~2.5x longer than a single 10.8pt page frame can hold at >= 10.0 pt
    para_a = (
        "ग्रेस एबॉट (17 नवंबर, 1878 – 19 जून, 1939) एक अमेरिकी सामाजिक कार्यकर्ता थीं, "
        "जिन्होंने विशेष रूप से बाल कल्याण और श्रमिक सुरक्षा को आगे बढ़ाने के लिए कार्य किया। "
    ) * 8
    para_b = (
        "एडिथ एबॉट (26 सितंबर, 1876 – 28 जुलाई, 1957) एक अमेरिकी अर्थशास्त्री, सामाजिक कार्यकर्ता, "
        "शिक्षाविद् और लेखिका थीं। उन्होंने 1893 में ब्राउनेल हॉल से स्नातक की उपाधि प्राप्त की। "
    ) * 10
    para_c = (
        "1906 में एबॉट को कार्नेगी फेलोशिप प्राप्त हुई और उन्होंने यूनिवर्सिटी कॉलेज लंदन तथा "
        "लंदन स्कूल ऑफ इकॉनॉमिक्स में अपना उच्च अध्ययन निरंतर जारी रखा। अंतिम वाक्य सुरक्षित है।"
    ) * 6
    full_hi = "\n\n".join([para_a.strip(), para_b.strip(), para_c.strip()])

    res = export_exact_pdf_copy(
        src_bytes,
        translated_pages=[
            {
                "page_number": 1,
                "translated_text": full_hi,
            }
        ],
        source_lang="eng",
        target_lang="hin",
        translate_images=False,
    )
    out_pdf = tmp_path / "wp1_overflow_out.pdf"
    out_pdf.write_bytes(res["bytes"])

    # 1. Must route overflow onto continuation page(s) rather than shrinking below 10.0 pt
    assert res["page_count"] >= 2, f"Expected continuation page(s) for 2.5-page Hindi prose at >=10pt, got {res['page_count']}"

    # 2. G4 Type Size: 0 glyphs below 10.0 pt body floor (and >= 8.0 pt folio floor)
    spans = load_spans(str(out_pdf))
    sizes = page_sizes(str(out_pdf))
    rules = page_rules(str(out_pdf))
    g4 = g4_type_size(spans, sizes)
    assert g4["status"] == "PASS", f"G4 failed: {g4}"
    assert g4["value"] == 0
    assert pg_config.BODY_FLOOR_PT == 10.0

    # 3. G5 Collisions: 0 rule strike-throughs, 0 header/footer intrusions, 0 overlaps
    g5 = g5_collisions(spans, sizes, rules)
    assert g5["status"] == "PASS", f"G5 failed: {g5}"
    assert g5["value"] == 0

    # 4. G6 Text Layer: 0 glued line wraps, word parity 100%, CER <= 0.1%
    g6 = g6_text_layer(str(out_pdf))
    assert g6["status"] == "PASS", f"G6 failed: {g6}"

    # 5. Completeness & zero "OVERFLOW" marker
    extracted = unicodedata.normalize("NFC", full_text(str(out_pdf)))
    assert "OVERFLOW" not in extracted
    assert "अंतिम वाक्य सुरक्षित है।" in extracted
    assert "Biographical Encyclopaedia" not in extracted
