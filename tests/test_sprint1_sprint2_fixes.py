"""
tests/test_sprint1_sprint2_fixes.py
-----------------------------------
100% offline regression tests verifying Sprint 1 & Sprint 2 fixes:
1. Local Ollama formatter uses full language names in prompts and returns clear `fallback_reason`.
2. `reset_page_to_original` restores `initial_translated_text` instead of untranslated source text.
3. Scanned / image-only PDFs (0 native text regions + full-page scan image) render translated
   Indic text in `seamless_copy`, `precision_layout_pdf`, and `themed_pdf`.
4. HarfBuzz-shaped Hindi & Urdu rendering in `reconstruct_pdf_deterministic`.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pymupdf

from exporters.layout_math import reconstruct_pdf_deterministic
from exporters.layout_pdf_engine import export_precision_layout_pdf
from exporters.seamless_copy_exporter import build_seamless_converted_copy
from exporters.themed_book_exporter import build_themed_pdf
from ocr.hybrid_page_router import HybridPageRouter
from services.local_ai_formatter import (
    local_ai_auto_format_page,
    local_ai_fix_grammar,
    local_ai_suggest_word_improvements,
)
from web_app import apply_page_editor_changes, reset_page_to_original


def _make_scanned_image_only_pdf(dest: Path) -> Path:
    """Creates a 1-page PDF with 0 native text regions and a full-page raster scan image."""
    src = pymupdf.open()
    p = src.new_page(width=595, height=842)
    p.draw_rect(p.rect, color=(0.95, 0.95, 0.95), fill=(0.95, 0.95, 0.95))
    pix = p.get_pixmap(dpi=72)
    img_bytes = pix.tobytes("png")
    src.close()

    scan_doc = pymupdf.open()
    sp = scan_doc.new_page(width=595, height=842)
    sp.insert_image(sp.rect, stream=img_bytes)
    scan_doc.save(str(dest))
    scan_doc.close()
    return dest


def test_local_ai_formatter_uses_full_language_name_and_reports_fallback_reason(monkeypatch):
    captured_prompts = []

    def _ok_transport(payload):
        captured_prompts.append(payload["messages"][0]["content"])
        return "हमारे होटल में आपका स्वागत है।"

    res = local_ai_fix_grammar(
        "हमारे होटल में आपका स्वागत है .",
        target_lang="hin",
        model_name="qwen2.5:1.5b-instruct",
        transport_fn=_ok_transport,
    )
    assert res["engine"] == "local_llm"
    assert res["used_fallback"] is False
    assert res["fallback_reason"] == ""
    assert "Hindi" in captured_prompts[0]
    assert " hin " not in captured_prompts[0]

    # Disabled env -> clear fallback_reason
    monkeypatch.setenv("LOCALAI_ENABLE_LOCAL_LLM", "false")
    res_dis = local_ai_fix_grammar("हमारे होटल में आपका स्वागत है .", target_lang="hin")
    assert res_dis["used_fallback"] is True
    assert "disabled" in res_dis["fallback_reason"].lower()

    # Safety-rejected output -> clear fallback_reason
    res_bad = local_ai_auto_format_page(
        "वर्ष 2025 में 100 छात्र थे।",
        target_lang="hin",
        transport_fn=lambda _p: "वर्ष 1999 में 5 छात्र थे।",
    )
    assert res_bad["used_fallback"] is True
    assert res_bad["safety_ok"] is False
    assert "safety" in res_bad["fallback_reason"].lower()

    # Transport error -> clear fallback_reason
    def _boom(_payload):
        raise TimeoutError("simulated timeout")

    res_err = local_ai_suggest_word_improvements(
        "हमारे होटल में आपका स्वागत है।",
        target_lang="hin",
        transport_fn=_boom,
    )
    assert res_err["used_fallback"] is True
    assert "TimeoutError" in res_err["fallback_reason"]


def test_revert_page_restores_initial_translation_not_source_english():
    bundle = {
        "pages": [
            {
                "page_number": 1,
                "original_text": "Welcome to our hotel.",
                "translated_text": "हमारे होटल में आपका स्वागत है।",
                "initial_translated_text": "हमारे होटल में आपका स्वागत है।",
            }
        ],
        "export_pages_dict": {
            "1": {"page_number": 1, "translated_text": "हमारे होटल में आपका स्वागत है।"}
        },
    }
    apply_page_editor_changes(bundle, 1, translated_text="बदला हुआ टेक्स्ट।")
    assert bundle["pages"][0]["translated_text"] == "बदला हुआ टेक्स्ट।"
    assert bundle["pages"][0]["edited"] is True

    reverted = reset_page_to_original(bundle, 1)
    assert reverted["translated_text"] == "हमारे होटल में आपका स्वागत है।"
    assert reverted["edited"] is False
    assert bundle["export_pages_dict"]["1"]["translated_text"] == "हमारे होटल में आपका स्वागत है।"


def test_scanned_image_only_pdf_renders_hindi_in_all_three_exporters(tmp_path: Path):
    scan_pdf = _make_scanned_image_only_pdf(tmp_path / "scanned_input.pdf")
    hindi_text = "हमारे होटल में आपका स्वागत है। यह एक स्कैन किया गया दस्तावेज़ है।"

    # Confirm input truly has 0 native text regions
    routed = HybridPageRouter().route_pdf(scan_pdf)
    assert len(routed["pages"][0]["text_regions"]) == 0

    # 1. Seamless Copy
    seamless = build_seamless_converted_copy(
        original_filename="scanned_input.pdf",
        source_pdf_path=str(scan_pdf),
        translated_pages=[{"page_number": 1, "translated_text": hindi_text}],
        target_lang="hin",
        doc_stem="scanned_input",
    )
    assert seamless["page_count"] == 1
    assert seamless["collision_count"] == 0
    with pymupdf.open(stream=seamless["bytes"], filetype="pdf") as d1:
        extracted1 = d1[0].get_text("text").strip()
    assert len(extracted1) > 10
    assert any("\u0900" <= ch <= "\u097f" for ch in extracted1)

    # 2. Precision Layout PDF
    prec = export_precision_layout_pdf(
        source_pdf_path=scan_pdf,
        output_pdf_path=tmp_path / "scanned_prec.pdf",
        source_lang="eng",
        target_lang="hin",
        translated_pages={"1": {"translated_text": hindi_text}},
        engine_preference="native_formula_math",
    )
    assert prec["page_count"] == 1
    assert prec["collision_count"] == 0
    with pymupdf.open(stream=prec["pdf_bytes"], filetype="pdf") as d2:
        extracted2 = d2[0].get_text("text").strip()
    assert len(extracted2) > 10
    assert any("\u0900" <= ch <= "\u097f" for ch in extracted2)

    # 3. Themed Book PDF
    themed = build_themed_pdf(
        str(scan_pdf),
        [{"page_number": 1, "translated_text": hindi_text}],
        target_lang="hin",
        book_title="Scanned Book",
        language_label="Hindi",
    )
    assert themed["page_count"] == 1
    with pymupdf.open(stream=themed["pdf_bytes"], filetype="pdf") as d3:
        extracted3 = d3[0].get_text("text").strip()
    assert len(extracted3) > 10
    assert any("\u0900" <= ch <= "\u097f" for ch in extracted3)


def test_harfbuzz_indic_and_urdu_rendering_in_layout_math(tmp_path: Path):
    src_pdf = tmp_path / "digital_src.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text(pymupdf.Point(60, 100), "Welcome to our hotel.", fontsize=12)
    doc.save(str(src_pdf))
    doc.close()

    for lang, sample in (
        ("hin", "हमारे होटल में आपका स्वागत है।"),
        ("urd", "ہمارے ہوٹل میں خوش آمدید۔"),
    ):
        routed = HybridPageRouter().route_pdf(src_pdf)
        rid = routed["pages"][0]["text_regions"][0]["region_id"]
        rec = reconstruct_pdf_deterministic(
            src_pdf,
            routed["pages"],
            {rid: sample},
            target_lang=lang,
        )
        assert rec["page_count"] == 1
        assert rec["collision_count"] == 0
        with pymupdf.open(stream=rec["pdf_bytes"], filetype="pdf") as out_doc:
            txt = out_doc[0].get_text("text").strip()
        assert len(txt) > 5
