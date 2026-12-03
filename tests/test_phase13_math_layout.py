"""
tests/test_phase13_math_layout.py
---------------------------------
Phase 13 automated verification for:
1. Headless import guard (zero PySide6 / ui.* imports).
2. 100% Deterministic end-to-end pipeline (Router -> Batch Optimizer -> Layout Math).
3. Text-Around-Graphics zero-collision reflow (`A_overlap == 0.0`, `collision_count == 0`).
4. Binary-search script-aware font fitting (Hindi/Devanagari & Arabic/Urdu +40% expansion).
5. Global deduplication, length-bucketed batching padding reduction & SQLite TM cache.
6. Hybrid Fast-Path Page Router (digital vs scanned/image-only + content-addressed cache).
7. Speed Mode configs & Phase 13 UI telemetry formatting.
"""

from __future__ import annotations

import builtins
import io
import sys
from pathlib import Path
from typing import Any, Dict, List

import pymupdf
import pytest
from PIL import Image

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from exporters.layout_math import (
    compute_rect_intersection_area,
    fit_text_in_region_avoiding_obstacles,
    get_script_line_height,
    reconstruct_pdf_deterministic,
    recursive_xy_cut_order,
)
from ocr.hybrid_page_router import HybridPageRouter, compute_native_text_quality
from translation.batch_optimizer import (
    SPEED_MODE_CONFIGS,
    OptimizedBatchTranslator,
    TranslationMemoryCache,
)
from web_app import format_phase13_telemetry_summary


def _make_multipage_synthetic_pdf() -> bytes:
    """Builds a deterministic 3-page PDF with headers, two columns, and a vector graphic."""
    doc = pymupdf.open()

    # Page 1: Header + 2-column body + shaded vector figure in right column
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((50, 60), "Chapter One: Deterministic Typography", fontsize=16, fontname="hebo")
    p1.insert_textbox(
        pymupdf.Rect(50, 100, 270, 320),
        "Left column paragraph explaining mathematical layout graphs and clean reflow across columns.",
        fontsize=11,
        fontname="helv",
    )
    p1.insert_textbox(
        pymupdf.Rect(310, 100, 540, 320),
        "Right column paragraph describing graphic obstacle avoidance and deterministic XY-cut ordering.",
        fontsize=11,
        fontname="helv",
    )
    # Vector chart obstacle
    p1.draw_rect(pymupdf.Rect(340, 360, 520, 480), color=(0.2, 0.4, 0.7), fill=(0.85, 0.92, 0.98), width=1)

    # Page 2: Body with repeated header
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((50, 60), "Chapter One: Deterministic Typography", fontsize=16, fontname="hebo")
    p2.insert_textbox(
        pymupdf.Rect(50, 110, 540, 260),
        "Second page body text that tests cross-page translation memory deduplication and speed.",
        fontsize=11,
        fontname="helv",
    )

    # Page 3: Conclusion
    p3 = doc.new_page(width=595, height=842)
    p3.insert_text((50, 60), "Chapter One: Deterministic Typography", fontsize=16, fontname="hebo")
    p3.insert_textbox(
        pymupdf.Rect(50, 110, 540, 240),
        "Final page verifying exact page count preservation with zero extra overflow pages.",
        fontsize=11,
        fontname="helv",
    )

    data = doc.tobytes()
    doc.close()
    return data


def _make_mixed_digital_and_scanned_pdf() -> bytes:
    """Page 1: clean digital text. Page 2: raster image only (no text)."""
    doc = pymupdf.open()

    p1 = doc.new_page(width=595, height=842)
    p1.insert_textbox(
        pymupdf.Rect(50, 80, 540, 220),
        "This is a crisp native digital PDF page with clean Unicode vector spans.",
        fontsize=12,
        fontname="helv",
    )

    p2 = doc.new_page(width=595, height=842)
    img = Image.new("RGB", (300, 200), color=(230, 235, 240))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    p2.insert_image(pymupdf.Rect(100, 120, 450, 380), stream=buf.getvalue())

    data = doc.tobytes()
    doc.close()
    return data


# ---------------------------------------------------------------------------
# Test 1: Headless Import Guard
# ---------------------------------------------------------------------------

def test_headless_import_guard_blocks_pyside6(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def _blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "PySide6" or name.startswith("PySide6.") or name == "ui" or name.startswith("ui."):
            raise ImportError(f"Blocked forbidden GUI import: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)

    for mod_name in ("ocr.hybrid_page_router", "translation.batch_optimizer", "exporters.layout_math", "web_app"):
        src = Path(_REPO_ROOT, *mod_name.split(".")).with_suffix(".py").read_text(encoding="utf-8")
        assert "import PySide6" not in src and "from PySide6" not in src
        assert "from ui." not in src and "import ui." not in src


# ---------------------------------------------------------------------------
# Test 2: 100% Determinism End-to-End Test
# ---------------------------------------------------------------------------

def test_end_to_end_100_percent_deterministic(tmp_path: Path) -> None:
    pdf_bytes = _make_multipage_synthetic_pdf()

    def _run_once() -> Dict[str, Any]:
        router = HybridPageRouter(cache_dir=tmp_path / "layout_cache")
        routed = router.route_pdf(pdf_bytes, ocr_quality="balanced")

        regions: List[Dict[str, Any]] = []
        for pl in routed["pages"]:
            ordered = recursive_xy_cut_order(pl["text_regions"])
            regions.extend(ordered)

        tm = TranslationMemoryCache(db_path=tmp_path / "tm.sqlite3")
        optimizer = OptimizedBatchTranslator(tm_cache=tm)
        texts = [r["text"] for r in regions]
        tr = optimizer.translate_segments(
            texts,
            source_lang="eng",
            target_lang="spa",
            speed_mode="balanced",
            batch_translate_fn=lambda batch, _cfg: [f"[ES] {s}" for s in batch],
        )
        translated_map = {
            reg["region_id"]: t_str
            for reg, t_str in zip(regions, tr["translations"])
        }

        reconstructed = reconstruct_pdf_deterministic(
            pdf_bytes,
            routed["pages"],
            translated_map,
            target_lang="spa",
        )
        return {
            "reading_order": reconstructed["reading_order"],
            "translations": tr["translations"],
            "placed_lines": reconstructed["placed_lines"],
            "page_count": reconstructed["page_count"],
            "input_page_count": reconstructed["input_page_count"],
            "collision_count": reconstructed["collision_count"],
            "total_graphic_overlap_area": reconstructed["total_graphic_overlap_area"],
        }

    run_a = _run_once()
    run_b = _run_once()

    assert run_a["page_count"] == run_a["input_page_count"] == 3
    assert run_b["page_count"] == 3
    assert run_a["reading_order"] == run_b["reading_order"]
    assert run_a["translations"] == run_b["translations"]
    assert run_a["placed_lines"] == run_b["placed_lines"]
    assert run_a["collision_count"] == 0
    assert run_a["total_graphic_overlap_area"] == 0.0


# ---------------------------------------------------------------------------
# Test 3: Text-Around-Graphics Zero-Collision Reflow Test
# ---------------------------------------------------------------------------

def test_text_around_graphics_zero_collision() -> None:
    # Build a synthetic PDF with a text column AND a vector graphic sitting inside/beside it
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    region_bbox = [50.0, 100.0, 540.0, 380.0]
    graphic_bbox = [280.0, 140.0, 460.0, 260.0]

    page.insert_textbox(
        pymupdf.Rect(*region_bbox),
        "Short source paragraph explaining a chart positioned on the right side of the page.",
        fontsize=11,
        fontname="helv",
    )
    page.draw_rect(pymupdf.Rect(*graphic_bbox), color=(0.1, 0.3, 0.6), fill=(0.9, 0.94, 0.99), width=1.5)
    pdf_bytes = doc.tobytes()
    doc.close()

    # Expand translated text by >40%
    expanded_text = (
        "This significantly expanded translated paragraph contains over forty percent more characters "
        "and multiple sentences describing the embedded technical diagram positioned inside the column, "
        "verifying that every single rendered line wraps mathematically around the inflated graphic "
        "obstacle box without ever colliding with or overlapping the figure area."
    )

    page_layouts = [
        {
            "page_number": 1,
            "width": 595.0,
            "height": 842.0,
            "route": "digital_fast_path",
            "text_regions": [
                {
                    "region_id": "p1_t0",
                    "page_number": 1,
                    "bbox": region_bbox,
                    "text": "Short source paragraph.",
                    "font_size": 11.0,
                    "bold": False,
                    "color_rgb": [0.0, 0.0, 0.0],
                    "alignment": "left",
                }
            ],
            "graphics": [{"kind": "vector_graphic", "bbox": graphic_bbox}],
        }
    ]

    result = reconstruct_pdf_deterministic(
        pdf_bytes,
        page_layouts,
        {"p1_t0": expanded_text},
        target_lang="eng",
        delta=4.0,
    )

    assert result["page_count"] == 1
    assert result["collision_count"] == 0
    assert result["total_graphic_overlap_area"] == 0.0
    assert len(result["placed_lines"]) >= 3

    # Verify mathematically zero intersection with BOTH raw and 4pt-inflated graphic box
    inflated_box = [graphic_bbox[0] - 4.0, graphic_bbox[1] - 4.0, graphic_bbox[2] + 4.0, graphic_bbox[3] + 4.0]
    for ln in result["placed_lines"]:
        assert compute_rect_intersection_area(ln["bbox"], graphic_bbox) == 0.0
        assert compute_rect_intersection_area(ln["bbox"], inflated_box) == 0.0


# ---------------------------------------------------------------------------
# Test 4: Binary-Search Script-Aware Font Fitting (Hindi & Arabic/Urdu)
# ---------------------------------------------------------------------------

def test_binary_search_fit_indic_and_arabic_expansion() -> None:
    region = [50.0, 100.0, 320.0, 220.0]

    hindi_expanded = (
        "यह एक विस्तृत हिंदी अनुवादित अनुच्छेद है जो मूल अंग्रेजी पाठ की तुलना में चालीस प्रतिशत अधिक लंबा है "
        "और सुनिश्चित करता है कि देवनागरी लिपि की ऊँचाई के साथ पूरा पाठ अपने निर्धारित बॉक्स के भीतर फिट हो जाए।"
    )
    fit_hi = fit_text_in_region_avoiding_obstacles(
        hindi_expanded,
        region,
        obstacles=[],
        orig_font_size=12.0,
        target_lang="hin",
        s_min=6.0,
    )
    assert fit_hi["line_height_mult"] == get_script_line_height("hin") == 1.45
    assert fit_hi["fits_strictly"] is True
    assert 6.0 <= fit_hi["fitted_font_size"] <= 12.0
    assert all(ln["bbox"][3] <= region[3] + 0.5 for ln in fit_hi["placed_lines"])

    urdu_expanded = (
        "یہ ایک تفصیلی اردو ترجمہ شدہ پیراگراف ہے جو اصل متن سے چالیس فیصد زیادہ طویل ہے "
        "اور اس بات کو یقینی بناتا ہے کہ نستعلیق اور عربی خط کی بلندی کے ساتھ تمام سطریں مقررہ حدود میں رہیں۔"
    )
    fit_ur = fit_text_in_region_avoiding_obstacles(
        urdu_expanded,
        region,
        obstacles=[],
        orig_font_size=12.0,
        target_lang="urd",
        s_min=6.0,
    )
    assert fit_ur["line_height_mult"] == get_script_line_height("urd") == 1.60
    assert fit_ur["fits_strictly"] is True
    assert 6.0 <= fit_ur["fitted_font_size"] <= 12.0
    assert all(ln["alignment"] == "right" for ln in fit_ur["placed_lines"])
    assert all(ln["bbox"][3] <= region[3] + 0.5 for ln in fit_ur["placed_lines"])


# ---------------------------------------------------------------------------
# Test 5: Deduplication, Length-Bucketing Padding Reduction & TM Cache
# ---------------------------------------------------------------------------

def test_deduplication_length_bucketing_and_tm_cache(tmp_path: Path) -> None:
    # 60 unique segments of wildly varying lengths + 40 duplicates = 100 total
    unique_60 = [
        f"Seg {i} " + ("word " * ((i % 25) + 1))
        for i in range(60)
    ]
    segments_100 = unique_60 + unique_60[:40]
    assert len(segments_100) == 100

    tm = TranslationMemoryCache(db_path=tmp_path / "tm_bench.sqlite3")
    optimizer = OptimizedBatchTranslator(tm_cache=tm)

    seen_inferred: List[str] = []

    def _mock_batch_translate(batch: List[str], decoding_cfg: Dict[str, Any]) -> List[str]:
        assert decoding_cfg["do_sample"] is False
        assert decoding_cfg["temperature"] == 0.0
        seen_inferred.extend(batch)
        return [f"TR::{s}" for s in batch]

    # Run 1: Cold cache -> only 60 unique segments inferred
    res1 = optimizer.translate_segments(
        segments_100,
        source_lang="eng",
        target_lang="hin",
        speed_mode="fast",
        batch_translate_fn=_mock_batch_translate,
    )
    tel1 = res1["telemetry"]
    assert len(seen_inferred) == 60
    assert tel1["total_segments"] == 100
    assert tel1["unique_segments"] == 60
    assert tel1["inferred_segments"] == 60
    assert tel1["dedup_hits"] == 40
    assert tel1["hit_rate_pct"] == 40.0
    assert tel1["padding_waste_tokens"] < tel1["naive_padding_waste_tokens"]
    # Exact original order restored
    assert res1["translations"] == [f"TR::{s.strip()}" for s in segments_100]

    # Run 2: Warm SQLite TM cache -> 100% cache hit, 0 inference calls!
    seen_inferred.clear()
    res2 = optimizer.translate_segments(
        segments_100,
        source_lang="eng",
        target_lang="hin",
        batch_translate_fn=_mock_batch_translate,
    )
    tel2 = res2["telemetry"]
    assert len(seen_inferred) == 0
    assert tel2["inferred_segments"] == 0
    assert tel2["hit_rate_pct"] == 100.0
    assert res2["translations"] == res1["translations"]


# ---------------------------------------------------------------------------
# Test 6: Hybrid Page Router & Content-Addressed Cache
# ---------------------------------------------------------------------------

def test_hybrid_page_router_digital_vs_ocr_and_cache(tmp_path: Path) -> None:
    # Verify garbled PUA-only text quality score rejects broken CMaps
    pua_garbled = "\ue001\ue002\ue003\ufffd\ue010\ue011\ue012\ue013\ue014\ue015\ue016\ue017"
    rho_bad, valid_bad = compute_native_text_quality(pua_garbled)
    assert rho_bad < 0.75
    assert valid_bad == 0

    pdf_bytes = _make_mixed_digital_and_scanned_pdf()
    router = HybridPageRouter(cache_dir=tmp_path / "router_cache")

    ocr_calls: List[int] = []

    def _mock_ocr(page: pymupdf.Page, page_number: int) -> Dict[str, Any]:
        ocr_calls.append(page_number)
        return {
            "text_regions": [
                {
                    "region_id": f"p{page_number}_ocr0",
                    "page_number": page_number,
                    "bbox": [100.0, 120.0, 450.0, 200.0],
                    "text": "OCR extracted text from scanned page.",
                    "font_size": 11.0,
                    "bold": False,
                    "color_rgb": [0.0, 0.0, 0.0],
                    "alignment": "left",
                }
            ]
        }

    # First pass: Page 1 digital fast path, Page 2 OCR path
    r1 = router.route_pdf(pdf_bytes, ocr_quality="balanced", ocr_fn=_mock_ocr)
    assert r1["page_count"] == 2
    assert r1["pages"][0]["route"] == "digital_fast_path"
    assert r1["pages"][1]["route"] == "ocr_path"
    assert ocr_calls == [2]
    assert r1["telemetry"]["digital_pages"] == 1
    assert r1["telemetry"]["ocr_pages"] == 1
    assert r1["telemetry"]["cache_hits"] == 0

    # Second pass: 100% cache hits, zero OCR calls
    ocr_calls.clear()
    r2 = router.route_pdf(pdf_bytes, ocr_quality="balanced", ocr_fn=_mock_ocr)
    assert ocr_calls == []
    assert r2["telemetry"]["cache_hits"] == 2
    assert r2["pages"] == r1["pages"]


# ---------------------------------------------------------------------------
# Test 7: Speed Mode Configs & Telemetry Summary Formatting
# ---------------------------------------------------------------------------

def test_speed_modes_and_ui_telemetry_summary() -> None:
    assert set(SPEED_MODE_CONFIGS.keys()) == {"fast", "balanced", "high_accuracy"}
    required_keys = {
        "label",
        "do_sample",
        "temperature",
        "num_beams",
        "seed",
        "token_budget",
        "max_batch_size",
        "digital_fast_path",
    }
    for mode, cfg in SPEED_MODE_CONFIGS.items():
        assert required_keys.issubset(cfg.keys()), f"Missing keys in {mode}"
        assert cfg["do_sample"] is False
        assert cfg["temperature"] == 0.0
        assert cfg["num_beams"] >= 1
        assert isinstance(cfg["digital_fast_path"], bool)

    summary = format_phase13_telemetry_summary(
        router_telemetry={"digital_pages": 18, "ocr_pages": 2, "ms_per_page": 9.4},
        batch_telemetry={"hit_rate_pct": 42.5, "cache_hits": 15, "dedup_hits": 27},
        layout_telemetry={"ms_per_page": 12.1, "pages_per_min": 4958.7, "collision_count": 0},
        speed_mode="fast",
    )
    assert summary["routing_label"] == "18 Digital · 2 OCR"
    assert summary["hit_rate_pct"] == 42.5
    assert summary["cache_hits"] == 42
    assert summary["collision_count"] == 0
    assert "Fast" in summary["speed_mode_label"]
