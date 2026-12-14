"""
tests/test_final_goal_phase2_pdf_overflow_and_indic_direct.py
-------------------------------------------------------------
Phase 2 100% offline verification:
1. `reconstruct_pdf_deterministic` emits structured `overflow_warnings` when translated Indic
   text overflows a tight bounding box at `min_font_size` while keeping 0 graphic collisions
   and exact page count preservation.
2. `scripts/download_models.py --models indictrans2_1b_ct2 --direction all` downloads all 3
   directions (`en-indic`, `indic-en`, `indic-indic`) disk-only for direct Indian-to-Indian translation.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import pymupdf

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import scripts.download_models as dl_cli
from exporters.layout_math import reconstruct_pdf_deterministic


def _make_tight_box_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((50, 80), "Short label.", fontsize=11)
    # Add a protected figure obstacle right below the tight box
    page.draw_rect(pymupdf.Rect(50, 140, 260, 260), color=(0.2, 0.4, 0.8), fill=(0.9, 0.95, 1.0))
    raw = doc.tobytes()
    doc.close()
    return raw


def test_01_pdf_overflow_warnings_and_zero_collision() -> None:
    pdf_bytes = _make_tight_box_pdf_bytes()
    long_mal = "മലയാളം വിവർത്തനം വളരെ ദൈർഘ്യമേറിയ വാചകമാണ് " * 18
    page_layouts = [
        {
            "page_number": 1,
            "width": 595.0,
            "height": 842.0,
            "text_regions": [
                {
                    "region_id": "p1_r1",
                    "bbox": [50.0, 65.0, 180.0, 95.0],
                    "text": "Short label.",
                    "font_size": 11.0,
                    "bold": False,
                    "color_rgb": [0.0, 0.0, 0.0],
                    "alignment": "left",
                }
            ],
            "graphics": [{"kind": "image", "bbox": [50.0, 140.0, 260.0, 260.0]}],
        }
    ]
    res = reconstruct_pdf_deterministic(
        pdf_bytes,
        page_layouts,
        translated_texts_by_region={"p1_r1": long_mal},
        target_lang="mal",
    )
    assert res["page_count"] == 1
    assert res["collision_count"] == 0
    assert len(res["overflow_warnings"]) == 1
    warn = res["overflow_warnings"][0]
    assert warn["page_number"] == 1
    assert warn["region_id"] == "p1_r1"
    assert res["telemetry"]["overflow_warning_count"] == 1


def test_02_download_models_direction_all_fetches_direct_indic_indic(tmp_path: Path) -> None:
    fetched_repos: List[str] = []

    def _mock_hf(repo: str, dst: Path) -> Path:
        fetched_repos.append(repo)
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "config.json").write_text("{}", encoding="utf-8")
        return dst

    rc = dl_cli.main(
        ["--models", "indictrans2_1b_ct2", "--direction", "all", "--models-root", str(tmp_path)],
        hf_downloader=_mock_hf,
    )
    assert rc == 0
    assert any("en-indic" in r for r in fetched_repos)
    assert any("indic-en" in r for r in fetched_repos)
    assert any("indic-indic" in r for r in fetched_repos)
    assert (tmp_path / "indictrans2-ct2" / "indic-indic" / "model.bin").is_file()
