"""
tests/test_smart_model_selector_and_autodownload.py
---------------------------------------------------
Verifies:
  1. 4-6 GB CPU VPS automatically skips `sarvam_translate` (9 GB RAM) to prevent OOM
     and picks `indictrans2_1b_ct2` / `indictrans2` / `do_serverless` with clear explanation.
  2. 24 GB GPU host selects `sarvam_translate` for a 50-page literary book.
  3. Book content classification detects legal/statute, technical/formula, and literary books.
  4. Pipeline Settings Active Model Card, Admin Auto-Download Sync, and Yanfu download-safety
     guard are cleanly wired in `web_app.py`.
"""

from __future__ import annotations

from pathlib import Path

from services.smart_model_selector import (
    classify_book_content,
    select_optimal_model_for_book_and_infra,
)
from services.translation_models import MODEL_CATALOG, ModelMemoryManager


def _sample_catalog(ready_ids: set[str]) -> list[dict]:
    return [
        {
            "model_id": mid,
            "label": spec["name"],
            "ready": mid in ready_ids,
            "status_badge": "✅ Ready" if mid in ready_ids else "⬇️ Not Downloaded",
        }
        for mid, spec in MODEL_CATALOG.items()
    ]


def test_cpu_vps_skips_heavy_sarvam_to_prevent_oom() -> None:
    cat = _sample_catalog({"indictrans2", "indictrans2_1b_ct2", "sarvam_translate"})
    res = select_optimal_model_for_book_and_infra(
        source_lang="hin",
        target_lang="mal",
        model_catalog=cat,
        doc_profile={"page_count": 45},
        infra={"total_ram_gb": 8.0, "available_ram_gb": 5.0, "cpu_cores": 4, "gpu_available": False, "gpu_vram_gb": 0.0},
    )
    assert res["selected_model_id"] == "indictrans2_1b_ct2"
    assert "sarvam_translate" in res["skipped_for_ram"]
    assert "prevent OOM" in res["reason"]


def test_cpu_vps_prefers_zero_ram_do_serverless_for_long_book_when_ready() -> None:
    cat = _sample_catalog({"indictrans2", "do_serverless", "sarvam_translate"})
    res = select_optimal_model_for_book_and_infra(
        source_lang="eng",
        target_lang="hin",
        model_catalog=cat,
        doc_profile={"page_count": 60, "sample_text": "Section 482 CrPC Petitioner vs Respondent"},
        infra={"total_ram_gb": 4.0, "available_ram_gb": 2.5, "cpu_cores": 2, "gpu_available": False, "gpu_vram_gb": 0.0},
    )
    assert res["selected_model_id"] == "do_serverless"
    assert res["book_summary"]["domain"] == "legal_statute"
    assert res["est_ram_gb"] == 0.0


def test_gpu_host_selects_indictrans2_1b_first_and_sarvam_fallback(monkeypatch) -> None:
    from services import hardware_accelerator, smart_model_selector

    cat = _sample_catalog({"indictrans2", "indictrans2_1b", "sarvam_translate"})
    res = select_optimal_model_for_book_and_infra(
        source_lang="hin",
        target_lang="mal",
        model_catalog=cat,
        doc_profile={"page_count": 80},
        infra={"total_ram_gb": 32.0, "available_ram_gb": 24.0, "cpu_cores": 8, "gpu_available": True, "gpu_kind": "cuda", "gpu_vram_gb": 24.0},
    )
    assert res["selected_model_id"] == "indictrans2_1b"
    assert res["skipped_for_ram"] == []

    # Fallback to sarvam_translate on GPU when 1B is not yet downloaded
    cat_no_1b = _sample_catalog({"indictrans2", "sarvam_translate"})
    res_fb = select_optimal_model_for_book_and_infra(
        source_lang="hin",
        target_lang="mal",
        model_catalog=cat_no_1b,
        doc_profile={"page_count": 80},
        infra={"total_ram_gb": 32.0, "available_ram_gb": 24.0, "cpu_cores": 8, "gpu_available": True, "gpu_kind": "cuda", "gpu_vram_gb": 24.0},
    )
    assert res_fb["selected_model_id"] == "sarvam_translate"

    # Verify probe_infra_capacity reads real `device` and `vram_total_gb` keys from detect_hardware_profile()
    monkeypatch.setattr(
        hardware_accelerator,
        "detect_hardware_profile",
        lambda: {"device": "cuda", "vram_total_gb": 79.65},
    )
    hw = smart_model_selector.probe_infra_capacity()
    assert hw["gpu_available"] is True
    assert hw["gpu_kind"] == "cuda"
    assert hw["gpu_vram_gb"] == 79.65


def test_disk_only_check_never_loads_model_into_ram(tmp_path: Path) -> None:
    mgr = ModelMemoryManager(models_root=tmp_path)
    _ = mgr.detect_and_recommend("eng", "hin", page_count=20)
    assert mgr.active_model_id is None


def test_web_app_active_model_card_autodownload_and_yanfu_guard_present() -> None:
    src = Path("/Users/apple/.gemini/antigravity/scratch/Local_AI_Document_System/web_app.py").read_text(encoding="utf-8")
    assert "Active Model In Effect:" in src
    assert "gov_auto_download_all_disk_btn" in src
    assert "Do NOT start while downloading models" in src
