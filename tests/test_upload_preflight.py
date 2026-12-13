"""
tests/test_upload_preflight.py
------------------------------
100% offline unit tests for the Upload Preflight & Pipeline Approval Pop-Up
engine (`services/upload_preflight.py`).
"""

from __future__ import annotations

import ast
from pathlib import Path
import pytest

from services.upload_preflight import (
    _select_primary_and_fallback,
    auto_configure_preflight_environment,
    build_upload_preflight_plan,
    execute_preflight_subsystem_action,
)


class _Actor:
    def __init__(self, username: str, role: str) -> None:
        self.id = 1
        self.username = username
        self.role = role


def _sample_profile(*, scanned_pages: int = 0, digital_pages: int = 5):
    return {
        "file_format": "pdf",
        "page_count": scanned_pages + digital_pages,
        "digital_pages": digital_pages,
        "scanned_pages": scanned_pages,
        "image_count": 3,
        "table_count": 2,
        "estimated_time_per_language": {"expected_seconds": 12.0},
    }


def test_preflight_steps_adapt_to_digital_vs_scanned_documents(tmp_path):
    user = _Actor("alice", "user")

    digital_plan = build_upload_preflight_plan(
        doc_profile=_sample_profile(scanned_pages=0, digital_pages=6),
        filename="history_book.pdf",
        source_lang="eng",
        target_langs=["hin"],
        current_user=user,
        models_root=tmp_path / "models",
        probe_ollama=False,
    )
    assert digital_plan["needs_ocr"] is False
    assert len(digital_plan["pipeline_steps"]) == 6
    assert "Native" in digital_plan["pipeline_steps"][1]["detail"] or "digital" in digital_plan["pipeline_steps"][1]["detail"].lower()

    scanned_plan = build_upload_preflight_plan(
        doc_profile=_sample_profile(scanned_pages=4, digital_pages=0),
        filename="scanned_fir.pdf",
        source_lang="eng",
        target_langs=["hin"],
        current_user=user,
        models_root=tmp_path / "models",
        probe_ollama=False,
    )
    assert scanned_plan["needs_ocr"] is True
    assert "OCR" in scanned_plan["pipeline_steps"][1]["title"]


def test_select_primary_and_fallback_picks_distinct_ready_models():
    catalog = [
        {"model_id": "sarvam_translate", "label": "Sarvam Translate", "ready": True},
        {"model_id": "indictrans2", "label": "IndicTrans2", "ready": True},
        {"model_id": "vak_translate", "label": "Vak Translate", "ready": False},
    ]
    sel = _select_primary_and_fallback(catalog)
    assert sel["primary"]["model_id"] == "indictrans2"
    assert sel["fallback"]["model_id"] == "sarvam_translate"
    assert len(sel["ready_models"]) == 2


def test_preflight_blocks_same_language_and_busy_vps_slot(tmp_path):
    user = _Actor("bob", "user")
    plan = build_upload_preflight_plan(
        doc_profile=_sample_profile(),
        filename="book.pdf",
        source_lang="hin",
        target_langs=["hin"],
        current_user=user,
        models_root=tmp_path / "models",
        can_submit_job=False,
        active_jobs_count=1,
        probe_ollama=False,
    )
    assert plan["config_ready"] is False
    assert any("target language" in b.lower() for b in plan["blocking_issues"])
    assert any("already running" in b.lower() for b in plan["blocking_issues"])


def test_rbac_blocks_non_admin_from_starting_or_stopping_ollama():
    user = _Actor("alice", "user")
    with pytest.raises(PermissionError, match="403 Forbidden"):
        execute_preflight_subsystem_action("start_ollama", actor=user)
    with pytest.raises(PermissionError, match="403 Forbidden"):
        execute_preflight_subsystem_action("stop_ollama", actor=user)

    # Unloading RAM slot is safe for any authenticated user
    res = execute_preflight_subsystem_action("unload_ram", actor=user)
    assert res["ok"] is True


def test_auto_configure_runs_safely_offline(tmp_path):
    user = _Actor("alice", "user")
    plan = build_upload_preflight_plan(
        doc_profile=_sample_profile(),
        filename="book.pdf",
        source_lang="eng",
        target_langs=["hin"],
        current_user=user,
        models_root=tmp_path / "models",
        probe_ollama=False,
    )
    res = auto_configure_preflight_environment(plan, actor=user)
    assert res["ok"] is True
    assert len(res["actions"]) >= 1


def test_empty_or_metadata_only_indictrans_dir_is_not_marked_downloaded(tmp_path):
    """Regression: a 0.0 MB folder with only README/.cache must NOT be marked downloaded."""
    from services.translation_models import _check_indictrans2_disk

    empty_dir = tmp_path / "indictrans2-1b" / "en-indic"
    empty_dir.mkdir(parents=True)
    (empty_dir / "README.md").write_text("incomplete download", encoding="utf-8")

    res_bad = _check_indictrans2_disk("eng", "hin", models_root=tmp_path, subdir="indictrans2-1b")
    assert res_bad["downloaded"] is False
    assert res_bad["disk_status"] == "not_downloaded"

    # Once real weights + config exist, it must be recognized (assuming packages or checking installed_directions)
    (empty_dir / "model.safetensors").write_bytes(b"weights")
    (empty_dir / "config.json").write_text("{}", encoding="utf-8")
    res_good = _check_indictrans2_disk("eng", "hin", models_root=tmp_path, subdir="indictrans2-1b")
    assert "en-indic" in res_good["installed_directions"]


def test_capacity_advisor_computes_optimal_heavy_and_overloaded_batches():
    from services.upload_preflight import (
        compute_system_capacity_recommendation,
        detect_host_capacity,
    )

    live_cap = detect_host_capacity()
    assert live_cap["cpu_cores"] >= 1
    assert live_cap["total_ram_gb"] > 0

    vps_4gb = {
        "cpu_cores": 2,
        "total_ram_gb": 4.0,
        "available_ram_gb": 2.2,
        "swap_gb": 4.0,
        "tier_key": "vps_4gb",
        "tier_label": "CPU VPS (4.0 GB RAM · 4.0 GB Swap · 2 vCPU)",
    }

    # Optimal single book x 1 language
    opt = compute_system_capacity_recommendation(
        num_books=1, total_pages=20, num_languages=1, max_workers=2, host_capacity=vps_4gb
    )
    assert opt["load_level"] == "optimal"
    assert opt["conversion_units"] == 1
    assert opt["optimum_workers"] == 2

    # Heavy multi-book x multi-language batch
    heavy = compute_system_capacity_recommendation(
        num_books=3, total_pages=30, num_languages=3, max_workers=4, host_capacity=vps_4gb
    )
    assert heavy["load_level"] == "heavy"
    assert heavy["conversion_units"] == 9
    assert heavy["total_page_passes"] == 90
    assert "Sequential" in heavy["effects"]["execution_strategy"]
    assert any("Worker Tuning" in r for r in heavy["recommendations"])

    # Overloaded massive batch on 4 GB VPS
    over = compute_system_capacity_recommendation(
        num_books=4, total_pages=120, num_languages=4, max_workers=4, host_capacity=vps_4gb
    )
    assert over["load_level"] == "overloaded"
    assert over["recommended_quality_mode"] == "fast_draft"


def test_upload_preflight_modules_are_headless():
    for rel in ("services/upload_preflight.py", "services/upload_preflight_ui.py"):
        tree = ast.parse(Path(rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("PySide6", "ui."))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith(("PySide6", "ui."))
