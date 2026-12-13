"""
tests/test_history_recovery.py
------------------------------
100% offline unit tests for services/history_recovery.py:
  - Failure category classification & remediation plans
  - Source Book metadata enrichment + checkpoint cursor math
  - Headless AST guard (zero PySide6 / ui imports)
"""

from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import patch

from services.history_recovery import (
    diagnose_job_failure_and_remediation,
    enrich_history_jobs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _fake_ready_models(*_args, **_kwargs):
    return [
        {
            "model_id": "indictrans2",
            "label": "IndicTrans2 200M (AI4Bharat Fast Draft)",
            "ready": True,
        }
    ]


def _fake_no_ready_models(*_args, **_kwargs):
    return [
        {
            "model_id": "indictrans2",
            "label": "IndicTrans2 200M",
            "ready": False,
        }
    ]


def test_healthy_jobs_need_no_recovery():
    with patch("services.history_recovery.list_available_translation_models", _fake_ready_models):
        for status in ("completed", "running", "queued"):
            diag = diagnose_job_failure_and_remediation(
                {"id": "j1", "status": status, "source_lang": "eng", "target_lang": "hin", "page_count": 10},
                preserved_pages_count=10,
            )
            assert diag["needs_recovery"] is False
            assert diag["category"] == "healthy"
            assert diag["primary_cta_action"] == "none"


def test_model_missing_with_ready_fallback_suggests_switch():
    with patch("services.history_recovery.list_available_translation_models", _fake_ready_models):
        diag = diagnose_job_failure_and_remediation(
            {
                "id": "j2",
                "status": "failed",
                "original_filename": "648-757.pdf",
                "source_lang": "eng",
                "target_lang": "hin",
                "error_message": "English to Hindi offline translation model is not installed.",
            }
        )
    assert diag["needs_recovery"] is True
    assert diag["category"] == "model_missing"
    assert diag["recommended_model_id"] == "indictrans2"
    assert diag["primary_cta_action"] == "retrieve_with_model"
    assert diag["needs_admin_vault"] is False
    assert len(diag["remediation_steps"]) >= 2


def test_model_missing_without_ready_fallback_routes_to_admin():
    with patch("services.history_recovery.list_available_translation_models", _fake_no_ready_models):
        diag = diagnose_job_failure_and_remediation(
            {
                "id": "j3",
                "status": "failed",
                "original_filename": "648-757.pdf",
                "source_lang": "eng",
                "target_lang": "hin",
                "error_message": "Model weights not downloaded on disk.",
            }
        )
    assert diag["needs_recovery"] is True
    assert diag["category"] == "model_missing"
    assert diag["recommended_model_id"] == ""
    assert diag["primary_cta_action"] == "open_admin"
    assert diag["needs_admin_vault"] is True


def test_ai_budget_or_auth_category():
    with patch("services.history_recovery.list_available_translation_models", _fake_ready_models):
        diag = diagnose_job_failure_and_remediation(
            {
                "id": "j4",
                "status": "failed",
                "source_lang": "eng",
                "target_lang": "hin",
                "error_message": "DO Inference HTTP 403 unauthorized / monthly budget exceeded",
            }
        )
    assert diag["needs_recovery"] is True
    assert diag["category"] == "ai_budget_or_auth"
    assert diag["needs_admin_vault"] is True
    assert diag["primary_cta_action"] == "retrieve_with_model"


def test_memory_or_timeout_category_preserves_cursor():
    with patch("services.history_recovery.list_available_translation_models", _fake_ready_models):
        diag = diagnose_job_failure_and_remediation(
            {
                "id": "j5",
                "status": "interrupted",
                "source_lang": "eng",
                "target_lang": "hin",
                "page_count": 50,
                "error_message": "Worker killed due to OOM / server restarted",
            },
            durable_row={"completed_units": 18, "total_units": 50, "current_stage_label": "Stage 2: Translating"},
            preserved_pages_count=20,
        )
    assert diag["needs_recovery"] is True
    assert diag["category"] == "memory_or_timeout"
    assert diag["preserved_pages_count"] == 20
    assert diag["resume_from_page"] == 21
    assert diag["primary_cta_action"] == "retrieve_resume"
    assert "Page 21" in diag["primary_cta_label"]


def test_ocr_or_input_category():
    with patch("services.history_recovery.list_available_translation_models", _fake_ready_models):
        diag = diagnose_job_failure_and_remediation(
            {
                "id": "j6",
                "status": "failed",
                "source_lang": "eng",
                "target_lang": "hin",
                "error_message": "Tesseract OCR binary failed on scanned PDF",
            }
        )
    assert diag["needs_recovery"] is True
    assert diag["category"] == "ocr_or_input"
    assert diag["resume_from_page"] == 1
    assert diag["needs_admin_vault"] is True


def test_cancelled_partial_category():
    with patch("services.history_recovery.list_available_translation_models", _fake_ready_models):
        diag = diagnose_job_failure_and_remediation(
            {
                "id": "j7",
                "status": "cancelled",
                "source_lang": "eng",
                "target_lang": "hin",
                "page_count": 12,
            },
            preserved_pages_count=5,
        )
    assert diag["needs_recovery"] is True
    assert diag["category"] == "cancelled_partial"
    assert diag["preserved_pages_count"] == 5
    assert diag["resume_from_page"] == 6
    assert diag["primary_cta_action"] == "retrieve_resume"


def test_general_failure_fallback():
    with patch("services.history_recovery.list_available_translation_models", _fake_ready_models):
        diag = diagnose_job_failure_and_remediation(
            {
                "id": "j8",
                "status": "failed",
                "source_lang": "eng",
                "target_lang": "hin",
                "page_count": 8,
                "error_message": "Unexpected ValueError in layout serializer",
            },
            preserved_pages_count=3,
        )
    assert diag["needs_recovery"] is True
    assert diag["category"] == "general_failure"
    assert diag["preserved_pages_count"] == 3
    assert diag["resume_from_page"] == 4
    assert diag["primary_cta_action"] == "retrieve_resume"


def test_enrich_history_jobs_joins_source_durable_and_bg(tmp_path: Path):
    src_file = tmp_path / "Bhagavad_Gita.pdf"
    src_file.write_bytes(b"%PDF-1.4 fake")

    jobs = [
        {
            "id": "job_100",
            "original_filename": "Bhagavad_Gita.pdf",
            "status": "failed",
            "source_lang": "eng",
            "target_lang": "hin",
            "page_count": 40,
            "error_message": "Worker timed out on page 15",
        },
        {
            "id": "job_200",
            "original_filename": "Missing_Book.pdf",
            "status": "completed",
            "source_lang": "eng",
            "target_lang": "hin",
            "page_count": 10,
        },
    ]
    source_books = [
        {
            "original_filename": "Bhagavad_Gita.pdf",
            "title": "Bhagavad Gita",
            "author": "Vyasa",
            "isbn": "978-0-14-044918-1",
            "page_count": 40,
            "stored_path": str(src_file),
        }
    ]
    durable_jobs = [
        {
            "id": "job_100",
            "completed_units": 12,
            "total_units": 40,
            "current_stage_label": "Stage 2: Convert Language",
            "input_payload_path": str(src_file),
        }
    ]
    bg_jobs = [
        {
            "job_id": "job_100",
            "completed_pages_count": 14,
            "completed_page_numbers": list(range(1, 15)),
        }
    ]

    with patch("services.history_recovery.list_available_translation_models", _fake_ready_models):
        enriched = enrich_history_jobs(
            jobs,
            source_books=source_books,
            durable_jobs=durable_jobs,
            bg_jobs=bg_jobs,
        )

    assert len(enriched) == 2

    j1 = enriched[0]
    assert j1["source_book"]["title"] == "Bhagavad Gita"
    assert j1["source_book"]["author"] == "Vyasa"
    assert j1["source_available"] is True
    assert j1["source_file_path"] == str(src_file)
    assert j1["preserved_pages_count"] == 14
    assert j1["diagnosis"]["category"] == "memory_or_timeout"
    assert j1["diagnosis"]["resume_from_page"] == 15

    j2 = enriched[1]
    assert j2["source_book"] is None
    assert j2["source_available"] is False
    assert j2["source_file_path"] == ""
    assert j2["diagnosis"]["needs_recovery"] is False


def test_history_recovery_is_headless_pure_python():
    src = (REPO_ROOT / "services" / "history_recovery.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("PySide6"), f"Forbidden import: {alias.name}"
                assert alias.name != "ui" and not alias.name.startswith("ui."), f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("PySide6"), f"Forbidden import: {node.module}"
            assert node.module != "ui" and not node.module.startswith("ui."), f"Forbidden import: {node.module}"
