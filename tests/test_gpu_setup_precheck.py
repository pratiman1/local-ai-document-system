"""Missing H100 settings must be reported before a job starts, without blocking jobs that run locally."""

from __future__ import annotations

import pytest

from services import gpu_ephemeral_orchestrator as orch
from services.job_recovery_engine import classify_failure_for_user


@pytest.fixture
def controller_without_settings(monkeypatch):
    monkeypatch.setenv("LOCALAI_NODE_ROLE", "controller_studio_hub")
    monkeypatch.setenv("LOCALAI_NODE1_DROPLET_ID", "100000001")
    monkeypatch.delenv("LOCALAI_EPHEMERAL_GPU_ENABLED", raising=False)
    monkeypatch.delenv("LOCALAI_FLEET_SSH_KEY_IDS", raising=False)
    monkeypatch.setattr(orch, "DEFAULT_H100_SNAPSHOT_NAME", "")


def _problem(pages: int = 248, token: bool = True, force_gpu: bool = False) -> str:
    return orch.ephemeral_gpu_setup_problem(
        total_pages=pages,
        has_do_token=lambda: token,
        force_gpu=force_gpu,
    )


def test_missing_settings_are_named(controller_without_settings):
    message = _problem()
    assert "LOCALAI_H100_SNAPSHOT_NAME" in message
    assert "LOCALAI_FLEET_SSH_KEY_IDS" in message


def test_force_gpu_h100_choice_blocks_even_small_job_when_settings_missing(controller_without_settings):
    message = _problem(pages=2, force_gpu=True)
    assert "GPU setup is incomplete" in message
    assert "LOCALAI_H100_SNAPSHOT_NAME" in message


def test_complete_settings_are_not_blocked(controller_without_settings, monkeypatch):
    monkeypatch.setattr(orch, "DEFAULT_H100_SNAPSHOT_NAME", "snapshots-test")
    monkeypatch.setenv("LOCALAI_FLEET_SSH_KEY_IDS", "12345")
    assert _problem() == ""


def test_jobs_that_run_locally_are_not_blocked(controller_without_settings, monkeypatch):
    assert _problem(pages=2) == ""
    assert _problem(token=False) == ""
    monkeypatch.setenv("LOCALAI_EPHEMERAL_GPU_ENABLED", "false")
    assert _problem() == ""
    monkeypatch.delenv("LOCALAI_EPHEMERAL_GPU_ENABLED")
    monkeypatch.delenv("LOCALAI_NODE1_DROPLET_ID")
    assert _problem() == ""


def test_recovery_advice_does_not_suggest_a_plain_retry(controller_without_settings):
    advice = classify_failure_for_user(error_message=_problem(), failed_page=1, total_pages=248)
    assert "administrator" in advice["recommended_fix"]


def test_pipeline_refuses_before_recording_a_job(controller_without_settings, monkeypatch, tmp_path):
    import pymupdf

    import web_app
    from services import runtime_secrets
    from services.storage_manager import StorageManager
    from services.tenant_context import create_verified_context_issuer

    class _FakeVault:
        def get_internal_record(self, name):
            return {"value": "dop_v1_fake"}

    class _FakeSecrets:
        vault = _FakeVault()

    monkeypatch.setattr(runtime_secrets, "get_runtime_secrets_service", lambda: _FakeSecrets())
    doc = pymupdf.open()
    for _ in range(3):
        doc.new_page()

    class _NoJobs:
        def __getattr__(self, name):
            raise AssertionError(f"auth_db.{name} must not be called")

    with pytest.raises(ValueError, match="GPU setup is incomplete"):
        web_app.run_multilang_processing_stages(
            file_bytes=doc.tobytes(),
            original_filename="book.pdf",
            source_lang="eng",
            target_langs=["hin"],
            force_ephemeral_gpu=True,
            ctx=create_verified_context_issuer("test_gpu_precheck").issue(tenant_id="ten_pre", user_id="usr_1", job_id="job_pre_1"),
            storage_manager=StorageManager(base_dir=tmp_path),
            auth_db=_NoJobs(),
        )
