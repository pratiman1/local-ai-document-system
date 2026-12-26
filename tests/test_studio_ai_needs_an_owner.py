"""Studio AI runs in a background thread: its calls belong to the job's owner, and a run without any answer fails."""

import time
from types import SimpleNamespace

import pytest

from services import local_ai_formatter, runtime_secrets, studio_background_pipeline
from services.ai_usage_ledger import get_current_ai_actor, register_actor_resolver, set_current_ai_actor
from services.background_job_runner import BackgroundJobRunner
from services.durable_job_store import DurableJobStore, PublishGateBlockedError
from services.humanizer_engine import polish_editorial_blocks_batch
from services.studio_background_pipeline import launch_studio_ai_background_job
from services.thread_manager import ThreadMonitorRegistry

OWNER = {"tenant_id": "tenant-a", "user_id": "user-a"}


@pytest.fixture(autouse=True)
def nobody_signed_in():
    set_current_ai_actor(None)
    yield
    set_current_ai_actor(None)
    register_actor_resolver(None)


def _finished(runner, job_id):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        job = runner.get_job(OWNER["tenant_id"], job_id, user_id=OWNER["user_id"])
        if job["status"] in ("completed", "failed"):
            return job
        time.sleep(0.02)
    raise AssertionError("the job did not end")


def _run_studio(tmp_path, transport_fn):
    runner = BackgroundJobRunner(store_dir=tmp_path / "store")
    pages = [
        {"page_number": n, "original_text": f"The river is wide {n}.", "translated_text": f"नदी चौड़ी है {n}।"}
        for n in (1, 2, 3)
    ]
    job_id = launch_studio_ai_background_job(
        bg_runner=runner,
        thread_registry=ThreadMonitorRegistry(),
        **OWNER,
        active_bundle={"pages": pages, "target_lang": "hin"},
        action="humanize",
        transport_fn=transport_fn,
    )
    return _finished(runner, job_id)


def test_ai_calls_of_a_background_job_belong_to_its_owner(tmp_path):
    register_actor_resolver(lambda tenant, user: SimpleNamespace(username=f"{tenant}/{user}"))
    callers = []

    def answer(_payload):
        callers.append(get_current_ai_actor().username)
        return "नदी बहुत चौड़ी है।"

    assert _run_studio(tmp_path, answer)["status"] == "completed"
    assert callers == ["tenant-a/user-a"] * 3
    assert get_current_ai_actor() is None


def test_a_run_without_any_ai_answer_fails(tmp_path, monkeypatch):
    incidents = []
    monkeypatch.setattr(
        studio_background_pipeline, "record_runtime_incident", lambda *a, **k: incidents.append(a)
    )
    job = _run_studio(tmp_path, lambda _payload: "")
    assert job["status"] == "failed"
    assert "none of 3 requests" in job["message"]
    assert len(incidents) == 1


def test_a_run_with_one_answer_completes(tmp_path):
    answers = iter(["", "नदी बहुत चौड़ी है 2।", ""])
    assert _run_studio(tmp_path, lambda _payload: next(answers))["status"] == "completed"


def test_an_answer_of_the_ai_service_is_used(monkeypatch):
    reply = '[{"block_id": "b1", "polished_text": "नदी बहुत चौड़ी है।"}]'
    service = SimpleNamespace(call_active_ai_polisher=lambda **_kw: {"text": reply, "provider": "do_inference"})
    monkeypatch.setattr(runtime_secrets, "get_runtime_secrets_service", lambda: service)
    block = {"block_id": "b1", "source_text": "The river is very wide.", "raw_translated_text": "नदी चौड़ी है।"}
    done = polish_editorial_blocks_batch([block], source_lang="eng", target_lang="hin")
    assert done["blocks"][0]["polished_text"] == "नदी बहुत चौड़ी है।"


def test_a_used_up_monthly_budget_is_named_as_the_reason(monkeypatch):
    limit = "Monthly AI budget limit ($5.00) reached for `ann` (used $5.00). Contact Admin to increase your monthly budget."
    service = SimpleNamespace(
        get_do_inference_config=lambda: {"configured": True},
        resolve=lambda *_a, **_k: ("", ""),
        get_available_do_models=lambda: [],
        call_active_ai_polisher=lambda **_k: {
            "text": "", "used_fallback": True, "budget_blocked": True,
            "fallback_reason": f"{limit}; Local Ollama is stopped/offline",
        },
    )
    monkeypatch.setattr(runtime_secrets, "get_runtime_secrets_service", lambda: service)
    monkeypatch.setattr(local_ai_formatter, "get_configured_local_llm_url", lambda: "")
    text, reason = local_ai_formatter._call_local_chat_completion_with_reason(
        system_prompt="Polish.", user_prompt="text", model_name="some-model"
    )
    assert text is None and reason == f"cloud AI: {limit}"


@pytest.mark.parametrize(("pages_done", "allowed"), [(0, False), (1, True)])
def test_a_book_without_a_translated_page_cannot_be_approved(tmp_path, pages_done, allowed):
    store = DurableJobStore(db_path=tmp_path / "jobs.db", artifacts_root=tmp_path / "artifacts")
    row, _created = store.create_or_get_job(**OWNER, job_id="book", total_units=320)
    store.update_job_progress(row["id"], status="FAILED", completed_units=pages_done, error_details="page 278 came back empty")
    store.transition_to_needs_review(row["id"], partial_outcome=True)
    if allowed:
        assert store.approve_review_and_set_outcome(row["id"], approved_by="user-a")["status"] == "OUTCOME_READY"
    else:
        with pytest.raises(PublishGateBlockedError, match="no page of it has been translated"):
            store.approve_review_and_set_outcome(row["id"], approved_by="user-a")
