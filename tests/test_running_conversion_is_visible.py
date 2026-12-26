"""The progress of a running conversion is shown on every tab, whatever other work was started after it."""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pytest
from streamlit.testing.v1 import AppTest

import web_app
from services.auth_db import AuthDatabase
from services.background_job_runner import get_default_background_job_runner

BOOK = "running-book.pdf"
MESSAGE = "Language 1 of 1: Hindi — Stage 2 of 5: Language Conversion — page 314 of 328"


def _job(name, status, module="translator", job_type="document_translation"):
    return {"job_id": name, "status": status, "module": module, "job_type": job_type}


@pytest.mark.parametrize("jobs, shown", [
    ([_job("polish", "completed", "studio_proofread"), _job("book", "running")], "book"),
    ([_job("polish", "running", "studio_proofread"), _job("book", "running")], "book"),
    ([_job("next", "queued"), _job("book", "running")], "book"),
    ([_job("failed", "failed"), _job("book", "paused")], "book"),
    ([_job("new", "completed"), _job("old", "completed")], "new"),
    ([_job("polish", "completed", job_type="studio_all4")], None),
    ([], None),
])
def test_the_conversion_at_work_is_the_one_shown(jobs, shown):
    assert (web_app._conversion_to_show(jobs) or {}).get("job_id") == shown


@pytest.fixture()
def server(tmp_path, monkeypatch):
    """The whole app with one user; the tests start its jobs."""
    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    monkeypatch.setenv("LOCALAI_AUTH_DB_PATH", str(tmp_path / "auth.db"))
    monkeypatch.setenv("LOCALAI_STORAGE_ROOT", str(tmp_path / "storage"))
    db = AuthDatabase(tmp_path / "auth.db")
    user = db.register_user(username="root_admin", email="root@example.com", password="Str0ng-Secret-77")
    runner, end, begun = get_default_background_job_runner(), threading.Event(), threading.Event()

    def convert(*, event_cb, **_kwargs):
        event_cb(web_app.PipelineProgressEvent(kind="progress", fraction=0.78, message=MESSAGE, stage_num=2, stage_total=5))
        begun.set()
        end.wait(120)
        return {}

    def polish(*, event_cb, **_kwargs):
        return {"pages": [{"page_number": 1, "original_text": "One.", "translated_text": "एक।"}], "target_lang": "hin"}

    def start(name, work, **kind):
        return runner.start_job(
            tenant_id=user.tenant_id, user_id=user.user_id, original_filename=name, source_lang="eng",
            target_langs=["hin"], runner_fn=work, runner_kwargs={}, **kind,
        )

    yield SimpleNamespace(db=db, user=user, runner=runner, start=start, polish=polish, convert=convert, begun=begun)
    end.set()
    for job in runner.list_jobs(user.tenant_id, user_id=user.user_id):
        runner.cancel_job(user.tenant_id, job["job_id"], user_id=user.user_id)
    runner.set_access_check(None)


def _open(server, tab):
    app = AppTest.from_file(os.path.join(_REPO_ROOT, "web_app.py"), default_timeout=180)
    app.session_state["auth_session_token"] = server.db.create_session(server.user)
    app.session_state["active_main_tab"] = tab
    app.run()
    assert not app.exception
    return app


def _seen(app):
    kinds = ("markdown", "info", "caption", "warning", "success")
    return "\n".join(str(e.value) for kind in kinds for e in getattr(app, kind))


@pytest.mark.parametrize("tab", ["translate", "word", "books", "history"])
def test_progress_is_on_every_tab(server, tab):
    server.start(BOOK, server.convert)
    assert server.begun.wait(20)
    server.start("polished-book.pdf", server.polish, module="studio_proofread", job_type="studio_all4")
    app = _open(server, tab)
    text = _seen(app)
    assert BOOK in text and "78%" in text
    assert "0 page(s)" not in text


def test_studio_work_alone_is_shown_on_the_translate_tab(server):
    server.start(BOOK, server.convert, module="studio_proofread", job_type="studio_all4")
    assert server.begun.wait(20)
    job = server.runner.list_jobs(server.user.tenant_id, user_id=server.user.user_id)[0]
    assert web_app._is_studio_job(job)
    text = _seen(_open(server, "translate"))
    assert BOOK in text and "78%" in text
    assert "Live Conversion Workflow" not in text


def test_finished_work_stands_below_the_running_conversion(server):
    server.start("polished-book.pdf", server.polish, module="studio_proofread", job_type="studio_all4")
    server.start(BOOK, server.convert)
    assert server.begun.wait(20)
    text = _seen(_open(server, "translate"))
    assert "AI work in the Page Editing Studio" in text and "studio_proofread" not in text
    assert text.index("Live Conversion Workflow") < text.index("Completed While You Were Away")
