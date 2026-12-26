"""The admin tabs still draw when the job bar shows an earlier job."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pytest
from streamlit.testing.v1 import AppTest

from services.auth_db import AuthDatabase
from services.background_job_runner import get_default_background_job_runner


@pytest.mark.parametrize("tab, heading", [
    ("threads", "Live Worker Threads"),
    ("gov", "Admin Governance & System Controls"),
])
def test_an_admin_tab_draws_under_a_failed_job(tmp_path, monkeypatch, tab, heading):
    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    monkeypatch.setenv("LOCALAI_AUTH_DB_PATH", str(tmp_path / "auth.db"))
    monkeypatch.setenv("LOCALAI_STORAGE_ROOT", str(tmp_path / "storage"))
    db = AuthDatabase(tmp_path / "auth.db")
    user = db.register_user(username="root_admin", email="root@example.com", password="Str0ng-Secret-77")
    runner = get_default_background_job_runner()
    runner.set_access_check(None)

    token = db.create_session(user)

    def open_tab(name):
        app = AppTest.from_file(os.path.join(_REPO_ROOT, "web_app.py"), default_timeout=60)
        app.session_state["auth_session_token"] = token
        app.session_state["active_main_tab"] = name
        app.run()
        assert not app.exception
        return app

    open_tab("translate")  # the app attaches the job store on its first run

    def fail(**_kwargs):
        raise RuntimeError("no usable translation")

    job_id = runner.start_job(
        tenant_id=user.tenant_id, user_id=user.user_id, original_filename="book.pdf", source_lang="eng",
        target_langs=["hin"], runner_fn=fail, runner_kwargs={},
    )
    job_id = job_id if isinstance(job_id, str) else job_id["job_id"]
    for _ in range(300):
        jobs = {job["job_id"]: str(job["status"]).lower() for job in runner.list_jobs(user.tenant_id, user_id=user.user_id)}
        if jobs.get(job_id) == "failed":
            break
        time.sleep(0.1)
    assert jobs.get(job_id) == "failed"

    app = open_tab(tab)
    runner.set_access_check(None)

    assert any(button.label.startswith("▶️") or "Dismiss" in button.label for button in app.button), "the job bar is not shown"
    assert any(heading in item.value for item in app.subheader)
