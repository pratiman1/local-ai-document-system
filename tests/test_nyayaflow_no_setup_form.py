"""The NyayaFlow server is public behind `/nyayaflow/`: a visitor must not be able to create an account there."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from services.auth_db import AuthDatabase
from services.reconnect_manager import issue_nyayaflow_sso_token

WEB_APP = str(Path(__file__).resolve().parents[1] / "web_app.py")
NODE = "nyayaflow_dedicated"


@pytest.fixture
def server(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    monkeypatch.setenv("LOCALAI_AUTH_DB_PATH", str(tmp_path / "auth.db"))
    monkeypatch.setenv("LOCALAI_STORAGE_ROOT", str(tmp_path / "storage"))
    monkeypatch.setenv("GOOGLE_OAUTH_CLIENT_ID", "unit-test-client")
    monkeypatch.setenv("GOOGLE_OAUTH_CLIENT_SECRET", "unit-test-secret")
    monkeypatch.setenv("GOOGLE_OAUTH_REDIRECT_URI", "https://example.test/nyayaflow/")
    return AuthDatabase(tmp_path / "auth.db"), tmp_path / "storage"


def _open(monkeypatch, role: str, **query) -> AppTest:
    monkeypatch.setenv("LOCALAI_NODE_ROLE", role)
    app = AppTest.from_file(WEB_APP, default_timeout=180)
    for key, value in query.items():
        app.query_params[key] = value
    app.run()
    assert not app.exception
    return app


def _labels(app: AppTest) -> set:
    return {w.label for w in app.text_input} | {b.label for b in app.button}


def test_nyayaflow_server_without_accounts_offers_no_way_to_create_one(server, monkeypatch) -> None:
    db, _ = server
    app = _open(monkeypatch, NODE, code="forged-code", state="forged-state")

    assert _labels(app) == {"Username or Email", "Password", "Sign In"}
    assert any("main app" in i.value for i in app.info)
    assert not any("Google" in e.value for e in app.error), "the Google callback is not processed"
    assert not db.has_any_users()


def test_nyayaflow_server_ignores_a_register_view(server, monkeypatch) -> None:
    monkeypatch.setenv("LOCALAI_NODE_ROLE", NODE)
    app = AppTest.from_file(WEB_APP, default_timeout=180)
    app.session_state["auth_gate_view"] = "register"
    app.run()

    assert not app.exception
    assert _labels(app) == {"Username or Email", "Password", "Sign In"}


def test_main_app_sign_in_creates_the_account_on_an_empty_nyayaflow_server(server, monkeypatch) -> None:
    db, storage = server
    user = {
        "username": "advocate1",
        "email": "advocate1@example.com",
        "full_name": "Advocate One",
        "role": "admin",
        "tenant_id": "ten_0123456789abcdef",
    }
    token = issue_nyayaflow_sso_token(type("User", (), user)(), storage)
    app = _open(monkeypatch, NODE, nf_sso=token)

    assert db.has_any_users()
    assert "Username or Email" not in _labels(app)


def test_main_server_still_offers_first_admin_setup(server, monkeypatch) -> None:
    app = _open(monkeypatch, "controller_studio_hub")
    assert "Create Administrator & Sign In" in _labels(app)
