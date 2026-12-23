"""
tests/test_session_token_not_in_url.py
--------------------------------------
In server mode the session resume token must never be written to (or accepted from) the page URL: the
`localai_sid` cookie already restores sessions. Desktop mode keeps the URL fallback.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from web.session_persistence import url_resume_token_enabled

ROOT = Path(__file__).resolve().parent.parent
WEB_APP = (ROOT / "web_app.py").read_text(encoding="utf-8")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("APP_EXECUTION_MODE", raising=False)
    monkeypatch.delenv("LOCALAI_URL_RESUME_TOKEN", raising=False)


def test_server_mode_disables_url_token(monkeypatch):
    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    assert url_resume_token_enabled() is False


def test_desktop_mode_keeps_url_token():
    assert url_resume_token_enabled() is True


def test_explicit_override_wins_both_ways(monkeypatch):
    monkeypatch.setenv("APP_EXECUTION_MODE", "server")
    monkeypatch.setenv("LOCALAI_URL_RESUME_TOKEN", "1")
    assert url_resume_token_enabled() is True
    monkeypatch.setenv("APP_EXECUTION_MODE", "desktop")
    monkeypatch.setenv("LOCALAI_URL_RESUME_TOKEN", "0")
    assert url_resume_token_enabled() is False


def test_web_app_gates_issue_and_accept_and_strips_in_server_mode():
    # the only place a token is written into the URL must be behind the gate
    writes = [m.start() for m in re.finditer(r'st\.query_params\["sid"\]\s*=', WEB_APP)]
    assert len(writes) == 1
    guard_window = WEB_APP[max(0, writes[0] - 300):writes[0]]
    assert "_url_resume_ok" in guard_window
    # accepting a token from the URL must be behind the gate too
    accept = WEB_APP.index('_qp_sid = st.query_params.get("sid")')
    assert "_url_resume_ok" in WEB_APP[max(0, accept - 200):accept]
    # and a stale ?sid= is removed when the gate is closed
    assert "if not _url_resume_ok:" in WEB_APP


def test_cookie_restore_path_is_untouched():
    assert "extract_resumable_session_token(" in WEB_APP
    assert 'build_session_cookie_sync_html(action="set"' in WEB_APP
