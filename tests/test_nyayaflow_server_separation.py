"""The NyayaFlow server has a page limit and the controller sends it no documents."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from services.page_limit import split_by_page_limit, upload_page_limit


def _file(name: str) -> SimpleNamespace:
    return SimpleNamespace(name=name, getvalue=lambda: b"x")


def test_only_documents_within_the_limit_are_accepted(monkeypatch) -> None:
    monkeypatch.setenv("LOCALAI_MAX_PAGES", "10")
    pages = {"ten.pdf": 10, "eleven.pdf": 11}
    allowed, refused = split_by_page_limit(
        [_file("ten.pdf"), _file("eleven.pdf"), _file("broken.pdf")],
        upload_page_limit(),
        lambda _b, name: {"page_count": pages[name]},
    )
    assert [f.name for f in allowed] == ["ten.pdf"]
    assert refused == [("eleven.pdf", 11), ("broken.pdf", 0)]


def test_no_limit_unless_configured(monkeypatch) -> None:
    monkeypatch.delenv("LOCALAI_MAX_PAGES", raising=False)
    assert upload_page_limit() is None


def test_dedicated_server_is_started_with_the_limit() -> None:
    src = Path("services/nyayaflow_fleet_controller.py").read_text(encoding="utf-8")
    assert 'Environment="LOCALAI_MAX_PAGES=10"' in src


def test_send_entry_points_are_off_on_the_controller() -> None:
    src = Path("web_app.py").read_text(encoding="utf-8")
    assert "nyayaflow_sends = nyayaflow_enabled and not _nf_is_separate_server()" in src
    assert "if nyayaflow_enabled:\n                    " not in src.replace("\r", "")[src.index("Step 3 — First-Time-Right"):]
