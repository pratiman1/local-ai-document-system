"""
tests/test_p0_stability_fixes.py
--------------------------------
Regression tests for P0 Node 1 stability fixes:
  1. `render_html_iframe` uses `st.iframe` with `height=max(1, int(height))` and never passes `scrolling`.
  2. `render_html_iframe` falls back to `streamlit.components.v1.html` when `st.iframe` is absent.
  3. `_show_running_gate_check` exits the fragment via `st.rerun(scope="app")` and guards against re-looping.
  4. Static AST/source guard ensures zero deprecated `streamlit.components.v1.html(...)` calls remain outside
     `render_html_iframe`'s legacy fallback.
  5. `_render_background_conversion_banner` checks `may_run(..., "translator")` before mounting its polling
     fragment, and `_job_dock` calls `st.rerun(scope="app")` on revoked module access.
"""

from __future__ import annotations

import ast
import sys
import types
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.reconnect_manager import render_html_iframe
from web.guided_outcome_workspace import _show_running_gate_check


def test_render_html_iframe_uses_st_iframe_and_clamps_zero_height():
    calls = []

    class FakeSt:
        def iframe(self, src, **kwargs):
            calls.append((src, kwargs))

    st = FakeSt()
    render_html_iframe(st, "<html>ok</html>", height=0)
    render_html_iframe(st, "<html>preview</html>", height=560)

    assert len(calls) == 2
    assert calls[0] == ("<html>ok</html>", {"height": 1})
    assert calls[1] == ("<html>preview</html>", {"height": 560})
    for _src, kw in calls:
        assert "scrolling" not in kw
        assert kw["height"] >= 1


def test_render_html_iframe_falls_back_to_components_v1_html():
    calls = []

    class LegacySt:
        pass

    fake_v1 = types.ModuleType("streamlit.components.v1")
    fake_v1.html = lambda html, **kwargs: calls.append((html, kwargs))
    fake_components = types.ModuleType("streamlit.components")
    fake_components.v1 = fake_v1
    fake_streamlit = types.ModuleType("streamlit")
    fake_streamlit.components = fake_components

    with patch.dict(
        sys.modules,
        {
            "streamlit": fake_streamlit,
            "streamlit.components": fake_components,
            "streamlit.components.v1": fake_v1,
        },
    ):
        render_html_iframe(LegacySt(), "<div>watchdog</div>", height=0)
        render_html_iframe(LegacySt(), "<div>preview</div>", height=480)

    assert calls == [
        ("<div>watchdog</div>", {"height": 0, "scrolling": False}),
        ("<div>preview</div>", {"height": 480, "scrolling": True}),
    ]


def test_show_running_gate_check_exits_fragment_with_app_scope_and_no_loop():
    reruns = []
    infos = []

    class FakeSt:
        def __init__(self):
            self.session_state = {"gate_key": {"pending": True, "check": "/tmp/gate.json"}}

        def fragment(self, run_every=None):
            def wrap(fn):
                return fn

            return wrap

        def info(self, msg):
            infos.append(msg)

        def rerun(self, **kwargs):
            reruns.append(kwargs)

    fake_st = FakeSt()
    done_verdict = {"pending": False, "can_publish": True}

    with patch("services.gate_jobs.check_status", return_value=done_verdict):
        _show_running_gate_check(fake_st, "gate_key", "/tmp/gate.json")
        # Calling again with identical non-pending verdict must NOT trigger another rerun
        _show_running_gate_check(fake_st, "gate_key", "/tmp/gate.json")

    assert fake_st.session_state["gate_key"] == done_verdict
    assert reruns == [{"scope": "app"}]
    assert infos == []


def test_no_deprecated_components_v1_html_calls_remain():
    targets = [
        ROOT / "web_app.py",
        *sorted((ROOT / "web").glob("*.py")),
        *sorted((ROOT / "services").glob("*.py")),
    ]
    offenders = []
    for path in targets:
        src = path.read_text(encoding="utf-8")
        if "components.v1" not in src:
            continue
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "render_html_iframe":
                continue
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "streamlit.components.v1" and path.name != "studio_page_translation.py":
                        # Only render_html_iframe (legacy fallback) and studio_page_translation (declare_component) allowed
                        if path.name != "reconnect_manager.py":
                            offenders.append(f"{path.name}:{node.lineno}: import {alias.name}")
            if isinstance(node, ast.Attribute) and node.attr == "html":
                if path.name == "reconnect_manager.py":
                    continue
                val = node.value
                if isinstance(val, ast.Name) and "component" in val.id.lower():
                    offenders.append(f"{path.name}:{node.lineno}: {val.id}.html")
    assert offenders == [], f"Unexpected deprecated components.v1.html usage: {offenders}"


def test_banner_and_job_dock_fragment_rerun_guards():
    src = (ROOT / "web_app.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="web_app.py")

    banner_fn = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_render_background_conversion_banner"
    )
    live_poll_if = next(
        stmt
        for stmt in banner_fn.body
        if isinstance(stmt, ast.If)
        and any(
            isinstance(inner, ast.FunctionDef) and inner.name == "_live_poll_fragment"
            for inner in stmt.body
        )
    )
    guard_src = ast.unparse(live_poll_if.test)
    assert "may_run" in guard_src and "translator" in guard_src

    dock_fn = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_job_dock"
    )
    dock_src = ast.get_source_segment(src, dock_fn) or ""
    assert 'st.rerun(scope="app")' in dock_src
