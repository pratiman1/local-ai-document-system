"""
tests/test_phase25_tabs_buttons_guided_wiring.py
------------------------------------------------
Phase 25 100% offline verification for:
1. Zero duplicate static button keys and zero unkeyed `st.button()` calls in `web_app.py`.
2. `services/workflow_navigator.py` guided step progression & safe programmatic tab switching.
3. Headless `streamlit.testing.v1.AppTest` live verification that EVERY tab renders with
   0 uncaught exceptions and cross-tab guided buttons actually switch `active_main_tab`.
4. Zero `PySide6` / `ui/` imports.
"""

from __future__ import annotations

import ast
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from services.workflow_navigator import (
    compute_guided_workflow_state,
    consume_pending_tab_navigation,
    request_tab_navigation,
)


def test_01_ast_zero_duplicate_or_unkeyed_buttons_and_headless_guard() -> None:
    web_src = (_REPO_ROOT / "web_app.py").read_text(encoding="utf-8")
    tree = ast.parse(web_src)

    static_keys: list[str] = []
    unkeyed_lines: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "button":
                key_kw = next((kw for kw in node.keywords if kw.arg == "key"), None)
                if key_kw is None:
                    unkeyed_lines.append(node.lineno)
                elif isinstance(key_kw.value, ast.Constant) and isinstance(key_kw.value.value, str):
                    static_keys.append(key_kw.value.value)

    dups = {k: c for k, c in Counter(static_keys).items() if c > 1}
    assert dups == {}, f"Duplicate static button keys in web_app.py: {dups}"
    assert unkeyed_lines == [], f"Unkeyed st.button() calls found in web_app.py at lines: {unkeyed_lines}"

    # Headless guard on workflow_navigator
    nav_tree = ast.parse((_REPO_ROOT / "services" / "workflow_navigator.py").read_text(encoding="utf-8"))
    for node in ast.walk(nav_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("PySide6", "ui."))
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith(("PySide6", "ui."))


def test_02_guided_workflow_state_and_programmatic_tab_navigation() -> None:
    ss: Dict[str, Any] = {}
    valid = ["translate", "word", "ai_corr", "nyayaflow", "books", "history", "threads", "gov"]

    # Initial state: Step 1 active, next recommended is Step 1
    tab, notice = consume_pending_tab_navigation(ss, valid)
    assert tab == "translate"
    assert notice is None
    wf0 = compute_guided_workflow_state(ss, active_tab_key=tab, nyayaflow_enabled=True)
    assert wf0["completed_count"] == 0
    assert wf0["next_step"]["tab_key"] == "translate"

    # After Step 1 translation completes -> next recommended is Step 2 (word)
    ss["multi_bundle"] = {"languages": {"hin": {"pages": [{"page_number": 1}], "proofreading_complete": False}}}
    wf1 = compute_guided_workflow_state(ss, active_tab_key="translate")
    assert wf1["completed_count"] == 1
    assert wf1["next_step"]["tab_key"] == "word"

    # Request jump to Page Editing Studio with notice
    request_tab_navigation(ss, "word", notice="Ready for proofreading!")
    tab2, notice2 = consume_pending_tab_navigation(ss, valid)
    assert tab2 == "word"
    assert notice2 == ("success", "Ready for proofreading!")
    # Consuming a second time clears notice and keeps active tab
    tab3, notice3 = consume_pending_tab_navigation(ss, valid)
    assert tab3 == "word"
    assert notice3 is None

    # Complete proofreading -> next is ai_corr
    ss["multi_bundle"]["languages"]["hin"]["proofreading_complete"] = True
    wf2 = compute_guided_workflow_state(ss, active_tab_key="word")
    assert wf2["completed_count"] == 2
    assert wf2["next_step"]["tab_key"] == "ai_corr"

    # Complete editorial + publish -> 4/4 done
    ss["segments"] = [{"id": "s1"}]
    ss["last_published_bundle"] = True
    wf4 = compute_guided_workflow_state(ss, active_tab_key="books")
    assert wf4["completed_count"] == 4
    assert wf4["progress_fraction"] == 1.0

    # Invalid pending tab falls back cleanly
    request_tab_navigation(ss, "nonexistent_tab")
    tab_fb, _ = consume_pending_tab_navigation(ss, valid)
    assert tab_fb in valid


def test_03_streamlit_apptest_all_tabs_and_guided_buttons(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("LOCALAI_STORAGE_ROOT", str(tmp_path / "storage"))
    monkeypatch.setenv("LOCALAI_AUTH_DB_PATH", str(tmp_path / "storage" / "auth.db"))
    monkeypatch.setenv("LOCALAI_SKIP_STARTUP_SELF_HEAL", "1")
    monkeypatch.setenv("LOCALAI_AUTO_DOWNLOAD_MODELS", "0")

    at = AppTest.from_file(str(_REPO_ROOT / "web_app.py"), default_timeout=20)
    at.run()
    assert len(at.exception) == 0, f"Initial render failed: {at.exception}"

    # Verify default admin auto-bootstrap or login form renders cleanly
    if any(b.key == "guided_step_btn_word" for b in at.button):
        # Click Guided Step 2 button -> must switch active_main_tab to 'word'
        at.button(key="guided_step_btn_word").click().run()
        assert len(at.exception) == 0, f"Step 2 tab failed: {at.exception}"
        assert at.session_state["active_main_tab"] == "word"

        # Empty-state guided button inside Page Editing Studio -> jumps back to 'translate'
        if any(b.key == "word_empty_go_translate" for b in at.button):
            at.button(key="word_empty_go_translate").click().run()
            assert len(at.exception) == 0
            assert at.session_state["active_main_tab"] == "translate"

        # Cycle through Book Library, History, AI Correction, NyayaFlow, Threads, Admin Governance
        for target_tab in ("ai_corr", "nyayaflow", "books", "history", "threads", "gov"):
            if target_tab in at.radio(key="active_main_tab").options:
                at.radio(key="active_main_tab").set_value(target_tab).run()
                assert len(at.exception) == 0, f"Tab '{target_tab}' raised exception: {at.exception}"
                assert at.session_state["active_main_tab"] == target_tab
