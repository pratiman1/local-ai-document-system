"""
Interlock: Streamlit raises if a widget's state is written after the widget has been drawn, which takes the whole page
down. A write to a widget key is allowed only in a callback, or earlier in the same function than the widget itself.
Anything else must queue the value (see ``_pending_selected_translation_model_id``) and rerun.
"""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {"tests", "tools", "venv", ".venv", ".git"}
STATEFUL = {
    "button", "checkbox", "toggle", "radio", "selectbox", "multiselect", "slider", "select_slider", "text_input",
    "number_input", "text_area", "date_input", "time_input", "color_picker", "pills", "segmented_control",
    "file_uploader", "data_editor",
}


def _is_session_state(node):
    return isinstance(node, ast.Attribute) and node.attr == "session_state"


def _written_keys(node):
    """(key, line) pairs for every way of writing a constant key into st.session_state."""
    if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
        for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
            if isinstance(target, ast.Subscript) and _is_session_state(target.value):
                if isinstance(target.slice, ast.Constant):
                    yield target.slice.value, node.lineno
            elif isinstance(target, ast.Attribute) and _is_session_state(target.value):
                yield target.attr, node.lineno
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr == "update" and _is_session_state(node.func.value):
            for keyword in node.keywords:
                yield keyword.arg, node.lineno


def violations(sources):
    """``sources`` maps file name to code. Returns 'file:line key' for each unsafe write."""
    widgets, writes = {}, []
    for name, code in sources.items():
        tree = ast.parse(code)
        in_callback = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.keyword) and node.arg in ("on_click", "on_change"):
                in_callback.update(id(child) for child in ast.walk(node.value))
        outer = {}
        for function in ast.walk(tree):
            if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for child in ast.walk(function):
                    outer.setdefault(id(child), function.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in STATEFUL:
                for keyword in node.keywords:
                    if keyword.arg == "key" and isinstance(keyword.value, ast.Constant):
                        widgets.setdefault(keyword.value.value, []).append((name, outer.get(id(node)), node.lineno))
            if id(node) not in in_callback:
                writes.extend((key, name, outer.get(id(node)), line) for key, line in _written_keys(node))
    return sorted(
        f"{name}:{line} {key}"
        for key, name, function, line in writes
        if any((name, function) != (w_name, w_function) or line > w_line for w_name, w_function, w_line in widgets.get(key, []))
    )


def _app_sources():
    return {
        str(path.relative_to(ROOT)): path.read_text(encoding="utf-8")
        for path in ROOT.rglob("*.py")
        if not SKIP_DIRS & set(path.relative_to(ROOT).parts)
    }


def test_no_code_writes_a_widget_value_after_the_widget_is_drawn():
    assert violations(_app_sources()) == []


def test_the_interlock_catches_the_crash_and_allows_the_safe_forms():
    crash = 'def page():\n    st.toggle("a", key="k")\n    st.session_state["k"] = False\n'
    elsewhere = 'def page():\n    st.toggle("a", key="k")\ndef tab():\n    st.session_state["k"] = False\n'
    before = 'def page():\n    st.session_state["k"] = False\n    st.toggle("a", key="k")\n'
    callback = 'def page():\n    st.toggle("a", key="k")\n    st.button("c", on_click=lambda: st.session_state.update(k=False))\n'
    assert violations({"a.py": crash}) == ["a.py:3 k"]
    assert violations({"a.py": elsewhere}) == ["a.py:4 k"]
    assert violations({"a.py": before}) == [] and violations({"a.py": callback}) == []


def test_apply_selected_model_in_admin_renders_without_an_error(tmp_path, monkeypatch):
    pytest.importorskip("resource")  # the app is Linux-only; CI runs this
    from streamlit.testing.v1 import AppTest

    password = "Interlock-Test-1"
    for name, value in {
        "LOCALAI_STORAGE_ROOT": str(tmp_path / "storage"),
        "LOCALAI_AUTH_DB_PATH": str(tmp_path / "storage" / "auth.db"),
        "LOCALAI_SKIP_STARTUP_SELF_HEAL": "1",
        "LOCALAI_AUTO_DOWNLOAD_MODELS": "0",
        "LOCALAI_ADMIN_USERNAME": "interlockadmin",
        "LOCALAI_ADMIN_EMAIL": "interlock@example.test",
        "LOCALAI_ADMIN_PASSWORD": password,
        "LOCALAI_ADMIN_FULL_NAME": "Interlock Admin",
    }.items():
        monkeypatch.setenv(name, value)

    app = AppTest.from_file(str(ROOT / "web_app.py"), default_timeout=60).run()
    if len(app.text_input) == 2:
        app.text_input[0].input("interlockadmin")
        app.text_input[1].input(password)
        app.button(key="FormSubmitter:login_form-Sign In").click().run()
    app.radio(key="active_main_tab").set_value("gov").run()
    app.button(key="gov_apply_model_btn").click().run()

    shown = [e.value for e in app.error if "Something went wrong" in e.value] + [e.value for e in app.exception]
    assert shown == []
    assert app.session_state["sidebar_auto_select_model"] is False
