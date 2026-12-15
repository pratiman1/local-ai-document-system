"""
tests/test_code_self_audit.py
-----------------------------
Permanent pre-push self-audit gate enforcing zero duplicate Streamlit widget keys,
zero broken cross-module service calls, zero shadowed defs, zero bare excepts,
zero unguarded PySide6/ui imports, and silent-exception debt budget discipline.
"""

from __future__ import annotations

from pathlib import Path

from services.code_self_audit import (
    find_broken_service_method_calls,
    find_duplicate_literal_widget_keys,
    run_code_self_audit,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_repo_passes_full_code_self_audit():
    rep = run_code_self_audit(REPO_ROOT)
    assert rep["syntax_errors"] == []
    assert rep["duplicate_widget_keys"] == []
    assert rep["broken_service_calls"] == []
    assert rep["shadowed_defs"] == []
    assert rep["bare_excepts"] == []
    assert rep["unguarded_desktop_imports"] == []
    assert rep["silent_except_total"] <= rep["silent_except_budget_max"]
    assert rep["ok"] is True


def test_auditor_catches_duplicate_widget_keys():
    sample = (
        'import streamlit as st\n'
        'st.text_input("A", key="dup_key")\n'
        'st.text_input("B", key="dup_key")\n'
    )
    dups = find_duplicate_literal_widget_keys(sample, filename="sample.py")
    assert len(dups) == 1
    assert dups[0]["key"] == "dup_key"
    assert dups[0]["lines"] == [2, 3]


def test_auditor_catches_nonexistent_service_method_call():
    sample = "model_mgr.nonexistent_unload_method()\n"
    broken = find_broken_service_method_calls(
        sample,
        filename="caller.py",
        var_to_members={"model_mgr": ("ModelMemoryManager", {"unload_active_model", "load_model_into_memory"})},
    )
    assert len(broken) == 1
    assert broken[0]["missing_method"] == "nonexistent_unload_method"
    assert broken[0]["class"] == "ModelMemoryManager"
