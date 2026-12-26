"""
tests/test_runtime_incident_store.py
------------------------------------
100% offline tests for Layer 2 RuntimeIncidentStore:
  - Secret redaction (hf_..., sk-..., dop_v1_..., Bearer tokens)
  - Deduplication & occurrence counting
  - Suggested auto-fix classification
  - Resolve & clear lifecycle
"""

from __future__ import annotations

from pathlib import Path

from services.runtime_incident_store import (
    RuntimeIncidentStore,
    record_runtime_incident,
    sanitize_incident_message,
    suggest_fix_for_exception,
)


def test_secret_redaction_strips_all_tokens():
    raw = "Failed with hf_AbCdEfGhIjKlMnOpQrSt and sk-proj1234567890abcdef and dop_v1_abcdef1234567890"
    clean = sanitize_incident_message(raw)
    assert "hf_AbCd" not in clean
    assert "sk-proj" not in clean
    assert "dop_v1_" not in clean
    assert "[REDACTED]" in clean


def test_incident_store_deduplicates_resolves_and_clears(tmp_path: Path):
    store = RuntimeIncidentStore(db_path=tmp_path / "incidents.db")

    r1 = record_runtime_incident(
        "services.upload_preflight",
        "auto_configure",
        AttributeError("'ModelMemoryManager' object has no attribute 'unload_active'"),
        context="token=hf_SecretToken123456789",
        severity="error",
        store=store,
    )
    assert r1 is not None
    assert r1["occurrence_count"] == 1
    assert "hf_Secret" not in r1["context"]
    assert "code_self_audit" in r1["suggested_fix"]

    # Second identical occurrence increments count rather than creating duplicate rows
    r2 = record_runtime_incident(
        "services.upload_preflight",
        "auto_configure",
        AttributeError("'ModelMemoryManager' object has no attribute 'unload_active'"),
        severity="error",
        store=store,
    )
    assert r2 is not None
    assert r2["id"] == r1["id"]
    assert r2["occurrence_count"] == 2

    summary = store.get_summary()
    assert summary["open_incidents"] == 1
    assert summary["open_occurrences"] == 2

    assert store.resolve_incident(r1["id"]) is True
    assert store.get_summary()["open_incidents"] == 0
    assert store.get_summary()["resolved_incidents"] == 1

    removed = store.clear_incidents(resolved_only=True)
    assert removed == 1
    assert store.list_incidents(include_resolved=True) == []


def test_a_debug_note_is_kept_but_is_not_an_open_incident(tmp_path: Path):
    store = RuntimeIncidentStore(db_path=tmp_path / "incidents.db")
    record_runtime_incident("gpu", "status_look", TimeoutError("slow"), severity="debug", store=store)
    record_runtime_incident("exporter", "save", ValueError("lost page"), severity="error", store=store)
    record_runtime_incident("exporter", "draw", ValueError("odd"), severity="unknown word", store=store)

    summary = store.get_summary()
    assert (summary["open_incidents"], summary["open_occurrences"], summary["minor_notes"]) == (2, 2, 1)
    assert [r["severity"] for r in store.list_incidents()] == ["warning", "error"]
    notes = store.list_minor_notes()
    assert [(r["function_name"], r["severity"]) for r in notes] == [("status_look", "debug")]
    assert len(store.list_incidents(include_resolved=True)) == 3

    assert store.resolve_incident(notes[0]["id"]) is True
    assert store.get_summary()["minor_notes"] == 0


def test_a_note_stored_as_a_warning_earlier_becomes_a_note_when_it_happens_again(tmp_path: Path):
    store = RuntimeIncidentStore(db_path=tmp_path / "incidents.db")
    record_runtime_incident("gpu", "status_look", TimeoutError("slow"), severity="warning", store=store)
    record_runtime_incident("gpu", "status_look", TimeoutError("slow"), severity="debug", store=store)
    assert store.get_summary()["open_incidents"] == 0
    assert store.list_minor_notes()[0]["occurrence_count"] == 2


def test_suggested_fixes_cover_key_error_classes():
    assert "Access Keys" in suggest_fix_for_exception("HTTPError", "HTTP 403 unauthorized budget exceeded")
    assert "Ollama" in suggest_fix_for_exception("ConnectionError", "Connection refused 127.0.0.1:11434")
    assert "Spaces" in suggest_fix_for_exception("RuntimeError", "S3 bucket NoSuchKey", "spaces_storage")
