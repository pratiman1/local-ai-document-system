"""A saved translation sent from the library or a finished job must really reach a case."""

from __future__ import annotations

from pathlib import Path

from nyayaflow import pending_import
from nyayaflow.ui import get_tenant_nyayaflow_services

_BUNDLE = {
    "original_filename": "fir_translation.pdf",
    "source_lang": "hin",
    "target_lang": "eng",
    "input_pdf_path": "",
    "exact_copy_artifact": {},
    "pages": [{"page_number": 1, "original_text": "", "translated_text": "FIR registered on 12/03/2025."}],
}


def test_confirmed_import_stores_the_document_in_a_new_case(tmp_path: Path) -> None:
    res = pending_import.add_to_case(
        _BUNDLE,
        matter_id="__new__",
        new_title="State v. A",
        tenant_id="t1",
        user_id="u1",
        storage_root=tmp_path,
        auth_db=None,
    )

    db, _ = get_tenant_nyayaflow_services(tmp_path, "t1")
    docs = db.list_evidence_documents("t1", res["matter_id"])
    assert [d["source_filename"] for d in docs] == ["fir_translation.pdf"]
    assert "12/03/2025" in docs[0]["extracted_text"]


def _screen() -> None:
    from types import SimpleNamespace

    import streamlit as st

    from nyayaflow.pending_import import render_pending_import

    render_pending_import(
        current_user=SimpleNamespace(tenant_id="t1", user_id="u1", role="member"),
        storage_root=st.session_state["root"],
    )


def test_nothing_is_stored_until_add_is_clicked(tmp_path: Path) -> None:
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_function(_screen, default_timeout=60)
    app.session_state["root"] = tmp_path
    app.session_state[pending_import.PENDING_KEY] = {"tenant_id": "t1", "user_id": "u1", "bundle": _BUNDLE}
    app.run()
    db, _ = get_tenant_nyayaflow_services(tmp_path, "t1")
    assert db.list_matters("t1") == []

    app.button(key="nf_import_add").click().run()
    assert not app.exception
    assert len(db.list_matters("t1")) == 1
    assert "added to the case" in app.success[0].value
