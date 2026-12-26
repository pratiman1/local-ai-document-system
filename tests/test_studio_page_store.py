"""Approvals and corrections in the page editor survive a reload, a sign-out and a restart of the app."""

import copy

import pytest
from streamlit.testing.v1 import AppTest

from services.studio_background_pipeline import apply_completed_studio_job_to_bundle
from services.studio_guided_assistant import analyze_page_editing_recommendations
from services.studio_page_store import StudioPageStore, forget_loaded_state


def _book():
    """The book as a job saved it. The AI steps mark every page as approved."""
    return {
        "job_id": "job_1", "doc_stem": "book", "original_filename": "book.pdf", "source_lang": "eng", "target_lang": "hin",
        "pages": [
            {"page_number": n, "original_text": f"Page {n} text.", "translated_text": f"पृष्ठ {n} का पाठ।", "approved": True,
             "needs_manual_review": True, "manual_review_reason": "number_mismatch"}
            for n in (1, 2, 3)
        ],
    }


@pytest.fixture
def open_editor(tmp_path):
    """Opens the book in a new browser session."""

    def _open(book=None, tenant="t", session=None):
        book = book or _book()
        store = StudioPageStore(tmp_path / "auth.db", tenant_id=tenant, doc_key="book_hin", session={} if session is None else session)
        return store, book, store.restore_pages(book)

    return _open


def test_approval_and_correction_come_back_after_a_reload(open_editor):
    store, book, _ = open_editor()
    book["pages"][0].update(translated_text="सुधारा हुआ पाठ।", edited=True)
    store.save_changed_pages(book)
    book["pages"][0].update(review_approved=True, needs_manual_review=False)
    assert store.save_changed_pages(book) == 1
    assert store.save_changed_pages(book) == 0
    _, again, restored = open_editor()
    assert restored == 1
    assert again["pages"][0] == book["pages"][0]
    assert again["pages"][1:] == _book()["pages"][1:]


def test_an_approval_that_was_taken_back_stays_taken_back(open_editor):
    store, book, _ = open_editor()
    for value in (True, False):
        book["pages"][0]["review_approved"] = value
        store.save_changed_pages(book)
    assert open_editor()[1]["pages"][0]["review_approved"] is False


def test_an_approval_does_not_land_on_a_new_translation_or_another_customer(open_editor):
    store, book, _ = open_editor()
    book["pages"][0]["review_approved"] = True
    store.save_changed_pages(book)
    new = _book()
    new["pages"][0]["translated_text"] = "नया अनुवाद।"
    assert open_editor(new)[2] == 0
    assert open_editor(tenant="other")[2] == 0


def test_pages_of_a_finished_job_keep_the_work_that_was_done_meanwhile(open_editor):
    session = {}
    store, book, _ = open_editor(session=session)
    result = copy.deepcopy(book)
    forget_loaded_state(result)
    result["pages"][1]["translated_text"] = "एआई का नया पाठ।"
    for page in book["pages"][:2]:
        page["review_approved"] = True
    store.save_changed_pages(book)
    apply_completed_studio_job_to_bundle(book, {"result_bundle": result})
    assert store.save_changed_pages(book) == 0
    assert store.restore_pages(book) == 1
    assert [bool(p.get("review_approved")) for p in book["pages"]] == [True, False, False]


def test_page_with_only_a_pdf_warning_is_not_a_page_to_review():
    pages = [{"page_number": n, "original_text": "Text.", "translated_text": "पाठ।", "approved": True} for n in (1, 2, 3)]
    pages[0]["pdf_problem"] = pages[1]["pdf_problem"] = "pdf_missing_text"
    pages[1].update(needs_manual_review=True, manual_review_reason="number_mismatch")
    found = analyze_page_editing_recommendations(pages[2], pages)
    assert found["flagged_pages"] == [2] and found["pdf_pages"] == [1]


def _editor(db_path, folder):
    from types import SimpleNamespace

    import streamlit as st

    import web_app
    from services.auth_db import AuthDatabase
    from services.background_job_runner import BackgroundJobRunner
    from services.storage_manager import StorageManager

    book = st.session_state["processed_bundle"]
    web_app._render_word_studio_tab(
        processed_bundle=book, session_token="x", auth_db=AuthDatabase(db_path), storage_manager=StorageManager(folder),
        current_user=SimpleNamespace(tenant_id="t", user_id="u", username="Meera", role="admin", id=1),
        bg_runner=BackgroundJobRunner(store_dir=folder + "/jobs"),
    )


def _open_app(tmp_path):
    at = AppTest.from_function(_editor, args=(str(tmp_path / "auth.db"), str(tmp_path / "files")), default_timeout=90)
    at.session_state["processed_bundle"] = _book()
    at.session_state["studio_manual_page_toggle_job_1"] = True
    at.run()
    assert not at.exception, at.exception
    return at


def test_approve_button_saves_the_page(tmp_path):
    at = _open_app(tmp_path)
    next(b for b in at.button if str(b.key).startswith("word_approve_next_")).click()
    at.run()
    assert not at.exception
    assert at.session_state["processed_bundle"]["pages"][0]["review_approved"]

    at = _open_app(tmp_path)
    first, second = at.session_state["processed_bundle"]["pages"][:2]
    assert first["review_approved"] and not second.get("review_approved")
    assert any("restored on 1 page" in i.value for i in at.info)
