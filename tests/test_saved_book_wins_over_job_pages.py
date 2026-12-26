"""One untranslated page must not swap a saved, corrected book for the raw pages of the job."""

from __future__ import annotations

import json

import pytest

import web_app
from services import runtime_incident_store

SOURCE = "The farmers of the valley bring the harvest home before the rain."
RAW = "घाटी के किसान बारिश से पहले फसल घर लाते हैं।"
CORRECTED = "वर्षा से पहले घाटी के किसान फसल घर ले आते हैं।"


@pytest.fixture
def incidents(monkeypatch):
    seen = []
    monkeypatch.setattr(runtime_incident_store, "record_runtime_incident", lambda *a, **k: seen.append(a))
    return seen


def _bundle(*texts, **more):
    pages = [{"page_number": i, "original_text": SOURCE, "translated_text": t} for i, t in enumerate(texts, start=1)]
    return {"original_filename": "book.pdf", "target_lang": "hin", "pages": pages, **more}


def _choose(tmp_path, *, saved=None, partial=None, session=None):
    if saved is not None:
        folder = tmp_path / "book" / "hin"
        folder.mkdir(parents=True)
        (folder / "book_hin_editable.json").write_text(json.dumps(saved), encoding="utf-8")
    chosen = web_app.resolve_preferred_job_bundle_or_pages(
        partial_bundle=partial, session_bundle=session, books_root=tmp_path, book_context="book", doc_stem="book",
        target_lang="hin", original_filename="book.pdf", job_id="job_1",
    )
    return [p["translated_text"] for p in chosen["pages"]]


def test_the_saved_book_wins_when_one_page_is_untranslated(tmp_path, incidents):
    raw = _bundle(RAW, RAW, "", is_partial_live=True)
    assert _choose(tmp_path, saved=_bundle(CORRECTED, RAW, ""), partial=raw) == [CORRECTED, RAW, ""]
    assert incidents == []


def test_the_result_of_a_finished_job_does_not_undo_later_corrections(tmp_path, incidents):
    assert _choose(tmp_path, saved=_bundle(CORRECTED, ""), partial=_bundle(RAW, "")) == [CORRECTED, ""]


def test_the_open_book_wins_over_an_equally_complete_saved_one(tmp_path, incidents):
    opened = _bundle(CORRECTED, "")
    assert _choose(tmp_path, saved=_bundle(RAW, ""), partial=_bundle(RAW, ""), session=opened) == [CORRECTED, ""]


def test_one_page_more_does_not_undo_the_corrections_of_a_long_book(tmp_path, incidents):
    saved = [*[CORRECTED] * 28, "", ""]
    raw = _bundle(*[RAW] * 29, "", is_partial_live=True)
    assert _choose(tmp_path, saved=_bundle(*saved), partial=raw) == saved


def test_job_pages_win_when_they_hold_much_more_of_the_book(tmp_path, incidents):
    raw = _bundle(RAW, RAW, RAW, is_partial_live=True)
    assert _choose(tmp_path, saved=_bundle(CORRECTED, "", ""), partial=raw) == [RAW, RAW, RAW]
    assert len(incidents) == 1


def test_a_running_job_without_a_saved_book_still_opens(tmp_path, incidents):
    assert _choose(tmp_path, partial=_bundle(RAW, is_partial_live=True)) == [RAW]
    assert len(incidents) == 1
