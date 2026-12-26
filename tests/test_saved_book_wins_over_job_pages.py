"""One untranslated page must not swap a saved, corrected book for the raw pages of the job."""

from __future__ import annotations

import json
import os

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
    assert [i[1] for i in incidents] == ["book_has_untranslated_pages"]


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


def test_an_open_copy_that_lacks_pages_of_the_finished_job_is_passed_over(tmp_path, incidents):
    finished = [*[RAW] * 29, ""]
    assert _choose(tmp_path, partial=_bundle(*finished), session=_bundle(*[RAW] * 27, "")) == finished


def test_job_pages_opened_earlier_do_not_beat_the_saved_book(tmp_path, incidents):
    opened = _bundle(RAW, "", from_job_pages=True)
    assert _choose(tmp_path, saved=_bundle(CORRECTED, ""), partial=_bundle(RAW, ""), session=opened) == [CORRECTED, ""]


def test_another_document_in_the_same_book_folder_is_never_opened(tmp_path, incidents):
    other = {**_bundle(CORRECTED, CORRECTED), "original_filename": "book2.pdf"}
    assert _choose(tmp_path, saved=other, partial=_bundle(RAW, "")) == [RAW, ""]


def test_a_new_translation_is_not_replaced_by_the_book_of_an_earlier_one(tmp_path, incidents):
    saved = _bundle(CORRECTED, "")
    folder = tmp_path / "book" / "hin"
    new_run = _bundle(RAW, "", is_partial_live=True, started_at="2026-12-26T10:00:00+00:00")
    assert _choose(tmp_path, saved=saved, partial=new_run) == [CORRECTED, ""]  # saved after the job started
    os.utime(folder / "book_hin_editable.json", (1_700_000_000, 1_700_000_000))
    assert _choose(tmp_path, partial=new_run) == [RAW, ""]
    assert _choose(tmp_path) == [CORRECTED, ""]


def test_a_copy_opened_from_another_job_does_not_win(tmp_path, incidents):
    opened = _bundle(CORRECTED, "", job_id="job_0")
    assert _choose(tmp_path, partial=_bundle(RAW, ""), session=opened) == [RAW, ""]


def test_the_own_draft_is_found_among_many_chapters(tmp_path, incidents):
    folder = tmp_path / "book" / "hin"
    folder.mkdir(parents=True)
    (folder / "book_hin_editable.json").write_text(json.dumps(_bundle(CORRECTED, "")), encoding="utf-8")
    os.utime(folder / "book_hin_editable.json", (1_700_000_000, 1_700_000_000))
    for n in range(8):
        chapter = {**_bundle(RAW, RAW), "original_filename": f"ch{n}.pdf"}
        (folder / f"ch{n}_hin_editable.json").write_text(json.dumps(chapter), encoding="utf-8")
    assert _choose(tmp_path) == [CORRECTED, ""]
