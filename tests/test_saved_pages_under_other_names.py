"""Approvals come back however the same book is opened, and never land on another book."""

import json
import os

import pymupdf
import pytest

from services.auth_db import AuthDatabase
from services.local_document_loader import load_local_file_into_editor_bundle
from services.storage_manager import StorageManager, resolve_within
from services.studio_page_store import StudioPageStore

SOURCE = "A long enough page of the original book, so that no other book has the same page {}."
TEXT = "मूल पुस्तक का इतना लंबा पृष्ठ कि किसी दूसरी पुस्तक में ऐसा पृष्ठ नहीं है {}।"
PDF_NAME = "7-My-Book_EN-to-HI_EXACT-DRAFT_20261226_v1.pdf"


def _pages(source=SOURCE, text=TEXT):
    return [{"page_number": n, "original_text": source.format(n), "translated_text": text.format(n)} for n in (1, 2)]


@pytest.fixture
def open_as(tmp_path):
    def _open(doc_key, pages=None):
        bundle = {"pages": pages or _pages()}
        store = StudioPageStore(tmp_path / "auth.db", tenant_id="t", doc_key=doc_key, session={})
        return store, bundle, store.restore_pages(bundle)

    return _open


def _approve(opened, value=True):
    store, bundle, _ = opened
    bundle["pages"][0]["review_approved"] = value
    assert store.save_changed_pages(bundle) == 1


def test_approval_is_found_under_every_name_of_the_book_and_the_newest_one_counts(open_as):
    _approve(open_as("7. My Book_hin"))
    file = open_as("7_My_Book_hin_editable_hin")
    assert file[2] == 1 and file[1]["pages"][0]["review_approved"]
    _approve(file, False)
    assert open_as("7. My Book_hin")[1]["pages"][0]["review_approved"] is False


def test_approval_does_not_land_on_another_language_or_on_a_page_with_little_text(open_as):
    untranslated = _pages(text="")
    _approve(open_as("My Book_hin", untranslated))
    assert open_as("My Book_tam", _pages(text=""))[2] == 0
    _approve(open_as("Book A_hin", _pages("", "")))
    assert open_as("Book B_hin", _pages("", ""))[2] == 0
    assert open_as("Book A_hin", _pages("", ""))[2] == 1


@pytest.fixture
def book_folder(tmp_path):
    db = AuthDatabase(tmp_path / "auth.db")
    storage = StorageManager(tmp_path / "files")
    user = db.register_user(username="meera_t", email="m@example.com", password="StrongPass456!", full_name="Meera")
    ctx = db.mint_verified_context_for_session(db.create_session(user))
    folder = resolve_within(storage.get_tenant_root(ctx), "books", "My_Book", "hin")
    folder.mkdir(parents=True)
    with pymupdf.open() as doc:
        for n in (1, 2):
            doc.new_page().insert_text((72, 72), f"Printed page {n}")
        doc.save(folder / PDF_NAME)

    def _open(saved_as="7. My Book", pages=None, pdf_is_newer_by=0):
        saved = folder / "7_My_Book_hin_editable.json"
        saved.write_text(json.dumps(
            {"doc_stem": saved_as, "source_lang": "eng", "target_lang": "hin", "pages": pages or _pages()}
        ), encoding="utf-8")
        made = saved.stat().st_mtime + pdf_is_newer_by
        os.utime(folder / PDF_NAME, (made, made))
        return load_local_file_into_editor_bundle(folder / PDF_NAME, ctx=ctx, storage_manager=storage)

    return _open


def test_finished_pdf_opens_with_the_original_and_the_translation(book_folder):
    bundle = book_folder()
    assert [(p["original_text"], p["translated_text"]) for p in bundle["pages"]] == [
        (SOURCE.format(n), TEXT.format(n)) for n in (1, 2)
    ]
    assert bundle["original_filename"] == PDF_NAME and bundle["input_pdf_path"].endswith(PDF_NAME)


@pytest.mark.parametrize("change", [
    {"saved_as": "7. My Book 2"}, {"pages": _pages()[:1]}, {"pdf_is_newer_by": 3600},
], ids=["another document", "other page count", "pdf saved again later"])
def test_finished_pdf_is_read_itself_when_the_saved_text_may_not_fit(book_folder, change):
    assert "Printed page 1" in book_folder(**change)["pages"][0]["translated_text"]
