"""An editor translates an untranslated page, or selected words, with one click and the server's own model."""

import time
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from services import studio_page_translation
from services.background_job_runner import BackgroundJobRunner, _untranslated_notice
from services.book_quality_state import holds_only_source_text, page_state
from services.budget_book_translator import draft_empty_pages, translate_empty_pages
from services.studio_background_pipeline import apply_completed_studio_job_to_bundle, launch_studio_ai_background_job
from services.studio_page_translation import translate_selection
from services.thread_manager import INDICTRANS2_LOCK, ThreadMonitorRegistry

SOURCE = "All rights reserved. No part of this\nbook may be reproduced without permission."
HINDI = "सर्वाधिकार सुरक्षित। बिना अनुमति के इस पुस्तक का कोई भी भाग पुनः प्रस्तुत नहीं किया जा सकता।"
ENGLISH = SOURCE.replace("\n", " ")


def _pages():
    return [
        {"page_number": 1, "original_text": SOURCE, "translated_text": HINDI},
        {"page_number": 2, "original_text": SOURCE, "translated_text": ENGLISH, "approved": True},
    ]


class _Model:
    def is_available(self):
        return True

    def is_pair_supported(self, _source, _target):
        return True

    def translate(self, text, _source, _target):
        return SimpleNamespace(translated_text={"book may be": "पुस्तक हो सकती है।", "Jaipur": "Jaipur"}[text])


@pytest.mark.parametrize("text, source, target, expected", [
    (ENGLISH, "eng", "hin", True),
    (HINDI, "eng", "hin", False),
    ("", "eng", "hin", False),
    (ENGLISH, "eng", "eng", False),
    ("Das Buch gehört dem Verlag, alle Rechte vorbehalten.", "eng", "deu", False),
    ("सर्वाधिकार सुरक्षित Oxford Book Company, All rights reserved", "eng", "hin", False),
])
def test_page_that_still_holds_the_original(text, source, target, expected):
    assert holds_only_source_text({"original_text": SOURCE, "translated_text": text}, source, target) is expected


def test_whole_book_run_also_translates_a_page_saved_in_english():
    pages = _pages()
    assert translate_empty_pages(pages, source_lang="eng", target_lang="hin", transport_fn=lambda _p: HINDI) == [2]
    assert pages[1]["translated_text"] == HINDI
    pages = [{**_pages()[1], "review_approved": True}]
    assert translate_empty_pages(pages, source_lang="eng", target_lang="hin", transport_fn=lambda _p: HINDI) == []


def _run(tmp_path, monkeypatch, action, draft, **more):
    monkeypatch.setattr("translation.translator_factory.get_translator", lambda _name: _Model())
    monkeypatch.setattr("translation.translation_pipeline.translate_page", lambda page, *_a: {"translated_text": draft})
    runner = BackgroundJobRunner(store_dir=tmp_path / "store")
    job = launch_studio_ai_background_job(
        bg_runner=runner, thread_registry=ThreadMonitorRegistry(), tenant_id="t", user_id="u",
        active_bundle={"source_lang": "eng", "target_lang": "hin", "pages": _pages()},
        action=action, target_lang="hin", **more,
    )
    for _ in range(200):
        snap = runner.get_job("t", job, user_id="u")
        if snap["status"] in ("completed", "failed"):
            return snap
        time.sleep(0.05)
    raise AssertionError("the job did not end")


def test_page_button_changes_only_that_page(tmp_path, monkeypatch):
    snap = _run(tmp_path, monkeypatch, "draft_page", HINDI, page_number=2)
    assert snap["status"] == "completed"
    bundle = {"pages": _pages()}
    bundle["pages"][0]["translated_text"] = "während der Übersetzung geändert"
    apply_completed_studio_job_to_bundle(bundle, snap)
    first, second = bundle["pages"]
    assert first["translated_text"] == "während der Übersetzung geändert"
    assert second["translated_text"] == HINDI and not second["approved"] and page_state(second) == "needs_review"


def test_page_button_says_when_the_model_gives_nothing(tmp_path, monkeypatch):
    snap = _run(tmp_path, monkeypatch, "draft_page", "", page_number=2)
    assert snap["status"] == "failed" and "gave no translation for page 2" in snap["message"]


def test_page_that_stays_english_is_named(tmp_path, monkeypatch):
    snap = _run(tmp_path, monkeypatch, "translate", "", transport_fn=lambda _p: ENGLISH)
    page = snap["result_bundle"]["pages"][1]
    assert not page["approved"] and page_state(page) == "needs_review"
    assert "not translated: page 2." in _untranslated_notice(snap["result_bundle"])


def test_addresses_and_isbn_stay_as_printed(monkeypatch):
    lines = ["12 Lake Road, Jaipur - 302018", "Email: info@example.com", "Published in India, 2052", "ISBN 978-0-00-000000-0",
             "No part of this book", "may be reproduced."]
    asked = []

    def translate_page(page, *_a):
        asked.append(page["text"])
        return {"translated_text": "अनुवाद"}

    monkeypatch.setattr("translation.translation_pipeline.translate_page", translate_page)
    pages = [{"page_number": 4, "original_text": "\n".join(lines), "translated_text": ""}]
    assert draft_empty_pages(pages, source_lang="eng", target_lang="hin", job_id="j", tenant_id="t", translator=_Model()) == [4]
    assert pages[0]["translated_text"].splitlines() == [lines[0], lines[1], "अनुवाद", lines[3], "अनुवाद"]
    assert asked == [lines[2], "\n".join(lines[4:])]


def _select(text, selected, start=None):
    return translate_selection(
        text, text.index(selected) if start is None else start, selected,
        source_lang="eng", target_lang="hin", tenant_id="t", translator=_Model(),
    )


def test_only_the_selected_place_changes():
    text = "book may be here, book\nmay be there"
    assert _select(text, " book\nmay be ") == "book may be here, पुस्तक हो सकती है there"


@pytest.mark.parametrize("selected, start, message", [
    ("Jaipur", None, "no translation"), ("302018", None, "at least one word"), ("Jaipur", 1, "has changed"),
    ("Jaipur" * 200, 0, "at most"),
])
def test_selection_that_cannot_be_translated(selected, start, message):
    with pytest.raises(ValueError, match=message):
        _select("In Jaipur - 302018", selected, start)


def test_selection_does_not_wait_for_a_book():
    with INDICTRANS2_LOCK, pytest.raises(ValueError, match="working on a book"):
        _select("book may be", "book may be")


def _panel(page, chosen):
    import streamlit as st

    from services import studio_page_translation as module

    module._select_words = lambda **_a: chosen
    module.render_page_translation(
        st, page=page, text=page["translated_text"], source_lang="eng", target_lang="hin", tenant_id="t", key="k",
        job_active=False, translate_page=lambda: st.session_state.update(started=True),
        save_text=lambda new: st.session_state.update(saved=new),
    )


@pytest.fixture
def keep_component(monkeypatch):
    monkeypatch.setattr(studio_page_translation, "_select_words", studio_page_translation._select_words)
    monkeypatch.setattr("translation.translator_factory.get_translator", lambda _name: _Model())


def test_page_button_is_there_only_for_an_untranslated_page(keep_component):
    done, open_page = _pages()
    assert not AppTest.from_function(_panel, args=(done, None)).run().button
    at = AppTest.from_function(_panel, args=(open_page, None)).run()
    at.button[0].click().run()
    assert at.session_state["started"] and not at.exception


def test_selected_words_are_translated_once(keep_component):
    page = _pages()[1]
    at = AppTest.from_function(_panel, args=(page, {"text": "book may be", "start": ENGLISH.index("book"), "id": "1"})).run()
    assert at.session_state["saved"] == ENGLISH.replace("book may be", "पुस्तक हो सकती है")
    del at.session_state["saved"]
    assert "saved" not in at.run().session_state


def test_editor_reads_why_words_were_not_translated(keep_component):
    at = AppTest.from_function(_panel, args=(_pages()[0], {"text": "xyz", "start": 0, "id": "1"})).run()
    assert "select them again" in at.warning[0].value
