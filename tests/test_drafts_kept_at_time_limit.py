"""When translation is stopped in the middle of a page, by a person or by a time limit, the finished pages are kept."""

from __future__ import annotations

import pytest

from services.pipeline_controller import JobCancelledByUser, active_cancel_check_scope
from translation.base_translator import TranslationOutput
from translation.indictrans2_translator import IndicTrans2Translator
from translation.translation_pipeline import run_translation_job


class _StopsInsidePage:
    """Translates pages until the given one, in which the limit is reached, as in the real model."""

    def __init__(self, stop_text):
        self.stop_text = stop_text
        self.stopped = False

    def get_name(self):
        return "stub"

    def is_available(self):
        return True

    def is_pair_supported(self, source, target):
        return True

    supports_pair = is_pair_supported

    def translate_batch(self, texts, source, target, max_length=512):
        if any(self.stop_text in t for t in texts):
            self.stopped = True
            raise JobCancelledByUser("Translation aborted mid-generation.")
        return [TranslationOutput("यह इस पृष्ठ का पूरा हिंदी अनुवाद है।", source, target) for _ in texts]

    def translate(self, text, source, target):
        return self.translate_batch([text], source, target)[0]


def test_pages_finished_before_the_limit_are_kept():
    engine = _StopsInsidePage("harvest")
    pages = [
        {"page_number": 1, "text": "The first page of the book is short."},
        {"page_number": 2, "text": "The second page is about the harvest."},
    ]
    result = run_translation_job(
        pages=pages, source_lang="eng", target_lang="hin", translator=engine, doc_id="limit",
        resume_from_recovery=False, cancel_check=lambda: engine.stopped,
    )
    assert result["was_cancelled"] is True
    assert [p["page_number"] for p in result["translated_pages"]] == [1]
    assert result["translated_pages"][0]["translated_text"]


def test_the_model_reports_a_stop_as_a_stop(monkeypatch):
    engine = IndicTrans2Translator()
    monkeypatch.setattr(engine, "is_direction_installed", lambda direction: True)
    monkeypatch.setattr(engine, "_load_model_for_direction", lambda direction: None)
    with active_cancel_check_scope(lambda: True), pytest.raises(JobCancelledByUser):
        engine.translate_batch(["The second page is about the harvest."], "eng", "hin")
