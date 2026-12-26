"""When translation is stopped in the middle of a page, by a person or by a time limit, the finished pages are kept."""

from __future__ import annotations

import json

import pymupdf
import pytest

from scripts import run_gpu_worker as worker
from services.pipeline_controller import JobCancelledByUser, active_cancel_check_scope
from translation.base_translator import TranslationOutput
from translation.indictrans2_translator import IndicTrans2Translator
from translation.translation_pipeline import run_translation_job, translate_page, translate_units_batch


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


class _StopsInRetry(_StopsInsidePage):
    """Gives a poor first answer, so that the pipeline asks again, and is stopped in that second question."""

    def __init__(self, first_answer):
        super().__init__("")
        self.first_answer = first_answer
        self.calls = 0

    def translate_batch(self, texts, source, target, max_length=512):
        self.calls += 1
        if self.calls > 1:
            raise JobCancelledByUser("Translation aborted mid-generation.")
        return [TranslationOutput(self.first_answer, source, target) for _ in texts]


@pytest.mark.parametrize(
    ("source", "first_answer"),
    [
        ("Farmers bring the harvest home before the rain. " * 6, "किसान।"),
        ("The harvest came home before the rain.", "वर्षा से पहले harvest घर आ गई है।"),
        ("The hotel gave the VIP a new room.", "होटल ने अतिथि को एक नया कमरा दिया।"),
    ],
    ids=["too short", "wrong script", "lost term"],
)
def test_a_stop_in_a_second_attempt_is_not_hidden(source, first_answer):
    engine = _StopsInRetry(first_answer)
    with pytest.raises(JobCancelledByUser):
        translate_units_batch(
            [{"unit_id": "u1", "english_text": source, "type": "paragraph"}],
            page_number=1,
            translator=engine,
            domain_profile="hospitality",
        )
    assert engine.calls == 2


def test_a_stop_in_the_comparison_is_not_hidden():
    page = {"page_number": 1, "text": "The first page of the book is short."}
    with pytest.raises(JobCancelledByUser):
        translate_page(
            page, "eng", "hin", _StopsInsidePage("nothing"), compare_mode=True, secondary_translator=_StopsInsidePage("first")
        )


def test_a_stopped_gpu_worker_reports_the_stop_and_translates_no_more(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    job = tmp_path / "job"
    (job / "in").mkdir(parents=True)
    with pymupdf.open() as book:
        for text in ("The first page of the book is short.", "The second page is about the harvest."):
            book.new_page().insert_text((72, 100), text, fontsize=12)
        book.save(job / "in" / "source_input.pdf")
    spec = {"job_id": "job_stop", "tenant_id": "tenant_stop", "original_filename": "book.pdf", "target_langs": ["hin"]}

    class Engine(_StopsInsidePage):
        def translate_batch(self, texts, source, target, max_length=512):
            (job / "CANCEL").touch()
            return super().translate_batch(texts, source, target, max_length)

    repaired = []
    monkeypatch.setattr(worker, "build_translator_for_selection", lambda *a, **k: Engine("harvest"))
    monkeypatch.setattr(worker, "_repair_missing_lines_on_page", lambda page, **k: repaired.append(page) or 0)
    for place in (job, job / "in"):
        (place / "job_spec.json").write_text(json.dumps(spec), encoding="utf-8")

    assert worker.main(["--job-dir", str(job)]) == 1
    progress = json.loads((job / "progress.json").read_text(encoding="utf-8"))
    assert progress["error"].startswith("JobCancelledByUser")
    assert repaired == []
