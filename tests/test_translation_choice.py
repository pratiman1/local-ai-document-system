"""The choice between cloud AI and an H100 batch on the translate screen, and the job behind the H100 option."""

import csv
import sys
from pathlib import Path

import pymupdf
import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for folder in (PROJECT_ROOT, PROJECT_ROOT / "tests"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import web_app
from services import batch_book_pipeline, batch_book_run
from services.batch_book_pipeline import BookBatch
from services.batch_book_run import h100_choice
from services.pipeline_controller import JobCancelledByUser, JobExecutionController
from services.storage_manager import StorageManager
from test_batch_book_pipeline import _answer, _Model, _pdf


@pytest.fixture
def server_ready(monkeypatch):
    monkeypatch.setattr(batch_book_run, "h100_server_ready", lambda: True)


# ---- cost, time and quality ----


def test_a_small_batch_can_be_chosen_and_says_that_it_costs_more_than_the_limit(server_ready):
    choice = h100_choice([400], ["hin"], all_pdf=True)
    assert choice.limit_inr == 50 and not choice.blocked and choice.over_limit
    # enough for the server to start and load its model
    assert choice.max_inr >= batch_book_run._H100_INR_PER_HOUR * 1.5


def test_a_large_batch_can_use_it_and_shows_cost_time_and_quality(server_ready):
    choice = h100_choice([400] * 100, ["hin", "tam", "mar"], all_pdf=True)
    assert not choice.blocked and choice.limit_inr == 15000
    assert "Hindi 2.3x" in choice.quality and "Tamil 6.2x" in choice.quality
    assert "No published figure for Marathi" in choice.quality


def test_the_smallest_batch_named_on_the_screen_is_really_accepted(server_ready):
    pages = batch_book_run._smallest_batch()
    assert not h100_choice([pages], ["hin"], all_pdf=True).over_limit
    assert h100_choice([pages - 200], ["hin"], all_pdf=True).over_limit


def test_other_file_types_and_a_missing_setup_are_explained(monkeypatch):
    assert "PDF" in h100_choice([90000], ["hin"], all_pdf=False).blocked
    monkeypatch.setattr(batch_book_run, "h100_server_ready", lambda: False)
    assert "not set up" in h100_choice([90000], ["hin"], all_pdf=True).blocked


def _screen(pages):
    import streamlit as st

    from services.translation_choice_ui import render_translation_choice

    st.write("chosen: " + render_translation_choice(key="k", book_pages=pages, languages=["hin"], all_pdf=True))


def test_the_screen_starts_on_cloud_ai_and_lets_the_user_pick_the_h100(server_ready):
    app = AppTest.from_function(_screen, args=([90000],)).run()
    assert not app.exception and app.markdown[0].value == "chosen: cloud"
    app.radio(key="k").set_value("h100").run()
    assert app.markdown[0].value == "chosen: h100"


def test_an_h100_choice_does_not_survive_when_no_h100_is_set_up(monkeypatch):
    monkeypatch.setattr(batch_book_run, "h100_server_ready", lambda: False)
    app = AppTest.from_function(_screen, args=([10],))
    app.session_state["k"] = "h100"
    app.run()
    assert not app.exception and app.markdown[0].value == "chosen: cloud" and app.radio(key="k").disabled


# ---- the job ----


class _Server:
    """Stands in for the rented server and for the model on it."""

    events = []

    def __init__(self, model=None):
        self.model = model

    def __enter__(self):
        self.events.append("on")
        return self.model or self

    def __exit__(self, *_exc):
        self.events.append("off")


@pytest.fixture
def job(tmp_path, monkeypatch):
    _Server.events = []
    model = _Model(inr=0.05)
    monkeypatch.setattr(batch_book_run, "rent_h100", lambda *_a, **_k: _Server())
    monkeypatch.setattr(batch_book_run, "HostedModel", lambda *_a, **_k: _Server(model))
    monkeypatch.setattr(batch_book_run, "finish_in_cloud", lambda *_a, **_k: _Server.events.append("cloud"))
    storage = StorageManager(base_dir=tmp_path / "storage")
    ctx = web_app.mint_job_context("tenant", "user", "job1")
    files = [_pdf(tmp_path / "a.pdf", [1901, 1902]), _pdf(tmp_path / "b.pdf", [1911])]
    root = web_app.h100_batches_root(storage, ctx)
    batch = BookBatch.for_books(root, files, source_lang="eng", languages=["hin", "mar"])

    class Job:
        pass

    result = Job()
    result.model, result.storage, result.batch, result.root, result.files, result.seen = model, storage, batch, root, files, []

    def run(the_batch=batch, controller=None):
        return web_app.run_h100_book_batch(
            batch=the_batch, ctx=ctx, storage_manager=storage, event_cb=result.seen.append, controller=controller,
            translate_images=False, literary_polish_mode="publisher_transcreation",
        )

    result.run = run
    return result


def _report(job):
    with open(job.batch.root / "output" / "report.csv", encoding="utf-8-sig") as table:
        return {(r["book"], r["language"]): r["status"] for r in csv.DictReader(table)}


def test_every_book_reaches_the_library_in_every_language(job):
    result = job.run()
    assert _Server.events == ["on", "on", "off", "off", "cloud"]
    assert set(_report(job).values()) == {"ready"} and len(_report(job)) == 4
    library = job.storage.base_dir / "tenants" / "tenant" / "books"
    for name in ("a", "b"):
        for lang in ("hin", "mar"):
            [printed] = (library / name / lang).glob("*.pdf")
            with pymupdf.open(printed) as document:
                assert "old school" not in "".join(page.get_text() for page in document)
    quality = result["languages"]["hin"]["publishing_quality"]
    assert quality["ai_cost_inr"] > 0 and quality["ai_cost_limit_inr"] > 0
    fractions = [event.fraction for event in job.seen]
    assert fractions == sorted(fractions) and all(event.page_number is None for event in job.seen)


@pytest.mark.parametrize("found", ["truncated_pages", "pdf_problem"])
def test_a_library_book_whose_pdf_lost_text_is_not_reported_ready(job, monkeypatch, found):
    print_all = web_app.run_multilang_processing_stages

    def loses_text(**options):
        result = print_all(**options)
        if options["original_filename"] == "a.pdf":
            hindi = result["languages"]["hin"]
            if found == "truncated_pages":
                hindi["exact_copy_artifact"][found] = [2]
            else:
                hindi["pages"][1][found] = "pdf_very_small_type"
        return result

    monkeypatch.setattr(web_app, "run_multilang_processing_stages", loses_text)
    job.run()
    report = _report(job)
    assert report.pop(("a.pdf", "hin")) == "needs review" and set(report.values()) == {"ready"}


def test_choosing_the_same_books_again_pays_for_nothing_twice(job):
    job.run()
    asked = len(job.model.asked)
    again = BookBatch.for_books(job.root, list(reversed(job.files)), source_lang="eng", languages=["hin"])
    assert again.root == job.batch.root and again.languages == ["hin"]
    job.run(again)
    assert len(job.model.asked) == asked and _Server.events.count("on") == 2


def test_a_stopped_job_finds_its_batch_and_languages_again(job):
    job.batch.remember_job("job1")
    BookBatch.for_books(job.root, job.files, source_lang="eng", languages=["tam"])
    found = BookBatch.of_job(job.root, "job1")
    assert found.languages == ["hin", "mar"] and [b.filename for b in found.books] == ["a.pdf", "b.pdf"]
    assert BookBatch.of_job(job.root, "other") is None


def test_stopping_releases_the_server_and_starts_no_paid_step(job):
    controller = JobExecutionController()

    def answer(payload):
        controller.cancel()
        return _answer(payload)

    job.model.answer = answer
    with pytest.raises(JobCancelledByUser):
        job.run(controller=controller)
    assert _Server.events == ["on", "on", "off", "off"]


def test_without_a_free_server_the_books_are_finished_in_cloud_ai(job, monkeypatch):
    def no_server(*_a, **_k):
        raise RuntimeError("no H100 free")

    def cloud(batch, **_k):
        for pair in batch.pairs():
            batch_book_pipeline._translate_pair(
                batch, pair, budget=batch_book_pipeline.BookBudget.for_inr(50), transport_fn=_answer
            )

    monkeypatch.setattr(batch_book_run, "rent_h100", no_server)
    monkeypatch.setattr(batch_book_run, "finish_in_cloud", cloud)
    job.run()
    assert set(_report(job).values()) == {"ready"}
    assert any("no H100 free" in event.message for event in job.seen)


def test_the_same_batch_cannot_run_twice_at_once(job):
    with job.batch.only_run(), pytest.raises(RuntimeError, match="already running"):
        job.run()


def test_the_server_share_does_not_use_up_the_cloud_limit_of_a_chosen_small_book(tmp_path):
    from services.batch_book_pipeline import BookBatch

    batch = BookBatch.for_books(tmp_path, [("a.pdf", b"%PDF-1.4")], source_lang="eng", languages=["hin"])
    book = batch.books[0]
    batch.save_translation(book, "hin", [], 3.0)
    batch.add_cost(book, "hin", 200.0)
    batch.save_translation(book, "hin", [], 204.0)
    saved = batch.translation(book, "hin")
    assert saved["cost_inr"] == 204.0 and saved["server_inr"] == 200.0
