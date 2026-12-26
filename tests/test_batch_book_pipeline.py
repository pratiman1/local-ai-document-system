"""Many books in many languages: nothing may be lost, paid twice, or called ready with an open page."""

import csv
import io
import json
import re
import sys
import threading
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for folder in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import bake_h100_image
import run_batch_books
import services.batch_book_pipeline as pipeline
import services.batch_book_run as batch_book_run
import services.hosted_translation_model as hosted
from config.languages import SUPPORTED_LANGUAGES
from services.ai_model_catalog import DEFAULT_FRONTIER_LITERARY_MODEL
from services.batch_book_pipeline import BookBatch, finish_in_cloud, open_pages, prepare_sources, translate_all, write_books
from services.hosted_translation_model import HostedModel, HostedModelStopped, remote_start_script

NO_ERRORS = json.dumps({"corrections": [], "missing": []})
TEXT = "The girls went to the old school in {year}. They read many books there."
HINDI = "लड़कियाँ {year} में पुराने स्कूल गईं। उन्होंने वहाँ कई किताबें पढ़ीं।"


def quiet(_text):
    pass


def _pdf(path, years):
    document = pymupdf.open()
    for year in years:
        page = document.new_page()
        if year:
            page.insert_textbox(pymupdf.Rect(60, 60, 540, 400), TEXT.format(year=year), fontsize=12)
    path.write_bytes(document.tobytes())
    return path.name, path.read_bytes()


def _read(path):
    with pymupdf.open(path) as document:
        return [{"page_number": i, "text": page.get_text()} for i, page in enumerate(document, start=1)]


def _answer(payload):
    if "proofreader" in payload["messages"][0]["content"]:
        return NO_ERRORS
    source = payload["messages"][1]["content"].split("<source_text>")[1]
    return HINDI.format(year=re.search(r"\d{4}", source).group())


class _Model:
    """Stands in for the model on the H100."""

    def __init__(self, answer=_answer, inr=10.0):
        self.answer, self.spent_inr, self.stop_reason, self.asked = answer, inr, "", []

    def stop(self, reason):
        self.stop_reason = reason

    def ask(self, payload):
        if self.stop_reason:
            raise HostedModelStopped(self.stop_reason)
        self.asked.append(payload)
        return self.answer(payload)


@pytest.fixture
def batch(tmp_path):
    files = [_pdf(tmp_path / "a.pdf", [1901, 1902, 0]), _pdf(tmp_path / "b.pdf", [1911])]
    result = BookBatch.open(tmp_path / "batches", "test", files=files, source_lang="eng", languages=["hin", "mar"])
    prepare_sources(result, _read, quiet)
    return result


def _render(_source, _name, pages, _lang):
    return {"bytes": b"%PDF " + " ".join(p["translated_text"] for p in pages).encode()}


def _statuses(batch):
    rows = write_books(batch, _render, quiet)
    return {(r["book"], r["language"]): r["status"] for r in rows}


def test_every_book_is_finished_in_every_language(batch):
    model = _Model()
    translate_all(batch, model, quiet)
    assert set(_statuses(batch).values()) == {"ready"} and len(_statuses(batch)) == 4
    assert len(model.asked) == 2 * 2 * 3  # translated and proofread: 3 pages with text, 2 languages
    # The server's cost is shared by pages worked on: 3 pages of book a and 1 of book b.
    costs = {(b.filename, lang): batch.translation(b, lang)["cost_inr"] for b, lang in batch.pairs()}
    assert sum(costs.values()) == pytest.approx(10, abs=0.01)
    assert costs["a.pdf", "hin"] > costs["b.pdf", "hin"] > 0


def test_running_again_asks_nothing_and_a_new_language_only_adds_its_own_pages(batch, tmp_path):
    translate_all(batch, _Model(), quiet)
    again = _Model()
    translate_all(batch, again, quiet)
    assert not again.asked
    bigger = BookBatch.open(tmp_path / "batches", "test", files=[], source_lang="eng", languages=["guj"])
    assert bigger.languages == ["hin", "mar", "guj"] and len(bigger.books) == 2
    translate_all(bigger, again, quiet)
    assert len(again.asked) == 2 * 3


@pytest.mark.parametrize("requests, most_open", [(16, 40), (128, 70)], ids=["one group", "groups side by side"])
def test_a_server_that_stops_midway_loses_no_finished_page(tmp_path, monkeypatch, requests, most_open):
    monkeypatch.setattr(pipeline, "_SERVER_REQUESTS_FOR_FEW_BOOKS", requests)
    years = list(range(1900, 1970))
    batch = BookBatch.open(
        tmp_path / "x", "long", files=[_pdf(tmp_path / "long.pdf", years)], source_lang="eng", languages=["hin"]
    )
    prepare_sources(batch, _read, quiet)
    model = _Model()

    def answer(payload):
        if len(model.asked) > 80:  # after the first 30 pages were translated and proofread
            model.stop("the money for the server is used up")
            raise HostedModelStopped(model.stop_reason)
        return _answer(payload)

    model.answer = answer
    translate_all(batch, model, quiet)
    left = open_pages(batch.translation(batch.books[0], "hin")["pages"])
    pages = batch.translation(batch.books[0], "hin")["pages"]
    assert sum(bool(p.get("translated_text")) for p in pages) >= 40  # also what was not proofread yet is kept
    assert 0 < len(left) <= most_open and set(_statuses(batch).values()) == {"needs review"}

    rest = _Model()
    translate_all(batch, rest, quiet)
    assert set(_statuses(batch).values()) == {"ready"}
    assert len(rest.asked) <= 2 * len(left) + 1  # and one request for the style guide


def test_a_page_tried_twice_is_counted_once(batch):
    def wrong_year(payload):
        return _answer(payload).replace("1902", "1920")

    counts = []
    model = _Model(wrong_year, inr=0.1)
    translate_all(batch, model, quiet, counts.append)
    assert counts[-1] == max(counts) == 8  # 4 pages in 2 languages


def test_a_page_that_the_model_gets_wrong_goes_to_the_stronger_cloud_model(batch):
    def wrong_year(payload):
        return _answer(payload).replace("1902", "1920")

    translate_all(batch, _Model(wrong_year, inr=0.1), quiet)
    assert _statuses(batch)["a.pdf", "hin"] == "needs review" and _statuses(batch)["b.pdf", "hin"] == "ready"
    strong = []

    def cloud(payload):
        if payload["model"] != DEFAULT_FRONTIER_LITERARY_MODEL:
            return wrong_year(payload)
        strong.append(payload)
        return _answer(payload)

    finish_in_cloud(batch, stronger_model=DEFAULT_FRONTIER_LITERARY_MODEL, say=quiet, transport_fn=cloud)
    assert len(strong) == 2  # one page in two languages
    assert set(_statuses(batch).values()) == {"ready"}


def test_a_book_never_costs_more_than_its_limit(batch):
    translate_all(batch, _Model(lambda p: _answer(p).replace("1902", "1920"), inr=100.0), quiet)
    asked = []
    finish_in_cloud(batch, stronger_model="m", say=quiet, transport_fn=lambda p: asked.append(p) or _answer(p))
    assert not asked


def test_a_page_with_only_a_number_does_not_keep_a_book_open(tmp_path):
    batch = BookBatch.open(
        tmp_path / "x", "n", files=[_pdf(tmp_path / "n.pdf", [1950])], source_lang="eng", languages=["hin"]
    )
    prepare_sources(batch, lambda path: [*_read(path), {"page_number": 2, "text": "42"}], quiet)
    translate_all(batch, _Model(), quiet)
    assert set(_statuses(batch).values()) == {"ready"}


@pytest.mark.parametrize("found", ["truncated_pages", "missing_text_pages", "very_small_type_pages"])
def test_a_book_whose_pdf_lost_text_is_never_called_ready(batch, found):
    translate_all(batch, _Model(), quiet)
    rows = write_books(batch, lambda *a: {**_render(*a), found: [2] if a[1] == "a.pdf" else []}, quiet)
    for row in rows:
        whole = row["book"] != "a.pdf"
        assert (row["status"], row["open_pages"]) == (("ready", "") if whole else ("needs review", "2"))
        assert whole or (row["score"] <= 84 and "PDF on page(s) 2" in row["problem"])
    assert {p.name[:1] for p in (batch.root / "output" / "ready").iterdir()} == {"b"}


def test_a_book_with_an_open_page_is_never_called_ready(batch):
    translate_all(batch, _Model(lambda p: _answer(p).replace("1902", "1920")), quiet)
    write_books(batch, _render, quiet)
    output = batch.root / "output"
    assert [p.name[:1] for p in (output / "ready").iterdir()] == ["b", "b"]
    assert [p.name[:1] for p in (output / "needs_review").iterdir()] == ["a", "a"]
    with open(output / "report.csv", encoding="utf-8-sig") as table:
        rows = list(csv.DictReader(table))
    assert len(rows) == 4 and {r["open_pages"] for r in rows if r["book"] == "a.pdf"} == {"2"}


@pytest.mark.parametrize("lang", sorted(set(SUPPORTED_LANGUAGES) - {"eng", "hin", "mar"}))
@pytest.mark.parametrize("wrong", [HINDI, TEXT])
def test_text_in_the_wrong_language_is_never_ready(tmp_path, lang, wrong):
    batch = BookBatch.open(
        tmp_path / "x", "w", files=[_pdf(tmp_path / "w.pdf", [1950])], source_lang="eng", languages=[lang]
    )
    prepare_sources(batch, _read, quiet)
    translate_all(batch, _Model(lambda p: _answer(p) if "proofreader" in str(p) else wrong.format(year=1950)), quiet)
    assert set(_statuses(batch).values()) == {"not translated"}


def test_a_book_that_cannot_be_read_is_reported_and_does_not_stop_the_others(tmp_path):
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"%PDF-1.7 nothing here")
    files = [(broken.name, broken.read_bytes()), _pdf(tmp_path / "empty.pdf", [0]), _pdf(tmp_path / "good.pdf", [1950])]
    batch = BookBatch.open(tmp_path / "x", "mixed", files=files, source_lang="eng", languages=["hin"])
    prepare_sources(batch, _read, quiet)
    translate_all(batch, _Model(), quiet)
    rows = {r["book"]: r for r in write_books(batch, _render, quiet)}
    assert rows["good.pdf"]["status"] == "ready"
    assert rows["broken.pdf"]["status"] == rows["empty.pdf"]["status"] == "not translated"
    assert rows["broken.pdf"]["problem"] and rows["empty.pdf"]["problem"]


def test_a_server_that_costs_more_than_cloud_ai_is_given_up(batch, monkeypatch):
    monkeypatch.setattr(pipeline, "_SPEED_CHECK_AFTER_MINUTES", 0)
    model = _Model()

    def answer(payload):
        model.spent_inr += 100
        return _answer(payload)

    model.answer = answer
    translate_all(batch, model, quiet)
    assert "more than cloud AI" in model.stop_reason


# ---- the model on the server ----


@pytest.fixture
def endpoint(monkeypatch):
    """Answers like the model on the server; `replies` holds what it sends next. The suite forbids sockets."""
    replies, seen = [], []

    def answer(request, timeout):
        seen.append(json.loads(request.data))
        status, text, finish = replies.pop(0)
        if status != 200:
            raise urllib.error.HTTPError(request.full_url, status, "busy", {}, None)
        choice = {"message": {"content": text}, "finish_reason": finish}
        return io.BytesIO(json.dumps({"choices": [choice], "usage": {"completion_tokens": 7}}).encode())

    monkeypatch.setattr(hosted, "urlopen_no_redirect", answer)
    return SimpleNamespace(url="http://127.0.0.1:1/v1", replies=replies, seen=seen)


def _hosted(endpoint, max_usd=100.0, hours=0.0):
    ledger = SimpleNamespace(update_run=lambda *_a, **_k: None)
    lease = SimpleNamespace(t_burst0=time.monotonic() - hours * 3600, run_ledger=ledger, run_id="r", ssh_base=["ssh", "x"])
    model = HostedModel(lease, max_usd=max_usd)
    model.base_url = endpoint.url
    model._closed.wait = lambda _seconds: model._closed.is_set()
    return model


PAYLOAD = {"model": "m", "messages": [{"role": "user", "content": "x"}], "max_tokens": 10}


def test_a_busy_server_is_asked_again_and_a_cut_off_reply_is_an_error(endpoint):
    model = _hosted(endpoint)
    endpoint.replies += [(503, "", "stop"), (200, "ठीक", "stop"), (200, "ठी", "length")]
    assert model.ask(PAYLOAD) == "ठीक"
    assert endpoint.seen[0]["max_tokens"] > 1000 and model.output_tokens == 7
    with pytest.raises(ValueError, match="cut off"):
        model.ask(PAYLOAD)


def test_no_request_is_sent_after_the_money_is_used_up(endpoint, monkeypatch):
    model = _hosted(endpoint, max_usd=4.0, hours=1.0)
    model._watch(1)
    assert "money" in model.stop_reason
    with pytest.raises(HostedModelStopped):
        model.ask(PAYLOAD)
    assert not endpoint.seen


def test_a_model_that_stops_answering_is_given_up(endpoint):
    model = _hosted(endpoint)
    model._waiting, model._last_answer = 1, time.monotonic() - hosted._STALL_TIMEOUT_S - 1
    model._watch(1)
    assert "stopped answering" in model.stop_reason


def test_the_model_is_not_reachable_from_the_internet():
    script = remote_start_script()
    compile(script, "remote", "exec")
    assert "--host 127.0.0.1" in script and "0.0.0.0" not in script


def test_what_is_on_the_disk_is_not_fetched_again():
    script = remote_start_script()
    assert "snapshot_download" in script and "ready-RedHatAI--gemma-4-31B-it-FP8-dynamic ] ||" in script
    assert "HF_HUB_OFFLINE=1" in script and "vllm serve" in script
    prepare = remote_start_script(serve=False)
    compile(prepare, "remote", "exec")
    assert "stage prepared" in prepare and "vllm serve" not in prepare


def test_each_look_at_the_server_is_saved_with_the_time_of_each_step(endpoint, tmp_path, monkeypatch):
    model = _hosted(endpoint, hours=0.1)
    saved = {}
    model.lease.run_ledger.update_run = lambda _run, **fields: saved.update(fields)
    model.lease.storage_manager = SimpleNamespace(base_dir=tmp_path)
    model.lease.boot_ready_s, model.lease.setup_seconds = 90.0, 120.0
    reply = "87, 70000, 81559\n---\n100 install\n160 download\n460 read\n520 load\n---\n36000000000\n---\nok\n---\n700\n---\n"
    memory = "MemTotal: 240000000 kB\nMemAvailable: 200000000 kB\n"
    looks = iter(["20\ncpu 100 0 0 900 0 0 0 0 0 0\n", "20\ncpu 150 0 0 1800 50 0 0 0 0 0\n"])
    monkeypatch.setattr(
        model, "_ssh", lambda *_a, **_k: SimpleNamespace(returncode=0, stdout=reply + next(looks) + memory)
    )
    model.note_pages(12)
    model.record()
    model.record()
    kept = json.loads(saved["stage_timings_json"])
    assert kept["step"] == "load" and kept["model_disk_gb"] == 36.0 and kept["code_copy_s"] == 30.0
    assert kept["step_seconds"] == {"install": 60, "download": 300, "read": 60, "load": 180}
    assert saved["completed_pages"] == 12 and saved["peak_gpu_mem_mb"] == 70000.0
    assert (tmp_path / "gpu_telemetry" / "r.jsonl").read_text(encoding="utf-8").count("\n") == 2
    # 50 of the 1,000 ticks between the two looks were work.
    assert kept["cpu_cores"] == 20 and kept["cpu_util_pct"] == 5.0
    assert kept["ram_used_gb"] == 40.0 and kept["ram_total_gb"] == 240.0


def test_no_more_requests_run_at_once_than_the_server_has_room_for(endpoint, monkeypatch):
    model = _hosted(endpoint)
    lock, running, most = threading.Lock(), [0], [0]

    def answer(_body):
        with lock:
            running[0] += 1
            most[0] = max(most[0], running[0])
        time.sleep(0.02)
        with lock:
            running[0] -= 1
        return "ok"

    monkeypatch.setattr(model, "_post", answer)
    with ThreadPoolExecutor(max_workers=100) as pool:
        assert list(pool.map(lambda _i: model.ask({"messages": []}), range(100))) == ["ok"] * 100
    assert most[0] == pipeline.REQUESTS_AT_A_TIME


def test_a_page_with_a_wrong_number_is_not_sent_again_in_the_second_round():
    def page(n, text, reason):
        return {"page_number": n, "original_text": "2", "translated_text": text, "manual_review_reason": reason}

    pages = [
        page(1, "text", "kept_with_wrong_number"), page(2, "", "page_safety_or_number_mismatch"),
        page(3, "text", "sentence_parity_drop"),
    ]
    assert pipeline._worth_another_try(pages) == [2, 3]


def test_a_look_that_fails_does_not_stop_the_run(endpoint, monkeypatch):
    model = _hosted(endpoint)

    def lost(*_a, **_k):
        raise OSError("connection lost")

    monkeypatch.setattr(model, "_ssh", lost)
    model.record()
    assert not model.telemetry and not model.stop_reason


def test_building_the_image_spends_nothing_unless_told_to(monkeypatch, capsys):
    monkeypatch.setattr(bake_h100_image, "rent_h100", lambda *_a, **_k: pytest.fail("rented a server"))
    assert bake_h100_image.main(["--name", "new-image"]) == 0
    assert "Nothing was spent" in capsys.readouterr().out


# ---- the command ----


@pytest.fixture
def command(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAI_STORAGE_ROOT", str(tmp_path / "storage"))
    books = tmp_path / "books"
    books.mkdir()
    _pdf(books / "a.pdf", [1901, 1902])
    return ["--input", str(books), "--batch", "cli", "--languages", "hin"]


def test_the_command_spends_nothing_unless_told_to(command, monkeypatch, capsys):
    monkeypatch.setattr(batch_book_run, "rent_h100", lambda *_a, **_k: pytest.fail("rented a server"))
    monkeypatch.setattr(run_batch_books, "finish_in_cloud", lambda *_a, **_k: pytest.fail("used cloud AI"))
    assert run_batch_books.main(command) == 0
    assert "Nothing was spent" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        run_batch_books.main([*command, "--rent-h100"])


@pytest.mark.parametrize("breaks", [False, True])
def test_the_server_is_released_before_the_cloud_and_the_pdfs(command, monkeypatch, tmp_path, breaks):
    events = []

    class Rented:
        def __init__(self, name):
            self.name = name

        def __enter__(self):
            events.append(f"{self.name} on")
            return _Model()

        def __exit__(self, *_exc):
            events.append(f"{self.name} off")

    def translate(batch, model, say, _on_total, **_options):
        if breaks:
            raise RuntimeError("connection lost")
        translate_all(batch, model, say)

    monkeypatch.setattr(run_batch_books, "cloud_translation_ready", lambda: True)
    monkeypatch.setattr(batch_book_run, "rent_h100", lambda *_a, **_k: Rented("server"))
    monkeypatch.setattr(batch_book_run, "HostedModel", lambda *_a, **_k: Rented("model"))
    monkeypatch.setattr(batch_book_run, "translate_all", translate)
    monkeypatch.setattr(run_batch_books, "finish_in_cloud", lambda *_a, **_k: events.append("cloud"))
    code = run_batch_books.main([*command, "--rent-h100", "--max-server-inr", "100"])
    released = ["server on", "model on", "model off", "server off"]
    if breaks:
        assert code == 1 and events == released
        return
    assert code == 0 and events == [*released, "cloud"]
    [printed] = (tmp_path / "storage" / "batches" / "cli" / "output" / "ready").iterdir()
    with pymupdf.open(printed) as document:
        text = "".join(page.get_text() for page in document)
    assert len(text) > 40 and "old school" not in text


@pytest.mark.parametrize("known, together", [(True, True), (False, False)])
def test_no_single_request_goes_ahead_when_the_model_is_known_to_answer(known, together):
    from services.publishing_pipeline import run_literary_copy_editor_pass

    met, both = [], threading.Barrier(2)
    lock, calls = threading.Lock(), [0]

    def ask(_body):
        with lock:
            calls[0] += 1
            first = calls[0] <= 2
        if first:
            try:
                both.wait(timeout=0.5)
                met.append(True)
            except threading.BrokenBarrierError:
                pass
        return "यह एक साधारण वाक्य है।"

    run_literary_copy_editor_pass(
        [{"page_number": n, "original_text": "This is a plain sentence.", "translated_text": ""} for n in (1, 2)],
        target_lang="hin", mode="publisher_transcreation", model_name="m", transport_fn=ask, max_workers=4,
        service_answers=known,
    )
    assert bool(met) is together
