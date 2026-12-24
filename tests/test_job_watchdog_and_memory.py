"""Stalled jobs must end by themselves, the queue must keep moving, and finished books must not pile up in memory."""

import threading
import time

import pytest

from services.background_job_runner import BackgroundJobRunner
from services.durable_job_store import DurableJobStore
from services.job_coordinator import JobBusyError, JobCoordinator
from services.memory_hygiene import without_bytes_saved_on_disk
from services.translation_models import ModelMemoryManager

OWNER = {"tenant_id": "ten_w", "user_id": "usr_w"}


@pytest.fixture
def store(tmp_path):
    return DurableJobStore(db_path=tmp_path / "jobs.db", artifacts_root=tmp_path / "artifacts")


@pytest.fixture
def runner(tmp_path, store):
    return BackgroundJobRunner(durable_store=store, store_dir=tmp_path / "pages")


@pytest.fixture
def coordinator():
    return JobCoordinator()


@pytest.fixture
def gate():
    """Holds a worker until the test ends, like a call that never returns."""
    event = threading.Event()
    yield event
    event.set()


def _status(store, job_id):
    return store.get_job(**OWNER, job_id=job_id)["status"]


def _wait_until(check, seconds=5.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.02)
    return False


def _start_hung_job(runner, coordinator, gate, job_id="hung"):
    started = threading.Event()

    def hang(**_kwargs):
        started.set()
        gate.wait(20)
        return {"pages": [{"page_number": 1, "translated_text": "late"}]}

    runner.start_job(**OWNER, job_id=job_id, runner_fn=hang, job_coordinator=coordinator)
    assert started.wait(5)


def _pretend_silent_for(runner, job_id, minutes):
    key = (OWNER["tenant_id"], job_id)
    runner._jobs[key]["_last_activity_mono"] = time.monotonic() - minutes * 60
    runner._controllers[key].last_checked_mono = time.monotonic() - minutes * 60


def test_second_book_starts_when_the_first_one_finishes(runner, store, coordinator, gate):
    _start_hung_job(runner, coordinator, gate, "first")
    second_ran = threading.Event()
    runner.start_job(
        **OWNER,
        job_id="second",
        runner_fn=lambda **_kw: (second_ran.set(), {})[1],
        job_coordinator=coordinator,
        queue_if_busy=True,
    )
    assert "second" in runner.get_live_job_ids(), "a waiting job must not be mistaken for an orphan"

    gate.set()

    assert second_ran.wait(5), "the queued book never started"
    assert _wait_until(lambda: _status(store, "second") == "COMPLETED")


def test_queued_job_that_cannot_start_is_failed_and_the_next_one_runs(runner, store, coordinator, gate, monkeypatch):
    _start_hung_job(runner, coordinator, gate, "first")
    third_ran = threading.Event()
    for job_id, work in (("broken", lambda **_kw: {}), ("third", lambda **_kw: (third_ran.set(), {})[1])):
        runner.start_job(**OWNER, job_id=job_id, runner_fn=work, job_coordinator=coordinator, queue_if_busy=True)

    real_start = threading.Thread.start

    def start(thread):
        if thread.name == "bg-conv-broken":
            raise RuntimeError("can't start new thread")
        real_start(thread)

    monkeypatch.setattr(threading.Thread, "start", start)
    gate.set()

    assert third_ran.wait(5)
    assert _status(store, "broken") == "FAILED"


def test_job_refused_because_the_server_is_busy_can_be_retried(runner, store, coordinator, gate):
    _start_hung_job(runner, coordinator, gate, "first")
    ran = threading.Event()
    job = {**OWNER, "job_id": "refused", "runner_fn": lambda **_kw: (ran.set(), {})[1], "job_coordinator": coordinator}
    with pytest.raises(JobBusyError):
        runner.start_job(**job)
    assert _status(store, "refused") == "FAILED"

    gate.set()
    assert _wait_until(lambda: not runner.has_live_worker(OWNER["tenant_id"], "first"))
    runner.start_job(**job)
    assert ran.wait(5)


def test_hung_job_is_failed_and_the_queue_continues(runner, store, coordinator, gate, monkeypatch):
    monkeypatch.setenv("LOCALAI_JOB_STALL_MINUTES", "30")
    _start_hung_job(runner, coordinator, gate)
    next_ran = threading.Event()
    runner.start_job(
        **OWNER,
        job_id="next",
        runner_fn=lambda **_kw: (next_ran.set(), {})[1],
        job_coordinator=coordinator,
        queue_if_busy=True,
    )
    _pretend_silent_for(runner, "hung", 31)

    assert runner.sweep_stalled_work()["stalled"] == ["hung"]

    assert next_ran.wait(5), "the hung job still blocks the server"
    row = store.get_job(**OWNER, job_id="hung")
    assert row["status"] == "FAILED"
    assert "no progress for 30 minutes" in row["error_details"]
    assert runner._controllers[(OWNER["tenant_id"], "hung")].is_cancelled, "a GPU run only stops when cancelled"

    # The hung call returns after all: its late result must not reopen the job.
    gate.set()
    assert runner.wait_for_job(OWNER["tenant_id"], "hung", timeout=5)
    assert _status(store, "hung") == "FAILED"
    assert runner.get_job(OWNER["tenant_id"], "hung")["status"] == "failed"


def test_slow_job_that_still_checks_for_stop_is_left_alone(runner, store, coordinator, gate, monkeypatch):
    monkeypatch.setenv("LOCALAI_JOB_STALL_MINUTES", "30")
    _start_hung_job(runner, coordinator, gate)
    _pretend_silent_for(runner, "hung", 31)
    runner._controllers[(OWNER["tenant_id"], "hung")].is_cancelled_fn()

    assert runner.sweep_stalled_work()["stalled"] == []
    assert _status(store, "hung") == "RUNNING"


def test_a_quiet_job_keeps_its_saved_time_fresh(runner, store, coordinator, gate, monkeypatch):
    _start_hung_job(runner, coordinator, gate)
    before = store.get_job(**OWNER, job_id="hung")
    time.sleep(1.1)
    runner.sweep_stalled_work()
    after = store.get_job(**OWNER, job_id="hung")
    assert after["updated_at"] > before["updated_at"]
    assert (after["status"], after["progress_percent"]) == (before["status"], before["progress_percent"])
    # Once in five minutes is enough, and the mark must not keep a hung job alive.
    time.sleep(1.1)
    runner.sweep_stalled_work()
    assert store.get_job(**OWNER, job_id="hung")["updated_at"] == after["updated_at"]
    monkeypatch.setenv("LOCALAI_JOB_STALL_MINUTES", "0.0001")
    assert runner.sweep_stalled_work()["stalled"] == ["hung"]


def test_paused_job_is_not_treated_as_stalled(runner, coordinator, gate, monkeypatch):
    monkeypatch.setenv("LOCALAI_JOB_STALL_MINUTES", "30")
    _start_hung_job(runner, coordinator, gate)
    runner._jobs[(OWNER["tenant_id"], "hung")]["status"] = "paused"
    _pretend_silent_for(runner, "hung", 600)

    assert runner.sweep_stalled_work()["stalled"] == []


def test_stop_completes_without_an_open_browser(runner, store, coordinator, gate):
    _start_hung_job(runner, coordinator, gate)
    assert runner.cancel_job(OWNER["tenant_id"], "hung")
    runner._jobs[(OWNER["tenant_id"], "hung")]["stopping_since_mono"] = time.monotonic() - 20

    assert runner.sweep_stalled_work()["released"] == ["hung"]

    assert _status(store, "hung") == "STOPPED"
    assert coordinator.get_server_admission_status(OWNER["tenant_id"])["can_submit"]


def test_worker_that_exits_abruptly_does_not_stay_running(runner, store, coordinator):
    def leave(**_kwargs):
        raise SystemExit("library called exit()")

    runner.start_job(**OWNER, job_id="exits", runner_fn=leave, job_coordinator=coordinator)
    assert runner.wait_for_job(OWNER["tenant_id"], "exits", timeout=5)
    assert _status(store, "exits") == "FAILED"


def _book(tmp_path, name):
    upload, output = tmp_path / f"{name}.pdf", tmp_path / f"{name}_hin.pdf"
    upload.write_bytes(b"%PDF-upload")
    output.write_bytes(b"%PDF-output")
    page = {"page_number": 1, "original_text": "a", "translated_text": "अ"}
    return {
        "original_filename": f"{name}.pdf",
        "input_pdf_path": str(upload),
        "original_upload_bytes": upload.read_bytes(),
        "target_langs": ["hin"],
        "languages": {
            "hin": {"pages": [page], "exact_copy_artifact": {"path": str(output), "bytes": output.read_bytes()}}
        },
    }


def test_only_the_newest_finished_book_keeps_its_files_in_memory(runner, tmp_path):
    for name in ("one", "two"):
        runner.start_job(**OWNER, job_id=name, runner_fn=lambda _name=name, **_kw: _book(tmp_path, _name))
        assert runner.wait_for_job(OWNER["tenant_id"], name, timeout=5)

    older = runner.get_job(OWNER["tenant_id"], "one")["result_bundle"]
    newest = runner.get_job(OWNER["tenant_id"], "two")["result_bundle"]
    assert "original_upload_bytes" not in older
    assert "bytes" not in older["languages"]["hin"]["exact_copy_artifact"]
    assert older["languages"]["hin"]["pages"][0]["translated_text"] == "अ"
    assert newest["original_upload_bytes"] and newest["languages"]["hin"]["exact_copy_artifact"]["bytes"]


def test_bytes_are_kept_when_disk_does_not_have_them(tmp_path):
    book = _book(tmp_path, "book")
    (tmp_path / "book.pdf").unlink()
    (tmp_path / "book_hin.pdf").write_bytes(b"%PDF-cut")

    slim = without_bytes_saved_on_disk(book)

    assert slim["original_upload_bytes"] == b"%PDF-upload"
    assert slim["languages"]["hin"]["exact_copy_artifact"]["bytes"] == b"%PDF-output"


def test_converted_upload_is_kept_because_disk_only_has_its_pdf_version(tmp_path):
    book = {**_book(tmp_path, "book"), "original_filename": "book.docx"}
    assert "original_upload_bytes" in without_bytes_saved_on_disk(book)


class _Translator:
    unloaded = False

    def unload(self):
        self.unloaded = True


def _loaded_model(idle_minutes):
    manager = ModelMemoryManager()
    manager.active_model_id, manager.active_translator = "indictrans2", _Translator()
    manager.last_used_mono = time.monotonic() - idle_minutes * 60
    return manager


def test_idle_model_is_unloaded(runner):
    manager = _loaded_model(idle_minutes=21)
    translator = manager.active_translator
    runner._last_busy_mono = time.monotonic() - 21 * 60

    assert runner.sweep_stalled_work(model_mgr=manager)["model_unloaded"]
    assert translator.unloaded and manager.active_translator is None


def test_model_stays_loaded_while_a_job_runs(runner, coordinator, gate):
    manager = _loaded_model(idle_minutes=600)
    runner._last_busy_mono = time.monotonic() - 600 * 60
    _start_hung_job(runner, coordinator, gate)

    assert not runner.sweep_stalled_work(model_mgr=manager)["model_unloaded"]
    assert manager.active_translator is not None


def test_watchdog_runs_by_itself_and_only_once(runner, coordinator, gate, monkeypatch):
    monkeypatch.setenv("LOCALAI_JOB_STALL_MINUTES", "30")
    _start_hung_job(runner, coordinator, gate)
    _pretend_silent_for(runner, "hung", 31)
    try:
        assert runner.start_watchdog(interval_seconds=0.02)
        assert not runner.start_watchdog(interval_seconds=0.02)
        assert _wait_until(lambda: runner.get_job(OWNER["tenant_id"], "hung")["status"] == "failed")
    finally:
        runner.stop_watchdog()
