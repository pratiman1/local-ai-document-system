import json
import os
import time

import pytest

from services import gate_jobs


class _Child:
    started: list = []

    def __init__(self, command, cwd):
        self.command = command
        _Child.started.append(self)

    def poll(self):
        return None


@pytest.fixture
def check(tmp_path, monkeypatch):
    """Ask for a check of two small files, without starting a real process."""
    _Child.started = []
    monkeypatch.setattr(gate_jobs.subprocess, "Popen", _Child)
    source, output = tmp_path / "source.pdf", tmp_path / "out.pdf"
    source.write_bytes(b"source")
    output.write_bytes(b"output")

    def ask():
        return gate_jobs.request_check(source_pdf=str(source), output_pdf=str(output), target_lang="urd", state_dir=tmp_path / "checks")

    ask.output = output
    return ask


def _finish(monkeypatch, verdict):
    import services.publish_gate_enforcer as enforcer

    monkeypatch.setattr(enforcer, "evaluate_publish_gates_for_export", lambda **_: verdict)
    state_path, token = _Child.started[-1].command[-2:]
    gate_jobs._run(gate_jobs.Path(state_path), token)


_PASSED = {"can_publish": True, "failing_gates": [], "gate_summaries": [{"id": "G1", "status": "PASS"}], "banner_message": "ok"}
_UNFINISHED = {"can_publish": False, "failing_gates": ["G2"], "gate_summaries": [{"id": "G2", "status": "PENDING"}],
               "banner_message": "blocked"}  # fmt: skip


def test_nothing_is_cleared_until_the_check_has_finished(check, monkeypatch):
    first = check()
    assert first["pending"] and not first["can_publish"]
    assert check()["pending"] and len(_Child.started) == 1  # asking again does not start a second one
    _finish(monkeypatch, _PASSED)
    assert gate_jobs.check_status(first["check"]) == _PASSED
    assert check() == _PASSED and len(_Child.started) == 1


def test_a_changed_pdf_is_checked_again(check, monkeypatch):
    check()
    _finish(monkeypatch, _PASSED)
    check.output.write_bytes(b"another output")
    assert check()["pending"] and len(_Child.started) == 2


def test_an_installed_tool_makes_the_kept_verdict_stale(check, monkeypatch):
    monkeypatch.setattr(gate_jobs, "_installed_tools", lambda: "no model")
    check()
    _finish(monkeypatch, _UNFINISHED)
    assert check() == _UNFINISHED and len(_Child.started) == 1
    monkeypatch.setattr(gate_jobs, "_installed_tools", lambda: "model installed")
    assert check()["pending"] and len(_Child.started) == 2


def test_a_verdict_with_a_gate_that_could_not_run_expires(check, monkeypatch):
    first = check()
    _finish(monkeypatch, _UNFINISHED)
    later = time.time() + gate_jobs._UNFINISHED_KEPT_S + 1
    monkeypatch.setattr(gate_jobs.time, "time", lambda: later)
    assert gate_jobs.check_status(first["check"]) == _UNFINISHED  # the page still shows it
    assert check()["pending"] and len(_Child.started) == 2  # pressing Approve again runs the check again


def test_a_complete_verdict_does_not_expire(check, monkeypatch):
    check()
    _finish(monkeypatch, _PASSED)
    later = time.time() + 30 * 24 * 3600
    monkeypatch.setattr(gate_jobs.time, "time", lambda: later)
    assert check() == _PASSED and len(_Child.started) == 1


def test_an_older_check_cannot_answer_for_a_newer_file(check, monkeypatch):
    check()
    old = list(_Child.started[0].command[-2:])
    check.output.write_bytes(b"another output")
    newer = check()
    import services.publish_gate_enforcer as enforcer

    monkeypatch.setattr(enforcer, "evaluate_publish_gates_for_export", lambda **_: _PASSED)
    gate_jobs._run(gate_jobs.Path(old[0]), old[1])
    assert gate_jobs.check_status(newer["check"])["pending"]


def test_a_check_whose_process_died_is_not_cleared_and_starts_again(check):
    first = check()
    state = json.loads(gate_jobs.Path(first["check"]).read_text(encoding="utf-8"))
    beat = gate_jobs._beat_path(gate_jobs.Path(first["check"]), state["token"])
    long_ago = time.time() - gate_jobs._DEAD_AFTER_S - 1
    os.utime(beat, (long_ago, long_ago))
    stopped = gate_jobs.check_status(first["check"])
    assert not stopped["can_publish"] and not stopped.get("pending")
    assert check()["pending"] and len(_Child.started) == 2


def test_a_check_that_raises_is_not_cleared(check, monkeypatch):
    first = check()
    import services.publish_gate_enforcer as enforcer

    def broken(**_):
        raise ValueError("bad pdf")

    monkeypatch.setattr(enforcer, "evaluate_publish_gates_for_export", broken)
    state_path, token = _Child.started[-1].command[-2:]
    with pytest.raises(ValueError):
        gate_jobs._run(gate_jobs.Path(state_path), token)
    verdict = gate_jobs.check_status(first["check"])
    assert not verdict["can_publish"] and "ValueError" in verdict["banner_message"]


def test_a_real_process_delivers_a_verdict(tmp_path):
    import pymupdf

    paths = []
    for name in ("source.pdf", "out.pdf"):
        doc = pymupdf.open()
        doc.new_page().insert_text((72, 200), "A short page of text.", fontsize=11)
        doc.save(str(tmp_path / name))
        doc.close()
        paths.append(str(tmp_path / name))
    verdict = gate_jobs.request_check(source_pdf=paths[0], output_pdf=paths[1], target_lang="eng", state_dir=tmp_path / "checks")
    deadline = time.time() + 90
    check_path = verdict["check"]
    while verdict.get("pending") and time.time() < deadline:
        time.sleep(0.5)
        verdict = gate_jobs.check_status(check_path)
    assert verdict["gate_summaries"] and not verdict.get("pending")
