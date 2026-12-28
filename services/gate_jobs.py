"""Run the publishing gates of a finished PDF in a separate process and keep the verdict.

A check takes minutes on a long book, so the page that asks for it does not wait. Until a verdict exists the
answer is "cannot publish yet". The verdict is kept on disk, so it survives a reload, another login and a restart,
and it is used again only while the two PDFs, the language, the book bible, the gate code and the installed tools
the gates depend on are unchanged. A verdict in which a gate could not run is used again for a short while only,
because the reason may have passed.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import fcntl
except ImportError:  # not on Windows; there checks simply do not queue
    fcntl = None  # type: ignore[assignment]

_ROOT = Path(__file__).resolve().parents[1]
_BEAT_EVERY_S = 10.0
_DEAD_AFTER_S = 180.0
_LONGEST_CHECK_S = 3600.0
_UNFINISHED_KEPT_S = 3600.0  # how long a verdict with a gate that could not run still answers
_QUEUE = Path(tempfile.gettempdir()) / f"klingua-gates-{os.getuid() if hasattr(os, 'getuid') else 0}.lock"

_start_lock = threading.Lock()
_children: List[subprocess.Popen] = []

_VERDICT_FIELDS = ("can_publish", "failing_gates", "gate_summaries", "banner_message")
_OPTIONAL_VERDICT_FIELDS = ("recommended_cta",)


def _waiting(state_path: Path, *, phase: str = "running") -> Dict[str, Any]:
    norm_phase = "queued" if str(phase or "").strip().lower() == "queued" else "running"
    if norm_phase == "queued":
        msg = (
            "⏳ Server is currently busy running another publishing quality check — your book is queued "
            "and will start automatically. Please wait; this page refreshes automatically."
        )
    else:
        msg = (
            "⏳ Running publisher-grade quality checks (G1–G10) on the rendered PDF. "
            "A long book takes a few minutes — no action needed yet; this page updates automatically when done."
        )
    return {
        "can_publish": False,
        "pending": True,
        "queue_phase": norm_phase,
        "check": str(state_path),
        "failing_gates": [],
        "gate_summaries": [],
        "banner_message": msg,
    }


def get_gate_queue_status() -> Dict[str, Any]:
    """Non-blocking probe reporting whether another publishing gate check currently holds the queue lock."""
    if fcntl is None:
        return {"busy": False, "reason": "", "message": ""}
    try:
        with open(_QUEUE, "a", encoding="utf-8") as queue:
            try:
                fcntl.flock(queue, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return {
                    "busy": True,
                    "reason": "publishing_gate_check",
                    "message": (
                        "Server is currently busy running a publisher-grade PDF quality check (G1–G10). "
                        "New checks and heavy exports will queue automatically."
                    ),
                }
            fcntl.flock(queue, fcntl.LOCK_UN)
    except OSError:
        return {"busy": False, "reason": "", "message": ""}
    return {"busy": False, "reason": "", "message": ""}


def _stopped(reason: str) -> Dict[str, Any]:
    return {
        "can_publish": False,
        "failing_gates": [],
        "gate_summaries": [],
        "banner_message": f"🚫 The publishing checks stopped without a result ({reason}). Press Approve to run them again.",
    }


def _read(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _write(path: Path, data: Dict[str, Any]) -> None:
    temp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(temp, path)


def _beat_path(state_path: Path, token: str) -> Path:
    return state_path.with_name(f"{state_path.stem}.{token}.beat")


def _alive(state_path: Path, state: Dict[str, Any]) -> bool:
    try:
        beat = _beat_path(state_path, str(state.get("token"))).stat().st_mtime
    except OSError:
        return False
    return time.time() - beat < _DEAD_AFTER_S


def _installed_tools() -> str:
    """What the gates find on this machine: the sentence model for G2 and `pdftotext` for G6."""
    found = [str(shutil.which("pdftotext"))]
    found += [str(bool(importlib.util.find_spec(name))) for name in ("torch", "transformers")]
    try:
        from huggingface_hub import try_to_load_from_cache

        for name in ("model.safetensors", "pytorch_model.bin"):
            found.append(str(try_to_load_from_cache("setu4993/LaBSE", name)))
    except ImportError:
        pass
    return "|".join(found)


def _still_answers(state: Dict[str, Any]) -> bool:
    gates = state["verdict"].get("gate_summaries") or []
    if gates and all(gate.get("status") != "PENDING" for gate in gates):
        return True
    return time.time() - float(state.get("finished") or 0) < _UNFINISHED_KEPT_S


def _fingerprint(source_pdf: str, output_pdf: str, target_lang: str) -> str:
    from services.publish_gate_enforcer import _load_optional_book_bible

    digest = hashlib.sha256()
    for name in (source_pdf, output_pdf):
        stat = os.stat(name)
        digest.update(f"{name}|{stat.st_size}|{stat.st_mtime_ns}\n".encode())
    bible = _load_optional_book_bible(None, source_pdf_path=source_pdf)
    digest.update(f"{target_lang}\n{json.dumps(bible, sort_keys=True, default=str)}\n".encode())
    digest.update(f"{_installed_tools()}\n".encode())
    for code in sorted((_ROOT / "tools" / "publish_gate").glob("*.py")) + [_ROOT / "services" / "publish_gate_enforcer.py"]:
        digest.update(code.read_bytes())
    return digest.hexdigest()


def check_status(state_path: str) -> Dict[str, Any]:
    """The verdict of a check started earlier: finished, still pending, or stopped."""
    path = Path(state_path)
    state = _read(path)
    if state.get("state") == "done":
        return state["verdict"]
    if state.get("state") == "running" and _alive(path, state):
        return _waiting(path, phase=str(state.get("phase") or "running"))
    return _stopped(str(state.get("error") or "the check did not finish"))


def request_check(*, source_pdf: str, output_pdf: str, target_lang: str, state_dir: Path) -> Dict[str, Any]:
    """Return the kept verdict for these files, or start a check and return a pending verdict."""
    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    path = state_dir / f"{hashlib.sha256(f'{output_pdf}|{target_lang}'.encode()).hexdigest()[:32]}.json"
    key = _fingerprint(source_pdf, output_pdf, target_lang)
    with _start_lock:
        _children[:] = [child for child in _children if child.poll() is None]
        state = _read(path)
        if state.get("key") == key:
            if state.get("state") == "done" and _still_answers(state):
                return state["verdict"]
            if state.get("state") == "running" and _alive(path, state):
                return _waiting(path, phase=str(state.get("phase") or "queued"))
        token = uuid.uuid4().hex
        _write(path, {"state": "running", "phase": "queued", "key": key, "token": token,
                      "source": os.path.abspath(source_pdf), "output": os.path.abspath(output_pdf),
                      "lang": target_lang})  # fmt: skip
        _beat_path(path, token).touch()
        command = [sys.executable, "-m", "services.gate_jobs", os.path.abspath(path), token]
        _children.append(subprocess.Popen(command, cwd=str(_ROOT)))
    return _waiting(path, phase="queued")


def _run(state_path: Path, token: str) -> None:
    request = _read(state_path)
    if request.get("token") != token:
        return
    beat = _beat_path(state_path, token)
    started: List[float] = []
    finished = threading.Event()

    def keep_beating() -> None:
        while not finished.wait(_BEAT_EVERY_S):
            if started and time.time() - started[0] > _LONGEST_CHECK_S:
                os._exit(1)  # stuck: stop beating, and the check counts as stopped
            beat.touch()

    threading.Thread(target=keep_beating, daemon=True).start()
    outcome: Dict[str, Any]
    try:
        # One check at a time on the machine: each reads the book in several processes.
        with open(_QUEUE, "a", encoding="utf-8") as queue:
            if request.get("phase") != "queued":
                request = {**request, "phase": "queued"}
                _write(state_path, request)
            if fcntl:
                fcntl.flock(queue, fcntl.LOCK_EX)
            started.append(time.time())
            cur_req = _read(state_path)
            if cur_req.get("token") == token:
                request = {**cur_req, "phase": "running"}
                _write(state_path, request)
            from services.publish_gate_enforcer import evaluate_publish_gates_for_export

            verdict = evaluate_publish_gates_for_export(
                source_pdf_path=request["source"], output_pdf_path=request["output"], target_lang=request["lang"]
            )
        persisted_verdict = {name: verdict[name] for name in _VERDICT_FIELDS}
        for opt_name in _OPTIONAL_VERDICT_FIELDS:
            if opt_name in verdict:
                persisted_verdict[opt_name] = verdict[opt_name]
        outcome = {"state": "done", "phase": "done", "finished": time.time(), "verdict": persisted_verdict}
    except Exception as exc:
        outcome = {"state": "failed", "error": type(exc).__name__}
        raise
    finally:
        finished.set()
        if _read(state_path).get("token") == token:  # not replaced by a newer check meanwhile
            _write(state_path, {**request, **outcome})
        beat.unlink(missing_ok=True)


if __name__ == "__main__":
    _run(Path(sys.argv[1]), sys.argv[2])
