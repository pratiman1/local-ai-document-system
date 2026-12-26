"""
services/hosted_translation_model.py
------------------------------------
Runs an open translation model on a rented H100 and answers requests through an SSH tunnel.

The model listens only on the server's own loopback address, so no port is open to the internet.
Requests stop as soon as the money for the server is used up or the model stops answering, so the
caller can leave its `EphemeralGpuLease` block and the server is destroyed.

100% pure-Python: zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import http.client
import json
import shlex
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional

from services.ai_usage_ledger import USD_TO_INR_APPROX
from services.fleet_code_deployer import build_remote_python_exec_arg
from services.gpu_ephemeral_orchestrator import H100_HOURLY_USD_ESTIMATE
from services.runtime_incident_store import record_runtime_incident
from services.safe_http import urlopen_no_redirect

# The open model with the fewest errors in Indian languages in Intento's 2026 benchmark. Apache 2.0.
# The FP8 build leaves half of the H100's memory for parallel requests.
HOSTED_MODEL = "RedHatAI/gemma-4-31B-it-FP8-dynamic"
SERVED_NAME = "hosted-translation-model"
_VLLM_PACKAGE = "vllm>=0.19.1"
_REMOTE_PORT = 8000
_REMOTE_DIR = "/opt/hosted-model"
PARALLEL_REQUESTS = 256
# 14 to 16 requests filled 32 to 38% of the memory for running requests (26 Dec 2026). What does not fit is started
# again from the beginning, so the rest waits here instead.
REQUESTS_AT_A_TIME = 40

_START_TIMEOUT_S = 45 * 60  # installing vLLM and downloading 33 GB
_STALL_TIMEOUT_S = 12 * 60
_REQUEST_TIMEOUT_S = 600
_MAX_REPLY_TOKENS = 4096
_ATTEMPTS = 3


class HostedModelStopped(RuntimeError):
    """The model no longer accepts requests. The message says why."""


def _marker(model: str) -> str:
    """File that says the model is complete on this server's disk."""
    return f"{_REMOTE_DIR}/ready-{model.replace('/', '--')}"


def remote_start_script(model: str = HOSTED_MODEL, *, serve: bool = True) -> str:
    """
    Python source that installs and starts the model on the GPU server, detached from the SSH session.

    What is already on the server's disk is used as it is: an image made with
    `scripts/bake_h100_image.py` holds the software and the model, so neither is fetched again. Each
    step writes its start time to `stages.log`. With `serve=False` it only installs and downloads.
    """
    command = (
        f"exec {_REMOTE_DIR}/venv/bin/vllm serve {model} --served-model-name {SERVED_NAME} "
        f"--host 127.0.0.1 --port {_REMOTE_PORT} --max-model-len 8192 --max-num-seqs {PARALLEL_REQUESTS} "
        """--limit-mm-per-prompt '{"image": 0, "audio": 0}'"""
    )
    fetch = f"from huggingface_hub import snapshot_download; snapshot_download({model!r})"
    lines = [
        "set -e",
        f"export HF_HOME={_REMOTE_DIR}/hf",
        f'stage() {{ echo "$(date +%s) $1" >> {_REMOTE_DIR}/stages.log; }}',
        f": > {_REMOTE_DIR}/stages.log",
        "stage install",
        f"[ -x {_REMOTE_DIR}/venv/bin/vllm ] || python3 -m venv {_REMOTE_DIR}/venv",
        f"[ -x {_REMOTE_DIR}/venv/bin/vllm ] || {_REMOTE_DIR}/venv/bin/pip install -q '{_VLLM_PACKAGE}'",
        "stage download",
        f"[ -f {_marker(model)} ] || {_REMOTE_DIR}/venv/bin/python -c {shlex.quote(fetch)}",
        f"touch {_marker(model)}",
    ]
    if serve:
        lines += [
            # Reading the files several at once first is quicker than leaving it to the model server.
            "stage read",
            f"find {_REMOTE_DIR}/hf -type f -print0 | xargs -0 -r -P 8 -n 1 cat > /dev/null",
            "stage load",
            "export HF_HUB_OFFLINE=1",
            command,
        ]
    else:
        lines.append("stage prepared")
    script = "\n".join(lines)
    return f"""
import os, subprocess
os.makedirs({_REMOTE_DIR!r}, exist_ok=True)
log = open({_REMOTE_DIR!r} + "/serve.log", "ab")
proc = subprocess.Popen(
    ["bash", "-c", {script!r}], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
    start_new_session=True, close_fds=True,
)
open({_REMOTE_DIR!r} + "/serve.pid", "w").write(str(proc.pid))
"""


# One look at the server: graphics card, steps so far, size of the model on disk, end of the log, its clock, and its
# processor and memory.
PROBE_COMMAND = (
    "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits; echo ---; "
    f"cat {_REMOTE_DIR}/stages.log 2>/dev/null; echo ---; "
    f"du -sb {_REMOTE_DIR}/hf 2>/dev/null | cut -f1; echo ---; "
    f"tail -n 3 {_REMOTE_DIR}/serve.log 2>/dev/null; echo ---; date +%s; echo ---; "
    "nproc; head -n 1 /proc/stat; grep -E '^(MemTotal|MemAvailable):' /proc/meminfo"
)

STEP_NAMES = {
    "install": "Installing the model software",
    "download": "Downloading the model",
    "read": "Reading the model from disk",
    "load": "Loading the model into the graphics card",
    "prepared": "The software and the model are on the disk",
}


def _parse_machine(text: str) -> Dict[str, Any]:
    """Cores, memory in use, and the time that the processor was idle and in all since the start, in ticks."""
    found: Dict[str, Any] = {}
    memory: Dict[str, int] = {}
    for line in text.splitlines():
        words = line.split()
        if len(words) == 1 and words[0].isdigit():
            found["cpu_cores"] = int(words[0])
        elif words[:1] == ["cpu"] and len(words) >= 9:
            ticks = [int(w) for w in words[1:9]]
            found["cpu_ticks"] = [ticks[3] + ticks[4], sum(ticks)]  # idle and waiting for the disk
        elif len(words) == 3 and words[0].endswith(":"):
            memory[words[0][:-1]] = int(words[1])
    if len(memory) == 2:
        found["ram_total_gb"] = round(memory["MemTotal"] / 1e6, 1)
        found["ram_used_gb"] = round((memory["MemTotal"] - memory["MemAvailable"]) / 1e6, 1)
    return found


def parse_probe(text: str, *, ready: bool = False) -> Dict[str, Any]:
    """Turns the output of `PROBE_COMMAND` into the figures kept for a run."""
    parts = [part.strip() for part in text.split("---")]
    if len(parts) != 6:
        return {}
    card, stages, size, log, now, machine = parts
    found: Dict[str, Any] = {}
    numbers = [n.strip() for n in card.split("\n")[0].split(",")]
    if len(numbers) == 3 and all(n.isdigit() for n in numbers):
        found["gpu_util_pct"], found["gpu_mem_used_mb"], found["gpu_mem_total_mb"] = map(float, numbers)
    marks = [line.split() for line in stages.splitlines()]
    marks = [(int(at), name) for at, name in (m for m in marks if len(m) == 2) if at.isdigit()]
    if marks and now.isdigit():
        ends = [at for at, _name in marks[1:]] + [int(now)]
        # The last step is still running until the model answers, so its time grows with each look.
        found["step_seconds"] = {name: max(0, end - at) for (at, name), end in zip(marks, ends) if name != "prepared"}
        found["step"] = "ready" if ready else marks[-1][1]
    if size.isdigit():
        found["model_disk_gb"] = round(int(size) / 1e9, 1)
    found.update(_parse_machine(machine))
    found["last_log_line"] = log.splitlines()[-1][-200:] if log else ""
    return found


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


class HostedModel:
    """
    `with EphemeralGpuLease(...) as lease, HostedModel(lease, max_usd=20) as model:` and then
    `model.ask` as the `transport_fn` of the translation passes.
    """

    def __init__(
        self,
        lease: Any,
        *,
        max_usd: float,
        model: str = HOSTED_MODEL,
        on_status: Optional[Callable[[str], None]] = None,
        cancel_check: Callable[[], bool] = lambda: False,
    ) -> None:
        self.lease = lease
        self.max_usd = float(max_usd)
        self.model = model
        self.base_url = ""
        self.stop_reason = ""
        self.output_tokens = 0
        self.answers = 0
        self._say = on_status or (lambda _text: None)
        self._cancelled = cancel_check
        self._last_answer = time.monotonic()
        self._waiting = 0
        self._lock = threading.Lock()
        self._places = threading.BoundedSemaphore(REQUESTS_AT_A_TIME)
        self._closed = threading.Event()
        self._tunnel: Optional[subprocess.Popen] = None
        self.telemetry: Dict[str, Any] = {}
        self._pages = 0
        self._util_total = 0.0
        self._util_count = 0

    # ---- what the server is doing ----

    def note_pages(self, pages: int) -> None:
        self._pages = max(self._pages, int(pages))

    def record(self, *, ready: bool = False) -> None:
        """Looks at the server and saves what it is doing. Never stops a run: a failed look is skipped."""
        try:
            reply = self._ssh([PROBE_COMMAND], timeout=30)
            found = parse_probe(reply.stdout, ready=ready) if reply.returncode == 0 else {}
            if not found:
                return
            lease = self.lease
            if "step_seconds" in found and ready:
                # Once the model answers, loading is over: keep the time measured at that moment.
                loaded = self.telemetry.get("step_seconds", {}).get("load")
                if self.telemetry.get("step") == "ready" and loaded is not None:
                    found["step_seconds"]["load"] = loaded
            before, ticks = self.telemetry.get("cpu_ticks"), found.get("cpu_ticks")
            if before and ticks and ticks[1] > before[1]:
                found["cpu_util_pct"] = round(100 * (1 - (ticks[0] - before[0]) / (ticks[1] - before[1])), 1)
            self.telemetry.update(found)
            self.telemetry.update(
                server_boot_and_ssh_s=getattr(lease, "boot_ready_s", 0.0),
                code_copy_s=round(max(0.0, getattr(lease, "setup_seconds", 0.0) - getattr(lease, "boot_ready_s", 0.0)), 2),
                seconds_since_order=round(time.monotonic() - lease.t_burst0),
                pages_done=self._pages,
                answers=self.answers,
                requests_open=self._waiting,
                output_tokens=self.output_tokens,
                cost_usd=round(self.spent_usd, 2),
            )
            used = float(found.get("gpu_mem_used_mb") or 0.0)
            util = float(found.get("gpu_util_pct") or 0.0)
            lease.peak_util = max(getattr(lease, "peak_util", 0.0), util)
            lease.peak_mem = max(getattr(lease, "peak_mem", 0.0), used)
            if ready:
                self._util_total += util
                self._util_count += 1
            lease.run_ledger.update_run(
                lease.run_id,
                completed_pages=self._pages,
                peak_gpu_util_pct=lease.peak_util,
                peak_gpu_mem_mb=lease.peak_mem,
                avg_gpu_util_pct=round(self._util_total / max(1, self._util_count), 1),
                estimated_cost_usd=round(self.spent_usd, 4),
                stage_timings_json=json.dumps(self.telemetry),
            )
            self._keep_history()
        except Exception as exc:
            record_runtime_incident("hosted_translation_model", "record", exc, severity="debug")

    def _keep_history(self) -> None:
        """Every look is added to one file per run, so the whole run can be read back afterwards."""
        storage = getattr(self.lease, "storage_manager", None)
        if storage is None:
            return
        folder = storage.base_dir / "gpu_telemetry"
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / f"{self.lease.run_id}.jsonl", "a", encoding="utf-8") as history:
            history.write(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **self.telemetry}) + "\n")

    def _progress_line(self) -> str:
        step = str(self.telemetry.get("step") or "")
        if step not in STEP_NAMES:
            return ""
        seconds = self.telemetry.get("step_seconds", {}).get(step, 0)
        size = f", {self.telemetry['model_disk_gb']} GB on disk" if step == "download" and "model_disk_gb" in self.telemetry else ""
        return f"{STEP_NAMES[step]} ({seconds // 60} min {seconds % 60} s{size}). Server cost Rs {self.spent_inr:.0f}."

    # ---- cost ----

    @property
    def spent_usd(self) -> float:
        """What the server has cost since it was ordered, start-up included."""
        return max(0.0, time.monotonic() - self.lease.t_burst0) / 3600.0 * getattr(self.lease, "hourly_usd", H100_HOURLY_USD_ESTIMATE)

    @property
    def spent_inr(self) -> float:
        return self.spent_usd * USD_TO_INR_APPROX

    def stop(self, reason: str) -> None:
        self.stop_reason = self.stop_reason or reason

    # ---- lifecycle ----

    def __enter__(self) -> "HostedModel":
        self.lease.run_ledger.update_run(self.lease.run_id, status="running", touch_heartbeat=True)
        started = self._ssh([build_remote_python_exec_arg(remote_start_script(self.model))], timeout=60)
        if started.returncode != 0:
            raise RuntimeError(f"The model could not be started: {started.stderr[-300:]}")
        port = _free_port()
        self.base_url = f"http://127.0.0.1:{port}/v1"
        self._open_tunnel(port)
        try:
            self._wait_until_ready(port)
        except BaseException:
            self._close()
            raise
        self._last_answer = time.monotonic()
        threading.Thread(target=self._watch, args=(port,), name="hosted-model-watch", daemon=True).start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.stop("the batch run ended")
        self._close()

    def _close(self) -> None:
        self._closed.set()
        with self._lock:
            tunnel, self._tunnel = self._tunnel, None
        if tunnel is not None:
            tunnel.terminate()

    def _ssh(self, command: List[str], timeout: float) -> "subprocess.CompletedProcess[str]":
        return subprocess.run(self.lease.ssh_base + command, capture_output=True, text=True, timeout=timeout, shell=False)

    def _open_tunnel(self, port: int) -> None:
        target = self.lease.ssh_base[-1]
        argv = self.lease.ssh_base[:-1] + [
            "-N", "-o", "ExitOnForwardFailure=yes", "-L", f"127.0.0.1:{port}:127.0.0.1:{_REMOTE_PORT}", target,
        ]
        with self._lock:
            if not self._closed.is_set():
                self._tunnel = subprocess.Popen(
                    argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                )

    def _keep_tunnel(self, port: int) -> None:
        if self._tunnel is not None and self._tunnel.poll() is not None:
            self._open_tunnel(port)

    def _ready(self) -> bool:
        try:
            with urlopen_no_redirect(f"{self.base_url}/models", timeout=10) as reply:
                return reply.status == 200
        except (OSError, http.client.HTTPException):
            return False

    def _wait_until_ready(self, port: int) -> None:
        deadline = time.monotonic() + _START_TIMEOUT_S
        while time.monotonic() < deadline:
            if self._ready():
                self.record(ready=True)
                self._say(f"The model is ready. The server has cost Rs {self.spent_inr:.0f} so far.")
                return
            if self._cancelled():
                raise HostedModelStopped("the batch was stopped by the user")
            if self.spent_usd >= self.max_usd:
                raise RuntimeError("The money for the server was used up before the model was ready.")
            self._keep_tunnel(port)
            self.lease.run_ledger.update_run(self.lease.run_id, touch_heartbeat=True)
            self.record()
            if self._progress_line():
                self._say(self._progress_line())
            try:
                alive = self._ssh([f"kill -0 $(cat {_REMOTE_DIR}/serve.pid) && echo ALIVE"], timeout=30)
                # Exit code 255 is a connection problem, not a stopped model.
                if alive.returncode not in (0, 255):
                    log = self._ssh([f"tail -c 600 {_REMOTE_DIR}/serve.log"], timeout=30).stdout
                    raise RuntimeError(f"The model stopped while starting: {log.strip()[-500:]}")
            except subprocess.TimeoutExpired:
                pass
            self._closed.wait(15)
        raise RuntimeError(f"The model was not ready after {_START_TIMEOUT_S // 60} minutes.")

    def _watch(self, port: int) -> None:
        """Every 20 seconds: money, silence, tunnel, and the heartbeat that the orphan watchdog checks."""
        while not self._closed.wait(20):
            if self.spent_usd >= self.max_usd:
                self.stop("the money for the server is used up")
            elif self._waiting and time.monotonic() - self._last_answer > _STALL_TIMEOUT_S:
                self.stop("the model stopped answering")
            elif self._cancelled():
                self.stop("the batch was stopped by the user")
            if self.stop_reason:
                return
            self._keep_tunnel(port)
            self.lease.run_ledger.update_run(self.lease.run_id, touch_heartbeat=True)
            self.record(ready=True)

    # ---- requests ----

    def ask(self, payload: Dict[str, Any]) -> str:
        body = json.dumps(
            {
                "model": SERVED_NAME,
                "messages": payload["messages"],
                "temperature": payload.get("temperature", 0.2),
                "max_tokens": _MAX_REPLY_TOKENS,
            }
        ).encode("utf-8")
        with self._lock:
            if not self._waiting:
                self._last_answer = time.monotonic()
            self._waiting += 1
        try:
            for attempt in range(_ATTEMPTS):
                if self.stop_reason:
                    raise HostedModelStopped(self.stop_reason)
                try:
                    with self._places:
                        if self.stop_reason:
                            raise HostedModelStopped(self.stop_reason)
                        return self._post(body)
                except urllib.error.HTTPError as exc:
                    if exc.code < 500 and exc.code != 429:
                        raise
                    error: Exception = exc
                except (OSError, http.client.HTTPException) as exc:
                    error = exc
                self._closed.wait(5 * (attempt + 1))
            raise error
        finally:
            with self._lock:
                self._waiting -= 1

    def _post(self, body: bytes) -> str:
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=body, headers={"Content-Type": "application/json"}
        )
        with urlopen_no_redirect(request, timeout=_REQUEST_TIMEOUT_S) as reply:
            data = json.loads(reply.read())
        choice = data["choices"][0]
        with self._lock:
            self._last_answer = time.monotonic()
            self.answers += 1
            self.output_tokens += int((data.get("usage") or {}).get("completion_tokens") or 0)
        if choice.get("finish_reason") == "length":
            raise ValueError("reply cut off")
        return str(choice["message"]["content"] or "")
