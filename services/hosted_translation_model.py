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
from services.safe_http import urlopen_no_redirect

# The open model with the fewest errors in Indian languages in Intento's 2026 benchmark. Apache 2.0.
# The FP8 build leaves half of the H100's memory for parallel requests.
HOSTED_MODEL = "RedHatAI/gemma-4-31B-it-FP8-dynamic"
SERVED_NAME = "hosted-translation-model"
_VLLM_PACKAGE = "vllm>=0.19.1"
_REMOTE_PORT = 8000
_REMOTE_DIR = "/opt/hosted-model"
PARALLEL_REQUESTS = 256

_START_TIMEOUT_S = 45 * 60  # installing vLLM and downloading 33 GB
_STALL_TIMEOUT_S = 12 * 60
_REQUEST_TIMEOUT_S = 600
_MAX_REPLY_TOKENS = 4096
_ATTEMPTS = 3


class HostedModelStopped(RuntimeError):
    """The model no longer accepts requests. The message says why."""


def remote_start_script(model: str = HOSTED_MODEL) -> str:
    """Python source that installs and starts the model on the GPU server, detached from the SSH session."""
    serve = (
        f"exec {_REMOTE_DIR}/venv/bin/vllm serve {model} --served-model-name {SERVED_NAME} "
        f"--host 127.0.0.1 --port {_REMOTE_PORT} --max-model-len 8192 --max-num-seqs {PARALLEL_REQUESTS} "
        """--limit-mm-per-prompt '{"image": 0, "audio": 0}'"""
    )
    script = "\n".join(
        [
            "set -e",
            f"export HF_HOME={_REMOTE_DIR}/hf",
            f"[ -x {_REMOTE_DIR}/venv/bin/vllm ] || python3 -m venv {_REMOTE_DIR}/venv",
            f"[ -x {_REMOTE_DIR}/venv/bin/vllm ] || {_REMOTE_DIR}/venv/bin/pip install -q '{_VLLM_PACKAGE}'",
            serve,
        ]
    )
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
        self._closed = threading.Event()
        self._tunnel: Optional[subprocess.Popen] = None

    # ---- cost ----

    @property
    def spent_usd(self) -> float:
        """What the server has cost since it was ordered, start-up included."""
        return max(0.0, time.monotonic() - self.lease.t_burst0) / 3600.0 * H100_HOURLY_USD_ESTIMATE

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
                self._say(f"The model is ready. The server has cost Rs {self.spent_inr:.0f} so far.")
                return
            if self._cancelled():
                raise HostedModelStopped("the batch was stopped by the user")
            if self.spent_usd >= self.max_usd:
                raise RuntimeError("The money for the server was used up before the model was ready.")
            self._keep_tunnel(port)
            self.lease.run_ledger.update_run(self.lease.run_id, touch_heartbeat=True)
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
