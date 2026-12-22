"""
services/service_mesh.py
------------------------
Phase 21: Foolproof Dual-Mode Loopback Microservice Architecture & Circuit Breaker.

Design Principles:
- 100% pure-Python stdlib (`http.server.ThreadingHTTPServer`, `urllib.request`, `hmac`).
  Zero `fastapi`, zero `redis`, zero `PySide6`, zero `ui/` imports.
- Dual-Mode Transport (`LOCALAI_MICROSERVICE_MODE` = `hybrid` | `inprocess` | `distributed`):
  * `inprocess`: Calls bounded service handlers directly in-process (0 extra RAM, 0 sockets).
  * `hybrid` (default): Uses loopback HTTP (`127.0.0.1`) when a service is healthy/configured,
    and automatically falls back in-process via the Circuit Breaker when stopped or degraded.
  * `distributed`: Routes RPC calls over loopback HTTP (`127.0.0.1:<port>`) with automatic
    circuit-breaker protection and optional in-process safety fallback.
- Security:
  * Strictly enforces loopback hosts (`127.0.0.1`, `localhost`, `::1`) — blocks SSRF.
  * Constant-time `hmac.compare_digest` verification of `X-LocalAI-Internal-Token` on RPCs.
"""

from __future__ import annotations

import hmac
import json
import os
import secrets
import threading
import time
import urllib.error
import urllib.request
from services.safe_http import urlopen_no_redirect
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

_ALLOWED_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_INTERNAL_TOKEN_HEADER = "X-LocalAI-Internal-Token"

_BOOT_TOKEN_LOCK = threading.Lock()
_BOOT_INTERNAL_TOKEN: Optional[str] = None


def get_internal_service_token() -> str:
    """Returns the shared internal loopback auth token (env override or per-boot secret)."""
    global _BOOT_INTERNAL_TOKEN
    env_tok = (os.environ.get("LOCALAI_INTERNAL_TOKEN") or "").strip()
    if env_tok:
        return env_tok
    with _BOOT_TOKEN_LOCK:
        if not _BOOT_INTERNAL_TOKEN:
            _BOOT_INTERNAL_TOKEN = secrets.token_hex(24)
        return _BOOT_INTERNAL_TOKEN


def verify_internal_service_token(provided: Optional[str], expected: Optional[str] = None) -> bool:
    """Constant-time verification of `X-LocalAI-Internal-Token`."""
    exp = expected if expected is not None else get_internal_service_token()
    prov = (provided or "").strip()
    if not prov or not exp:
        return False
    return hmac.compare_digest(prov, exp)


def validate_loopback_service_url(url: str) -> str:
    """Ensures a microservice URL targets strictly loopback (`127.0.0.1` / `localhost` / `::1`)."""
    parsed = urlparse((url or "").strip())
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported microservice URL scheme: '{parsed.scheme}'.")
    host = (parsed.hostname or "").strip().lower()
    if host not in _ALLOWED_LOOPBACK_HOSTS:
        raise ValueError(
            f"Blocked non-loopback microservice host '{host}'. Internal services must bind to 127.0.0.1."
        )
    return url.rstrip("/")


@dataclass(frozen=True)
class ServiceEndpointSpec:
    name: str
    display_name: str
    port: Optional[int]
    env_url_var: str
    owned_modules: str
    role: str


SERVICE_CATALOG: Tuple[ServiceEndpointSpec, ...] = (
    ServiceEndpointSpec(
        name="web_gateway",
        display_name="Web UI & API Gateway",
        port=8501,
        env_url_var="LOCALAI_WEB_GATEWAY_URL",
        owned_modules="web_app.py (Auth, Live Cockpit, Studio, Admin)",
        role="UI & session gateway — zero heavy ML weights when externalized.",
    ),
    ServiceEndpointSpec(
        name="ocr_service",
        display_name="Intake & OCR Service",
        port=8091,
        env_url_var="LOCALAI_OCR_SERVICE_URL",
        owned_modules="universal_parser, hybrid_page_router, fft_image_enhancer, ocr_pipeline",
        role="Parallel Tesseract OCR, digital layout extraction & 2D FFT scan cleanup.",
    ),
    ServiceEndpointSpec(
        name="grammar_rag_service",
        display_name="Grammar, QA & Offline RAG Service",
        port=8092,
        env_url_var="LOCALAI_GRAMMAR_SERVICE_URL",
        owned_modules="language_grammar_checker, enhance_safety_checker, offline_rag_engine",
        role="Parallel grammar checks, word-level diffs, safety gate & SQLite FTS5 RAG.",
    ),
    ServiceEndpointSpec(
        name="export_service",
        display_name="Precision Layout & Export Service",
        port=8093,
        env_url_var="LOCALAI_EXPORT_SERVICE_URL",
        owned_modules="universal_exact_exporter, layout_math, layout_pdf_engine, themed_book_exporter",
        role="Exact-fidelity PDF/OOXML/HTML export & Tier 2 Yanfu/DocTranslater isolation.",
    ),
    ServiceEndpointSpec(
        name="translation_service",
        display_name="Translation & Model Inference Service",
        port=8099,
        env_url_var="LOCALAI_TRANSLATION_SERVICE_URL",
        owned_modules="indictrans_openai_bridge, indictrans2_translator, translation_models, script_guard",
        role="Serialized local IndicTrans2 inference slot, ModelMemoryManager & TM Cache.",
    ),
    ServiceEndpointSpec(
        name="orchestrator",
        display_name="Job Orchestrator & Self-Healer",
        port=None,
        env_url_var="",
        owned_modules="job_coordinator, background_job_runner, pipeline_controller, self_healer",
        role="Per-page checkpoints, Pause/Resume/Cancel controls & crash recovery.",
    ),
)

SERVICE_BY_NAME: Dict[str, ServiceEndpointSpec] = {s.name: s for s in SERVICE_CATALOG}


class CircuitBreaker:
    """Thread-safe CLOSED -> OPEN -> HALF_OPEN circuit breaker for loopback RPC calls."""

    def __init__(self, *, failure_threshold: int = 3, cooldown_seconds: float = 30.0) -> None:
        self._lock = threading.Lock()
        self._failure_threshold = max(1, int(failure_threshold))
        self._cooldown_seconds = max(1.0, float(cooldown_seconds))
        self._consecutive_failures = 0
        self._opened_at: Optional[float] = None
        self._total_fallbacks = 0
        self._total_remote_ok = 0
        self._last_error = ""

    def state(self, now: Optional[float] = None) -> str:
        t = time.monotonic() if now is None else now
        with self._lock:
            if self._opened_at is None:
                return "CLOSED"
            if (t - self._opened_at) >= self._cooldown_seconds:
                return "HALF_OPEN"
            return "OPEN"

    def allow_remote_call(self, now: Optional[float] = None) -> bool:
        return self.state(now=now) in ("CLOSED", "HALF_OPEN")

    def record_success(self) -> None:
        with self._lock:
            self._consecutive_failures = 0
            self._opened_at = None
            self._total_remote_ok += 1
            self._last_error = ""

    def record_failure(self, error_msg: str = "", now: Optional[float] = None) -> str:
        t = time.monotonic() if now is None else now
        with self._lock:
            self._consecutive_failures += 1
            self._total_fallbacks += 1
            self._last_error = str(error_msg or "")[:240]
            if self._consecutive_failures >= self._failure_threshold:
                self._opened_at = t
                return "OPEN"
            return "CLOSED"

    def record_inprocess_fallback(self) -> None:
        with self._lock:
            self._total_fallbacks += 1

    def reset(self) -> None:
        with self._lock:
            self._consecutive_failures = 0
            self._opened_at = None
            self._last_error = ""

    def snapshot(self) -> Dict[str, Any]:
        st = self.state()
        with self._lock:
            return {
                "state": st,
                "consecutive_failures": self._consecutive_failures,
                "total_remote_ok": self._total_remote_ok,
                "total_fallbacks": self._total_fallbacks,
                "last_error": self._last_error,
            }


def get_microservice_mode() -> str:
    raw = (os.environ.get("LOCALAI_MICROSERVICE_MODE") or "hybrid").strip().lower()
    if raw in ("inprocess", "hybrid", "distributed"):
        return raw
    return "hybrid"


class MicroserviceClient:
    """
    Foolproof dual-mode RPC client with circuit breaker and automatic in-process fallback.
    """

    def __init__(
        self,
        *,
        mode: Optional[str] = None,
        failure_threshold: int = 3,
        cooldown_seconds: float = 30.0,
        http_caller: Optional[Callable[[str, Dict[str, Any], Dict[str, str], float], Dict[str, Any]]] = None,
    ) -> None:
        self._mode_override = mode
        self._http_caller = http_caller
        self._breakers: Dict[str, CircuitBreaker] = {
            spec.name: CircuitBreaker(
                failure_threshold=failure_threshold,
                cooldown_seconds=cooldown_seconds,
            )
            for spec in SERVICE_CATALOG
        }

    @property
    def mode(self) -> str:
        return (self._mode_override or get_microservice_mode()).strip().lower()

    def get_breaker(self, service_name: str) -> CircuitBreaker:
        if service_name not in self._breakers:
            self._breakers[service_name] = CircuitBreaker()
        return self._breakers[service_name]

    def resolve_service_url(self, service_name: str) -> Optional[str]:
        spec = SERVICE_BY_NAME.get(service_name)
        if spec is None or spec.port is None:
            return None
        env_url = (os.environ.get(spec.env_url_var) or "").strip() if spec.env_url_var else ""
        if env_url:
            return validate_loopback_service_url(env_url)
        if self.mode == "distributed":
            return f"http://127.0.0.1:{spec.port}"
        return None

    def _default_http_post(
        self,
        url: str,
        payload: Dict[str, Any],
        headers: Dict[str, str],
        timeout: float,
    ) -> Dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urlopen_no_redirect(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise RuntimeError("Microservice RPC returned non-JSON-object payload.")
            return data

    def call(
        self,
        service_name: str,
        action: str,
        payload: Dict[str, Any],
        *,
        fallback_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
        timeout: float = 15.0,
    ) -> Dict[str, Any]:
        """
        Routes `(service_name, action)` to a loopback HTTP microservice when active & healthy;
        automatically falls back to `fallback_fn(payload)` in-process on any transport failure
        or when running in `inprocess` / `hybrid` (unconfigured remote) mode.
        """
        breaker = self.get_breaker(service_name)
        base_url = None if self.mode == "inprocess" else self.resolve_service_url(service_name)

        if base_url and breaker.allow_remote_call():
            rpc_url = f"{base_url}/rpc/{action.lstrip('/')}"
            headers = {
                "Content-Type": "application/json; charset=utf-8",
                _INTERNAL_TOKEN_HEADER: get_internal_service_token(),
            }
            caller = self._http_caller or self._default_http_post
            try:
                res = caller(rpc_url, payload, headers, timeout)
                breaker.record_success()
                return res
            except Exception as exc:
                breaker.record_failure(str(exc))
                return fallback_fn(payload)

        if base_url and not breaker.allow_remote_call():
            breaker.record_inprocess_fallback()
        return fallback_fn(payload)

    def reset_all_breakers(self) -> None:
        for br in self._breakers.values():
            br.reset()

    def get_mesh_status(self, *, probe_http: bool = False, timeout: float = 0.8) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for spec in SERVICE_CATALOG:
            br = self.get_breaker(spec.name).snapshot()
            remote_url = None
            try:
                remote_url = self.resolve_service_url(spec.name)
            except ValueError:
                remote_url = None

            http_healthy = False
            latency_ms: Optional[float] = None
            if probe_http and remote_url:
                t0 = time.perf_counter()
                try:
                    req = urllib.request.Request(f"{remote_url}/health", method="GET")
                    with urlopen_no_redirect(req, timeout=timeout) as resp:
                        http_healthy = 200 <= getattr(resp, "status", 200) < 300
                        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                except Exception:
                    http_healthy = False

            if spec.port is None:
                transport = "in-process"
                health_badge = "🟢 Active (In-Process)"
            elif remote_url and http_healthy:
                transport = f"loopback :{spec.port}"
                health_badge = f"🟢 Healthy ({latency_ms} ms)"
            elif br["state"] == "OPEN":
                transport = "auto-fallback"
                health_badge = "🟡 Circuit Open (In-Process Fallback)"
            elif remote_url:
                transport = f"loopback :{spec.port} (fallback)"
                health_badge = "🟡 Remote Offline (In-Process Fallback)"
            else:
                transport = "in-process"
                health_badge = "🟢 Ready (In-Process)"

            rows.append({
                **asdict(spec),
                "mode": self.mode,
                "transport": transport,
                "remote_url": remote_url or "",
                "http_healthy": http_healthy,
                "latency_ms": latency_ms,
                "health_badge": health_badge,
                "circuit_state": br["state"],
                "total_remote_ok": br["total_remote_ok"],
                "total_fallbacks": br["total_fallbacks"],
                "last_error": br["last_error"],
            })
        return rows


def create_rpc_microservice_server(
    service_name: str,
    *,
    host: str = "127.0.0.1",
    port: int,
    handlers: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]],
    internal_token: Optional[str] = None,
) -> ThreadingHTTPServer:
    """
    Creates a loopback-only stdlib `ThreadingHTTPServer` exposing:
      - `GET /health`
      - `POST /rpc/<action>` (protected by `X-LocalAI-Internal-Token`)
    """
    if host not in _ALLOWED_LOOPBACK_HOSTS:
        raise ValueError(f"Microservice '{service_name}' must bind strictly to loopback, got '{host}'.")

    expected_token = internal_token if internal_token is not None else get_internal_service_token()

    class _RPCHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, body: Dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.rstrip("/") == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "service": service_name,
                        "host": host,
                        "port": port,
                        "actions": sorted(handlers.keys()),
                    },
                )
                return
            self._send_json(404, {"error": f"Not found: {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            provided = self.headers.get(_INTERNAL_TOKEN_HEADER, "")
            if not verify_internal_service_token(provided, expected_token):
                self._send_json(401, {"error": "Unauthorized: invalid or missing internal service token."})
                return
            if not self.path.startswith("/rpc/"):
                self._send_json(404, {"error": f"Unsupported endpoint: {self.path}"})
                return
            action = self.path[len("/rpc/") :].strip("/")
            fn = handlers.get(action)
            if fn is None:
                self._send_json(404, {"error": f"Unknown RPC action '{action}' on '{service_name}'."})
                return
            try:
                clen = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(max(0, clen))
                payload = json.loads(raw.decode("utf-8")) if raw else {}
                out = fn(payload if isinstance(payload, dict) else {})
                self._send_json(200, out if isinstance(out, dict) else {"result": out})
            except Exception as exc:
                self._send_json(500, {"error": str(exc), "service": service_name, "action": action})

    return ThreadingHTTPServer((host, int(port)), _RPCHandler)


_DEFAULT_MESH_LOCK = threading.Lock()
_DEFAULT_MESH_CLIENT: Optional[MicroserviceClient] = None


def get_default_microservice_client() -> MicroserviceClient:
    global _DEFAULT_MESH_CLIENT
    with _DEFAULT_MESH_LOCK:
        if _DEFAULT_MESH_CLIENT is None:
            _DEFAULT_MESH_CLIENT = MicroserviceClient()
        return _DEFAULT_MESH_CLIENT
