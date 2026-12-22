"""
services/indictrans_openai_bridge.py
------------------------------------
Phase 19: Pure-stdlib OpenAI-Compatible Loopback Bridge for Local IndicTrans2.

Features:
- Zero external web frameworks (`http.server.ThreadingHTTPServer` only; no FastAPI).
- Strictly bound to `127.0.0.1` (default port `8099`, env `LOCALAI_BRIDGE_PORT`).
- Exposes `GET /health` and `POST /v1/chat/completions`.
- Non-LLM translation adapter:
  * Ignores `system` messages; extracts only `user` content and strips `"Translate to ...:"` wrappers.
  * Parses `source_lang` & `target_lang` from `model` (e.g., `indictrans2:eng->hin`).
  * Masks & restores LaTeX formulas (`$$...$$`, `$...$`, `\\[...\\]`, `\\(...\\)`),
    fenced/inline code, and HTML/Markdown tags (`__MATH_0__`, `__CODE_0__`, `__TAG_0__`).
  * Calls `IndicTrans2Translator.translate_batch(texts, source, target)` under
    `indictrans2_inference_slot` to prevent OOM under concurrent requests.
  * Verifies non-Latin outputs with `translation.script_guard.verify_target_script`.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.request
from services.safe_http import urlopen_no_redirect
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Tuple

from services.thread_manager import indictrans2_inference_slot
from translation.script_guard import verify_target_script
from translation.translator_factory import get_translator

DEFAULT_BRIDGE_HOST = "127.0.0.1"
DEFAULT_BRIDGE_PORT = 8099

# Ordered masking patterns (longest/most-specific first!)
_PROTECTED_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("CODE", re.compile(r"```[\s\S]*?```")),
    ("MATH", re.compile(r"\$\$[\s\S]*?\$\$")),
    ("MATH", re.compile(r"\\\[[\s\S]*?\\\]")),
    ("MATH", re.compile(r"\\\([\s\S]*?\\\)")),
    ("MATH", re.compile(r"(?<!\\)\$(?!\$)([^$\n]+?)(?<!\\)\$")),
    ("CODE", re.compile(r"`[^`\n]+`")),
    ("TAG", re.compile(r"</?[A-Za-z][A-Za-z0-9_-]*(?:\s+[^<>]*)?/?>")),
)

_WRAPPER_PREFIX_RE = re.compile(
    r"^\s*(?:please\s+)?translate(?:\s+the\s+following(?:\s+text)?)?(?:\s+from\s+[A-Za-z0-9_\-\s]+?)?(?:\s+(?:in)?to\s+[A-Za-z0-9_\-\s]+?)?\s*:\s*",
    re.IGNORECASE,
)

_MODEL_PAIR_RE = re.compile(r"([A-Za-z]{2,8})\s*(?:->|to|_to_)\s*([A-Za-z]{2,8})", re.IGNORECASE)


def mask_protected_segments(text: str) -> Tuple[str, Dict[str, str]]:
    """
    Replaces LaTeX formulas, code blocks/spans, and HTML/Markdown tags with deterministic
    placeholders (`__MATH_0__`, `__CODE_0__`, `__TAG_0__`) so NMT never corrupts them.
    """
    mapping: Dict[str, str] = {}
    counters: Dict[str, int] = {"MATH": 0, "CODE": 0, "TAG": 0}
    masked = text or ""

    for prefix, pattern in _PROTECTED_PATTERNS:
        def _repl(match: re.Match[str], _p: str = prefix) -> str:
            idx = counters[_p]
            counters[_p] += 1
            token = f"__{_p}_{idx}__"
            mapping[token] = match.group(0)
            return token

        masked = pattern.sub(_repl, masked)

    return masked, mapping


def restore_protected_segments(text: str, mapping: Dict[str, str]) -> str:
    """Restores masked placeholders cleanly, tolerating minor whitespace/case drift from NMT."""
    if not mapping:
        return text
    restored = text
    for token, original in mapping.items():
        if token in restored:
            restored = restored.replace(token, original)
            continue
        # Tolerate NMT inserting spaces inside underscores, e.g. `__ MATH_0 __`
        inner = token.strip("_")
        fuzzy = re.compile(r"_\s*_\s*" + re.escape(inner).replace(r"\_", r"\s*_\s*") + r"\s*_\s*_", re.IGNORECASE)
        if fuzzy.search(restored):
            restored = fuzzy.sub(lambda _m, _o=original: _o, restored, count=1)
        else:
            # Guarantee protected math/tag is never silently dropped
            restored = f"{restored} {original}".strip()
    return restored


def parse_model_language_pair(model_field: str) -> Tuple[str, str]:
    """
    Parses `(source_lang, target_lang)` from an OpenAI `model` string such as
    `indictrans2:eng->hin`, falling back to env vars `LOCALAI_BRIDGE_SOURCE_LANG` /
    `LOCALAI_BRIDGE_TARGET_LANG` (`eng` -> `hin`).
    """
    default_src = os.environ.get("LOCALAI_BRIDGE_SOURCE_LANG", "eng").strip().lower() or "eng"
    default_tgt = os.environ.get("LOCALAI_BRIDGE_TARGET_LANG", "hin").strip().lower() or "hin"
    raw = (model_field or "").strip()
    m = _MODEL_PAIR_RE.search(raw)
    if m:
        return m.group(1).lower(), m.group(2).lower()
    return default_src, default_tgt


def extract_user_translation_text(messages: List[Dict[str, Any]]) -> str:
    """Ignores `system` messages and extracts only the clean `user` text payload."""
    user_parts: List[str] = []
    for msg in messages or []:
        if str(msg.get("role", "")).strip().lower() != "user":
            continue
        content = msg.get("content", "")
        if isinstance(content, list):
            # OpenAI multi-part content format
            text_chunks = [
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            ]
            content_str = "\n".join(text_chunks)
        else:
            content_str = str(content or "")
        cleaned = _WRAPPER_PREFIX_RE.sub("", content_str).strip()
        if cleaned:
            user_parts.append(cleaned)
    return "\n\n".join(user_parts).strip()


def _strip_placeholders(text: str) -> str:
    return re.sub(r"__(?:MATH|CODE|TAG)_\d+__", " ", text or "").strip()


def handle_chat_completion_payload(
    payload: Dict[str, Any],
    *,
    translator: Optional[Any] = None,
    verify_script: bool = True,
) -> Dict[str, Any]:
    """
    Pure-Python OpenAI `/v1/chat/completions` handler backed by local `IndicTrans2Translator`.
    Masks formulas/code/tags, invokes `translate_batch(texts, source, target)` under
    `indictrans2_inference_slot`, restores protected spans, and validates target script.
    """
    model_str = str(payload.get("model") or "indictrans2:eng->hin")
    messages = payload.get("messages") or []
    src_lang, tgt_lang = parse_model_language_pair(model_str)
    user_text = extract_user_translation_text(messages)

    if not user_text:
        translated_final = ""
    elif src_lang == tgt_lang:
        translated_final = user_text
    else:
        masked_text, placeholder_map = mask_protected_segments(user_text)
        prose_only = _strip_placeholders(masked_text)

        if not prose_only:
            # Pure formula / code / tag block — return verbatim with 0 NMT distortion
            translated_final = user_text
        else:
            active_tr = translator
            if active_tr is None:
                os.environ.setdefault("OMP_NUM_THREADS", "1")
                active_tr = get_translator("indictrans2")
            if hasattr(active_tr, "configure_decoding"):
                try:
                    active_tr.configure_decoding(num_beams=1, batch_size=1)
                except Exception:
                    pass

            paragraphs = [p for p in masked_text.split("\n\n") if p.strip()]
            req_job_id = f"bridge_{uuid.uuid4().hex[:10]}"
            with indictrans2_inference_slot(job_id=req_job_id, tenant_id="bridge"):
                if hasattr(active_tr, "translate_batch"):
                    outputs = active_tr.translate_batch(paragraphs, src_lang, tgt_lang)
                    out_texts = [
                        (o.translated_text if hasattr(o, "translated_text") else str(o))
                        for o in outputs
                    ]
                else:
                    out_texts = [
                        active_tr.translate(p, src_lang, tgt_lang).translated_text
                        for p in paragraphs
                    ]

            joined_out = "\n\n".join(out_texts)
            if verify_script:
                out_prose_only = _strip_placeholders(joined_out)
                chk = verify_target_script(prose_only, out_prose_only, src_lang, tgt_lang, min_ratio=0.05)
                if not chk["ok"]:
                    raise RuntimeError(f"IndicTrans2 bridge script verification failed: {chk['reason']}")

            translated_final = restore_protected_segments(joined_out, placeholder_map)

    now_ts = int(time.time())
    prompt_toks = max(1, len(user_text.split()))
    comp_toks = max(1, len(translated_final.split()))
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
        "object": "chat.completion",
        "created": now_ts,
        "model": model_str,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": translated_final},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
            "total_tokens": prompt_toks + comp_toks,
        },
    }


def is_bridge_healthy(
    base_url: Optional[str] = None,
    *,
    timeout: float = 1.0,
) -> bool:
    """Checks `GET /health` on the local loopback bridge (strictly 127.0.0.1)."""
    port = int(os.environ.get("LOCALAI_BRIDGE_PORT", str(DEFAULT_BRIDGE_PORT)))
    url = (base_url or f"http://{DEFAULT_BRIDGE_HOST}:{port}").rstrip("/")
    if not (url.startswith("http://127.0.0.1:") or url.startswith("http://localhost:")):
        return False
    try:
        req = urllib.request.Request(f"{url}/health", method="GET")
        with urlopen_no_redirect(req, timeout=timeout) as resp:
            return 200 <= getattr(resp, "status", 200) < 300
    except Exception:
        return False


def create_bridge_server(
    *,
    host: str = DEFAULT_BRIDGE_HOST,
    port: Optional[int] = None,
    translator: Optional[Any] = None,
) -> ThreadingHTTPServer:
    """Creates a loopback-only `ThreadingHTTPServer` exposing `/health` and `/v1/chat/completions`."""
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError(f"Bridge must bind strictly to loopback (127.0.0.1), got '{host}'.")
    resolved_port = int(port if port is not None else os.environ.get("LOCALAI_BRIDGE_PORT", str(DEFAULT_BRIDGE_PORT)))

    class _BridgeHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # Keep stdout clean; structured errors returned in JSON

        def _send_json(self, status_code: int, body: Dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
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
                        "engine": "indictrans2",
                        "host": host,
                        "port": resolved_port,
                    },
                )
                return
            self._send_json(404, {"error": {"message": f"Not found: {self.path}"}})

        def do_POST(self) -> None:  # noqa: N802
            if self.path.rstrip("/") != "/v1/chat/completions":
                self._send_json(404, {"error": {"message": f"Unsupported endpoint: {self.path}"}})
                return
            try:
                content_len = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": {"message": "Invalid Content-Length header", "type": "invalid_request_error"}})
                return
            if content_len < 0 or content_len > 4 * 1024 * 1024:
                self._send_json(413, {"error": {"message": "Request body exceeds 4 MB limit", "type": "payload_too_large"}})
                return
            try:
                raw_body = self.rfile.read(content_len)
                payload = json.loads(raw_body.decode("utf-8"))
                if not isinstance(payload, dict):
                    self._send_json(400, {"error": {"message": "JSON body must be an object", "type": "invalid_request_error"}})
                    return
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(400, {"error": {"message": "Malformed JSON payload", "type": "invalid_request_error"}})
                return
            try:
                result = handle_chat_completion_payload(payload, translator=translator)
                self._send_json(200, result)
            except Exception as exc:
                self._send_json(500, {"error": {"message": str(exc), "type": "translation_bridge_error"}})

    return ThreadingHTTPServer((host, resolved_port), _BridgeHandler)


# ---- Managed In-Process Loopback Bridge Lifecycle (for Self-Healing & On-Demand Auto-Start) ----

_BRIDGE_LOCK = threading.Lock()
_BRIDGE_STATE: Dict[str, Any] = {
    "server": None,
    "thread": None,
    "port": None,
    "started_at": None,
    "last_error": "",
}


def get_bridge_runtime_status(
    *,
    port: Optional[int] = None,
    probe_health: bool = False,
    health_check_fn: Optional[Callable[[str], bool]] = None,
) -> Dict[str, Any]:
    """Returns current status of the managed loopback IndicTrans2 OpenAI bridge."""
    resolved_port = int(
        port
        if port is not None
        else (_BRIDGE_STATE.get("port") or os.environ.get("LOCALAI_BRIDGE_PORT", str(DEFAULT_BRIDGE_PORT)))
    )
    url = f"http://{DEFAULT_BRIDGE_HOST}:{resolved_port}"
    with _BRIDGE_LOCK:
        thr = _BRIDGE_STATE.get("thread")
        srv = _BRIDGE_STATE.get("server")
        managed_running = bool(srv is not None and thr is not None and thr.is_alive())
        last_err = str(_BRIDGE_STATE.get("last_error") or "")
        started_at = _BRIDGE_STATE.get("started_at")

    healthy = False
    if probe_health:
        hc = health_check_fn or (lambda u: is_bridge_healthy(u, timeout=1.0))
        try:
            healthy = bool(hc(url))
        except Exception:
            healthy = False

    return {
        "url": url,
        "port": resolved_port,
        "managed_running": managed_running,
        "healthy": healthy or managed_running if not probe_health else healthy,
        "started_at": started_at,
        "last_error": last_err,
    }


def start_bridge_background(
    *,
    port: Optional[int] = None,
    translator: Optional[Any] = None,
    health_check_fn: Optional[Callable[[str], bool]] = None,
    server_factory: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """
    Starts the loopback-only IndicTrans2 OpenAI bridge (`127.0.0.1:<port>`) in a daemon thread
    if not already running/healthy. Safe to call repeatedly (idempotent).
    """
    resolved_port = int(port if port is not None else os.environ.get("LOCALAI_BRIDGE_PORT", str(DEFAULT_BRIDGE_PORT)))
    url = f"http://{DEFAULT_BRIDGE_HOST}:{resolved_port}"
    hc = health_check_fn or (lambda u: is_bridge_healthy(u, timeout=0.8))

    with _BRIDGE_LOCK:
        thr = _BRIDGE_STATE.get("thread")
        srv = _BRIDGE_STATE.get("server")
        if srv is not None and thr is not None and thr.is_alive() and _BRIDGE_STATE.get("port") == resolved_port:
            return {
                "started": False,
                "running": True,
                "already_running": True,
                "url": url,
                "port": resolved_port,
                "detail": f"Managed IndicTrans2 bridge already running on {url}.",
                "error": "",
            }

        try:
            if hc(url):
                return {
                    "started": False,
                    "running": True,
                    "already_running": True,
                    "url": url,
                    "port": resolved_port,
                    "detail": f"External IndicTrans2 bridge already healthy on {url}.",
                    "error": "",
                }
        except Exception:
            pass

        factory = server_factory or create_bridge_server
        try:
            server = factory(host=DEFAULT_BRIDGE_HOST, port=resolved_port, translator=translator)
        except Exception as exc:
            _BRIDGE_STATE["last_error"] = str(exc)
            return {
                "started": False,
                "running": False,
                "already_running": False,
                "url": url,
                "port": resolved_port,
                "detail": f"Could not bind loopback bridge on {url}: {exc}",
                "error": str(exc),
            }

        def _serve() -> None:
            try:
                server.serve_forever(poll_interval=0.25)
            except Exception as exc:  # pragma: no cover
                with _BRIDGE_LOCK:
                    _BRIDGE_STATE["last_error"] = str(exc)

        t = threading.Thread(target=_serve, name=f"indictrans2-bridge-{resolved_port}", daemon=True)
        t.start()
        _BRIDGE_STATE["server"] = server
        _BRIDGE_STATE["thread"] = t
        _BRIDGE_STATE["port"] = resolved_port
        _BRIDGE_STATE["started_at"] = time.time()
        _BRIDGE_STATE["last_error"] = ""

    return {
        "started": True,
        "running": True,
        "already_running": False,
        "url": url,
        "port": resolved_port,
        "detail": f"Started managed IndicTrans2 OpenAI bridge on {url}/v1.",
        "error": "",
    }


def stop_bridge_background() -> Dict[str, Any]:
    """Stops the managed in-process loopback bridge cleanly if running."""
    with _BRIDGE_LOCK:
        srv = _BRIDGE_STATE.get("server")
        thr = _BRIDGE_STATE.get("thread")
        port = _BRIDGE_STATE.get("port")
        _BRIDGE_STATE["server"] = None
        _BRIDGE_STATE["thread"] = None
        _BRIDGE_STATE["port"] = None
        _BRIDGE_STATE["started_at"] = None

    if srv is None:
        return {"stopped": False, "detail": "No managed IndicTrans2 bridge was running."}

    try:
        srv.shutdown()
    except Exception:
        pass
    try:
        srv.server_close()
    except Exception:
        pass
    if thr is not None and thr.is_alive():
        thr.join(timeout=2.0)

    return {
        "stopped": True,
        "port": port,
        "detail": f"Stopped managed IndicTrans2 bridge on port {port}.",
    }
