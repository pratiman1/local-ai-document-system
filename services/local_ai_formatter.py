"""
services/local_ai_formatter.py
------------------------------
Phase 8: Local Offline AI Proofreading & Page Formatting Assistant (Ollama / Loopback OpenAI-Compatible)
with Automatic Deterministic Rule-Based Fallback.

Security Guarantees:
- SSRF Protection: NEVER accepts arbitrary user-supplied URLs. Only connects to an
  admin-configured loopback URL via `LOCALAI_LOCAL_LLM_URL` (validated strictly to
  `http://127.0.0.1:...` or `http://localhost:...` or `http://[::1]:...`) when
  `LOCALAI_ENABLE_LOCAL_LLM=true`.
- Safety Verification: Every Local AI grammar/formatting output is verified via
  `EnhanceSafetyChecker.check_safety()` so numbers, dates, and script integrity are preserved.
- Automatic Fallback: If Ollama is disabled or unreachable, seamlessly falls back to
  deterministic offline rules (`OfflineEnhancer` + line-wrap/bullet/punctuation cleaners).
- 100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import difflib
import html as html_lib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from services.safe_http import urlopen_no_redirect
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from config.languages import SUPPORTED_LANGUAGES
from services.book_quality_state import OK, is_untranslated, mark_not_polished, mark_polished, page_state, summarize_book_quality
from services.enhance_safety_checker import EnhanceSafetyChecker
from services.offline_enhancer import OfflineEnhancer
from services.proofreading_suggester import generate_offline_suggestions


def _resolve_language_name(target_lang: str) -> str:
    """Maps ISO/FLORES 3-letter codes (e.g. 'hin') to readable language names ('Hindi') for LLM prompts."""
    code = (target_lang or "").strip().lower()
    if code in SUPPORTED_LANGUAGES:
        return SUPPORTED_LANGUAGES[code].name
    return (target_lang or "Hindi").strip()

DEFAULT_LOCAL_LLM_URL = "http://127.0.0.1:11434/v1"
_ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

SUGGESTED_LOCAL_MODELS: Dict[str, Dict[str, str]] = {
    "qwen2.5:1.5b-instruct": {
        "label": "Qwen 2.5 1.5B Instruct (Fast CPU VPS — 2–4 GB RAM)",
        "ram_gb": "~1.1 GB",
        "strength": "Fast Indic & English grammar/formatting on CPU-only servers",
    },
    "qwen2.5:0.5b": {
        "label": "Qwen 2.5 0.5B (Ultra-Fast Low-RAM VPS)",
        "ram_gb": "~0.4 GB",
        "strength": "Instant CPU response on 2 GB RAM servers without swap",
    },
    "qwen2.5:3b-instruct": {
        "label": "Qwen 2.5 3B Instruct (Recommended — 8 GB RAM)",
        "ram_gb": "~2.5 GB",
        "strength": "Fast, strong Hindi/Indic & English grammar + clean paragraph formatting",
    },
    "gemma2:2b": {
        "label": "Gemma 2 2B (Ultra-Lightweight)",
        "ram_gb": "~1.8 GB",
        "strength": "Ultra-fast line-wrap cleanup and lightweight formatting on 8 GB servers",
    },
    "llama3.2:3b": {
        "label": "Llama 3.2 3B",
        "ram_gb": "~2.3 GB",
        "strength": "Balanced English prose structure and bullet/heading formatting",
    },
    "qwen2.5:7b-instruct": {
        "label": "Qwen 2.5 7B Instruct (16 GB+ RAM)",
        "ram_gb": "~5.2 GB",
        "strength": "Higher literary accuracy for complex books on 16 GB+ RAM servers",
    },
}


def validate_local_llm_url(url: str) -> str:
    """
    Validates that a local LLM URL is strictly an HTTP loopback address
    (`127.0.0.1`, `localhost`, or `::1`). Fail-closed against SSRF.
    """
    raw = (url or "").strip()
    if not raw:
        raise ValueError("Local LLM URL cannot be empty.")
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme.lower() != "http":
        raise ValueError(f"Local LLM URL must use 'http://' scheme (got '{parsed.scheme}').")
    if parsed.username or parsed.password:
        raise ValueError("Credentials in Local LLM URL are forbidden.")
    host = (parsed.hostname or "").strip().lower()
    if host not in _ALLOWED_LOOPBACK_HOSTS:
        raise ValueError(
            f"SSRF Guard: Local LLM host '{host}' is not a loopback address. "
            "Only 127.0.0.1, localhost, or ::1 are permitted."
        )
    return raw.rstrip("/")


def is_local_llm_enabled() -> bool:
    return os.environ.get("LOCALAI_ENABLE_LOCAL_LLM", "false").strip().lower() in ("1", "true", "yes", "on")


def get_configured_local_llm_url() -> Optional[str]:
    """
    Returns the validated admin-configured loopback URL if enabled, else None.
    Phase 1: Dynamically checks `RuntimeSecretsService` (`ollama_host_url`) first so
    Admin updates take effect immediately without restarting the server.
    """
    if not is_local_llm_enabled():
        return None
    raw = ""
    try:
        from services.runtime_secrets import get_runtime_secrets_service
        vault_url, _ = get_runtime_secrets_service().resolve("ollama_host_url", require_enabled=False)
        if vault_url:
            clean_v = vault_url.strip().rstrip("/")
            raw = clean_v if clean_v.endswith("/v1") else f"{clean_v}/v1"
    except Exception:
        raw = ""
    if not raw:
        raw = os.environ.get("LOCALAI_LOCAL_LLM_URL", DEFAULT_LOCAL_LLM_URL).strip() or DEFAULT_LOCAL_LLM_URL
    return validate_local_llm_url(raw)


def check_local_llm_health(
    base_url: Optional[str] = None,
    *,
    timeout: float = 1.5,
) -> Dict[str, Any]:
    """
    Probes `<base_url>/models` with a short timeout (default 1.5s) to check if
    the local Ollama/OpenAI-compatible server is running. Never raises on network failure.
    """
    if base_url is not None:
        clean_url = validate_local_llm_url(base_url)
        enabled = True
    else:
        enabled = is_local_llm_enabled()
        if not enabled:
            return {
                "available": False,
                "enabled": False,
                "endpoint": None,
                "models": [],
                "status_label": "⚪ Offline Rules Fallback (Local LLM disabled)",
            }
        clean_url = get_configured_local_llm_url()
        if not clean_url:
            return {
                "available": False,
                "enabled": False,
                "endpoint": None,
                "models": [],
                "status_label": "⚪ Offline Rules Fallback",
            }

    try:
        req = urllib.request.Request(f"{clean_url}/models", method="GET")
        with urlopen_no_redirect(req, timeout=max(0.2, float(timeout))) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            payload = json.loads(body) if body.strip() else {}
            models = [
                str(m.get("id") or m.get("name") or "")
                for m in (payload.get("data") or payload.get("models") or [])
                if isinstance(m, dict) and (m.get("id") or m.get("name"))
            ]
            return {
                "available": True,
                "enabled": True,
                "endpoint": clean_url,
                "models": models,
                "status_label": "🟢 Local Ollama Connected",
            }
    except Exception:
        return {
            "available": False,
            "enabled": enabled,
            "endpoint": clean_url,
            "models": [],
            "status_label": "⚪ Offline Rules Fallback (Local LLM unreachable)",
        }


# ------------------------------------------------------------------
# Deterministic Offline Page Formatting Utilities
# ------------------------------------------------------------------

_BULLET_LINE_RE = re.compile(r"^\s*([-*•●▪]|(?:\d+[.)]))\s+")
_HEADING_LINE_RE = re.compile(r"^\s*(#{1,6}\s+|Chapter\s+\d+|अध्याय\s+\d+)", re.IGNORECASE)


def join_broken_lines(text: str) -> str:
    """
    Joins unintended mid-sentence OCR/PDF line wraps while preserving blank-line
    paragraph breaks, headings, and bullet/numbered lists.
    """
    raw = (text or "").replace("\r\n", "\n")
    paragraphs = re.split(r"\n\s*\n", raw)
    cleaned_paras: List[str] = []
    for para in paragraphs:
        lines = [ln.strip() for ln in para.split("\n") if ln.strip()]
        if not lines:
            continue
        rebuilt: List[str] = []
        buf = ""
        for ln in lines:
            if _BULLET_LINE_RE.match(ln) or _HEADING_LINE_RE.match(ln):
                if buf:
                    rebuilt.append(buf)
                    buf = ""
                rebuilt.append(ln)
            else:
                if not buf:
                    buf = ln
                elif buf.endswith("-") and len(buf) > 2:
                    buf = buf[:-1] + ln
                else:
                    buf = f"{buf} {ln}"
        if buf:
            rebuilt.append(buf)
        cleaned_paras.append("\n".join(rebuilt))
    return "\n\n".join(cleaned_paras).strip()


def format_bullet_lists(text: str) -> str:
    """Normalizes bullet markers (`-`, `*`, `•`) and spacing consistently."""
    lines = (text or "").replace("\r\n", "\n").split("\n")
    out: List[str] = []
    for ln in lines:
        m = re.match(r"^\s*[-*•●▪]\s*(.+)$", ln)
        if m:
            out.append(f"• {m.group(1).strip()}")
        else:
            out.append(ln.rstrip())
    return "\n".join(out).strip()


def fix_indic_punctuation_and_spacing(text: str, target_lang: str = "hin") -> str:
    """Applies deterministic rule-based punctuation, danda ('।'), and whitespace cleanup."""
    if not (text or "").strip():
        return ""
    enh = OfflineEnhancer()
    cleaned = enh.apply_rule_based_cleanup(text, target_lang=target_lang)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([,.;:!?।])", r"\1", cleaned)
    return cleaned.strip()


def get_local_llm_timeout() -> float:
    """Reads `LOCALAI_LOCAL_LLM_TIMEOUT` (default 45s, clamped to 5–300s) for CPU VPS inference."""
    try:
        val = float(os.environ.get("LOCALAI_LOCAL_LLM_TIMEOUT", "45").strip())
        return max(5.0, min(300.0, val))
    except (ValueError, TypeError):
        return 45.0


_LLM_HEALTH_CACHE_LOCK = __import__("threading").Lock()
_LLM_HEALTH_CACHE: Dict[str, Any] = {"ts": 0.0, "data": None}


def resolve_ollama_parallel_workers(requested: Optional[int] = None) -> int:
    """
    Resolves concurrent Ollama / polish worker pool size matching `OLLAMA_NUM_PARALLEL`
    (defaults to 16 on >= 40 GB VRAM CUDA GPUs like H100, 8 on < 40 GB CUDA GPUs,
    2 on CPU-only servers, clamped to 1..32).
    """
    if requested is not None:
        try:
            return max(1, min(32, int(requested)))
        except (TypeError, ValueError) as _sil_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("services.local_ai_formatter", "resolve_ollama_parallel_workers_L282", _sil_exc, severity="debug")
    for env_k in ("LOCALAI_OLLAMA_PARALLEL", "OLLAMA_NUM_PARALLEL"):
        raw = os.environ.get(env_k, "").strip()
        if raw:
            try:
                return max(1, min(32, int(raw)))
            except ValueError as _sil_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                _rec_inc("services.local_ai_formatter", "resolve_ollama_parallel_workers_L289", _sil_exc, severity="debug")
    try:
        from services.hardware_accelerator import detect_hardware_profile
        hp = detect_hardware_profile()
        if hp.get("device") == "cuda":
            return 16 if float(hp.get("vram_total_gb") or 0.0) >= 40.0 else 8
    except Exception as _hw_exc:
        from services.runtime_incident_store import record_runtime_incident
        record_runtime_incident("services.local_ai_formatter", "resolve_ollama_parallel_workers", _hw_exc, severity="debug")
    return 2


def _get_cached_local_llm_health(timeout: float = 0.8) -> Dict[str, Any]:
    """Thread-safe 15-second TTL cache for `/api/tags` so 8 concurrent workers don't spam health probes."""
    import time as _t
    now = _t.monotonic()
    with _LLM_HEALTH_CACHE_LOCK:
        cached = _LLM_HEALTH_CACHE.get("data")
        if isinstance(cached, dict) and (now - float(_LLM_HEALTH_CACHE.get("ts") or 0.0)) < 15.0:
            return cached
    fresh = check_local_llm_health(timeout=timeout)
    with _LLM_HEALTH_CACHE_LOCK:
        _LLM_HEALTH_CACHE["ts"] = now
        _LLM_HEALTH_CACHE["data"] = fresh
    return fresh


def _map_ordered_polish_pool(
    items: Sequence[Any],
    worker_fn: Callable[[Any], Any],
    *,
    max_workers: Optional[int] = None,
    on_item_done: Optional[Callable[[int, int], None]] = None,
) -> List[Any]:
    """
    Executes `worker_fn` across `items` concurrently while returning results in exact input order
    and streaming live `on_item_done(completed_count, total_count)` updates as each future finishes.
    """
    import contextvars
    from concurrent.futures import ThreadPoolExecutor, as_completed

    n = len(items)
    if n == 0:
        return []
    workers = min(n, resolve_ollama_parallel_workers(max_workers))
    if workers <= 1:
        out_seq: List[Any] = []
        for idx_s, it in enumerate(items, start=1):
            out_seq.append(worker_fn(it))
            if callable(on_item_done):
                try:
                    on_item_done(idx_s, n)
                except Exception as _sil_exc:
                    from services.runtime_incident_store import record_runtime_incident as _rec_inc
                    _rec_inc("services.local_ai_formatter", "_map_ordered_polish_pool_L342", _sil_exc, severity="debug")
        return out_seq

    results: List[Any] = [None] * n
    done_count = 0
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="phase6-ollama") as pool:
        fut_to_idx = {
            pool.submit(contextvars.copy_context().run, worker_fn, it): idx
            for idx, it in enumerate(items)
        }
        for fut in as_completed(fut_to_idx):
            orig_idx = fut_to_idx[fut]
            results[orig_idx] = fut.result()
            done_count += 1
            if callable(on_item_done):
                try:
                    on_item_done(done_count, n)
                except Exception as _sil_exc:
                    from services.runtime_incident_store import record_runtime_incident as _rec_inc
                    _rec_inc("services.local_ai_formatter", "_map_ordered_polish_pool_L360", _sil_exc, severity="debug")
    return results


def _is_page_already_publication_clean(
    orig_text: str,
    trans_text: str,
    *,
    target_lang: str,
    threshold: float = 92.0,
) -> bool:
    """
    Fast (<0.5ms) deterministic check: returns True when a page ALREADY meets publication-grade
    readability (`>= threshold`), has zero dropped numbers, zero English leaks, and zero MT calques,
    so Studio skips burning redundant LLM tokens on already-clean pages.
    """
    clean_t = (trans_text or "").strip()
    if not clean_t:
        return False
    try:
        from services.first_time_right_gate import evaluate_page_first_time_right
        from services.human_authenticity_gate import audit_page_human_authenticity
        from services.publishing_pipeline import score_human_readability

        ftr = evaluate_page_first_time_right(
            orig_text or "",
            clean_t,
            target_lang=target_lang,
            alignment="justify",
        )
        if not ftr.get("passed") or float(ftr.get("score") or 0.0) < 88.0:
            return False
        auth = audit_page_human_authenticity(
            orig_text or "",
            clean_t,
            target_lang=target_lang,
        )
        if (
            float(auth.get("score") or 0.0) < float(threshold)
            or auth.get("english_leaks")
            or auth.get("calques")
            or auth.get("missing_numbers")
        ):
            return False
        rd = score_human_readability(orig_text or "", clean_t, target_lang=target_lang)
        return float(rd.get("score") or 0.0) >= float(threshold)
    except Exception:
        return False


class AiCallTally:
    """How many AI calls of a run were answered, and why the last one was not."""

    def __init__(self) -> None:
        self.answered = 0
        self.failed = 0
        self.last_reason = ""
        self._lock = threading.Lock()

    def add(self, content: Optional[str], reason: str) -> None:
        with self._lock:
            if content:
                self.answered += 1
            else:
                self.failed += 1
                self.last_reason = reason


_AI_CALL_TALLY: ContextVar[Optional[AiCallTally]] = ContextVar("localai_ai_call_tally", default=None)


@contextmanager
def tally_ai_calls() -> Iterator[AiCallTally]:
    """Counts the AI calls made inside the block, worker threads of the page pool included."""
    tally = AiCallTally()
    token = _AI_CALL_TALLY.set(tally)
    try:
        yield tally
    finally:
        _AI_CALL_TALLY.reset(token)


def _call_local_chat_completion_with_reason(**request: Any) -> Tuple[Optional[str], str]:
    """`_request_chat_completion`, counted for a surrounding `tally_ai_calls()`."""
    content, reason = _request_chat_completion(**request)
    tally = _AI_CALL_TALLY.get()
    if tally is not None:
        tally.add(content, reason)
    return content, reason


def _request_chat_completion(
    *,
    system_prompt: str,
    user_prompt: str,
    model_name: str,
    base_url: Optional[str] = None,
    timeout: Optional[float] = None,
    temperature: float = 0.0,
    transport_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
    cloud_only: bool = False,
) -> Tuple[Optional[str], str]:
    """
    Calls the admin-configured loopback OpenAI-compatible `/chat/completions` endpoint
    (or injected `transport_fn` in tests). Returns `(content_or_none, failure_reason)`.
    `cloud_only=True` fails instead of answering with a small local model.
    """
    _core_body = (user_prompt or "").split("<page_to_polish>")[-1]
    max_tok_cap = min(2400, max(320, int(len(_core_body) * 1.35) + 128))
    payload = {
        "model": model_name,
        "temperature": max(0.0, min(1.0, float(temperature))),
        "max_tokens": max_tok_cap,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }

    if transport_fn is not None:
        try:
            res = transport_fn(payload)
            if isinstance(res, str) and res.strip():
                return res.strip(), ""
            return None, "empty_response"
        except Exception as exc:
            if "cut off" in str(exc):
                # The model answered, so this is no fault of the connection.
                return None, "The reply was cut off at the length limit."
            return None, f"transport_error: {type(exc).__name__}"

    # Why the cloud provider was not used; reported with a local failure so it is not lost.
    cloud_reason = ""
    over_budget = False

    def _local_failure(reason: str) -> Tuple[Optional[str], str]:
        if over_budget:
            # The one thing a person can act on. That no local model stepped in only hides it.
            parts = cloud_reason.split("; ")
            return None, "cloud AI: " + next((p for p in parts if "budget" in p or "limit" in p), cloud_reason)[:300]
        return None, f"{reason} [cloud AI: {cloud_reason[:200]}]" if cloud_reason else reason

    # Zero-SSH Admin Vault Priority Resolution (DO Serverless Inference -> Ollama -> External AI)
    if base_url is None:
        try:
            from services.runtime_secrets import get_runtime_secrets_service
            rts = get_runtime_secrets_service()
            do_cfg = rts.get_do_inference_config()
            gem_k, _ = rts.resolve("gemini_api_key", require_enabled=True)
            oai_k, _ = rts.resolve("openai_api_key", require_enabled=True)
            if do_cfg.get("configured") or gem_k or oai_k:
                eff_timeout = get_local_llm_timeout() if timeout is None else max(1.0, float(timeout))
                # Pass user-selected DO model if it is not an Ollama local tag (or matches available DO models)
                avail_do = set(rts.get_available_do_models())
                pref_m = model_name if (model_name and (model_name in avail_do or ":" not in model_name)) else ""
                vres = rts.call_active_ai_polisher(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    purpose="polish",
                    preferred_model=pref_m,
                    prefer_do_inference=bool(do_cfg.get("configured")),
                    timeout=eff_timeout,
                    **({"allow_local": False} if cloud_only else {}),
                )
                if not vres.get("used_fallback") and vres.get("text"):
                    return str(vres["text"]).strip(), ""
                cloud_reason = str(vres.get("fallback_reason") or "")
                over_budget = bool(vres.get("budget_blocked"))
        except Exception as exc:
            cloud_reason = type(exc).__name__
    if cloud_only:
        return None, f"cloud AI: {cloud_reason or 'not configured'}"

    url = validate_local_llm_url(base_url) if base_url is not None else get_configured_local_llm_url()
    if not url:
        return _local_failure("Local LLM is disabled / AI Polishing is offline (configure DigitalOcean Inference or start Local Ollama in Admin → Cloud & AI Access Keys).")

    # Auto-select best installed Ollama model if requested model isn't pulled
    if base_url is None:
        try:
            from services.ollama_manager import select_best_installed_ollama_model
            hlth = _get_cached_local_llm_health(timeout=0.8)
            pulled = hlth.get("models") or []
            if hlth.get("available") and pulled and model_name not in pulled:
                payload["model"] = select_best_installed_ollama_model(pulled, model_name)
        except Exception as _sil_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("services.local_ai_formatter", "_request_chat_completion_L543", _sil_exc, severity="debug")

    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{url}/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    eff_timeout = get_local_llm_timeout() if timeout is None else max(1.0, float(timeout))
    try:
        with urlopen_no_redirect(req, timeout=eff_timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw)
            choices = data.get("choices") or []
            if choices and isinstance(choices[0], dict):
                if choices[0].get("finish_reason") == "length":
                    return _local_failure("Local LLM reply was cut off at the length limit.")
                msg = choices[0].get("message") or {}
                content = msg.get("content")
                if isinstance(content, str) and content.strip():
                    return content.strip(), ""
            return _local_failure("Local LLM returned an empty response.")
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return _local_failure(f"Model '{model_name}' not found in Ollama (HTTP 404). Run `ollama pull {model_name}` or pick an installed model.")
        return _local_failure(f"Local LLM HTTP error {exc.code}.")
    except TimeoutError:
        return _local_failure(f"Local LLM timed out after {eff_timeout:.0f}s (try a smaller model like qwen2.5:0.5b or raise LOCALAI_LOCAL_LLM_TIMEOUT).")
    except urllib.error.URLError as exc:
        if isinstance(getattr(exc, "reason", None), TimeoutError) or "timed out" in str(exc).lower():
            return _local_failure(f"Local LLM timed out after {eff_timeout:.0f}s (try a smaller model like qwen2.5:0.5b or raise LOCALAI_LOCAL_LLM_TIMEOUT).")
        return _local_failure(f"Could not reach Local LLM at {url} ({exc.reason}).")
    except Exception as exc:
        return _local_failure(f"Local LLM error ({type(exc).__name__}).")


def _call_local_chat_completion(
    *,
    system_prompt: str,
    user_prompt: str,
    model_name: str,
    base_url: Optional[str] = None,
    timeout: Optional[float] = None,
    transport_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
) -> Optional[str]:
    """Backwards-compatible wrapper returning only the text content or None."""
    content, _reason = _call_local_chat_completion_with_reason(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        model_name=model_name,
        base_url=base_url,
        timeout=timeout,
        transport_fn=transport_fn,
    )
    return content


# ------------------------------------------------------------------
# Three Local AI Proofreading & Formatting Actions
# ------------------------------------------------------------------

def local_ai_fix_grammar(
    text: str,
    target_lang: str = "hin",
    model_name: str = "qwen2.5:3b-instruct",
    *,
    base_url: Optional[str] = None,
    transport_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
) -> Dict[str, Any]:
    """
    Fixes grammar, punctuation ('।'), and fluency using the Local AI model when enabled/reachable,
    verified via `EnhanceSafetyChecker.check_safety()`. Falls back cleanly to `OfflineEnhancer`.
    """
    original = (text or "").strip()
    if not original:
        return {
            "text": "",
            "engine": "offline_rules",
            "model": model_name,
            "used_fallback": True,
            "fallback_reason": "Input text is empty.",
            "safety_ok": True,
            "safety_flags": [],
        }

    lang_name = _resolve_language_name(target_lang)
    sys_prompt = (
        f"You are a careful {lang_name} book proofreader. Fix grammar, spelling, and punctuation only. "
        f"Keep the output strictly in {lang_name}. "
        "STRICTLY preserve all numbers, dates, names, and factual meaning. Return ONLY the corrected text."
    )
    candidate, fail_reason = _call_local_chat_completion_with_reason(
        system_prompt=sys_prompt,
        user_prompt=original,
        model_name=model_name,
        base_url=base_url,
        transport_fn=transport_fn,
    )

    if candidate:
        safety = EnhanceSafetyChecker.check_safety(
            source_text=original,
            current_text=original,
            enhanced_text=candidate,
            target_lang=target_lang,
        )
        num_corrupted = any("Number mismatch" in f for f in safety.get("flags", []))
        if safety.get("is_valid") and not num_corrupted:
            return {
                "text": candidate,
                "engine": "local_llm",
                "model": model_name,
                "used_fallback": False,
                "fallback_reason": "",
                "safety_ok": True,
                "safety_flags": safety.get("flags", []),
            }
        # Safety check rejected the LLM output -> fall back to deterministic rules
        fallback_txt = fix_indic_punctuation_and_spacing(original, target_lang=target_lang)
        flags = safety.get("flags", [])
        return {
            "text": fallback_txt,
            "engine": "offline_rules",
            "model": model_name,
            "used_fallback": True,
            "fallback_reason": f"Safety guard rejected LLM output ({'; '.join(flags) or 'integrity check failed'}).",
            "safety_ok": False,
            "safety_flags": flags,
        }

    fallback_txt = fix_indic_punctuation_and_spacing(original, target_lang=target_lang)
    return {
        "text": fallback_txt,
        "engine": "offline_rules",
        "model": model_name,
        "used_fallback": True,
        "fallback_reason": fail_reason,
        "safety_ok": True,
        "safety_flags": [],
    }


def local_ai_auto_format_page(
    text: str,
    target_lang: str = "hin",
    model_name: str = "qwen2.5:3b-instruct",
    *,
    base_url: Optional[str] = None,
    transport_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
) -> Dict[str, Any]:
    """
    Cleans broken line wraps, normalizes headings/paragraphs/bullets, and removes OCR spacing
    artifacts using Local AI (safety-checked) with automatic deterministic offline fallback.
    """
    original = (text or "").strip()
    if not original:
        return {
            "text": "",
            "engine": "offline_rules",
            "model": model_name,
            "used_fallback": True,
            "fallback_reason": "Input text is empty.",
            "safety_ok": True,
            "safety_flags": [],
        }

    lang_name = _resolve_language_name(target_lang)
    sys_prompt = (
        f"You are a book typesetter formatting a {lang_name} page. Join broken mid-sentence line wraps, "
        "format paragraphs, headings, and bullet lists cleanly, and remove OCR spacing artifacts. "
        f"Keep the output strictly in {lang_name}. "
        "Do NOT alter facts, numbers, or wording. Return ONLY the formatted page text."
    )
    candidate, fail_reason = _call_local_chat_completion_with_reason(
        system_prompt=sys_prompt,
        user_prompt=original,
        model_name=model_name,
        base_url=base_url,
        transport_fn=transport_fn,
    )

    safety_ok = True
    safety_flags: List[str] = []
    if candidate:
        safety = EnhanceSafetyChecker.check_safety(
            source_text=original,
            current_text=original,
            enhanced_text=candidate,
            target_lang=target_lang,
        )
        num_corrupted = any("Number mismatch" in f for f in safety.get("flags", []))
        if safety.get("is_valid") and not num_corrupted:
            return {
                "text": candidate,
                "engine": "local_llm",
                "model": model_name,
                "used_fallback": False,
                "fallback_reason": "",
                "safety_ok": True,
                "safety_flags": safety.get("flags", []),
            }
        safety_ok = False
        safety_flags = safety.get("flags", [])
        fail_reason = f"Safety guard rejected LLM output ({'; '.join(safety_flags) or 'integrity check failed'})."

    # Deterministic offline formatting fallback
    formatted = join_broken_lines(original)
    formatted = format_bullet_lists(formatted)
    formatted = fix_indic_punctuation_and_spacing(formatted, target_lang=target_lang)
    return {
        "text": formatted,
        "engine": "offline_rules",
        "model": model_name,
        "used_fallback": True,
        "fallback_reason": fail_reason,
        "safety_ok": safety_ok,
        "safety_flags": safety_flags,
    }


def auto_format_and_align_entire_book(
    bundle: Dict[str, Any],
    *,
    model_name: str = "qwen2.5:1.5b-instruct",
    font_family: str = "Noto Serif",
    font_size: float = 11.5,
    line_spacing: float = 1.5,
    paragraph_spacing: int = 6,
    first_line_indent_em: float = 1.0,
    margin_preset: str = "normal",
    show_page_numbers: bool = True,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    transport_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
    use_llm: bool = True,
) -> Dict[str, Any]:
    """
    Automates Page Alignment, Typography, Paragraph Cleanup, and Punctuation across the
    ENTIRE book in one pass using the active AI model (Admin Vault: DigitalOcean Inference
    -> Local Ollama -> External AI) with automatic safety-checked offline fallback.
    """
    pages = bundle.get("pages") or []
    target_lang = str(bundle.get("target_lang") or "hin").strip().lower()
    default_align = "right" if target_lang in ("urd", "ara") else "justify"
    total = len(pages)
    llm_pages = 0
    fallback_pages = 0
    engines_seen: List[str] = []

    def _align_worker(item: Tuple[int, Dict[str, Any]]) -> Tuple[int, Optional[str], bool, str]:
        idx_a, pg_a = item
        raw_txt = str(pg_a.get("translated_text") or "").strip()
        if not raw_txt or pg_a.get("is_human_locked"):
            return idx_a, None, False, ""
        if use_llm:
            res = local_ai_auto_format_page(
                raw_txt,
                target_lang=target_lang,
                model_name=model_name,
                transport_fn=transport_fn,
            )
            return idx_a, res["text"], bool(res.get("used_fallback")), str(res.get("engine") or "offline_rules")
        return (
            idx_a,
            fix_indic_punctuation_and_spacing(join_broken_lines(raw_txt), target_lang=target_lang),
            True,
            "offline_rules",
        )

    align_outs = (
        _map_ordered_polish_pool(list(enumerate(pages, start=1)), _align_worker)
        if use_llm and len(pages) >= 2
        else [_align_worker((i, p)) for i, p in enumerate(pages, start=1)]
    )
    for (idx, pg), (_, new_txt, used_fb, eng) in zip(enumerate(pages, start=1), align_outs):
        p_num = int(pg.get("page_number") or idx)
        if progress_cb is not None:
            try:
                progress_cb(idx, total, f"Auto-aligning & formatting Page {p_num} of {total}...")
            except Exception as _sil_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                _rec_inc("services.local_ai_formatter", "auto_format_and_align_entire_book_L823", _sil_exc, severity="debug")
        if new_txt is not None:
            pg["translated_text"] = new_txt
            if used_fb:
                fallback_pages += 1
            else:
                llm_pages += 1
            if eng and eng not in engines_seen:
                engines_seen.append(eng)

        # Apply uniform book-wide alignment & typography automatically
        pg["alignment"] = default_align
        pg["font_family"] = font_family
        pg["font_size"] = float(font_size)
        pg["line_spacing"] = float(line_spacing)
        pg["paragraph_spacing"] = int(paragraph_spacing)
        pg["first_line_indent_em"] = float(first_line_indent_em)
        pg["indent_em"] = float(first_line_indent_em)
        pg["margin_preset"] = margin_preset
        pg["show_page_numbers"] = bool(show_page_numbers)

    # Keep export_pages_dict synchronized
    exp_dict = bundle.setdefault("export_pages_dict", {})
    for pg in pages:
        pn_key = str(int(pg.get("page_number") or 0))
        if pn_key != "0":
            exp_dict[pn_key] = {
                "page_number": int(pn_key),
                "translated_text": pg.get("translated_text", ""),
                "alignment": pg.get("alignment", default_align),
                "font_family": pg.get("font_family", font_family),
                "font_size": pg.get("font_size", font_size),
                "line_spacing": pg.get("line_spacing", line_spacing),
                "paragraph_spacing": pg.get("paragraph_spacing", paragraph_spacing),
                "first_line_indent_em": pg.get("first_line_indent_em", first_line_indent_em),
                "margin_preset": pg.get("margin_preset", margin_preset),
                "show_page_numbers": pg.get("show_page_numbers", show_page_numbers),
            }

    return {
        "total_pages": total,
        "llm_formatted_pages": llm_pages,
        "fallback_formatted_pages": fallback_pages,
        "alignment_applied": default_align,
        "engines_used": engines_seen or ["offline_rules"],
    }


def fix_grammar_entire_book(
    bundle: Dict[str, Any],
    *,
    model_name: str = "qwen2.5:1.5b-instruct",
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    transport_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
    use_llm: bool = True,
    skip_clean_pages: bool = False,
    clean_score_threshold: float = 92.0,
) -> Dict[str, Any]:
    """Fixes grammar, spelling, and punctuation across ALL pages of the book automatically."""
    pages = bundle.get("pages") or []
    target_lang = str(bundle.get("target_lang") or "hin").strip().lower()
    total = len(pages)
    changed_pages = 0
    llm_pages = 0
    fallback_pages = 0
    engines_seen: List[str] = []

    def _gram_page_worker(pg_g: Dict[str, Any]) -> Optional[Tuple[str, Dict[str, Any]]]:
        raw_txt = str(pg_g.get("translated_text") or "").strip()
        if not raw_txt or pg_g.get("is_human_locked"):
            return None
        orig_txt = str(pg_g.get("original_text") or "").strip()
        if skip_clean_pages:
            det_clean = fix_indic_punctuation_and_spacing(raw_txt, target_lang=target_lang)
            if _is_page_already_publication_clean(
                orig_txt, det_clean, target_lang=target_lang, threshold=clean_score_threshold
            ):
                return raw_txt, {"text": det_clean, "used_fallback": True, "engine": "offline_rules"}
        res_g = local_ai_fix_grammar(
            raw_txt,
            target_lang=target_lang,
            model_name=model_name,
            transport_fn=transport_fn,
        )
        return raw_txt, res_g

    def _on_gram_done(done_n: int, tot_n: int) -> None:
        if progress_cb is not None:
            progress_cb(done_n, tot_n, f"Fixing grammar — {done_n}/{tot_n} page(s)...")

    gram_outs = (
        _map_ordered_polish_pool(pages, _gram_page_worker, on_item_done=_on_gram_done)
        if use_llm and len(pages) >= 2
        else [_gram_page_worker(p) for p in pages]
    )
    for idx, (pg, g_out) in enumerate(zip(pages, gram_outs), start=1):
        p_num = int(pg.get("page_number") or idx)
        if progress_cb is not None:
            try:
                progress_cb(idx, total, f"Fixing grammar on Page {p_num} of {total}...")
            except Exception as _sil_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                _rec_inc("services.local_ai_formatter", "fix_grammar_entire_book_L924", _sil_exc, severity="debug")
        if g_out is None:
            continue
        raw_txt, res = g_out
        if res["text"].strip() != raw_txt:
            pg["translated_text"] = res["text"]
            changed_pages += 1
        if res.get("used_fallback"):
            fallback_pages += 1
        else:
            llm_pages += 1
        eng = str(res.get("engine") or "offline_rules")
        if eng not in engines_seen:
            engines_seen.append(eng)

    exp_dict = bundle.setdefault("export_pages_dict", {})
    for pg in pages:
        pn_key = str(int(pg.get("page_number") or 0))
        if pn_key != "0" and pn_key in exp_dict:
            exp_dict[pn_key]["translated_text"] = pg.get("translated_text", "")

    return {
        "total_pages": total,
        "changed_pages": changed_pages,
        "llm_pages": llm_pages,
        "fallback_pages": fallback_pages,
        "engines_used": engines_seen or ["offline_rules"],
    }


def suggest_word_improvements_entire_book(
    bundle: Dict[str, Any],
    *,
    model_name: str = "qwen2.5:1.5b-instruct",
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    transport_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
    use_llm: bool = True,
) -> Dict[str, Any]:
    """Scans ALL pages of the book and collects word-choice improvement suggestions."""
    pages = bundle.get("pages") or []
    target_lang = str(bundle.get("target_lang") or "hin").strip().lower()
    total = len(pages)
    all_sugs: List[Dict[str, Any]] = []
    llm_pages = 0
    fallback_pages = 0

    for idx, pg in enumerate(pages, start=1):
        p_num = int(pg.get("page_number") or idx)
        if progress_cb is not None:
            try:
                progress_cb(idx, total, f"Checking word choices on Page {p_num} of {total}...")
            except Exception as _sil_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                _rec_inc("services.local_ai_formatter", "suggest_word_improvements_entire_book_L976", _sil_exc, severity="debug")
        raw_txt = str(pg.get("translated_text") or "").strip()
        if not raw_txt:
            continue
        res = local_ai_suggest_word_improvements(
            raw_txt,
            target_lang=target_lang,
            model_name=model_name,
            page_number=p_num,
            transport_fn=transport_fn,
        )
        all_sugs.extend(res.get("suggestions") or [])
        if res.get("used_fallback"):
            fallback_pages += 1
        else:
            llm_pages += 1

    if all_sugs:
        bundle.setdefault("suggestions", []).extend(all_sugs)

    return {
        "total_pages": total,
        "suggestions_count": len(all_sugs),
        "suggestions": all_sugs,
        "llm_pages": llm_pages,
        "fallback_pages": fallback_pages,
    }


def extract_book_bible_terms(
    pages: Sequence[Dict[str, Any]],
    *,
    glossary: Optional[Sequence[Dict[str, Any]]] = None,
    max_terms: int = 20,
) -> List[str]:
    """
    Fast (<50ms) deterministic Book Bible extractor that identifies recurring
    proper nouns, headings, and locked glossary terms across all pages so
    terminology stays consistent from Page 1 to Page N.
    """
    terms: List[str] = []
    seen_low: set[str] = set()

    # 1. Explicit user glossary pairs take top priority
    for g in (glossary or []):
        if not isinstance(g, dict):
            continue
        s_term = str(g.get("source_term") or "").strip()
        t_term = str(g.get("target_term") or "").strip()
        if s_term and t_term:
            pair = f"{s_term} -> {t_term}"
            if pair.lower() not in seen_low:
                seen_low.add(pair.lower())
                terms.append(pair)
        if len(terms) >= max_terms:
            return terms

    # 2. Recurring multi-character capitalized proper nouns in source text (>=2 occurrences)
    counts: Dict[str, int] = {}
    cap_re = re.compile(r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})?\b")
    stop_caps = {
        "The", "This", "That", "These", "Those", "There", "Here", "When", "Where", "What",
        "Which", "While", "After", "Before", "Because", "However", "Although", "Chapter",
        "Page", "Section", "Figure", "Table", "Note", "Source", "Summary",
    }
    for pg in (pages or []):
        if not isinstance(pg, dict):
            continue
        src = str(pg.get("original_text") or pg.get("source_text") or "")
        for m in cap_re.findall(src):
            clean = m.strip()
            if clean in stop_caps or len(clean) < 3:
                continue
            counts[clean] = counts.get(clean, 0) + 1

    for term, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if cnt < 2:
            break
        if term.lower() not in seen_low:
            seen_low.add(term.lower())
            terms.append(term)
        if len(terms) >= max_terms:
            break
    return terms


def correct_translation_entire_book(
    bundle: Dict[str, Any],
    *,
    model_name: str = "qwen2.5:1.5b-instruct",
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    transport_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
    book_bible_terms: Optional[Sequence[str]] = None,
    skip_clean_pages: bool = False,
    clean_score_threshold: float = 92.0,
) -> Dict[str, Any]:
    """
    Step 1: Verifies each page's translation against the original source text and corrects
    mistranslations, untranslated words, or awkward literal phrasing (source-grounded safety check).
    """
    pages = bundle.get("pages") or []
    target_lang = str(bundle.get("target_lang") or "hin").strip().lower()
    lang_name = _resolve_language_name(target_lang)
    total = len(pages)
    improved = 0
    llm_pages = 0
    fallback_pages = 0

    bible = list(book_bible_terms) if book_bible_terms is not None else extract_book_bible_terms(pages)
    bible_clause = (f" Keep these book terms consistent: {', '.join(bible[:15])}." if bible else "")
    sys_prompt = (
        f"You are a senior bilingual translator reviewing a {lang_name} book translation against its source text. "
        f"Fix any mistranslations, omissions, or untranslated source words so the {lang_name} text accurately "
        f"conveys the exact meaning of the original. Strictly preserve all numbers, dates, proper names, and headings.{bible_clause} "
        "Return ONLY the corrected target-language page text."
    )
    def _corr_page_worker(pg_c: Dict[str, Any]) -> Optional[Tuple[str, Optional[str], bool]]:
        orig_c = str(pg_c.get("original_text") or "").strip()
        trans_c = str(pg_c.get("translated_text") or "").strip()
        if not trans_c or pg_c.get("is_human_locked"):
            return None
        if skip_clean_pages and _is_page_already_publication_clean(
            orig_c, trans_c, target_lang=target_lang, threshold=clean_score_threshold
        ):
            return trans_c, None, False
        user_p = f"Source:\n{orig_c}\n\nCurrent {lang_name} Translation:\n{trans_c}" if orig_c else trans_c
        cand, _reason = _call_local_chat_completion_with_reason(
            system_prompt=sys_prompt,
            user_prompt=user_p,
            model_name=model_name,
            transport_fn=transport_fn,
        )
        if cand:
            safety = EnhanceSafetyChecker.check_safety(
                source_text=(orig_c or trans_c), current_text=trans_c, enhanced_text=cand, target_lang=target_lang
            )
            num_bad = any("Number mismatch" in f for f in safety.get("flags", []))
            if safety.get("is_valid") and not num_bad:
                return trans_c, cand.strip(), True
        return trans_c, None, False

    def _on_corr_done(done_n: int, tot_n: int) -> None:
        if progress_cb is not None:
            progress_cb(done_n, tot_n, f"Step 1/4: Verified {done_n}/{tot_n} page(s)...")

    corr_outs = _map_ordered_polish_pool(pages, _corr_page_worker, on_item_done=_on_corr_done)
    for idx, (pg, c_out) in enumerate(zip(pages, corr_outs), start=1):
        p_num = int(pg.get("page_number") or idx)
        if progress_cb is not None:
            try:
                progress_cb(idx, total, f"Step 1/4: Checking translation fidelity on Page {p_num}/{total}...")
            except Exception as _sil_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                _rec_inc("services.local_ai_formatter", "correct_translation_entire_book_L1128", _sil_exc, severity="debug")
        if c_out is None:
            continue
        trans, cand_ok, was_llm = c_out
        if was_llm and cand_ok is not None:
            if cand_ok != trans:
                pg["translated_text"] = cand_ok
                improved += 1
            llm_pages += 1
        else:
            fallback_pages += 1

    bundle["step_translation_checked"] = True
    return {
        "total_pages": total,
        "improved_pages": improved,
        "llm_pages": llm_pages,
        "fallback_pages": fallback_pages,
    }


def humanize_literary_entire_book(
    bundle: Dict[str, Any],
    *,
    model_name: str = "qwen2.5:1.5b-instruct",
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    transport_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
    book_bible_terms: Optional[Sequence[str]] = None,
    skip_clean_pages: bool = False,
    clean_score_threshold: float = 92.0,
) -> Dict[str, Any]:
    """
    Step 4: Source-grounded literary polish transforming literal MT into authentic,
    idiomatic human-grade prose (natural SOV flow, varied sentence rhythm, zero calques)
    strictly verified against `original_text` via EnhanceSafetyChecker.
    """
    pages = bundle.get("pages") or []
    target_lang = str(bundle.get("target_lang") or "hin").strip().lower()
    lang_name = _resolve_language_name(target_lang)
    total = len(pages)
    polished = 0
    llm_pages = 0
    fallback_pages = 0

    bible = list(book_bible_terms) if book_bible_terms is not None else extract_book_bible_terms(pages)
    bible_clause = (f" Keep these book terms consistent: {', '.join(bible[:15])}." if bible else "")
    sys_prompt = (
        f"You are an acclaimed {lang_name} literary book editor polishing a translated manuscript for print publication. "
        f"Rewrite mechanical or literal phrasing into natural, idiomatic human {lang_name} prose with varied sentence "
        "rhythm, richer natural vocabulary, and smooth paragraph transitions. Remove stiff translation calques. "
        f"STRICTLY preserve all facts, numbers, dates, names, and paragraph structure from the source.{bible_clause} "
        "Do NOT add new facts or commentary. Return ONLY the polished page text."
    )
    # The last item is True for an accepted AI polish, False for a failed one, None when none was needed.
    def _hum_page_worker(pg_h: Dict[str, Any]) -> Optional[Tuple[str, str, Optional[bool]]]:
        orig_h = str(pg_h.get("original_text") or "").strip()
        trans_h = str(pg_h.get("translated_text") or "").strip()
        if not trans_h or pg_h.get("is_human_locked"):
            return None
        if skip_clean_pages and page_state(pg_h) == OK:
            det_clean = fix_indic_punctuation_and_spacing(trans_h, target_lang=target_lang)
            if _is_page_already_publication_clean(
                orig_h, det_clean, target_lang=target_lang, threshold=clean_score_threshold
            ):
                return trans_h, det_clean, None
        user_p = f"Source:\n{orig_h}\n\nDraft {lang_name} Translation:\n{trans_h}" if orig_h else trans_h
        cand, _reason = _call_local_chat_completion_with_reason(
            system_prompt=sys_prompt,
            user_prompt=user_p,
            model_name=model_name,
            transport_fn=transport_fn,
        )
        if cand:
            safety = EnhanceSafetyChecker.check_safety(
                source_text=(orig_h or trans_h), current_text=trans_h, enhanced_text=cand, target_lang=target_lang
            )
            num_bad = any("Number mismatch" in f for f in safety.get("flags", []))
            if safety.get("is_valid") and not num_bad:
                return trans_h, cand.strip(), True
        cleaned = fix_indic_punctuation_and_spacing(join_broken_lines(trans_h), target_lang=target_lang)
        return trans_h, cleaned, False

    def _on_hum_done(done_n: int, tot_n: int) -> None:
        if progress_cb is not None:
            progress_cb(done_n, tot_n, f"Step 4/4: Literary polish — {done_n}/{tot_n} page(s)...")

    hum_outs = _map_ordered_polish_pool(pages, _hum_page_worker, on_item_done=_on_hum_done)
    for idx, (pg, h_out) in enumerate(zip(pages, hum_outs), start=1):
        p_num = int(pg.get("page_number") or idx)
        if progress_cb is not None:
            try:
                progress_cb(idx, total, f"Step 4/4: Human-grade literary polish on Page {p_num}/{total}...")
            except Exception as _sil_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                _rec_inc("services.local_ai_formatter", "humanize_literary_entire_book_L1221", _sil_exc, severity="debug")
        if h_out is None:
            continue
        trans, new_txt, was_llm = h_out
        if was_llm:
            mark_polished(pg)
            if new_txt != trans:
                pg["translated_text"] = new_txt
                pg["literary_polished"] = True
                polished += 1
            llm_pages += 1
        else:
            if was_llm is False:
                mark_not_polished(pg)
            if new_txt != trans:
                pg["translated_text"] = new_txt
                polished += 1
            fallback_pages += 1

    bundle["step_human_polished"] = True
    return {
        "total_pages": total,
        "polished_pages": polished,
        "llm_pages": llm_pages,
        "fallback_pages": fallback_pages,
    }


def compute_book_quality_scorecard(bundle: Dict[str, Any]) -> Dict[str, Any]:
    """Computes live 5-step guided completion status & quality scores for Page Editing Studio."""
    from services.publishing_pipeline import score_human_readability

    pages = bundle.get("pages") or []
    target_lang = str(bundle.get("target_lang") or "hin").strip().lower()
    total = len(pages)
    if total == 0:
        return {
            "total_pages": 0,
            "human_readability": 0,
            "approved_pages": 0,
            "steps_done": {"translate": False, "grammar": False, "align": False, "humanize": False, "saved": False},
            "next_step_key": "translate",
            "next_step_label": "Upload & translate a book first.",
        }

    scores = [
        score_human_readability(str(p.get("original_text") or ""), str(p.get("translated_text") or ""), target_lang=target_lang)["score"]
        for p in pages
    ]
    book_quality = summarize_book_quality(pages, scores)
    avg_read = int(round(book_quality["book_score"]))
    approved = sum(1 for p in pages if p.get("approved"))

    steps_done = {
        "translate": bool(bundle.get("step_translation_checked")),
        "grammar": bool(bundle.get("step_grammar_checked")),
        "align": bool(bundle.get("step_aligned_to_input")),
        "humanize": bool(bundle.get("step_human_polished")) and book_quality["is_ready"],
        "saved": bool(bundle.get("proofreading_complete")),
    }
    if not steps_done["translate"]:
        nxt_k, nxt_l = "translate", "Step 1: Run ✅ Correct Translation (or click 🚀 Run All 4 AI Steps)"
    elif not steps_done["grammar"]:
        nxt_k, nxt_l = "grammar", "Step 2: Run ✍️ 100% Grammar & Punctuation Check"
    elif not steps_done["align"]:
        nxt_k, nxt_l = "align", "Step 3: Run 📐 Match Input Book Alignment & Typography"
    elif not steps_done["humanize"]:
        nxt_k, nxt_l = "humanize", "Step 4: Run 🏆 Human-Grade Literary Polish"
    elif not steps_done["saved"]:
        nxt_k, nxt_l = "saved", "Step 5: Click 👁️ View Final Book, then ✅ Finish & Save to 📚 Book Library"
    else:
        nxt_k, nxt_l = "done", "🎉 All 5 steps complete! Your human-grade book is saved in 📚 Book Library."

    return {
        "total_pages": total,
        "human_readability": avg_read,
        "approved_pages": approved,
        "book_quality": book_quality,
        "steps_done": steps_done,
        "next_step_key": nxt_k,
        "next_step_label": nxt_l,
    }


def run_complete_book_ai_pipeline(
    bundle: Dict[str, Any],
    *,
    model_name: str = "qwen2.5:1.5b-instruct",
    progress_cb: Optional[Callable[[float, str], None]] = None,
    transport_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
    unified_single_pass: bool = True,
    glossary: Optional[Sequence[Dict[str, Any]]] = None,
    skip_clean_pages: bool = False,
    clean_score_threshold: float = 92.0,
) -> Dict[str, Any]:
    """
    1-Click Hero Pipeline across the entire book:
      - Snapshots `pre_pipeline_text` on every page for Before-vs-After diff & 1-click Undo.
      - Extracts a Book Bible of recurring terms + glossary locks for cross-page consistency.
      - `unified_single_pass=True` (default, ~2.5-3x faster, zero telephone-game drift):
        Runs 1 source-grounded bilingual LLM call per page combining Fidelity + 100% Grammar +
        Human-Grade Literary SOV Polish, followed by deterministic Indic anti-calque auto-heal
        and Input-Matched Alignment & Typography.
      - `unified_single_pass=False`: runs the 3 separate sequential LLM passes + Alignment.
    """
    pages = bundle.get("pages") or []
    target_lang = str(bundle.get("target_lang") or "hin").strip().lower()
    lang_name = _resolve_language_name(target_lang)
    total = len(pages)

    before_card = compute_book_quality_scorecard(bundle)
    before_readability = int(before_card.get("human_readability") or 0)

    # Snapshot pre-pipeline text on every page for Before-vs-After inspection & 1-click revert
    for pg in pages:
        if isinstance(pg, dict) and "pre_pipeline_text" not in pg:
            pg["pre_pipeline_text"] = str(pg.get("translated_text") or "")

    bible_terms = extract_book_bible_terms(pages, glossary=glossary)
    bundle["book_bible_terms"] = bible_terms

    def _stage_cb(base_frac: float, span: float):
        def _cb(c: int, t: int, msg: str) -> None:
            if progress_cb is not None:
                progress_cb(min(1.0, base_frac + (span * c / max(1, t))), msg)
        return _cb

    if unified_single_pass:
        bible_clause = (f" Locked book terms (keep consistent): {', '.join(bible_terms[:18])}." if bible_terms else "")
        unified_sys = (
            f"You are a senior bilingual {lang_name} book translator and literary copy-editor. "
            f"Given the original Source text and a draft {lang_name} translation, produce a single publication-grade "
            f"{lang_name} page that simultaneously achieves:\n"
            "1. 100% Meaning Fidelity (fix omissions, mistranslations, and untranslated source words).\n"
            f"2. 100% {lang_name} Grammar, agreement, and native punctuation.\n"
            "3. Natural Human-Grade Literary SOV Prose (varied sentence rhythm, authentic idioms, zero robotic calques).\n"
            f"STRICTLY preserve all numbers, dates, proper names, and paragraph breaks from the source.{bible_clause} "
            "Return ONLY the final polished target-language page text."
        )
        improved_n = 0
        llm_n = 0
        fallback_n = 0
        skipped_clean_n = 0

        # Pre-filter clean (>=92) pages in <0.2s when `skip_clean_pages=True` so we ONLY invoke
        # Ollama on pages that actually have defects (zero wasted GPU compute on 100/100 pages!).
        flagged_indices: List[int] = []
        pre_cleaned_by_idx: Dict[int, str] = {}
        if skip_clean_pages:
            if progress_cb is not None:
                try:
                    progress_cb(0.04, f"Scanning {total} page(s) to target only pages needing AI polish (<{clean_score_threshold:.0f}/100)...")
                except Exception as _sil_exc:
                    from services.runtime_incident_store import record_runtime_incident as _rec_inc
                    _rec_inc("services.local_ai_formatter", "run_complete_book_ai_pipeline_L1374", _sil_exc, severity="debug")
            for idx_p, pg_p in enumerate(pages):
                orig_p = str(pg_p.get("original_text") or "").strip()
                trans_p = str(pg_p.get("translated_text") or "").strip()
                if not trans_p or pg_p.get("is_human_locked"):
                    continue
                det_p = fix_indic_punctuation_and_spacing(trans_p, target_lang=target_lang)
                if page_state(pg_p) == OK and _is_page_already_publication_clean(
                    orig_p, det_p, target_lang=target_lang, threshold=clean_score_threshold
                ):
                    pre_cleaned_by_idx[idx_p] = det_p
                    skipped_clean_n += 1
                else:
                    flagged_indices.append(idx_p)
        else:
            flagged_indices = [
                idx_p for idx_p, pg_p in enumerate(pages)
                if str(pg_p.get("translated_text") or "").strip() and not pg_p.get("is_human_locked")
            ]

        def _unified_page_worker(pg_u: Dict[str, Any]) -> Optional[Tuple[str, str, bool]]:
            orig_u = str(pg_u.get("original_text") or "").strip()
            trans_u = str(pg_u.get("translated_text") or "").strip()
            if not trans_u or pg_u.get("is_human_locked"):
                return None
            user_p = f"Source:\n{orig_u}\n\nDraft {lang_name} Translation:\n{trans_u}" if orig_u else trans_u
            cand, _reason = _call_local_chat_completion_with_reason(
                system_prompt=unified_sys,
                user_prompt=user_p,
                model_name=model_name,
                transport_fn=transport_fn,
            )
            if cand:
                safety = EnhanceSafetyChecker.check_safety(
                    source_text=(orig_u or trans_u), current_text=trans_u, enhanced_text=cand, target_lang=target_lang
                )
                num_bad = any("Number mismatch" in f for f in safety.get("flags", []))
                if safety.get("is_valid") and not num_bad:
                    cleaned_cand = fix_indic_punctuation_and_spacing(join_broken_lines(cand.strip()), target_lang=target_lang)
                    return trans_u, cleaned_cand, True
            cleaned = fix_indic_punctuation_and_spacing(join_broken_lines(trans_u), target_lang=target_lang)
            return trans_u, cleaned, False

        flagged_pages = [pages[i] for i in flagged_indices]

        def _on_uni_done(done_n: int, tot_n: int) -> None:
            if progress_cb is not None:
                progress_cb(
                    min(0.75, 0.05 + 0.70 * (done_n / float(max(1, tot_n)))),
                    f"Unified Publication Pass — Polished {done_n}/{tot_n} flagged page(s) ({skipped_clean_n} already clean)...",
                )

        if flagged_pages:
            if progress_cb is not None:
                try:
                    progress_cb(
                        0.05,
                        f"Polishing {len(flagged_pages)} flagged page(s) ({skipped_clean_n}/{total} already >= {clean_score_threshold:.0f}/100)...",
                    )
                except Exception as _sil_exc:
                    from services.runtime_incident_store import record_runtime_incident as _rec_inc
                    _rec_inc("services.local_ai_formatter", "run_complete_book_ai_pipeline_L1434", _sil_exc, severity="debug")
            flagged_outs = _map_ordered_polish_pool(flagged_pages, _unified_page_worker, on_item_done=_on_uni_done)
        else:
            flagged_outs = []
            if progress_cb is not None:
                try:
                    progress_cb(0.75, f"All {total} page(s) already score >= {clean_score_threshold:.0f}/100 — 0 redundant LLM calls needed!")
                except Exception as _sil_exc:
                    from services.runtime_incident_store import record_runtime_incident as _rec_inc
                    _rec_inc("services.local_ai_formatter", "run_complete_book_ai_pipeline_L1442", _sil_exc, severity="debug")

        uni_by_idx: Dict[int, Optional[Tuple[str, str, Optional[bool]]]] = {
            f_idx: u_out for f_idx, u_out in zip(flagged_indices, flagged_outs)
        }
        for c_idx, det_txt in pre_cleaned_by_idx.items():
            orig_tr_c = str(pages[c_idx].get("translated_text") or "").strip()
            uni_by_idx[c_idx] = (orig_tr_c, det_txt, None)

        for idx0, pg in enumerate(pages):
            u_out = uni_by_idx.get(idx0)
            if u_out is None:
                continue
            trans, new_txt, accepted = u_out
            if accepted:
                mark_polished(pg)
                if new_txt != trans:
                    pg["translated_text"] = new_txt
                    pg["literary_polished"] = True
                    improved_n += 1
                llm_n += 1
            else:
                if accepted is False:
                    mark_not_polished(pg)
                if new_txt != trans:
                    pg["translated_text"] = new_txt
                    improved_n += 1
                fallback_n += 1

        from services.first_time_right_gate import auto_heal_flagged_pages
        ftr_heal = auto_heal_flagged_pages(pages, target_lang=target_lang)

        r3 = auto_format_and_align_entire_book(
            bundle,
            model_name=model_name,
            progress_cb=_stage_cb(0.75, 0.23),
            use_llm=False,
        )
        bundle["step_translation_checked"] = True
        bundle["step_grammar_checked"] = True
        bundle["step_aligned_to_input"] = True
        bundle["step_human_polished"] = True
        r1 = {"total_pages": total, "improved_pages": improved_n, "llm_pages": llm_n, "fallback_pages": fallback_n}
        r2 = {"total_pages": total, "changed_pages": improved_n + int(ftr_heal.get("healed_pages") or 0), "llm_pages": llm_n, "fallback_pages": fallback_n}
        r4 = {"total_pages": total, "polished_pages": improved_n, "llm_pages": llm_n, "fallback_pages": fallback_n}
    else:
        r1 = correct_translation_entire_book(bundle, model_name=model_name, progress_cb=_stage_cb(0.0, 0.25), transport_fn=transport_fn, book_bible_terms=bible_terms)
        r2 = fix_grammar_entire_book(bundle, model_name=model_name, progress_cb=_stage_cb(0.25, 0.25), transport_fn=transport_fn)
        bundle["step_grammar_checked"] = True
        r3 = auto_format_and_align_entire_book(bundle, model_name=model_name, progress_cb=_stage_cb(0.50, 0.25), transport_fn=transport_fn)
        bundle["step_aligned_to_input"] = True
        r4 = humanize_literary_entire_book(bundle, model_name=model_name, progress_cb=_stage_cb(0.75, 0.25), transport_fn=transport_fn, book_bible_terms=bible_terms)

    for pg in pages:
        pg["approved"] = not is_untranslated(pg)
    if progress_cb is not None:
        progress_cb(1.0, "All 4 AI enhancement stages complete!")

    card = compute_book_quality_scorecard(bundle)
    return {
        "unified_single_pass": bool(unified_single_pass),
        "book_bible_terms": bible_terms,
        "before_readability": before_readability,
        "after_readability": int(card.get("human_readability") or 0),
        "step1_translation": r1,
        "step2_grammar": r2,
        "step3_alignment": r3,
        "step4_humanize": r4,
        "scorecard": card,
    }


def local_ai_suggest_word_improvements(
    text: str,
    target_lang: str = "hin",
    model_name: str = "qwen2.5:3b-instruct",
    *,
    page_number: int = 1,
    base_url: Optional[str] = None,
    transport_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
) -> Dict[str, Any]:
    """
    Returns structured `[{suggestion_id, page_number, original_phrase, suggested_phrase, reason, source, status}]`
    word-choice improvements from Local AI (or offline rule-based suggestions on fallback).
    """
    original = (text or "").strip()
    if not original:
        return {
            "suggestions": [],
            "engine": "offline_rules",
            "model": model_name,
            "used_fallback": True,
            "fallback_reason": "Input text is empty.",
        }

    lang_name = _resolve_language_name(target_lang)
    sys_prompt = (
        f"You are a {lang_name} book editor. Return ONLY a JSON array of up to 5 concrete word-choice "
        'improvements. Each object must have keys: "original_phrase", "suggested_phrase", "reason". '
        "Every original_phrase must be an exact substring of the input text."
    )
    raw_resp, fail_reason = _call_local_chat_completion_with_reason(
        system_prompt=sys_prompt,
        user_prompt=original,
        model_name=model_name,
        base_url=base_url,
        transport_fn=transport_fn,
    )

    if raw_resp:
        parsed_items: List[Dict[str, Any]] = []
        try:
            m = re.search(r"\[.*\]", raw_resp, re.DOTALL)
            data = json.loads(m.group(0) if m else raw_resp)
            if isinstance(data, list):
                for item in data[:8]:
                    if not isinstance(item, dict):
                        continue
                    orig_p = str(item.get("original_phrase", "")).strip()
                    sugg_p = str(item.get("suggested_phrase", "")).strip()
                    reason = str(item.get("reason", "Better word choice")).strip()
                    if orig_p and sugg_p and orig_p != sugg_p and orig_p in original:
                        parsed_items.append({
                            "suggestion_id": f"loc_{uuid.uuid4().hex[:8]}",
                            "page_number": int(page_number),
                            "original_phrase": orig_p,
                            "suggested_phrase": sugg_p,
                            "reason": reason,
                            "source": "local_ai",
                            "status": "pending",
                        })
        except Exception:
            parsed_items = []

        if parsed_items:
            return {
                "suggestions": parsed_items,
                "engine": "local_llm",
                "model": model_name,
                "used_fallback": False,
                "fallback_reason": "",
            }
        fail_reason = "Local LLM returned no valid JSON word suggestions matching the page text."

    offline_sugs = generate_offline_suggestions(
        page_number=page_number,
        original_text=original,
        translated_text=original,
        target_lang=target_lang,
    )
    return {
        "suggestions": offline_sugs,
        "engine": "offline_rules",
        "model": model_name,
        "used_fallback": True,
        "fallback_reason": fail_reason,
    }


# ------------------------------------------------------------------
# Dedicated AI Correction Tab & RAG-Grounded Q&A Helpers
# ------------------------------------------------------------------

CORRECTION_MODES: Dict[str, Dict[str, str]] = {
    "literary_human": {
        "label": "🏆 Human Literary Book Rewrite (Natural SOV Prose)",
        "instruction": (
            "Rewrite mechanical machine-translated prose into natural, publication-grade human literary "
            "prose. Restructure literal English SVO word order into idiomatic target-language SOV flow, "
            "fix gender/number/postposition agreement, eliminate literal calques, and strictly preserve "
            "all dates, numbers, names, and historical facts."
        ),
    },
    "grammar": {
        "label": "✍️ Grammar & Punctuation Polish",
        "instruction": (
            "Fix grammar, spelling, gender/verb agreement, and punctuation only. "
            "Preserve the author's meaning, numbers, dates, and names."
        ),
    },
    "fluency": {
        "label": "📖 Fluency & Natural Book Tone",
        "instruction": (
            "Improve readability, phrasing, and natural literary flow while staying strictly "
            "faithful to all facts, numbers, dates, and proper nouns."
        ),
    },
    "formatting": {
        "label": "📐 Formatting & Paragraph Cleanup",
        "instruction": (
            "Join broken mid-sentence line wraps, clean OCR spacing artifacts, and organize "
            "headings, paragraphs, and bullet lists cleanly without altering facts or numbers."
        ),
    },
    "consistency": {
        "label": "📚 Terminology & Consistency Polish (RAG-Grounded)",
        "instruction": (
            "Enforce consistent terminology, character/entity names, and book tone using the "
            "provided Reference Context and Preferred Terminology. Preserve all numbers and facts."
        ),
    },
}


def build_word_diff_html(before: str, after: str) -> str:
    """Builds an XSS-safe inline HTML word-level diff highlighting additions and removals."""
    a_tokens = (before or "").split()
    b_tokens = (after or "").split()
    sm = difflib.SequenceMatcher(None, a_tokens, b_tokens)
    parts: List[str] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            parts.append(html_lib.escape(" ".join(a_tokens[i1:i2])))
        elif tag == "delete":
            seg = html_lib.escape(" ".join(a_tokens[i1:i2]))
            parts.append(
                f"<del style='background:#FEE2E2;color:#991B1B;padding:1px 3px;border-radius:3px;'>{seg}</del>"
            )
        elif tag == "insert":
            seg = html_lib.escape(" ".join(b_tokens[j1:j2]))
            parts.append(
                f"<ins style='background:#DCFCE7;color:#166534;padding:1px 3px;border-radius:3px;text-decoration:none;'>{seg}</ins>"
            )
        elif tag == "replace":
            seg_old = html_lib.escape(" ".join(a_tokens[i1:i2]))
            seg_new = html_lib.escape(" ".join(b_tokens[j1:j2]))
            parts.append(
                f"<del style='background:#FEE2E2;color:#991B1B;padding:1px 3px;border-radius:3px;'>{seg_old}</del> "
                f"<ins style='background:#DCFCE7;color:#166534;padding:1px 3px;border-radius:3px;text-decoration:none;'>{seg_new}</ins>"
            )
    return (
        "<div style='line-height:1.8;font-size:14px;padding:12px;border:1px solid #E5E7EB;"
        "border-radius:8px;background:#FFFFFF;color:#111827;'>"
        + " ".join(p for p in parts if p)
        + "</div>"
    )


def local_ai_correct_text(
    text: str,
    *,
    target_lang: str = "hin",
    model_name: str = "qwen2.5:1.5b-instruct",
    correction_mode: str = "grammar",
    custom_instruction: str = "",
    rag_context: str = "",
    base_url: Optional[str] = None,
    transport_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
) -> Dict[str, Any]:
    """
    Unified RAG-grounded Local AI correction engine for the dedicated AI Correction tab.
    Returns corrected text, engine used, latency, safety verification, and inline HTML diff.
    """
    t0 = time.perf_counter()
    original = (text or "").strip()
    if not original:
        return {
            "text": "",
            "engine": "offline_rules",
            "model": model_name,
            "elapsed_seconds": 0.0,
            "used_fallback": True,
            "fallback_reason": "Input text is empty.",
            "safety_ok": True,
            "safety_flags": [],
            "changed": False,
            "diff_html": build_word_diff_html("", ""),
            "rag_used": False,
        }

    mode_key = correction_mode if correction_mode in CORRECTION_MODES else "grammar"
    lang_name = _resolve_language_name(target_lang)
    mode_instr = CORRECTION_MODES[mode_key]["instruction"]
    extra = (custom_instruction or "").strip()
    rag_block = (rag_context or "").strip()

    sys_parts = [
        f"You are an expert {lang_name} book editor and proofreader.",
        mode_instr,
        f"Keep the output strictly in {lang_name}.",
        "STRICTLY preserve all numbers, dates, and factual meaning.",
        "Return ONLY the corrected text with no explanations or markdown fences.",
    ]
    if extra:
        sys_parts.append(f"Additional user instruction: {extra}")
    sys_prompt = " ".join(sys_parts)

    user_prompt = (
        f"<reference_context>\n{rag_block}\n</reference_context>\n\n"
        f"<text_to_correct>\n{original}\n</text_to_correct>"
        if rag_block
        else original
    )

    candidate, fail_reason = _call_local_chat_completion_with_reason(
        system_prompt=sys_prompt,
        user_prompt=user_prompt,
        model_name=model_name,
        base_url=base_url,
        transport_fn=transport_fn,
    )

    safety_ok = True
    safety_flags: List[str] = []
    if candidate:
        # Strip accidental XML wrapper tags if a small model echoed them
        cleaned_cand = re.sub(r"</?text_to_correct>", "", candidate).strip()
        safety = EnhanceSafetyChecker.check_safety(
            source_text=original,
            current_text=original,
            enhanced_text=cleaned_cand,
            target_lang=target_lang,
        )
        num_corrupted = any("Number mismatch" in f for f in safety.get("flags", []))
        if safety.get("is_valid") and not num_corrupted:
            elapsed = round(time.perf_counter() - t0, 2)
            return {
                "text": cleaned_cand,
                "engine": "local_llm",
                "model": model_name,
                "elapsed_seconds": elapsed,
                "used_fallback": False,
                "fallback_reason": "",
                "safety_ok": True,
                "safety_flags": safety.get("flags", []),
                "changed": cleaned_cand != original,
                "diff_html": build_word_diff_html(original, cleaned_cand),
                "rag_used": bool(rag_block),
            }
        safety_ok = False
        safety_flags = safety.get("flags", [])
        fail_reason = f"Safety guard rejected LLM output ({'; '.join(safety_flags) or 'integrity check failed'})."

    # Deterministic offline fallback
    if mode_key == "formatting":
        fb_txt = fix_indic_punctuation_and_spacing(format_bullet_lists(join_broken_lines(original)), target_lang=target_lang)
    else:
        fb_txt = fix_indic_punctuation_and_spacing(original, target_lang=target_lang)
    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "text": fb_txt,
        "engine": "offline_rules",
        "model": model_name,
        "elapsed_seconds": elapsed,
        "used_fallback": True,
        "fallback_reason": fail_reason,
        "safety_ok": safety_ok,
        "safety_flags": safety_flags,
        "changed": fb_txt != original,
        "diff_html": build_word_diff_html(original, fb_txt),
        "rag_used": bool(rag_block),
    }


def local_ai_answer_with_rag(
    question: str,
    *,
    retrieved_chunks: Sequence[Dict[str, Any]],
    glossary_entries: Sequence[Dict[str, Any]] = (),
    target_lang: str = "eng",
    model_name: str = "qwen2.5:1.5b-instruct",
    base_url: Optional[str] = None,
    transport_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
) -> Dict[str, Any]:
    """
    Answers a user question grounded strictly in retrieved offline RAG chunks (with [Page N] citations).
    Falls back cleanly to extractive page excerpts if Ollama is unavailable.
    """
    t0 = time.perf_counter()
    q = (question or "").strip()
    if not q:
        return {
            "answer": "Please enter a question to search your indexed book.",
            "engine": "offline_rag",
            "elapsed_seconds": 0.0,
            "used_fallback": True,
            "fallback_reason": "Empty question.",
            "citations": [],
        }

    if not retrieved_chunks and not glossary_entries:
        return {
            "answer": "No matching passages found in the indexed book yet. Click 'Index Current Book' first.",
            "engine": "offline_rag",
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "used_fallback": True,
            "fallback_reason": "No matching RAG chunks.",
            "citations": [],
        }

    citations = sorted({int(c.get("page_number", 0)) for c in retrieved_chunks if int(c.get("page_number", 0)) > 0})
    context_lines: List[str] = []
    for ch in list(retrieved_chunks)[:4]:
        pn = ch.get("page_number", "?")
        body = str(ch.get("translated_text") or ch.get("source_text") or "").strip()
        context_lines.append(f"[Page {pn}] {body[:320]}")
    for g in list(glossary_entries)[:5]:
        context_lines.append(f"[Glossary] {g.get('source_term', '')} => {g.get('target_term', '')}")
    context_str = "\n".join(context_lines)

    sys_prompt = (
        "You are a concise offline book assistant. Answer the user's question using ONLY the provided "
        "book excerpts and glossary. Always cite page numbers like [Page 3]. If the answer is not in the "
        "excerpts, say so clearly."
    )
    user_prompt = f"Book Excerpts:\n{context_str}\n\nQuestion: {q}"

    ans, fail_reason = _call_local_chat_completion_with_reason(
        system_prompt=sys_prompt,
        user_prompt=user_prompt,
        model_name=model_name,
        base_url=base_url,
        transport_fn=transport_fn,
    )
    elapsed = round(time.perf_counter() - t0, 2)
    if ans:
        return {
            "answer": ans,
            "engine": "local_llm_rag",
            "elapsed_seconds": elapsed,
            "used_fallback": False,
            "fallback_reason": "",
            "citations": citations,
        }

    # Extractive offline RAG fallback (still gives instant grounded answers without LLM!)
    extractive = "Matching passages from your book:\n\n" + "\n\n".join(context_lines[:3])
    return {
        "answer": extractive,
        "engine": "offline_rag_extractive",
        "elapsed_seconds": elapsed,
        "used_fallback": True,
        "fallback_reason": fail_reason,
        "citations": citations,
    }
