"""
services/runtime_secrets.py
---------------------------
Single Source of Truth for Runtime Credential & AI Provider Resolution (Zero-SSH).

Resolution Order:
  1. Admin Credential Vault SQLite DB (Primary — active & enabled keys)
  2. Process `.env` / environment variables (Legacy Fallback Only)

Cache Invalidation:
  - Any Admin Save / Clear / Toggle / Priority change immediately invalidates the
    in-memory cache so active web routes & background workers pick up changes on
    the very next request with ZERO server restart.

Unified AI Polishing Dispatch:
  - Walks the Admin-configured Provider Priority Order:
      e.g. `do_inference -> ollama -> gemini -> openai -> bhashini -> human_only`
  - Automatically falls back safely to Human Review (`human_review_recommended=True`)
    when all AI providers are disabled, cleared, or unreachable.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from services.safe_http import urlopen_no_redirect
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from services.admin_vault import (
    AdminCredentialVault,
    DEFAULT_PROVIDER_PRIORITY,
    VAULT_KEY_SPECS,
    assert_vault_admin,
)
from services.ai_model_catalog import DEFAULT_FRONTIER_LITERARY_MODEL, chat_request_options, native_model_name
from services.ai_provider import get_secure_ssl_context
from services.ollama_manager import (
    get_ollama_status,
    normalize_ollama_host,
    select_best_installed_ollama_model,
)
from services.spaces_storage import DigitalOceanSpacesClient

logger = logging.getLogger(__name__)


def engine_label(active_provider: str, do_model: str = "") -> str:
    """The sidebar's name for the engine that `get_active_ai_subsystem_summary` reports."""
    if active_provider == "do_inference":
        return f"☁️ DO Serverless (`{do_model or 'ready'}`)"
    if active_provider == "ollama":
        return "🦙 Local Ollama"
    if active_provider in ("gemini", "openai"):
        return f"☁️ External AI ({'Gemini' if active_provider == 'gemini' else 'OpenAI'})"
    return "👤 Offline / Human-Only"


class TruncatedReplyError(Exception):
    """The model stopped at its length limit, so the end of the text is missing."""

    def __init__(self, input_tokens: int = 0, output_tokens: int = 0) -> None:
        super().__init__("reply was cut off at the length limit")
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens


class RuntimeSecretsService:
    """Thread-safe runtime resolver backed by AdminCredentialVault with instant cache invalidation."""

    def __init__(self, vault: Optional[AdminCredentialVault] = None) -> None:
        self._vault = vault if vault is not None else AdminCredentialVault()
        self._lock = threading.RLock()
        self._cache: Dict[str, Tuple[str, bool, Dict[str, Any]]] = {}
        self._version: int = 0

    @property
    def vault(self) -> AdminCredentialVault:
        return self._vault

    @property
    def cache_version(self) -> int:
        return self._version

    def invalidate_cache(self) -> int:
        """Immediately clears cached credentials so active workers pick up changes live."""
        with self._lock:
            self._cache.clear()
            self._version += 1
            return self._version

    # ---- Admin Write Proxies (auto-invalidate cache) ----
    def save_credential(
        self,
        actor: Any,
        *,
        key_name: str,
        value: str,
        is_enabled: Optional[bool] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        res = self._vault.save_credential(
            actor,
            key_name=key_name,
            value=value,
            is_enabled=is_enabled,
            metadata=metadata,
        )
        self.invalidate_cache()
        return res

    def clear_credential(self, actor: Any, *, key_name: str) -> Dict[str, Any]:
        res = self._vault.clear_credential(actor, key_name=key_name)
        self.invalidate_cache()
        return res

    def set_enabled(self, actor: Any, *, key_name: str, enabled: bool) -> Dict[str, Any]:
        res = self._vault.set_enabled(actor, key_name=key_name, enabled=enabled)
        self.invalidate_cache()
        return res

    def set_provider_priority(self, actor: Any, priority_order: Sequence[str]) -> Dict[str, Any]:
        valid = [p for p in priority_order if p in DEFAULT_PROVIDER_PRIORITY]
        for p in DEFAULT_PROVIDER_PRIORITY:
            if p not in valid:
                valid.append(p)
        res = self._vault.save_credential(
            actor,
            key_name="provider_priority",
            value=json.dumps(valid),
            is_enabled=True,
        )
        self.invalidate_cache()
        return res

    def list_masked(self, actor: Any) -> Dict[str, Dict[str, Any]]:
        return self._vault.list_masked_credentials(actor)

    def list_audit(self, actor: Any, *, limit: int = 50) -> List[Dict[str, Any]]:
        return self._vault.list_audit_log(actor, limit=limit)

    # ---- Backend-Only Runtime Resolution ----
    def resolve(self, key_name: str, *, require_enabled: bool = True) -> Tuple[str, str]:
        """
        Resolves `(value, source)` where source is `'vault'`, `'env'`, `'default'`, or `'none'`.
        If a key exists in the vault and was explicitly disabled (`is_enabled=False`) or cleared,
        returns `('', 'disabled')` when `require_enabled=True` so disabling in Admin works immediately.
        """
        spec = VAULT_KEY_SPECS.get(key_name)
        if spec is None:
            return "", "none"

        with self._lock:
            cached = self._cache.get(key_name)
        if cached is None:
            rec = self._vault.get_internal_record(key_name)
            if rec is not None:
                cached = (rec["value"], bool(rec["is_enabled"]), rec["metadata"])
            else:
                cached = ("__UNSET__", False, {})
            with self._lock:
                self._cache[key_name] = cached

        val, is_en, _meta = cached
        if val != "__UNSET__":
            if require_enabled and not is_en:
                return "", "disabled"
            if val:
                return val, "vault"
            # Key was explicitly cleared in vault -> do not resurrect from env if secret
            if spec["is_secret"]:
                return "", "cleared"

        # Legacy `.env` fallback only when never configured/cleared in vault
        for env_var in spec.get("env_fallback", ()):
            ev = (os.environ.get(env_var) or "").strip()
            if ev:
                return ev, "env"

        default_val = str(spec.get("default") or "")
        return (default_val, "default") if default_val else ("", "none")

    def get_provider_priority(self) -> List[str]:
        raw, _src = self.resolve("provider_priority", require_enabled=False)
        try:
            parsed = json.loads(raw) if raw else list(DEFAULT_PROVIDER_PRIORITY)
            if isinstance(parsed, list) and parsed:
                return [str(p) for p in parsed]
        except Exception:
            pass
        return list(DEFAULT_PROVIDER_PRIORITY)

    def get_do_inference_config(self) -> Dict[str, Any]:
        key, k_src = self.resolve("do_model_access_key", require_enabled=True)
        if not key:
            pat, pat_src = self.resolve("do_personal_access_token", require_enabled=True)
            if pat:
                key, k_src = pat, f"pat:{pat_src}"
        base_url, _ = self.resolve("do_base_url", require_enabled=False)
        polish_model, _ = self.resolve("do_polish_model", require_enabled=False)
        legal_model, _ = self.resolve("do_legal_model", require_enabled=False)
        rec = self._vault.get_internal_record("do_model_access_key")
        models_cached = list((rec or {}).get("metadata", {}).get("available_models") or [])
        best_default = self._pick_best_do_model(models_cached) or DEFAULT_FRONTIER_LITERARY_MODEL
        eff_polish = polish_model if (polish_model and not self._is_non_chat_do_model(polish_model)) else best_default
        eff_legal = legal_model if (legal_model and not self._is_non_chat_do_model(legal_model)) else eff_polish
        return {
            "configured": bool(key),
            "api_key": key,
            "key_source": k_src,
            "base_url": (base_url or "https://inference.do-ai.run/v1").rstrip("/"),
            "polish_model": eff_polish,
            "legal_model": eff_legal,
            "available_models": models_cached,
        }

    def get_spaces_client(
        self,
        *,
        transport_fn: Optional[Callable[[str, str, Dict[str, str], bytes], Tuple[int, bytes]]] = None,
    ) -> Optional[DigitalOceanSpacesClient]:
        ak, _ = self.resolve("do_spaces_access_key", require_enabled=True)
        sk, _ = self.resolve("do_spaces_secret_key", require_enabled=True)
        bucket, _ = self.resolve("do_spaces_bucket", require_enabled=False)
        region, _ = self.resolve("do_spaces_region", require_enabled=False)
        if not (ak and sk and bucket):
            return None
        return DigitalOceanSpacesClient(
            access_key=ak,
            secret_key=sk,
            bucket=bucket,
            region=region or "blr1",
            transport_fn=transport_fn,
        )

    # ---- Live Connection Testers (Admin-Only) ----
    def test_do_inference_connection(
        self,
        actor: Any,
        *,
        transport_fn: Optional[Callable[[str, Dict[str, str]], Tuple[int, str]]] = None,
    ) -> Dict[str, Any]:
        """Tests DigitalOcean Serverless Inference via `GET {base_url}/models` and caches model list."""
        assert_vault_admin(actor)
        cfg = self.get_do_inference_config()
        if not cfg["configured"]:
            self._vault.record_test_result(
                actor,
                key_name="do_model_access_key",
                status="not_configured",
                error_message="No Model Access Key or DO PAT is configured/enabled.",
            )
            self.invalidate_cache()
            return {"ok": False, "status": "not_configured", "models": [], "latency_ms": None, "message": "Not Configured"}

        url = f"{cfg['base_url']}/models"
        headers = {"Authorization": f"Bearer {cfg['api_key']}", "Accept": "application/json"}
        t0 = time.monotonic()
        try:
            if transport_fn is not None:
                code, body = transport_fn(url, headers)
            else:
                req = urllib.request.Request(url, headers=headers, method="GET")
                with urlopen_no_redirect(req, timeout=12.0, context=get_secure_ssl_context()) as resp:
                    code = int(getattr(resp, "status", 200))
                    body = resp.read().decode("utf-8", errors="replace")
            latency_ms = int(round((time.monotonic() - t0) * 1000))
            if 200 <= code < 300:
                payload = json.loads(body) if body.strip() else {}
                models = [
                    str(m.get("id") or m.get("name") or "")
                    for m in (payload.get("data") or payload.get("models") or [])
                    if isinstance(m, dict) and (m.get("id") or m.get("name"))
                ]
                self._vault.record_test_result(
                    actor,
                    key_name="do_model_access_key",
                    status="connected",
                    latency_ms=latency_ms,
                    metadata={"available_models": models},
                )
                # Auto-populate default polish & legal models using chat-capable selector (never embedding/TTS/image models)
                if models:
                    best_chat = self._pick_best_do_model(models) or models[0]
                    cur_pol, _ = self.resolve("do_polish_model", require_enabled=False)
                    if not cur_pol or self._is_non_chat_do_model(cur_pol):
                        self._vault.save_credential(actor, key_name="do_polish_model", value=best_chat, is_enabled=True)
                    cur_leg, _ = self.resolve("do_legal_model", require_enabled=False)
                    if not cur_leg or self._is_non_chat_do_model(cur_leg):
                        self._vault.save_credential(actor, key_name="do_legal_model", value=best_chat, is_enabled=True)
                self.invalidate_cache()
                return {
                    "ok": True,
                    "status": "connected",
                    "models": models,
                    "latency_ms": latency_ms,
                    "message": f"Connected to DigitalOcean Serverless Inference ({len(models)} model(s), {latency_ms} ms).",
                }
            bal = detect_do_balance_or_quota_error(code, body)
            if bal["is_balance_issue"]:
                status_lbl = bal["status"]
                msg = bal["alert_message"]
            else:
                status_lbl = "invalid" if code in (401, 403) else "offline"
                msg = f"HTTP {code} from {cfg['base_url']}/models"
            self._vault.record_test_result(actor, key_name="do_model_access_key", status=status_lbl, latency_ms=latency_ms, error_message=msg)
            self.invalidate_cache()
            return {"ok": False, "status": status_lbl, "models": [], "latency_ms": latency_ms, "message": msg, "balance_alert": bal if bal["is_balance_issue"] else None}
        except urllib.error.HTTPError as he:
            latency_ms = int(round((time.monotonic() - t0) * 1000))
            err_body = ""
            try:
                err_body = he.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            bal = detect_do_balance_or_quota_error(he.code, err_body, dict(he.headers or {}))
            if bal["is_balance_issue"]:
                status_lbl = bal["status"]
                msg = bal["alert_message"]
            else:
                status_lbl = "invalid" if he.code in (401, 403) else "offline"
                msg = f"HTTP {he.code}: Invalid or rejected access key."
            self._vault.record_test_result(actor, key_name="do_model_access_key", status=status_lbl, latency_ms=latency_ms, error_message=msg)
            self.invalidate_cache()
            return {"ok": False, "status": status_lbl, "models": [], "latency_ms": latency_ms, "message": msg, "balance_alert": bal if bal["is_balance_issue"] else None}
        except Exception as exc:
            latency_ms = int(round((time.monotonic() - t0) * 1000))
            msg = self._vault.redact_secrets(f"Connection failed: {type(exc).__name__}")
            self._vault.record_test_result(actor, key_name="do_model_access_key", status="offline", latency_ms=latency_ms, error_message=msg)
            self.invalidate_cache()
            return {"ok": False, "status": "offline", "models": [], "latency_ms": latency_ms, "message": msg}

    def test_spaces_connection(
        self,
        actor: Any,
        *,
        transport_fn: Optional[Callable[[str, str, Dict[str, str], bytes], Tuple[int, bytes]]] = None,
    ) -> Dict[str, Any]:
        assert_vault_admin(actor)
        client = self.get_spaces_client(transport_fn=transport_fn)
        if client is None:
            self._vault.record_test_result(
                actor,
                key_name="do_spaces_access_key",
                status="not_configured",
                error_message="Spaces access key, secret key, and bucket are required.",
            )
            self.invalidate_cache()
            return {"ok": False, "status": "not_configured", "message": "Not Configured"}
        res = client.test_connection()
        self._vault.record_test_result(
            actor,
            key_name="do_spaces_access_key",
            status=res["status"],
            latency_ms=res.get("latency_ms"),
            error_message="" if res["ok"] else res["message"],
            metadata={"endpoint": res.get("endpoint", "")},
        )
        self.invalidate_cache()
        return res

    # ---- Unified Human-First AI Polishing Dispatcher ----
    def get_active_ai_subsystem_summary(self) -> Dict[str, Any]:
        """Returns safe, secret-free live status of the AI subsystem for UI badges."""
        do_cfg = self.get_do_inference_config()
        ol_host, ol_src = self.resolve("ollama_host_url", require_enabled=True)
        gem_k, _ = self.resolve("gemini_api_key", require_enabled=True)
        oai_k, _ = self.resolve("openai_api_key", require_enabled=True)
        priority = self.get_provider_priority()
        active_provider = "human_only"
        for p in priority:
            if p == "do_inference" and do_cfg["configured"]:
                active_provider = "do_inference"
                break
            if p == "ollama" and ol_src != "disabled":
                st = get_ollama_status(ol_host or "http://127.0.0.1:11434", timeout=0.6)
                if st["running"]:
                    active_provider = "ollama"
                    break
            if p == "gemini" and gem_k:
                active_provider = "gemini"
                break
            if p == "openai" and oai_k:
                active_provider = "openai"
                break
        return {
            "active_provider": active_provider,
            "priority": priority,
            "do_inference_configured": do_cfg["configured"],
            "do_polish_model": do_cfg["polish_model"],
            "do_legal_model": do_cfg["legal_model"],
            "status_label": (
                f"🟢 DigitalOcean Serverless Inference ({do_cfg['polish_model']})"
                if active_provider == "do_inference"
                else "🟢 Local Ollama Connected"
                if active_provider == "ollama"
                else f"🟢 External Cloud AI ({active_provider.title()})"
                if active_provider in ("gemini", "openai")
                else "⚪ Not Configured / Offline — Human Review Priority"
            ),
        }

    def fetch_live_do_models(self, *, timeout: float = 8.0) -> List[str]:
        """Fetches live model IDs from DigitalOcean Serverless Inference `GET /v1/models`."""
        cfg = self.get_do_inference_config()
        if not cfg["configured"]:
            return []
        url = f"{cfg['base_url']}/models"
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {cfg['api_key']}",
                "Accept": "application/json",
                "User-Agent": "KLINGUA-AI/1.0",
            },
            method="GET",
        )
        try:
            ctx = get_secure_ssl_context() if url.startswith("https://") else None
            with urlopen_no_redirect(req, timeout=max(2.0, float(timeout)), context=ctx) as resp:
                payload = json.loads(resp.read().decode("utf-8", errors="replace"))
            models = [
                str(m.get("id") or m.get("name") or "").strip()
                for m in (payload.get("data") or payload.get("models") or [])
                if isinstance(m, dict) and (m.get("id") or m.get("name"))
            ]
            return [m for m in models if m]
        except Exception:
            return []

    @staticmethod
    def _is_non_chat_do_model(model_id: str) -> bool:
        low = str(model_id or "").strip().lower()
        if not low:
            return True
        non_chat_markers = (
            "embed", "mini-lm", "bge-", "e5-", "gte-", "mpnet", "rerank",
            "whisper", "tts", "stable-diffusion", "gpt-image", "-t2v-", "wan2",
        )
        return any(tok in low for tok in non_chat_markers)

    @classmethod
    def _pick_best_do_model(cls, models: Sequence[str]) -> str:
        if not models:
            return ""
        chat_models = [m for m in models if not cls._is_non_chat_do_model(m)]
        pool = chat_models or list(models)
        # Best measured models for Indian languages first (see `ai_model_catalog`)
        preferred_subs = (
            "openai-gpt-6.2-sol",
            "openai-gpt-6-1-sol",
            "openai-gpt-6.1-terra",
            "qwen3.8-max",
            "anthropic-claude-4.6-sonnet",
            "anthropic-claude-sonnet-5",
            "openai-gpt-4.1",
            "deepseek-v4-pro",
            "llama3.3",
            "llama-3.3",
            "qwen",
            "claude",
            "deepseek",
            "gpt",
            "mistral",
            "llama3",
            "llama",
        )
        for sub in preferred_subs:
            for m in pool:
                if sub in m.lower():
                    return m
        return str(pool[0])

    def get_available_do_models(self) -> List[str]:
        """Returns cached DigitalOcean Serverless Inference model IDs from Admin Vault metadata."""
        models: List[str] = []
        try:
            rec = self._vault.get_internal_record("do_model_access_key")
            meta = (rec or {}).get("metadata") or {}
            for m in (meta.get("available_models") or []):
                s = str(m or "").strip()
                if s and s not in models:
                    models.append(s)
        except Exception:
            pass
        cfg = self.get_do_inference_config()
        for m in (cfg.get("polish_model", ""), cfg.get("legal_model", "")):
            s = str(m or "").strip()
            if s and s not in models:
                models.insert(0, s)
        return models

    def call_active_ai_polisher(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        purpose: str = "polish",
        preferred_model: str = "",
        prefer_do_inference: bool = False,
        temperature: float = 0.0,
        timeout: float = 45.0,
        actor: Optional[Any] = None,
        action_label: str = "AI Polish",
        book_title: str = "",
        consent_accepted: bool = True,
        allow_local: bool = True,
        usage_ledger: Optional[Any] = None,
        transport_fn: Optional[Callable[[str, Dict[str, str], Dict[str, Any]], str]] = None,
    ) -> Dict[str, Any]:
        """
        Executes a chat completion across the Admin-configured Provider Priority Chain
        with zero restart lag, strict RBAC monthly budget enforcement, and automatic
        token/cost logging to `AIUsageLedger`. `allow_local=False` never falls back to the small
        local Ollama model, for work that must be publishing grade.
        """
        from services.ai_usage_ledger import (
            compute_cost_usd,
            estimate_ai_call_cost,
            estimate_tokens,
            get_ai_usage_ledger,
            get_current_ai_actor,
            unattributed_paid_ai_blocked,
        )
        from services.book_cost_budget import BUDGET_REACHED, get_current_book_budget

        eff_actor = actor if actor is not None else get_current_ai_actor()
        ledger = usage_ledger if usage_ledger is not None else get_ai_usage_ledger()
        actor_uname = str(getattr(eff_actor, "username", "") or "").strip() if eff_actor is not None else ""
        actor_role = str(getattr(eff_actor, "role", "user") or "user").strip().lower() if eff_actor is not None else "user"
        actor_uid = int(getattr(eff_actor, "id", 0) or 0) if eff_actor is not None else 0

        # Budget reservation held between `_check_budget` (reserve) and `_log_usage` (settle).
        pending: Dict[str, int] = {"rid": 0}

        def _release_pending() -> None:
            rid = int(pending["rid"] or 0)
            pending["rid"] = 0
            if rid > 0:
                try:
                    ledger.release_reservation(rid)
                except Exception:
                    logger.warning("Could not release AI budget reservation %s", rid, exc_info=True)

        def _check_budget(prov_name: str, model_name: str) -> Tuple[bool, str]:
            _release_pending()
            if not actor_uname:
                if unattributed_paid_ai_blocked():
                    logger.warning(
                        "Blocked unattributed paid AI call (provider=%s, purpose=%s): no authenticated user "
                        "context, so the budget cannot be enforced or the cost attributed.",
                        prov_name,
                        purpose,
                    )
                    return False, (
                        "Paid AI call blocked: no signed-in user is attached to this request, so the monthly "
                        "budget cannot be enforced."
                    )
                return True, ""
            est = estimate_ai_call_cost(
                model=model_name,
                provider=prov_name,
                input_chars=len(system_prompt or "") + len(user_prompt or ""),
            )
            chk = ledger.reserve_budget(
                username=actor_uname,
                role=actor_role,
                estimated_cost_usd=est["estimated_cost_usd"],
                provider=prov_name,
            )
            pending["rid"] = int(chk.get("reservation_id") or 0)
            return bool(chk["allowed"]), str(chk.get("reason") or "")

        def _log_usage(prov_name: str, model_name: str, in_tok: int, out_tok: int, lat_ms: int) -> float:
            cost_v, _, _ = compute_cost_usd(
                model=model_name, provider=prov_name, input_tokens=in_tok, output_tokens=out_tok
            )
            rid = int(pending["rid"] or 0)
            pending["rid"] = 0
            if actor_uname:
                try:
                    ledger.record_ai_usage(
                        username=actor_uname,
                        user_role=actor_role,
                        user_id=actor_uid,
                        provider=prov_name,
                        model=model_name,
                        action_label=action_label,
                        book_title=book_title,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        consent_accepted=consent_accepted,
                        latency_ms=lat_ms,
                        reservation_id=rid,
                    )
                except Exception:
                    # Never lose a billable call silently: the provider already charged for it.
                    logger.error(
                        "AI usage NOT recorded: user=%s provider=%s model=%s in_tokens=%s out_tokens=%s cost_usd=%s",
                        actor_uname, prov_name, model_name, in_tok, out_tok, cost_v,
                        exc_info=True,
                    )
                    if rid > 0:
                        try:
                            ledger.release_reservation(rid)
                        except Exception:
                            pass
            return cost_v

        book_budget = get_current_book_budget()
        priority = list(self.get_provider_priority())
        if prefer_do_inference and "do_inference" in priority:
            priority.remove("do_inference")
            priority.insert(0, "do_inference")
        reasons: List[str] = []
        budget_blocked = False

        for prov in priority:
            _release_pending()  # a previous provider that failed must not keep its reservation
            if prov == "human_only":
                break

            if book_budget is not None and prov != "do_inference":
                continue  # the cost limit is only enforced there

            if prov == "do_inference":
                cfg = self.get_do_inference_config()
                if not cfg["configured"]:
                    reasons.append("DO Inference not configured/enabled")
                    continue
                model = preferred_model or (cfg["legal_model"] if purpose == "legal" else cfg["polish_model"])
                ok_b, b_reason = _check_budget("do_inference", model)
                if not ok_b:
                    budget_blocked = True
                    reasons.append(b_reason)
                    continue
                url = f"{cfg['base_url']}/chat/completions"
                headers = {
                    "Authorization": f"Bearer {cfg['api_key']}",
                    "Content-Type": "application/json",
                }
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ]
                payload = {"model": model, "messages": messages, **chat_request_options(model, temperature)}
                book_hold = book_cost = 0.0
                if book_budget is not None:
                    room = book_budget.reserve(model, system_prompt, user_prompt, payload["max_completion_tokens"])
                    if room is None:
                        budget_blocked = True
                        reasons.append(BUDGET_REACHED)
                        continue
                    payload["max_completion_tokens"], book_hold = room
                    book_cost = book_hold  # a request without an answer may still have been billed
                t0 = time.monotonic()
                try:
                    content, in_t, out_t = self._post_cloud_chat(
                        url, headers, payload, timeout=timeout, transport_fn=transport_fn
                    )
                    book_cost, _, _ = compute_cost_usd(
                        model=model, provider="do_inference", input_tokens=in_t, output_tokens=out_t
                    )
                    if content:
                        lat = int(round((time.monotonic() - t0) * 1000))
                        in_t = in_t or estimate_tokens(len(system_prompt) + len(user_prompt))
                        out_t = out_t or estimate_tokens(content)
                        cost_v = book_cost = _log_usage("do_inference", model, in_t, out_t, lat)
                        return {
                            "text": content,
                            "provider": "do_inference",
                            "model": model,
                            "latency_ms": lat,
                            "input_tokens": in_t,
                            "output_tokens": out_t,
                            "cost_usd": cost_v,
                            "used_fallback": False,
                            "budget_blocked": False,
                            "human_review_recommended": False,
                            "fallback_reason": "",
                        }
                except urllib.error.HTTPError as he:
                    book_cost = 0.0
                    err_body = ""
                    try:
                        err_body = he.read().decode("utf-8", errors="replace").strip()[:220]
                    except Exception:
                        pass
                    # Self-heal a model this account does not have (404) or may not use (403): discover the
                    # live /v1/models and retry once. Not within a book budget: the other model may cost far more.
                    if he.code in (403, 404) and transport_fn is None and book_budget is None:
                        live_models = self.fetch_live_do_models(timeout=min(10.0, float(timeout)))
                        alt_model = self._pick_best_do_model([m for m in live_models if m != model])
                        if alt_model:
                            try:
                                retry_payload = {
                                    "model": alt_model,
                                    "messages": messages,
                                    **chat_request_options(alt_model, temperature),
                                }
                                content, in_t, out_t = self._post_cloud_chat(
                                    url, headers, retry_payload, timeout=timeout, transport_fn=transport_fn
                                )
                                if content:
                                    lat = int(round((time.monotonic() - t0) * 1000))
                                    in_t = in_t or estimate_tokens(len(system_prompt) + len(user_prompt))
                                    out_t = out_t or estimate_tokens(content)
                                    cost_v = _log_usage("do_inference", alt_model, in_t, out_t, lat)
                                    return {
                                        "text": content,
                                        "provider": "do_inference",
                                        "model": alt_model,
                                        "latency_ms": lat,
                                        "input_tokens": in_t,
                                        "output_tokens": out_t,
                                        "cost_usd": cost_v,
                                        "used_fallback": False,
                                        "budget_blocked": False,
                                        "human_review_recommended": False,
                                        "fallback_reason": "",
                                    }
                            except Exception:
                                pass
                    detail = f"DO Inference HTTP {he.code} (model={model})" + (f": {err_body}" if err_body else "")
                    reasons.append(self._vault.redact_secrets(detail))
                except TruncatedReplyError as cut:
                    book_cost = _log_usage("do_inference", model, cut.input_tokens, cut.output_tokens, int((time.monotonic() - t0) * 1000))
                    reasons.append(f"DO Inference {cut} (model={model})")
                except Exception as exc:
                    reasons.append(self._vault.redact_secrets(f"DO Inference error: {type(exc).__name__}"))
                finally:
                    if book_budget is not None:
                        book_budget.settle(book_hold, book_cost)

            elif prov == "ollama":
                if not allow_local:
                    continue
                ol_host, ol_src = self.resolve("ollama_host_url", require_enabled=True)
                if ol_src == "disabled":
                    reasons.append("Local Ollama disabled in Admin Vault")
                    continue
                clean_host = normalize_ollama_host(ol_host or "http://127.0.0.1:11434")
                ol_st = get_ollama_status(clean_host, timeout=0.8) if transport_fn is None else {"running": True, "models": [preferred_model or "qwen2.5:1.5b-instruct"]}
                if not ol_st["running"]:
                    reasons.append("Local Ollama is stopped/offline")
                    continue
                def_m, _ = self.resolve("ollama_default_model", require_enabled=False)
                model = select_best_installed_ollama_model(ol_st.get("models") or [], preferred_model or def_m)
                url = f"{clean_host}/v1/chat/completions"
                _raw_ka = str(os.environ.get("OLLAMA_KEEP_ALIVE", "-1")).strip()
                _ka_val: Any = int(_raw_ka) if _raw_ka.lstrip("-").isdigit() else (_raw_ka or -1)
                payload = {
                    "model": model,
                    "temperature": float(temperature),
                    "keep_alive": _ka_val,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                }
                t0 = time.monotonic()
                try:
                    content, in_t, out_t = self._post_openai_chat_with_usage(
                        url, {"Content-Type": "application/json"}, payload, timeout=timeout, transport_fn=transport_fn
                    )
                    if content:
                        lat = int(round((time.monotonic() - t0) * 1000))
                        in_t = in_t or estimate_tokens(len(system_prompt) + len(user_prompt))
                        out_t = out_t or estimate_tokens(content)
                        _log_usage("ollama", model, in_t, out_t, lat)
                        return {
                            "text": content,
                            "provider": "ollama",
                            "model": model,
                            "latency_ms": lat,
                            "input_tokens": in_t,
                            "output_tokens": out_t,
                            "cost_usd": 0.0,
                            "used_fallback": False,
                            "budget_blocked": False,
                            "human_review_recommended": False,
                            "fallback_reason": "",
                        }
                except Exception as exc:
                    reasons.append(self._vault.redact_secrets(f"Ollama error: {type(exc).__name__}"))

            elif prov == "openai":
                api_key, _ = self.resolve("openai_api_key", require_enabled=True)
                if not api_key:
                    continue
                model = native_model_name(preferred_model, "openai", "gpt-6.1-terra")
                ok_b, b_reason = _check_budget("openai", model)
                if not ok_b:
                    budget_blocked = True
                    reasons.append(b_reason)
                    continue
                url = "https://api.openai.com/v1/chat/completions"
                headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
                payload = {
                    "model": model,
                    **chat_request_options(model, temperature),
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                }
                t0 = time.monotonic()
                try:
                    content, in_t, out_t = self._post_cloud_chat(
                        url, headers, payload, timeout=timeout, transport_fn=transport_fn
                    )
                    if content:
                        lat = int(round((time.monotonic() - t0) * 1000))
                        in_t = in_t or estimate_tokens(len(system_prompt) + len(user_prompt))
                        out_t = out_t or estimate_tokens(content)
                        cost_v = _log_usage("openai", model, in_t, out_t, lat)
                        return {
                            "text": content,
                            "provider": "openai",
                            "model": model,
                            "latency_ms": lat,
                            "input_tokens": in_t,
                            "output_tokens": out_t,
                            "cost_usd": cost_v,
                            "used_fallback": False,
                            "budget_blocked": False,
                            "human_review_recommended": False,
                            "fallback_reason": "",
                        }
                except Exception as exc:
                    reasons.append(self._vault.redact_secrets(f"OpenAI error: {type(exc).__name__}"))

            elif prov == "gemini":
                api_key, _ = self.resolve("gemini_api_key", require_enabled=True)
                if not api_key:
                    continue
                model = native_model_name(preferred_model, "gemini", "gemini-3.8-flash")
                ok_b, b_reason = _check_budget("gemini", model)
                if not ok_b:
                    budget_blocked = True
                    reasons.append(b_reason)
                    continue
                url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
                headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
                payload = {
                    "model": model,
                    "temperature": float(temperature),
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                }
                t0 = time.monotonic()
                try:
                    content, in_t, out_t = self._post_openai_chat_with_usage(
                        url, headers, payload, timeout=timeout, transport_fn=transport_fn
                    )
                    if content:
                        lat = int(round((time.monotonic() - t0) * 1000))
                        in_t = in_t or estimate_tokens(len(system_prompt) + len(user_prompt))
                        out_t = out_t or estimate_tokens(content)
                        cost_v = _log_usage("gemini", model, in_t, out_t, lat)
                        return {
                            "text": content,
                            "provider": "gemini",
                            "model": model,
                            "latency_ms": lat,
                            "input_tokens": in_t,
                            "output_tokens": out_t,
                            "cost_usd": cost_v,
                            "used_fallback": False,
                            "budget_blocked": False,
                            "human_review_recommended": False,
                            "fallback_reason": "",
                        }
                except Exception as exc:
                    reasons.append(self._vault.redact_secrets(f"Gemini error: {type(exc).__name__}"))

        _release_pending()
        return {
            "text": "",
            "provider": "human_only",
            "model": "offline_rules",
            "latency_ms": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_usd": 0.0,
            "used_fallback": True,
            "budget_blocked": budget_blocked,
            "human_review_recommended": True,
            "fallback_reason": "; ".join(reasons) if reasons else "No AI provider configured or enabled — Human Review recommended.",
        }

    @classmethod
    def _post_cloud_chat(
        cls,
        url: str,
        headers: Dict[str, str],
        payload: Dict[str, Any],
        *,
        timeout: float,
        transport_fn: Optional[Callable[[str, Dict[str, str], Dict[str, Any]], str]] = None,
    ) -> Tuple[str, int, int]:
        """Posts a chat request. A model that rejects a setting is asked once more without the optional ones."""
        try:
            return cls._post_openai_chat_with_usage(url, headers, payload, timeout=timeout, transport_fn=transport_fn)
        except urllib.error.HTTPError as err:
            if err.code not in (400, 422):
                raise
            reply_limit = min(8192, payload.get("max_completion_tokens", 8192))
            plain = {"model": payload["model"], "messages": payload["messages"], "max_completion_tokens": reply_limit}
            if plain == payload:
                raise
            return cls._post_openai_chat_with_usage(url, headers, plain, timeout=timeout, transport_fn=transport_fn)

    @staticmethod
    def _post_openai_chat_with_usage(
        url: str,
        headers: Dict[str, str],
        payload: Dict[str, Any],
        *,
        timeout: float = 45.0,
        transport_fn: Optional[Callable[[str, Dict[str, str], Dict[str, Any]], str]] = None,
    ) -> Tuple[str, int, int]:
        if transport_fn is not None:
            return ((transport_fn(url, headers, payload) or "").strip(), 0, 0)
        raw = json.dumps(payload).encode("utf-8")
        req_headers = {
            "Accept": "application/json",
            "User-Agent": "KLINGUA-AI/1.0",
            **headers,
        }
        req = urllib.request.Request(url, data=raw, headers=req_headers, method="POST")
        ctx = get_secure_ssl_context() if url.startswith("https://") else None
        with urlopen_no_redirect(req, timeout=max(3.0, float(timeout)), context=ctx) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        usage = data.get("usage") if isinstance(data, dict) else {}
        in_tok = int((usage or {}).get("prompt_tokens") or 0)
        out_tok = int((usage or {}).get("completion_tokens") or 0)
        choices = data.get("choices") or []
        if choices and isinstance(choices[0], dict):
            if choices[0].get("finish_reason") == "length":
                raise TruncatedReplyError(in_tok, out_tok)
            msg = choices[0].get("message") or {}
            return (str(msg.get("content") or "").strip(), in_tok, out_tok)
        return ("", in_tok, out_tok)

    @staticmethod
    def _post_openai_chat(
        url: str,
        headers: Dict[str, str],
        payload: Dict[str, Any],
        *,
        timeout: float = 45.0,
        transport_fn: Optional[Callable[[str, Dict[str, str], Dict[str, Any]], str]] = None,
    ) -> str:
        content, _, _ = RuntimeSecretsService._post_openai_chat_with_usage(
            url, headers, payload, timeout=timeout, transport_fn=transport_fn
        )
        return content


    def get_do_cloud_credentials(self) -> Dict[str, str]:
        """Resolves DigitalOcean PAT and Spaces credentials dynamically from the encrypted vault."""
        pat, _ = self.resolve("do_personal_access_token", require_enabled=True)
        sp_key, _ = self.resolve("do_spaces_access_key", require_enabled=True)
        sp_sec, _ = self.resolve("do_spaces_secret_key", require_enabled=True)
        sp_bucket, _ = self.resolve("do_spaces_bucket", require_enabled=False)
        sp_region, _ = self.resolve("do_spaces_region", require_enabled=False)
        return {
            "do_api_token": pat,
            "do_spaces_key": sp_key,
            "do_spaces_secret": sp_sec,
            "do_spaces_bucket": sp_bucket or "localai-doc-backups",
            "do_spaces_region": sp_region or "blr1",
        }

    def call_do_embeddings(
        self,
        texts: Sequence[str],
        *,
        model: Optional[str] = None,
        timeout: float = 20.0,
        transport_fn: Optional[Callable[[str, Dict[str, str], Dict[str, Any]], Tuple[int, str, Dict[str, str]]]] = None,
    ) -> Dict[str, Any]:
        """Calls DigitalOcean Serverless Inference `/v1/embeddings` with dynamic vault auth & 402/429 detection."""
        clean_texts = [str(t or "").strip() for t in texts if str(t or "").strip()]
        if not clean_texts:
            return {"ok": True, "vectors": [], "model": model or "", "balance_alert": None}

        cfg = self.get_do_inference_config()
        if not cfg["configured"]:
            return {"ok": False, "vectors": [], "error": "DigitalOcean Inference not configured.", "balance_alert": None}

        emb_model = (model or "text-embedding-3-small").strip()
        url = f"{cfg['base_url']}/embeddings"
        headers = {
            "Authorization": f"Bearer {cfg['api_key']}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        payload = {"model": emb_model, "input": clean_texts}
        try:
            if transport_fn is not None:
                code, body, resp_headers = transport_fn(url, headers, payload)
            else:
                req = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                with urlopen_no_redirect(req, timeout=float(timeout), context=get_secure_ssl_context()) as resp:
                    code = int(getattr(resp, "status", 200))
                    body = resp.read().decode("utf-8", errors="replace")
                    resp_headers = dict(resp.headers or {})
            bal = detect_do_balance_or_quota_error(code, body, resp_headers)
            if bal["is_balance_issue"]:
                return {"ok": False, "vectors": [], "error": bal["alert_message"], "balance_alert": bal}
            if not (200 <= code < 300):
                return {"ok": False, "vectors": [], "error": f"HTTP {code} from {url}", "balance_alert": None}
            data = json.loads(body) if body.strip() else {}
            rows = sorted(data.get("data") or [], key=lambda r: int(r.get("index", 0)))
            vectors = [list(r.get("embedding") or []) for r in rows]
            return {"ok": len(vectors) == len(clean_texts), "vectors": vectors, "model": emb_model, "balance_alert": None}
        except urllib.error.HTTPError as he:
            err_body = ""
            try:
                err_body = he.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            bal = detect_do_balance_or_quota_error(he.code, err_body, dict(he.headers or {}))
            return {
                "ok": False,
                "vectors": [],
                "error": bal["alert_message"] if bal["is_balance_issue"] else f"HTTP {he.code}",
                "balance_alert": bal if bal["is_balance_issue"] else None,
            }
        except Exception as exc:
            return {"ok": False, "vectors": [], "error": self._vault.redact_secrets(str(exc)), "balance_alert": None}

    def call_do_vlm_ocr(
        self,
        image_b64: str,
        *,
        prompt: str = "Extract all text accurately in its original script, preserving paragraphs, headings, and tables.",
        mime_type: str = "image/png",
        model: Optional[str] = None,
        timeout: float = 45.0,
        transport_fn: Optional[Callable[[str, Dict[str, str], Dict[str, Any]], Tuple[int, str, Dict[str, str]]]] = None,
    ) -> Dict[str, Any]:
        """Calls DigitalOcean Serverless Inference multimodal `/v1/chat/completions` for scanned vernacular OCR."""
        cfg = self.get_do_inference_config()
        if not cfg["configured"]:
            return {"ok": False, "text": "", "error": "DigitalOcean Inference not configured.", "balance_alert": None}

        vlm_model = (model or cfg["polish_model"]).strip()
        url = f"{cfg['base_url']}/chat/completions"
        headers = {
            "Authorization": f"Bearer {cfg['api_key']}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        payload = {
            "model": vlm_model,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{image_b64}"}},
                    ],
                }
            ],
        }
        try:
            if transport_fn is not None:
                code, body, resp_headers = transport_fn(url, headers, payload)
            else:
                req = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                with urlopen_no_redirect(req, timeout=float(timeout), context=get_secure_ssl_context()) as resp:
                    code = int(getattr(resp, "status", 200))
                    body = resp.read().decode("utf-8", errors="replace")
                    resp_headers = dict(resp.headers or {})
            bal = detect_do_balance_or_quota_error(code, body, resp_headers)
            if bal["is_balance_issue"]:
                return {"ok": False, "text": "", "error": bal["alert_message"], "balance_alert": bal}
            if not (200 <= code < 300):
                return {"ok": False, "text": "", "error": f"HTTP {code} from {url}", "balance_alert": None}
            data = json.loads(body) if body.strip() else {}
            choices = data.get("choices") or []
            txt = str((choices[0].get("message") or {}).get("content") or "").strip() if choices else ""
            return {"ok": bool(txt), "text": txt, "model": vlm_model, "balance_alert": None}
        except urllib.error.HTTPError as he:
            err_body = ""
            try:
                err_body = he.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            bal = detect_do_balance_or_quota_error(he.code, err_body, dict(he.headers or {}))
            return {
                "ok": False,
                "text": "",
                "error": bal["alert_message"] if bal["is_balance_issue"] else f"HTTP {he.code}",
                "balance_alert": bal if bal["is_balance_issue"] else None,
            }
        except Exception as exc:
            return {"ok": False, "text": "", "error": self._vault.redact_secrets(str(exc)), "balance_alert": None}


def detect_do_balance_or_quota_error(
    status_code: int,
    body: str = "",
    headers: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    Detects DigitalOcean Serverless Inference prepaid balance exhaustion (HTTP 402)
    or quota/rate-limit exhaustion (HTTP 429 / quota headers) and returns a clear Admin alert.
    """
    low_body = (body or "").lower()
    hdrs = {str(k).lower(): str(v) for k, v in (headers or {}).items()}
    retry_raw = hdrs.get("retry-after", "").strip()
    retry_after = int(retry_raw) if retry_raw.isdigit() else None

    if status_code == 402 or any(tok in low_body for tok in ("insufficient_quota", "payment required", "out of credits", "balance exhausted", "billing limit")):
        return {
            "is_balance_issue": True,
            "status": "balance_exhausted",
            "alert_message": (
                "DigitalOcean Serverless Inference prepaid balance or quota is exhausted (HTTP 402/Quota). "
                "Top up your DigitalOcean billing balance or fail over to Local Ollama."
            ),
            "retry_after_s": retry_after,
        }
    if status_code == 429 or hdrs.get("x-ratelimit-remaining") == "0":
        return {
            "is_balance_issue": True,
            "status": "rate_limited",
            "alert_message": (
                "DigitalOcean Serverless Inference rate/quota limit reached (HTTP 429). "
                + (f"Retry after {retry_after}s or fail over to Local Ollama." if retry_after else "Failing over to next provider.")
            ),
            "retry_after_s": retry_after,
        }
    return {"is_balance_issue": False, "status": "ok", "alert_message": "", "retry_after_s": None}


_DEFAULT_RUNTIME_SECRETS: Optional[RuntimeSecretsService] = None
_SINGLETON_LOCK = threading.Lock()


def get_runtime_secrets_service() -> RuntimeSecretsService:
    global _DEFAULT_RUNTIME_SECRETS
    with _SINGLETON_LOCK:
        if _DEFAULT_RUNTIME_SECRETS is None:
            _DEFAULT_RUNTIME_SECRETS = RuntimeSecretsService()
        return _DEFAULT_RUNTIME_SECRETS
