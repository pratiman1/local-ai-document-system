"""
services/keychain_manager.py
----------------------------
Mode-aware credential manager separating Desktop and Server API key handling.

Desktop mode (APP_EXECUTION_MODE=desktop, default):
- Uses OS keychain via 'keyring' (macOS Keychain / Windows Credential Locker / Linux Secret Service).
- Falls back to transient in-memory desktop session storage if 'keyring' is unavailable.
- Preserves existing desktop SettingsDialog behavior.

Server mode (APP_EXECUTION_MODE=server):
- Strictly forbids storing credentials in process-global dictionaries or OS keychains.
- Resolves administrator-managed credentials from environment variables.
- Supports strictly request-scoped credentials via `request_credentials_scope()` (ContextVar)
  or explicit `request_credentials` argument so two customer requests can never cross over.
- Never returns raw credentials to frontends and never logs keys or Authorization headers.
"""

import os
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Optional, Dict, Any, Tuple

from config.settings import is_server_mode

try:
    import keyring
    _KEYRING_AVAILABLE = True
except ImportError:
    keyring = None
    _KEYRING_AVAILABLE = False

_SERVICE_NAME = "LocalAI_DocSystem"

# Desktop-only transient storage (NEVER read or written in server mode)
_SESSION_KEYS: Dict[str, str] = {}
_SESSION_CONFIGS: Dict[str, Dict[str, Any]] = {}

# Strictly request-isolated credential storage for server mode (per-thread / per-async-task)
_REQUEST_CREDENTIALS: ContextVar[Optional[Dict[str, str]]] = ContextVar(
    "local_ai_request_credentials", default=None
)

# Administrator-managed environment variable mapping for server mode
PROVIDER_ENV_VARS: Dict[str, Tuple[str, ...]] = {
    "anthropic": ("ANTHROPIC_API_KEY",),
    "claude": ("ANTHROPIC_API_KEY",),
    "openai": ("OPENAI_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "google": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "deepseek": ("DEEPSEEK_API_KEY",),
    "openai_compatible": ("OPENAI_COMPATIBLE_API_KEY",),
    "generic": ("OPENAI_COMPATIBLE_API_KEY",),
}

_CANONICAL_PROVIDER_ALIASES: Dict[str, str] = {
    "claude": "anthropic",
    "google": "gemini",
    "generic": "openai_compatible",
    "custom": "openai_compatible",
    "local": "local_server",
}


def _normalize_provider(provider: str) -> str:
    key = (provider or "").lower().strip()
    return _CANONICAL_PROVIDER_ALIASES.get(key, key)


def _get_env_api_key(provider: str) -> Optional[str]:
    """Reads administrator-managed API key from environment variables (server mode)."""
    raw_key = (provider or "").lower().strip()
    canonical = _normalize_provider(raw_key)
    env_vars = PROVIDER_ENV_VARS.get(raw_key) or PROVIDER_ENV_VARS.get(canonical) or ()
    for var_name in env_vars:
        val = (os.environ.get(var_name) or "").strip()
        if val:
            return val
    return None


@contextmanager
def request_credentials_scope(credentials: Optional[Dict[str, str]] = None):
    """
    Context manager establishing strictly request-scoped credentials for server mode.
    Isolated per thread and per asyncio task via ContextVar, and guaranteed to be
    cleared on context exit (even on exception).
    """
    scoped: Dict[str, str] = {}
    if credentials:
        for prov, secret in credentials.items():
            if isinstance(prov, str) and isinstance(secret, str):
                clean_secret = secret.strip()
                if clean_secret:
                    scoped[_normalize_provider(prov)] = clean_secret

    token = _REQUEST_CREDENTIALS.set(scoped)
    try:
        yield
    finally:
        _REQUEST_CREDENTIALS.reset(token)


def is_keyring_available() -> bool:
    """Returns True if the OS keychain provider is available (desktop mode only)."""
    if is_server_mode():
        return False
    return _KEYRING_AVAILABLE


def store_provider_config(provider: str, config: Dict[str, Any]):
    """
    Stores non-secret provider configuration (such as base URL or model name).
    Desktop mode: stored in desktop session memory.
    Server mode: rejected to prevent cross-request mutation of shared process state.
    """
    if is_server_mode():
        raise PermissionError(
            "Global provider configuration mutation is disabled in server mode. "
            "Configure server providers via environment variables or request parameters."
        )
    key_name = (provider or "").lower().strip()
    if key_name not in _SESSION_CONFIGS:
        _SESSION_CONFIGS[key_name] = {}
    # Never allow secret fields inside non-secret config
    safe_cfg = {
        k: v for k, v in (config or {}).items()
        if str(k).lower() not in ("api_key", "authorization", "token", "secret")
    }
    _SESSION_CONFIGS[key_name].update(safe_cfg)


def get_provider_config(provider: str) -> Dict[str, Any]:
    """
    Retrieves non-secret provider configuration.
    Never returns API keys or authorization headers.
    """
    key_name = (provider or "").lower().strip()
    if is_server_mode():
        # In server mode, never read mutable desktop session config
        return {}
    return dict(_SESSION_CONFIGS.get(key_name, {}))


def store_api_key(provider: str, api_key: str) -> bool:
    """
    Desktop mode: Stores an API key in OS keychain (or transient desktop session memory).
    Server mode: Strictly forbidden to prevent storing customer keys in process-global state.
    """
    if is_server_mode():
        raise PermissionError(
            "Global API key storage is disabled in server mode. "
            "Use administrator environment variables or request_credentials_scope()."
        )

    key_name = (provider or "").lower().strip()
    clean_key = (api_key or "").strip()
    if _KEYRING_AVAILABLE and keyring:
        try:
            keyring.set_password(_SERVICE_NAME, key_name, clean_key)
            return True
        except Exception:
            pass

    _SESSION_KEYS[key_name] = clean_key
    return False


def get_api_key(
    provider: str,
    request_credentials: Optional[Dict[str, str]] = None,
) -> Optional[str]:
    """
    Retrieves the API key for a provider with strict desktop/server separation.

    Desktop mode:
    - Reads OS keychain, falling back to transient desktop session memory.

    Server mode:
    - NEVER reads OS keychain or process-global _SESSION_KEYS.
    - Checks explicit `request_credentials` argument first, then active
      `request_credentials_scope()` ContextVar, then administrator environment variables.
    """
    raw_name = (provider or "").lower().strip()
    canonical = _normalize_provider(raw_name)

    if is_server_mode():
        # 1. Explicit per-request credentials mapping
        if request_credentials:
            for k, v in request_credentials.items():
                if isinstance(k, str) and isinstance(v, str) and _normalize_provider(k) == canonical:
                    clean_v = v.strip()
                    if clean_v:
                        return clean_v

        # 2. Active request-scoped ContextVar (isolated per request/thread/coroutine)
        scoped = _REQUEST_CREDENTIALS.get()
        if scoped:
            scoped_val = scoped.get(canonical) or scoped.get(raw_name)
            if scoped_val:
                return scoped_val

        # 3. Administrator-managed environment credentials
        return _get_env_api_key(canonical)

    # Desktop mode (unchanged behavior)
    if _KEYRING_AVAILABLE and keyring:
        try:
            val = keyring.get_password(_SERVICE_NAME, raw_name)
            if val:
                return val
        except Exception:
            pass

    return _SESSION_KEYS.get(raw_name)


def delete_api_key(provider: str):
    """
    Desktop mode: Deletes the API key from OS keychain and desktop session memory.
    Server mode: Safe no-op (never mutates administrator environment or global caches).
    """
    if is_server_mode():
        return

    key_name = (provider or "").lower().strip()
    if _KEYRING_AVAILABLE and keyring:
        try:
            keyring.delete_password(_SERVICE_NAME, key_name)
        except Exception:
            pass
    if key_name in _SESSION_KEYS:
        del _SESSION_KEYS[key_name]


def is_provider_configured(
    provider: str,
    is_local: bool = False,
    request_credentials: Optional[Dict[str, str]] = None,
) -> bool:
    """Checks if a provider has credentials configured without returning the secret."""
    if is_server_mode():
        if is_local:
            return False
        key = get_api_key(provider, request_credentials=request_credentials)
        return bool(key and key.strip())

    if is_local:
        return True
    key = get_api_key(provider)
    return bool(key and key.strip())


def get_key_storage_type(
    provider: str,
    is_local: bool = False,
    request_credentials: Optional[Dict[str, str]] = None,
) -> str:
    """
    Returns storage status metadata without exposing credentials:
    - Desktop: 'local_no_key', 'keychain', 'memory', 'none'
    - Server: 'disabled' (if local), 'request', 'env', 'none'
    """
    if is_server_mode():
        if is_local:
            return "disabled"
        raw_name = (provider or "").lower().strip()
        canonical = _normalize_provider(raw_name)
        if request_credentials:
            for k, v in request_credentials.items():
                if isinstance(k, str) and isinstance(v, str) and _normalize_provider(k) == canonical and v.strip():
                    return "request"
        scoped = _REQUEST_CREDENTIALS.get()
        if scoped and (scoped.get(canonical) or scoped.get(raw_name)):
            return "request"
        if _get_env_api_key(canonical):
            return "env"
        return "none"

    if is_local:
        return "local_no_key"
    key = get_api_key(provider)
    if not key:
        return "none"
    if _KEYRING_AVAILABLE and keyring:
        return "keychain"
    return "memory"


def get_safe_provider_status(
    provider: str,
    is_local: bool = False,
    request_credentials: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    Frontend-safe provider status summary.
    Guaranteed to NEVER return raw API keys, key fragments, or authorization headers.
    """
    storage = get_key_storage_type(
        provider, is_local=is_local, request_credentials=request_credentials
    )
    configured = is_provider_configured(
        provider, is_local=is_local, request_credentials=request_credentials
    )
    return {
        "provider": _normalize_provider(provider),
        "configured": configured,
        "storage_type": storage,
    }


def mask_key(api_key: Optional[str]) -> str:
    """
    Returns a masked representation of an API key for local desktop UI display.
    In server mode, never reveals even trailing characters.
    """
    if not api_key:
        return ""
    if is_server_mode():
        return "••••••••"
    clean = api_key.strip()
    if len(clean) <= 6:
        return "••••••••"
    return "••••••••" + clean[-4:]
