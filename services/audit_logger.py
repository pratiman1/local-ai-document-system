"""
services/audit_logger.py
------------------------
Metadata-only audit logging for AI enhancement and document-processing events with
recursive sanitization, atomic locked appends, strict read verification, and
append-only server-mode enforcement.

Strict Privacy & Isolation Guarantees:
- NEVER records or logs document text, snippet contents, prompts, API keys,
  Authorization headers, or secrets — including inside deeply nested dicts/lists.
- Desktop mode (no TenantJobContext): preserves local `exports/ai_request_audit.json`
  for user inspection and clearing in the desktop UI.
- Server mode (APP_EXECUTION_MODE=server) or explicit TenantJobContext:
  - Removes all shared global customer audit log access.
  - Isolates audit records strictly per `(tenant_id, job_id)` under
    `storage/tenants/<tenant_id>/jobs/<job_id>/audit/audit_log.json`.
  - Enforces per-path locking + atomic temp-file `os.replace()` across the full
    read-modify-write cycle so concurrent appends never lose records.
  - Propagates write failures in server mode (never silently swallowed).
  - Strictly rejects records missing `tenant_id` or `job_id`, or mismatched against
    the active context, on read.
  - Disables customer-facing `clear_ai_audit_log()` in server mode (append-only).
  - Uses an `AuditSink` storage abstraction ready for encrypted DB or object-storage
    persistence in a future phase without introducing a database now.
"""

import json
import math
import re
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any, Union, Optional

from config.settings import is_server_mode
from services.tenant_context import (
    TenantJobContext,
    TenantIsolationError,
    CrossTenantAccessError,
    resolve_tenant_context,
)
from services.storage_manager import (
    StorageManager,
    atomic_write_json,
    get_storage_manager,
    path_lock,
    resolve_within,
)

# Desktop-only legacy audit file (NEVER read or written in server mode)
AUDIT_LOG_FILE = Path(__file__).resolve().parent.parent / "exports" / "ai_request_audit.json"

# Keys that must NEVER appear in audit metadata at ANY nesting level
_FORBIDDEN_METADATA_KEYS = frozenset({
    "text",
    "prompt",
    "prompts",
    "content",
    "contents",
    "source_text",
    "translated_text",
    "original_text",
    "enhanced_text",
    "snippet",
    "snippets",
    "document",
    "body",
    "payload",
    "api_key",
    "apikey",
    "authorization",
    "auth",
    "bearer",
    "token",
    "access_token",
    "refresh_token",
    "secret",
    "password",
    "passwd",
    "credential",
    "credentials",
    "headers",
    "header",
    "cookie",
    "cookies",
    "raw",
})

_FORBIDDEN_KEY_SUBSTRINGS = (
    "secret",
    "token",
    "key",
    "password",
    "passwd",
    "auth",
    "bearer",
    "prompt",
    "content",
    "text",
    "snippet",
    "document",
    "payload",
    "body",
    "cookie",
    "header",
    "credential",
)

_SECRET_PATTERNS = (
    re.compile(r"Bearer\s+[^\s,;\"']+", re.IGNORECASE),
    re.compile(r"Basic\s+[A-Za-z0-9+/=]{6,}", re.IGNORECASE),
    re.compile(r"Authorization\s*[:=]\s*[^\s,;\"']+", re.IGNORECASE),
    re.compile(r"(?:x-api-key|x-goog-api-key|api[_-]?key)\s*[:=]\s*[^\s,;\"']+", re.IGNORECASE),
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\bAIzaSy[A-Za-z0-9_-]{20,}\b"),
)

_MAX_NESTING_DEPTH = 6
_MAX_COLLECTION_ITEMS = 50


class AuditIntegrityError(TenantIsolationError):
    """Raised when server-mode audit storage is malformed or fails integrity checks."""
    pass


def _is_forbidden_key(key_name: str) -> bool:
    key_l = str(key_name).lower().strip()
    if not key_l or key_l in _FORBIDDEN_METADATA_KEYS:
        return True
    return any(bad in key_l for bad in _FORBIDDEN_KEY_SUBSTRINGS)


def _scrub_safe_string(value: Any, max_len: int = 128) -> str:
    """Converts a metadata value to a bounded string with any secret-like tokens redacted."""
    s = str(value or "").replace("\r", " ").replace("\n", " ").strip()
    for pat in _SECRET_PATTERNS:
        s = pat.sub("[REDACTED]", s)
    if len(s) > max_len:
        s = s[:max_len]
    return s


def _parse_safe_non_negative_int(value: Any) -> int:
    """
    Safely parses numeric metadata (such as char_count) into a non-negative integer.
    Rejects booleans, NaN/inf, negative values, and non-numeric strings cleanly
    without raising unhandled ValueError/TypeError.
    """
    if value is None or isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(0, value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return 0
        return max(0, int(value))
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            return 0
        try:
            as_float = float(cleaned)
            if not math.isfinite(as_float):
                return 0
            return max(0, int(as_float))
        except (ValueError, OverflowError):
            return 0
    return 0


def _sanitize_metadata_value(value: Any, depth: int = 0) -> Any:
    """
    Recursively sanitizes metadata values across arbitrary nested dicts and lists.
    Strips forbidden keys at every level and scrubs secret tokens from all strings.
    """
    if depth > _MAX_NESTING_DEPTH:
        return "[TRUNCATED]"

    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else 0.0
    if isinstance(value, str):
        return _scrub_safe_string(value, max_len=128)
    if isinstance(value, dict):
        clean_dict: Dict[str, Any] = {}
        count = 0
        for k, v in value.items():
            if count >= _MAX_COLLECTION_ITEMS:
                break
            key_l = str(k).lower().strip()
            if _is_forbidden_key(key_l):
                continue
            clean_dict[key_l] = _sanitize_metadata_value(v, depth=depth + 1)
            count += 1
        return clean_dict
    if isinstance(value, (list, tuple, set)):
        items = list(value)[:_MAX_COLLECTION_ITEMS]
        return [_sanitize_metadata_value(item, depth=depth + 1) for item in items]

    return _scrub_safe_string(value, max_len=128)


def _sanitize_extra_metadata(extra: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Recursively filters extra metadata, stripping forbidden keys and secrets at every level."""
    if not isinstance(extra, dict):
        return {}
    sanitized = _sanitize_metadata_value(extra, depth=0)
    return sanitized if isinstance(sanitized, dict) else {}


class AuditSink(ABC):
    """
    Persistence abstraction for tenant/job-isolated audit logs.
    Future SaaS phases can plug in an encrypted DB or object-storage sink
    implementing this interface without modifying callers.
    """

    @abstractmethod
    def append(self, entry: Dict[str, Any], context: Optional[TenantJobContext]) -> None:
        pass

    @abstractmethod
    def read(self, context: Optional[TenantJobContext]) -> List[Dict[str, Any]]:
        pass

    @abstractmethod
    def clear(self, context: Optional[TenantJobContext]) -> None:
        pass


class JsonFileAuditSink(AuditSink):
    """
    Filesystem JSON sink isolated per tenant/job in server mode and local exports/
    in desktop mode. Uses per-path locking + atomic `os.replace()` for safe concurrent
    read-modify-write appends.
    """

    def __init__(self, storage_manager: Optional[StorageManager] = None):
        self.storage_manager = storage_manager

    def resolve_path(self, context: Optional[TenantJobContext], *, create: bool = False) -> Path:
        if context is None:
            if create:
                AUDIT_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
            return AUDIT_LOG_FILE

        sm = self.storage_manager or get_storage_manager()
        audit_dir = sm.get_audit_dir(context, create=create)
        return resolve_within(audit_dir, "audit_log.json")

    @staticmethod
    def _validate_records(data: Any, context: Optional[TenantJobContext]) -> List[Dict[str, Any]]:
        strict = context is not None or is_server_mode()
        if not isinstance(data, list):
            if strict:
                raise AuditIntegrityError("Malformed audit log format detected.")
            return []

        if context is not None:
            for rec in data:
                if not isinstance(rec, dict):
                    raise AuditIntegrityError("Malformed audit record entry detected.")
                rec_tenant = rec.get("tenant_id")
                if not rec_tenant or rec_tenant != context.tenant_id:
                    raise CrossTenantAccessError(
                        "Cross-tenant or missing tenant_id audit record detected in tenant audit store."
                    )
                rec_job = rec.get("job_id")
                if not rec_job or (context.job_id and rec_job != context.job_id):
                    raise CrossTenantAccessError(
                        "Cross-job or missing job_id audit record detected in job audit store."
                    )
        return data

    def _read_unlocked(self, path: Path, context: Optional[TenantJobContext]) -> List[Dict[str, Any]]:
        if not path.is_file():
            return []
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError:
            # Never include raw file contents in error messages
            if context is not None or is_server_mode():
                raise AuditIntegrityError("Malformed audit log JSON detected.") from None
            return []
        except OSError:
            if context is not None or is_server_mode():
                raise
            return []
        return self._validate_records(data, context)

    def append(self, entry: Dict[str, Any], context: Optional[TenantJobContext]) -> None:
        path = self.resolve_path(context, create=True)
        strict = context is not None or is_server_mode()
        try:
            with path_lock(path):
                records = self._read_unlocked(path, context)
                records.append(entry)
                atomic_write_json(path, records, indent=2)
        except Exception:
            if strict:
                raise
            # Preserve non-fatal desktop fallback if local disk write fails

    def read(self, context: Optional[TenantJobContext]) -> List[Dict[str, Any]]:
        path = self.resolve_path(context, create=False)
        if not path.is_file():
            return []
        with path_lock(path):
            return self._read_unlocked(path, context)

    def clear(self, context: Optional[TenantJobContext]) -> None:
        if is_server_mode():
            raise TenantIsolationError(
                "Clearing server audit logs is disabled: server audit records are append-only."
            )
        path = self.resolve_path(context, create=False)
        try:
            if path.is_file():
                with path_lock(path):
                    atomic_write_json(path, [], indent=2)
        except Exception:
            pass


def _resolve_sink(
    storage_manager: Optional[StorageManager] = None,
    sink: Optional[AuditSink] = None,
) -> AuditSink:
    return sink if sink is not None else JsonFileAuditSink(storage_manager=storage_manager)


def log_audit_event(
    event_type: str,
    status: str = "success",
    metadata: Optional[Dict[str, Any]] = None,
    *,
    context: Optional[TenantJobContext] = None,
    storage_manager: Optional[StorageManager] = None,
    sink: Optional[AuditSink] = None,
) -> Dict[str, Any]:
    """
    Appends a safe metadata-only audit event scoped to the verified tenant and job.
    In server mode, requires a verified TenantJobContext with job_id.
    """
    ctx = resolve_tenant_context(
        context,
        require_in_server_mode=True,
        require_job=True,
    )
    entry: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event_type": _scrub_safe_string(event_type, max_len=64) or "event",
        "status": _scrub_safe_string(status, max_len=32) or "success",
    }
    if ctx is not None:
        entry["tenant_id"] = ctx.tenant_id
        if ctx.user_id:
            entry["user_id"] = ctx.user_id
        entry["job_id"] = ctx.job_id

    safe_extra = _sanitize_extra_metadata(metadata)
    if safe_extra:
        entry["metadata"] = safe_extra

    _resolve_sink(storage_manager=storage_manager, sink=sink).append(entry, ctx)
    return entry


def log_ai_request(
    provider: str,
    model: str,
    char_count: Any,
    page_number: Union[int, str] = 1,
    is_local: bool = False,
    page_num: Optional[Union[int, str]] = None,
    *,
    event_type: str = "ai_request",
    status: str = "success",
    context: Optional[TenantJobContext] = None,
    storage_manager: Optional[StorageManager] = None,
    sink: Optional[AuditSink] = None,
) -> Dict[str, Any]:
    """
    Appends a metadata-only AI request entry to the isolated audit log.
    Guaranteed to contain ZERO document text, ZERO prompts, and ZERO keys.
    Safely handles invalid/non-numeric `char_count` without unhandled ValueError.
    In server mode, requires a verified TenantJobContext with job_id.
    """
    ctx = resolve_tenant_context(
        context,
        require_in_server_mode=True,
        require_job=True,
    )
    resolved_page = page_num if page_num is not None else page_number
    safe_chars = _parse_safe_non_negative_int(char_count)
    entry: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event_type": _scrub_safe_string(event_type, max_len=64) or "ai_request",
        "status": _scrub_safe_string(status, max_len=32) or "success",
        "provider": _scrub_safe_string(provider, max_len=64),
        "model": _scrub_safe_string(model, max_len=128),
        "character_count": safe_chars,
        "approx_tokens": max(1, safe_chars // 4) if safe_chars > 0 else 0,
        "page_number": _scrub_safe_string(resolved_page, max_len=32),
        "is_local": bool(is_local),
    }
    if ctx is not None:
        entry["tenant_id"] = ctx.tenant_id
        if ctx.user_id:
            entry["user_id"] = ctx.user_id
        entry["job_id"] = ctx.job_id

    _resolve_sink(storage_manager=storage_manager, sink=sink).append(entry, ctx)
    return entry


def get_ai_audit_log(
    *,
    context: Optional[TenantJobContext] = None,
    storage_manager: Optional[StorageManager] = None,
    sink: Optional[AuditSink] = None,
) -> List[Dict[str, Any]]:
    """
    Retrieves metadata-only audit entries.
    In server mode, strictly requires a verified TenantJobContext with job_id and
    returns ONLY verified records belonging to that tenant and job.
    """
    ctx = resolve_tenant_context(
        context,
        require_in_server_mode=True,
        require_job=True,
    )
    return _resolve_sink(storage_manager=storage_manager, sink=sink).read(ctx)


def clear_ai_audit_log(
    *,
    context: Optional[TenantJobContext] = None,
    storage_manager: Optional[StorageManager] = None,
    sink: Optional[AuditSink] = None,
) -> None:
    """
    Clears the audit log in desktop mode.
    Disabled in server mode (raises TenantIsolationError / PermissionError) because
    server-mode audit trails are append-only and cannot be erased by customers.
    """
    if is_server_mode():
        raise TenantIsolationError(
            "Clearing server audit logs is disabled: server audit records are append-only."
        )
    ctx = resolve_tenant_context(
        context,
        require_in_server_mode=False,
        require_job=bool(context is not None),
    )
    _resolve_sink(storage_manager=storage_manager, sink=sink).clear(ctx)
