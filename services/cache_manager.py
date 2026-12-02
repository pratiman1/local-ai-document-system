"""
services/cache_manager.py
-------------------------
Tenant-aware, content-hash (SHA-256) isolated cache and checkpoint manager with
atomic writes, per-path locking, and strict metadata/integrity validation.

Desktop mode (APP_EXECUTION_MODE=desktop, no TenantJobContext):
- Preserves existing `exports/checkpoints/<sha256>/` isolation per input PDF SHA-256.

Server mode (APP_EXECUTION_MODE=server) or explicit TenantJobContext:
- Strictly requires a verified TenantJobContext (rejects missing/unverified context).
- Validates `scope` strictly (`"auto"`, `"job"`, `"tenant"` only; raises `ValueError` otherwise).
- Namespaces caches strictly under the owning tenant (and job when job-scoped):
    - Job-scoped checkpoints: `storage/tenants/<tenant_id>/jobs/<job_id>/checkpoints/<sha256>/`
    - Tenant-scoped cache:    `storage/tenants/<tenant_id>/cache/<sha256>/`
- Uses per-path locking (`path_lock`) and atomic temp-file + `os.replace()` writes
  so concurrent writes cannot corrupt JSON.
- Verifies ownership (`tenant_id`, and `job_id` for job-scoped entries) AND `sha256`
  metadata on BOTH `load_document_checkpoint()` and `load_document_units()`, rejecting
  missing or mismatched SHA-256 metadata.
"""

import hashlib
import json
import re
from pathlib import Path
from typing import Dict, Any, Optional, Union

from config.settings import is_server_mode
from services.tenant_context import (
    TenantJobContext,
    CrossTenantAccessError,
    TenantIsolationError,
    resolve_tenant_context,
)
from services.storage_manager import (
    StorageManager,
    atomic_write_json,
    get_storage_manager,
    path_lock,
    resolve_within,
    sanitize_stem,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPORTS_DIR = PROJECT_ROOT / "exports"
CHECKPOINTS_BASE_DIR = EXPORTS_DIR / "checkpoints"

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_LANG_RE = re.compile(r"^[a-z0-9_-]{2,16}$")
VALID_CACHE_SCOPES = frozenset({"auto", "job", "tenant"})


class CacheIntegrityError(TenantIsolationError):
    """Raised when cached checkpoint or unit metadata fails SHA-256 or structure validation."""
    pass


def _validate_scope(scope: str) -> str:
    if not isinstance(scope, str) or scope not in VALID_CACHE_SCOPES:
        raise ValueError(
            f"Invalid cache scope '{scope}'. Allowed values are: 'auto', 'job', 'tenant'."
        )
    return scope


def _sanitize_lang(target_lang: str) -> str:
    clean = (target_lang or "hin").lower().strip()
    if not _SAFE_LANG_RE.fullmatch(clean):
        raise TenantIsolationError(f"Invalid target language identifier: '{target_lang}'.")
    return clean


def _is_job_scoped(scope: str, ctx: Optional[TenantJobContext]) -> bool:
    return scope == "job" or (scope == "auto" and ctx is not None and bool(ctx.job_id))


def compute_file_sha256(file_path: Union[str, Path]) -> str:
    """Computes SHA-256 hash of the given file."""
    p = Path(file_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"File not found: {p}")
    hasher = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def get_document_cache_dir(
    file_path: Union[str, Path],
    *,
    context: Optional[TenantJobContext] = None,
    storage_manager: Optional[StorageManager] = None,
    scope: str = "auto",
) -> Path:
    """
    Returns the isolated cache/checkpoint directory for a specific PDF.
    - Validates `scope` strictly in {'auto', 'job', 'tenant'}.
    - Desktop mode (no context): `exports/checkpoints/<sha256>`
    - Server mode / explicit context:
        - If scope == 'job' or (scope == 'auto' and ctx.job_id):
          `storage/tenants/<tenant_id>/jobs/<job_id>/checkpoints/<sha256>`
        - If scope == 'tenant' or (scope == 'auto' and not ctx.job_id):
          `storage/tenants/<tenant_id>/cache/<sha256>`
    """
    validated_scope = _validate_scope(scope)
    file_hash = compute_file_sha256(file_path)
    if not _SHA256_RE.fullmatch(file_hash):
        raise TenantIsolationError("Invalid SHA-256 content hash.")

    require_job = (validated_scope == "job")
    ctx = resolve_tenant_context(
        context,
        require_in_server_mode=True,
        require_job=require_job,
    )

    if ctx is None:
        d = resolve_within(CHECKPOINTS_BASE_DIR, file_hash)
        d.mkdir(parents=True, exist_ok=True)
        return d

    sm = storage_manager or get_storage_manager()
    if _is_job_scoped(validated_scope, ctx):
        base = sm.get_checkpoints_dir(ctx, create=True)
    else:
        base = sm.get_tenant_cache_dir(ctx, create=True)

    d = resolve_within(base, file_hash)
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_document_checkpoint_path(
    file_path: Union[str, Path],
    target_lang: str = "hin",
    *,
    context: Optional[TenantJobContext] = None,
    storage_manager: Optional[StorageManager] = None,
    scope: str = "auto",
) -> Path:
    """Returns the isolated checkpoint JSON path for the specific PDF, language, and tenant/job."""
    validated_scope = _validate_scope(scope)
    clean_lang = _sanitize_lang(target_lang)
    cache_dir = get_document_cache_dir(
        file_path,
        context=context,
        storage_manager=storage_manager,
        scope=validated_scope,
    )
    return resolve_within(cache_dir, f"{clean_lang}_checkpoint.json")


def _validate_loaded_cache_metadata(
    data: Any,
    *,
    expected_sha: str,
    ctx: Optional[TenantJobContext],
    scope: str,
    expected_lang: Optional[str],
    artifact_label: str,
) -> Optional[Dict[str, Any]]:
    """
    Validates structure, SHA-256 integrity, language consistency, and tenant/job ownership
    before returning any cached checkpoint or translation units payload.

    - Missing or mismatched SHA-256 is rejected (raises `CacheIntegrityError` when a
      tenant context or server mode is active; returns `None` in desktop mode).
    - Cross-tenant or cross-job ownership mismatches raise `CrossTenantAccessError`.
    - Legitimate same-tenant cross-job reuse is preserved when `scope == "tenant"`.
    """
    strict = ctx is not None or is_server_mode()

    if not isinstance(data, dict):
        if strict:
            raise CacheIntegrityError(f"Malformed {artifact_label} payload: expected JSON object.")
        return None

    meta = data.get("_metadata")
    if not isinstance(meta, dict):
        if strict:
            raise CacheIntegrityError(f"Missing _metadata block in {artifact_label}.")
        return None

    # 1. Ownership checks first (tenant_id always; job_id when job-scoped)
    if ctx is not None:
        cached_tenant = meta.get("tenant_id")
        if not cached_tenant or cached_tenant != ctx.tenant_id:
            raise CrossTenantAccessError(
                f"Cross-tenant cache access denied: {artifact_label} tenant metadata mismatch."
            )
        if _is_job_scoped(scope, ctx):
            cached_job = meta.get("job_id")
            if not cached_job or cached_job != ctx.job_id:
                raise CrossTenantAccessError(
                    f"Cross-job cache access denied: {artifact_label} job metadata mismatch."
                )

    # 2. Strict SHA-256 integrity check (reject missing or mismatched SHA-256)
    cached_sha = meta.get("sha256")
    if not isinstance(cached_sha, str) or not _SHA256_RE.fullmatch(cached_sha) or cached_sha != expected_sha:
        if strict:
            raise CacheIntegrityError(
                f"SHA-256 integrity validation failed for {artifact_label}: missing or mismatched hash."
            )
        return None

    # 3. Optional target_lang consistency check
    if expected_lang is not None:
        cached_lang = meta.get("target_lang")
        if cached_lang is not None and cached_lang != expected_lang:
            if strict:
                raise CacheIntegrityError(
                    f"Target language mismatch in {artifact_label} metadata."
                )
            return None

    return data


def save_document_checkpoint(
    file_path: Union[str, Path],
    checkpoint_data: Dict[str, Any],
    target_lang: str = "hin",
    *,
    context: Optional[TenantJobContext] = None,
    storage_manager: Optional[StorageManager] = None,
    scope: str = "auto",
) -> Path:
    """
    Atomically saves checkpoint data strictly to this document's isolated directory
    under a per-path lock. In server mode / tenant context, embeds tenant_id and
    job_id ownership metadata and omits absolute host filesystem paths.
    """
    validated_scope = _validate_scope(scope)
    clean_lang = _sanitize_lang(target_lang)
    ctx = resolve_tenant_context(
        context,
        require_in_server_mode=True,
        require_job=(validated_scope == "job"),
    )
    ckpt_path = get_document_checkpoint_path(
        file_path,
        clean_lang,
        context=ctx,
        storage_manager=storage_manager,
        scope=validated_scope,
    )
    pdf_sha = compute_file_sha256(file_path)
    data_to_save = dict(checkpoint_data)

    meta: Dict[str, Any] = {
        "source_file": sanitize_stem(Path(file_path).stem) + Path(file_path).suffix.lower(),
        "sha256": pdf_sha,
        "target_lang": clean_lang,
        "scope": "job" if _is_job_scoped(validated_scope, ctx) else ("tenant" if ctx is not None else "desktop"),
    }
    if ctx is not None:
        meta["tenant_id"] = ctx.tenant_id
        if ctx.user_id:
            meta["user_id"] = ctx.user_id
        if _is_job_scoped(validated_scope, ctx) and ctx.job_id:
            meta["job_id"] = ctx.job_id
        elif ctx.job_id:
            meta["created_by_job_id"] = ctx.job_id
    elif not is_server_mode():
        meta["source_path"] = str(Path(file_path).resolve())

    data_to_save["_metadata"] = meta
    with path_lock(ckpt_path):
        atomic_write_json(ckpt_path, data_to_save, indent=2, default=str)
    return ckpt_path


def load_document_checkpoint(
    file_path: Union[str, Path],
    target_lang: str = "hin",
    *,
    context: Optional[TenantJobContext] = None,
    storage_manager: Optional[StorageManager] = None,
    scope: str = "auto",
) -> Optional[Dict[str, Any]]:
    """
    Loads checkpoint data ONLY for this specific file's SHA-256 and owning tenant/job.
    Raises CrossTenantAccessError if cached tenant/job metadata mismatches, and
    CacheIntegrityError if SHA-256 metadata is missing or tampered in server mode.
    NEVER falls back to another file's or another tenant's data.
    """
    validated_scope = _validate_scope(scope)
    clean_lang = _sanitize_lang(target_lang)
    ctx = resolve_tenant_context(
        context,
        require_in_server_mode=True,
        require_job=(validated_scope == "job"),
    )
    ckpt_path = get_document_checkpoint_path(
        file_path,
        clean_lang,
        context=ctx,
        storage_manager=storage_manager,
        scope=validated_scope,
    )
    if not ckpt_path.is_file():
        return None

    with path_lock(ckpt_path):
        if not ckpt_path.is_file():
            return None
        try:
            with open(ckpt_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:
            if ctx is not None or is_server_mode():
                raise CacheIntegrityError("Malformed checkpoint JSON detected.") from exc
            return None

    expected_sha = compute_file_sha256(file_path)
    return _validate_loaded_cache_metadata(
        data,
        expected_sha=expected_sha,
        ctx=ctx,
        scope=validated_scope,
        expected_lang=clean_lang,
        artifact_label="checkpoint",
    )


def get_document_units_path(
    file_path: Union[str, Path],
    *,
    target_lang: Optional[str] = None,
    context: Optional[TenantJobContext] = None,
    storage_manager: Optional[StorageManager] = None,
    scope: str = "auto",
) -> Path:
    """Returns the path to the units JSON file in the document's isolated checkpoint folder."""
    validated_scope = _validate_scope(scope)
    cache_dir = get_document_cache_dir(
        file_path,
        context=context,
        storage_manager=storage_manager,
        scope=validated_scope,
    )
    filename = f"{_sanitize_lang(target_lang)}_units.json" if target_lang else "units.json"
    return resolve_within(cache_dir, filename)


def save_document_units(
    file_path: Union[str, Path],
    units_data: Dict[str, Any],
    *,
    target_lang: Optional[str] = None,
    context: Optional[TenantJobContext] = None,
    storage_manager: Optional[StorageManager] = None,
    scope: str = "auto",
) -> Path:
    """
    Atomically saves translation units to the document's isolated checkpoint directory
    under a per-path lock, always embedding SHA-256 (and tenant/job metadata in server mode).
    """
    validated_scope = _validate_scope(scope)
    clean_lang = _sanitize_lang(target_lang) if target_lang else None
    ctx = resolve_tenant_context(
        context,
        require_in_server_mode=True,
        require_job=(validated_scope == "job"),
    )
    path = get_document_units_path(
        file_path,
        target_lang=clean_lang,
        context=ctx,
        storage_manager=storage_manager,
        scope=validated_scope,
    )
    payload = dict(units_data)
    meta = dict(payload.get("_metadata", {})) if isinstance(payload.get("_metadata"), dict) else {}
    meta["sha256"] = compute_file_sha256(file_path)
    meta["scope"] = "job" if _is_job_scoped(validated_scope, ctx) else ("tenant" if ctx is not None else "desktop")
    if clean_lang:
        meta["target_lang"] = clean_lang

    if ctx is not None:
        meta["tenant_id"] = ctx.tenant_id
        if ctx.user_id:
            meta["user_id"] = ctx.user_id
        if _is_job_scoped(validated_scope, ctx) and ctx.job_id:
            meta["job_id"] = ctx.job_id
        else:
            meta.pop("job_id", None)
            if ctx.job_id:
                meta["created_by_job_id"] = ctx.job_id

    payload["_metadata"] = meta

    with path_lock(path):
        atomic_write_json(path, payload, indent=2, default=str)
    return path


def load_document_units(
    file_path: Union[str, Path],
    *,
    target_lang: Optional[str] = None,
    context: Optional[TenantJobContext] = None,
    storage_manager: Optional[StorageManager] = None,
    scope: str = "auto",
) -> Optional[Dict[str, Any]]:
    """
    Loads translation units from the document's isolated checkpoint directory with
    strict ownership AND SHA-256 metadata verification.
    """
    validated_scope = _validate_scope(scope)
    clean_lang = _sanitize_lang(target_lang) if target_lang else None
    ctx = resolve_tenant_context(
        context,
        require_in_server_mode=True,
        require_job=(validated_scope == "job"),
    )
    path = get_document_units_path(
        file_path,
        target_lang=clean_lang,
        context=ctx,
        storage_manager=storage_manager,
        scope=validated_scope,
    )
    if not path.is_file():
        return None

    with path_lock(path):
        if not path.is_file():
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:
            if ctx is not None or is_server_mode():
                raise CacheIntegrityError("Malformed units JSON detected.") from exc
            return None

    expected_sha = compute_file_sha256(file_path)
    return _validate_loaded_cache_metadata(
        data,
        expected_sha=expected_sha,
        ctx=ctx,
        scope=validated_scope,
        expected_lang=clean_lang,
        artifact_label="units",
    )
