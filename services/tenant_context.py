"""
services/tenant_context.py
--------------------------
Multi-tenant identity, ownership verification, and ContextVar-based request/job scoping.

Canonical Identifier Policy (Phase 2C.2):
- All filesystem-backed multi-tenant identities (`tenant_id`, `user_id`, `job_id`,
  and allocated `file_id`) MUST use canonical lowercase ASCII identifiers matching:
      ^[a-z0-9][a-z0-9_-]{0,63}$
- Mixed-case or uppercase identifiers (for example `TenantA`) are REJECTED outright
  rather than silently lowercased. Silently folding case could merge two distinct
  customer identifiers (`TenantA` and `tenanta`) onto the same directory on
  case-insensitive filesystems (macOS APFS/HFS+, Windows NTFS).
- Because canonical lowercase is enforced at validation time, all identity equality
  comparisons and filesystem directory segments use the exact same canonical form.
- Legacy desktop mode (`APP_EXECUTION_MODE=desktop` without a TenantJobContext) is
  unaffected and continues using local `uploads/` and `exports/` directories.

Trust Boundary & Authentication Disclaimer:
- Phase 2C / 2C.2 does NOT implement cryptographic authentication, JWT verification,
  session management, or tenant-membership authorization.
- Direct construction `TenantJobContext(..., verified=True)` and dict unpacking such
  as `TenantJobContext(**untrusted_payload)` with `verified=True` are blocked by an
  internal unforgeable capability sentinel (`_VERIFIED_CAPABILITY`).
- Controlled verified-context creation is routed through `VerifiedContextIssuer`
  (or `TenantJobContext.from_verified_auth(...)` for internal/test callers).
- The future SaaS backend authentication middleware MUST perform cryptographic token
  verification and database tenant-membership checks BEFORE calling an issuer to mint
  a verified `TenantJobContext`.
"""

import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import wraps
from typing import Any, Callable, Dict, Mapping, Optional, TypeVar

from config.settings import is_server_mode

# Canonical lowercase identifier format: 1..64 chars, starts with [a-z0-9], only [a-z0-9_-].
# Rejecting uppercase prevents case-insensitive filesystem collisions (TenantA vs tenanta)
# without silently merging two potentially distinct external customer IDs.
_VALID_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")

# Private module-internal capability sentinel proving a context was minted through
# an authorized internal issuer rather than raw application/request construction.
_VERIFIED_CAPABILITY = object()

T = TypeVar("T")


class TenantIsolationError(PermissionError):
    """Base security exception for tenant/job ownership and isolation violations."""
    pass


class MissingTenantContextError(TenantIsolationError):
    """Raised in server mode when a required tenant context is absent."""
    pass


class MissingJobContextError(TenantIsolationError):
    """Raised when a job-scoped operation lacks a valid job_id."""
    pass


class CrossTenantAccessError(TenantIsolationError):
    """Raised when an operation attempts to access another tenant's or job's resource."""
    pass


def validate_identifier(value: Optional[str], field_name: str) -> str:
    """
    Validates that a tenant_id, user_id, job_id, or file_id is a strict canonical
    lowercase safe identifier matching `^[a-z0-9][a-z0-9_-]{0,63}$`.

    Rejects:
    - non-strings, empty strings, leading/trailing whitespace
    - uppercase characters (to prevent silent customer merging on case-insensitive FS)
    - path separators, '..', null bytes, whitespace, and excessive lengths
    """
    if not isinstance(value, str):
        raise TenantIsolationError(f"Invalid {field_name}: must be a non-empty string.")
    if value != value.strip() or not value:
        raise TenantIsolationError(
            f"Invalid {field_name}: leading/trailing whitespace or empty value is not permitted."
        )
    if any("A" <= ch <= "Z" for ch in value):
        raise TenantIsolationError(
            f"Invalid {field_name}: uppercase characters are not permitted; "
            f"canonical lowercase identifiers (^[a-z0-9][a-z0-9_-]{{0,63}}$) are required."
        )
    if not _VALID_ID_PATTERN.fullmatch(value):
        raise TenantIsolationError(
            f"Invalid {field_name}: must match canonical lowercase ^[a-z0-9][a-z0-9_-]{{0,63}}$."
        )
    return value


@dataclass(frozen=True)
class TenantJobContext:
    """
    Immutable ownership context for a document-processing operation.

    Security notes:
    - Direct construction `TenantJobContext(..., verified=True)` raises
      `TenantIsolationError` because it lacks the internal capability token.
    - Untrusted application input can only create unverified contexts (`verified=False`),
      which are rejected by server-mode operations.
    - Future backend authentication middleware must verify caller credentials and
      tenant membership cryptographically, then mint contexts through a
      `VerifiedContextIssuer` (or `from_verified_auth`).
    """
    tenant_id: str
    user_id: Optional[str] = None
    job_id: Optional[str] = None
    verified: bool = False
    _verification_token: Optional[object] = field(default=None, repr=False, compare=False)
    _auth_issuer: Optional[str] = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        validated_tenant = validate_identifier(self.tenant_id, "tenant_id")
        object.__setattr__(self, "tenant_id", validated_tenant)
        if self.user_id is not None:
            validated_user = validate_identifier(self.user_id, "user_id")
            object.__setattr__(self, "user_id", validated_user)
        if self.job_id is not None:
            validated_job = validate_identifier(self.job_id, "job_id")
            object.__setattr__(self, "job_id", validated_job)

        has_valid_token = self._verification_token is _VERIFIED_CAPABILITY
        if self.verified and not has_valid_token:
            raise TenantIsolationError(
                "Direct construction of a verified TenantJobContext is forbidden. "
                "Derive verified contexts through VerifiedContextIssuer or TenantJobContext.from_verified_auth()."
            )
        if not has_valid_token and self._verification_token is not None:
            raise TenantIsolationError("Invalid verification token supplied to TenantJobContext.")

        # Always align the boolean flag strictly with the internal capability sentinel.
        object.__setattr__(self, "verified", has_valid_token)

    @classmethod
    def from_untrusted_input(cls, data: Mapping[str, Any]) -> "TenantJobContext":
        """
        Safely constructs an explicitly UNVERIFIED context from untrusted input.
        Any supplied `verified` or token fields are ignored/rejected; the returned
        context is always `verified=False` and will be rejected in server mode.
        """
        if not isinstance(data, Mapping):
            raise TenantIsolationError("Untrusted context payload must be a mapping.")
        if data.get("verified") is True or "_verification_token" in data:
            raise TenantIsolationError(
                "Untrusted input cannot request or supply a verified TenantJobContext."
            )
        return cls(
            tenant_id=data.get("tenant_id"),
            user_id=data.get("user_id"),
            job_id=data.get("job_id"),
            verified=False,
        )

    @classmethod
    def from_verified_auth(
        cls,
        tenant_id: str,
        user_id: Optional[str] = None,
        job_id: Optional[str] = None,
        *,
        auth_issuer: str = "verified_auth",
    ) -> "TenantJobContext":
        """
        Constructs a verified ownership context derived from authenticated backend state.

        SECURITY NOTICE:
        This helper marks the resulting context as verified inside the process, but does
        NOT perform cryptographic authentication itself. Callers in production MUST only
        invoke this (or `VerifiedContextIssuer.issue(...)`) AFTER cryptographic token
        verification and tenant-membership authorization succeed in backend middleware.
        """
        return _mint_verified_context(
            tenant_id=tenant_id,
            user_id=user_id,
            job_id=job_id,
            auth_issuer=auth_issuer,
        )

    def with_job(self, job_id: str) -> "TenantJobContext":
        """Returns a new immutable context bound to the specified canonical job_id."""
        validated_job = validate_identifier(job_id, "job_id")
        return replace(self, job_id=validated_job)

    def to_safe_metadata(self) -> Dict[str, Optional[str]]:
        """Returns non-sensitive ownership metadata safe for audit logs and records."""
        return {
            "tenant_id": self.tenant_id,
            "user_id": self.user_id,
            "job_id": self.job_id,
        }


def _mint_verified_context(
    *,
    tenant_id: str,
    user_id: Optional[str] = None,
    job_id: Optional[str] = None,
    auth_issuer: str = "verified_auth",
) -> TenantJobContext:
    """Internal controlled factory minting a capability-backed verified context."""
    clean_issuer = validate_identifier(auth_issuer, "auth_issuer")
    return TenantJobContext(
        tenant_id=tenant_id,
        user_id=user_id,
        job_id=job_id,
        verified=True,
        _verification_token=_VERIFIED_CAPABILITY,
        _auth_issuer=clean_issuer,
    )


def is_context_verified(context: Optional[TenantJobContext]) -> bool:
    """
    Returns True ONLY if `context` is a `TenantJobContext` backed by the internal
    capability token. Protects even against naive `object.__setattr__(ctx, "verified", True)`.
    """
    return (
        isinstance(context, TenantJobContext)
        and bool(context.verified)
        and context._verification_token is _VERIFIED_CAPABILITY
    )


class VerifiedContextIssuer:
    """
    Controlled context issuer bound to a named backend authentication middleware.

    Future FastAPI/backend authentication layers should instantiate one issuer per
    verified auth source (e.g., `jwt_auth_middleware`, `session_auth_middleware`)
    and keep it private to the authentication module so untrusted route/business
    code cannot mint verified contexts directly.

    NOTE: This class does NOT perform cryptographic JWT/session verification itself.
    That verification MUST happen in the backend auth middleware before `issue()`.
    """

    def __init__(self, issuer_name: str, *, _capability: Optional[object] = None):
        if _capability is not _VERIFIED_CAPABILITY:
            raise TenantIsolationError(
                "VerifiedContextIssuer must be created via create_verified_context_issuer()."
            )
        self.issuer_name = validate_identifier(issuer_name, "issuer_name")

    def issue(
        self,
        *,
        tenant_id: str,
        user_id: Optional[str] = None,
        job_id: Optional[str] = None,
    ) -> TenantJobContext:
        """Mints a verified TenantJobContext after caller authentication succeeds."""
        return _mint_verified_context(
            tenant_id=tenant_id,
            user_id=user_id,
            job_id=job_id,
            auth_issuer=self.issuer_name,
        )


def create_verified_context_issuer(issuer_name: str) -> VerifiedContextIssuer:
    """
    Factory for future backend authentication middleware to obtain a scoped
    `VerifiedContextIssuer`. Must ONLY be invoked during trusted middleware setup.
    """
    return VerifiedContextIssuer(issuer_name=issuer_name, _capability=_VERIFIED_CAPABILITY)


# Strictly request/task/thread-isolated context (NEVER a mutable shared global)
_ACTIVE_TENANT_CONTEXT: ContextVar[Optional[TenantJobContext]] = ContextVar(
    "local_ai_active_tenant_context", default=None
)


def get_current_tenant_context() -> Optional[TenantJobContext]:
    """Returns the active TenantJobContext for the current execution context, or None."""
    return _ACTIVE_TENANT_CONTEXT.get()


@contextmanager
def tenant_job_scope(
    context: TenantJobContext,
    credentials: Optional[Dict[str, str]] = None,
    *,
    require_verified: Optional[bool] = None,
):
    """
    Context manager binding an immutable TenantJobContext to the current thread/task.
    - Guarantees cleanup via ContextVar.reset(token) even when exceptions occur.
    - In server mode, requires `is_context_verified(context)` by default.
    - Optionally composes with Phase 2B `request_credentials_scope()` when explicit
      per-request credentials are supplied; otherwise preserves server-managed env keys.
    """
    if not isinstance(context, TenantJobContext):
        raise MissingTenantContextError("A valid TenantJobContext instance is required.")

    enforce_verified = is_server_mode() if require_verified is None else bool(require_verified)
    if enforce_verified and not is_context_verified(context):
        raise TenantIsolationError(
            "Unverified TenantJobContext rejected. Context must be derived from verified authentication."
        )

    token = _ACTIVE_TENANT_CONTEXT.set(context)
    try:
        if credentials is not None:
            from services.keychain_manager import request_credentials_scope
            with request_credentials_scope(credentials):
                yield context
        else:
            yield context
    finally:
        _ACTIVE_TENANT_CONTEXT.reset(token)


def resolve_tenant_context(
    context: Optional[TenantJobContext] = None,
    *,
    require_in_server_mode: bool = True,
    require_job: bool = False,
    require_verified: Optional[bool] = None,
) -> Optional[TenantJobContext]:
    """
    Resolves the effective TenantJobContext from explicit argument or active ContextVar.

    - Explicit `context` parameter takes precedence over ContextVar (critical for
      background workers that receive context explicitly).
    - In server mode: rejects missing context (if `require_in_server_mode=True`),
      rejects unverified contexts, and rejects missing `job_id` when `require_job=True`.
    - In desktop mode: returns the explicit/active context if provided (still validating
      `require_job` if a context IS provided), or None when running in legacy single-user
      desktop mode.
    """
    effective = context if context is not None else get_current_tenant_context()
    server_mode = is_server_mode()
    enforce_verified = server_mode if require_verified is None else bool(require_verified)

    if effective is None:
        if server_mode and require_in_server_mode:
            raise MissingTenantContextError(
                "Tenant context is required in server mode. Bind a verified TenantJobContext."
            )
        return None

    if not isinstance(effective, TenantJobContext):
        raise MissingTenantContextError("Invalid tenant context object.")

    if enforce_verified and not is_context_verified(effective):
        raise TenantIsolationError(
            "Unverified TenantJobContext rejected. Derive context via VerifiedContextIssuer or TenantJobContext.from_verified_auth()."
        )

    if require_job and not effective.job_id:
        raise MissingJobContextError(
            f"A valid job_id is required for this operation (tenant '{effective.tenant_id}')."
        )

    return effective


def assert_resource_ownership(
    resource_tenant_id: Optional[str],
    resource_job_id: Optional[str] = None,
    *,
    context: Optional[TenantJobContext] = None,
    require_job_match: bool = False,
) -> TenantJobContext:
    """
    Explicitly verifies that the caller's verified TenantJobContext owns a resource.
    Never relies solely on filenames or content hashes (SHA-256) to prove ownership.
    """
    ctx = resolve_tenant_context(
        context,
        require_in_server_mode=True,
        require_job=require_job_match,
    )
    if ctx is None:
        raise MissingTenantContextError("Cannot verify resource ownership without an active TenantJobContext.")

    if not resource_tenant_id or resource_tenant_id != ctx.tenant_id:
        raise CrossTenantAccessError(
            "Cross-tenant access denied: resource does not belong to the active tenant."
        )

    if require_job_match:
        if not resource_job_id or resource_job_id != ctx.job_id:
            raise CrossTenantAccessError(
                "Cross-job access denied: resource does not belong to the active job."
            )

    return ctx


def bind_context_to_callable(
    func: Callable[..., T],
    context: Optional[TenantJobContext] = None,
    *,
    require_job: bool = False,
) -> Callable[..., T]:
    """
    Wraps a callable so a background worker thread (including ThreadPoolExecutor tasks)
    executes inside the explicit TenantJobContext scope and cleans up automatically upon
    completion or failure.
    """
    bound_ctx = resolve_tenant_context(
        context,
        require_in_server_mode=True,
        require_job=require_job,
    )

    @wraps(func)
    def _wrapped(*args, **kwargs):
        if bound_ctx is None:
            return func(*args, **kwargs)
        with tenant_job_scope(bound_ctx):
            return func(*args, **kwargs)

    return _wrapped
