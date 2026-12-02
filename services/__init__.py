"""
services package
----------------
Supporting services for the Local AI Document System (keychain, AI providers).
"""

from services.keychain_manager import (
    store_api_key,
    get_api_key,
    delete_api_key,
    is_keyring_available,
    request_credentials_scope,
    get_safe_provider_status,
)
from services.ai_provider import (
    BaseAIProvider,
    OpenAIProvider,
    GeminiProvider,
    MockAIProvider,
    AIProviderError,
    get_ai_provider,
    validate_provider_url,
)

from services.tenant_context import (
    TenantJobContext,
    TenantIsolationError,
    MissingTenantContextError,
    MissingJobContextError,
    CrossTenantAccessError,
    VerifiedContextIssuer,
    create_verified_context_issuer,
    is_context_verified,
    tenant_job_scope,
    get_current_tenant_context,
    resolve_tenant_context,
    assert_resource_ownership,
    bind_context_to_callable,
)
from services.storage_manager import (
    StorageManager,
    PathTraversalError,
    get_storage_manager,
    sanitize_filename,
    sanitize_stem,
    build_unique_filename,
    resolve_within,
    path_lock,
    atomic_write_bytes,
    atomic_write_json,
    open_new_file_exclusive,
    open_existing_file_safe,
)

__all__ = [
    "store_api_key",
    "get_api_key",
    "delete_api_key",
    "is_keyring_available",
    "request_credentials_scope",
    "get_safe_provider_status",
    "BaseAIProvider",
    "OpenAIProvider",
    "GeminiProvider",
    "MockAIProvider",
    "AIProviderError",
    "get_ai_provider",
    "validate_provider_url",
    "TenantJobContext",
    "TenantIsolationError",
    "MissingTenantContextError",
    "MissingJobContextError",
    "CrossTenantAccessError",
    "VerifiedContextIssuer",
    "create_verified_context_issuer",
    "is_context_verified",
    "tenant_job_scope",
    "get_current_tenant_context",
    "resolve_tenant_context",
    "assert_resource_ownership",
    "bind_context_to_callable",
    "StorageManager",
    "PathTraversalError",
    "get_storage_manager",
    "sanitize_filename",
    "sanitize_stem",
    "build_unique_filename",
    "resolve_within",
    "path_lock",
    "atomic_write_bytes",
    "atomic_write_json",
    "open_new_file_exclusive",
    "open_existing_file_safe",
]
