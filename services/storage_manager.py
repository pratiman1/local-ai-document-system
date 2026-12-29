"""
services/storage_manager.py
---------------------------
Centralized multi-tenant and job-scoped storage path manager with atomic file writes,
per-path locking, and hardened file creation/opening primitives.

Enforces the strict server-mode directory hierarchy:
    storage/
      tenants/
        <tenant_id>/
          jobs/
            <job_id>/
              uploads/
              extracted/
              translated/
              exports/
              checkpoints/
              temporary/
              audit/
          cache/

Security Guarantees:
- Never places different tenants' files in a shared customer-accessible directory.
- Validates canonical lowercase tenant_id / job_id identifiers strictly.
- Prevents path traversal (../, ..\\, absolute paths, null bytes, symlink escapes).
- Sanitizes uploaded filenames and stems consistently and never relies on the original
  filename as the sole storage identifier (always attaches a unique collision-free file ID).
- Verifies every resolved path remains strictly contained within the assigned tenant/job root
  (and rejects the boundary root directory itself on file-ownership checks).
- Uses exclusive creation (`O_CREAT | O_EXCL`) and `O_NOFOLLOW` where supported by the
  platform (macOS & Linux) to defend against leaf overwrite and leaf symlink races.
- Provides per-path locking (process-local threading lock + POSIX `fcntl.flock` on a
  persistent sidecar lock file) and atomic temp-file + `os.replace()` replacement.
- Preserves legacy desktop paths (uploads/, exports/) in desktop mode without moving
  or deleting existing user files.

Remaining Filesystem Race Limitations (Documented Honestly):
- Path validation (`resolve_within`, `verify_path_ownership`) followed by high-level
  Python path APIs cannot eliminate every OS-level TOCTOU race if an attacker already
  has concurrent write access to intermediate directories inside the storage root.
- `O_CREAT | O_EXCL | O_NOFOLLOW` protects the target leaf against overwrite and
  leaf-symlink races, and `fstat` verifies regular-file descriptors, but full
  directory-traversal race immunity requires kernel-level `openat2(RESOLVE_BENEATH)`
  (Linux-only, not exposed portably across macOS/Python stdlib) or OS/container
  isolation + object storage (e.g., S3/DigitalOcean Spaces) in production SaaS.
"""

import errno
import json
import os
import re
import stat
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, IO, Optional, Tuple, Union

try:
    import fcntl
    _HAS_FCNTL = True
except ImportError:  # Windows fallback
    fcntl = None
    _HAS_FCNTL = False

from config.settings import BASE_DIR, UPLOADS_DIR, EXPORTS_DIR, is_server_mode
from services.tenant_context import (
    TenantJobContext,
    TenantIsolationError,
    CrossTenantAccessError,
    MissingTenantContextError,
    MissingJobContextError,
    resolve_tenant_context,
    validate_identifier,
)

# Valid subdirectories inside each tenant/job directory
JOB_SUBDIRS = frozenset({
    "uploads",
    "extracted",
    "translated",
    "exports",
    "checkpoints",
    "temporary",
    "audit",
})

_SAFE_FILENAME_CHAR_RE = re.compile(r"[^A-Za-z0-9._-]+")
_SAFE_STEM_CHAR_RE = re.compile(r"[^A-Za-z0-9_-]+")
_MAX_STEM_LEN = 80
_MAX_EXT_LEN = 16

# Process-local per-path reentrant locks (paired with POSIX fcntl.flock for cross-process safety)
_PATH_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: Dict[str, threading.RLock] = {}


class PathTraversalError(TenantIsolationError):
    """Raised when a filename or relative path attempts to escape its assigned sandbox."""
    pass


def _get_thread_lock_for_path(resolved_path: Path) -> threading.RLock:
    key = str(resolved_path)
    with _PATH_LOCKS_GUARD:
        lock = _PATH_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _PATH_LOCKS[key] = lock
        return lock


@contextmanager
def path_lock(target_path: Union[str, Path]):
    """
    Acquires an exclusive per-path lock combining:
    1. Process-local `threading.RLock` keyed by resolved path (serializes threads in
       the same process, because POSIX `flock` per-open-fd semantics or same-process
       re-entrancy can differ across platforms/locks).
    2. Cross-process POSIX `fcntl.flock(LOCK_EX)` on a persistent sidecar `.lock` file
       (when `fcntl` is available on macOS/Linux). Using a sidecar lock file ensures
       mutual exclusion remains intact across atomic `os.replace()` inode swaps.
    """
    p = Path(target_path).resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    tlock = _get_thread_lock_for_path(p)
    lock_file_path = p.parent / f".{p.name}.lock"

    with tlock:
        lock_fd: Optional[int] = None
        if _HAS_FCNTL:
            flags = os.O_CREAT | os.O_RDWR
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            try:
                lock_fd = os.open(str(lock_file_path), flags, 0o600)
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
            except OSError as exc:
                if lock_fd is not None:
                    try:
                        os.close(lock_fd)
                    except OSError:
                        pass
                if exc.errno == errno.ELOOP:
                    raise PathTraversalError("Symlink detected at lock file location.") from exc
                raise
        try:
            yield p
        finally:
            if lock_fd is not None:
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                finally:
                    try:
                        os.close(lock_fd)
                    except OSError:
                        pass


def open_new_file_exclusive(
    target_path: Union[str, Path],
    *,
    mode: str = "wb",
    encoding: Optional[str] = None,
    file_mode: int = 0o600,
) -> IO[Any]:
    """
    Atomically creates and opens a brand-new file using `O_WRONLY | O_CREAT | O_EXCL`
    (plus `O_NOFOLLOW` where supported by the OS).

    Prevents:
    - Concurrent filename overwrite races (raises `FileExistsError` atomically).
    - Leaf symlink-following attacks (raises `PathTraversalError` on `ELOOP` / existing symlink).
    """
    p = Path(target_path)
    if p.is_symlink():
        raise PathTraversalError("Refusing to create file over an existing symlink.")

    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW

    try:
        fd = os.open(str(p), flags, file_mode)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise PathTraversalError("Symlink rejected during exclusive file creation.") from exc
        raise

    try:
        if "b" in mode:
            return os.fdopen(fd, mode)
        return os.fdopen(fd, mode, encoding=encoding or "utf-8")
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        raise


def open_existing_file_safe(
    target_path: Union[str, Path],
    *,
    boundary_dir: Union[str, Path],
    mode: str = "rb",
    encoding: Optional[str] = None,
) -> IO[Any]:
    """
    Safely opens an existing regular file strictly contained within `boundary_dir`
    using `O_RDONLY | O_NOFOLLOW` (where available) and `os.fstat` verification.
    """
    boundary_resolved = Path(boundary_dir).resolve()
    raw_path = Path(target_path)
    if raw_path.is_symlink():
        raise PathTraversalError("Symlink file access is not permitted.")

    resolved_target = raw_path.resolve()
    try:
        resolved_target.relative_to(boundary_resolved)
    except ValueError as exc:
        raise CrossTenantAccessError(
            "Access denied: target file is outside the assigned storage boundary."
        ) from exc

    if resolved_target == boundary_resolved:
        raise CrossTenantAccessError("Access denied: target cannot be the boundary directory itself.")

    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW

    try:
        fd = os.open(str(resolved_target), flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise PathTraversalError("Symlink detected while opening file.") from exc
        raise

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise PathTraversalError("Target path is not a regular file.")
        if "b" in mode:
            return os.fdopen(fd, mode)
        return os.fdopen(fd, mode, encoding=encoding or "utf-8")
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        raise


def atomic_write_bytes(
    target_path: Union[str, Path],
    data: bytes,
    *,
    file_mode: int = 0o600,
) -> Path:
    """
    Atomically writes bytes to `target_path`:
    1. Creates a unique temporary file in the same directory using `O_CREAT | O_EXCL | O_NOFOLLOW`.
    2. Writes, flushes, and `os.fsync()`s the temporary file.
    3. Replaces `target_path` atomically via `os.replace()`.
    4. Safely removes the temporary file if any error occurs before replacement completes.
    """
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f".{target.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:10]}.tmp"
    tmp_path = target.parent / tmp_name

    replaced = False
    try:
        with open_new_file_exclusive(tmp_path, mode="wb", file_mode=file_mode) as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(str(tmp_path), str(target))
        replaced = True
        return target
    finally:
        if not replaced and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def atomic_write_json(
    target_path: Union[str, Path],
    payload: Any,
    *,
    indent: int = 2,
    default: Optional[Any] = None,
    file_mode: int = 0o600,
) -> Path:
    """Atomically serializes and writes UTF-8 JSON to `target_path`."""
    serialized = json.dumps(payload, ensure_ascii=False, indent=indent, default=default)
    return atomic_write_bytes(target_path, serialized.encode("utf-8"), file_mode=file_mode)


def get_default_storage_root() -> Path:
    """Returns the configured storage root directory (APP_STORAGE_DIR or BASE_DIR/storage)."""
    env_root = (os.environ.get("APP_STORAGE_DIR") or "").strip()
    if env_root:
        return Path(env_root).resolve()
    return (BASE_DIR / "storage").resolve()


def sanitize_stem(name: str, default: str = "document") -> str:
    """
    Sanitizes a document stem so it contains strictly safe [A-Za-z0-9_-] characters.
    Consistently rejects path separators ('/' or '\\'), traversal ('..'), drive prefixes,
    and null bytes (matching `sanitize_filename`).
    """
    if not isinstance(name, str) or not name.strip():
        return default
    if "\x00" in name:
        raise PathTraversalError("Null byte detected in document name.")

    raw = name.strip()
    normalized = raw.replace("\\", "/")
    parts = [p for p in normalized.split("/") if p != ""]
    if (
        normalized.startswith("/")
        or "/" in normalized
        or "\\" in raw
        or ".." in parts
        or raw in (".", "..")
        or re.match(r"^[A-Za-z]:", raw)
    ):
        raise PathTraversalError(f"Path traversal or directory separator rejected in document name: '{name}'.")

    stem = re.sub(r"_+", "_", _SAFE_STEM_CHAR_RE.sub("_", raw)).strip("._-")
    if not stem:
        return default
    return stem[:_MAX_STEM_LEN]


def sanitize_filename(filename: str, default_stem: str = "document", default_ext: str = "") -> str:
    """
    Sanitizes an untrusted filename:
    - Rejects null bytes, path separators, drive prefixes, and '..' traversal segments.
    - Strips unsafe characters and leading dots.
    - Caps stem and extension length.
    """
    if not isinstance(filename, str) or not filename.strip():
        raise PathTraversalError("Filename must be a non-empty string.")
    if "\x00" in filename:
        raise PathTraversalError("Null byte detected in filename.")

    raw = filename.strip()
    normalized = raw.replace("\\", "/")
    parts = [p for p in normalized.split("/") if p != ""]
    if (
        normalized.startswith("/")
        or "/" in normalized
        or "\\" in raw
        or ".." in parts
        or re.match(r"^[A-Za-z]:", raw)
    ):
        raise PathTraversalError(f"Path traversal or directory separator rejected in filename: '{filename}'.")

    if raw in (".", "..") or raw.startswith("."):
        raise PathTraversalError(f"Hidden or relative filename rejected: '{filename}'.")

    p = Path(raw)
    stem = _SAFE_STEM_CHAR_RE.sub("_", p.stem).strip("._-")[:_MAX_STEM_LEN]
    if not stem:
        stem = default_stem

    ext_raw = p.suffix.lower() if p.suffix else default_ext.lower()
    if ext_raw:
        ext_clean = "." + re.sub(r"[^a-z0-9]+", "", ext_raw.lstrip("."))[:_MAX_EXT_LEN]
        if ext_clean == ".":
            ext_clean = ""
    else:
        ext_clean = ""

    return f"{stem}{ext_clean}"


def build_unique_filename(
    original_filename: str,
    *,
    file_id: Optional[str] = None,
    default_ext: str = "",
) -> str:
    """
    Creates a collision-free storage filename combining a unique ID with a sanitized
    version of the original filename so the original filename is never the sole identifier.
    Example: 'a1b2c3d4e5f6_report.pdf'
    """
    safe_name = sanitize_filename(original_filename, default_ext=default_ext)
    uid = validate_identifier(file_id, "file_id") if file_id else uuid.uuid4().hex[:12]
    return f"{uid}_{safe_name}"


def resolve_within(base_dir: Path, *relative_parts: str, reject_symlinks: bool = True) -> Path:
    """
    Safely joins relative path segments onto `base_dir` and verifies that the final
    resolved path remains strictly inside `base_dir` (blocking '..' and symlink escapes).
    When `reject_symlinks=True` (default), also rejects any symlink component located
    inside `base_dir` (while safely ignoring OS-level ancestor symlinks above `base_dir`,
    such as `/var -> /private/var` on macOS).
    """
    base_resolved = base_dir.resolve()
    candidate = base_resolved

    for part in relative_parts:
        if not isinstance(part, str) or not part.strip():
            raise PathTraversalError("Empty path segment is not permitted.")
        if "\x00" in part:
            raise PathTraversalError("Null byte detected in path segment.")

        normalized = part.replace("\\", "/")
        if normalized.startswith("/") or re.match(r"^[A-Za-z]:", part):
            raise PathTraversalError(f"Absolute path segment rejected: '{part}'.")
        segments = normalized.split("/")
        if any(seg in ("..", ".", "") for seg in segments):
            raise PathTraversalError(f"Path traversal segment rejected: '{part}'.")

        for seg in segments:
            candidate = candidate / seg
            if reject_symlinks and candidate.is_symlink():
                raise PathTraversalError(f"Symlink component rejected inside storage boundary: '{seg}'.")

    resolved = candidate.resolve()
    try:
        resolved.relative_to(base_resolved)
    except ValueError as exc:
        raise PathTraversalError(
            "Resolved path escapes assigned storage boundary."
        ) from exc

    return resolved


class StorageManager:
    """
    Centralized storage-path manager enforcing strict tenant and job isolation.
    """

    def __init__(self, base_dir: Optional[Union[str, Path]] = None):
        self.base_dir = Path(base_dir).resolve() if base_dir is not None else get_default_storage_root()

    @property
    def tenants_root(self) -> Path:
        return self.base_dir / "tenants"

    def get_tenant_root(
        self,
        context: Optional[TenantJobContext] = None,
        *,
        create: bool = False,
    ) -> Path:
        """Returns `storage/tenants/<tenant_id>` for the verified tenant context."""
        ctx = resolve_tenant_context(context, require_in_server_mode=True, require_job=False)
        if ctx is None:
            raise MissingTenantContextError("Tenant context is required to access tenant storage.")
        tenant_dir = resolve_within(self.tenants_root, ctx.tenant_id)
        if create:
            tenant_dir.mkdir(parents=True, exist_ok=True)
        return tenant_dir

    def get_durable_tenant_root(
        self,
        context: Optional[TenantJobContext] = None,
        *,
        create: bool = False,
    ) -> Path:
        """Returns `storage/durable_jobs/<tenant_id>` for the verified tenant context."""
        ctx = resolve_tenant_context(context, require_in_server_mode=True, require_job=False)
        if ctx is None:
            raise MissingTenantContextError("Tenant context is required to access tenant storage.")
        durable_dir = resolve_within(self.base_dir / "durable_jobs", ctx.tenant_id)
        if create:
            durable_dir.mkdir(parents=True, exist_ok=True)
        return durable_dir

    def get_job_root(
        self,
        context: Optional[TenantJobContext] = None,
        *,
        create: bool = False,
    ) -> Path:
        """Returns `storage/tenants/<tenant_id>/jobs/<job_id>` for the verified job context."""
        ctx = resolve_tenant_context(context, require_in_server_mode=True, require_job=True)
        if ctx is None or not ctx.job_id:
            raise MissingJobContextError("Both tenant_id and job_id are required to access job storage.")
        tenant_dir = resolve_within(self.tenants_root, ctx.tenant_id)
        job_dir = resolve_within(tenant_dir, "jobs", ctx.job_id)
        if create:
            job_dir.mkdir(parents=True, exist_ok=True)
        return job_dir

    def get_job_subdir(
        self,
        subdir: str,
        context: Optional[TenantJobContext] = None,
        *,
        create: bool = True,
    ) -> Path:
        """Returns a validated job subdirectory (uploads, extracted, translated, exports, checkpoints, temporary, audit)."""
        clean_sub = (subdir or "").strip().lower()
        if clean_sub not in JOB_SUBDIRS:
            raise PathTraversalError(f"Unsupported job storage category '{subdir}'.")
        job_root = self.get_job_root(context, create=create)
        target = resolve_within(job_root, clean_sub)
        if create:
            target.mkdir(parents=True, exist_ok=True)
        return target

    def get_uploads_dir(self, context: Optional[TenantJobContext] = None, *, create: bool = True) -> Path:
        ctx = resolve_tenant_context(
            context,
            require_in_server_mode=True,
            require_job=bool(context and context.job_id) or is_server_mode(),
        )
        if ctx is None:
            if create:
                UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
            return UPLOADS_DIR
        return self.get_job_subdir("uploads", ctx, create=create)

    def get_extracted_dir(self, context: Optional[TenantJobContext] = None, *, create: bool = True) -> Path:
        return self.get_job_subdir("extracted", context, create=create)

    def get_translated_dir(self, context: Optional[TenantJobContext] = None, *, create: bool = True) -> Path:
        return self.get_job_subdir("translated", context, create=create)

    def get_exports_dir(self, context: Optional[TenantJobContext] = None, *, create: bool = True) -> Path:
        ctx = resolve_tenant_context(
            context,
            require_in_server_mode=True,
            require_job=bool(context and context.job_id) or is_server_mode(),
        )
        if ctx is None:
            if create:
                EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
            return EXPORTS_DIR
        return self.get_job_subdir("exports", ctx, create=create)

    def get_checkpoints_dir(self, context: Optional[TenantJobContext] = None, *, create: bool = True) -> Path:
        ctx = resolve_tenant_context(
            context,
            require_in_server_mode=True,
            require_job=bool(context and context.job_id) or is_server_mode(),
        )
        if ctx is None:
            d = EXPORTS_DIR / "checkpoints"
            if create:
                d.mkdir(parents=True, exist_ok=True)
            return d
        return self.get_job_subdir("checkpoints", ctx, create=create)

    def get_temporary_dir(self, context: Optional[TenantJobContext] = None, *, create: bool = True) -> Path:
        return self.get_job_subdir("temporary", context, create=create)

    def get_audit_dir(self, context: Optional[TenantJobContext] = None, *, create: bool = True) -> Path:
        return self.get_job_subdir("audit", context, create=create)

    def get_tenant_cache_dir(self, context: Optional[TenantJobContext] = None, *, create: bool = True) -> Path:
        """Returns tenant-isolated content-hash cache root: `storage/tenants/<tenant_id>/cache`."""
        tenant_root = self.get_tenant_root(context, create=create)
        cache_dir = resolve_within(tenant_root, "cache")
        if create:
            cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir

    def allocate_upload_path(
        self,
        original_filename: str,
        context: Optional[TenantJobContext] = None,
        *,
        file_id: Optional[str] = None,
        create: bool = True,
    ) -> Path:
        """Allocates a collision-free, sanitized upload path inside the tenant/job uploads directory."""
        uploads_dir = self.get_uploads_dir(context, create=create)
        stored_name = build_unique_filename(original_filename, file_id=file_id)
        return resolve_within(uploads_dir, stored_name)

    def allocate_export_path(
        self,
        filename: str,
        context: Optional[TenantJobContext] = None,
        *,
        file_id: Optional[str] = None,
        create: bool = True,
    ) -> Path:
        """Allocates a collision-free, sanitized export path inside the tenant/job exports directory."""
        exports_dir = self.get_exports_dir(context, create=create)
        stored_name = build_unique_filename(filename, file_id=file_id)
        return resolve_within(exports_dir, stored_name)

    def allocate_checkpoint_path(
        self,
        filename: str,
        context: Optional[TenantJobContext] = None,
        *,
        create: bool = True,
    ) -> Path:
        """Resolves a safe checkpoint file path inside the tenant/job checkpoints directory."""
        ckpt_dir = self.get_checkpoints_dir(context, create=create)
        safe_name = sanitize_filename(filename)
        return resolve_within(ckpt_dir, safe_name)

    def allocate_temp_path(
        self,
        filename: str,
        context: Optional[TenantJobContext] = None,
        *,
        file_id: Optional[str] = None,
        create: bool = True,
    ) -> Path:
        """Allocates a collision-free temporary file inside the tenant/job temporary directory."""
        temp_dir = self.get_temporary_dir(context, create=create)
        stored_name = build_unique_filename(filename, file_id=file_id)
        return resolve_within(temp_dir, stored_name)

    def create_unique_file(
        self,
        subdir: str,
        original_filename: str,
        context: Optional[TenantJobContext] = None,
        *,
        mode: str = "wb",
        encoding: Optional[str] = None,
        file_mode: int = 0o600,
        max_attempts: int = 8,
    ) -> Tuple[Path, IO[Any]]:
        """
        Atomically creates and opens a brand-new unique file inside the tenant/job
        subdirectory using `O_CREAT | O_EXCL | O_NOFOLLOW`, retrying on rare ID collisions.
        Eliminates concurrent filename-creation overwrite races.
        """
        target_dir = self.get_job_subdir(subdir, context, create=True)
        for _ in range(max_attempts):
            stored_name = build_unique_filename(original_filename)
            candidate = resolve_within(target_dir, stored_name)
            try:
                fh = open_new_file_exclusive(
                    candidate,
                    mode=mode,
                    encoding=encoding,
                    file_mode=file_mode,
                )
                return candidate, fh
            except FileExistsError:
                continue
        raise FileExistsError("Unable to allocate a unique non-colliding filename after multiple attempts.")

    def open_owned_file(
        self,
        target_path: Union[str, Path],
        context: Optional[TenantJobContext] = None,
        *,
        require_job: bool = True,
        mode: str = "rb",
        encoding: Optional[str] = None,
    ) -> IO[Any]:
        """
        Verifies ownership of `target_path` for the active tenant/job and opens it safely
        with `O_RDONLY | O_NOFOLLOW` and regular-file `fstat` verification.
        """
        ctx = resolve_tenant_context(context, require_in_server_mode=True, require_job=require_job)
        if ctx is None:
            raise MissingTenantContextError("Tenant context is required to open an owned storage file.")
        verified_path, matched_boundary = self._verify_path_ownership_with_boundary(
            target_path,
            context=ctx,
            require_job=require_job,
        )
        return open_existing_file_safe(verified_path, boundary_dir=matched_boundary, mode=mode, encoding=encoding)

    def resolve_job_file(
        self,
        subdir: str,
        filename: str,
        context: Optional[TenantJobContext] = None,
        *,
        create_dir: bool = False,
    ) -> Path:
        """Safely resolves an existing or target file strictly within the tenant/job subdirectory."""
        safe_name = sanitize_filename(filename)
        target_dir = self.get_job_subdir(subdir, context, create=create_dir)
        return resolve_within(target_dir, safe_name)

    def _verify_path_ownership_with_boundary(
        self,
        target_path: Union[str, Path],
        context: Optional[TenantJobContext] = None,
        *,
        require_job: bool = True,
        allow_boundary_dir: bool = False,
    ) -> Tuple[Path, Path]:
        ctx = resolve_tenant_context(context, require_in_server_mode=True, require_job=require_job)
        if ctx is None:
            raise MissingTenantContextError("Tenant context is required to verify path ownership.")

        raw_target = Path(target_path)
        if raw_target.is_symlink():
            raise PathTraversalError("Symlink target rejected during path ownership verification.")

        resolved_target = raw_target.resolve()
        if require_job:
            boundaries = (self.get_job_root(ctx, create=False),)
        else:
            # Durable background jobs store their tenant-scoped source payload under storage/durable_jobs/<tenant_id>/
            boundaries = (
                self.get_tenant_root(ctx, create=False),
                self.get_durable_tenant_root(ctx, create=False),
            )

        matched_boundary: Optional[Path] = None
        rel: Optional[Path] = None
        for boundary in boundaries:
            resolved_boundary = boundary.resolve()
            try:
                rel = resolved_target.relative_to(resolved_boundary)
                matched_boundary = resolved_boundary
                break
            except ValueError:
                continue

        if matched_boundary is None or rel is None:
            raise CrossTenantAccessError(
                "Access denied: target path is outside the active tenant/job storage boundary."
            )

        if not allow_boundary_dir and resolved_target == matched_boundary:
            raise CrossTenantAccessError(
                "Access denied: target path cannot be the tenant/job boundary root directory."
            )

        # Reject any symlink component inside the tenant/job boundary
        walk = matched_boundary
        for part in rel.parts:
            walk = walk / part
            if walk.is_symlink():
                raise PathTraversalError("Symlink component rejected inside tenant storage boundary.")

        return resolved_target, matched_boundary

    def verify_path_ownership(
        self,
        target_path: Union[str, Path],
        context: Optional[TenantJobContext] = None,
        *,
        require_job: bool = True,
        allow_boundary_dir: bool = False,
    ) -> Path:
        """
        Verifies that `target_path` resides strictly within the verified tenant's
        (and optionally job's) assigned storage directory. Raises CrossTenantAccessError
        if it belongs to another tenant/job, equals the boundary root directory itself
        (unless `allow_boundary_dir=True`), or escapes the storage boundary.
        """
        verified_path, _matched_boundary = self._verify_path_ownership_with_boundary(
            target_path,
            context=context,
            require_job=require_job,
            allow_boundary_dir=allow_boundary_dir,
        )
        return verified_path

    def ensure_job_workspace(self, context: Optional[TenantJobContext] = None) -> Dict[str, Path]:
        """Creates all standard subdirectories for a job and returns a map of their paths."""
        return {
            sub: self.get_job_subdir(sub, context, create=True)
            for sub in sorted(JOB_SUBDIRS)
        }


def get_storage_manager(base_dir: Optional[Union[str, Path]] = None) -> StorageManager:
    """Factory returning a StorageManager rooted at `base_dir` or default storage root."""
    return StorageManager(base_dir=base_dir)
