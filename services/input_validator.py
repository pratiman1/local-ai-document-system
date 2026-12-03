"""
services/input_validator.py
---------------------------
Phase 12: Centralized File Upload, Magic-Byte, Zip-Bomb, PDF Safety, Path-Traversal,
and Pre-Flight Disk Space Foolproofing.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import io
import os
import shutil
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import pymupdf

from services.storage_manager import PathTraversalError, resolve_within, sanitize_stem

DEFAULT_MAX_UPLOAD_MB = 150
DEFAULT_MAX_PAGES = 500
DEFAULT_MIN_FREE_DISK_MB = 500
MAX_ZIP_BOMB_RATIO = 100.0
MAX_ZIP_UNCOMPRESSED_BYTES = 500 * 1024 * 1024  # 500 MB safety cap


class InputValidationError(ValueError):
    """User-friendly validation error with optional recovery hint."""

    def __init__(self, message: str, *, fix_step: str = "") -> None:
        super().__init__(message)
        self.fix_step = fix_step


class InsufficientDiskSpaceError(InputValidationError):
    """Raised when available disk space is below the pre-flight safety threshold."""

    def __init__(self, required_mb: float, available_mb: float) -> None:
        msg = (
            f"Not enough free disk space to safely process this document. "
            f"Need at least {required_mb:.0f} MB free, but only {available_mb:.0f} MB is available."
        )
        super().__init__(msg, fix_step="Clear temporary cache or free up disk space, then try again.")
        self.required_mb = round(float(required_mb), 1)
        self.available_mb = round(float(available_mb), 1)


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(lo, min(hi, int(raw)))
    except ValueError:
        return default


class InputValidator:
    """Centralized pre-flight validator for all uploads, exports, and local file paths."""

    @staticmethod
    def sanitize_and_verify_path(base_dir: Path, filename_or_relpath: str) -> Path:
        """
        Fail-closed path traversal guard: rejects `..`, NUL bytes, and absolute escapes,
        ensuring the resolved path stays strictly inside `base_dir`.
        """
        raw = str(filename_or_relpath or "")
        if "\x00" in raw:
            raise PathTraversalError("Filename contains invalid NUL byte.")
        p = Path(raw)
        if p.is_absolute() or ".." in p.parts:
            raise PathTraversalError("Path traversal or absolute path is forbidden.")
        return resolve_within(Path(base_dir), raw)

    @staticmethod
    def validate_disk_space(
        target_path: Optional[Path] = None,
        *,
        required_mb: Optional[float] = None,
        min_free_mb: int = DEFAULT_MIN_FREE_DISK_MB,
        disk_usage_fn: Optional[Callable[[str], Any]] = None,
    ) -> Dict[str, float]:
        """Checks available disk space before upload, OCR, or PDF export."""
        probe_path = Path(target_path) if target_path is not None else Path.cwd()
        while not probe_path.exists() and probe_path.parent != probe_path:
            probe_path = probe_path.parent
        usage_fn = disk_usage_fn or shutil.disk_usage
        usage = usage_fn(str(probe_path))
        free_bytes = getattr(usage, "free", usage[2])
        avail_mb = free_bytes / (1024.0 * 1024.0)
        threshold_mb = float(required_mb if required_mb is not None else min_free_mb)
        if avail_mb < threshold_mb:
            raise InsufficientDiskSpaceError(required_mb=threshold_mb, available_mb=avail_mb)
        return {"available_mb": round(avail_mb, 1), "required_mb": round(threshold_mb, 1)}

    @staticmethod
    def verify_magic_bytes(file_bytes: bytes, filename: str) -> str:
        """
        Verifies actual file magic bytes & container structure (never trusts extension alone).
        Detects 0-byte files, spoofed extensions, corrupt archives, and zip bombs (>100x ratio).
        """
        if not file_bytes or len(file_bytes) == 0:
            raise InputValidationError(
                "This file is empty (0 bytes).",
                fix_step="Select a non-empty PDF, document, or image and upload again.",
            )

        ext = Path(filename or "").suffix.lower()
        head = file_bytes[:16]

        if ext == ".pdf":
            if not file_bytes[:1024].lstrip().startswith(b"%PDF-"):
                raise InputValidationError(
                    "This file has a .pdf extension but is not a valid PDF document (invalid header).",
                    fix_step="Re-export the file as a genuine PDF and re-upload.",
                )
            return "pdf"

        if ext in (".docx", ".pptx", ".xlsx", ".epub"):
            if not (head.startswith(b"PK\x03\x04") or head.startswith(b"PK\x05\x06")):
                raise InputValidationError(
                    f"This {ext.upper()} file is corrupted or not a valid Office/EPUB archive.",
                    fix_step="Re-save the document in Word/PowerPoint/Excel and upload again.",
                )
            try:
                with zipfile.ZipFile(io.BytesIO(file_bytes), "r") as zf:
                    total_uncomp = 0
                    for info in zf.infolist():
                        if ".." in Path(info.filename).parts or info.filename.startswith("/"):
                            raise InputValidationError("Archive contains unsafe path entries.")
                        total_uncomp += int(info.file_size or 0)
                        if total_uncomp > MAX_ZIP_UNCOMPRESSED_BYTES:
                            raise InputValidationError(
                                "This archive expands beyond the safe 500 MB uncompressed limit (possible zip bomb)."
                            )
                    ratio = total_uncomp / float(max(1, len(file_bytes)))
                    if ratio > MAX_ZIP_BOMB_RATIO:
                        raise InputValidationError(
                            f"Rejected archive with unsafe compression ratio ({ratio:.1f}x > {MAX_ZIP_BOMB_RATIO:.0f}x)."
                        )
            except zipfile.BadZipFile as exc:
                raise InputValidationError(
                    f"This {ext.upper()} archive is corrupted or truncated.",
                    fix_step="Re-save the file and try uploading again.",
                ) from exc
            return ext.lstrip(".")

        if ext == ".png":
            if not head.startswith(b"\x89PNG\r\n\x1a\n"):
                raise InputValidationError("File is not a valid PNG image (invalid magic bytes).")
            return "png"

        if ext in (".jpg", ".jpeg"):
            if not head.startswith(b"\xff\xd8\xff"):
                raise InputValidationError("File is not a valid JPEG image (invalid magic bytes).")
            return "jpeg"

        if ext in (".tif", ".tiff"):
            if not (head.startswith(b"II*\x00") or head.startswith(b"MM\x00*")):
                raise InputValidationError("File is not a valid TIFF image (invalid magic bytes).")
            return "tiff"

        if ext in (".txt", ".md", ".html", ".htm"):
            if b"\x00" in file_bytes[:4096]:
                raise InputValidationError("Text file appears to contain binary data.")
            try:
                file_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise InputValidationError(
                    "Text file is not valid UTF-8.",
                    fix_step="Save the file with UTF-8 encoding and re-upload.",
                ) from exc
            return ext.lstrip(".")

        raise InputValidationError(
            f"Unsupported file type '{ext or '(none)'}'.",
            fix_step="Upload a PDF, DOCX, PPTX, XLSX, EPUB, HTML, PNG, JPG, TIFF, TXT, or Markdown file.",
        )

    @staticmethod
    def validate_pdf_safety(
        file_bytes: bytes,
        *,
        max_pages: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Detects corrupt/truncated PDFs, password-protected PDFs, and oversized page counts."""
        page_limit = max_pages if max_pages is not None else _env_int("LOCALAI_MAX_PAGES", DEFAULT_MAX_PAGES, 1, 5000)
        try:
            doc = pymupdf.open(stream=file_bytes, filetype="pdf")
        except Exception as exc:
            raise InputValidationError(
                "This PDF file is corrupted or truncated and cannot be opened.",
                fix_step="Re-export or repair the PDF and upload again.",
            ) from exc

        try:
            if doc.is_encrypted and doc.needs_pass:
                raise InputValidationError(
                    "This PDF is password-protected. Unlock it first and re-upload.",
                    fix_step="Remove the PDF password protection and upload the unlocked copy.",
                )
            page_count = len(doc)
            if page_count <= 0:
                raise InputValidationError("This PDF has 0 pages.")
            if page_count > page_limit:
                raise InputValidationError(
                    f"This PDF has {page_count} pages, exceeding the maximum limit of {page_limit} pages.",
                    fix_step=f"Split the PDF into parts of {page_limit} pages or fewer and upload each part.",
                )
            return {"page_count": page_count, "is_encrypted": False}
        finally:
            doc.close()

    @classmethod
    def validate_upload(
        cls,
        file_bytes: bytes,
        filename: str,
        *,
        target_dir: Optional[Path] = None,
        max_upload_mb: Optional[int] = None,
        max_pages: Optional[int] = None,
        min_free_disk_mb: int = DEFAULT_MIN_FREE_DISK_MB,
        disk_usage_fn: Optional[Callable[[str], Any]] = None,
    ) -> Dict[str, Any]:
        """Full end-to-end pre-flight upload validation."""
        raw_name = str(filename or "").strip()
        if not raw_name or ".." in Path(raw_name).parts or "/" in raw_name or "\\" in raw_name:
            raise PathTraversalError("Invalid filename: directory separators or '..' are forbidden.")
        safe_stem = sanitize_stem(Path(raw_name).stem)

        size_limit_mb = (
            max_upload_mb
            if max_upload_mb is not None
            else _env_int("LOCALAI_MAX_UPLOAD_MB", DEFAULT_MAX_UPLOAD_MB, 1, 2000)
        )
        if not file_bytes:
            raise InputValidationError("This file is empty (0 bytes).")
        size_mb = len(file_bytes) / (1024.0 * 1024.0)
        if size_mb > size_limit_mb:
            raise InputValidationError(
                f"File size ({size_mb:.1f} MB) exceeds the maximum allowed limit of {size_limit_mb} MB.",
                fix_step="Compress or split the document into smaller parts and re-upload.",
            )

        detected_format = cls.verify_magic_bytes(file_bytes, raw_name)
        page_count = 1
        if detected_format == "pdf":
            pdf_info = cls.validate_pdf_safety(file_bytes, max_pages=max_pages)
            page_count = pdf_info["page_count"]

        # Pre-flight disk check (require min_free_disk_mb + 2x upload size headroom)
        needed_mb = max(float(min_free_disk_mb), size_mb * 2.0)
        disk_info = cls.validate_disk_space(
            target_path=target_dir,
            required_mb=needed_mb,
            disk_usage_fn=disk_usage_fn,
        )

        return {
            "ok": True,
            "safe_stem": safe_stem,
            "format": detected_format,
            "size_mb": round(size_mb, 2),
            "page_count": page_count,
            "available_disk_mb": disk_info["available_mb"],
        }
