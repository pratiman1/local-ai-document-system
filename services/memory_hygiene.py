"""
services/memory_hygiene.py
--------------------------
Returns memory to the operating system after a conversion and drops file bytes that are safely on disk.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path
from typing import Any, Dict

from services.hardware_accelerator import safe_empty_device_cache


def release_process_memory() -> None:
    """Collects garbage, then asks glibc to hand freed heap pages back (it otherwise keeps them)."""
    safe_empty_device_cache()
    if not sys.platform.startswith("linux"):
        return
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass  # musl and other C libraries have no malloc_trim


def _is_on_disk(path: Any, data: Any) -> bool:
    if not path or not isinstance(data, (bytes, bytearray)):
        return False
    try:
        return Path(str(path)).stat().st_size == len(data)
    except OSError:
        return False


def _without_artifact_bytes(bundle: Dict[str, Any]) -> Dict[str, Any]:
    artifact = bundle.get("exact_copy_artifact")
    if not isinstance(artifact, dict) or not _is_on_disk(artifact.get("path"), artifact.get("bytes")):
        return bundle
    return {**bundle, "exact_copy_artifact": {k: v for k, v in artifact.items() if k != "bytes"}}


def without_bytes_saved_on_disk(bundle: Any) -> Any:
    """
    Copies a result bundle without the file bytes that can be read back from their saved path.
    Page text stays, and bytes with no matching file on disk stay. The given bundle is not modified,
    because an open browser session may still be using it.
    """
    if not isinstance(bundle, dict):
        return bundle
    slim = _without_artifact_bytes(bundle)
    languages = slim.get("languages")
    if isinstance(languages, dict):
        slim = {
            **slim,
            "languages": {
                code: _without_artifact_bytes(lang) if isinstance(lang, dict) else lang
                for code, lang in languages.items()
            },
        }
    # `input_pdf_path` holds the upload itself only for PDFs; other formats are converted first.
    if str(slim.get("original_filename") or "").lower().endswith(".pdf") and _is_on_disk(
        slim.get("input_pdf_path"), slim.get("original_upload_bytes")
    ):
        slim = {k: v for k, v in slim.items() if k != "original_upload_bytes"}
    return slim
