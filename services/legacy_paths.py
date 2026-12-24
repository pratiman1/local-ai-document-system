"""
Records written before the server moved to an unprivileged user still hold absolute paths under
/root, which the app may no longer open. They are translated to today's storage folder when read;
the stored records are left as they are.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

LEGACY_STORAGE_ROOT = "/root/local-ai-document-system/shared/storage"


def _current_storage_root() -> str:
    from services.storage_manager import get_default_storage_root

    configured = os.environ.get("LOCALAI_STORAGE_ROOT", "").strip()
    return (Path(configured) if configured else get_default_storage_root()).resolve().as_posix()


def rebase_stored_paths(record: Dict[str, Any]) -> Dict[str, Any]:
    """Rewrites legacy storage paths in the text values of one record (JSON columns included)."""
    stale = [k for k, v in record.items() if isinstance(v, str) and LEGACY_STORAGE_ROOT in v]
    if stale:
        current = _current_storage_root()
        for key in stale:
            record[key] = record[key].replace(LEGACY_STORAGE_ROOT, current)
    return record
