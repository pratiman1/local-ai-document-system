"""
Records written before the server moved to an unprivileged user still hold absolute paths under
/root, which the app may no longer open. They are translated to today's storage folder when read;
the stored records are left as they are.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict

_LEGACY_APP = "/root/local-ai-document-system"
# The old app reached one storage folder by several names: shared/, a top-level link, and release links.
_LEGACY_STORAGE_RE = re.compile(re.escape(_LEGACY_APP) + r"/(?:shared/|current/|releases/[^/\"\\]+/)?storage(?![\w.-])")


def _current_storage_root() -> str:
    from services.storage_manager import get_default_storage_root

    configured = os.environ.get("LOCALAI_STORAGE_ROOT", "").strip()
    return (Path(configured) if configured else get_default_storage_root()).resolve().as_posix()


def rebase_stored_paths(record: Dict[str, Any]) -> Dict[str, Any]:
    """Rewrites legacy storage paths in the text values of one record (JSON columns included)."""
    stale = [k for k, v in record.items() if isinstance(v, str) and _LEGACY_APP in v]
    if stale:
        current = _current_storage_root()
        for key in stale:
            record[key] = _LEGACY_STORAGE_RE.sub(lambda _m: current, record[key])
    return record
