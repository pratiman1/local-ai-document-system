"""Per-document page limit of a server. Only applies where `LOCALAI_MAX_PAGES` is set (the NyayaFlow server)."""

from __future__ import annotations

import os
from typing import Any, Callable, List, Optional


def upload_page_limit() -> Optional[int]:
    raw = os.environ.get("LOCALAI_MAX_PAGES", "").strip()
    return int(raw) if raw.isdigit() and int(raw) > 0 else None


def split_by_page_limit(files: List[Any], limit: int, scan: Callable[[bytes, str], Any]) -> tuple:
    """`(allowed, [(name, pages), ...])`. A file whose pages cannot be counted is not allowed."""
    allowed, refused = [], []
    for f in files:
        try:
            pages = int(scan(f.getvalue(), f.name)["page_count"])
        except Exception:
            pages = 0
        if 0 < pages <= limit:
            allowed.append(f)
        else:
            refused.append((f.name, pages))
    return allowed, refused
