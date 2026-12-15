"""
services/book_library_spotlight.py
----------------------------------
Builds the "🆕 Recently Converted Books (Newest First)" feed for Book Library
with clear human-readable timestamps (`15 Dec 2026 · 04:32 PM (2 min ago)`),
`🆕 NEW` badges (< 24h), format & language pills, and excludes raw `source/`
originals and internal `.json` / `.prepared_exports` cache files.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

_DOWNLOADABLE_EXTS = frozenset({
    ".pdf", ".docx", ".pptx", ".xlsx", ".html", ".epub", ".jpg", ".jpeg", ".png", ".txt", ".md",
})

_LANG_LABELS: Dict[str, str] = {
    "hin": "Hindi (HIN)",
    "mar": "Marathi (MAR)",
    "ben": "Bengali (BEN)",
    "tam": "Tamil (TAM)",
    "tel": "Telugu (TEL)",
    "kan": "Kannada (KAN)",
    "mal": "Malayalam (MAL)",
    "guj": "Gujarati (GUJ)",
    "pan": "Punjabi (PAN)",
    "ori": "Odia (ORI)",
    "asm": "Assamese (ASM)",
    "urd": "Urdu (URD)",
    "san": "Sanskrit (SAN)",
    "eng": "English (ENG)",
}


def format_human_timestamp(mtime: float, *, now_ts: Optional[float] = None) -> Dict[str, Any]:
    """Formats a UNIX timestamp into clear local date/time + relative age + `is_new` (<24h)."""
    now = float(now_ts) if now_ts is not None else time.time()
    age_s = max(0.0, now - float(mtime))
    dt = datetime.fromtimestamp(float(mtime))
    abs_str = dt.strftime("%d %b %Y · %I:%M %p")
    if age_s < 60:
        rel = "just now"
    elif age_s < 3600:
        rel = f"{int(age_s // 60)} min ago"
    elif age_s < 86400:
        hrs = int(age_s // 3600)
        rel = f"{hrs} hr{'s' if hrs != 1 else ''} ago"
    else:
        days = int(age_s // 86400)
        rel = f"{days} day{'s' if days != 1 else ''} ago"
    return {
        "formatted": f"{abs_str} ({rel})",
        "date_time": abs_str,
        "relative": rel,
        "age_seconds": age_s,
        "is_new": age_s < 86400.0,
    }


def _infer_lang_code_from_path(fpath: Path) -> str:
    parent = fpath.parent.name.strip().lower()
    if parent in _LANG_LABELS:
        return parent
    low = fpath.name.lower()
    for code in _LANG_LABELS:
        if f"-to-{code}" in low or f"_{code}_" in low or low.endswith(f"_{code}{fpath.suffix.lower()}"):
            return code
    return ""


def build_recent_converted_books_feed(
    grouped_books: Mapping[str, Sequence[Path]],
    *,
    now_ts: Optional[float] = None,
    limit: int = 12,
) -> List[Dict[str, Any]]:
    """
    Flattens `grouped_books` (from `list_saved_book_files`) into a clean, newest-first
    list of converted/translated deliverables ready for immediate 1-click Preview & Download.
    """
    items: List[Dict[str, Any]] = []
    seen_paths: set = set()

    for book_ctx, files in (grouped_books or {}).items():
        ctx_clean = str(book_ctx or "my_book").strip()
        if ctx_clean.lower() in ("source", ".trash", ".prepared_exports"):
            continue
        for raw_p in (files or []):
            p = Path(raw_p)
            if not p.is_file():
                continue
            p_str = str(p)
            if p_str in seen_paths:
                continue
            parts_low = {part.lower() for part in p.parts}
            if "source" in parts_low or ".trash" in parts_low or ".prepared_exports" in parts_low:
                continue
            ext = p.suffix.lower()
            if ext not in _DOWNLOADABLE_EXTS:
                continue
            seen_paths.add(p_str)
            try:
                st = p.stat()
                mtime = float(st.st_mtime)
                size_bytes = int(st.st_size)
            except OSError:
                continue
            ts_info = format_human_timestamp(mtime, now_ts=now_ts)
            lang_code = _infer_lang_code_from_path(p)
            items.append({
                "path": p,
                "path_str": p_str,
                "filename": p.name,
                "book_context": ctx_clean,
                "ext": ext,
                "format_badge": ext.lstrip(".").upper(),
                "lang_code": lang_code,
                "lang_label": _LANG_LABELS.get(lang_code, lang_code.upper() if lang_code else "Converted"),
                "size_bytes": size_bytes,
                "size_kb": round(size_bytes / 1024.0, 1),
                "mtime": mtime,
                "timestamp_label": ts_info["formatted"],
                "date_time": ts_info["date_time"],
                "relative_age": ts_info["relative"],
                "is_new": ts_info["is_new"],
            })

    items.sort(key=lambda it: float(it["mtime"]), reverse=True)
    return items[: max(1, int(limit))]
