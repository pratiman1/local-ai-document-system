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

import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from services.file_naming import ISO_LANG_MAP, parse_standard_filename, sanitize_title_slug

_DOWNLOADABLE_EXTS = frozenset({
    ".pdf", ".docx", ".pptx", ".xlsx", ".html", ".epub", ".jpg", ".jpeg", ".png", ".txt", ".md",
})
_PRIMARY_BOOK_EXTS = frozenset({".pdf", ".docx", ".epub", ".pptx", ".html"})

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
    "nep": "Nepali (NEP)",
    "eng": "English (ENG)",
}

_ISO_TO_LANG3: Dict[str, str] = {iso.lower(): code3 for code3, iso in ISO_LANG_MAP.items()}
_STAGE_PRIORITY: Dict[str, int] = {
    "HUMAN-CERTIFIED": 5,
    "PROOFREAD": 4,
    "EPUB3-FINAL": 4,
    "TRUE-COPY": 4,
    "EXACT-DRAFT": 3,
    "THEMED-BOOK": 2,
    "DRAFT": 1,
}


def _resolve_display_zoneinfo():
    tz_name = (os.environ.get("LOCALAI_DISPLAY_TZ") or os.environ.get("TZ") or "Asia/Kolkata").strip() or "Asia/Kolkata"
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo(tz_name)
    except Exception:
        from datetime import timedelta, timezone
        return timezone(timedelta(hours=5, minutes=30), name="IST")


def format_iso_timestamp_ist(raw_iso: Any) -> str:
    """
    Converts a UTC/ISO-8601 database timestamp (e.g. `2026-12-19T07:25:31+00:00` or naive UTC)
    into `Asia/Kolkata` (`IST`) human-readable format (`19 Dec 2026 · 12:55 PM IST`).
    """
    s = str(raw_iso or "").strip()
    if not s:
        return ""
    try:
        from datetime import timezone
        norm = s[:-1] + "+00:00" if s.endswith("Z") else s
        dt = datetime.fromisoformat(norm)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        local_dt = dt.astimezone(_resolve_display_zoneinfo())
        tz_abbr = local_dt.tzname() or "IST"
        return f"{local_dt.strftime('%d %b %Y · %I:%M %p')} {tz_abbr}"
    except Exception:
        return s[:19].replace("T", " ")


def format_human_timestamp(mtime: float, *, now_ts: Optional[float] = None) -> Dict[str, Any]:
    """Formats a UNIX timestamp into clear Asia/Kolkata (IST) date/time + relative age + `is_new` (<24h)."""
    now = float(now_ts) if now_ts is not None else time.time()
    age_s = max(0.0, now - float(mtime))
    dt = datetime.fromtimestamp(float(mtime), tz=_resolve_display_zoneinfo())
    tz_abbr = dt.tzname() or "IST"
    abs_str = f"{dt.strftime('%d %b %Y · %I:%M %p')} {tz_abbr}"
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
    parsed = parse_standard_filename(fpath.name)
    if parsed.get("is_standard"):
        tgt_raw = str(parsed.get("target_code") or "").strip().lower()
        if tgt_raw in _LANG_LABELS:
            return tgt_raw
        if tgt_raw in _ISO_TO_LANG3:
            return _ISO_TO_LANG3[tgt_raw]
    low = fpath.name.lower()
    m_to = re.search(r"_[a-z]{2,3}-to-([a-z]{2,3})_", low)
    if m_to:
        tok = m_to.group(1)
        if tok in _LANG_LABELS:
            return tok
        if tok in _ISO_TO_LANG3:
            return _ISO_TO_LANG3[tok]
    for code in _LANG_LABELS:
        if f"-to-{code}" in low or f"_{code}_" in low or low.endswith(f"_{code}{fpath.suffix.lower()}"):
            return code
    return ""


def _canonical_book_key(book_ctx: str, filename: str) -> str:
    slug_ctx = sanitize_title_slug(book_ctx, max_len=64).lower()
    if slug_ctx and slug_ctx != "klingua-document":
        return slug_ctx
    return sanitize_title_slug(Path(filename).stem, max_len=64).lower()


def _stage_rank_for_file(filename: str) -> int:
    parsed = parse_standard_filename(filename)
    if parsed.get("is_standard"):
        return _STAGE_PRIORITY.get(str(parsed.get("stage") or "").upper(), 2)
    low = filename.lower()
    if "certified" in low:
        return 5
    if "proofread" in low or "edited" in low or "final" in low:
        return 4
    if "exact-draft" in low:
        return 3
    if "seamless" in low:
        return 2
    return 1


def build_recent_converted_books_feed(
    grouped_books: Mapping[str, Sequence[Path]],
    *,
    now_ts: Optional[float] = None,
    limit: int = 12,
) -> List[Dict[str, Any]]:
    """
    Flattens `grouped_books` (from `list_saved_book_files`) into a clean, deduplicated,
    newest-first list of canonical converted deliverables (1 newest/highest-stage entry per
    `(book, language, format)` and excluding auxiliary `_BILINGUAL-QA` sidecars when a
    primary deliverable already exists for that book + language).
    """
    raw_items: List[Dict[str, Any]] = []
    seen_paths: set[str] = set()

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
            b_key = _canonical_book_key(ctx_clean, p.name)
            raw_items.append({
                "path": p,
                "path_str": p_str,
                "filename": p.name,
                "book_context": ctx_clean,
                "_book_key": b_key,
                "_stage_rank": _stage_rank_for_file(p.name),
                "_is_qa_sidecar": (ext == ".xlsx" and "bilingual-qa" in p.name.lower()),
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

    has_primary_for_edition = {
        (it["_book_key"], it["lang_code"])
        for it in raw_items
        if it["ext"] in _PRIMARY_BOOK_EXTS and not it["_is_qa_sidecar"]
    }

    best_by_key: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for it in raw_items:
        if it["_is_qa_sidecar"] and (it["_book_key"], it["lang_code"]) in has_primary_for_edition:
            continue
        dedup_key = (it["_book_key"], it["lang_code"] or it["filename"].lower(), it["ext"])
        cur = best_by_key.get(dedup_key)
        # Prefer higher certification stage first, then newest mtime; penalize double-suffixed drafts
        is_double = it["filename"].lower().count("-to-") >= 2
        cand_score = (0 if is_double else 1, int(it["_stage_rank"]), float(it["mtime"]))
        if cur is None:
            it["_score"] = cand_score
            best_by_key[dedup_key] = it
        else:
            if cand_score > cur["_score"]:
                it["_score"] = cand_score
                best_by_key[dedup_key] = it

    items: List[Dict[str, Any]] = []
    for it in best_by_key.values():
        clean_it = {k: v for k, v in it.items() if not k.startswith("_")}
        items.append(clean_it)

    items.sort(key=lambda it: float(it["mtime"]), reverse=True)
    return items[: max(1, int(limit))]
