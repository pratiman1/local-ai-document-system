"""
services/file_naming.py
-----------------------
Single Source of Truth for KLINGUA AI Global-Standard Output File Naming Convention.

Standard Pattern (ISO 639-1 / BCP-47 + ISO 8601 + DAM Delimiter Convention + POSIX/S3-Safe):
    `<TitleSlug>_<SRC>-to-<TGT>_<StageOrMode>_<YYYYMMDD>_v<N>.<ext>`

Example:
    `Bhagavad-Gita_EN-to-HI_HUMAN-CERTIFIED_20261213_v1.pdf`

Guarantees:
- Hyphens (`-`) separate words inside `<TitleSlug>`; underscores (`_`) separate metadata fields.
- Uppercase ISO 639-1 / BCP-47 language codes (`EN`, `HI`, `MR`, `BN`, `TA`, `TE`, `UR`, ...).
- Lexicographically sortable ISO 8601 date stamp (`YYYYMMDD`).
- Strictly ASCII/POSIX/Windows/S3-safe (no spaces, no `%20`, no reserved Windows names).
- Deterministic length cap (`<= 96 chars` standard, `<= 45 chars` for court eFiling 3.0).
- Round-trip parser (`parse_standard_filename`) so UI tables can display clean visual badges.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from services.book_quality_state import open_page_numbers

# Complete ISO 639-1 / BCP-47 mapping for all 22 scheduled Indian languages + world languages
ISO_LANG_MAP: Dict[str, str] = {
    "eng": "EN",
    "hin": "HI",
    "mar": "MR",
    "ben": "BN",
    "tam": "TA",
    "tel": "TE",
    "kan": "KN",
    "mal": "ML",
    "guj": "GU",
    "pan": "PA",
    "ori": "OR",
    "asm": "AS",
    "urd": "UR",
    "san": "SA",
    "nep": "NE",
    "kas": "KS",
    "kok": "KOK",
    "mai": "MAI",
    "mni": "MNI",
    "sat": "SAT",
    "snd": "SD",
    "doi": "DOI",
    "brx": "BRX",
    "ara": "AR",
    "fra": "FR",
    "deu": "DE",
    "spa": "ES",
    "por": "PT",
    "rus": "RU",
    "zho": "ZH",
    "jpn": "JA",
    "kor": "KO",
}

_WINDOWS_RESERVED = frozenset({
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
})

_VALID_STAGES = frozenset({
    "EXACT-DRAFT",
    "DRAFT",
    "PROOFREAD",
    "HUMAN-CERTIFIED",
    "EPUB3-FINAL",
    "BILINGUAL-EPUB3",
    "BILINGUAL-QA",
    "FLIPBOOK",
    "THEMED-BOOK",
    "TRUE-COPY",
})

_STD_NAME_RE = re.compile(
    r"^(?P<title>[A-Za-z0-9-]+)_(?P<src>[A-Z]{2,3})-to-(?P<tgt>[A-Z]{2,3})_"
    r"(?P<stage>[A-Z0-9-]+)_(?P<date>\d{8})(?:_v(?P<ver>\d+))?\.(?P<ext>[a-z0-9]+)$"
)


def to_iso_lang_tag(lang_code: str, default: str = "EN") -> str:
    raw = (lang_code or "").strip().lower()
    if not raw:
        return default
    if raw in ISO_LANG_MAP:
        return ISO_LANG_MAP[raw]
    # Already a 2-3 letter ISO code
    clean = re.sub(r"[^a-z]", "", raw)
    if clean in ISO_LANG_MAP:
        return ISO_LANG_MAP[clean]
    if 2 <= len(clean) <= 3:
        return clean.upper()
    return default


_EXISTING_STD_TAIL_RE = re.compile(
    r"(?:[-_]+[A-Za-z]{2,3}-to-[A-Za-z]{2,3}[-_]+[A-Za-z0-9-]+[-_]+\d{8}(?:[-_]+v\d*)?)+$",
    re.IGNORECASE,
)
_EXISTING_LEGACY_TAIL_RE = re.compile(
    r"(?:_(?:hin|tel|tam|ben|mar|guj|kan|mal|pan|ori|asm|urd|san|nep|eng)_(?:seamless|editable|precision_layout|themed))+$",
    re.IGNORECASE,
)


def sanitize_title_slug(title_or_stem: str, *, max_len: int = 42) -> str:
    """
    Converts any book title or filename stem into a clean, readable Title-Case hyphenated
    ASCII slug (`My-Book-Title`) safe across Windows, macOS, Linux, S3, and court portals.
    Strips any already-appended KLINGUA export suffix so re-saving never compounds tails.
    """
    raw = str(title_or_stem or "").strip()
    # Strip trailing extension if someone passed a full filename
    if "." in raw and Path(raw).suffix.lower() in {
        ".pdf", ".docx", ".pptx", ".xlsx", ".epub", ".html", ".htm", ".txt", ".md", ".png", ".jpg", ".jpeg", ".json"
    }:
        raw = Path(raw).stem
    raw = _EXISTING_STD_TAIL_RE.sub("", raw).strip("._- ")
    raw = _EXISTING_LEGACY_TAIL_RE.sub("", raw).strip("._- ")

    # Normalize Unicode to ASCII where possible
    norm = unicodedata.normalize("NFKD", raw).encode("ascii", "ignore").decode("ascii")
    # Split on underscores, whitespace, or non-alphanumerics
    tokens = [t for t in re.split(r"[^A-Za-z0-9]+", norm) if t]
    if not tokens:
        slug = "KLINGUA-Document"
    else:
        # Preserve acronyms (e.g., FIR, PDF, AI), Title-Case normal words
        formatted = [t if (t.isupper() and len(t) <= 5) else (t[0].upper() + t[1:]) for t in tokens]
        slug = "-".join(formatted)

    if len(slug) > max_len:
        slug = slug[:max_len].rstrip("-")
    if not slug or slug.upper() in _WINDOWS_RESERVED:
        slug = f"Doc-{slug or 'File'}"
    return slug


def normalize_stage_token(stage: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9-]+", "-", str(stage or "").strip().upper()).strip("-")
    if not clean:
        return "EXACT-DRAFT"
    return clean[:24]


def resolve_stage_token(
    bundle: Optional[Dict[str, Any]] = None,
    *,
    is_bilingual: bool = False,
    is_epub3: bool = False,
    is_flipbook: bool = False,
    is_themed: bool = False,
    is_exact: bool = False,
) -> str:
    """Deterministically resolves the self-describing quality/workflow stage badge for a bundle."""
    if is_flipbook:
        return "FLIPBOOK"
    if is_themed:
        return "THEMED-BOOK"
    if is_bilingual and is_epub3:
        return "BILINGUAL-EPUB3"
    if is_epub3:
        return "EPUB3-FINAL"
    if is_bilingual:
        return "BILINGUAL-QA"

    b = bundle or {}
    bm = b.get("benchmark_report")
    has_open_pages = bool(open_page_numbers(b.get("pages") or []))
    if isinstance(bm, dict) and bm.get("passed") and not has_open_pages:
        return "HUMAN-CERTIFIED"
    if not has_open_pages and b.get("step_human_polished") and b.get("step_grammar_checked") and b.get("step_aligned_to_input"):
        return "HUMAN-CERTIFIED"
    if b.get("proofreading_complete") or b.get("step_aligned_to_input") or b.get("step_grammar_checked"):
        return "PROOFREAD"
    if is_exact:
        return "EXACT-DRAFT"
    return "EXACT-DRAFT"


def build_standard_output_filename(
    title_or_stem: str,
    *,
    source_lang: str = "eng",
    target_lang: str = "hin",
    stage: str = "EXACT-DRAFT",
    ext: str = "pdf",
    version: int = 1,
    date_str: Optional[str] = None,
    efiling_strict: bool = False,
) -> str:
    """
    Constructs a global-standard, self-describing output filename:
        `<TitleSlug>_<SRC>-to-<TGT>_<Stage>_<YYYYMMDD>_v<N>.<ext>`

    In `efiling_strict=True` mode, strictly guarantees `len(filename) <= 45` chars
    for Indian eFiling 3.0 District & High Court compliance.
    """
    clean_ext = re.sub(r"[^a-z0-9]", "", str(ext or "pdf").lower().lstrip(".")) or "pdf"
    src_iso = to_iso_lang_tag(source_lang, default="EN")
    tgt_iso = to_iso_lang_tag(target_lang, default="HI")
    stg = normalize_stage_token(stage)
    dt = re.sub(r"[^0-9]", "", str(date_str or ""))[:8]
    if len(dt) != 8:
        dt = datetime.now(timezone.utc).strftime("%Y%m%d")
    ver = max(1, int(version or 1))

    if efiling_strict:
        # eFiling 3.0 requires <= 45 chars total (omit _vN if tight, cap title slug dynamically)
        suffix = f"_{src_iso}-to-{tgt_iso}_{stg[:10]}_{dt}.{clean_ext}"
        max_title = max(4, 45 - len(suffix))
        title_slug = sanitize_title_slug(title_or_stem, max_len=max_title)
        fname = f"{title_slug}{suffix}"
        if len(fname) > 45:
            # Ultra-compact fallback guaranteed <= 45 chars
            short_suf = f"_{src_iso}-{tgt_iso}_{dt}.{clean_ext}"
            title_slug = sanitize_title_slug(title_or_stem, max_len=max(4, 45 - len(short_suf)))
            fname = f"{title_slug}{short_suf}"
        return fname

    suffix = f"_{src_iso}-to-{tgt_iso}_{stg}_{dt}_v{ver}.{clean_ext}"
    max_title = max(8, 96 - len(suffix))
    title_slug = sanitize_title_slug(title_or_stem, max_len=max_title)
    return f"{title_slug}{suffix}"


def parse_standard_filename(filename: str) -> Dict[str, Any]:
    """
    Parses a KLINGUA AI standard filename back into structured metadata for clean UI pills.
    Gracefully handles legacy filenames (`is_standard=False`).
    """
    base = Path(str(filename or "")).name
    m = _STD_NAME_RE.match(base)
    if not m:
        p = Path(base)
        return {
            "filename": base,
            "is_standard": False,
            "title_display": p.stem.replace("_", " ").replace("-", " ").strip() or base,
            "source_code": "",
            "target_code": "",
            "stage": "",
            "date_iso": "",
            "version": 1,
            "ext": p.suffix.lstrip(".").lower(),
        }
    dt = m.group("date")
    return {
        "filename": base,
        "is_standard": True,
        "title_display": m.group("title").replace("-", " "),
        "source_code": m.group("src"),
        "target_code": m.group("tgt"),
        "stage": m.group("stage"),
        "date_iso": f"{dt[:4]}-{dt[4:6]}-{dt[6:8]}",
        "version": int(m.group("ver") or 1),
        "ext": m.group("ext"),
    }
