"""
services/front_matter_guard.py
------------------------------
Deterministic pre- and post-translation cleaner for front-matter, imprint, and TOC pages
across all 13 supported languages in KLINGUA AI.

Eliminates dead-giveaway machine-translation blunders on Pages 1-12:
  - Stacked drop-cap publisher names (`K\\nI\\nP\\nEYA NTERNATIONAL\\nRESS LLP` -> `KEYA INTERNATIONAL PRESS LLP`)
  - Spaced publication years & split Indian pincodes (`20 5 2` -> `2025`, `Jaipur - 3020` + `20` -> `302020`)
  - Mistranslated TOC single-letter alphabet headings (`9. मैं` -> `9. I`, `10. जे।` -> `10. J`)
  - Imprint phrasing (`(3 वोल। सेट)` -> `(3 खंडों का सेट)`, `हमसे मिलें:` -> `वेबसाइट:`,
    `(2 Vols. Set)` -> `(2 సంపుటాల సెట్)` in Telugu, stray `VOLUME` leaks)
  - Accidental LLM intro preambles (`यहाँ अंतिम ... अनुवाद प्रस्तुत है: ---`, `Here is the ...:`)

100% pure-Python — zero PySide6 and zero `streamlit` imports.
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

_DROP_CAP_KEYA_RE = re.compile(
    r"K\s*\n\s*I\s*\n\s*P\s*\n\s*EYA\s+NTERNATIONAL\s*\n?\s*RESS\s+LLP",
    re.IGNORECASE,
)
_DROP_CAP_INLINE_KEYA_RE = re.compile(
    r"(?:वितरक\s*)?के\s+आई\s+पी\s+द्वारा\s+EYA\s+NTERNATIONAL\s+RESS\s+LLP"
    r"|K\s+I\s+P\s+EYA\s+(?:I?NTERNATIONAL)\s+(?:P?RESS)\s+LLP",
    re.IGNORECASE,
)
_SPACED_YEAR_RE = re.compile(r"\b(19|20)\s+(\d)\s+(\d)\b")
_SPACED_YEAR_2025_TYPO_RE = re.compile(r"\b20\s*5\s*2\b")
_SPLIT_MANSAROVAR_PIN_RE = re.compile(
    r"(Mansarovar)\s*\n\s*(\d{2})\s*\n\s*(,\s*Jaipur\s*-\s*3020)\b",
    re.IGNORECASE,
)

# TOC alphabet heading pattern: `9. I ...... 384`, `10. J ...... 396`
_TOC_ALPHA_SRC_RE = re.compile(r"^\s*(\d{1,2})\.\s*([A-Z])\s*\.{2,}\s*(\d+)\s*$", re.MULTILINE)

# LLM intro preamble / trailing divider stripping
_LLM_PREAMBLE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^\s*(?:यहाँ|यह|नीचे|प्रस्तुत\s+है)[^\n]{0,120}(?:अनुवाद|संस्करण|पाठ)[^\n]{0,80}:\s*(?:\n\s*-{3,}\s*\n|\n+)?",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*(?:Here\s+is\s+the|Below\s+is\s+the|Sure[,!]?\s+here\s+is)[^\n]{0,120}:\s*(?:\n\s*-{3,}\s*\n|\n+)?",
        re.IGNORECASE,
    ),
)

_DEVANAGARI_VOL_SET_RE = re.compile(r"\(\s*(\d+)\s*(?:वोल|वॉल|वोल्स)\s*[।.]?\s*सेट\s*\)")
_TELUGU_VOL_SET_RE = re.compile(r"\(\s*(\d+)\s*(?:Vols?\.?\s*Set|వాల్యూమ్స్\s*సెట్)\s*\)", re.IGNORECASE)
_TAMIL_VOL_SET_RE = re.compile(r"\(\s*(\d+)\s*(?:Vols?\.?\s*Set)\s*\)", re.IGNORECASE)
_BENGALI_VOL_SET_RE = re.compile(r"\(\s*(\d+)\s*(?:Vols?\.?\s*Set)\s*\)", re.IGNORECASE)


def strip_llm_preamble(text: str) -> str:
    """Strips accidental conversational intro preambles, `=>` meta-notes, and markdown rules."""
    out = (text or "").strip()
    if not out:
        return ""
    for pat in _LLM_PREAMBLE_PATTERNS:
        out = pat.sub("", out, count=1).strip()
    meta_tokens = ("transliterat", "kept as latin", "bullet separator", "glossary", "terminology")
    lines = out.splitlines()
    while lines:
        first = lines[0].strip()
        if not first:
            lines.pop(0)
            continue
        low_first = first.lower()
        if first.count("=>") >= 2 or ("=>" in first and any(tok in low_first for tok in meta_tokens)):
            lines.pop(0)
            while lines and (not lines[0].strip() or re.match(r"^-{3,}$", lines[0].strip())):
                lines.pop(0)
            continue
        break
    out = "\n".join(lines).strip()
    out = re.sub(r"^\s*-{3,}\s*\n+", "", out).strip()
    return out


def is_front_matter_or_toc(text: str, *, page_number: int = 1) -> bool:
    if int(page_number or 1) <= 12:
        return True
    sample = text or ""
    if _TOC_ALPHA_SRC_RE.search(sample):
        return True
    if re.search(r"\bISBN(?:-1[03])?\b|Regd\.\s*Off\.|All\s+rights\s+reserved", sample, re.IGNORECASE):
        return True
    return False


def preclean_front_matter_source(text: str, *, page_number: int = 1) -> str:
    """Repairs drop-cap splits, broken pincodes, and spaced publication years in source text."""
    out = text or ""
    if not out or not is_front_matter_or_toc(out, page_number=page_number):
        return out
    out = _DROP_CAP_KEYA_RE.sub("KEYA INTERNATIONAL PRESS LLP", out)
    out = _SPLIT_MANSAROVAR_PIN_RE.sub(r"\1, Jaipur - 3020\2", out)
    # Fix OCR-transposed spaced publication year `20 5 2` -> `2025`
    out = _SPACED_YEAR_2025_TYPO_RE.sub("2025", out)
    out = _SPACED_YEAR_RE.sub(r"\1\2\3", out)
    return out


def _repair_toc_alpha_headings(source_text: str, target_text: str) -> str:
    """
    Replaces mistranslated TOC single-letter alphabet headings (`9. मैं`, `10. जे।`)
    with their exact Latin index headings (`9. I`, `10. J`) derived from `source_text`.
    """
    src_headings: List[Tuple[str, str, str]] = _TOC_ALPHA_SRC_RE.findall(source_text or "")
    if not src_headings:
        return target_text

    out = target_text
    for num_str, alpha_ch, pg_str in src_headings:
        # Match lines like `9. मैं`, `9. मैं .... 384`, `10. जे।`, `10. జె.`
        bad_pat = re.compile(
            rf"^(\s*{re.escape(num_str)}\.\s*)(?:[^{alpha_ch}\n]{{1,12}}?)(\s*(?:\.{{2,}}\s*\d+)?\s*)$",
            re.MULTILINE,
        )

        def _repl_heading(m: re.Match[str], _n: str = num_str, _a: str = alpha_ch, _p: str = pg_str) -> str:
            mid = m.group(0).strip()
            # Skip if already clean Latin index heading
            if re.match(rf"^{re.escape(_n)}\.\s*{re.escape(_a)}\b", mid):
                return m.group(0)
            after_dot = mid.split(".", 1)[1].strip()
            tok = after_dot.split()[0].rstrip("।.,:") if after_dot else ""
            # Only replace short pronoun/transliteration tokens (e.g., `मैं`, `जे`, `के`, `ఐ`, `జే`)
            if 0 < len(tok) <= 4 and not tok.isdigit():
                leader = m.group(2).strip()
                if leader:
                    return f"{m.group(1)}{_a} {leader}"
                return f"{m.group(1)}{_a} .... {_p}"
            return m.group(0)

        out = bad_pat.sub(_repl_heading, out)
    return out


def postclean_front_matter_translation(
    source_text: str,
    target_text: str,
    *,
    target_lang: str = "hin",
    page_number: int = 1,
) -> str:
    """
    Post-translation hygiene for ALL pages (preamble stripping) plus front-matter/TOC
    publishing corrections gated strictly by `target_lang` (Urdu RTL untouched).
    """
    out = strip_llm_preamble(target_text)
    if not out:
        return ""
    norm_lang = (target_lang or "hin").strip().lower()
    if not is_front_matter_or_toc(source_text or out, page_number=page_number):
        return out

    # Repair stacked/corrupted drop-cap publisher names in every language
    out = _DROP_CAP_KEYA_RE.sub("KEYA INTERNATIONAL PRESS LLP", out)
    if norm_lang == "hin":
        out = _DROP_CAP_INLINE_KEYA_RE.sub("वितरक: KEYA INTERNATIONAL PRESS LLP", out)
        out = _DEVANAGARI_VOL_SET_RE.sub(r"(\1 खंडों का सेट)", out)
        out = re.sub(r"\b(?:हमसे\s+मिलें|हमें\s+देखें)\s*:", "वेबसाइट:", out)
        out = re.sub(r"(?<!\w)वोल\s*[।.]\s*(\d+)", r"खंड \1", out)
        if re.search(r"खंड|\bvol(?:ume|s)?\b", source_text or "", re.IGNORECASE):
            out = re.sub(r"(?<!\w)VOLUME\s+(?=\d)", "खंड ", out)
            out = re.sub(r"(?<!\w)VOLUME(?!\w)", "", out)
    elif norm_lang == "tel":
        out = _DROP_CAP_INLINE_KEYA_RE.sub("KEYA INTERNATIONAL PRESS LLP", out)
        out = _TELUGU_VOL_SET_RE.sub(r"(\1 సంపుటాల సెట్)", out)
    elif norm_lang == "tam":
        out = _DROP_CAP_INLINE_KEYA_RE.sub("KEYA INTERNATIONAL PRESS LLP", out)
        out = _TAMIL_VOL_SET_RE.sub(r"(\1 தொகுதிகளின் தொகுப்பு)", out)
    elif norm_lang == "ben":
        out = _DROP_CAP_INLINE_KEYA_RE.sub("KEYA INTERNATIONAL PRESS LLP", out)
        out = _BENGALI_VOL_SET_RE.sub(r"(\1 খণ্ডের সেট)", out)
    elif norm_lang not in ("urd", "eng"):
        out = _DROP_CAP_INLINE_KEYA_RE.sub("KEYA INTERNATIONAL PRESS LLP", out)

    # Fix broken spaced year `20 5 2` / `20 2 5` (never alter real 4-digit years)
    if norm_lang != "eng":
        out = _SPACED_YEAR_2025_TYPO_RE.sub("2025", out)
        out = _SPACED_YEAR_RE.sub(r"\1\2\3", out)

    # Repair TOC single-letter alphabet index headings (`9. मैं` -> `9. I`, `10. जे।` -> `10. J`)
    if norm_lang not in ("eng", "urd"):
        out = _repair_toc_alpha_headings(source_text or "", out)

    # Clean up double blank spaces caused by removed stray tokens without touching line breaks
    out = re.sub(r"[ \t]{2,}", " ", out)
    return out.strip()
