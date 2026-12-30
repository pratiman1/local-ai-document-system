"""
translation/script_guard.py
---------------------------
Phase 16: Target-Script Verification Guard.

Prevents silent untranslated fallbacks (such as English text with Hindi `।` dandas)
by verifying that translated output for non-Latin target languages contains genuine
Unicode letters in the expected target script range (excluding punctuation like `।`/`॥`).

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Callable, Dict, List, Optional, Tuple

from services.pipeline_controller import JobCancelledByUser

# Unicode letter ranges for non-Latin target scripts: (script_name, ((lo, hi), ...))
_TARGET_SCRIPT_RANGES: Dict[str, Tuple[str, Tuple[Tuple[int, int], ...]]] = {
    "hin": ("Devanagari", ((0x0900, 0x097F),)),
    "mar": ("Devanagari", ((0x0900, 0x097F),)),
    "nep": ("Devanagari", ((0x0900, 0x097F),)),
    "san": ("Devanagari", ((0x0900, 0x097F),)),
    "mai": ("Devanagari", ((0x0900, 0x097F),)),
    "kok": ("Devanagari", ((0x0900, 0x097F),)),
    "doi": ("Devanagari", ((0x0900, 0x097F),)),
    "brx": ("Devanagari", ((0x0900, 0x097F),)),
    "tam": ("Tamil", ((0x0B80, 0x0BFF),)),
    "tel": ("Telugu", ((0x0C00, 0x0C7F),)),
    "ben": ("Bengali", ((0x0980, 0x09FF),)),
    "asm": ("Bengali", ((0x0980, 0x09FF),)),
    "mal": ("Malayalam", ((0x0D00, 0x0D7F),)),
    "kan": ("Kannada", ((0x0C80, 0x0CFF),)),
    "guj": ("Gujarati", ((0x0A80, 0x0AFF),)),
    "pan": ("Gurmukhi", ((0x0A00, 0x0A7F),)),
    "ori": ("Odia", ((0x0B00, 0x0B7F),)),
    "ara": ("Arabic/Urdu", ((0x0600, 0x06FF), (0x0750, 0x077F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF))),
    "urd": ("Arabic/Urdu", ((0x0600, 0x06FF), (0x0750, 0x077F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF))),
    "kas": ("Arabic/Urdu", ((0x0600, 0x06FF), (0x0750, 0x077F))),
    "snd": ("Arabic/Urdu", ((0x0600, 0x06FF), (0x0750, 0x077F))),
    "zho": ("CJK", ((0x4E00, 0x9FFF), (0x3400, 0x4DBF))),
}

# Punctuation inside Indic blocks that must NOT count as target-script letters (e.g. danda `।`, double danda `॥`)
_EXCLUDED_PUNCT_CPS = {0x0964, 0x0965}


def _norm_lang(code: str) -> str:
    raw = (code or "").strip().lower().split("_")[0].split("-")[0]
    aliases = {
        "hi": "hin", "hindi": "hin",
        "mr": "mar", "marathi": "mar",
        "ta": "tam", "tamil": "tam",
        "te": "tel", "telugu": "tel",
        "bn": "ben", "bengali": "ben",
        "ml": "mal", "malayalam": "mal",
        "kn": "kan", "kannada": "kan",
        "gu": "guj", "gujarati": "guj",
        "pa": "pan", "punjabi": "pan",
        "or": "ori", "odia": "ori",
        "ur": "urd", "urdu": "urd",
        "ar": "ara", "arabic": "ara",
        "en": "eng", "english": "eng",
        "zh": "zho", "chinese": "zho",
    }
    return aliases.get(raw, raw)


def _in_ranges(cp: int, ranges: Tuple[Tuple[int, int], ...]) -> bool:
    for lo, hi in ranges:
        if lo <= cp <= hi:
            return True
    return False


def verify_target_script(
    source_text: str,
    translated_text: str,
    source_lang: str,
    target_lang: str,
    *,
    min_ratio: float = 0.25,
) -> Dict[str, Any]:
    """
    Verifies that `translated_text` is genuinely written in `target_lang`'s Unicode script
    when `source_lang != target_lang` and `target_lang` uses a non-Latin script.

    Returns:
        {
            "ok": bool,
            "target_script": str,
            "target_letter_count": int,
            "total_letter_count": int,
            "target_letter_ratio": float,
            "reason": str,
        }
    """
    src_code = _norm_lang(source_lang)
    tgt_code = _norm_lang(target_lang)

    if not (source_text or "").strip():
        return {
            "ok": True,
            "target_script": "none",
            "target_letter_count": 0,
            "total_letter_count": 0,
            "target_letter_ratio": 1.0,
            "reason": "",
        }

    if src_code == tgt_code:
        return {
            "ok": True,
            "target_script": "same_language",
            "target_letter_count": 0,
            "total_letter_count": 0,
            "target_letter_ratio": 1.0,
            "reason": "",
        }

    spec = _TARGET_SCRIPT_RANGES.get(tgt_code)
    if spec is None:
        # Latin-script target (eng, spa, fra, etc.) — check non-empty output
        if not (translated_text or "").strip():
            return {
                "ok": False,
                "target_script": "Latin",
                "target_letter_count": 0,
                "total_letter_count": 0,
                "target_letter_ratio": 0.0,
                "reason": f"Empty translation output for {src_code} -> {tgt_code}.",
            }
        return {
            "ok": True,
            "target_script": "Latin",
            "target_letter_count": sum(1 for ch in translated_text if ch.isalpha()),
            "total_letter_count": sum(1 for ch in translated_text if ch.isalpha()),
            "target_letter_ratio": 1.0,
            "reason": "",
        }

    script_name, ranges = spec
    src_letters = [ch for ch in (source_text or "") if ch.isalpha()]
    if len(src_letters) < 4:
        # Purely numeric / symbol / tiny token — skip strict ratio
        return {
            "ok": True,
            "target_script": script_name,
            "target_letter_count": 0,
            "total_letter_count": 0,
            "target_letter_ratio": 1.0,
            "reason": "",
        }

    out_text = (translated_text or "").strip()
    if not out_text:
        return {
            "ok": False,
            "target_script": script_name,
            "target_letter_count": 0,
            "total_letter_count": 0,
            "target_letter_ratio": 0.0,
            "reason": f"Output is empty; expected {script_name} ({tgt_code}) translation.",
        }

    # Strip protected scientific terms, acronyms (DNA, mRNA, ATP, NaOH, 2-AP, E. coli),
    # URLs, emails, and citations before counting Latin vs. target-script letters so
    # scientific Hindi sentences pass purity checks while real untranslated English is blocked.
    from translation.token_masker import mask_non_translatable_tokens
    masked_out, _ = mask_non_translatable_tokens(out_text)
    eval_text = re.sub(r"⟦#\d{3}#⟧|⟦T\d{3}⟧", " ", masked_out)

    total_letters = 0
    target_letters = 0
    for ch in eval_text:
        cp = ord(ch)
        if cp in _EXCLUDED_PUNCT_CPS:
            continue
        if ch.isalpha():
            total_letters += 1
            if _in_ranges(cp, ranges):
                target_letters += 1

    if total_letters == 0:
        return {
            "ok": False,
            "target_script": script_name,
            "target_letter_count": 0,
            "total_letter_count": 0,
            "target_letter_ratio": 0.0,
            "reason": f"Output contains no alphabetic characters in {script_name} ({tgt_code}).",
        }

    ratio = round(target_letters / float(total_letters), 4)
    if ratio < float(min_ratio):
        return {
            "ok": False,
            "target_script": script_name,
            "target_letter_count": target_letters,
            "total_letter_count": total_letters,
            "target_letter_ratio": ratio,
            "reason": (
                f"Output is not in target script {script_name} ({tgt_code}): "
                f"only {ratio * 100:.1f}% ({target_letters}/{total_letters}) target-script letters "
                f"(minimum {min_ratio * 100:.0f}% required)."
            ),
        }

    return {
        "ok": True,
        "target_script": script_name,
        "target_letter_count": target_letters,
        "total_letter_count": total_letters,
        "target_letter_ratio": ratio,
        "reason": "",
    }


def score_translation_fluency(
    source_text: str,
    translated_text: str,
    source_lang: str,
    target_lang: str,
) -> Dict[str, Any]:
    """
    Phase 24: Lightweight deterministic Human-Fluency & Adequacy Quality Gate (0–100).
    Flags untranslated Latin bleed-through, repeated n-gram stutter loops, and severe
    truncation so the pipeline can automatically retry with deeper beam search.
    """
    import re
    from collections import Counter

    src = (source_text or "").strip()
    out = (translated_text or "").strip()
    if not src:
        return {"score": 100, "needs_retry": False, "issues": [], "latin_bleed_ratio": 0.0}

    issues: list[str] = []
    score = 100

    script_chk = verify_target_script(src, out, source_lang, target_lang)
    if not script_chk.get("ok", True):
        issues.append(f"script_mismatch: {script_chk.get('reason', '')}")
        score -= 55

    tgt_code = _norm_lang(target_lang)
    is_non_latin = tgt_code in _TARGET_SCRIPT_RANGES

    # 1. Detect untranslated English/Latin bleed-through inside non-Latin output
    words = [w for w in re.split(r"\s+", out) if w]
    latin_bleed_ratio = 0.0
    if is_non_latin and len(words) >= 4:
        # Exclude ALL-CAPS acronyms (e.g. FIR, IPC, BNS, PDF, AI)
        bleed_words = [
            w for w in words
            if re.fullmatch(r"[A-Za-z][a-z]{3,}[.,;:!?]?", w)
        ]
        latin_bleed_ratio = round(len(bleed_words) / float(len(words)), 3)
        if latin_bleed_ratio > 0.15:
            issues.append(f"latin_bleed_through ({latin_bleed_ratio * 100:.1f}% untranslated words)")
            score -= min(35, int(latin_bleed_ratio * 100))

    # 2. Detect NMT stutter / repeated 3-gram loops
    if len(words) >= 9:
        trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
        most_common_tg, tg_count = Counter(trigrams).most_common(1)[0]
        if tg_count >= 3:
            issues.append(f"ngram_repetition ('{' '.join(most_common_tg)}' x{tg_count})")
            score -= 30

    # 3. Detect severe truncation / under-translation on multi-word sentences
    if len(src) >= 40 and len(out) < max(10, int(len(src) * 0.25)):
        issues.append("severe_truncation")
        score -= 30

    score = max(0, min(100, score))
    return {
        "score": score,
        "needs_retry": bool(score < 72 or len(issues) > 0),
        "issues": issues,
        "latin_bleed_ratio": latin_bleed_ratio,
    }


_INDIC_ARABIC_SCRIPT_FAMILIES: Tuple[Tuple[str, Tuple[Tuple[int, int], ...]], ...] = (
    ("Devanagari", ((0x0900, 0x097F),)),
    ("Bengali", ((0x0980, 0x09FF),)),
    ("Gurmukhi", ((0x0A00, 0x0A7F),)),
    ("Gujarati", ((0x0A80, 0x0AFF),)),
    ("Odia", ((0x0B00, 0x0B7F),)),
    ("Tamil", ((0x0B80, 0x0BFF),)),
    ("Telugu", ((0x0C00, 0x0C7F),)),
    ("Kannada", ((0x0C80, 0x0CFF),)),
    ("Malayalam", ((0x0D00, 0x0D7F),)),
    ("Arabic/Urdu", ((0x0600, 0x06FF), (0x0750, 0x077F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF))),
)


def _count_script_families(text: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for ch in text or "":
        cp = ord(ch)
        if cp in _EXCLUDED_PUNCT_CPS:
            continue
        for name, ranges in _INDIC_ARABIC_SCRIPT_FAMILIES:
            if _in_ranges(cp, ranges):
                counts[name] = counts.get(name, 0) + 1
                break
    return counts


def detect_dominant_script(text: str) -> str:
    """
    Returns the dominant Indic/Arabic script name(s) found in `text`, e.g.
    'Devanagari', 'Tamil', or 'Mixed (Devanagari + Tamil)' when multiple scripts
    each exceed 15% of non-Latin characters.
    """
    counts = _count_script_families(text)
    total = sum(counts.values())
    if total == 0:
        return "Latin/Other"
    ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    significant = [name for name, cnt in ranked if cnt >= 8 and (cnt / float(total)) >= 0.15]
    if len(significant) >= 2:
        return f"Mixed ({' + '.join(significant[:3])})"
    return ranked[0][0]


def is_target_script_clean(
    text: str,
    target_lang: str,
    *,
    max_foreign_ratio: float = 0.15,
) -> bool:
    """
    Strict target-script purity guard against BOTH 100% wrong-language cache hits
    (e.g. Hindi Devanagari stored under Tamil) AND mixed-language contamination
    (e.g. Hindi + Tamil mixed in the same page or region).

    Returns False whenever foreign Indic/Arabic characters >= 8 AND either:
      - target-script characters == 0, OR
      - foreign / (target + foreign) > max_foreign_ratio (default 15%).
    """
    tgt_code = _norm_lang(target_lang)
    spec = _TARGET_SCRIPT_RANGES.get(tgt_code)
    if spec is None or not (text or "").strip():
        return True
    expected_script, _ = spec
    counts = _count_script_families(text)
    tgt_hits = counts.get(expected_script, 0)
    other_hits = sum(cnt for name, cnt in counts.items() if name != expected_script)
    if other_hits < 8:
        return True
    if tgt_hits == 0:
        return False
    foreign_ratio = other_hits / float(tgt_hits + other_hits)
    return foreign_ratio <= float(max_foreign_ratio)


# How the Unicode names of the letters begin. Signs of formulas and Greek letters belong to scientific text.
_SCRIPT_NAMES = (
    "ARABIC", "ARMENIAN", "BENGALI", "CJK", "CYRILLIC", "DEVANAGARI", "ETHIOPIC", "GEORGIAN", "GUJARATI", "GURMUKHI",
    "HALFWIDTH KATAKANA", "HANGUL", "HEBREW", "HIRAGANA", "KANNADA", "KATAKANA", "KHMER", "LAO", "MALAYALAM", "MYANMAR",
    "ORIYA", "SINHALA", "TAMIL", "TELUGU", "THAI", "TIBETAN",
)  # fmt: skip


def words_in_foreign_letters(source_text: str, translated_text: str, target_lang: str) -> List[str]:
    """
    Words with letters that are neither of the target script nor Latin nor Greek, such as a Japanese or Russian
    word that an AI model put into a Hindi sentence. Words that the source holds as well are quotations.
    """
    spec = _TARGET_SCRIPT_RANGES.get(_norm_lang(target_lang))
    if spec is None:
        return []
    in_source = set(source_text or "")

    def is_foreign(char: str) -> bool:
        if not char.isalpha() or char in in_source or _in_ranges(ord(char), spec[1]):
            return False
        return unicodedata.name(char, "").startswith(_SCRIPT_NAMES)

    words = (word.strip(".,;:!?()[]{}\"'“”‘’«»।॥۔،؛-–—") for word in (translated_text or "").split())
    return list(dict.fromkeys(word for word in words if any(map(is_foreign, word))))


_BRACKETED = re.compile(r"[ \t]*(?:\([^()\n]{8,200}\)|\[[^\[\]\n]{8,200}\])")
_NOTE_WORDS = {
    "stray", "rewrite", "rewritten", "redo", "final", "draft", "output", "translate", "translated", "translation",
    "english", "hindi", "korean", "chinese", "japanese", "arabic", "russian", "typo", "fix", "retry", "correction",
}  # fmt: skip


# `**words**`, also when the words end with a star of the source, which the model then writes as `\*`.
_BOLD = re.compile(r"(?<![^\s(\[|\"'“‘])(\*{2,3})(?=[^\s*])((?:\\\*|[^*\n])*(?:\\\*|[^\s*]))\1")
_TABLE_RULE = re.compile(r"\|[ \t]*:?-{3,}:?[ \t]*(?:\||$)", re.MULTILINE)


def has_invented_table(source_text: str, translated_text: str) -> bool:
    """True when a model wrote a Markdown table, whose rows then no longer match those of the page."""
    return bool(_TABLE_RULE.search(translated_text or "")) and not _TABLE_RULE.search(source_text or "")


_FORMULA_CODE = re.compile(r"\\[A-Za-z]{2,}|\$[^$\n]*[\\^_][^$\n]*\$|[\^_]\{")


def formula_code(source_text: str, translated_text: str) -> List[str]:
    """The LaTeX commands, such as `\\frac`, that a model wrote although the source has none. A PDF prints them as text."""
    if _FORMULA_CODE.search(source_text or ""):
        return []
    return list(dict.fromkeys(_FORMULA_CODE.findall(translated_text or "")))


def without_model_notes(source_text: str, translated_text: str) -> str:
    """
    The translation without the notes that an AI model wrote to itself, such as "(no stray English, rewrite)",
    and without the marks for bold text around words when the source has none.
    A note is in brackets, has no letter of another script, and holds two such words that the source does not have, or
    begins with "Note" and speaks of the source.
    """
    in_source = set(re.findall(r"[a-z]+", (source_text or "").lower()))

    def drop(match: "re.Match[str]") -> str:
        note = match.group()
        words = re.findall(r"[a-z]+", note.lower())
        is_note = len(words) >= 3 and len(_NOTE_WORDS.intersection(words) - in_source) >= 2
        # "(Note: Source says 0, but ...)" is about the source and not from it.
        is_note = is_note or (words[:1] == ["note"] and "source" in words and "source" not in in_source)
        return "" if is_note and not any(c.isalpha() and ord(c) > 0x24F for c in note) else note

    text = _BRACKETED.sub(drop, translated_text or "")
    if "*" not in (source_text or ""):
        # Bold, italic and list marks of a chat reply.
        text = re.sub(r"(?m)^([ \t]*)\*[ \t]+", r"\1", text)
        text = re.sub(r"\*{1,3}(?=\S)|(?<=\S)\*{1,3}", "", text)
    elif not _BOLD.search(source_text or ""):
        # The stars of the source belong to notes or figures, such as "0.45**". They stand at the end of a word
        # and never around one.
        text = _BOLD.sub(r"\2", text)
        if "\\*" not in source_text:
            text = text.replace("\\*", "*")
    return text


def audit_pdf_target_script(
    pdf_bytes: bytes,
    target_lang: str,
    *,
    sample_pages: int = 9,
    max_foreign_ratio: float = 0.15,
) -> Dict[str, Any]:
    """
    Samples evenly across start, middle, and end pages of `pdf_bytes` via PyMuPDF
    to detect wrong-language or mixed-language PDF contamination (e.g. Hindi+Tamil).
    """
    tgt_code = _norm_lang(target_lang)
    spec = _TARGET_SCRIPT_RANGES.get(tgt_code)
    if spec is None or not pdf_bytes:
        return {
            "ok": True,
            "is_mixed": False,
            "expected_script": spec[0] if spec else "Latin",
            "detected_script": spec[0] if spec else "Latin",
            "mismatched_pages": [],
            "sampled_pages": 0,
        }
    expected_script = spec[0]
    try:
        import pymupdf

        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            total = len(doc)
            if total == 0:
                return {
                    "ok": True,
                    "is_mixed": False,
                    "expected_script": expected_script,
                    "detected_script": expected_script,
                    "mismatched_pages": [],
                    "sampled_pages": 0,
                }
            k = max(1, min(int(sample_pages), total))
            if k >= total:
                indices = list(range(total))
            else:
                step = (total - 1) / float(max(1, k - 1))
                indices = sorted({int(round(i * step)) for i in range(k)})
            agg_counts: Dict[str, int] = {}
            mismatched_pages: list[int] = []
            for idx in indices:
                pg_txt = (doc[idx].get_text("text") or "").strip()
                if not pg_txt:
                    continue
                pg_counts = _count_script_families(pg_txt)
                for sn, sc in pg_counts.items():
                    agg_counts[sn] = agg_counts.get(sn, 0) + sc
                if not is_target_script_clean(pg_txt, tgt_code, max_foreign_ratio=max_foreign_ratio):
                    mismatched_pages.append(idx + 1)
    except Exception:
        return {
            "ok": True,
            "is_mixed": False,
            "expected_script": expected_script,
            "detected_script": expected_script,
            "mismatched_pages": [],
            "sampled_pages": 0,
        }

    total_script_chars = sum(agg_counts.values())
    if total_script_chars == 0:
        return {
            "ok": True,
            "is_mixed": False,
            "expected_script": expected_script,
            "detected_script": "Latin/Image-Only",
            "mismatched_pages": [],
            "sampled_pages": len(indices),
        }

    ranked = sorted(agg_counts.items(), key=lambda kv: kv[1], reverse=True)
    sig_scripts = [name for name, cnt in ranked if cnt >= 8 and (cnt / float(total_script_chars)) >= 0.10]
    is_mixed = len(sig_scripts) >= 2
    detected_script = f"Mixed ({' + '.join(sig_scripts[:3])})" if is_mixed else ranked[0][0]
    tgt_total = agg_counts.get(expected_script, 0)
    other_total = total_script_chars - tgt_total
    agg_bad = other_total >= 8 and (tgt_total == 0 or (other_total / float(total_script_chars)) > max_foreign_ratio)
    ok = (not mismatched_pages) and (not agg_bad)
    return {
        "ok": ok,
        "is_mixed": is_mixed,
        "expected_script": expected_script,
        "detected_script": detected_script,
        "mismatched_pages": mismatched_pages,
        "sampled_pages": len(indices),
    }


# ---------------------------------------------------------------------------
# WP2: Strict G1 + G10 Reader-Level Script & Latin Purity Guard + Temp=0 Retry
# ---------------------------------------------------------------------------

_WP2_ALLOWED_FORMAT_CHARS = frozenset({"\u200c", "\u200d", "\u00a0"})
_WP2_LATIN_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z.'\-@:/_]*")
_WP2_ROMAN_FOLIO_RE = re.compile(
    r"^(?=[MDCLXVImdclxvi])(?:M{0,4}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})"
    r"|m{0,4}(?:cm|cd|d?c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3}))$"
)
_WP2_LATIN_ALLOW_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"^[A-Z]{2,8}s?$"),                      # acronyms: UGC, CARs, LLP, WRI
    re.compile(r"^(?:https?://|www\.)\S+$", re.I),     # URLs
    re.compile(r"^\S+@\S+\.\S+$"),                      # emails
    re.compile(r"^(?:ISBN|ISSN)(?:-1[03])?:?$", re.I),
    re.compile(r"^[A-Za-z]\.?$"),                       # single-letter TOC/index headings & initials
    re.compile(r"^(?:Ph\.?[DM]\.?|M\.?S\.?W\.?|LL\.?D\.?)$", re.I),
)


def check_strict_script_and_latin_purity(
    text: str,
    target_lang: str,
    *,
    extra_latin_allow: Optional[set] = None,
) -> Dict[str, Any]:
    """
    Zero-tolerance reader-level G1 + G10 check across all supported target scripts:
      - G1: ZERO foreign-script letters/marks or stray format characters outside `target_lang`'s
            Unicode block and ASCII Latin (`0` threshold — catches even 1 CJK/Hangul/Thai/Cyrillic/Arabic/Polish char).
      - G10: ZERO leftover unapproved Latin words (allowing acronyms, URLs, emails, ISBN/ISSN,
             degrees `Ph.M.`/`Ph.D.`, single-letter index headings, and edge Roman folios or TOC sub-headings `(i)`/`(ii)`).
    """
    tgt_code = _norm_lang(target_lang)
    spec = _TARGET_SCRIPT_RANGES.get(tgt_code)
    nfc = unicodedata.normalize("NFC", text or "")
    if spec is None or not nfc.strip():
        return {
            "ok": True,
            "target_script": spec[0] if spec else "Latin",
            "foreign_chars": [],
            "latin_leftovers": [],
        }

    expected_script, allowed_ranges = spec
    allow_set = set(extra_latin_allow or set())
    foreign_hits: List[Dict[str, str]] = []
    for ch in nfc:
        cp = ord(ch)
        if cp < 0x80 or _in_ranges(cp, allowed_ranges) or ch in _WP2_ALLOWED_FORMAT_CHARS or ch in allow_set:
            continue
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "M") or cat == "Cf":
            foreign_hits.append({
                "char": ch,
                "codepoint": f"U+{cp:04X}",
                "name": unicodedata.name(ch, "?"),
            })

    # Allow masked sentinels during intermediate Pass-1 checks
    cleaned_for_latin = re.sub(r"⟦#[0-9]{3}#⟧|⟦T[0-9]{3}⟧", " ", nfc)
    leftovers: List[str] = []
    for line in cleaned_for_latin.splitlines():
        words = line.split()
        edge = {words[0].strip(".,:;()●•"), words[-1].strip(".,:;()●•")} if words else set()
        # Allow parenthesized lowercase Roman sub-section numerals on TOC heading lines: `6. F (i) .... 286`
        is_toc_subsec_line = bool(re.match(r"^\s*\d{1,2}\.\s*[A-Z]\s*\([ivxlcdm]+\)", line))
        for tok in _WP2_LATIN_TOKEN_RE.findall(line):
            t = tok.strip(".'-:/_")
            if not t or t in allow_set:
                continue
            if any(p.match(t) for p in _WP2_LATIN_ALLOW_PATTERNS):
                continue
            if t in edge and _WP2_ROMAN_FOLIO_RE.match(t):
                continue
            if is_toc_subsec_line and re.fullmatch(r"[ivxlcdm]+", t):
                continue
            leftovers.append(t)

    return {
        "ok": len(foreign_hits) == 0 and len(leftovers) == 0,
        "target_script": expected_script,
        "foreign_chars": foreign_hits,
        "latin_leftovers": leftovers,
    }


# English in brackets this long is a sentence that was left untranslated, not a term beside its translation.
_MAX_BRACKETED_LATIN_WORDS = 12


def _latin_tokens(text: str) -> List[str]:
    """Latin words as `check_strict_script_and_latin_purity` compares them."""
    return [t for t in (tok.strip(".'-:/_") for tok in _WP2_LATIN_TOKEN_RE.findall(text or "")) if t]


def bracketed_source_terms(source_text: str, translated_text: str) -> set:
    """
    Latin words that the translation keeps only in brackets and that also stand in the source: original terms
    beside their translation, and references such as `(Smith 1998)`. A word that is left over outside brackets
    as well is not among them.
    """
    source = {t.lower() for t in _latin_tokens(unicodedata.normalize("NFC", source_text or ""))}
    kept: set = set()

    def blank(match: "re.Match[str]") -> str:
        words = _latin_tokens(match.group(0))
        if len(words) > _MAX_BRACKETED_LATIN_WORDS:
            return match.group(0)
        kept.update(w for w in words if w.lower() in source)
        return " "

    outside = re.sub(r"\([^()]*\)|\[[^\[\]]*\]", blank, unicodedata.normalize("NFC", translated_text or ""))
    return kept - set(_latin_tokens(outside))


_UNITS = frozenset(
    "nm mm cm km mg kg ng ml mL dl dL kJ kcal cal mol mmol nmol pmol mM nM pM kDa Da kb bp Mb Hz kHz MHz GHz Pa kPa mV kV "
    "eV keV MeV rpm ppm ppb pH pK pI min sec hr".split()
)
# An abbreviation has a capital letter after its first letter, or in its middle: mRNA, NaCl, tRNAs, McII. A word does not.
_MIXED_CASE = re.compile(r"[a-z]{1,3}[A-Z]{2,6}s?|(?:[A-Z][a-z]?){2,6}")
_SHORT_SPECIES = re.compile(r"(?<![A-Za-z.])([A-Z])\. ?([a-z]{3,})\b")
_GREEK_SYMBOL = re.compile(r"(?<![\u0370-\u03ff])[\u0370-\u03ff](?![\u0370-\u03ff])")


def source_symbols(source_text: str) -> set:
    """
    What the source writes in letters that stay the same in every language: units, chemical symbols, abbreviations
    such as mRNA, names of species ("E. coli", and "Escherichia coli" beside it), single Greek letters, and Å.
    """
    source = unicodedata.normalize("NFC", source_text or "")
    words = set(_latin_tokens(source))
    kept = {w for w in words if w in _UNITS or (_MIXED_CASE.fullmatch(w) and not w.istitle())}
    for initial, species in _SHORT_SPECIES.findall(source):
        genus = set(re.findall(rf"\b({initial}[a-z]{{3,}}) {species}\b", source))
        # "Vitamin A. the" is no species: only a name written out in full, or used again, is one.
        if genus or len(re.findall(rf"\b{initial}\. ?{species}\b", source)) >= 2:
            kept |= genus | {species, f"{initial}.{species}"}
    return kept | set(_GREEK_SYMBOL.findall(source)) | ({"Å", "µ"} & set(source))


def enforce_segment_script_purity(
    source_text: str,
    translated_text: str,
    target_lang: str,
    *,
    retry_fn: Optional[Callable[[str, str, float], str]] = None,
    extra_latin_allow: Optional[set] = None,
) -> Dict[str, Any]:
    """
    Runs strict G1 + G10 purity on a Pass-1, Pass-2, heading, TOC, or rendered segment.
    On failure, retries once at `temperature=0.0` via `retry_fn(source_text, dirty_text, 0.0)`.
    If still dirty (or no `retry_fn` supplied), sets `needs_manual_review=True` with structured reasons.
    """
    cur = unicodedata.normalize("NFC", translated_text or "")
    chk = check_strict_script_and_latin_purity(cur, target_lang, extra_latin_allow=extra_latin_allow)
    if chk["ok"]:
        return {
            "ok": True,
            "text": cur,
            "retried": False,
            "needs_manual_review": False,
            "foreign_chars": [],
            "latin_leftovers": [],
            "reason": "",
        }

    retried = False
    if callable(retry_fn):
        retried = True
        try:
            cand = unicodedata.normalize("NFC", str(retry_fn(source_text or "", cur, 0.0) or "").strip())
        except JobCancelledByUser:
            raise
        except Exception:
            cand = ""
        if cand:
            chk2 = check_strict_script_and_latin_purity(cand, target_lang, extra_latin_allow=extra_latin_allow)
            if chk2["ok"]:
                return {
                    "ok": True,
                    "text": cand,
                    "retried": True,
                    "needs_manual_review": False,
                    "foreign_chars": [],
                    "latin_leftovers": [],
                    "reason": "",
                }
            # Keep candidate only if it strictly reduced total G1+G10 violations without emptying text
            old_cnt = len(chk["foreign_chars"]) + len(chk["latin_leftovers"])
            new_cnt = len(chk2["foreign_chars"]) + len(chk2["latin_leftovers"])
            if new_cnt < old_cnt and len(cand) >= max(4, int(len(cur) * 0.6)):
                cur = cand
                chk = chk2

    reasons: List[str] = []
    if chk["foreign_chars"]:
        bad_preview = ", ".join(f"{x['char']}({x['codepoint']})" for x in chk["foreign_chars"][:6])
        reasons.append(f"G1 foreign script chars: {bad_preview}")
    if chk["latin_leftovers"]:
        reasons.append(f"G10 leftover Latin: {', '.join(chk['latin_leftovers'][:6])}")
    return {
        "ok": False,
        "text": cur,
        "retried": retried,
        "needs_manual_review": True,
        "foreign_chars": chk["foreign_chars"],
        "latin_leftovers": chk["latin_leftovers"],
        "reason": "; ".join(reasons),
    }


def repair_page_script_purity(
    source_text: str,
    translated_text: str,
    target_lang: str,
    *,
    translate_span_fn: Optional[Callable[[str], str]] = None,
    extra_latin_allow: Optional[set] = None,
) -> Dict[str, Any]:
    """
    Repairs ONLY the exact bullet items (`•`), sentences (`।`/`.`/`?`/`!`), or lines inside
    `translated_text` that fail `check_strict_script_and_latin_purity`, leaving 100% of
    already-clean paragraphs, numbers, and TOC structure untouched!
    Aligns each dirty bullet item / sentence to its corresponding `source_text` item when
    available (or strips mixed-script noise for re-transliteration via `translate_span_fn`
    at `temperature=0`), then re-verifies strict G1 + G10 purity.
    """
    cur = unicodedata.normalize("NFC", translated_text or "")
    initial_chk = check_strict_script_and_latin_purity(cur, target_lang, extra_latin_allow=extra_latin_allow)
    if initial_chk["ok"] or not callable(translate_span_fn):
        return {
            "ok": initial_chk["ok"],
            "text": cur,
            "repaired_spans": 0,
            "needs_manual_review": not initial_chk["ok"],
            "foreign_chars": initial_chk["foreign_chars"],
            "latin_leftovers": initial_chk["latin_leftovers"],
        }

    src_nfc = unicodedata.normalize("NFC", source_text or "")
    # Pre-index source bullet items in order so dirty TOC bullet items map 1:1 to their English name!
    src_bullets = [
        re.sub(r"\s+", " ", b).strip()
        for b in re.split(r"•", src_nfc)
        if re.sub(r"\s+", " ", b).strip()
    ]
    tgt_has_bullets = cur.count("•") >= 3 and len(src_bullets) >= 3

    repaired_spans = 0
    if tgt_has_bullets:
        # Repair at bullet-item granularity while preserving exact newlines and `•` count!
        raw_parts = cur.split("•")
        # Map bullet-separated name slots onto source bullets inside the same TOC page
        src_name_candidates: List[str] = []
        for ln in src_nfc.splitlines():
            s_ln = ln.strip()
            if not s_ln or re.match(r"^(?:\d{1,2}\.\s|contents\b|volume\b|preface\b|bibliography\b|index\b|\d+$|[ivxlcdm]+$)", s_ln, re.I):
                continue
            for item in s_ln.split("•"):
                c_it = " ".join(item.split()).strip()
                if c_it and not re.match(r"^\d{1,2}\.\s", c_it):
                    # Fix CamelCase fused personal names in TOC (`MichaelUngar` -> `Michael Ungar`)
                    c_it = re.sub(r"([a-z])([A-Z])", r"\1 \2", c_it)
                    src_name_candidates.append(c_it)

        # Build flat list of target bullet name slots to align with src_name_candidates
        rebuilt_lines: List[str] = []
        t_name_idx = 0
        for ln in cur.splitlines():
            s_ln = ln.strip()
            if not s_ln:
                rebuilt_lines.append(ln)
                continue
            ln_chk = check_strict_script_and_latin_purity(ln, target_lang, extra_latin_allow=extra_latin_allow)
            is_sec_or_head = bool(
                re.match(r"^\s*(?:\d{1,2}\.\s|विषय[\s\-]*सूची|प्रस्तावना|खंड\s+\d+|ग्रंथ[\s\-]*सूची|अनुक्रमणिका|[ivxlcdmIVXLCDM]+|\d+)\s*$", s_ln)
            )
            if is_sec_or_head:
                rebuilt_lines.append(ln)
                continue
            slots = ln.split("•")
            new_slots: List[str] = []
            for s_i, slot in enumerate(slots):
                clean_slot = slot.strip()
                is_real_name_slot = bool(clean_slot)
                src_match = (
                    src_name_candidates[t_name_idx]
                    if (is_real_name_slot and t_name_idx < len(src_name_candidates))
                    else ""
                )
                if is_real_name_slot:
                    t_name_idx += 1
                if not is_real_name_slot:
                    new_slots.append(slot)
                    continue
                slot_chk = check_strict_script_and_latin_purity(clean_slot, target_lang, extra_latin_allow=extra_latin_allow)
                if slot_chk["ok"]:
                    new_slots.append(slot)
                    continue
                query_src = src_match or re.sub(r"([a-z])([A-Z])", r"\1 \2", clean_slot)
                cand_tr = unicodedata.normalize("NFC", str(translate_span_fn(query_src) or "").strip()).strip("।.")
                if cand_tr and check_strict_script_and_latin_purity(cand_tr, target_lang, extra_latin_allow=extra_latin_allow)["ok"]:
                    lead_ws = slot[: len(slot) - len(slot.lstrip())]
                    trail_ws = slot[len(slot.rstrip()) :]
                    new_slots.append(f"{lead_ws}{cand_tr}{trail_ws}")
                    repaired_spans += 1
                else:
                    new_slots.append(slot)
            rebuilt_lines.append("•".join(new_slots))
        cur = "\n".join(rebuilt_lines)

    mid_chk = check_strict_script_and_latin_purity(cur, target_lang, extra_latin_allow=extra_latin_allow)
    if not mid_chk["ok"]:
        # Repair dirty non-bullet lines / prose sentences (e.g. corporate names on imprint page or Hangul leak in prose)
        src_paras = [p.strip() for p in re.split(r"\n\s*\n", src_nfc) if p.strip()]
        tgt_paras = [p.strip() for p in re.split(r"\n\s*\n", cur) if p.strip()]
        new_paras: List[str] = []
        for p_i, tp in enumerate(tgt_paras):
            p_chk = check_strict_script_and_latin_purity(tp, target_lang, extra_latin_allow=extra_latin_allow)
            if p_chk["ok"]:
                new_paras.append(tp)
                continue
            sp_ref = src_paras[p_i] if len(src_paras) == len(tgt_paras) else ""
            # First try repairing individual dirty Latin phrases >=9 chars or multi-word ALL-CAPS spans in-place
            fixed_tp = tp
            for bad_lat_m in list(re.finditer(r"[A-Za-z]{2,}(?:\s+[A-Za-z]{2,})+", fixed_tp)):
                phrase = bad_lat_m.group(0)
                if not check_strict_script_and_latin_purity(phrase, target_lang, extra_latin_allow=extra_latin_allow)["ok"]:
                    tr_p = unicodedata.normalize("NFC", str(translate_span_fn(phrase) or "").strip()).strip("।.")
                    if tr_p and check_strict_script_and_latin_purity(tr_p, target_lang, extra_latin_allow=extra_latin_allow)["ok"]:
                        fixed_tp = fixed_tp.replace(phrase, tr_p, 1)
                        repaired_spans += 1
            if check_strict_script_and_latin_purity(fixed_tp, target_lang, extra_latin_allow=extra_latin_allow)["ok"]:
                new_paras.append(fixed_tp)
                continue

            # Otherwise repair only the specific dirty sentence inside the paragraph!
            t_sents = [s.strip() for s in re.split(r"(?<=[।॥.?!])\s+", fixed_tp) if s.strip()]
            s_sents = [s.strip() for s in re.split(r"(?<=[.?!])\s+", sp_ref) if s.strip()] if sp_ref else []
            rebuilt_sents: List[str] = []
            for s_idx, ts in enumerate(t_sents):
                if check_strict_script_and_latin_purity(ts, target_lang, extra_latin_allow=extra_latin_allow)["ok"]:
                    rebuilt_sents.append(ts)
                    continue
                eng_sent = s_sents[s_idx] if len(s_sents) == len(t_sents) else (
                    s_sents[min(len(s_sents) - 1, int(round(s_idx * len(s_sents) / max(1, len(t_sents)))))]
                    if s_sents
                    else ts
                )
                tr_s = unicodedata.normalize("NFC", str(translate_span_fn(eng_sent) or "").strip())
                if tr_s and check_strict_script_and_latin_purity(tr_s, target_lang, extra_latin_allow=extra_latin_allow)["ok"]:
                    rebuilt_sents.append(tr_s)
                    repaired_spans += 1
                else:
                    rebuilt_sents.append(ts)
            new_paras.append(" ".join(rebuilt_sents))
        cur = "\n\n".join(new_paras)

    final_chk = check_strict_script_and_latin_purity(cur, target_lang, extra_latin_allow=extra_latin_allow)
    return {
        "ok": final_chk["ok"],
        "text": cur,
        "repaired_spans": repaired_spans,
        "needs_manual_review": not final_chk["ok"],
        "foreign_chars": final_chk["foreign_chars"],
        "latin_leftovers": final_chk["latin_leftovers"],
    }


