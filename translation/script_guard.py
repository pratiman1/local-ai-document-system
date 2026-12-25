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
from typing import Any, Dict, List, Tuple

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


def without_model_notes(source_text: str, translated_text: str) -> str:
    """
    The translation without the notes that an AI model wrote to itself, such as "(no stray English, rewrite)".
    A note is in brackets, has no letter of another script, and holds two such words that the source does not have.
    """
    in_source = set(re.findall(r"[a-z]+", (source_text or "").lower()))

    def drop(match: "re.Match[str]") -> str:
        note = match.group()
        words = re.findall(r"[a-z]+", note.lower())
        is_note = len(words) >= 3 and len(_NOTE_WORDS.intersection(words) - in_source) >= 2
        return "" if is_note and not any(c.isalpha() and ord(c) > 0x24F for c in note) else note

    return _BRACKETED.sub(drop, translated_text or "")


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


