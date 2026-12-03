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

from typing import Any, Dict, Tuple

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

    total_letters = 0
    target_letters = 0
    for ch in out_text:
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
