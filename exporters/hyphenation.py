"""
exporters/hyphenation.py
------------------------
Marks where long Indic words may be divided at the end of a line, so that justified lines are not torn open by
wide gaps. A word is only divided between its written syllables (W3C, Indic Layout Requirements, section 2).
"""

from __future__ import annotations

import re
from typing import List

_SOFT_HYPHEN, _ZERO_WIDTH_SPACE = "\u00ad", "\u200b"
# The long words of these languages are divided in columns of any width, those of the others only in narrow ones.
_LONG_WORD_LANGUAGES = {"tam", "ta", "mal", "ml", "tel", "te", "kan", "kn"}
_SHORT_WORD_LANGUAGES = {
    "hin", "hi", "mar", "mr", "nep", "ne", "san", "sa", "ben", "bn", "asm", "as", "guj", "gu", "ori", "or", "pan", "pa",
}
# Printed without a hyphen at the end of the line.
_NO_MARK = {"tam", "ta", "mal", "ml"}
_NARROW_COLUMN_EM = 24.0

_CONSONANT = "[\u0915-\u0939\u0958-\u095f\u0978-\u097f\u0995-\u09b9\u09ce\u09dc-\u09df\u09f0\u09f1" + "".join(
    f"{chr(base + 0x15)}-{chr(base + 0x39)}" for base in (0x0A00, 0x0A80, 0x0B00, 0x0B80, 0x0C00, 0x0C80, 0x0D00)
) + "\u0a59-\u0a5e\u0b5c-\u0b5f\u0b71\u0c58-\u0c5a\u0cde\u0d3a]"
_VIRAMA = "[\u094d\u09cd\u0a4d\u0acd\u0b4d\u0c4d\u0ccd\u0d4d]"
_NUKTA = "[\u093c\u09bc\u0a3c\u0abc\u0b3c\u0cbc]"
_JOINER = "[\u200c\u200d]"
_SIGN = (
    "[\u0900-\u0903\u093a\u093b\u093e-\u094f\u0955-\u0957\u0962\u0963\u0981-\u0983\u09be-\u09cd\u09d7\u09e2\u09e3"
    "\u0a01-\u0a03\u0a3e-\u0a4d\u0a51\u0a70\u0a71\u0a75\u0a81-\u0a83\u0abe-\u0acd\u0ae2\u0ae3\u0b01-\u0b03\u0b3e-\u0b4d"
    "\u0b55-\u0b57\u0b62\u0b63\u0b82\u0bbe-\u0bcd\u0bd7\u0c00-\u0c04\u0c3e-\u0c4d\u0c55\u0c56\u0c62\u0c63\u0c81-\u0c83"
    "\u0cbe-\u0ccd\u0cd5\u0cd6\u0ce2\u0ce3\u0d00-\u0d03\u0d3e-\u0d4d\u0d57\u0d62\u0d63]"
)
_CHILLU = "[\u0d54-\u0d56\u0d7a-\u0d7f]"
_VOWEL = "[\u0904-\u0914\u0960\u0961\u0972-\u0977" + "".join(
    f"{chr(base + 0x05)}-{chr(base + 0x14)}" for base in (0x0980, 0x0A00, 0x0A80, 0x0B00, 0x0B80, 0x0C00, 0x0C80, 0x0D00)
) + "]"
_TAMIL_CLOSED = "[\u0b95-\u0bb9]\u0bcd"
_CLUSTER = f"(?:{_CONSONANT}{_NUKTA}?{_VIRAMA}{_JOINER}?)*{_CONSONANT}{_NUKTA}?(?:{_SIGN}|{_JOINER})*"
_SYLLABLE = re.compile(f"(?:{_CLUSTER}|{_VOWEL}(?:{_SIGN}|{_JOINER})*)(?:{_CHILLU})*")
# Tamil writes its consonant groups side by side, so க்|கு is divided. Only க்ஷ and ஸ்ரீ are one shape.
_TAMIL_SYLLABLE = re.compile(
    "(?:\u0b95\u0bcd\u0bb7|[\u0bb8\u0bb6]\u0bcd\u0bb0|[\u0b95-\u0bb9\u0b85-\u0b94])[\u0bbe-\u0bcc\u0bd7\u0b82\u0b83]*"
    f"(?:(?!\u0b95\u0bcd\u0bb7|[\u0bb8\u0bb6]\u0bcd\u0bb0){_TAMIL_CLOSED})*"
)
_WORD = re.compile("[\u0900-\u0963\u0971-\u0d7f\u200c\u200d]+")


def syllables(word: str) -> List[str]:
    """The written syllables of an Indic word, or the word itself if it holds anything unknown."""
    pattern = _TAMIL_SYLLABLE if "\u0b80" <= word[:1] <= "\u0bff" else _SYLLABLE
    parts = pattern.findall(word)
    return parts if "".join(parts) == word else [word]


def with_break_points(text: str, target_lang: str, column_em: float) -> str:
    """`text` with invisible marks where its words may be divided. `column_em` is the column width in type sizes."""
    language = re.split(r"[_-]", target_lang.strip().lower())[0]
    if language in _LONG_WORD_LANGUAGES:
        shortest, first, last = 5, 2, 2
    elif language in _SHORT_WORD_LANGUAGES and column_em <= _NARROW_COLUMN_EM:
        shortest, first, last = 6, 2, 3
    else:
        return text
    mark = _ZERO_WIDTH_SPACE if language in _NO_MARK else _SOFT_HYPHEN

    def divide(match: "re.Match[str]") -> str:
        parts = syllables(match.group())
        if len(parts) < shortest:
            return match.group()
        head, middle, tail = parts[:first], parts[first : len(parts) - last], parts[len(parts) - last :]
        return "".join(head) + mark + "".join(part + mark for part in middle) + "".join(tail)

    return _WORD.sub(divide, text)
