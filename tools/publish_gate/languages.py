"""What the gates need to know about each target language: its letters, sentence ends and writing direction."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Optional, Tuple

Ranges = Tuple[Tuple[int, int], ...]

_DEVANAGARI: Ranges = ((0x0900, 0x097F), (0xA8E0, 0xA8FF))
_BENGALI: Ranges = ((0x0980, 0x09FF),)
_ARABIC: Ranges = ((0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF))
_LATIN: Ranges = ((0x0080, 0x024F), (0x1E00, 0x1EFF))

# Marks that set the writing direction. They belong in right-to-left text and are stray elsewhere.
BIDI_CONTROLS = frozenset("\u061c\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069")

_DANDA_ENDS = "\u0964\u0965.?!"
_ARABIC_ENDS = "\u06d4\u061f.?!"
_PUNCT_TAIL = r"[,(\u2013\-\u060c]\s*$"


def _words_at_end(block: str, words: str) -> re.Pattern:
    """A line that stops on one of these words, or on a comma or bracket, has lost its end."""
    return re.compile(rf"(?:(?<![{block}])(?:{words})|[,(\u2013\-\u060c])\s*$")


@dataclass(frozen=True)
class GateLanguage:
    code: str
    ranges: Ranges
    ends: str = _DANDA_ENDS  # characters that end a sentence
    rtl: bool = False
    dangling_tail: re.Pattern = re.compile(_PUNCT_TAIL)
    informal_pronouns: bool = False  # the honorific rule exists for Hindi only

    def has(self, ch: str) -> bool:
        return any(low <= ord(ch) <= high for low, high in self.ranges)

    def is_letter(self, ch: str) -> bool:
        """A letter or vowel sign of the script, not its punctuation or digits."""
        return self.has(ch) and unicodedata.category(ch)[0] in "LM"

    def terminal(self) -> re.Pattern:
        return re.compile(rf"[{re.escape(self.ends)}][\"\u201d\u2019')\]\u00bb]*\s*$")

    def strong_ends(self) -> str:
        """Sentence ends without the full stop, which also stands in numbers and abbreviations."""
        return self.ends.replace(".", "")


_HINDI_TAIL = _words_at_end(
    r"\u0900-\u097F", "से|के|का|की|में|पर|को|और|तथा|या|कि|जो|वह|उन्हें|क्रमशः|द|फॉर|ऑफ|इन|ऑन"
)
_URDU_TAIL = _words_at_end(r"\u0600-\u06FF", "سے|کے|کا|کی|میں|پر|کو|اور|یا|کہ|جو|تو")

LANGUAGES = {
    profile.code: profile
    for profile in (
        GateLanguage("hin", _DEVANAGARI, dangling_tail=_HINDI_TAIL, informal_pronouns=True),
        GateLanguage("mar", _DEVANAGARI),
        GateLanguage("ben", _BENGALI),
        GateLanguage("asm", _BENGALI),
        GateLanguage("pan", ((0x0A00, 0x0A7F),)),
        GateLanguage("guj", ((0x0A80, 0x0AFF),)),
        GateLanguage("ori", ((0x0B00, 0x0B7F),)),
        GateLanguage("tam", ((0x0B80, 0x0BFF),)),
        GateLanguage("tel", ((0x0C00, 0x0C7F),)),
        GateLanguage("kan", ((0x0C80, 0x0CFF),)),
        GateLanguage("mal", ((0x0D00, 0x0D7F),)),
        GateLanguage("urd", _ARABIC, ends=_ARABIC_ENDS, rtl=True, dangling_tail=_URDU_TAIL),
        GateLanguage("eng", _LATIN, ends=".?!"),
    )
}

_ALIASES = {
    "hi": "hin", "mr": "mar", "bn": "ben", "as": "asm", "pa": "pan", "gu": "guj", "or": "ori", "od": "ori",
    "ta": "tam", "te": "tel", "kn": "kan", "ml": "mal", "ur": "urd", "en": "eng",
}  # fmt: skip


def gate_language(code: str) -> Optional[GateLanguage]:
    """The rules for a language code such as "urd", "ur" or "urd_Arab", or None if there are none."""
    key = str(code or "").strip().lower().replace("-", "_").split("_")[0]
    return LANGUAGES.get(_ALIASES.get(key, key))


def ascii_digits(text: str) -> str:
    """Digits of every script, and the Arabic number separators, in their ASCII form."""
    text = text.replace("\u066b", ".").replace("\u066c", ",")
    return re.sub(r"\d", lambda m: str(unicodedata.digit(m.group())), text)
