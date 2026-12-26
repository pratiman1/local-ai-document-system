"""
services/number_fidelity.py
---------------------------
Decides whether two texts state the same numbers, whichever way each one writes them.

The same number may be written with native digits (१७५६), Indian or Western grouping (12,50,000 and
1,250,000), a unit word (12.5 lakh), a date in another order or with a month name, a verse reference
(2.47 and 2:47), a Roman numeral, or in words (उन्नीसवीं). Those are equal here. A number that is
missing, changed, invented, or present fewer times than in the reference is reported.

Words only ever explain a digit that has no partner. A change from one number word to another
("three" to "चार") is not detected, because words such as "एक" and "one" are too often not numbers.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
from typing import Dict, List, NamedTuple, Optional, Tuple

from config.number_words import (
    AMBIGUOUS_WORDS,
    ARAB_OR_BILLION,
    CARDINALS,
    EXTRA_WORDS,
    HUNDREDS,
    MONTH_STEMS,
    NOT_UNIT_ENDINGS,
    ORDINALS,
    QUARTER_WORDS,
    TELUGU_JOINED_UNITS,
    TELUGU_NUMBER_ENDINGS,
    TELUGU_YEARS,
    UNIT_STEMS,
    UNIT_WORDS,
    VERSE_STEMS,
)

Key = Tuple[str, ...]


class NumberDiff(NamedTuple):
    missing: List[str]  # in the reference, not in the output
    added: List[str]  # in the output, not in the reference


@dataclass(frozen=True)
class _Number:
    raw: str
    key: Key
    start: int
    end: int
    readings: Tuple[Tuple[Key, ...], ...] = ()  # other ways to read the same characters


# ------------------------------------------------------------------
# Words
# ------------------------------------------------------------------

_NUKTAS = "\u093c\u09bc\u0a3c\u0b3c"
_ZERO_WIDTH = "\u200b\u200c\u200d\u2060\ufeff"
_WORD_FOLD = str.maketrans(
    {
        **{ch: None for ch in _NUKTAS + _ZERO_WIDTH},
        "\u0901": "\u0902",  # पाँच / पांच
        "\u0940": "\u093f",  # एकोणीस / एकोणिसाव्या
        "\u0d7a": "ണ്", "\u0d7b": "ന്", "\u0d7c": "ര്", "\u0d7d": "ല്", "\u0d7e": "ള്",
        "ي": "ی", "ك": "ک",
    }
)
_WORD_RE = re.compile(r"[^\s\d.,;:!?।॥۔،؛()\[\]{}<>\"'“”‘’/\\|–—\-]+")
_ORDINAL_ENDINGS = tuple(
    sorted(
        (
            "वां", "वि", "विं", "वें", "वे", "वा", "व्या", "ाव्या", "ावे", "ाव्यां", "তম", "মো", "મો", "મી", "મિ", "મું", "મા",
            "ਵਾਂ", "ਵੀਂ", "ਵੇਂ", "ਵੀ", "ਵੇ", "ஆம்", "ாம்", "వ", "ನೇ", "ನೆಯ", "ാം", "ତମ", "واں", "ویں",
        ),
        key=len,
        reverse=True,
    )
)
_ENGLISH_CARDINALS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen"
).split()
_ENGLISH_ORDINALS = (
    "zeroth first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth "
    "fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth"
).split()
_ENGLISH_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
# Languages that write 47 as two words, "forty seven".
_TENS_THEN_UNIT = frozenset({"eng", "tam", "tel"})
_TWO_LETTER_CODES = {
    "en": "eng", "hi": "hin", "ta": "tam", "te": "tel", "mr": "mar", "bn": "ben", "gu": "guj", "pa": "pan", "kn": "kan",
    "ml": "mal", "or": "ori", "as": "asm", "ur": "urd",
}
_SCRIPT_LANGUAGES = (
    ("\u0900", "\u097f", "hin"), ("\u0980", "\u09ff", "ben"), ("\u0a00", "\u0a7f", "pan"), ("\u0a80", "\u0aff", "guj"),
    ("\u0b00", "\u0b7f", "ori"), ("\u0b80", "\u0bff", "tam"), ("\u0c00", "\u0c7f", "tel"), ("\u0c80", "\u0cff", "kan"),
    ("\u0d00", "\u0d7f", "mal"), ("\u0600", "\u06ff", "urd"),
)


def _fold(word: str) -> str:
    return unicodedata.normalize("NFD", word).lower().translate(_WORD_FOLD)


_AMBIGUOUS = frozenset(_fold(w) for w in AMBIGUOUS_WORDS)
_QUARTERS = {_fold(w): Decimal(v) for w, v in QUARTER_WORDS.items()}
_UNIT_STEMS = [(_fold(stem), size) for size, stems in UNIT_STEMS.items() for stem in stems]
_UNIT_WORDS = {_fold(w): size for size, words in UNIT_WORDS.items() for w in words}
_GLUED_HUNDREDS = tuple(_fold(w) for w in ("शे", "শত", "শো"))
_NOT_UNIT = tuple(_fold(w) for w in NOT_UNIT_ENDINGS)
_ARAB = tuple(_fold(w) for w in ARAB_OR_BILLION)
_VERSE = tuple(_fold(w) for w in VERSE_STEMS)
_MONTHS = [tuple(_fold(w) for w in stems) for stems in MONTH_STEMS]


@lru_cache(maxsize=None)
def _word_values(lang: str) -> Dict[str, Decimal]:
    values: Dict[str, Decimal] = {}
    if lang == "eng":
        for words in (_ENGLISH_CARDINALS, _ENGLISH_ORDINALS):
            values.update({w: Decimal(n) for n, w in enumerate(words)})
        for i, word in enumerate(_ENGLISH_TENS, start=2):
            values[word] = values[word[:-1] + "ieth"] = Decimal(i * 10)
        values.update({"a": Decimal(1), "an": Decimal(1), "twice": Decimal(2), "thrice": Decimal(3)})
        return values
    for n, word in enumerate(CARDINALS.get(lang, "").split("|")):
        if " " in word:  # "இருபத்து இரண்டு": the first word means twenty
            values.setdefault(_fold(word.split()[0]), Decimal(n - n % 10))
        elif word:
            values[_fold(word)] = Decimal(n)
    for n, word in enumerate(HUNDREDS.get(lang, "").split("|"), start=1):
        if word:
            values[_fold(word)] = Decimal(n * 100)
    for n, words in enumerate(ORDINALS.get(lang, "").split("|"), start=1):
        for word in words.split("/"):
            if word and " " not in word:
                values.setdefault(_fold(word), Decimal(n))
    for word, value in EXTRA_WORDS.get(lang, {}).items():
        values[_fold(word)] = Decimal(value)
    return {w: v for w, v in values.items() if w not in _AMBIGUOUS}


def _languages_in(text: str, target_lang: str) -> Tuple[str, ...]:
    """English, the target language if its script is used here, and one language per other script."""
    target = _TWO_LETTER_CODES.get(target_lang, target_lang)
    langs = ["eng"]
    for low, high, default in _SCRIPT_LANGUAGES:
        if any(low <= ch <= high for ch in text):
            same_script = {"hin": ("hin", "mar"), "ben": ("ben", "asm")}.get(default, (default,))
            langs.append(target if target in same_script else default)
    return tuple(langs)


def _small_number(word: str, langs: Tuple[str, ...]) -> Optional[Tuple[Decimal, str]]:
    for lang in langs:
        value = _word_values(lang).get(word)
        if value is not None:
            return value, lang
    for hundred in _GLUED_HUNDREDS:  # "नऊशे", "দুইশত"
        if len(word) > len(hundred) and word.endswith(hundred):
            for lang in langs[1:]:
                value = _word_values(lang).get(word[: -len(hundred)])
                if value is not None and 0 < value < 10:
                    return value * 100, lang
    for ending in _ORDINAL_ENDINGS:
        folded = _fold(ending)
        if word.endswith(folded):
            stem = word[: -len(folded)]
            if stem in _AMBIGUOUS:
                return None
            for lang in langs[1:]:
                value = _word_values(lang).get(stem)
                if value is not None:
                    return value, lang
    return None


def _unit_size(word: str) -> Optional[int]:
    size = _UNIT_WORDS.get(word)
    if size:
        return size
    for stem, stem_size in _UNIT_STEMS:
        if word.startswith(stem) and not word[len(stem) :].startswith(_NOT_UNIT):
            return stem_size
    return None


@lru_cache(maxsize=None)
def _telugu_joined_forms() -> Tuple[Tuple[str, ...], Dict[str, str], Tuple[str, ...], Tuple[str, ...]]:
    """Number words, the same words as they look before "years", the units and the endings, all folded."""
    numbers = tuple(sorted((*_word_values("tel"), _fold("వంద")), key=len, reverse=True))
    before_years: Dict[str, str] = {}
    for number in numbers:
        for vowel in ("ు", "ి"):
            before_years.setdefault(number.removesuffix(vowel), number)
        if number.endswith(_fold("ై")):
            before_years.setdefault(number.removesuffix(_fold("ై")) + _fold("య్య"), number)
    return numbers, before_years, tuple(map(_fold, TELUGU_JOINED_UNITS)), tuple(map(_fold, TELUGU_NUMBER_ENDINGS))


@lru_cache(maxsize=4096)
def _split_joined_telugu(word: str) -> Tuple[str, ...]:
    """The number words inside one joined Telugu word, or the word itself."""
    if not "\u0c00" <= word[0] <= "\u0c7f" or _unit_size(word) or word in _word_values("tel"):
        return (word,)
    numbers, before_years, units, endings = _telugu_joined_forms()
    for years in map(_fold, TELUGU_YEARS):
        stem, found, _ = word.partition(years)
        if found and stem in before_years:
            return (before_years[stem],)
    for number in numbers:
        if word.startswith(number):
            rest = word[len(number) :]
            if rest in endings:
                return (number,)
            for unit in units:
                if rest.startswith(unit) and _unit_size(rest):
                    return (number, rest)
    return (word,)


def _count_number_words(text: str, langs: Tuple[str, ...]) -> Counter:
    """Values written in words, with their counts. `text` must have its digits blanked out."""
    found: Counter = Counter()
    for segment in re.split(r"[^\S ]+|[.,;:!?।॥۔،()\[\]|\x00]+", text):
        total: Decimal = Decimal(0)
        current: Optional[Decimal] = None
        last_unit = 0
        last_lang = ""
        quarter = Decimal(0)

        def flush() -> None:
            nonlocal total, current, last_unit, quarter
            if current is not None or last_unit:
                found[total + (current or 0)] += 1
            total, current, last_unit, quarter = Decimal(0), None, 0, Decimal(0)

        for word in (part for raw in _WORD_RE.findall(segment) for part in _split_joined_telugu(_fold(raw))):
            if word == "and" and (last_unit or (current is not None and current % 100 == 0)):
                continue
            if word in _QUARTERS:
                flush()
                quarter = _QUARTERS[word]
                continue
            size = _unit_size(word)
            if size:
                if size <= 100:
                    if current is not None and not 0 < current < 100:
                        flush()
                    current = (current or 1) * size
                else:
                    if last_unit and size >= last_unit:
                        flush()
                    total += (Decimal(1) if current is None else current) * size
                    current, last_unit = None, size
                continue
            small = _small_number(word, langs)
            if small is None:
                flush()
                continue
            value, lang = small
            value += quarter
            quarter = Decimal(0)
            if current is not None:
                joins_hundred = current > 0 and current % 100 == 0 and value < 100
                joins_tens = (
                    lang in _TENS_THEN_UNIT and lang == last_lang and current % 100 >= 20 and current % 10 == 0 and 0 < value < 10
                )
                if not (joins_hundred or joins_tens):
                    flush()
            current = value + (current or 0)
            last_lang = lang
        flush()
    return found


# ------------------------------------------------------------------
# Digits
# ------------------------------------------------------------------

_FORMULA_RE = re.compile(r"\b(?:CO2|H2O|O2|O3|N2|H2|N2O|CH4|SO2|NO2|H2SO4|NH3|HNO3|CaCO3)\b")
# Repeats are bounded so that a long run of digits, commas or tabs cannot make the search quadratic.
_NUMBER_RE = re.compile(
    r"(?P<iso>(?<![\d.])\d{4}([-/.])\d{1,2}\2\d{1,2}(?![\d]|[-/.]\d))"
    r"|(?P<dmy>(?<![\d.])\d{1,2}([-/.])\d{1,2}\4(?:\d{4}|\d{2})(?![\d]|[-/.]\d))"
    r"|(?P<section>\d{1,40}(?:\.\d{1,40}){2,20})"
    r"|(?P<grouped>(?<!\d)\d{1,3}(?:,\d{3}){1,10}(?:\.\d{1,40})?(?!\d)|(?<!\d)\d{1,2}(?:,\d{2}){1,15},\d{3}(?:\.\d{1,40})?(?!\d))"
    r"|(?P<plain>\d{1,40}(?:\.\d{1,40})?)"
)
_YEAR_RANGE_RE = re.compile(r"(?<![\d/.-])(\d{2})(\d{2})([-–/])(\d{2})(?![\d]|[-–/.]\d)")
_ROMAN_RE = re.compile(r"\b(?=[MDCLXVI])M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})\b")
_LONE_I_CONTEXT_RE = re.compile(r"(?i:chapter|part|volume|vol\.?|book|section|act|canto|appendix|unit)\s+$")
_ROMAN_DIGITS = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}


def ascii_digits(text: str) -> str:
    """Native Indic and Urdu digits as 0-9, with Arabic separators and zero-width characters removed."""
    out = []
    for ch in text or "":
        if ch in _ZERO_WIDTH:
            continue
        if ch > "\x7f":
            digit = unicodedata.decimal(ch, None)
            if digit is not None:
                ch = str(digit)
        out.append(ch)
    clean = "".join(out).replace("\u066b", ".").replace("\u066c", ",")
    return re.sub(r"(?<=\d)،(?=\d{2,3}(?!\d))", ",", clean)


def _int_key(digits: str) -> Key:
    # "05" is 5, but dropping the zero of a phone number or a code changes it.
    return ("n", str(int(digits)) if len(digits) <= 2 else digits)


def _value_key(value: Decimal) -> Key:
    return ("n", format(value.normalize(), "f"))


def _date_key(day: int, month: int, year: str) -> Optional[Key]:
    if 1 <= month <= 12 and 1 <= day <= 31:
        return ("date", year, str(month), str(day))
    return None


def _date_from(kind: str, raw: str) -> Optional[Key]:
    a, b, c = re.split(r"[-/.]", raw)
    if kind == "iso":
        return _date_key(int(c), int(b), a)
    if len(c) == 2 and "." in raw:
        return None  # 1.2.34 is a section number
    return _date_key(int(a), int(b), c) or _date_key(int(b), int(a), c)


def _find_numbers(text: str) -> List[_Number]:
    """Every number written with digits. `text` must come from `_prepare`."""
    numbers: List[_Number] = []
    pos = 0
    while True:
        m = _NUMBER_RE.search(text, pos)
        if not m:
            break
        kind, raw, pos = str(m.lastgroup), m.group(0), m.end()
        for name in ("iso", "dmy", "section", "grouped", "plain"):
            if m.group(name) is not None:
                kind = name
        readings: List[Tuple[Key, ...]] = []
        if kind in ("iso", "dmy"):
            key = _date_from(kind, raw)
            if key is None:
                if raw.count(".") == 2:
                    numbers.append(_Number(raw, ("section", raw), m.start(), m.end()))
                    continue
                parts = re.finditer(r"\d+", raw)
                numbers.extend(
                    _Number(p.group(0), _int_key(p.group(0)), m.start() + p.start(), m.start() + p.end()) for p in parts
                )
                continue
        elif kind == "section":
            key = ("section", raw)
        elif kind == "grouped":
            key = _value_key(Decimal(raw.replace(",", "")))
            readings.append(tuple(_int_key(p) for p in raw.split(",")) if "." not in raw else ())
        elif "." in raw:
            key = ("n", raw)
        else:
            key = _int_key(raw)

        if kind in ("grouped", "plain"):
            scaled, end = _read_units(text, raw, m.end())
            if scaled is not None:
                if _fold(text[m.end() : end]).strip().startswith(_ARAB):
                    readings.append((key,))
                key, pos = _value_key(scaled), end
        numbers.append(_Number(text[m.start() : pos], key, m.start(), pos, tuple(r for r in readings if r)))
    return _add_range_readings(text, numbers)


def _read_units(text: str, raw: str, end: int) -> Tuple[Optional[Decimal], int]:
    """Reads "5 lakh 20 thousand" from the 5 onwards. Returns the value and where it ends."""
    total: Optional[Decimal] = None
    coefficient, last_size = Decimal(raw.replace(",", "")), None
    while True:
        m = re.compile(r"[ \t]{0,40}(?:-[ \t]{0,40})?\n?(" + _WORD_RE.pattern + ")").match(text, end)
        size = _unit_size(_fold(m.group(1))) if m else None
        if not m or not size or (last_size and size >= last_size):
            return total, end
        total = (total or Decimal(0)) + coefficient * size
        end, last_size = m.end(), size
        following = re.compile(r"[ \t]{1,40}(\d{1,40})(?![\d.,/:-])").match(text, end)
        word_after = re.compile(r"[ \t]{0,40}(" + _WORD_RE.pattern + ")").match(text, following.end()) if following else None
        if not following or not word_after or not _unit_size(_fold(word_after.group(1))):
            return total, end
        coefficient = Decimal(following.group(1))
        end_of_number = following.end()
        next_size = _unit_size(_fold(word_after.group(1)))
        if next_size is None or next_size >= size:
            return total, end
        end = end_of_number


def _add_range_readings(text: str, numbers: List[_Number]) -> List[_Number]:
    """In "5-10 lakh" the 5 may also be read as 5 lakh."""
    for i in range(len(numbers) - 1):
        low, high = numbers[i], numbers[i + 1]
        if low.key[0] != "n" or high.key[0] != "n" or text[low.end : high.start].strip() not in ("-", "–", "—"):
            continue
        digits = re.match(r"[\d,.]+", high.raw)
        if digits and digits.group(0).rstrip(".,") != high.raw:
            size = Decimal(high.key[1]) / Decimal(digits.group(0).replace(",", "").rstrip("."))
            reading = (_value_key(Decimal(low.key[1]) * size),)
            numbers[i] = _Number(low.raw, low.key, low.start, low.end, low.readings + (reading,))
    return numbers


# A scan reads the 1 in "100" as the letter l. Behind a number, "5l" may be 5 litres.
_SCANNED_ONE_RE = re.compile(r"(?<![^\W_])l(?=\d\d)|(?<=\d)l(?=\d)")


def _prepare(text: str) -> str:
    clean = _FORMULA_RE.sub(" ", _SCANNED_ONE_RE.sub("1", ascii_digits(text)))
    clean = re.sub(r"(?<![\d/.])11/111(?![\d/.])", "II/III", clean)  # a scan of the Roman numerals
    # 1756-57 is 1756-1757 (but 1950-12 may be a month, and 1756-23 is not a range of years).
    return _YEAR_RANGE_RE.sub(
        lambda m: f"{m[1]}{m[2]}{m[3]}{m[1]}{m[4]}" if int(m[4]) > int(m[2]) and int(m[4]) > 12 else m[0], clean
    )


def _roman_numbers(text: str) -> Counter:
    found: Counter = Counter()
    for m in _ROMAN_RE.finditer(text):
        numeral = m.group(0)
        if len(numeral) == 1 and not _LONE_I_CONTEXT_RE.search(text[max(0, m.start() - 20) : m.start()]):
            continue
        digits = [_ROMAN_DIGITS[ch] for ch in numeral]
        found[Decimal(sum(-d if d < nxt else d for d, nxt in zip(digits, digits[1:] + [0])))] += 1
    return found


# ------------------------------------------------------------------
# Comparison
# ------------------------------------------------------------------

_MAX_PARTNER_SEARCH = 400


class _Side:
    """One of the two texts: its digits that still have no partner, and its number words."""

    def __init__(self, text: str, target_lang: str) -> None:
        self.text = _prepare(text)
        self.left = _find_numbers(self.text)
        blanked = list(self.text)
        for number in self.left:
            blanked[number.start : number.end] = "\x00" * (number.end - number.start)
        self.word_text = "".join(blanked)
        self.words = _count_number_words(self.word_text, _languages_in(self.word_text, target_lang))
        self.words.update(_roman_numbers(self.word_text))

    def take(self, keys: Tuple[Key, ...]) -> Optional[List[_Number]]:
        """Removes and returns unmatched numbers with these keys, in this order, or changes nothing."""
        for start in range(len(self.left) - len(keys) + 1):
            window = self.left[start : start + len(keys)]
            if all(n.key == k for n, k in zip(window, keys)):
                del self.left[start : start + len(keys)]
                return window
        return None


def _cancel_equal(a: _Side, b: _Side) -> None:
    shared = Counter(n.key for n in a.left) & Counter(n.key for n in b.left)
    for side in (a, b):
        budget = Counter(shared)
        kept = []
        for number in side.left:
            if budget[number.key] > 0:
                budget[number.key] -= 1
            else:
                kept.append(number)
        side.left = kept


def _same_date(a: Key, b: Key) -> bool:
    short_year = len(a[1]) == 2 or len(b[1]) == 2
    return a[2:] == b[2:] and (a[1] == b[1] or (short_year and a[1][-2:] == b[1][-2:]))


def _names_month(text: str, month: int) -> bool:
    stems = _MONTHS[month - 1]
    for raw_word in _WORD_RE.findall(text):
        word = _fold(raw_word)
        if word == stems[0][:3] or any(word == s or (len(s) > 3 and word.startswith(s)) for s in stems):
            return True
    return False


def _find_partner(number: _Number, other: _Side) -> bool:
    """Looks in `other` for the same number written differently, and uses it up."""
    if any(other.take(reading) for reading in number.readings):
        return True
    for candidate in other.left:
        if (number.key,) in candidate.readings:
            other.left.remove(candidate)
            return True

    if number.key[0] == "date":
        for candidate in other.left:
            if candidate.key[0] == "date" and _same_date(number.key, candidate.key):
                other.left.remove(candidate)
                return True
        _, year, month, day = number.key
        # 05/12/1950 is read as 5 December or as May 12, whichever the other text spells out.
        for m, d in {(int(month), day), (int(day), month)}:
            if m > 12:
                continue
            for keys in ((("n", d), ("n", year)), (("n", year), ("n", d))):
                before = list(other.left)
                pair = other.take(keys)
                if pair and pair[1].start - pair[0].end <= 30:
                    if _names_month(other.text[max(0, pair[0].start - 20) : pair[1].end + 20], m):
                        return True
                other.left = before
        return False

    if number.key[0] == "n" and re.fullmatch(r"\d+\.\d+", number.key[1]):
        chapter, verse = number.key[1].split(".")
        before = list(other.left)
        pair = other.take((_int_key(chapter), _int_key(verse)))
        if pair:
            between = other.text[pair[0].end : pair[1].start]
            nearby = other.text[max(0, pair[0].start - 20) : pair[1].start]
            words = [_fold(w) for w in _WORD_RE.findall(nearby)]
            if between.strip() == ":" or (len(between) <= 25 and any(w.startswith(_VERSE) for w in words)):
                return True
            other.left = before
    return False


def compare_numbers(reference: str, output: str, *, target_lang: str = "hin") -> NumberDiff:
    """Numbers of `reference` that `output` lost or changed, and numbers that `output` invented."""
    lang = (target_lang or "hin").strip().lower()
    ref, out = _Side(reference, lang), _Side(output, lang)
    _cancel_equal(ref, out)

    # Hundreds of differences are a wrong page, not another way of writing it, and the search is quadratic.
    if max(len(ref.left), len(out.left)) <= _MAX_PARTNER_SEARCH:
        for side, other in ((ref, out), (out, ref)):
            for number in list(side.left):
                if number in side.left and _find_partner(number, other):
                    side.left.remove(number)

    for side, other in ((ref, out), (out, ref)):
        spare = other.words - side.words  # words the other text has beyond those it shares with this one
        unexplained = []
        for number in side.left:
            value = Decimal(number.key[1]) if number.key[0] == "n" else None
            if value is not None and spare[value] > 0:
                spare[value] -= 1
            else:
                unexplained.append(number)
        side.left = unexplained

    return NumberDiff([n.raw.strip() for n in ref.left], [n.raw.strip() for n in out.left])
