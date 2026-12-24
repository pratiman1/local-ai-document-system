"""
exporters/index_matching.py
---------------------------
Finds the translation of each index entry in the translated text of the index pages. Translations keep the page
numbers but not always the lines: an entry may be cut like the printed lines, stand on the page before or after,
or appear in another order.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from itertools import permutations
from statistics import median
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from extractors.index_pages import IndexEntry, heading_of, number_run

_SAME_NUMBERS_TRIED = 6
_CLEARLY_BETTER = 0.12


@dataclass
class IndexMatch:
    # One text for each entry. "" stands for an entry without a translation.
    texts: List[str]
    # The lines of each page that belong to no entry.
    rest: Dict[int, List[str]]
    # Entries with the same page numbers as another one, whose translations may be exchanged.
    doubtful: List[int] = field(default_factory=list)


@dataclass
class _Line:
    page: int
    text: str
    used: bool = False

    def __post_init__(self) -> None:
        self.numbers = number_run(self.text)
        self.has_words = any(c.isalpha() for c in self.text)


def _whole_lines(page_text: str) -> List[str]:
    return [" ".join(ln.split()) for ln in page_text.splitlines() if ln.strip()]


def _separate_lines(page_text: str) -> List[str]:
    """One line for each entry, also where a translation runs several entries together."""
    lines: List[str] = []
    for line in page_text.splitlines():
        parts = re.split(r"(?<=\d)[.;]?\s+(?=[^\W\d_])", line.strip())
        lines.extend(part.strip() for part in parts if part.strip())
    return lines


def _rejoin_wrapped(page_text: str) -> List[str]:
    """A translation that kept the printed line breaks: page numbers that run on join the line of their entry."""
    lines: List[str] = []
    for line in _whole_lines(page_text):
        if lines and line[0].isdigit() and lines[-1].endswith((",", "\u060c")):
            lines[-1] = f"{lines[-1]} {line}"
        else:
            lines.append(line)
    return _separate_lines("\n".join(lines))


def _begins(numbers: Sequence[int], entry: Sequence[int]) -> bool:
    return bool(numbers) and tuple(entry[: len(numbers)]) == tuple(numbers)


def _sound(text: str) -> str:
    """The consonants of a text in rough Latin classes, by which names and loanwords are recognised."""
    classes = {
        "k": "k", "q": "k", "x": "k", "c": "k", "g": "g", "j": "j", "z": "j", "t": "t", "d": "d", "n": "n", "p": "p",
        "f": "p", "b": "b", "v": "b", "w": "b", "m": "m", "y": "y", "r": "r", "l": "l", "s": "s", "h": "h",
    }  # fmt: skip
    out = []
    for char in unicodedata.normalize("NFD", text.casefold()):
        if char.isascii():
            letter = char
        else:
            name = unicodedata.name(char, "")
            sign = re.search(r"(?:LETTER|SIGN) (?:[A-Z]+ )*?([A-Z]+)$", name)
            word = sign.group(1) if sign else ""
            if word in ("ANUSVARA", "CANDRABINDU"):
                letter = "n"
            elif word.startswith("CH") or word in ("CA", "CHA"):
                letter = "c"
            else:
                letter = word[:1].lower()
        if letter in classes:
            out.append(classes[letter])
    return "".join(out)


def _likeness(a: str, b: str) -> float:
    return SequenceMatcher(None, _sound(a), _sound(b), False).ratio()


def match_index(entries: Sequence[Tuple[int, IndexEntry]], text_by_page: Dict[int, str]) -> IndexMatch:
    """`entries` are the entries of an index in printed order, each with its page."""
    pages = sorted(text_by_page)
    lines: List[_Line] = []
    found: List[Optional[int]] = [None] * len(entries)
    for page in pages:
        own = [i for i, (p, _) in enumerate(entries) if p == page]
        best: Tuple[List[Tuple[int, int]], List[_Line]] = ([], [])
        for at, split in enumerate((_whole_lines, _separate_lines, _rejoin_wrapped)):
            candidate = [_Line(page, text) for text in split(text_by_page[page])]
            matcher = SequenceMatcher(
                None, [number_run(entries[i][1].text) for i in own], [ln.numbers for ln in candidate], False
            )
            pairs = [
                (own[block.a + k], block.b + k)
                for block in matcher.get_matching_blocks()
                for k in range(block.size)
                if candidate[block.b + k].has_words
            ]
            if at == 0 or len(pairs) > len(best[0]):
                best = (pairs, candidate)
        for i, line in best[0]:
            found[i] = len(lines) + line
            best[1][line].used = True
        lines += best[1]

    _match_out_of_order(entries, lines, found)
    _match_without_numbers(entries, lines, found)
    _match_between_neighbours(entries, lines, found)
    doubtful = _settle_same_numbers(entries, lines, found)

    texts = [_entry_text(entry, lines, at) for (_, entry), at in zip(entries, found)]
    _add_separated_halves(entries, lines, found, texts)
    # Page numbers that run over from another page read the same in every language.
    texts = [text or ("" if any(map(str.isalpha, e.text)) else e.text) for text, (_, e) in zip(texts, entries)]
    rest: Dict[int, List[str]] = {page: [] for page in pages}
    for line in lines:
        # A single letter is one of those above the groups of entries, which are drawn anew.
        if not line.used and line.has_words and sum(c.isalnum() for c in line.text) > 1:
            rest[line.page].append(line.text)
    return IndexMatch(texts, rest, doubtful)


def _match_out_of_order(
    entries: Sequence[Tuple[int, IndexEntry]], lines: List[_Line], found: List[Optional[int]]
) -> None:
    """A line whose numbers begin those of an entry is its first line, wherever it stands. Longest first."""
    pairs = []
    for i, (page, entry) in enumerate(entries):
        numbers = number_run(entry.text)
        if found[i] is not None or not numbers:
            continue
        expected = _expected_place(i, entries, lines, found)
        for at, line in enumerate(lines):
            if line.used or not line.has_words or abs(line.page - page) > 1 or not _begins(line.numbers, numbers):
                continue
            complete = line.numbers == numbers
            pairs.append((not complete, -len(line.numbers), line.page != page, abs(at - expected), i, at))
    for *_, i, at in sorted(pairs):
        if found[i] is None and not lines[at].used:
            found[i] = at
            lines[at].used = True


def _expected_place(
    i: int, entries: Sequence[Tuple[int, IndexEntry]], lines: Sequence[_Line], found: Sequence[Optional[int]]
) -> float:
    """Where the line of an entry should stand, judged by the nearest entry that was found."""
    for step in range(1, len(entries)):
        for near in (i - step, i + step):
            if 0 <= near < len(entries) and found[near] is not None:
                return found[near] + (i - near)
    page = entries[i][0]
    return next((at for at, line in enumerate(lines) if line.page == page), 0)


def _match_without_numbers(
    entries: Sequence[Tuple[int, IndexEntry]], lines: List[_Line], found: List[Optional[int]]
) -> None:
    """A heading above its sub-entries or a "see" reference is known only by the entries around it."""

    def free(at: int) -> bool:
        return 0 <= at < len(lines) and not lines[at].used and lines[at].has_words and not lines[at].numbers

    for i, (_, entry) in enumerate(entries):
        if found[i] is not None or number_run(entry.text) or entry.is_letter:
            continue
        at = None
        if i and found[i - 1] is not None:
            after = found[i - 1] + 1
            while after < len(lines) and not lines[after].has_words:
                after += 1
            at = after if free(after) else None
        if at is None and i + 1 < len(entries) and found[i + 1] is not None and free(found[i + 1] - 1):
            at = found[i + 1] - 1
        if at is not None:
            found[i] = at
            lines[at].used = True


def _match_between_neighbours(
    entries: Sequence[Tuple[int, IndexEntry]], lines: List[_Line], found: List[Optional[int]]
) -> None:
    """The only line between two found neighbours belongs to the entry between them, if its numbers were damaged."""
    for i in range(len(entries)):
        if found[i] is not None or entries[i][1].is_letter or not number_run(entries[i][1].text):
            continue
        before = found[i - 1] if i else -1
        after = found[i + 1] if i + 1 < len(entries) else len(lines)
        if before is None or after is None or before >= after:
            continue
        between = [at for at in range(before + 1, after) if not lines[at].used and lines[at].has_words]
        numbered = [at for at in between if lines[at].numbers]
        if len(numbered) == 1:
            found[i] = numbered[0]
            lines[numbered[0]].used = True


def _settle_same_numbers(
    entries: Sequence[Tuple[int, IndexEntry]], lines: List[_Line], found: List[Optional[int]]
) -> List[int]:
    """
    Entries with the same page numbers can only be told apart by their order. Where the translation is out of
    order, similar sounding words decide, and the entries are reported if those do not settle it.
    """
    groups: Dict[Tuple[int, ...], List[int]] = {}
    for i, (_, entry) in enumerate(entries):
        if found[i] is not None and number_run(entry.text):
            groups.setdefault(lines[found[i]].numbers, []).append(i)
    scrambled: Set[int] = set()
    for page in {p for p, _ in entries}:
        places = [found[i] for i, (p, _) in enumerate(entries) if p == page and found[i] is not None]
        if any(a > b for a, b in zip(places, places[1:])):
            scrambled.add(page)
    doubtful: List[int] = []
    for group in groups.values():
        near = [i for i in group if entries[i][0] in scrambled]
        if len(near) < 2:
            continue
        if len(near) > _SAME_NUMBERS_TRIED:
            doubtful += near
            continue
        places = sorted(found[i] for i in near)
        alike = {(i, at): _likeness(entries[i][1].heading, heading_of(lines[at].text)) for i in near for at in places}
        ranked = sorted(
            ((sum(alike[i, at] for i, at in zip(near, order)), order) for order in permutations(places)),
            key=lambda pair: -pair[0],
        )
        if ranked[0][0] - ranked[1][0] < _CLEARLY_BETTER:
            doubtful += near
            if ranked[0][0] - next(score for score, order in ranked if list(order) == places) < _CLEARLY_BETTER:
                ranked[0] = (0.0, tuple(places))
        for i, at in zip(near, ranked[0][1]):
            found[i] = at
    return sorted(doubtful)


def _entry_text(entry: IndexEntry, lines: List[_Line], at: Optional[int]) -> str:
    if at is None:
        return ""
    text = lines[at].text
    # Printed lines without a number before the first one with a number: the heading was wrapped there too.
    wrapped = next((n for n, line in enumerate(entry.lines) if number_run(line)), 0)
    for before in range(at - 1, max(-1, at - 1 - wrapped), -1):
        line = lines[before]
        if line.used or not line.has_words or line.numbers or line.page != lines[at].page:
            break
        text = f"{line.text} {text}"
        line.used = True
    if number_run(text) == number_run(entry.text):
        return text
    # The numbers of the source are right, whatever the translation did to them.
    tail = entry.text[len(entry.heading) :]
    return heading_of(text) + tail if heading_of(text) and not any(c.isalpha() for c in tail) else ""


def _add_separated_halves(
    entries: Sequence[Tuple[int, IndexEntry]], lines: List[_Line], found: Sequence[Optional[int]], texts: List[str]
) -> None:
    """An entry in two printed lines may have been translated as two, which then stand far apart on the page."""
    ratios = [len(heading_of(t)) / len(e.heading) for t, (_, e) in zip(texts, entries) if t and e.heading]
    scale = median(ratios) if ratios else 1.0
    for i, (page, entry) in enumerate(entries):
        expected = scale * len(entry.heading)
        if not texts[i] or len(entry.lines) < 2 or number_run(entry.lines[0]):
            continue
        if len(heading_of(texts[i])) > 0.6 * expected:
            continue
        free = [ln for ln in lines if ln.page == page and not ln.used and ln.has_words and not ln.numbers]
        missing = expected - len(heading_of(texts[i]))
        fitting = [ln for ln in free if 0.5 * missing <= len(ln.text) <= 2.0 * missing]
        if len(fitting) == 1:
            texts[i] = f"{fitting[0].text} {texts[i]}"
            fitting[0].used = True


def settle_with_translation(
    match: IndexMatch, entries: Sequence[Tuple[int, IndexEntry]], translate: Callable[[List[str]], List[str]]
) -> None:
    """Asks for a fresh translation of the doubtful entries, and gives each the saved text that is most like it."""
    if not match.doubtful:
        return
    fresh = dict(zip(match.doubtful, translate([entries[i][1].heading for i in match.doubtful])))
    groups: Dict[Tuple[int, ...], List[int]] = {}
    for i in match.doubtful:
        groups.setdefault(number_run(match.texts[i]), []).append(i)
    left = []
    for group in groups.values():
        if len(group) < 2 or len(group) > _SAME_NUMBERS_TRIED:
            left += group
            continue
        texts = [match.texts[i] for i in group]

        def total(order: Sequence[str]) -> float:
            return sum(
                SequenceMatcher(None, fresh[i], heading_of(text), False).ratio() for i, text in zip(group, order)
            )

        ranked = sorted(permutations(texts), key=total, reverse=True)
        if total(ranked[0]) - total(ranked[1]) < _CLEARLY_BETTER:
            left += group
        for i, text in zip(group, ranked[0]):
            match.texts[i] = text
    match.doubtful = sorted(left)
