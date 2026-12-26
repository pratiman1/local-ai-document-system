"""
exporters/page_openings.py
--------------------------
Older translations put a paragraph that runs over a page break whole on its first page. Where that page was
polished afterwards, the part of the second page was cut off, and the second page starts without its first lines.
Here those lines go back to the page they are printed on. Where both pages hold them, the first page is cut.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pymupdf

from exporters.text_sharing import align_with_regions
from extractors.block_preparer import build_document_translation_units
from extractors.table_cells import CELL_SEPARATOR, TABLE_ROW
from translation.page_joins import CONTINUATION, CONTINUES_ON_PAGE, OWN_TEXT, cut_text

_NOT_IN_PAGE_TEXT = ("header", "footer", "page_number")
# A page counts as one without its first lines only if its text fits clearly better without them.
_CLEARLY_BETTER = 4.0
# Share of the words of a passage that stand in a text with the same content, also after polishing.
_SAME_CONTENT = 0.3
# In a short passage a few words that stand there by chance weigh more.
_SHORT_PASSAGE, _SAME_SHORT_CONTENT = 8, 0.5
# A clause whose words stand on the next page to a smaller share than this is not there.
_SMALLEST_CLAUSE, _CLAUSE_IS_THERE = 5, 0.25
# So many first words of the next page, found in the text of this one, are where that page begins.
_SAME_OPENING = 4
# So few words after the last mark are no part of a clause that can stand at a page end.
_TORN_CLAUSE = 3

Unit = Dict[str, Any]


def _blocks(text: str) -> List[List[str]]:
    blocks = [[line.strip() for line in block.splitlines() if line.strip()] for block in re.split(r"\n\s*\n", text)]
    return [block for block in blocks if block]


def _as_regions(units: Sequence[Unit], replaced: Mapping[int, str]) -> List[Dict[str, Any]]:
    """Units in the form of text regions. `replaced` has other source texts by position, "" leaves a unit out."""
    regions = []
    for i, unit in enumerate(units):
        text = replaced.get(i, str(unit.get("english_text") or ""))
        if not text.strip() or unit.get("block_type") in _NOT_IN_PAGE_TEXT:
            continue
        row = (unit.get("meta") or {}).get(TABLE_ROW)
        regions.append({
            "region_id": str(i), "text": text, "bbox": unit["bbox"], "font_size": unit.get("font_size") or 11.0,
            **({} if row is None else {TABLE_ROW: row}),
        })  # fmt: skip
    return regions


def _fit(text: str, units: Sequence[Unit], replaced: Mapping[int, str]) -> Tuple[Dict[str, str], float]:
    return align_with_regions(_blocks(text), _as_regions(units, replaced))


def _paragraph(shares: Mapping[str, str], at: int) -> str:
    """The text of one paragraph, without a line of its neighbours that was counted to it."""
    return max(shares.get(str(at), "").split("\n"), key=len)


def _pause_after(word: str) -> float:
    """How well a page break fits after a word. The mark may stand before a closing quotation mark or a note number."""
    mark = re.search(r"([.!?।॥۔])(?:[\"'”’“‘»)\]]*|(?<=\D.)[\d\"'”’“‘»()\[\]]*)$", word)
    return 1.5 if mark else 1.0 if word[-1] in ",;:،؛" else 0.0


def _cut_after(whole: str, own_text: str, share: float, weights: Mapping[str, float]) -> Tuple[str, str]:
    """
    Divides a paragraph where another wording of its first part ends, so that no words are lost or repeated at the
    page break. Words of the first part belong before the cut, all others after it.
    """
    words = whole.split()
    expected = share * len(words)
    left = Counter(_bare(word) for word in own_text.split())
    last = {_bare(word) for word in own_text.split()[-6:]}
    rare = max(weights.values(), default=1.0) or 1.0
    score, best = 0.0, (float("-inf"), 0)
    for i, word in enumerate(words[:-1], start=1):
        known = left[_bare(word)] > 0
        left[_bare(word)] -= known
        # "In" or "and" may stand anywhere, so such a word does not pull the cut behind it.
        telling = min(1.0, 0.2 + 1.2 * weights.get(_bare(word), rare) / rare)
        score += (1.5 if _bare(word) in last else 1.0) * telling if known else -0.5
        end = _pause_after(word)
        best = max(best, (score + end - 0.15 * abs(i - expected), i))
    return " ".join(words[: best[1]]), " ".join(words[best[1] :])


def _bare(word: str) -> str:
    return word.strip(".,;:!?।॥۔،؛\"'“”‘’()[]").casefold()


def _cut_before(whole: str, next_text: str, share: float, weights: Mapping[str, float]) -> Tuple[str, str]:
    """Divides a paragraph where another wording of its last part begins."""
    words = whole.split()
    left = Counter(_bare(word) for word in next_text.split())
    rare = max(weights.values(), default=1.0) or 1.0
    score, best = 0.0, (float("-inf"), 0)
    for i in range(len(words) - 1, 0, -1):
        word = _bare(words[i])
        known = left[word] > 0
        left[word] -= known
        score += min(1.0, 0.2 + 1.2 * weights.get(word, rare) / rare) if known else -0.5
        end = _pause_after(words[i - 1])
        best = max(best, (score + end - 0.15 * abs(i - share * len(words)), i))
    return " ".join(words[: best[1]]), " ".join(words[best[1] :])


def _missing_words(rest: str, near: str, weights: Mapping[str, float]) -> int:
    """How many words of `rest`, counted from its start, must stay so that no clause is lost: 0 if `near` has them all."""
    known, rare = Counter(_bare(word) for word in near.split()), max(weights.values(), default=1.0)
    words, start, needed = rest.split(), 0, 0
    for i, word in enumerate(words, start=1):
        if i < len(words) and (not _pause_after(word) or i - start < _SMALLEST_CLAUSE):
            continue
        clause = Counter(_bare(w) for w in words[start:i])
        total = sum(n * weights.get(w, rare) for w, n in clause.items())
        found = sum(n * weights.get(w, rare) for w, n in (clause & known).items())
        if i - start >= _SMALLEST_CLAUSE and found < _CLAUSE_IS_THERE * total:
            needed = i
        start = i
    return needed


def _before_same_opening(whole: str, opening: str, next_text: str, weights: Mapping[str, float]) -> Optional[str]:
    """
    The part of a joined paragraph before the words with which the next page begins, or None if they are not in it.
    The next page may then go on in other words, too far from these to show by themselves where the cut belongs.
    """
    words = whole.split()
    bare, head = [_bare(word) for word in words], [_bare(word) for word in opening.split()[:_SAME_OPENING]]
    at = next((i for i in range(len(words)) if len(head) == _SAME_OPENING and bare[i : i + len(head)] == head), None)
    if at is None:
        return None
    # A few words after a comma read on overleaf, such as "and so". After a sentence end they would stand alone.
    start = next((i for i in range(at, 0, -1) if _pause_after(words[i - 1])), 0)
    if start < at and (at - start > _TORN_CLAUSE or not start or _pause_after(words[start - 1]) != 1.0):
        return None
    rest = words[at:]
    # The paragraph may break off inside a sentence, which the next page says whole.
    last = next((i for i in range(len(rest), 0, -1) if _pause_after(rest[i - 1]) == 1.5), len(rest))
    said = " ".join(rest[:last])
    near = " ".join(next_text.split()[: 2 * len(rest)])
    if not _holds(near, said, weights) or _missing_words(said, near, weights):
        return None
    return " ".join(words[:at])


def _without_repeated_end(
    whole: str, opening: str, next_text: str, share: float, weights: Mapping[str, float]
) -> Optional[str]:
    """The part of a joined paragraph before the words that the next page says again, or None if it doesn't."""
    before = _before_same_opening(whole, opening, next_text, weights)
    if before is not None:
        return before
    own, rest = _cut_before(whole, opening, share, weights)
    if not own or not rest:
        return None
    words = own.split()
    if not _pause_after(words[-1]) and (len(words) == 1 or _pause_after(words[-2]) == 1.5):
        # One word of the next sentence is no beginning that a reader can use.
        own, rest = " ".join(words[:-1]), f"{words[-1]} {rest}"
    near = " ".join(next_text.split()[: 2 * len(rest.split())])
    if not _holds(near, rest, weights):
        return None
    # Saying something twice is better than losing it.
    kept = _missing_words(rest, near, weights)
    words, rest_words = own.split(), rest.split()
    begun = next((n for n, word in enumerate(reversed(words)) if _pause_after(word)), len(words))
    # A name may stand here in both scripts, the second one in brackets.
    if begun and len(re.sub(r"\([^()]*\)", " ", " ".join(words[-begun:])).split()) <= _TORN_CLAUSE:
        # The page would end with the first words of a clause, perhaps only a name.
        kept = max(kept, next((i for i, word in enumerate(rest_words, start=1) if _pause_after(word)), len(rest_words)))
    return " ".join([own, *rest_words[:kept]]).strip()


def _joined_part(text: str, units: Sequence[Unit], at: int, clearly_by: float = 0.0) -> str:
    """The joined paragraph in the text of its first page, or "" if only the part of that page is there."""
    own = str(units[at]["meta"][OWN_TEXT])
    shares, cost = _fit(text, units, {})
    if not text.strip() or cost >= _fit(text, units, {at: own})[1] - clearly_by:
        return ""
    joined = _paragraph(shares, at)
    # A row of a table is never part of a paragraph that runs over the page break.
    return "" if CELL_SEPARATOR in joined else joined


def _word_weights(texts: Sequence[str]) -> Dict[str, float]:
    """How much a word tells about a passage: little if it stands on every page of the book."""
    pages = Counter(word for text in texts for word in {_bare(w) for w in text.split()})
    return {word: math.log((len(texts) + 1) / count) for word, count in pages.items()}


def _holds(text: str, passage: str, weights: Mapping[str, float]) -> bool:
    """Whether a part of a text says the same as a passage, perhaps in other words."""
    words, passage_words = [_bare(w) for w in text.split()], Counter(_bare(w) for w in passage.split())
    size, rare = sum(passage_words.values()), max(weights.values(), default=1.0)

    def weight(counted: Counter) -> float:
        return sum(n * weights.get(word, rare) for word, n in counted.items())

    needed = _SAME_CONTENT if size >= _SHORT_PASSAGE else _SAME_SHORT_CONTENT
    return any(
        weight(Counter(words[i : i + size + size // 4]) & passage_words) >= needed * weight(passage_words)
        for i in range(0, max(1, len(words) - size + 1), max(1, size // 5))
    )


def restore_page_openings(
    doc: pymupdf.Document, text_by_page: Dict[int, str], first_drafts: Mapping[int, str], keep: Sequence[int] = ()
) -> Tuple[List[int], List[int]]:
    """
    Changes `text_by_page`. Returns the pages that got their first lines back from the page before, and those that
    got them from the first translation, which nobody has polished. Pages in `keep`, such as those that an editor
    has approved, are not changed.
    """
    moved: List[int] = []
    from_draft: List[int] = []
    weights = _word_weights([text for text in text_by_page.values() if text.strip()])
    units_of = {int(n): units for n, units in build_document_translation_units(doc)["pages"].items()}
    for number, units in sorted(units_of.items()):
        at: Optional[int] = next((i for i, u in enumerate(units) if (u.get("meta") or {}).get(CONTINUES_ON_PAGE)), None)
        if at is None:
            continue
        following = int(units[at]["meta"][CONTINUES_ON_PAGE])
        text, next_text = text_by_page.get(number, ""), text_by_page.get(following, "")
        if number in keep or following in keep or not text.strip() or not next_text.strip():
            continue
        next_units = units_of.get(following, [])
        opening = next((i for i, u in enumerate(next_units) if u.get("block_type") == CONTINUATION), None)
        if opening is None:
            continue
        own_source = str(units[at]["meta"][OWN_TEXT])
        share = len(own_source) / max(1.0, float(len(str(units[at]["english_text"]))))
        next_shares, with_opening = _fit(next_text, next_units, {})
        if with_opening - _fit(next_text, next_units, {opening: ""})[1] < _CLEARLY_BETTER:
            # The next page has its first lines. If they stand at the end of this page too, they are said twice.
            whole = _joined_part(text, units, at, _CLEARLY_BETTER)
            own = _without_repeated_end(whole, _paragraph(next_shares, opening), next_text, share, weights)
            if own is not None and whole and text.count(whole) == 1:
                text_by_page[number] = text.replace(whole, own).strip()
            continue
        whole = _joined_part(text, units, at)
        own, rest = cut_text(whole, share)
        if rest and text.count(whole) == 1:
            # The next page may say the same in a paragraph that doesn't look like its first lines.
            start = " ".join(next_text.split()[: 2 * len(rest.split())])
            if _holds(start, rest, weights):
                unrepeated = _without_repeated_end(whole, start, next_text, share, weights)
                if unrepeated is None:
                    unrepeated = " ".join([own, *rest.split()[: _missing_words(rest, start, weights)]])
                text_by_page[number] = text.replace(whole, unrepeated).strip()
                continue
            text_by_page[number] = text.replace(whole, own)
            text_by_page[following] = f"{rest}\n\n{next_text}"
            moved.append(following)
            continue
        whole = _joined_part(first_drafts.get(number, ""), units, at)
        polished = _paragraph(_fit(text, units, {at: own_source})[0], at)
        rest = _cut_after(whole, polished, share, weights)[1] if whole else ""
        # The first lines of the next page and the last ones of this page may hold it in other words.
        near = 2 * len(rest.split())
        if rest and not _holds(" ".join(next_text.split()[:near]), rest, weights) and not _holds(polished, rest, weights):
            text_by_page[following] = f"{rest}\n\n{next_text}"
            from_draft.append(following)
    return moved, from_draft
