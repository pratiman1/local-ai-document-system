"""
exporters/page_openings.py
--------------------------
Older translations put a paragraph that runs over a page break whole on its first page. Where that page was
polished afterwards, the part of the second page was cut off, and the second page starts without its first lines.
Here those lines go back to the page they are printed on.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pymupdf

from exporters.text_sharing import align_with_regions
from extractors.block_preparer import build_document_translation_units
from extractors.table_cells import TABLE_ROW
from translation.page_joins import CONTINUATION, CONTINUES_ON_PAGE, OWN_TEXT, cut_text

_NOT_IN_PAGE_TEXT = ("header", "footer", "page_number")
# A page counts as one without its first lines only if its text fits clearly better without them.
_CLEARLY_BETTER = 5.0
_SAME_TEXT = 0.6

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


def _joined_part(text: str, units: Sequence[Unit], at: int) -> Tuple[str, str]:
    """The joined paragraph in the text of its first page as (own part, rest), or empty if only the own part is there."""
    own, whole = str(units[at]["meta"][OWN_TEXT]), str(units[at]["english_text"])
    shares, cost = _fit(text, units, {})
    if not text.strip() or cost >= _fit(text, units, {at: own})[1]:
        return "", ""
    return cut_text(shares.get(str(at), ""), len(own) / max(1.0, float(len(whole))))


def _is_in(part: str, text: str) -> bool:
    """Whether a text holds a passage, perhaps in slightly other words."""
    words, all_words = part.split(), text.split()
    step = max(1, len(words) // 3)
    return any(
        SequenceMatcher(None, words, all_words[i : i + len(words)], False).ratio() >= _SAME_TEXT
        for i in range(0, max(1, len(all_words) - len(words) + step), step)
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
        with_opening = _fit(next_text, next_units, {})[1]
        if with_opening - _fit(next_text, next_units, {opening: ""})[1] < _CLEARLY_BETTER:
            continue
        own, rest = _joined_part(text, units, at)
        in_place = f"{own} {rest}"
        if rest and text.count(in_place) == 1:
            text_by_page[number] = text.replace(in_place, own)
            text_by_page[following] = f"{rest}\n\n{next_text}"
            moved.append(following)
            continue
        rest = _joined_part(first_drafts.get(number, ""), units, at)[1]
        if rest and not _is_in(rest, text) and not _is_in(rest, next_text):
            text_by_page[following] = f"{rest}\n\n{next_text}"
            from_draft.append(following)
    return moved, from_draft
