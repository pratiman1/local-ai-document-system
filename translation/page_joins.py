"""
translation/page_joins.py
-------------------------
A paragraph that runs over a page break is translated as one text, because half a sentence translates badly.
The unit builder puts it on its first page. Here each page gets its own part back, so that both pages hold
the text that is printed on them.
"""

from __future__ import annotations

import re
from extractors.table_cells import CELL_SEPARATOR, TABLE_ROW
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

# The rest of a paragraph that was joined to the page before. Its unit keeps the place on the page.
CONTINUATION = "continuation"
CONTINUES_ON_PAGE = "continues_on_page"
OWN_TEXT = "own_text"
JOINED_TYPE = "joined_type"


def has_continuation(units: Sequence[Dict[str, Any]]) -> bool:
    return any(u.get("block_type") == CONTINUATION for u in units)


def shares_a_paragraph(units: Sequence[Dict[str, Any]]) -> bool:
    return has_continuation(units) or any((u.get("meta") or {}).get(CONTINUES_ON_PAGE) for u in units)


def page_text_from_units(units: Sequence[Dict[str, Any]]) -> str:
    """Page text without running headers, page numbers and the rest of a paragraph from the page before."""
    parts: List[str] = []
    headers: List[str] = []
    row: Any = None
    for unit in units:
        text = (unit.get("translated_text") or unit.get("hindi_text") or unit.get("english_text", "")).strip()
        block_type = unit.get("block_type")
        if not text or block_type in ("page_number", CONTINUATION):
            continue
        previous_row, row = row, (unit.get("meta") or {}).get(TABLE_ROW)
        if row is not None:
            text = " ".join(text.replace("|", "/").split())
            if row == previous_row:
                parts[-1] += CELL_SEPARATOR + text
                continue
        if block_type == "header":
            headers.append(text)
        elif block_type == "bullet_item":
            parts.append(f"{unit.get('bullet_char', '•')} {text}")
        elif block_type == "heading":
            parts.append(f"\n{text}\n")
        else:
            # A side box label ("Important", "Tips", ...) is its own block, so only the body is added.
            parts.append(text)
    if not parts and not has_continuation(units):
        # A title page or a page of labels can consist of "headers" only. Without them it would look
        # untranslated, which used to fail the whole book.
        parts = headers
    return re.sub(r"\n{3,}", "\n\n", "\n\n".join(parts)).strip()


def source_without_headers(text: str, units: Sequence[Dict[str, Any]]) -> str:
    """The source text of a page without its header and page number lines, which page text leaves out as well."""

    def key(line: str) -> str:
        return " ".join(line.split()).casefold()

    left_out = [key(str(u.get("english_text") or "")) for u in units if u.get("block_type") in ("header", "page_number")]
    # The header and the page number beside it may be one line of the source.
    left_out += [f"{a} {b}" for a in left_out for b in left_out if a != b]
    if not page_text_from_units([u for u in units if u.get("block_type") != "header"]):
        return text
    lines = text.splitlines()
    kept = [
        line
        for i, line in enumerate(lines)
        # Only at the edges of the page: a number inside the text may equal the page number.
        if not (min(i, len(lines) - 1 - i) < 4 and key(line) in left_out)
    ]
    return "\n".join(kept).strip()


def cut_text(text: str, share: float) -> Tuple[str, str]:
    """Divides a text near `share` of its length, preferably after a sentence or a clause."""
    target = len(text) * share
    best: Optional[Tuple[float, int]] = None
    for match in re.finditer(r"\s+", text):
        before = text[match.start() - 1] if match.start() else ""
        detour = 0 if before in ".!?।॥۔" else 20 if before in ",;:،؛" else 40
        cost = abs(match.start() - target) + detour
        if best is None or cost < best[0]:
            best = (cost, match.start())
    if best is None:
        return text, ""
    return text[: best[1]].strip(), text[best[1] :].strip()


def give_back_joined_text(
    pages: Sequence[Dict[str, Any]],
    translate: Callable[[str], str],
) -> Tuple[Set[int], Set[int]]:
    """
    Moves the second part of each joined paragraph to the page it is printed on, and rebuilds the text of
    both pages. `translate` is only used when the page before is not in `pages`, such as a page that came
    from the translation memory. Returns the numbers of the
    changed pages, and of those that are still left without their part.
    """
    tails: Dict[int, str] = {}
    changed: List[Dict[str, Any]] = []
    for page in pages:
        units = page.get("units") or []
        joined = next((i for i, u in enumerate(units) if (u.get("meta") or {}).get(CONTINUES_ON_PAGE)), None)
        if joined is None:
            continue
        unit = dict(units[joined])
        meta = dict(unit.get("meta") or {})
        next_page, own = int(meta.pop(CONTINUES_ON_PAGE)), str(meta.pop(OWN_TEXT, ""))
        whole = str(unit.get("english_text") or "")
        text = str(unit.get("translated_text") or "").strip()
        head, tail = cut_text(text, len(own) / max(1.0, float(len(whole))))
        unit.update(english_text=own, translated_text=head, hindi_text=head, meta=meta)
        page["units"] = [*units[:joined], unit, *units[joined + 1 :]]
        tails[next_page] = tail
        changed.append(page)

    unfilled: Set[int] = set()
    for page in pages:
        units = page.get("units") or []
        if not has_continuation(units):
            continue
        number = int(page["page_number"])
        filled = []
        for unit in units:
            if unit.get("block_type") == CONTINUATION:
                meta = dict(unit.get("meta") or {})
                source = str(unit.get("english_text") or "")
                text = tails.get(number, "")
                if not text and source.strip():
                    try:
                        text = str(translate(source) or "").strip()
                    except Exception:
                        text = ""
                if not text:
                    unfilled.add(number)
                    continue
                unit = {
                    **unit,
                    "block_type": meta.pop(JOINED_TYPE, "paragraph"),
                    "translated_text": text,
                    "hindi_text": text,
                    "is_translatable": True,
                    "meta": meta,
                }
            filled.append(unit)
        page["units"] = filled
        changed.append(page)

    for page in changed:
        page["translated_text"] = page_text_from_units(page["units"])
        page["word_count"] = len(page["translated_text"].split())
        page["char_count"] = len(page["translated_text"])
    return {int(p["page_number"]) for p in changed}, unfilled
