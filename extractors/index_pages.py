"""
extractors/index_pages.py
-------------------------
Finds the entries of a printed back-of-book index ("geometry, 53, 90-94"). An index is not prose: joined into
paragraphs its entries can neither be translated one by one nor be put into the order of another alphabet.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

_LOCATED = re.compile(
    r".*[^\W\d_].*[,;:\s]\s*\d{1,4}(?:\s*[-\u2010-\u2015·]\s*\d{1,4})?(?:n\.?\d*|ff?\.?)?"
    r"(?:\s*[,;]\s*\d{1,4}(?:\s*[-\u2010-\u2015·]\s*\d{1,4})?(?:n\.?\d*|ff?\.?)?)*[.,;]?",
    re.DOTALL,
)
_ONLY_PAGES = re.compile(r"[\d\s,;.nf\-\u2010-\u2015·]+")
# A page header holds the title of the book or "Index" beside the page number, without a comma.
_PAGE_HEADER = re.compile(r"\d{1,4}(?:\s+[^\d,;]+)?|[^\d,;]+\s\d{1,4}")
_CROSS_REFERENCE = re.compile(r"\bsee(?:\s+also|\s+under)?\b", re.IGNORECASE)
_CONTINUED = re.compile(r"\s*[\[(]\s*cont(?:inued|['’]?d)?\.?\s*[\])]\s*$", re.IGNORECASE)
_FORMULA_SIGN = re.compile(r"[=+<>|^\u00b1\u00d7\u00f7\u2200-\u22ff\uf000-\uf0ff]|\s[-\u2212/]\s")
_SMALL_WORDS = {"a", "an", "and", "as", "at", "by", "for", "from", "in", "of", "on", "or", "the", "to", "under", "with"}
_MIN_LOCATED = 4


@dataclass
class IndexEntry:
    text: str
    level: int = 0
    column: int = 0
    bbox: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    # The entry as it was divided into printed lines.
    lines: List[str] = field(default_factory=list)

    @property
    def is_letter(self) -> bool:
        """The letter that stands above its group of entries."""
        return sum(c.isalpha() for c in self.text) == 1 and len(self.text) <= 3 and not number_run(self.text)

    @property
    def is_continuation(self) -> bool:
        """ "law (cont.)", which repeats a heading at the top of a column."""
        return bool(_CONTINUED.search(self.text))

    @property
    def heading(self) -> str:
        return heading_of(_CONTINUED.sub("", self.text))


@dataclass
class IndexPage:
    entries: List[IndexEntry]
    columns: List[Tuple[float, float, float, float]]
    font_size: float
    line_pitch: float
    color: int = 0
    # Whether empty space separates the groups of one letter.
    spaced: bool = False
    lines: List[Dict[str, Any]] = field(default_factory=list)


def number_run(text: str) -> Tuple[int, ...]:
    """The numbers of an entry in any script, by which its translation is recognised."""
    return tuple(int(n) for n in re.findall(r"\d+", text))


def heading_of(text: str) -> str:
    """The words of an entry before its first page number."""
    return re.split(r"[\s,;:]*\d", text, maxsplit=1)[0].strip(" ,;:.\t\n")


def sort_words(heading: str) -> str:
    """What a sub-entry is sorted by in English: "in early towns" stands under "early"."""
    words = [w for w in re.findall(r"[^\W_]+", unicodedata.normalize("NFKD", heading).casefold()) if w]
    while len(words) > 1 and words[0] in _SMALL_WORDS:
        words.pop(0)
    return " ".join(words)


def in_order(headings: Sequence[str], share: float = 0.85) -> bool:
    keys = [sort_words(h)[:1] for h in headings]
    keys = [k for k in keys if k]
    steps = [a <= b for a, b in zip(keys, keys[1:])]
    return not steps or sum(steps) >= share * len(steps)


def continues_entry(before: str, text: str) -> bool:
    """Whether a line at the top of a column or page is the rest of the last entry of the one before."""
    return bool(before.rstrip().endswith((",", ";", "-", "\u2013", "\u2014")) or _ONLY_PAGES.fullmatch(text))


def join_entry(entry: IndexEntry, rest: IndexEntry) -> None:
    entry.text = f"{entry.text} {rest.text}"
    entry.lines = [*entry.lines, *rest.lines]


def _line_text(line: Dict[str, Any]) -> str:
    return " ".join("".join(str(s.get("text", "")) for s in line.get("spans", [])).split())


def _page_lines(blocks: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    lines = []
    for block in blocks:
        for line in block.get("lines", []) if block.get("type", 0) == 0 else []:
            text = _line_text(line)
            if text:
                sizes = [float(s.get("size", 10.0)) for s in line["spans"] if str(s.get("text", "")).strip()]
                lines.append({"text": text, "bbox": tuple(line["bbox"]), "size": max(sizes), "line": line})
    return lines


def _join_parts_of_a_line(lines: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Puts together what was set as one line but stored in pieces, such as an entry in italics and its numbers."""
    joined: List[Dict[str, Any]] = []
    for line in sorted(lines, key=lambda ln: (round(ln["bbox"][3]), ln["bbox"][0])):
        last = joined[-1] if joined else None
        if last and abs(last["bbox"][3] - line["bbox"][3]) < 2.0 and 0 <= line["bbox"][0] - last["bbox"][2] < line["size"]:
            a, b = last["bbox"], line["bbox"]
            last["text"] = f"{last['text']} {line['text']}"
            last["bbox"] = (a[0], min(a[1], b[1]), b[2], max(a[3], b[3]))
            last["parts"].append(line["line"])
        else:
            joined.append({**line, "parts": [line["line"]]})
    return joined


def _without_edge_rows(lines: List[Dict[str, Any]], size: float) -> List[Dict[str, Any]]:
    """
    Drops the running header and the page number, which often stand hardly further from the entries than these
    do from each other. They are set in another size, or the page number stands alone beside the title.
    """
    rows: List[List[Dict[str, Any]]] = []
    for line in sorted(lines, key=lambda ln: ln["bbox"][3]):
        if rows and line["bbox"][3] - rows[-1][0]["bbox"][3] < 3.0:
            rows[-1].append(line)
        else:
            rows.append([line])
    gaps = [b[0]["bbox"][3] - a[0]["bbox"][3] for a, b in zip(rows, rows[1:])]
    if len(rows) < 3:
        return lines
    usual = sorted(gaps)[len(gaps) // 2]

    def is_edge(row: List[Dict[str, Any]], gap: float) -> bool:
        if gap < 1.1 * usual or any("," in ln["text"] for ln in row):
            return False
        page_number = any(re.fullmatch(r"\d{1,4}", ln["text"]) or _PAGE_HEADER.fullmatch(ln["text"]) for ln in row)
        return page_number or all(abs(ln["size"] - size) > 0.04 * size for ln in row)

    edges = [row for row, gap in ((rows[0], gaps[0]), (rows[-1], gaps[-1])) if is_edge(row, gap)]
    return [ln for ln in lines if not any(ln is e for row in edges for e in row)]


def _columns(located: Sequence[Dict[str, Any]]) -> List[List[float]]:
    columns: List[List[float]] = []
    for line in sorted(located, key=lambda ln: ln["bbox"][0]):
        x0, _, x1, _ = line["bbox"]
        if columns and x0 <= columns[-1][1]:
            columns[-1][1] = max(columns[-1][1], x1)
        else:
            columns.append([x0, x1])
    return columns


def _entries_of_column(lines: List[Dict[str, Any]], column: int, right: float) -> List[IndexEntry]:
    entries: List[IndexEntry] = []
    indents: List[float] = []
    previous: Optional[Dict[str, Any]] = None
    for line in lines:
        text, box = line["text"], line["bbox"]
        if previous is not None:
            before = entries[-1].text
            first_word = text.split()[0]
            width = (box[2] - box[0]) * len(first_word) / max(1, len(text))
            deeper = box[0] > previous["bbox"][0] + 1.0 or box[0] > indents[-1] + 1.0
            turned = continues_entry(before, text) or before.split()[-1] in _SMALL_WORDS
            turned = turned or (
                deeper and not _LOCATED.fullmatch(before) and previous["bbox"][2] + width + line["size"] * 0.3 > right
            )
            if turned and not entries[-1].is_letter:
                entries[-1].text = f"{before} {text}"
                entries[-1].lines.append(text)
                entries[-1].bbox = (*entries[-1].bbox[:2], max(entries[-1].bbox[2], box[2]), box[3])
                previous = line
                continue
        entries.append(IndexEntry(text, 0, column, box, [text]))
        indents.append(box[0])
        previous = line
    steps: List[float] = []
    for indent in sorted({round(i, 1) for i, e in zip(indents, entries) if not e.is_letter}):
        if not steps or indent - steps[-1] > 2.0:
            steps.append(indent)
    for entry, indent in zip(entries, indents):
        if not entry.is_letter:
            entry.level = sum(1 for s in steps[1:] if indent >= s - 0.2)
    return entries


def _drop_running_header(columns: List[List[Dict[str, Any]]], pitch: float) -> None:
    """
    A running header and the page number set close above the text read as the heading of the page numbers that
    run over from the page before. The header has no numbers and stands higher than the other columns begin.
    """
    tops = [own[0] for own in columns if own]
    words = [ln["bbox"][3] for ln in tops if not any(c.isdigit() for c in ln["text"])]
    for own in columns:
        # The printed page number stands level with the header.
        if len(own) > 1 and own[0]["text"].isdigit() and any(abs(own[0]["bbox"][3] - at) < 2.0 for at in words):
            del own[0]
    for own in columns:
        others = [other[0]["bbox"][3] for other in columns if other and other is not own]
        if (
            others
            and len(own) > 1
            and not any(c.isdigit() for c in own[0]["text"])
            and own[1]["text"][:1].isdigit()
            and own[0]["bbox"][3] < min(others) - 0.6 * pitch
        ):
            del own[0]


def read_index_page(page_dict: Dict[str, Any], *, follows_index: bool = False) -> Optional[IndexPage]:
    """
    The entries of an index page in reading order, or None for any other page. `page_dict` is the page as
    PyMuPDF's `get_text("dict")` gives it. The last page of an index may be too short to be sure about,
    so `follows_index` tells that the page before it belongs to the index.
    """
    lines = _join_parts_of_a_line(_page_lines(page_dict.get("blocks", [])))
    located = [ln for ln in lines if _LOCATED.fullmatch(ln["text"])]
    if len(located) < (1 if follows_index else _MIN_LOCATED):
        return None
    sizes = sorted(ln["size"] for ln in located)
    size = sizes[len(sizes) // 2]
    lines = _without_edge_rows(lines, size)
    located = [ln for ln in lines if _LOCATED.fullmatch(ln["text"]) and abs(ln["size"] - size) <= 0.15 * size]
    page_width = float(page_dict.get("width") or 612.0)
    columns = _columns(located)
    if len(columns) > 4 or not columns:
        return None

    pitches = []
    by_column: List[List[Dict[str, Any]]] = []
    for left, right in columns:
        own = [
            ln
            for ln in lines
            if left - 4.0 <= ln["bbox"][0] <= right and abs(ln["size"] - size) <= 0.6 * size
        ]
        own.sort(key=lambda ln: ln["bbox"][3])
        marks = [i for i, ln in enumerate(own) if any(ln is x for x in located)]
        gaps = sorted(b["bbox"][3] - a["bbox"][3] for a, b in zip(own[marks[0]:marks[-1]], own[marks[0] + 1:]))
        pitch = gaps[len(gaps) // 2] if gaps else size * 1.2
        first, last = marks[0], marks[-1]
        # A bare heading or a letter may stand above the first line with a page number.
        while first and _gap(own, first - 1) <= (1.6 if len(re.findall(r"\w", own[first - 1]["text"])) == 1 else 1.3) * pitch:
            first -= 1
        while last + 1 < len(own) and own[last + 1]["bbox"][3] - own[last]["bbox"][3] <= 1.3 * pitch:
            last += 1
        by_column.append(own[first : last + 1])
        pitches.append(pitch)

    _drop_running_header(by_column, sorted(pitches)[len(pitches) // 2])

    entries: List[IndexEntry] = []
    for number, (own, (left, right)) in enumerate(zip(by_column, columns)):
        of_column = _entries_of_column(own, number, max(right, *(ln["bbox"][2] for ln in own)))
        if entries and not entries[-1].is_letter and continues_entry(entries[-1].text, of_column[0].text):
            join_entry(entries[-1], of_column.pop(0))
        entries.extend(of_column)
    worded = [e for e in entries if not e.is_letter]
    with_pages = [e for e in worded if number_run(e.text)]
    supported = [e for e in worded if number_run(e.text) or _CROSS_REFERENCE.search(e.text) or e.is_continuation]
    main = [e.heading for e in worded if e.level == 0 and not e.is_continuation]
    # In a formula, "s + 8" and "x, 2" look like a word and its page. An index is made of words.
    formulas = sum(1 for e in worded if _FORMULA_SIGN.search(e.text))
    words = sum(1 for e in worded if re.search(r"[^\W\d_]{3}", e.text))
    years = sum(1 for e in with_pages if number_run(e.text)[-1] >= 1500)
    # A contents page is not alphabetical, prose does not end in page numbers, a bibliography ends in years.
    if (
        len(supported) < 0.6 * len(worded)
        or formulas > 0.2 * len(worded)
        or words < 0.6 * len(worded)
        or years > 0.3 * len(with_pages)
        or not in_order(main)
        or (len(main) < _MIN_LOCATED and not follows_index)
        or (len({sort_words(h)[:1] for h in main}) == 1 and len(set(main)) < len(main) and not follows_index)
        or sum(len(heading_of(e.text)) for e in with_pages) > 70 * len(with_pages)
    ):
        return None

    margin = min(c[0] for c in columns)
    boxes = []
    for number, (own, (left, right)) in enumerate(zip(by_column, columns)):
        own_right = max(right, *(ln["bbox"][2] for ln in own))
        left = min(ln["bbox"][0] for ln in own)
        if number + 1 < len(columns):
            limit = min(ln["bbox"][0] for ln in by_column[number + 1]) - size
        else:
            limit = page_width - margin
        boxes.append((left, min(ln["bbox"][1] for ln in own), max(own_right, limit), max(ln["bbox"][3] for ln in own)))

    taken = [ln for own in by_column for ln in own]
    return IndexPage(
        entries=entries,
        columns=boxes,
        font_size=size,
        line_pitch=sorted(pitches)[len(pitches) // 2],
        color=int(next((s.get("color", 0) for s in located[0]["line"]["spans"]), 0)),
        spaced=_has_spaced_letters(by_column, sorted(pitches)[len(pitches) // 2]),
        lines=[part for ln in taken for part in ln["parts"]],
    )


def _gap(lines: Sequence[Dict[str, Any]], at: int) -> float:
    return lines[at + 1]["bbox"][3] - lines[at]["bbox"][3]


def _has_spaced_letters(columns: Sequence[Sequence[Dict[str, Any]]], pitch: float) -> bool:
    left_edges = [min(ln["bbox"][0] for ln in own) for own in columns]
    gaps = [
        b["bbox"][3] - a["bbox"][3]
        for own, left in zip(columns, left_edges)
        for a, b in zip(own, own[1:])
        if b["bbox"][0] <= left + 1.0 and a["text"][:1].casefold() != b["text"][:1].casefold()
    ]
    return bool(gaps) and sum(gap > 1.3 * pitch for gap in gaps) * 2 > len(gaps)


def without_index_lines(blocks: Sequence[Dict[str, Any]], index: IndexPage) -> List[Dict[str, Any]]:
    """The blocks of the page that do not belong to the index, such as its title."""
    taken = {id(line) for line in index.lines}
    left = []
    for block in blocks:
        lines = [ln for ln in block.get("lines", []) if id(ln) not in taken]
        if block.get("type", 0) != 0 or len(lines) == len(block.get("lines", [])):
            left.append(block)
        elif lines:
            boxes = [ln["bbox"] for ln in lines]
            bbox = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
            left.append({**block, "lines": lines, "bbox": bbox})
    return left
