"""
exporters/text_sharing.py
-------------------------
Shares the translated text of a page among its text regions. Saved translations hold one text for a whole page,
without a link between a paragraph and its source, so the regions are found by order, length, numbers and line ends.
"""

from __future__ import annotations

import re
from collections import Counter
from difflib import SequenceMatcher
from itertools import combinations
from statistics import median
from typing import Any, Dict, List, Sequence, Tuple

from extractors.table_cells import CELL_SEPARATOR, TABLE_ROW

Region = Dict[str, Any]

# What it costs to end a region's text at each kind of place, on the scale of the length cost below.
_PARAGRAPH_END, _LINE_END, _SENTENCE_END, _CLAUSE_END, _WORD_END = 0.0, 0.5, 4.0, 7.0, 10.0
_EMPTY_REGION_COST, _EMPTY_REGION_COST_PER_CHAR = 6.0, 0.05
# For a full stop at the end of a heading, or none at the end of a paragraph: the texts do not belong together.
_ENDING_MISMATCH_COST = 3.0
# For each paragraph that a region holds beyond those of its source, so that no text swallows the heading below it.
_EXTRA_PARAGRAPH_COST = 2.5
# For each number that stands only in the source or only in the translation of a region.
_NUMBER_MISMATCH_COST, _MOST_NUMBER_MISMATCHES = 1.5, 4
# Another order of the regions must fit the text clearly better than the one stored in the PDF.
_CLEARLY_BETTER = 3.0
_SENTENCE_MARKS = ".!?।॥۔"
# Spread of translated length around its expected length per character (Gale and Church, 1993).
_LENGTH_VARIANCE = 6.8


def _numbers(text: str) -> List[str]:
    """The numbers of a text in Western digits, whatever digits it is printed in."""
    return [str(int(n)) for n in re.findall(r"\d+", text)]


def _cut_points(paragraphs: Sequence[str]) -> List[Tuple[str, float]]:
    """The text in pieces that may go to different regions, each with the cost of cutting after it."""
    pieces: List[Tuple[str, float]] = []
    for paragraph in paragraphs:
        for line in (ln.strip() for ln in paragraph.splitlines()):
            if not line:
                continue
            for sentence in (s for s in re.split(r"(?<=[.!?।॥۔])\s+", line) if s):
                for clause in (c for c in re.split(r"(?<=[,;:،؛])\s+", sentence) if c):
                    piece = ""
                    for word in clause.split():
                        if len(piece) >= 40:
                            pieces.append((piece, _WORD_END))
                            piece = ""
                        piece = f"{piece} {word}".strip()
                    pieces.append((piece, _CLAUSE_END))
                pieces[-1] = (pieces[-1][0], _SENTENCE_END)
            pieces[-1] = (pieces[-1][0], _LINE_END)
        if pieces:
            pieces[-1] = (pieces[-1][0], _PARAGRAPH_END)
    return pieces


def align_text(paragraphs: Sequence[str], region_sources: Sequence[str]) -> Tuple[List[str], float]:
    """
    Shares translated page text across regions in reading order, and tells how badly the result fits. Each region
    gets about as much text as its source text needs, and a cut falls between paragraphs where possible, then
    between sentences. A region is left empty ("") when no text of a fitting length exists for it, such as a
    heading missing from the page text.
    """
    pieces = _cut_points(paragraphs)
    count, total = len(region_sources), len(pieces)
    if not count or not total:
        return [""] * count, 0.0
    ends = [0]
    for piece, _ in pieces:
        ends.append(ends[-1] + len(piece) + 1)
    weights = [max(1, len(t.strip())) for t in region_sources]
    scale = ends[-1] / float(sum(weights))

    ends_sentence = [piece.rstrip("\"'”’)»")[-1:] in tuple(_SENTENCE_MARKS) for piece, _ in pieces]

    # Paragraph ends and numbers before each piece, to count those of any part of the text at once.
    breaks, numbers = [0], [Counter()]
    for piece, cut in pieces:
        breaks.append(breaks[-1] + (cut <= _LINE_END))
        numbers.append(numbers[-1] + Counter(_numbers(piece)))
    number_totals = [sum(n.values()) for n in numbers]

    # best[i]: lowest cost of placing the first i pieces into the regions seen so far.
    best = [0.0] + [float("inf")] * total
    choices: List[List[int]] = []
    for r_idx, weight in enumerate(weights):
        expected = weight * scale
        source_ends_sentence = region_sources[r_idx].rstrip(" \n\"'”’)»")[-1:] in tuple(_SENTENCE_MARKS)
        source_breaks = region_sources[r_idx].strip().count("\n")
        source_numbers = Counter(_numbers(region_sources[r_idx]))
        source_number_total = sum(source_numbers.values())
        nxt = [float("inf")] * (total + 1)
        came_from = [0] * (total + 1)
        for start, cost_so_far in enumerate(best):
            if cost_so_far == float("inf"):
                continue
            for end in range(start, total + 1):
                length = ends[end] - ends[start]
                if end == start:
                    cost = cost_so_far + _EMPTY_REGION_COST + _EMPTY_REGION_COST_PER_CHAR * expected
                    if cost <= nxt[end] + 1e-9:  # on a tie the later region stays empty
                        nxt[end], came_from[end] = cost, start
                    continue
                cost = (length - expected) ** 2 / (_LENGTH_VARIANCE * (length + expected) / 2.0)
                if length > expected and cost > 400.0 and end > start + 1 and r_idx < count - 1:
                    break
                cost += cost_so_far
                if end < total:
                    cost += pieces[end - 1][1]
                if ends_sentence[end - 1] != source_ends_sentence:
                    cost += _ENDING_MISMATCH_COST
                if cost >= nxt[end]:
                    continue
                cost += _EXTRA_PARAGRAPH_COST * max(0, breaks[end - 1] - breaks[start] - source_breaks)
                shared = sum(min(n, numbers[end][k] - numbers[start][k]) for k, n in source_numbers.items())
                unshared = source_number_total + number_totals[end] - number_totals[start] - 2 * shared
                cost += _NUMBER_MISMATCH_COST * min(_MOST_NUMBER_MISMATCHES, unshared)
                if cost < nxt[end]:
                    nxt[end], came_from[end] = cost, start
        best = nxt
        choices.append(came_from)

    out: List[str] = []
    end = total
    for came_from in reversed(choices):
        start = came_from[end]
        text = ""
        for i in range(start, end):
            joint = "" if i == start else ("\n" if pieces[i - 1][1] <= _LINE_END else " ")
            text += joint + pieces[i][0]
        out.append(text)
        end = start
    return out[::-1], best[total]


def split_text_by_region_size(paragraphs: Sequence[str], region_sources: Sequence[str]) -> List[str]:
    return align_text(paragraphs, region_sources)[0]


def _box(region: Region) -> Sequence[float]:
    """Where the region stands, read in the direction of its own text."""
    return region.get("reading_box") or region["bbox"]


def _reading_order(regions: Sequence[Region]) -> List[Region]:
    """The order in which the text of a page is put together for translation (see extractors.block_preparer)."""
    rows: Dict[int, List[Region]] = {}
    for region in regions:
        if TABLE_ROW in region:
            rows.setdefault(region[TABLE_ROW], []).append(region)
    place = {
        row: (min(_box(r)[1] for r in cells), min(_box(r)[0] for r in cells)) for row, cells in rows.items()
    }

    def key(region: Region) -> Tuple[float, ...]:
        if TABLE_ROW in region:
            top, left = place[region[TABLE_ROW]]
            return (round(top / 15.0), left, region[TABLE_ROW], _box(region)[0])
        return (round(_box(region)[1] / 15.0), _box(region)[0], 0, 0)

    return sorted(regions, key=key)


def _was_taken_for_margin_note(region: Region) -> bool:
    """Until December 2026 narrow blocks near the paper edge, many headings too, went to the end of the page text."""
    x0, _, x1, _ = region["bbox"]
    return TABLE_ROW not in region and x1 - x0 < 140.0 and ((x0 < 155.0 and x1 < 165.0) or x0 > 350.0)


def _possible_orders(regions: Sequence[Region]) -> List[List[Region]]:
    """The stored order first, then the others in which the translated text may have been put together."""
    in_reading_order = _reading_order(regions)
    notes = [r for r in regions if _was_taken_for_margin_note(r)]
    orders = [list(regions), in_reading_order]
    orders.append([r for r in in_reading_order if not _was_taken_for_margin_note(r)] + notes)
    different: List[List[Region]] = []
    for order in orders:
        if all(any(a is not b for a, b in zip(order, other)) for other in different):
            different.append(order)
    return different


def _source(region: Region) -> str:
    return str(region.get("text") or "")


def align_with_regions(blocks: Sequence[Sequence[str]], regions: Sequence[Region]) -> Tuple[Dict[str, str], float]:
    """The text of each region by its id, in the order of the regions that fits the page text best, and its cost."""
    paragraphs = ["\n".join(block) for block in blocks]
    best: Tuple[Dict[str, str], float] = ({}, float("inf"))
    for order in _possible_orders(regions):
        for by_row in (False, True) if any(TABLE_ROW in r for r in order) else (False,):
            units: List[List[Region]] = []
            for region in order:
                if by_row and TABLE_ROW in region and units and units[-1][0].get(TABLE_ROW) == region[TABLE_ROW]:
                    units[-1].append(region)
                else:
                    units.append([region])
            texts, cost = align_text(paragraphs, [" ".join(map(_source, unit)) for unit in units])
            if cost < best[1] - (_CLEARLY_BETTER if best[0] else 0.0):
                shares: Dict[str, str] = {}
                for unit, text in zip(units, texts):
                    for region, part in zip(unit, _divide_row(text, unit)):
                        shares[str(region["region_id"])] = part
                _divide_joined_titles(shares, order)
                best = (shares, cost)
    return best


def share_among_regions(
    blocks: Sequence[Sequence[str]], regions: Sequence[Region], rows: Sequence[Sequence[Region]]
) -> Dict[str, str]:
    """`regions` are those that get text, `rows` all cells of the tables, with those that stay as printed."""
    kept = Counter(_source(cell).strip() for row in rows for cell in row if not any(map(str.isalpha, _source(cell))))
    left = []
    for block in blocks:
        lines = []
        for line in block:
            if not any(map(str.isalpha, line)) and kept[line.strip()] > 0:
                kept[line.strip()] -= 1
            else:
                lines.append(line)
        left.append(lines)
    # Older translations hold a table row as one paragraph, with the numbers that stay as printed in it.
    numbers = +kept
    shares, _ = align_with_regions([block for block in left if block], regions)
    for region in regions:
        if TABLE_ROW not in region or not numbers:
            continue
        own = Counter(_source(region).split())
        words = []
        for word in shares.get(str(region["region_id"]), "").split(" "):
            if numbers[word] > 0 and not own[word]:
                numbers[word] -= 1
            else:
                words.append(word)
        shares[str(region["region_id"])] = " ".join(words)
    return shares


def _divide_row(text: str, cells: Sequence[Region]) -> List[str]:
    if len(cells) == 1:
        return [text]
    lines = [line for line in text.split("\n") if line.strip()]
    if len(lines) == len(cells):
        return lines
    return _divide_words(text.split(), [len(_source(r)) for r in cells])


def _is_title(region: Region, order: Sequence[Region]) -> bool:
    sizes = [float(r.get("font_size", 11.0)) for r in order for _ in range(len(_source(r)))]
    return float(region.get("font_size", 11.0)) >= 1.3 * median(sizes)


def _divide_joined_titles(shares: Dict[str, str], order: Sequence[Region]) -> None:
    """A title that is printed in two regions is often translated as one line, which then fills only one of them."""
    lengths = [(len(shares[str(r["region_id"])]), len(_source(r))) for r in order if shares[str(r["region_id"])]]
    scale = sum(a for a, _ in lengths) / max(1, sum(b for _, b in lengths))
    for first, second in zip(order, order[1:]):
        pair = [shares[str(first["region_id"])], shares[str(second["region_id"])]]
        sources = [_source(first).strip(), _source(second).strip()]
        text = pair[0] or pair[1]
        height = float(first.get("font_size", 11.0))
        one_title = (
            abs(height - float(second.get("font_size", 11.0))) < 0.5
            and 0.0 <= second["bbox"][1] - first["bbox"][3] + 0.3 * height <= 1.5 * height
            and all(source and source[-1] not in _SENTENCE_MARKS and len(source) <= 80 for source in sources)
        )
        if not one_title or bool(pair[0]) == bool(pair[1]) or "\n" in text or len(text.split()) < 2:
            continue
        own, both = len(sources[0 if pair[0] else 1]), sum(map(len, sources))
        # Two lines in large type are surely one title. Else its second line would stay in the source language.
        if _is_title(first, order) or abs(len(text) - scale * both) < abs(len(text) - scale * own):
            parts = _divide_words(text.split(), [len(source) for source in sources])
            shares[str(first["region_id"])], shares[str(second["region_id"])] = parts


def _divide_words(words: List[str], sizes: Sequence[int]) -> List[str]:
    """Deals the words out in order, in proportion to the sizes."""
    parts: List[List[str]] = [[] for _ in sizes]
    ends = [sum(sizes[: i + 1]) / max(1, sum(sizes)) for i in range(len(sizes))]
    length, done = sum(len(w) for w in words), 0
    for word in words:
        middle = (done + len(word) / 2) / max(1, length)
        parts[next((i for i, end in enumerate(ends) if middle <= end), len(sizes) - 1)].append(word)
        done += len(word)
    return [" ".join(part) for part in parts]


_SIGN = CELL_SEPARATOR.strip()


def _is_row(line: str) -> bool:
    """Also a row that the AI wrote with a sign at both ends."""
    line = line.strip()
    return CELL_SEPARATOR in line or (line.startswith(_SIGN) and line.endswith(_SIGN) and line.count(_SIGN) > 2)


def _is_table_rule(line: str) -> bool:
    """`|---|---|`, which the AI may put below the heading of a table."""
    return _SIGN in line and "--" in line and not line.strip("|:- \t")


def _cells_of(line: str) -> List[str]:
    line = line.strip()
    if len(line) > 1 and line.startswith(_SIGN) and line.endswith(_SIGN):
        line = line[1:-1]
    return [cell.strip() for cell in line.split(_SIGN)]


def table_differs(page_text: str, regions: Sequence[Region]) -> bool:
    """
    Whether the tables of a page text have other rows, cells or figures than those of the page. Its words may then
    be printed beside the wrong figures. `regions` are all text regions of the page.
    """
    rows: Dict[int, List[Region]] = {}
    for cell in sorted((r for r in regions if TABLE_ROW in r), key=lambda r: (r[TABLE_ROW], _box(r)[0])):
        rows.setdefault(cell[TABLE_ROW], []).append(cell)
    text_rows = [_cells_of(ln) for ln in page_text.splitlines() if _is_row(ln) and not _is_table_rule(ln)]
    if not rows:
        # The signs would be printed in the middle of the text.
        return sum(len(row) - 1 for row in text_rows) > 1 and not any(_SIGN in _source(r) for r in regions)
    if not text_rows:
        # An older translation without signs between the cells. Where one of them ends can only be guessed.
        return any(any(map(str.isalpha, _source(cell))) for row in rows.values() for cell in row)
    if [len(row) for row in text_rows] != [len(row) for row in rows.values()]:
        return True
    return any(
        _numbers(_source(cell)) != _numbers(text)
        for row, texts in zip(rows.values(), text_rows)
        for cell, text in zip(row, texts)
        if not any(map(str.isalpha, _source(cell)))
    )


def share_table_rows(
    blocks: List[List[str]], rows: List[List[Region]], others: Sequence[Region] = ()
) -> Tuple[Dict[str, str], List[List[str]]]:
    """
    Puts each cell of the page text into its own cell of the page, and returns the text that is left. If too few
    rows match, for example after an edit, the cells go back into the text as ordinary pieces. `others` are the
    regions of the page outside the table.
    """
    blocks = [block for block in ([ln for ln in lines if not _is_table_rule(ln)] for lines in blocks) if block]
    if not rows:
        return {}, blocks
    text_rows = [_cells_of(line) for block in blocks for line in block if _is_row(line)]
    pairs = _pair_rows(text_rows, rows)
    if sum(len(text_rows[a]) == len(rows[b]) for a, b in pairs) < 0.5 * max(len(rows), len(text_rows)):
        pairs = []
    shares: Dict[str, str] = {}
    for a, b in pairs:
        cells, row = text_rows[a], rows[b]
        if len(cells) > len(row):
            # A heading or row that was read with more cells than those of the page.
            cells = _join_cells(cells, row)
        if len(cells) != len(row):
            # A heading that was read with other cells than those of the page.
            worded = [r for r in row if any(map(str.isalpha, _source(r)))]
            divided = _divide_words(" ".join(cells).split(), [len(_source(r)) for r in worded])
            shares.update({str(r["region_id"]): "" for r in row})
            shares.update({str(r["region_id"]): part for r, part in zip(worded, divided)})
            continue
        for region, cell in zip(row, cells):
            # Numbers stay as printed.
            shares[str(region["region_id"])] = cell if any(map(str.isalpha, _source(region))) else ""
    row_of, at, left = dict(pairs), -1, []
    for block in blocks:
        lines, row_in_block = [], False
        for line in block:
            if _is_row(line):
                at += 1
                row_in_block = True
                if at in row_of:
                    continue
                line = " ".join(_cells_of(line))
            # Below the last row, only a line without an empty line before it is still part of the table.
            elif at in row_of and (at + 1 < len(text_rows) or row_in_block) and _runs_on(at, row_of, len(text_rows), rows, others):
                _add_to_shortest_cell(line.strip(), rows[row_of[at]], shares)
                continue
            lines.append(line)
        left.append(lines)
    return shares, [block for block in left if block]


def _join_cells(cells: Sequence[str], row: Sequence[Region]) -> List[str]:
    """
    Neighbouring cells of the text joined until there is one for each region of the row, each with the figures of
    its region and about as much of the text as the region has of the source.
    """
    sources = [_source(r) for r in row]
    lengths = [len(source) / max(1, sum(map(len, sources))) for source in sources]
    total = max(1, sum(map(len, cells)))

    def cost(cuts: Sequence[int]) -> Tuple[int, float]:
        parts = [" ".join(cells[a:b]) for a, b in zip((0, *cuts), (*cuts, len(cells)))]
        figures = [(Counter(_numbers(p)), Counter(_numbers(s))) for p, s in zip(parts, sources)]
        unshared = sum(sum(((a - b) + (b - a)).values()) for a, b in figures)
        return unshared, sum((len(p) / total - share) ** 2 for p, share in zip(parts, lengths))

    best = min(combinations(range(1, len(cells)), len(row) - 1), key=cost)
    return [" ".join(cells[a:b]) for a, b in zip((0, *best), (*best, len(cells)))]


def _runs_on(
    at: int, row_of: Dict[int, int], count: int, rows: Sequence[Sequence[Region]], others: Sequence[Region]
) -> bool:
    """
    Whether a line of text below row `at` can only belong to that row: the next row of the text is the next row of
    the page, and nothing else stands between the two. Older releases read the second line of a cell as a line
    below its row, so saved translations hold it there.
    """
    b = row_of[at]
    if at + 1 < count:
        if row_of.get(at + 1) != b + 1:
            return False
        end = min(_box(r)[1] for r in rows[b + 1])
    elif b + 1 < len(rows):
        return False
    else:
        end = float("inf")
    start = min(_box(r)[1] for r in rows[b])
    turn = rows[b][0].get("turn")
    return not any(r.get("turn") == turn and start < (_box(r)[1] + _box(r)[3]) / 2.0 < end for r in others)


def _add_to_shortest_cell(line: str, row: Sequence[Region], shares: Dict[str, str]) -> None:
    """The cell that has the least text for its source is the one that misses a line."""
    worded = [r for r in row if any(map(str.isalpha, _source(r)))] or list(row)
    cell = min(worded, key=lambda r: len(shares.get(str(r["region_id"]), "")) / max(1, len(_source(r))))
    rid = str(cell["region_id"])
    shares[rid] = f"{shares.get(rid, '')}\n{line}".strip()


def _pair_rows(text_rows: Sequence[Sequence[str]], rows: Sequence[Sequence[Region]]) -> List[Tuple[int, int]]:
    """The rows of the page text with those of the page, in order: by their numbers of cells and their figures."""
    if [len(row) for row in text_rows] == [len(row) for row in rows] or len(text_rows) == len(rows) and all(
        Counter(_numbers(" ".join(cells))) == Counter(_numbers(" ".join(map(_source, row))))
        for cells, row in zip(text_rows, rows)
    ):
        # Rows with the same figures are the same rows, though a row may have been read with other cells.
        return [(i, i) for i in range(len(rows))]

    def key(cells: Sequence[str]) -> Tuple[int, Tuple[str, ...]]:
        return len(cells), tuple(cell for cell in cells if not any(map(str.isalpha, cell)))

    matcher = SequenceMatcher(None, [key(r) for r in text_rows], [key([_source(c).strip() for c in r]) for r in rows], False)
    pairs: List[Tuple[int, int]] = []
    for _, a0, a1, b0, b1 in matcher.get_opcodes():
        if a1 - a0 == b1 - b0:
            pairs += zip(range(a0, a1), range(b0, b1))
    return pairs
