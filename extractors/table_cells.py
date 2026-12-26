"""
extractors/table_cells.py
-------------------------
Tables reach us as text blocks that hold a whole row, or several rows, with all cells in it. Read as a
paragraph, a row is translated as one sentence, and its cells cannot be told apart afterwards. Both the
translation units and the PDF regions are therefore built from the cells found here.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from statistics import median
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# Keys on the blocks of a table: the number of the row on the page, how many cells the row has, the place of
# the table, which keeps its rows in order, and how the text stands in its cell.
TABLE_ROW, ROW_CELLS, TABLE_PLACE, CELL_ALIGNMENT = "table_row", "row_cells", "table_place", "cell_alignment"
# On text that does not run from left to right: the quarter turns, counted as PyMuPDF counts them when it draws.
TURN = "turn"
# Boxes of source text that reaches out of its cell and has to be removed with it.
ERASE = "erase"
# On the cells of a numbered table: the wrapped lines of a cell are one text, however they are indented.
ONE_TEXT = "one_text"
_TURNS = {(1, 0): 0, (0, -1): 90, (-1, 0): 180, (0, 1): 270}
# Between the cells of one row in the text of a page.
CELL_SEPARATOR = " | "

_COLUMN_TOLERANCE = 3.0
_MIN_ROWS = 3
# Rows further apart than this many lines belong to two tables.
_MAX_ROW_GAP = 4.0

_LIST_MARKER = re.compile(r"[\[(]?(?:\d{1,3}|[A-Za-z]|[ivxlIVXL]{1,6})[\])]?[.)\]:]?|[•●▪◦■◆–—*-]")
_ROMAN = re.compile(r"[ivxl]+", re.IGNORECASE)
_INDEX_ENTRY = re.compile(r".*[^\W\d_].*,\s*\d+(?:\s*[-–,]\s*\d+)*\.?", re.DOTALL)
# The number of a row, alone or with the first words of the row printed in the same line.
_SERIAL = re.compile(r"(\d{1,3})\s?([.)]?)(\s+\D.*)?", re.DOTALL)

Line = Dict[str, Any]
Cell = List[Line]


def _text(line: Line) -> str:
    return "".join(s.get("text", "") for s in line.get("spans", [])).strip()


def _cell_text(cell: Cell) -> str:
    return " ".join(_text(ln) for ln in cell)


def _left(cell: Cell) -> float:
    return min(ln["bbox"][0] for ln in cell)


def _right(cell: Cell) -> float:
    return max(ln["bbox"][2] for ln in cell)


def _top(cell: Cell) -> float:
    return min(ln["bbox"][1] for ln in cell)


def _bottom(cell: Cell) -> float:
    return max(ln["bbox"][3] for ln in cell)


def _middle(cell: Cell) -> float:
    return (_left(cell) + _right(cell)) / 2.0


def _height(line: Line) -> float:
    return line["bbox"][3] - line["bbox"][1]


def _cells(lines: Sequence[Line]) -> List[Cell]:
    """The lines by column, from left to right. The lines of one cell stand above each other."""
    columns: List[Cell] = []
    for line in sorted(lines, key=lambda ln: ln["bbox"][0]):
        if columns and line["bbox"][0] < _right(columns[-1]) - 1.0:
            columns[-1].append(line)
        else:
            columns.append([line])
    return [sorted(column, key=lambda ln: ln["bbox"][1]) for column in columns]


def _printed_lines(lines: Sequence[Line]) -> List[List[Line]]:
    """The lines that stand at one height, from top to bottom."""
    rows: List[List[Line]] = []
    for line in sorted(lines, key=lambda ln: (ln["bbox"][1] + ln["bbox"][3]) / 2.0):
        middle = (line["bbox"][1] + line["bbox"][3]) / 2.0
        if rows and rows[-1][0]["bbox"][1] <= middle <= rows[-1][0]["bbox"][3]:
            rows[-1].append(line)
        else:
            rows.append([line])
    return rows


def _runs_on(column: Sequence[Line]) -> bool:
    """True when lines above each other are the wrapped lines of one text, not entries of their own."""
    if len(column) < 2:
        return False
    widest = max(ln["bbox"][2] - ln["bbox"][0] for ln in column)
    wrapped = 0
    for above, below in zip(column, column[1:]):
        full = above["bbox"][2] - above["bbox"][0] >= 0.8 * widest
        start = next((c for c in _text(below) if c.isalpha()), "")
        # Indian scripts have no capitals, so there a full line without an end mark has to do.
        begins_inside = start.islower() or (start and start.lower() == start.upper())
        wrapped += bool(full and begins_inside and _text(above)[-1:] not in ".!?।॥")
    return wrapped >= 0.5 * (len(column) - 1)


@dataclass
class _Piece:
    """A row of cells, or text between rows. `source` is the place of its block on the page."""

    source: int
    cells: List[Cell]
    columns: List[int] = field(default_factory=list)
    # Its lines went to the row above.
    joined: bool = False
    # Where the row ends, when its cells may use the whole height of it.
    floor: Optional[float] = None

    @property
    def top(self) -> float:
        return min(map(_top, self.cells))

    @property
    def bottom(self) -> float:
        return max(map(_bottom, self.cells))

    @property
    def lines(self) -> List[Line]:
        return [ln for cell in self.cells for ln in cell]


def _split_block(source: int, block: Dict[str, Any]) -> List[_Piece]:
    """A block in rows. A block without cells side by side is one piece."""
    lines = [ln for ln in block.get("lines", []) if _text(ln)]
    if not lines:
        return []
    printed = _printed_lines(lines)
    side_by_side = [row for row in printed if len(_cells(row)) >= 2]
    if not side_by_side:
        return [_Piece(source, [lines])]

    cells = _cells(lines)
    if len(cells) >= 2:
        height = median(ln["bbox"][3] - ln["bbox"][1] for ln in lines)
        starts_together = all(_top(cell) - min(map(_top, cells)) <= 0.5 * height for cell in cells)
        numbers_above_each_other = any(
            sum(not any(c.isalpha() for c in _text(ln)) for ln in cell) >= 2 for cell in cells
        )
        several_rows = len(side_by_side) >= _MIN_ROWS or numbers_above_each_other
        if (starts_together or len(side_by_side) == 1) and (not several_rows or any(map(_runs_on, cells))):
            return [_Piece(source, cells)]

    pieces: List[_Piece] = []
    for row in printed:
        row_cells = _cells(row)
        previous = pieces[-1] if pieces else None
        if len(row_cells) == 1 and previous is not None:
            if len(previous.cells) == 1:
                previous.cells[0].extend(row)
                continue
            # The rest of a wrapped cell. A line in the first column begins a row of its own, unless it starts with
            # a small letter: then a label is printed in two lines.
            above = [
                i
                for i, cell in enumerate(previous.cells)
                if row_cells[0][0]["bbox"][0] < _right(cell) and _right(row_cells[0]) > _left(cell)
            ]
            runs_on = _text(row[0])[:1].islower() and row[0]["bbox"][1] - previous.bottom < 0.6 * _height(row[0])
            if len(above) == 1 and (above[0] > 0 or runs_on):
                previous.cells[above[0]].extend(row)
                continue
        pieces.append(_Piece(source, row_cells))
    return pieces


@dataclass
class _Column:
    left: float
    right: float
    alignment: str
    anchor: float


_ANCHORS = {"left": _left, "right": _right, "center": _middle}


def _find_column(cells: Sequence[Cell]) -> Optional[_Column]:
    """The column of cells that share an edge or their middle, apart from the odd one out."""
    fits = []
    for alignment, place in _ANCHORS.items():
        anchor = median(map(place, cells))
        distances = [abs(place(cell) - anchor) for cell in cells]
        # Figures of one length share both edges and the middle, so the exact fit decides.
        count = sum(d <= _COLUMN_TOLERANCE for d in distances)
        fits.append((count, -round(sum(min(d, _COLUMN_TOLERANCE) for d in distances), 1), alignment, anchor))
    count, _, alignment, anchor = max(fits, key=lambda fit: fit[:2])
    if count < 0.75 * len(cells):
        return None
    return _Column(min(map(_left, cells)), max(map(_right, cells)), alignment, anchor)


def _find_columns(rows: Sequence[_Piece]) -> List[_Column]:
    """The columns shared by the rows with the most cells that agree on them."""
    counts = Counter(len(row.cells) for row in rows)
    for size in sorted(counts, reverse=True):
        if size < 2 or sum(n for cells, n in counts.items() if cells >= size) < 2 or counts[size] < 2:
            continue
        full = [row for row in rows if len(row.cells) == size]
        # A long word in the heading may reach over the text of the next column, so it is tried without it too.
        for chosen in (full, full[1:]) if len(full) > _MIN_ROWS else (full,):
            found = [_find_column([row.cells[i] for row in chosen]) for i in range(size)]
            columns = [column for column in found if column is not None]
            if len(columns) == size and all(a.right <= b.left + 1.0 for a, b in zip(columns, columns[1:])):
                return columns
    return []


def _place_cells(piece: _Piece, columns: Sequence[_Column]) -> bool:
    """Gives every cell the column it stands in. False when a cell stands outside or two share a column."""
    piece.columns = []
    if len(piece.cells) == len(columns) and all(
        min(_right(cell), c.right) > max(_left(cell), c.left) for cell, c in zip(piece.cells, columns)
    ):
        piece.columns = list(range(len(columns)))
        return True
    for cell in piece.cells:
        over = [i for i, c in enumerate(columns) if min(_right(cell), c.right) - max(_left(cell), c.left) > 0]
        near = [
            i for i, c in enumerate(columns) if abs(_ANCHORS[c.alignment](cell) - c.anchor) <= 2 * _COLUMN_TOLERANCE
        ]
        # A heading over several columns stands in the first of them.
        place = over if over else near
        if not place or (piece.columns and place[0] <= piece.columns[-1]):
            return False
        piece.columns.append(place[0])
    return True


def _is_number(text: str) -> bool:
    return any(c.isdigit() for c in text) and not any(c.isalpha() for c in text)


def _is_word(text: str) -> bool:
    return any(c.isalpha() for c in text) and not _LIST_MARKER.fullmatch(text)


def _is_table(rows: Sequence[_Piece], columns: Sequence[_Column]) -> bool:
    """Tells a table from a list, a contents page, an index and text set in columns."""
    texts = [[_cell_text(cell).strip() for cell in row.cells] for row in rows]
    # A first column of serial numbers says nothing about the kind of the table.
    serial = [row.columns[0] == 0 and bool(_LIST_MARKER.fullmatch(text[0])) for row, text in zip(rows, texts)]
    if len(columns) >= 4 and sum(serial) >= 0.5 * len(rows):
        texts = [row[1:] if first and len(row) > 1 else row for row, first in zip(texts, serial)]
    entries = [text for row in texts for text in row if _is_word(text)]
    if sum(bool(_INDEX_ENTRY.fullmatch(text)) for text in entries) >= 0.5 * max(1, len(entries)):
        return False
    for i in range(len(columns)):
        lines = [ln for row in rows for cell, at in zip(row.cells, row.columns) if at == i for ln in cell[:1]]
        whole = all(len(cell) == 1 for row in rows for cell in row.cells)
        if whole and len(lines) >= _MIN_ROWS and _runs_on(lines):
            return False
    if median(sum(map(_is_word, row)) for row in texts) >= 2:
        # "Preface   ix" is a contents row, although a Roman number has letters.
        if not all(_ROMAN.fullmatch(row[-1]) or _is_number(row[-1]) for row in texts):
            return True

    # Statistics: the labels may be ages or years. A contents row has two numbers at most, its own and the page.
    def has_figures(row: Sequence[str]) -> bool:
        return sum(map(_is_number, row)) >= (2 if _is_word(row[0]) else 3)

    if len(columns) >= 3 and sum(map(has_figures, texts)) >= max(_MIN_ROWS, 0.5 * len(rows)):
        return True

    # Rows with a single text cell: names with their figures, unless the figures are page numbers.
    named = [row for row in texts if len(row) >= 2 and _is_word(row[0]) and any(map(_is_number, row[1:]))]
    if len(named) < max(2, 0.5 * len(rows)):
        return False
    if median(sum(map(_is_number, row[1:])) for row in named) >= 2:
        return True
    pages = [int(row[-1]) for row in named if row[-1].isdecimal()]
    ascending = sum(a <= b for a, b in zip(pages, pages[1:]))
    return len(pages) < 0.5 * len(named) or ascending < 0.9 * (len(pages) - 1)


def _groups(pieces: Sequence[_Piece]) -> List[List[_Piece]]:
    """Runs of rows without a paragraph or a wide gap between them."""
    heights = [ln["bbox"][3] - ln["bbox"][1] for p in pieces if len(p.cells) >= 2 for ln in p.lines]
    if not heights:
        return []
    gap = _MAX_ROW_GAP * median(heights)
    groups: List[List[_Piece]] = []
    open_group = False
    for piece in sorted(pieces, key=lambda p: (p.top, p.bottom)):
        if len(piece.cells) < 2:
            if open_group:
                last = groups[-1]
                left, right = min(_left(p.cells[0]) for p in last), max(_right(p.cells[-1]) for p in last)
                wide = _right(piece.cells[0]) - _left(piece.cells[0]) > 0.7 * (right - left)
                if wide and len(piece.lines) >= 2 and _left(piece.cells[0]) < right:
                    open_group = False
            continue
        if open_group and piece.top - max(p.bottom for p in groups[-1]) <= gap:
            groups[-1].append(piece)
        else:
            groups.append([piece])
            open_group = True
    return groups


def _complete(table: List[_Piece], columns: Sequence[_Column], pieces: Sequence[_Piece]) -> List[_Piece]:
    """Adds the rows with one cell inside the table and short rows at both of its ends."""
    taken = {id(piece) for piece in table}
    top, bottom = min(p.top for p in table), max(p.bottom for p in table)
    left = columns[0].left - _COLUMN_TOLERANCE
    line_height = median(ln["bbox"][3] - ln["bbox"][1] for p in table for ln in p.lines)

    others = [
        p
        for p in pieces
        if id(p) not in taken
        and left <= min(map(_left, p.cells))
        and _place_cells(p, columns)
    ]
    rows = [*table, *(p for p in others if top - 1.0 <= p.top <= bottom)]

    # A single cell in the first column could also be the title above the table or the text below it, and one
    # over several columns is a title.
    def belongs(p: _Piece) -> bool:
        if len(p.cells) >= 2:
            return True
        cell, column = p.cells[0], columns[p.columns[0]]
        return p.columns[0] > 0 and _left(cell) >= column.left - _COLUMN_TOLERANCE and len(cell) <= 3

    ends = [p for p in others if all(p is not row for row in rows) and belongs(p)]
    for p in sorted(ends, key=lambda p: -p.bottom):
        if -1.0 <= top - p.bottom <= 0.6 * line_height:
            rows.append(p)
            top = p.top
    for p in sorted(ends, key=lambda p: p.top):
        if -1.0 <= p.top - bottom <= 0.6 * line_height:
            rows.append(p)
            bottom = p.bottom
    return sorted(rows, key=lambda p: p.top)


def _without_page_header(group: List[_Piece], pieces: Sequence[_Piece]) -> List[_Piece]:
    """
    Rows without the running header or footer. With the page number beside it, it looks like a row of two cells
    that stands a little apart from the others.
    """
    rows = sorted(group, key=lambda p: p.top)
    if len(rows) <= _MIN_ROWS:
        return rows
    gaps = [below.top - above.bottom for above, below in zip(rows, rows[1:])]
    usual, height = median(gaps), median(_height(ln) for p in rows for ln in p.lines)

    def is_edge(row: _Piece, gap: float) -> bool:
        numbered = any(re.fullmatch(r"\d{1,4}", _cell_text(cell).strip()) for cell in row.cells)
        return len(row.cells) == 2 and numbered and gap > usual + 0.5 * height

    first = is_edge(rows[0], gaps[0]) and rows[0].top <= min(p.top for p in pieces) + 1.0
    last = is_edge(rows[-1], gaps[-1]) and rows[-1].bottom >= max(p.bottom for p in pieces) - 1.0
    return rows[first : len(rows) - last]


def _join_label_lines(rows: List[_Piece]) -> List[_Piece]:
    """
    Joins the two halves of a row whose label is printed in two lines. The second line starts with a small letter
    below the first one, and the figures of the row may stand beside either of them.
    """
    joined: List[_Piece] = []
    for row in rows:
        above, cell = joined[-1] if joined else None, row.cells[0]
        # Without its serial number a row is surely the rest of the one above, also where all lines stand far apart.
        numbered = above is not None and above.columns[0] == 0 and _LIST_MARKER.fullmatch(_cell_text(above.cells[0]).strip())
        near = (1.0 if numbered and row.columns[0] == 1 else 0.6) * _height(cell[0])
        if (
            above is not None
            and row.columns[0] in above.columns
            and not set(row.columns[1:]) & set(above.columns)
            and _text(cell[0])[:1].islower()
            and -2.0 < row.top - _bottom(above.cells[above.columns.index(row.columns[0])]) < near
        ):
            above.cells[above.columns.index(row.columns[0])].extend(cell)
            cells = sorted(zip(above.columns + row.columns[1:], above.cells + row.cells[1:]), key=lambda pair: pair[0])
            above.columns, above.cells = [at for at, _ in cells], [c for _, c in cells]
            row.joined = True
        else:
            joined.append(row)
    return joined


def _find_tables(pieces: Sequence[_Piece]) -> List[Tuple[List[_Piece], List[_Column]]]:
    tables = []
    taken: Set[int] = set()
    for group in (_without_page_header(g, pieces) for g in _groups(pieces)):
        columns = _find_columns(group)
        rows = [row for row in group if id(row) not in taken and columns and _place_cells(row, columns)]
        if len(rows) < _MIN_ROWS or not _is_table(rows, columns):
            continue
        rows = _complete(rows, columns, [p for p in pieces if id(p) not in taken])
        taken.update(id(row) for row in rows)
        rows = _join_label_lines(rows)
        for i, column in enumerate(columns):
            cells = [cell for row in rows if len(row.cells) >= 2 for cell, at in zip(row.cells, row.columns) if at == i]
            following = columns[i + 1].left if i + 1 < len(columns) else float("inf")
            column.left = min([column.left, *map(_left, cells)])
            column.right = max([column.right, *(_right(c) for c in cells if _right(c) <= following)])
        tables.append((rows, columns))
    return tables


def _space_between(columns: Sequence[_Column], i: int) -> Tuple[float, float]:
    """Where the text of column i has to end and that of the next column may begin."""
    end, start = columns[i].right, columns[i + 1].left
    if columns[i + 1].alignment == "left":
        return start - 4.0, start
    if columns[i].alignment == "right":
        return end, end + 4.0
    # Both columns grow into the space.
    middle = (end + start) / 2.0
    return middle - 2.0, middle + 2.0


def _cell_box(
    piece: _Piece, position: int, columns: Sequence[_Column]
) -> Tuple[Tuple[float, float, float, float], str]:
    """
    The place of a cell and the alignment of its text. A translation may be longer than its source, so the cell
    takes the free space up to its neighbours.
    """
    cell, at = piece.cells[position], piece.columns[position]
    column = columns[at]
    top, left = _top(cell), _left(cell)
    if piece.floor:
        # Every cell covers the whole height of its row. A line that the PDF runs on from the column before stays
        # out of that column, or the cells would change places.
        top, left = piece.top, max(left, column.left - _COLUMN_TOLERANCE) if at else left
    after = piece.columns[position + 1] if position + 1 < len(piece.columns) else len(columns)
    last = max([at, *(i for i in range(at, after) if columns[i].left < _right(cell))])
    left_limit = _space_between(columns, at - 1)[1] if at else columns[0].left
    right_limit = _space_between(columns, last)[0] if last + 1 < len(columns) else columns[-1].right
    left_limit, right_limit = min(left_limit, left), max(right_limit, _right(cell))

    middle = (columns[at].left + columns[last].right) / 2.0
    alignment = column.alignment
    if last > at or abs(_ANCHORS[alignment](cell) - column.anchor) > _COLUMN_TOLERANCE:
        # A heading may stand centred over a column of another kind.
        alignment = "center" if abs(_middle(cell) - middle) <= _COLUMN_TOLERANCE else alignment
    if alignment == "right":
        x0, x1 = left_limit, _right(cell)
    elif alignment == "center":
        half = max(min(_middle(cell) - left_limit, right_limit - _middle(cell)), _right(cell) - _middle(cell))
        x0, x1 = _middle(cell) - half, _middle(cell) + half
    else:
        x0, x1 = left, right_limit
    if piece.floor:
        alignment = "left"
    return (x0, top, x1, piece.floor or _bottom(cell)), alignment


def _cluster(values: Sequence[Tuple[float, int]], tolerance: float) -> List[List[Tuple[float, int]]]:
    clusters: List[List[Tuple[float, int]]] = []
    for value in sorted(values):
        if clusters and value[0] - clusters[-1][-1][0] <= tolerance:
            clusters[-1].append(value)
        else:
            clusters.append([value])
    return clusters


def _serial_runs(lines: Sequence[Line]) -> List[List[Line]]:
    """Numbers that count upwards below each other, as in the first column of a numbered table."""
    found = [ln for ln in lines if _SERIAL.fullmatch(_text(ln))]
    runs: List[List[Line]] = []
    for cluster in _cluster([(ln["bbox"][0], i) for i, ln in enumerate(found)], 8.0):
        run: List[Line] = []
        for line in [*sorted((found[i] for _, i in cluster), key=lambda ln: ln["bbox"][1]), None]:
            number = int(_SERIAL.fullmatch(_text(line))[1]) if line else 0
            if run and (line is None or not 0 < number - int(_SERIAL.fullmatch(_text(run[-1]))[1]) <= 3):
                marked = sum(bool(_SERIAL.fullmatch(_text(ln))[2]) for ln in run)
                if len(run) >= _MIN_ROWS and marked >= 2 * len(run) / 3:
                    runs.append(run)
                run = []
            if line:
                run.append(line)
    return runs


def _column_of(line: Line, lefts: Sequence[float]) -> int:
    """The column that holds most of the line."""
    ends = [*(left - 4.0 for left in lefts[1:]), float("inf")]
    x0, _, x1, _ = line["bbox"]
    return max(range(len(lefts)), key=lambda i: min(x1, ends[i]) - max(x0, lefts[i] - 4.0))


def _whole_lines(lines: Sequence[Line]) -> Cell:
    """Justified text comes in several pieces for one printed line. They become one line again."""
    out: Cell = []
    for row in _printed_lines(lines):
        row = sorted(row, key=lambda ln: ln["bbox"][0])
        if len(row) == 1:
            out.append(row[0])
            continue
        spans: List[Dict[str, Any]] = []
        for line in row:
            if spans and not spans[-1].get("text", "").endswith(" "):
                spans.append({**line["spans"][0], "text": " "})
            spans.extend(line["spans"])
        box = (row[0]["bbox"][0], min(ln["bbox"][1] for ln in row), max(ln["bbox"][2] for ln in row), max(ln["bbox"][3] for ln in row))
        out.append({**row[0], "spans": spans, "bbox": box})
    return out


def _numbered_row(source: int, lines: Sequence[Line], lefts: Sequence[float]) -> _Piece:
    by_column: Dict[int, List[Line]] = {}
    for line in lines:
        by_column.setdefault(_column_of(line, lefts), []).append(line)
    columns = sorted(by_column)
    return _Piece(source, [_whole_lines(by_column[at]) for at in columns], columns, floor=max(ln["bbox"][3] for ln in lines))


def _numbered_table(
    run: Sequence[Line], lines: Sequence[Line], source: Dict[int, int]
) -> Optional[Tuple[List[_Piece], List[_Column], List[Line], int]]:
    """
    A table whose rows are numbered, where texts are wrapped within their cells. The numbers say where each row
    begins, which the lines alone do not: every wrapped line has other wrapped lines beside it.
    Returns the rows, the columns, the lines they took and how many of the numbers they cover.
    """
    height = median(map(_height, lines))
    serials = {id(ln) for ln in run}
    beside: List[Tuple[float, int]] = []
    for row, serial in enumerate(run):
        _, top, right, bottom = serial["bbox"]
        beside.extend(
            (ln["bbox"][0], row)
            for ln in lines
            if ln is not serial and ln["bbox"][0] >= right - 1.0 and top <= (ln["bbox"][1] + ln["bbox"][3]) / 2.0 <= bottom
        )
    starts = [c[0][0] for c in _cluster(beside, 6.0) if len({row for _, row in c}) >= 0.6 * len(run)]
    if len(starts) < 2:
        return None
    lefts = [min(ln["bbox"][0] for ln in run), *starts]
    # Where the numbers share their lines with text, the rest of that text is indented below them.
    first_text = lefts[1] - 6.0
    if any(_SERIAL.fullmatch(_text(ln))[3] for ln in run):
        first_text = lefts[0] + 6.0

    others = sorted(
        (ln for ln in lines if id(ln) not in serials and ln["bbox"][0] >= first_text),
        key=lambda ln: (ln["bbox"][1], ln["bbox"][0]),
    )
    rows: List[List[Line]] = []
    for k, serial in enumerate(run):
        start = serial["bbox"][1] - 0.5 * height
        end = run[k + 1]["bbox"][1] - 0.5 * height if k + 1 < len(run) else float("inf")
        row, bottom = [serial], serial["bbox"][3]
        for line in others:
            if start <= line["bbox"][1] < end:
                if line["bbox"][1] - bottom > 0.9 * height:
                    break
                row.append(line)
                bottom = max(bottom, line["bbox"][3])
        rows.append(row)
        if k + 1 < len(run) and run[k + 1]["bbox"][1] - bottom > _MAX_ROW_GAP * height:
            break
    covered = len(rows)
    if covered < _MIN_ROWS:
        return None
    # Wrapped lines begin where their column begins. Where many do not, a column was missed, for example one
    # whose text is centred, and the cells would run into each other.
    wrapped_lines = [ln for row in rows for ln in row[1:]]
    at_a_column = [ln for ln in wrapped_lines if any(-6.0 <= ln["bbox"][0] - x <= 2 * height for x in lefts)]
    if len(at_a_column) < 0.75 * len(wrapped_lines):
        return None

    # The heading, or the rest of a row from the page before.
    above, top = [], run[0]["bbox"][1]
    in_rows = {id(ln) for row in rows for ln in row}
    for line in sorted(others, key=lambda ln: -ln["bbox"][3]):
        if id(line) not in in_rows and line["bbox"][1] < run[0]["bbox"][1] - 0.5 * height:
            if top - line["bbox"][3] > 1.2 * height:
                continue
            above.append(line)
            top = min(top, line["bbox"][1])

    pieces = [_numbered_row(source[id(row[0])], row, lefts) for row in rows]
    columns = [
        _Column(left, left, "left", left) for left in lefts
    ]
    for i, column in enumerate(columns):
        following = lefts[i + 1] if i + 1 < len(lefts) else float("inf")
        rights = [_right(c) for p in pieces for c, at in zip(p.cells, p.columns) if at == i and _right(c) <= following]
        column.right = max(rights, default=min(following, max(ln["bbox"][2] for ln in lines)))
    wrapped = any(len(cell) > 1 for piece in pieces for cell in piece.cells)
    if not wrapped or not _is_table(pieces, columns):
        return None
    if len({_column_of(ln, lefts) for ln in above}) >= 2:
        heading = _numbered_row(source[id(above[-1])], above, lefts)
        # A heading is often printed in one line over several columns, so it keeps the width it has.
        heading.floor = None
        pieces.insert(0, heading)
        rows.insert(0, above)
    return pieces, columns, [ln for row in rows for ln in row], covered


def _numbered_tables(
    blocks: Sequence[Dict[str, Any]]
) -> Tuple[List[Tuple[List[_Piece], List[_Column]]], Set[int]]:
    """The numbered tables of a page and the lines in them."""
    lines: List[Line] = []
    source: Dict[int, int] = {}
    for i, block in enumerate(blocks):
        if block.get("type", 0) == 0:
            for line in block.get("lines", []):
                if _text(line):
                    lines.append(line)
                    source[id(line)] = i
    tables, taken = [], set()
    queue = _serial_runs(lines)
    while queue:
        run = queue.pop(0)
        found = _numbered_table(run, [ln for ln in lines if id(ln) not in taken], source)
        if found is None:
            continue
        rows, columns, used, covered = found
        tables.append((rows, columns))
        taken.update(map(id, used))
        if len(run) - covered >= _MIN_ROWS:
            queue.append(run[covered:])
    return tables, taken


def turn_of(line: Line) -> int:
    x, y = line.get("dir", (1.0, 0.0))
    return _TURNS.get((round(x), round(y)), 0)


def turn_box(box: Sequence[float], turn: int, width: float = 0.0, height: float = 0.0) -> Tuple[float, ...]:
    """
    A box of the page as it lies when the page is turned until text of this turn reads from left to right. `width`
    and `height` are those of the page; without them the box is moved, which does not matter for comparing boxes.
    """
    x0, y0, x1, y1 = box
    if turn == 90:
        return (height - y1, x0, height - y0, x1)
    if turn == 180:
        return (width - x1, height - y1, width - x0, height - y0)
    if turn == 270:
        return (y0, width - x1, y1, width - x0)
    return (x0, y0, x1, y1)


def turn_lines(lines: Sequence[Line], turn: int) -> List[Line]:
    """The lines with their boxes turned by `turn`. Turning by 360 - turn puts them back."""
    return [
        {
            **line,
            "bbox": turn_box(line["bbox"], turn),
            "spans": [
                {**span, "bbox": turn_box(span["bbox"], turn)} if "bbox" in span else span
                for span in line.get("spans", [])
            ],
        }
        for line in lines
    ]


def split_table_rows(blocks: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    The blocks of a page with every table row replaced by its cells. A table has three rows or more whose cells
    stand in the same columns, and is no contents page, list, index or text in columns. Text that is printed
    sideways or upside down is read in its own direction, and its blocks are marked with TURN.
    """
    turns = {turn_of(ln) for b in blocks for ln in b.get("lines", [])}
    if turns <= {0}:
        return _split_upright(blocks)

    out: List[Tuple[int, Dict[str, Any]]] = []
    rows_before = 0
    for turn in sorted(turns):
        part = []
        for i, block in enumerate(blocks):
            if block.get("type", 0) != 0:
                if turn == 0:
                    out.append((i, block))
                continue
            lines = [ln for ln in block.get("lines", []) if turn_of(ln) == turn]
            if not lines:
                continue
            if turn == 0 and len(lines) == len(block["lines"]):
                part.append({**block, "source_block": i})
                continue
            lines = turn_lines(lines, turn) if turn else lines
            box = (_left(lines), _top(lines), _right(lines), _bottom(lines))
            part.append({**block, "lines": lines, "bbox": box, "source_block": i})
        found = _split_upright(part)
        for block in found:
            if TABLE_ROW in block:
                block = {**block, TABLE_ROW: block[TABLE_ROW] + rows_before}
            if turn:
                box = turn_box(block["bbox"], 360 - turn)
                block = {**block, "lines": turn_lines(block["lines"], 360 - turn), "bbox": box, TURN: turn}
                if ERASE in block:
                    block[ERASE] = [turn_box(b, 360 - turn) for b in block[ERASE]]
            out.append((block.pop("source_block") if turn else block["source_block"], block))
        rows_before += sum(TABLE_ROW in b for b in found)
    return [{k: v for k, v in block.items() if k != "source_block"} for _, block in sorted(out, key=lambda o: o[0])]


def _split_upright(blocks: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    numbered, taken = _numbered_tables(blocks)
    pieces_of = {}
    for i, block in enumerate(blocks):
        if block.get("type", 0) == 0:
            free = [ln for ln in block.get("lines", []) if id(ln) not in taken]
            pieces_of[i] = _split_block(i, {**block, "lines": free})
    tables = _find_tables([p for pieces in pieces_of.values() for p in pieces])
    for rows, _ in numbered:
        for row in rows:
            pieces_of[row.source].append(row)
    for pieces in pieces_of.values():
        if any(p.floor for p in pieces):
            pieces.sort(key=lambda p: p.top)
    tables += numbered
    if not tables:
        return list(blocks)

    in_table: Dict[int, Tuple[int, List[_Piece], List[_Column]]] = {}
    number = 0
    for rows, columns in tables:
        for row in rows:
            in_table[id(row)] = (number, rows, columns)
            number += 1

    out: List[Dict[str, Any]] = []
    for i, block in enumerate(blocks):
        pieces = pieces_of.get(i, [])
        lost = any(id(ln) in taken for ln in block.get("lines", []))
        if not lost and not any(id(p) in in_table or p.joined for p in pieces):
            out.append(block)
            continue
        # Text of the block that is not in the table keeps together where it stands together.
        rest: List[Line] = []
        for piece in [*pieces, None]:
            if piece is not None and piece.joined:
                continue
            if piece is not None and id(piece) not in in_table:
                rest.extend(piece.lines)
                continue
            if rest:
                out.append({**block, "lines": rest, "bbox": (_left(rest), _top(rest), _right(rest), _bottom(rest))})
                rest = []
            if piece is None:
                continue
            row_number, rows, columns = in_table[id(piece)]
            marks = {
                TABLE_ROW: row_number,
                ROW_CELLS: len(piece.cells),
                TABLE_PLACE: (rows[0].top, columns[0].left),
            }
            for position, cell in enumerate(piece.cells):
                box, alignment = _cell_box(piece, position, columns)
                if len(piece.cells) == 1:
                    box = (_left(cell), _top(cell), _right(cell), _bottom(cell))
                if piece.floor:
                    marks[ONE_TEXT] = True
                    marks[ERASE] = [tuple(ln["bbox"]) for ln in cell if ln["bbox"][0] < box[0] - 1.0]
                out.append({**block, **marks, "lines": cell, "bbox": box, CELL_ALIGNMENT: alignment})
    return out
