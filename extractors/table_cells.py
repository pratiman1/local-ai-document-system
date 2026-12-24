"""
extractors/table_cells.py
-------------------------
Tables without vertical rules reach us as one text block per row, with all cells in it. Read as a paragraph,
a row is translated as one sentence, and its cells cannot be told apart afterwards. Both the translation
units and the PDF regions are therefore built from the cells found here.
"""

from __future__ import annotations

from statistics import median
from typing import Any, Dict, List, Sequence

# Keys on the blocks of a table: the number of the row on the page, how many cells the row has, and the
# place of the table, which keeps its rows in order.
TABLE_ROW, ROW_CELLS, TABLE_PLACE = "table_row", "row_cells", "table_place"
# Between the cells of one row in the text of a page.
CELL_SEPARATOR = " | "

_COLUMN_TOLERANCE = 3.0


def _text(line: Dict[str, Any]) -> str:
    return "".join(s.get("text", "") for s in line.get("spans", [])).strip()


def _cells(block: Dict[str, Any]) -> List[List[Dict[str, Any]]]:
    """The lines of a block by column, from left to right. A wrapped line starts where its cell starts."""
    columns: List[List[Dict[str, Any]]] = []
    for line in sorted((ln for ln in block.get("lines", []) if _text(ln)), key=lambda ln: ln["bbox"][0]):
        if columns and line["bbox"][0] - columns[-1][0]["bbox"][0] <= _COLUMN_TOLERANCE:
            columns[-1].append(line)
        else:
            columns.append([line])
    return [sorted(column, key=lambda ln: ln["bbox"][1]) for column in columns]


def _is_row(cells: Sequence[Sequence[Dict[str, Any]]]) -> bool:
    """Side by side without overlap, and all starting on the first line of the row."""
    if len(cells) < 2:
        return False
    top = min(ln["bbox"][1] for cell in cells for ln in cell)
    height = median(ln["bbox"][3] - ln["bbox"][1] for cell in cells for ln in cell)
    starts_together = all(cell[0]["bbox"][1] - top <= 0.5 * height for cell in cells)
    apart = all(max(ln["bbox"][2] for ln in a) <= b[0]["bbox"][0] + 1.0 for a, b in zip(cells, cells[1:]))
    return starts_together and apart


def _has_letters(cell: Sequence[Dict[str, Any]]) -> bool:
    return any(c.isalpha() for ln in cell for c in _text(ln))


def split_table_rows(blocks: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    The blocks of a page with every table row replaced by its cells. A table has three rows or more with
    three cells or more, and words in at least two of them: a contents row has a number, a title and a page.
    """
    text_blocks = [b for b in blocks if b.get("type", 0) == 0]
    cells_of = {id(b): _cells(b) for b in text_blocks}
    full = [b for b in text_blocks if len(cells_of[id(b)]) >= 3 and _is_row(cells_of[id(b)])]
    if len(full) < 3 or median(sum(map(_has_letters, cells_of[id(b)])) for b in full) < 2:
        return list(blocks)

    starts: List[float] = []
    for x in sorted(cell[0]["bbox"][0] for b in full for cell in cells_of[id(b)]):
        if not starts or x - starts[-1] > _COLUMN_TOLERANCE:
            starts.append(x)

    def column(cell: Sequence[Dict[str, Any]]) -> int:
        x = cell[0]["bbox"][0]
        return next((i for i, start in enumerate(starts) if abs(x - start) <= 2 * _COLUMN_TOLERANCE), -1)

    # Cells that start at many different places are words of a line, not columns.
    if len(starts) > 2 * max(len(cells_of[id(b)]) for b in full):
        return list(blocks)

    top, bottom = min(b["bbox"][1] for b in full), max(b["bbox"][3] for b in full)
    rows = [
        b
        for b in text_blocks
        if cells_of[id(b)]
        and top - 1.0 <= b["bbox"][1] <= bottom
        and all(column(cell) >= 0 for cell in cells_of[id(b)])
        and (len(cells_of[id(b)]) == 1 or _is_row(cells_of[id(b)]))
    ]
    # A table may begin or end with rows of one or two cells, such as a cell continued from the page before.
    # A single cell in the first column could also be the title above the table or the text below it.
    line_height = median(ln["bbox"][3] - ln["bbox"][1] for b in full for cell in cells_of[id(b)] for ln in cell)
    others = [
        b
        for b in text_blocks
        if all(b is not row for row in rows)
        and cells_of[id(b)]
        and all(column(cell) >= 0 for cell in cells_of[id(b)])
        and (_is_row(cells_of[id(b)]) or (len(cells_of[id(b)]) == 1 and column(cells_of[id(b)][0]) > 0))
    ]
    first, last = min(b["bbox"][1] for b in rows), max(b["bbox"][3] for b in rows)
    for block in sorted(others, key=lambda b: -b["bbox"][3]):
        if -1.0 <= first - block["bbox"][3] <= 0.6 * line_height:
            rows.append(block)
            first = block["bbox"][1]
    for block in sorted(others, key=lambda b: b["bbox"][1]):
        if -1.0 <= block["bbox"][1] - last <= 0.6 * line_height:
            rows.append(block)
            last = block["bbox"][3]
    top = first

    row_number = {id(b): n for n, b in enumerate(sorted(rows, key=lambda b: b["bbox"][1]))}
    right_edge = max(b["bbox"][2] for b in rows)

    out: List[Dict[str, Any]] = []
    for block in blocks:
        if id(block) not in row_number:
            out.append(block)
            continue
        cells = cells_of[id(block)]
        marks = {TABLE_ROW: row_number[id(block)], ROW_CELLS: len(cells), TABLE_PLACE: (top, starts[0])}
        if len(cells) == 1:
            out.append({**block, **marks})
            continue
        for cell in cells:
            following = column(cell) + 1
            free = starts[following] - 4.0 if following < len(starts) else right_edge
            out.append({
                **block,
                **marks,
                "lines": cell,
                "bbox": (
                    min(ln["bbox"][0] for ln in cell),
                    min(ln["bbox"][1] for ln in cell),
                    # A translation may be longer, so the cell takes the free space up to the next column.
                    max(free, *(ln["bbox"][2] for ln in cell)),
                    max(ln["bbox"][3] for ln in cell),
                ),
            })
    return out
