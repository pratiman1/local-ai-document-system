"""
extractors/formulas.py
----------------------
Finds the formulas of a printed page. An equation editor sets a formula as many loose lines of one or two signs, and
often from the same fonts as the text around it, so neither a font name nor a block of the PDF shows where it is.
A formula is a group of such pieces that stand close together, hold no word and hold mathematical signs.

It has nothing to translate. Sent to a translation model it comes back as code or as other figures, and drawn again
its pieces fall apart. So it is taken out of the text and stays on the page as it was printed.

Signs on the line of a sentence, as in "where y₁(t) = 0 is given", belong to the sentence. They are put back into its
line, unless they are built higher than a line, such as a fraction.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List, Sequence, Tuple

from extractors.table_cells import ROW_CELLS, TABLE_PLACE, split_table_rows

Line = Dict[str, Any]
Box = Tuple[float, float, float, float]

# Names of functions are the same in every language.
_FUNCTIONS = {
    "sin", "cos", "tan", "cot", "sec", "csc", "cosec", "sinh", "cosh", "tanh", "coth", "sech", "csch", "arcsin", "arccos",
    "arctan", "log", "exp", "lim", "max", "min", "sup", "inf", "det", "dim", "ker", "arg", "mod", "gcd", "div", "curl", "grad",
}  # fmt: skip
# Not the symbols of elements, such as "He" and "No".
_SHORT_WORDS = {
    "an", "as", "at", "be", "by", "do", "he", "is", "it", "no", "of", "on", "or", "so", "to", "us", "we", "If", "Is", "It", "So", "We",
    "An", "As", "At", "By", "On", "Or", "To",
}  # fmt: skip
# "sin(at)" and "cos an" hold variables, no words.
_ARGUMENT = re.compile(rf"\b(?:{'|'.join(sorted(_FUNCTIONS, key=len, reverse=True))})\s*\(?\s*\w{{1,2}}\b|\(\s*(?:at|an)\s*\)")
_VARIABLES = re.compile(r"a[tn](?:\s*d[a-z])?")
_LIST_NUMBER = re.compile(r"\d{1,2}\.")
_MOST_SIGNS_OF_A_PIECE = 60
# Codes of the Symbol font in the private area of Unicode that stand for mathematical signs. Bullets are not listed.
_SYMBOL_CODES = {
    0xA2: "′", 0xA3: "≤", 0xA5: "∞", 0xAB: "↔", 0xAC: "←", 0xAE: "→", 0xB0: "°", 0xB1: "±", 0xB3: "≥", 0xB4: "×", 0xB5: "∝",
    0xB6: "∂", 0xB8: "÷", 0xB9: "≠", 0xBA: "≡", 0xBB: "≈", 0xC5: "⊕", 0xC6: "∅", 0xC7: "∩", 0xC8: "∪", 0xCC: "⊂", 0xCD: "⊆",
    0xCE: "∈", 0xCF: "∉", 0xD0: "∠", 0xD1: "∇", 0xD5: "∏", 0xD6: "√", 0xD7: "⋅", 0xDB: "⇔", 0xDE: "⇒", 0xE5: "∑", 0xF2: "∫",
    0x2B: "+", 0x2D: "−", 0x2F: "/", 0x3C: "<", 0x3D: "=", 0x3E: ">", 0x28: "(", 0x29: ")", 0x5B: "[", 0x5D: "]", 0x7E: "∼",
    **dict(zip(range(0x61, 0x7B), "αβχδεφγηιϕκλμνοπθρστυϖωξψζ")),
    **dict(zip(range(0x41, 0x5B), "ΑΒΧΔΕΦΓΗΙϑΚΛΜΝΟΠΘΡΣΤΥςΩΞΨΖ")),
}  # fmt: skip
# Pieces of tall brackets.
_BRACKET_CODES = {*range(0xE6, 0xF0), *range(0xF3, 0xFF)}
_SIGNS = set("=<>±×÷∑∫∬∭∮√≤≥≠≈≡∞∂∇∈∉⊂⊃⊆⊇∪∩→⇒⇔∝∏")
_PRIVATE = re.compile("[\uf020-\uf0ff]")


def readable_signs(text: str) -> str:
    """The text with ordinary signs in place of codes of the Symbol font, which other fonts cannot show."""
    if len(text.strip()) < 2:
        # A bullet has the code of a letter.
        return text
    return _PRIVATE.sub(lambda m: _SYMBOL_CODES.get(ord(m.group()) - 0xF000, m.group()), text)


def signs_only(text: str) -> str:
    """The signs of a text for a comparison: "H₂O" as "H2O", codes of the Symbol font as signs, no spaces or brackets."""
    text = _PRIVATE.sub(lambda m: _SYMBOL_CODES.get(ord(m.group()) - 0xF000, ""), text)
    return re.sub(r"[\s()\[\]{}]", "", unicodedata.normalize("NFKC", text)).replace("-", "−").replace("–", "−")


_RAISED = str.maketrans("0123456789+-−=()n", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻⁼⁽⁾ⁿ")
_LOWERED = str.maketrans("0123456789+-−=()n", "₀₁₂₃₄₅₆₇₈₉₊₋₋₌₍₎ₙ")


def with_readable_signs(blocks: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    The blocks with signs that every font has, and with small raised and lowered figures behind a variable or a
    number. Without them "x²" is read as "x2" and "10⁵" as "105". Marks of footnotes behind words stay as they are.
    """
    out = []
    for block in blocks:
        lines = []
        for line in block.get("lines", []):
            spans, before, size = [], "", _size(line)
            base = [s["origin"][1] for s in line.get("spans", []) if s.get("origin") and s.get("size", 0.0) > 0.9 * size]
            for span in line.get("spans", []):
                text = str(span.get("text") or "")
                text = readable_signs(text) if len(line["spans"]) > 1 or len(text.strip()) > 1 else text
                figures = text.strip()
                if (
                    base and span.get("origin") and span.get("size", size) <= 0.85 * size
                    and re.fullmatch(r"[-+−=()n\d]+", figures) and figures.isascii() | ("−" in figures)
                    and re.search(r"(?:(?<![^\W\d_])[^\W\d_]|\d)$", before)
                ):  # fmt: skip
                    moved = span["origin"][1] - base[0]
                    if abs(moved) > 0.08 * size:
                        text = text.translate(_RAISED if moved < 0 else _LOWERED)
                before += text
                spans.append(span if text == span.get("text") else {**span, "text": text})
            lines.append({**line, "spans": spans})
        out.append({**block, "lines": lines} if "lines" in block else block)
    return out


def _text(line: Line) -> str:
    return "".join(str(span.get("text") or "") for span in line.get("spans", []))


def _is_sign(char: str) -> bool:
    code = ord(char) - 0xF000
    # Bullets of other sign fonts have the codes of letters.
    return char in _SIGNS or code in _BRACKET_CODES or _SYMBOL_CODES.get(code, " ") in _SIGNS | {"+", "−"}


def words_of(text: str) -> List[str]:
    """The words of three or more letters, without the names of functions."""
    words = re.findall(r"[^\W\d_]{3,}", _PRIVATE.sub(" ", text))
    return [w for w in words if w.lower() not in _FUNCTIONS]


def _is_piece(text: str) -> bool:
    if words_of(text) or any(w in _SHORT_WORDS for w in re.findall(r"[^\W\d_]{2,}", _ARGUMENT.sub(" ", text))):
        return False
    return 0 < len("".join(text.split())) <= _MOST_SIGNS_OF_A_PIECE


def _is_loose_sign(text: str) -> bool:
    """A variable or a sign by itself. Numbers may be cells or page numbers, and "(a)" or "b." begins an item."""
    text = "".join(text.split())
    if any(c.isalpha() for c in readable_signs(text)):
        # The arrow of a vector stands over its letter.
        text = text.replace("\uf072", "")
    return (
        0 < len(text) <= 3 and text not in ("a", "A", "I") and any(c.isalpha() or _is_sign(c) or c in "()[]+" for c in text)
        and not re.fullmatch(r"\(?\w{1,2}[.):]", text) and not text.endswith(":")
    )  # fmt: skip


def _box(line: Line) -> Box:
    x0, y0, x1, y1 = line["bbox"]
    # The box of a line is higher than its letters.
    slack = 0.15 * (y1 - y0)
    return x0, y0 + slack, x1, y1 - slack


def _size(line: Line) -> float:
    return max((float(span.get("size") or 0.0) for span in line.get("spans", [])), default=0.0)


def _near(a: Box, b: Box, across: float, down: float) -> bool:
    return max(a[0], b[0]) - min(a[2], b[2]) <= across and max(a[1], b[1]) - min(a[3], b[3]) <= down


def _baseline(line: Line) -> float:
    size = _size(line)
    on_it = [s["origin"][1] for s in line.get("spans", []) if s.get("origin") and s.get("size", 0.0) > 0.9 * size]
    return on_it[0] if on_it else line["bbox"][3] - 0.2 * (line["bbox"][3] - line["bbox"][1])


def _beside(a: Line, b: Line) -> bool:
    """On one printed line, with no more than the space between two words."""
    size = max(_size(a), _size(b), 6.0)
    if max(a["bbox"][0], b["bbox"][0]) - min(a["bbox"][2], b["bbox"][2]) > 0.7 * size:
        return False
    if abs(_baseline(a) - _baseline(b)) <= 0.12 * size:
        return True
    # An exponent or an index.
    small, big = sorted((a, b), key=_size)
    return _size(small) <= 0.85 * _size(big) and abs(_baseline(small) - _baseline(big)) <= 0.5 * size


def _inline_rows(blocks: Sequence[Dict[str, Any]], pieces: Sequence[Line]) -> List[List[Line]]:
    """Lines with words, each with the signs of its sentence that the PDF holds as lines of their own."""
    is_piece = set(map(id, pieces))
    rows: List[List[Line]] = []
    taken: set = set()
    for block in blocks:
        with_words = [
            ln for ln in block.get("lines", [])
            if id(ln) not in is_piece and re.search(r"[^\W\d_]{2}", _text(ln)) and tuple(ln.get("dir") or (1.0, 0.0)) == (1.0, 0.0)
        ]  # fmt: skip
        for line in with_words:
            if id(line) in taken:
                continue
            row, at = [line], 0
            while at < len(row):
                here = row[at]
                near = [ln for ln in pieces if id(ln) not in taken and not any(ln is r for r in row) and _beside(here, ln)]
                if id(here) in is_piece:
                    near += [ln for ln in with_words if id(ln) not in taken and not any(ln is r for r in row) and _beside(here, ln)]
                row += near
                at += 1
            # A lone "if" or "and" stands between the parts of a formula.
            words = re.findall(r"[^\W\d_]{2,}", " ".join(_text(ln) for ln in row if id(ln) not in is_piece))
            if len(row) > 1 and (len(words) > 1 or not {w.lower() for w in words} <= {"if", "and", "or", "for"}):
                rows.append(row)
                taken.update(map(id, row))
    kept = []
    for row in rows:
        loose = [ln for ln in pieces if id(ln) not in taken]
        size = max(_size(ln) for ln in row if id(ln) not in is_piece)
        built = [
            ln for ln in row
            if id(ln) in is_piece and (
                _size(ln) > 1.25 * size or any(ord(c) - 0xF000 in _BRACKET_CODES for c in _text(ln))
                or any(_near(_box(ln), _box(other), 0.8 * size, 0.35 * size) for other in loose)
            )
        ]  # fmt: skip
        at = 0
        while at < len(built):
            here = built[at]
            built += [ln for ln in row if id(ln) in is_piece and not any(ln is b for b in built) and _beside(here, ln)]
            at += 1
        rest = [ln for ln in row if not any(ln is b for b in built)]
        # Without the fraction the row may fall into parts that do not touch.
        for line in [ln for ln in rest if id(ln) not in is_piece]:
            if not any(line is r for r in rest):
                continue
            part, at = [line], 0
            while at < len(part):
                part += [
                    ln for ln in rest
                    if not any(ln is p for p in part) and (id(part[at]) in is_piece or id(ln) in is_piece) and _beside(part[at], ln)
                ]  # fmt: skip
                at += 1
            rest = [ln for ln in rest if not any(ln is p for p in part)]
            # A number by itself may be the next cell of a table.
            if any(re.search(r"[^\W\d_]", _text(ln)) or any(map(_is_sign, _text(ln))) for ln in part if id(ln) in is_piece):
                kept.append(part)
    return kept


def _one_line(row: Sequence[Line]) -> Line:
    spans: List[Dict[str, Any]] = []
    before = None
    for line in sorted(row, key=lambda ln: ln["bbox"][0]):
        own = [span for span in line.get("spans", []) if span.get("text")]
        gap = line["bbox"][0] - before["bbox"][2] if before else 0.0
        if spans and own and gap > 0.12 * _size(line) and not (spans[-1]["text"][-1:].isspace() or own[0]["text"][:1].isspace()):
            spans.append({**spans[-1], "text": " "})
        spans += own
        before = line
    edges = [line["bbox"] for line in row]
    box = tuple(edge(b[i] for b in edges) for i, edge in enumerate((min, min, max, max)))
    return {**next(ln for ln in row if words_of(_text(ln)) or ln is row[0]), "spans": spans, "bbox": box}


def _with_inline_signs(blocks: Sequence[Dict[str, Any]], pieces: Sequence[Line]) -> Tuple[List[Dict[str, Any]], List[Line]]:
    rows = _inline_rows(blocks, pieces)
    if not rows:
        return list(blocks), list(pieces)
    joined = {id(row[0]): _one_line(row) for row in rows}
    gone = {id(line) for row in rows for line in row}
    out = []
    for block in blocks:
        old = block.get("lines", [])
        lines = [joined.get(id(line), line) for line in old if id(line) in joined or id(line) not in gone]
        if not old or all(a is b for a, b in zip(lines, old)) and len(lines) == len(old):
            out.append(block)
        elif lines:
            out.append(_with_lines(block, lines))
    return out, [line for line in pieces if id(line) not in gone]


def _with_lines(block: Dict[str, Any], lines: Sequence[Line]) -> Dict[str, Any]:
    edges = [line["bbox"] for line in lines if _text(line).strip()] or [block["bbox"]]
    return {**block, "lines": list(lines), "bbox": tuple(edge(b[i] for b in edges) for i, edge in enumerate((min, min, max, max)))}


def _apart(lines: Sequence[Line], formulas: Sequence[Box]) -> List[List[Line]]:
    """The lines of a block, parted where a formula stands between two of them, so that no paragraph lies over it."""
    parts: List[List[Line]] = [[]]
    for line in lines:
        if parts[-1]:
            above, below = _box(parts[-1][-1]), _box(line)
            if any(
                above[3] <= (f[1] + f[3]) / 2.0 <= below[1] and min(f[2], max(above[2], below[2])) > max(f[0], min(above[0], below[0]))
                for f in formulas
            ):
                parts.append([])
        parts[-1].append(line)
    return parts


def _groups(pieces: Sequence[Line]) -> List[List[Line]]:
    groups: List[List[Line]] = []
    waiting = sorted(pieces, key=lambda ln: ln["bbox"][1])
    while waiting:
        group, at = [waiting.pop(0)], 0
        while at < len(group):
            box, size = _box(group[at]), max(8.0, _size(group[at]))
            close = [ln for ln in waiting if _near(box, _box(ln), 2.0 * size, 0.35 * size)]
            waiting = [ln for ln in waiting if not any(ln is c for c in close)]
            group += close
            at += 1
        groups.append(group)
    return groups


def _is_formula(group: Sequence[Line]) -> bool:
    texts = [_text(line) for line in group]
    signs = sum(any(map(_is_sign, text)) for text in texts)
    letters = sum(any(c.isalpha() for c in _PRIVATE.sub("", text)) for text in texts)
    figures = sum(any(c.isdigit() for c in text) for text in texts)
    if len(group) == 1:
        # "y = 2x + 1" on a line of its own, but not the "p < 0.05" of a table.
        joined = readable_signs(texts[0])
        return "=" in joined and letters > 0 and len(re.findall(r"[-+−×÷/^=(]", joined)) >= 2
    if any(ord(c) - 0xF000 in _BRACKET_CODES for text in texts for c in text):
        return letters + figures >= 1
    greek = sum(any(0x41 <= ord(c) - 0xF000 <= 0x7A for c in text) for text in texts)
    if greek and len(group) >= 3 and letters >= 2:
        signs += greek
    # In a table a few cells may hold a sign, in a formula many pieces do.
    return signs >= max(1, 0.12 * len(group)) and letters >= 1


def _around(lines: Sequence[Line]) -> Box:
    boxes = [_box(line) for line in lines]
    return min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)


def _grown(box: Box, down: float) -> Box:
    return box[0], box[1] - down, box[2], box[3] + down


def _holds(box: Sequence[float], inner: Sequence[float]) -> bool:
    x, y = (inner[0] + inner[2]) / 2.0, (inner[1] + inner[3]) / 2.0
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def _tables_of_words(blocks: Sequence[Dict[str, Any]], formulas: Sequence[Box]) -> List[Box]:
    """The tables of which most cells are no part of a formula, such as one of chemical bonds with a few equations."""
    cells: Dict[Any, List[Box]] = {}
    for block in split_table_rows(blocks):
        if block.get(ROW_CELLS, 0) >= 2:
            cells.setdefault(tuple(block[TABLE_PLACE]), []).append(_around(block["lines"]))
    return [
        (min(b[0] for b in table), min(b[1] for b in table), max(b[2] for b in table), max(b[3] for b in table))
        for table in cells.values()
        if sum(any(_holds(formula, cell) for formula in formulas) for cell in table) < 0.5 * len(table)
    ]


def split_formulas(blocks: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """The blocks of a page (`get_text("dict")`) without the lines of formulas, and the formulas with their boxes."""
    pieces = [
        line
        for block in blocks
        if block.get("type", 0) == 0
        for line in block.get("lines", [])
        if tuple(line.get("dir") or (1.0, 0.0)) == (1.0, 0.0) and _is_piece(_text(line))
    ]
    if not any(_is_sign(char) for line in pieces for char in _text(line)):
        return list(blocks), []
    # "at" beside "sin(" holds two variables, and so does "at dt".
    words = [ln for block in blocks if block.get("type", 0) == 0 for ln in block.get("lines", []) if _VARIABLES.fullmatch(_text(ln).strip())]
    pieces += [
        line for line in words
        if any(
            _near(_box(line), _box(piece), 0.6 * _size(line), 0.0)
            and re.search(rf"[()\[\]\uf0e6-\uf0fe]|(?:{'|'.join(_FUNCTIONS)})$", _text(piece).strip())
            for piece in pieces
        )
    ]  # fmt: skip
    # The number of an item stands to the left of all signs on its line.
    pieces = [
        line for line in pieces
        if not _LIST_NUMBER.fullmatch(_text(line).strip())
        or any(other["bbox"][0] < line["bbox"][0] and _beside(line, other) for other in pieces if other is not line)
    ]  # fmt: skip
    blocks, pieces = _with_inline_signs(blocks, pieces)
    groups = _groups(pieces)
    found = [group for group in groups if _is_formula(group)]
    if not found:
        return list(blocks), []
    rest = [group for group in groups if not any(group is f for f in found)]
    for group in rest:
        # The left side of an equation may stand farther away, such as "y =".
        if any(_is_sign(char) for line in group for char in _text(line)):
            beside = (f for f in found if any(_near(_box(a), _box(b), 5.0 * _size(a), -3.0) for a in group for b in f))
            home = next(beside, None)
            if home is not None:
                home.extend(group)
                group.clear()
    tables = _tables_of_words(blocks, [_around(group) for group in found])
    found = [group for group in found if not any(_holds(table, _around(group)) for table in tables)]
    for line in [line for group in rest for line in group]:
        # Numerators, exponents and limits stand a little apart, and a page with formulas has loose signs elsewhere.
        box, size = _box(line), _size(line)
        if any(_holds(table, box) for table in tables):
            continue
        home = next((f for f in found if _holds(_grown(_around(f), 0.8 * size), box)), None)
        if home is not None:
            home.append(line)
        elif found and _is_loose_sign(_text(line)):
            found.append([line])
    formulas, taken = [], set()
    for group in found:
        taken.update(map(id, group))
        rows = sorted(group, key=lambda ln: (round(ln["bbox"][1] / 6.0), ln["bbox"][0]))
        formulas.append({
            "kind": "formula",
            "bbox": [round(edge, 2) for edge in _around(group)],
            "text": readable_signs(" ".join(_text(line).strip() for line in rows)),
            "pieces": [[round(edge, 2) for edge in line["bbox"]] for line in rows],
        })  # fmt: skip
    if not formulas:
        return list(blocks), []
    left: List[Dict[str, Any]] = []
    for block in blocks:
        lines = [line for line in block.get("lines", []) if id(line) not in taken]
        if block.get("type", 0) != 0 or len(lines) == len(block.get("lines", [])):
            left.append(block)
        elif any(_text(line).strip() for line in lines):
            left += [_with_lines(block, part) for part in _apart(lines, [f["bbox"] for f in formulas])]
    return left, formulas
