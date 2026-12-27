"""
extractors/formulas.py
----------------------
Finds the formulas of a printed page. An equation editor sets a formula as many loose lines of one or two signs, and
often from the same fonts as the text around it, so neither a font name nor a block of the PDF shows where it is.
A formula is a group of such pieces that stand close together, hold no word and hold mathematical signs.

It has nothing to translate. Sent to a translation model it comes back as code or as other figures, and drawn again
its pieces fall apart. So it is taken out of the text and stays on the page as it was printed.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence, Tuple

Line = Dict[str, Any]
Box = Tuple[float, float, float, float]

# Names of functions are the same in every language.
_FUNCTIONS = {
    "sin", "cos", "tan", "cot", "sec", "csc", "cosec", "sinh", "cosh", "tanh", "coth", "sech", "csch", "arcsin", "arccos",
    "arctan", "log", "exp", "lim", "max", "min", "sup", "inf", "det", "dim", "ker", "arg", "mod", "gcd", "div", "curl", "grad",
}  # fmt: skip
_SHORT_WORDS = {"a", "an", "as", "at", "be", "by", "do", "he", "is", "it", "no", "of", "on", "or", "so", "to", "us", "we"}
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


def _is_piece(text: str) -> bool:
    words = re.findall(r"[^\W\d_]+", _PRIVATE.sub(" ", text))
    if any(len(w) >= 3 and w.lower() not in _FUNCTIONS for w in words) or sum(w in _SHORT_WORDS - {"a"} for w in words):
        return False
    return 0 < len("".join(text.split())) <= _MOST_SIGNS_OF_A_PIECE


def _box(line: Line) -> Box:
    x0, y0, x1, y1 = line["bbox"]
    # The box of a line is higher than its letters.
    slack = 0.15 * (y1 - y0)
    return x0, y0 + slack, x1, y1 - slack


def _size(line: Line) -> float:
    return max((float(span.get("size") or 0.0) for span in line.get("spans", [])), default=0.0)


def _near(a: Box, b: Box, across: float, down: float) -> bool:
    return max(a[0], b[0]) - min(a[2], b[2]) <= across and max(a[1], b[1]) - min(a[3], b[3]) <= down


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
    # In a table a few cells may hold a sign, in a formula many pieces do.
    return signs >= max(1, 0.12 * len(group)) and letters >= 1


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
    groups = _groups(pieces)
    found = [group for group in groups if _is_formula(group)]
    for group in groups:
        # The left side of an equation may stand farther away, such as "y =".
        if not any(group is f for f in found) and any(_is_sign(char) for line in group for char in _text(line)):
            beside = (f for f in found if any(_near(_box(a), _box(b), 5.0 * _size(a), -3.0) for a in group for b in f))
            next(beside, []).extend(group)
    formulas, taken = [], set()
    for group in found:
        taken.update(map(id, group))
        boxes = [_box(line) for line in group]
        rows = sorted(group, key=lambda ln: (round(ln["bbox"][1] / 6.0), ln["bbox"][0]))
        formulas.append({
            "kind": "formula",
            "bbox": [round(edge(b[i] for b in boxes), 2) for i, edge in enumerate((min, min, max, max))],
            "text": readable_signs(" ".join(_text(line).strip() for line in rows)),
        })  # fmt: skip
    if not formulas:
        return list(blocks), []
    left: List[Dict[str, Any]] = []
    for block in blocks:
        lines = [line for line in block.get("lines", []) if id(line) not in taken]
        if block.get("type", 0) != 0 or len(lines) == len(block.get("lines", [])):
            left.append(block)
        elif any(_text(line).strip() for line in lines):
            edges = [line["bbox"] for line in lines if _text(line).strip()]
            box = tuple(edge(b[i] for b in edges) for i, edge in enumerate((min, min, max, max)))
            left.append({**block, "lines": lines, "bbox": box})
    return left, formulas
