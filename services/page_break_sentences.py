"""
services/page_break_sentences.py
--------------------------------
Keeps a sentence whole that runs over a page break, so that it is translated once, by one request.

Pages are translated side by side. When each page gets its own half of a sentence, the halves do not fit
together: one is cut off, or both pages tell the whole sentence. Here the rest of the sentence moves to the
page where it began.

100% pure-Python: zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import re
from typing import Any, List, Mapping, Sequence, Tuple

_MAX_REST_CHARS = 700
_MIN_LINE_CHARS = 30
_MAX_HEADER_CHARS = 120
# A colon ends a sentence only when a new paragraph follows it.
_SENTENCE_END_RE = re.compile(r"[.!?][\"'”’)\]]*(?=\s|$)|:[\"'”’)\]]*(?=\s*\n\s*\n)")
# "… and Time); 2. Next item": the number belongs to the item after it.
_ITEM_NUMBER_RE = re.compile(r"(?<=[;:,)])\s+\(?\d{1,3}\.$")
_ENDS_SENTENCE_RE = re.compile(r"[.!?:;।॥۔][\"'”’)\]]*$")
# "Dr. ", "H. Glenn", "pp. ": a full stop that does not end the sentence.
_ABBREVIATION_RE = re.compile(r"(?:^|[\s(])(?:[A-Za-z]|Mr|Mrs|Ms|Dr|Prof|St|vs|etc|cf|pp|vol|no|e\.g|i\.e|Jan|Feb|Mar|Apr|Aug|Sept?|Oct|Nov|Dec|ed|eds|ch|fig|ser)\.$", re.IGNORECASE)
_FOLIO_RE = re.compile(r"\d{1,4}")
# "non-" at the end of a line and "Western" on the next one are one word that keeps its hyphen.
_SPLIT_COMPOUND_RE = re.compile(r"(?<=[a-z])-[ \t]*\n[ \t]*(?=[A-Z])")


def split_header(text: str) -> Tuple[str, str]:
    """The page number and running title at the top of a page, and the text below them."""
    lines = text.splitlines(keepends=True)
    filled = [i for i, line in enumerate(lines) if line.strip()][:2]
    top = [lines[i].strip() for i in filled]
    count = 0
    if top and _FOLIO_RE.fullmatch(top[0]):
        count = filled[0] + 1
        # A running title below the page number, when the end of a sentence follows it.
        if len(top) == 2 and top[1][:1].isupper() and len(top[1]) <= _MAX_HEADER_CHARS and not _ENDS_SENTENCE_RE.search(top[1]):
            if re.match(r"[ \t]*\n\s*[a-z]", "".join(lines[filled[1] + 1 :])):
                count = filled[1] + 1
    elif len(top) == 2 and _FOLIO_RE.fullmatch(top[1]) and top[0][:1].isupper() and len(top[0]) <= _MAX_HEADER_CHARS:
        count = filled[1] + 1
    elif top and len(top[0]) <= _MAX_HEADER_CHARS and top[0][:1].isalnum() and not _ENDS_SENTENCE_RE.search(top[0]):
        # "Title 96" or "96 Title", or a title alone that an empty line parts from the end of a sentence.
        below = "".join(lines[filled[0] + 1 :])
        has_folio = re.match(r"\d{1,4}\s+[A-Z]", top[0]) or re.match(r"[A-Z].*\s\d{1,4}$", top[0])
        if has_folio or (top[0][0].isupper() and re.match(r"[ \t]*\n\s*[a-z]", below)):
            count = filled[0] + 1
    while 0 < count < len(lines) and not lines[count].strip():
        count += 1
    return "".join(lines[:count]), "".join(lines[count:])


def _rest_of_sentence(text: str, next_text: str) -> Tuple[str, str]:
    """(what completes the last sentence of `text`, `next_text` without it); the first is empty when nothing moves."""
    ending = re.sub(r"\n\s*\d{1,4}\s*$", "", text.rstrip())
    last_lines = [line.strip() for line in ending.splitlines()[-2:]] or [""]
    # The last line of a page may be short, but then a line of running text stands above it.
    if max(map(len, last_lines)) < _MIN_LINE_CHARS or _ENDS_SENTENCE_RE.search(ending):
        return "", next_text
    header, body = split_header(next_text.lstrip())
    body = body.lstrip()
    # A small letter is the sure sign of a continued sentence. A heading or a list entry starts with a capital.
    if not re.match(r"[a-z]", body):
        return "", next_text
    # Half a word at the end of the page: the word is made whole there, even if the sentence cannot be.
    half = re.match(r"[a-z]+[,;:]?(?=\s)", body) if re.search(r"[a-z]-$", ending) else None
    word, below = (half.group(), body[half.end() :].lstrip()) if half else ("", "")
    whole_word = (word, header + below) if below else ("", next_text)
    for end in _SENTENCE_END_RE.finditer(body[: _MAX_REST_CHARS + 1]):
        rest = body[: end.end()]
        if _ABBREVIATION_RE.search(rest):
            continue
        rest = _ITEM_NUMBER_RE.sub("", rest)
        remaining = body[len(rest) :].lstrip()
        # A page must keep some text. Numbers may move: each page is checked against the text it was sent with.
        if not remaining or re.search(r"\n\s*\n", rest):
            return whole_word
        return rest, header + remaining
    return whole_word


def sources_with_whole_sentences(pages: Sequence[Mapping[str, Any]]) -> List[str]:
    """The `original_text` of each page for translation. The pages themselves are not changed."""
    texts = [_SPLIT_COMPOUND_RE.sub("-", str(p.get("original_text") or "")) for p in pages]
    for i in range(len(texts) - 1):
        if pages[i].get("is_human_locked") or pages[i + 1].get("is_human_locked"):
            continue
        rest, remaining = _rest_of_sentence(texts[i], texts[i + 1])
        if rest:
            # Paragraphs that are already unwrapped are one line each.
            joint = " " if "\n\n" in texts[i] else "\n"
            ending = re.sub(r"\n\s*\d{1,4}\s*$", "", texts[i].rstrip())
            if re.search(r"[a-z]-$", ending):
                ending, joint = ending[:-1], ""
            texts[i] = ending + joint + rest
            texts[i + 1] = remaining
    return texts
