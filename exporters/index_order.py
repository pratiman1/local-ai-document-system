"""
exporters/index_order.py
------------------------
Puts a translated back-of-book index into the alphabetical order of the target language and sets it again in
the columns of the printed index. The page numbers stay valid, because the exact copy keeps every page.
"""

from __future__ import annotations

import html as html_lib
import re
import unicodedata
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pymupdf

from exporters.layout_math import NASTALIQ_LINE_HEIGHT, _htmlbox_font, is_rtl_language
from extractors.index_pages import IndexEntry, IndexPage, heading_of, in_order, number_run, read_index_page, sort_words

# Letters in dictionary order, from the Unicode CLDR collation of each language.
_ALPHABETS = {
    "devanagari": "ॐऄअआइईउऊऋॠऌॡऍऎएऐऑऒओऔकखगघङचछजझञटठडढणतथदधनऩपफबभमयरऱलळऴवशषसहऽ",
    "bengali": "অআইঈউঊঋৠঌৡএঐওঔকখগঘঙচছজঝঞটঠডঢণতৎথদধনপফবভমযরৰলৱশষসহঽ",
    "gurmukhi": "ੴੳਉਊਓਅਆਐਔੲਇਈਏਸਹਕਖਗਘਙਚਛਜਝਞਟਠਡਢਣਤਥਦਧਨਪਫਬਭਮਯਰਲਵੜ",
    "gujarati": "ૐઅઆઇઈઉઊઋૠઌૡઍએઐઑઓઔકખગઘઙચછજઝઞટઠડઢણતથદધનપફબભમયરલવશષસહળઽ",
    "oriya": "ଅଆଇଈଉଊଋୠଌୡଏଐଓଔକଖଗଘଙଚଛଜଝଞଟଠଡଢଣତଥଦଧନପଫବଭମଯୟରଲଳଵୱଶଷସହଽ",
    "tamil": "அஆஇஈஉஊஎஏஐஒஓஔஃகஙசஞடணதநபமயரலவழளறனஜஶஷஸஹ",
    "telugu": "అఆఇఈఉఊఋౠఌౡఎఏఐఒఓఔకఖగఘఙచఛజఝఞటఠడఢణతథదధనపఫబభమయరఱలవశషసహళఴఽ",
    "kannada": "ಅಆಇಈಉಊಋೠಌೡಎಏಐಒಓಔಕಖಗಘಙಚಛಜಝಞಟಠಡಢಣತಥದಧನಪಫಬಭಮಯರಱಲವಶಷಸಹಳೞಽ",
    "malayalam": "അആഇഈഉഊഋൠഌൡഎഏഐഒഓഔകഖഗഘങചഛജഝഞടഠഡഢണതഥദധനപഫബഭമയരലവശഷസഹളഴറഽ",
    "arabic": "ءاأآبپتٹثجچحخدڈذرڑزژسشصضطظعغفقکگلمنںوہۃهھیےئ",
}
_MARATHI = _ALPHABETS["devanagari"].replace("लळऴवशषसह", "लवशषसहळऴ")
_RANKS = {letter: rank for letters in _ALPHABETS.values() for rank, letter in enumerate(letters)}
_MARATHI_RANKS = {letter: rank for rank, letter in enumerate(_MARATHI)}
_CHILLU = str.maketrans({"ം": "മ്", "ൺ": "ണ്", "ൻ": "ന്", "ർ": "ര്", "ൽ": "ല്", "ൾ": "ള്", "ൿ": "ക്"})
_ARABIC_FORMS = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ۂ": "ہ", "ة": "ۃ"})
_INDIC_BLOCKS = range(0x0900, 0x0D80, 0x80)
_SPACE, _NASAL, _DIGIT, _LETTER, _SIGN, _VIRAMA, _FOREIGN = range(7)

SMALLEST_INDEX_TYPE = 5.0
_LEVEL_INDENT, _TURNOVER = 1.0, 2.0


def _line_height(target_lang: str) -> float:
    """An index is set closer than running text."""
    return NASTALIQ_LINE_HEIGHT if _htmlbox_font(target_lang)[2] else 1.18


def _letters(text: str) -> str:
    """The text without the dots, marks and invisible characters that do not change the place in a dictionary."""
    text = unicodedata.normalize("NFD", text.translate(_CHILLU).translate(_ARABIC_FORMS)).casefold()
    dropped = {"\u093c", "\u09bc", "\u0a3c", "\u0abc", "\u0b3c", "\u0cbc", "\u200c", "\u200d", "\u0a71"}
    return unicodedata.normalize("NFC", "".join(c for c in text if c not in dropped))


def collation_key(text: str, target_lang: str) -> Tuple[Any, ...]:
    """Sorts text like a dictionary of the target language."""
    ranks = _MARATHI_RANKS if target_lang.lower()[:3] in ("mar", "mr") else {}
    letters = _letters(text)
    key: List[Tuple[int, int]] = []
    for at, char in enumerate(letters):
        code = ord(char)
        indic = 0x0900 <= code < 0x0D80
        place = code % 0x80
        if char in ranks or char in _RANKS:
            if indic and code >> 7 == 0x0B80 >> 7 and letters[at + 1 : at + 2] == "\u0bcd":
                key.append((_LETTER, 2 * ranks.get(char, _RANKS[char])))  # a Tamil letter with pulli comes first
            else:
                key.append((_LETTER, 2 * ranks.get(char, _RANKS.get(char, 0)) + 1))
        elif indic and (place in (0x01, 0x02, 0x03) or char == "\u0a70"):
            key.append((_NASAL, 2 if char == "\u0a70" else place))
        elif indic and place == 0x4D:
            if code != 0x0BCD:
                key.append((_SIGN if code == 0x0A4D else _VIRAMA, 0))
        elif char.isdigit():
            key.append((_DIGIT, unicodedata.digit(char, 0)))
        elif unicodedata.category(char).startswith("M"):
            if indic:
                key.append((_SIGN, code))
        elif char.isalpha():
            key.append((_FOREIGN, code))
        elif key and key[-1][0] != _SPACE and (char.isspace() or char in "-\u2013\u2014/"):
            key.append((_SPACE, 0))
    return tuple(key), text


def first_letter(text: str) -> str:
    """The letter an entry stands under, without vowel signs."""
    return next((c.upper() for c in _letters(text) if c.isalpha() and not unicodedata.category(c).startswith("M")), "")


def _separate_lines(page_text: str) -> List[str]:
    """One line for each entry, also where a translation runs several entries together."""
    lines: List[str] = []
    for line in page_text.splitlines():
        parts = re.split(r"(?<=\d)[.;]?\s+(?=[^\W\d_])", line.strip())
        lines.extend(part.strip() for part in parts if part.strip())
    return lines


def _rejoin_wrapped(page_text: str) -> str:
    """A translation that kept the printed line breaks: page numbers that run on join the line of their entry."""
    lines: List[str] = []
    for line in filter(None, (" ".join(ln.split()) for ln in page_text.splitlines())):
        if lines and line[0].isdigit() and lines[-1].endswith((",", "\u060c")):
            lines[-1] = f"{lines[-1]} {line}"
        else:
            lines.append(line)
    return "\n".join(lines)


def _first_pages(line: str) -> Tuple[int, ...]:
    """The first five page numbers of an entry, or none when it has fewer."""
    numbers = re.findall(r"\d+", line)
    return tuple(map(int, numbers[:5])) if len(numbers) >= 5 else ()


def match_translations(entries: Sequence[IndexEntry], page_text: str) -> Tuple[List[str], str]:
    """
    The translation of each entry, found by its page numbers, and the text of the page that belongs to none.
    "" stands for an entry without a translation.
    """

    def pair(lines: List[str]) -> Tuple[List[str], List[str]]:
        found, left = [""] * len(entries), []
        matcher = SequenceMatcher(None, [number_run(e.text) for e in entries], [number_run(ln) for ln in lines], False)
        for _, a0, a1, b0, b1 in matcher.get_opcodes():
            if a1 - a0 == b1 - b0:
                found[a0:a1] = lines[b0:b1]
            else:
                left.extend(lines[b0:b1])
        return found, left

    whole = [" ".join(ln.split()) for ln in page_text.splitlines() if ln.strip()]
    found, left = pair(whole)
    for split in (_separate_lines(page_text), _separate_lines(_rejoin_wrapped(page_text))):
        if all(found):
            break
        other, other_left = pair(split)
        if sum(map(bool, other)) > sum(map(bool, found)):
            found, left = other, other_left
    for i, entry in enumerate(entries):
        if found[i]:
            continue
        if not any(c.isalpha() for c in entry.text):
            found[i] = entry.text  # page numbers only: they read the same in every language
            continue
        # A long entry that was divided in print but not in the translation: the same first pages name it.
        start = _first_pages(entry.text)
        same = [ln for ln in _separate_lines(_rejoin_wrapped(page_text)) if start and _first_pages(ln) == start]
        if len(same) == 1:
            found[i] = same[0]
            if same[0] in left:
                left.remove(same[0])
    for i, entry in enumerate(entries):
        start = _first_pages(entry.text)
        # Numbers that run over a page break are read together with the running header above them.
        if not found[i] and start and any(_first_pages(ln) == start and ln[0].isdigit() for ln in page_text.splitlines() if ln):
            found[i] = entry.text[len(entry.heading) :].strip(" ,")
    for i, (entry, text) in enumerate(zip(entries, found)):
        # The numbers of the source are right, whatever the translation did to them.
        if text and number_run(text) != number_run(entry.text):
            tail = entry.text[len(entry.heading) :]
            found[i] = heading_of(text) + tail if not any(c.isalpha() for c in tail) else ""
    return found, "\n".join(left)


@dataclass
class _Node:
    text: str
    heading: str
    source: str
    children: List["_Node"] = field(default_factory=list)


def _tree(entries: Sequence[IndexEntry], texts: Sequence[str]) -> List[_Node]:
    roots: List[_Node] = []
    path: List[_Node] = []
    by_heading: Dict[str, _Node] = {}
    for entry, text in zip(entries, texts):
        if entry.is_letter:
            continue
        if entry.is_continuation and entry.heading.casefold() in by_heading:
            path = [by_heading[entry.heading.casefold()]]
            continue
        node = _Node(text, heading_of(text), entry.heading)
        level = min(entry.level, len(path))
        path = path[:level]
        (path[-1].children if path else roots).append(node)
        path.append(node)
        if level == 0:
            by_heading[entry.heading.casefold()] = node
    return roots


def _sorted_nodes(nodes: List[_Node], target_lang: str, *, always: bool = False) -> List[_Node]:
    for node in nodes:
        node.children = _sorted_nodes(node.children, target_lang)
    # Sub-entries may stand in the order of time or of pages, which must stay.
    if always or in_order([n.source for n in nodes], share=1.0):
        return sorted(nodes, key=lambda n: collation_key(n.heading, target_lang))
    return nodes


@dataclass
class _Line:
    text: str
    level: int
    gap: bool = False
    letter: bool = False


def _lay_out(nodes: Sequence[_Node], *, letters: bool, spaced: bool) -> List[_Line]:
    out: List[_Line] = []

    def add(node: _Node, level: int) -> None:
        out.append(_Line(node.text, level))
        for child in node.children:
            add(child, level + 1)

    group = None
    for node in nodes:
        letter = first_letter(node.heading)
        if letter != group:
            starts_group = group is not None and (letters or spaced)
            if letters:
                out.append(_Line(letter, 0, starts_group, True))
                starts_group = False
            at = len(out)
            add(node, 0)
            out[at].gap = starts_group
            group = letter
        else:
            add(node, 0)
    return out


def paragraph_style(line: _Line, target_lang: str) -> Dict[str, float]:
    indent = line.level * _LEVEL_INDENT
    return {
        "left_indent_em": 0.0 if line.letter else indent + _TURNOVER,
        "first_line_indent_em": 0.0 if line.letter else -_TURNOVER,
        "gap_em": _line_height(target_lang) if line.gap else 0.0,
    }


def _height(line: _Line, width: float, size: float, target_lang: str) -> float:
    faces, family, archive = _htmlbox_font(target_lang)
    style = paragraph_style(line, target_lang)
    side = "right" if is_rtl_language(target_lang) else "left"
    css = f"{faces}body{{margin:0;}}p{{font-family:{family};font-size:{size}pt;line-height:{_line_height(target_lang)};margin:0;padding:0;}}"
    body = (
        f'<p style="margin-{side}:{style["left_indent_em"] * size}pt;'
        f'text-indent:{style["first_line_indent_em"] * size}pt">{html_lib.escape(line.text)}</p>'
    )
    _, filled = pymupdf.Story(html=body, user_css=css, archive=archive).place(pymupdf.Rect(0, 0, width, 5000))
    return filled[3] - filled[1]


def _fill(
    lines: Sequence[_Line], columns: Sequence[Tuple[int, List[float]]], size: float, target_lang: str
) -> Optional[List[List[_Line]]]:
    """Deals the lines to the columns in order, or gives None when they do not fit in this type size."""
    heights = [_height(line, columns[0][1][2] - columns[0][1][0], size, target_lang) for line in lines]
    filled: List[List[_Line]] = []
    at = 0
    for _, (_, top, _, bottom) in columns:
        room = bottom - top
        taken: List[_Line] = []
        while at < len(lines):
            line = lines[at] if taken else replace(lines[at], gap=False)
            need = heights[at] + (_line_height(target_lang) * size if line.gap else 0.0)
            # A letter or a heading without pages of its own does not stay alone at the foot of a column.
            follower = heights[at + 1] if at + 1 < len(lines) and (line.letter or not number_run(line.text)) else 0.0
            if need + follower > room and taken or need > room:
                break
            taken.append(line)
            room -= need
            at += 1
        filled.append(taken)
    return filled if at == len(lines) else None


def _balanced(
    lines: Sequence[_Line], grid: Sequence[Tuple[int, List[float]]], filled: List[List[_Line]], size: float, lang: str
) -> List[List[_Line]]:
    """Ends the columns of the last page at one height, instead of one full and one nearly empty column."""
    last_page = grid[max(i for i, column in enumerate(filled) if column)][0]
    of_page = [i for i, (number, _) in enumerate(grid) if number == last_page]
    rest = lines[sum(len(column) for column in filled[: of_page[0]]) :]
    columns = [grid[i] for i in of_page]
    low, high = size, max(box[3] - box[1] for _, box in columns)
    best = None
    while high - low > size / 2:
        middle = (low + high) / 2
        shorter = [(n, [x0, y0, x1, min(y1, y0 + middle)]) for n, (x0, y0, x1, y1) in columns]
        attempt = _fill(rest, shorter, size, lang)
        if attempt is None:
            low = middle
        else:
            best, high = attempt, middle
    if best is not None:
        filled = [*filled[: of_page[0]], *best, *filled[of_page[-1] + 1 :]]
    return filled


def _grid(
    pages: Dict[int, IndexPage], others: Dict[int, List[Sequence[float]]], *, rtl: bool = False
) -> List[Tuple[int, List[float]]]:
    """The columns of all index pages, all of one width, with those that the end of the index left empty."""
    fullest = max(pages.values(), key=lambda p: len(p.columns))
    offsets = [c[0] - fullest.columns[0][0] for c in fullest.columns]
    width = min(c[2] - c[0] for c in fullest.columns)
    foot = max(c[3] for p in pages.values() for c in p.columns)
    grid: List[Tuple[int, List[float]]] = []
    for number, page in sorted(pages.items()):
        left, top = page.columns[0][0], min(c[1] for c in page.columns)
        for i, offset in reversed(list(enumerate(offsets))) if rtl else enumerate(offsets):
            x0, x1 = left + offset, left + offset + width
            y0 = page.columns[i][1] if i < len(page.columns) else top
            below = [b[1] for b in others.get(number, []) if b[0] < x1 and b[2] > x0 and b[3] > y0 + page.font_size]
            y1 = min([foot, *(y - 4.0 for y in below)])
            if y1 - y0 > 3 * page.font_size:
                grid.append((number, [x0, y0, x1, y1]))
    return grid


def _runs(pages: Dict[int, IndexPage]) -> List[Dict[int, IndexPage]]:
    """Indexes that follow each other, such as one of names and one of subjects, are sorted each by itself."""
    runs: List[Dict[int, IndexPage]] = []
    last_heading = ""
    for number, page in sorted(pages.items()):
        main = [sort_words(e.heading) for e in page.entries if e.level == 0 and not e.is_letter]
        joins = bool(runs) and number - 1 in runs[-1] and (not main or main[0][:1] >= last_heading[:1])
        if joins:
            runs[-1][number] = page
        else:
            runs.append({number: page})
        last_heading = main[-1] if main else last_heading
    return runs


def find_index_pages(doc: pymupdf.Document) -> Dict[int, IndexPage]:
    found: Dict[int, IndexPage] = {}
    # An index stands at the end of a book, or of a volume bound into it, so every page is looked at.
    for number, page in enumerate(doc, start=1):
        index = read_index_page(page.get_text("dict"), follows_index=number - 1 in found)
        if index:
            found[number] = index
    return found


@dataclass
class SortedIndex:
    # The regions to draw on each index page, in place of those that held index text.
    regions: Dict[int, List[Dict[str, Any]]] = field(default_factory=dict)
    texts: Dict[str, str] = field(default_factory=dict)
    # The text of each index page that is not part of the index, such as its title.
    other_text: Dict[int, str] = field(default_factory=dict)
    # Pages whose index could not be sorted. They are drawn as before.
    unsorted_pages: List[int] = field(default_factory=list)


def sort_index(
    doc: pymupdf.Document,
    text_by_page: Dict[int, str],
    page_layouts: Sequence[Dict[str, Any]],
    target_lang: str,
    *,
    translate: Optional[Callable[[List[str]], List[str]]] = None,
) -> SortedIndex:
    """`translate` is asked for the entries that the saved text of a page does not hold."""
    result = SortedIndex()
    layouts = {int(layout["page_number"]): layout for layout in page_layouts}
    for run in _runs(find_index_pages(doc)):
        entries: List[IndexEntry] = []
        texts: List[str] = []
        other_text: Dict[int, str] = {}
        for number, page in run.items():
            found, other_text[number] = match_translations(page.entries, text_by_page.get(number, ""))
            entries += page.entries
            texts += found
        missing = [i for i, (e, t) in enumerate(zip(entries, texts)) if not t and not (e.is_letter or e.is_continuation)]
        if missing and translate is not None:
            for i, text in zip(missing, translate([entries[i].text for i in missing])):
                if number_run(text) != number_run(entries[i].text):
                    text = heading_of(text) + entries[i].text[len(entries[i].heading) :]
                texts[i] = text.strip()
            missing = [i for i in missing if not texts[i] or texts[i] == entries[i].text]
        if missing:
            result.unsorted_pages += sorted(run)
            continue

        others, kept = {}, {}
        for number, page in run.items():
            boxes = page.columns
            kept[number] = [
                r
                for r in layouts.get(number, {}).get("text_regions", [])
                if not any(_mostly_inside(r["bbox"], box) for box in boxes)
            ]
            others[number] = [r["bbox"] for r in kept[number]]
        grid = _grid(run, others, rtl=is_rtl_language(target_lang))
        first = next(iter(run.values()))
        nodes = _sorted_nodes(_tree(entries, texts), target_lang, always=True)
        lines = _lay_out(
            nodes, letters=sum(e.is_letter for e in entries) >= 2, spaced=any(p.spaced for p in run.values())
        )
        size, filled = first.font_size, None
        while filled is None and size >= SMALLEST_INDEX_TYPE:
            filled = _fill(lines, grid, size, target_lang)
            if filled is None:
                size = round(size - 0.25, 2)
        if filled is None:
            result.unsorted_pages += sorted(run)
            continue

        filled = _balanced(lines, grid, filled, size, target_lang)

        color = [((first.color >> shift) & 255) / 255.0 for shift in (16, 8, 0)]
        for number in run:
            result.regions[number] = kept[number]
            result.other_text[number] = other_text[number]
        for at, ((number, box), column) in enumerate(zip(grid, filled)):
            region_id = f"p{number}_index{at}"
            text = "\n".join(line.text for line in column)
            result.texts[region_id] = text
            result.regions[number].append(
                {
                    "region_id": region_id,
                    "page_number": number,
                    "bbox": box,
                    "text": text,
                    "paragraphs": [
                        {**style, "space_before_pt": style["gap_em"] * size}
                        for style in (paragraph_style(ln, target_lang) for ln in column)
                    ],
                    "font_size": size,
                    "bold": False,
                    "color_rgb": color,
                    "alignment": "right" if is_rtl_language(target_lang) else "left",
                    "line_height": _line_height(target_lang),
                    "is_index": True,
                }
            )
    return result


def _mostly_inside(box: Sequence[float], outer: Sequence[float]) -> bool:
    x0, y0, x1, y1 = box[:4]
    width = min(x1, outer[2]) - max(x0, outer[0])
    height = min(y1, outer[3]) - max(y0, outer[1])
    return width > 0 and height > 0 and width * height > 0.5 * max(1.0, (x1 - x0) * (y1 - y0))
