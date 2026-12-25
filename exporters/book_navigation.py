"""
exporters/book_navigation.py
----------------------------
Everything that leads a reader through the finished PDF: the bookmarks, the links, the page labels, and the
titles of the contents page, which must be worded like the headings they point to.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import pymupdf

_NUMBERING = re.compile(
    r"^\s*((?:(?:chapter|part|section|book|unit|appendix)\s+)?(?:\d+(?:\.\d+)*|[ivxlc]+(?=[.:)\s]))[.:)]?[\s\u2013\u2014-]*)",
    re.IGNORECASE,
)
_ROW = re.compile(r"^(\s*(?:\d+(?:\.\d+)*[.:)]?\s+)?)(.*?)([\s.\u2026·]*(?:\d{1,4}|[ivxl]{1,7})?\s*)$", re.IGNORECASE | re.DOTALL)
_MAX_HEADING = 160
_SHORT_CODES = {
    "eng": "en", "hin": "hi", "mar": "mr", "nep": "ne", "san": "sa", "ben": "bn", "asm": "as", "pan": "pa", "guj": "gu",
    "ori": "or", "tam": "ta", "tel": "te", "kan": "kn", "mal": "ml", "urd": "ur", "ara": "ar", "fra": "fr", "deu": "de",
    "spa": "es",
}


def language_tag(language: str) -> str:
    """The two-letter code that PDF and EPUB readers expect, for the three-letter codes of the app."""
    base = re.split(r"[_-]", language.strip().lower())[0]
    return _SHORT_CODES.get(base, base)


def _key(text: str) -> str:
    return re.sub(r"[\W_]+", " ", unicodedata.normalize("NFKC", text)).strip().casefold()


def _split_numbering(title: str) -> Tuple[str, str]:
    match = _NUMBERING.match(title)
    if match and any(c.isalpha() for c in title[match.end() :]):
        return match.group(1), title[match.end() :]
    return "", title


def _pairs_of_page(layout: Dict[str, Any], region_map: Dict[str, str]) -> List[Tuple[str, str, float]]:
    """(source, translation, type size) of the short texts of a page from top to bottom."""
    pairs = []
    for region in sorted(layout.get("text_regions", []), key=lambda r: (r["bbox"][1], r["bbox"][0])):
        source = str(region.get("text") or "").strip()
        translation = region_map.get(str(region["region_id"]), "").strip()
        has_words = any(c.isalpha() for c in translation)
        if source and has_words and len(source) <= _MAX_HEADING and not region.get("is_index"):
            pairs.append((source, translation, float(region.get("font_size", 11.0))))
    return pairs


def _translation_on_page(title: str, pairs: Sequence[Tuple[str, str, float]]) -> str:
    """The translation of a title that stands on its page as one text or as a few texts below each other."""
    wanted = _key(title)
    if not wanted:
        return ""
    matches = [(size, translation) for source, translation, size in pairs if _key(source) == wanted]
    if matches:
        return " ".join(max(matches)[1].split())
    for first in range(len(pairs)):
        joined = ""
        for last in range(first, min(first + 4, len(pairs))):
            joined = f"{joined} {_key(pairs[last][0])}".strip()
            if joined == wanted:
                parts = [" ".join(p[1].split()) for p in pairs[first : last + 1]]
                separator = ": " if ":" in title else " "
                return separator.join([parts[0], " ".join(parts[1:])]) if len(parts) > 1 else parts[0]
    return ""


def translated_outline(
    toc: Sequence[Sequence[Any]],
    page_layouts: Sequence[Dict[str, Any]],
    region_map: Dict[str, str],
    *,
    standard_titles: Optional[Dict[str, str]] = None,
    translate: Optional[Callable[[List[str]], List[str]]] = None,
) -> Tuple[List[List[Any]], List[str]]:
    """
    The bookmarks with the wording of the headings on their pages, and the titles that have no translation.
    `translate` is asked only for titles that are printed nowhere, such as "Front cover".
    """
    pairs = {int(layout["page_number"]): _pairs_of_page(layout, region_map) for layout in page_layouts}
    anywhere = [pair for page in sorted(pairs) for pair in pairs[page]]
    outline = [list(entry) for entry in toc]
    open_entries: List[int] = []
    for at, entry in enumerate(outline):
        title, page = str(entry[1]), int(entry[2])
        numbering, words = _split_numbering(title)
        # Some programs let a bookmark point to the end of the page before the heading.
        for candidates in (pairs.get(page, []), pairs.get(page + 1, []), anywhere):
            found = _translation_on_page(title, candidates)
            if not found and numbering:
                found = _translation_on_page(words, candidates)
                if found and any(c.isalpha() for c in numbering):
                    label = _translation_on_page(re.sub(r"[\s.:)\u2013\u2014-]+$", "", numbering), candidates)
                    found = f"{label}: {found}" if label else found
                elif found and re.findall(r"\w+", numbering) != re.findall(r"\w+", _split_numbering(found)[0]):
                    found = f"{numbering.strip()} {found}"
            if found:
                break
        found = found or (standard_titles or {}).get(words.strip().casefold(), "")
        if found:
            entry[1] = found
        elif any(c.isalpha() for c in title):
            open_entries.append(at)
    if open_entries and translate is not None:
        for at, text in zip(open_entries, translate([str(toc[at][1]) for at in open_entries])):
            if str(text).strip():
                outline[at][1] = " ".join(str(text).split())
    left = [str(toc[at][1]) for at in open_entries if outline[at][1] == toc[at][1]]
    return outline, left


def fill_known_titles(
    page_layouts: Sequence[Dict[str, Any]],
    region_map: Dict[str, str],
    is_contents_page: Callable[[Dict[str, Any]], bool],
    index_terms: Sequence[Tuple[str, str]] = (),
) -> None:
    """
    Gives headings without a translation the one that the same words have in the contents, on another page or in
    the index.
    """
    known: Dict[str, Counter] = {}
    for layout in page_layouts:
        contents = is_contents_page(layout)
        for source, translation, _ in _pairs_of_page(layout, region_map):
            pairs = [(source, translation)]
            if contents and len(source.splitlines()) == len(translation.splitlines()):
                pairs = [
                    (_ROW.match(a).group(2), _ROW.match(b).group(2))
                    for a, b in zip(source.splitlines(), translation.splitlines())
                ]
            for title, wording in pairs:
                words, translated = _split_numbering(title)[1], _split_numbering(wording)[1]
                if len(_key(words)) >= 4 and translated.strip() and _key(translated) != _key(words):
                    known.setdefault(_key(words), Counter())[" ".join(translated.split())] += 1
    for term, translation in index_terms:
        if len(_key(term)) >= 4 and _key(term) not in known:
            known[_key(term)] = Counter([translation])
    for layout in page_layouts:
        for region in layout.get("text_regions", []):
            source = str(region.get("text") or "").strip()
            if region_map.get(str(region["region_id"]), "").strip() or len(source) > _MAX_HEADING:
                continue
            numbering, words = _split_numbering(source)
            if _key(words) in known and not region.get("is_index"):
                region_map[str(region["region_id"])] = f"{numbering}{known[_key(words)].most_common(1)[0][0]}"


def match_titles_to_headings(
    page_layouts: Sequence[Dict[str, Any]], region_map: Dict[str, str], is_contents_page: Callable[[Dict[str, Any]], bool]
) -> Dict[int, List[Tuple[str, str]]]:
    """
    Gives each row of a contents page the wording of the chapter heading it names, because the two were
    translated on different pages. Changes `region_map` and returns (old, new) texts by page.
    """
    contents = [layout for layout in page_layouts if is_contents_page(layout)]
    if not contents:
        return {}
    contents_pages = {int(layout["page_number"]) for layout in contents}
    headings: Dict[str, Dict[str, float]] = {}
    for layout in page_layouts:
        sizes = sorted(float(r.get("font_size", 11.0)) for r in layout.get("text_regions", []) if len(str(r.get("text"))) > 160)
        body = sizes[len(sizes) // 2] if sizes else 0.0
        if int(layout["page_number"]) in contents_pages:
            continue
        for source, translation, size in _pairs_of_page(layout, region_map):
            longest = 4 * len(source) + 10
            if size > 1.1 * body and any(c.isalpha() for c in source) and len(translation) <= longest:
                _, words = _split_numbering(source)
                _, translated_words = _split_numbering(translation)
                headings.setdefault(_key(words), {})[" ".join(translated_words.split())] = size

    changed: Dict[int, List[Tuple[str, str]]] = {}
    for layout in contents:
        for region in layout.get("text_regions", []):
            region_id = str(region["region_id"])
            rows, old = str(region.get("text") or "").splitlines(), region_map.get(region_id, "")
            translated_rows = old.splitlines()
            if not old.strip() or len(rows) != len(translated_rows):
                continue
            printed_beside = {
                str(r.get("text")).strip()
                for r in layout["text_regions"]
                if r is not region and min(r["bbox"][3], region["bbox"][3]) - max(r["bbox"][1], region["bbox"][1]) > 4.0
            }
            new_rows = []
            for row, translated in zip(rows, translated_rows):
                lead, words, tail = _ROW.match(row).groups()
                wordings = headings.get(_key(_split_numbering(words)[1]), {})
                old_lead, old_words, old_tail = _ROW.match(translated).groups()
                if not tail.strip() and old_tail.strip(" .\u2026·") in printed_beside:
                    # The saved row ends with the page number, which stays as printed at the end of the line.
                    old_tail = ""
                    translated = f"{old_lead}{old_words}"
                # Chapters with the same title, such as "Notes", may be worded in several ways.
                if len(wordings) == 1 and bool(tail.strip()) == bool(old_tail.strip()) and words == _split_numbering(words)[1]:
                    translated = f"{old_lead}{next(iter(wordings))}{old_tail}"
                new_rows.append(translated)
            new = "\n".join(new_rows)
            if new != old:
                region_map[region_id] = new
                changed.setdefault(int(layout["page_number"]), []).append((old, new))
    return changed


def _moved_bookmark(entry: Sequence[Any], moved: Mapping[int, int]) -> List[Any]:
    entry = list(entry)
    old = int(entry[2])
    entry[2] = moved.get(old, old)
    if len(entry) > 3 and isinstance(entry[3], dict) and int(entry[3].get("page", -1)) == old - 1:
        entry[3] = {**entry[3], "page": entry[2] - 1}
    return entry


def restore_navigation(
    source: pymupdf.Document,
    target: pymupdf.Document,
    outline: Sequence[Sequence[Any]],
    *,
    positions: Optional[Mapping[int, int]] = None,
) -> None:
    """
    Puts bookmarks, links and page labels back. Erasing text removes the links on it, and merging the others.
    `positions` tells on which page of `target` a page of `source` stands (both from 1) when pages were added.
    """
    moved = {old: new for old, new in (positions or {}).items() if old != new}
    if moved:
        outline = [_moved_bookmark(entry, moved) for entry in outline]
    if outline:
        try:
            target.set_toc([list(entry) for entry in outline])
        except Exception:
            target.set_toc([list(entry[:3]) for entry in outline])
    labels = source.get_page_labels()
    if labels and not target.get_page_labels():
        target.set_page_labels(labels)
    for number, page in enumerate(source):
        links = [link for link in page.get_links() if link.get("kind") in (pymupdf.LINK_GOTO, pymupdf.LINK_URI)]
        if not links or number >= len(target):
            continue
        if moved.get(number + 1, 0) > len(target):
            continue
        copy = target[moved.get(number + 1, number + 1) - 1]
        present = [link["from"] for link in copy.get_links()]
        for link in links:
            if link["kind"] == pymupdf.LINK_GOTO and not 0 <= int(link.get("page", -1)) < len(target):
                continue
            if any(abs(box.x0 - link["from"].x0) < 1 and abs(box.y0 - link["from"].y0) < 1 for box in present):
                continue
            if link["kind"] == pymupdf.LINK_GOTO:
                link = {**link, "page": moved.get(int(link["page"]) + 1, int(link["page"]) + 1) - 1}
            keys = ("kind", "from", "page", "to", "uri")
            copy.insert_link({key: link[key] for key in keys if link.get(key) is not None})
