"""PDF extraction helpers (PyMuPDF). Pure functions, no network."""

from __future__ import annotations

import os
import pickle
import re
import subprocess
import sys
import tempfile
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import pymupdf


@dataclass
class Span:
    page: int
    text: str
    size: float
    bbox: tuple
    block: int
    line: int
    origin_y: float = 0.0


# A page of outlined lettering holds hundreds of drawn shapes and takes a second to read, and every gate needs the
# same pages. So each file is read once, long files in several processes.
_PARALLEL_FROM_PAGES = 40
_MOST_PROCESSES = 3


@dataclass(frozen=True)
class PageData:
    width: float
    height: float
    text: str
    blocks: list
    dict: dict
    rules: list  # thin horizontal drawn rules as (x0, y, x1)


def _read_range(pdf_path: str, first: int, last: int) -> List[tuple]:
    out: List[tuple] = []
    doc = pymupdf.open(pdf_path)
    try:
        for number in range(first, last):
            page = doc[number]
            textpage = page.get_textpage(flags=pymupdf.TEXTFLAGS_TEXT)
            rules = []
            for drawing in page.get_cdrawings():
                x0, y0, x1, y1 = drawing["rect"]
                if x1 - x0 >= 20 and y1 - y0 <= 2.5:
                    rules.append((x0, (y0 + y1) / 2.0, x1))
            out.append((
                page.rect.width,
                page.rect.height,
                page.get_text("text", textpage=textpage),
                page.get_text("blocks", textpage=textpage),
                page.get_text("dict", textpage=textpage),
                rules,
            ))  # fmt: skip
    finally:
        doc.close()
    return out


def _read_in_processes(pdf_path: str, pages: int, processes: int) -> List[tuple]:
    """Separate interpreters rather than multiprocessing, which would run the main module of the web app again."""
    step = -(-pages // processes)
    root = str(Path(__file__).resolve().parents[2])
    with tempfile.TemporaryDirectory() as folder:
        running = []
        for i, first in enumerate(range(0, pages, step)):
            out = os.path.join(folder, f"{i}.pages")
            command = [sys.executable, "-m", "tools.publish_gate.extract", os.path.abspath(pdf_path)]
            command += [str(first), str(min(pages, first + step)), out]
            running.append((subprocess.Popen(command, cwd=root), out))
        try:
            if any(process.wait(timeout=1800) for process, _ in running):
                raise RuntimeError("a page reader failed")
        finally:
            for process, _ in running:
                if process.poll() is None:
                    process.kill()
        result: List[tuple] = []
        for _, out in running:
            with open(out, "rb") as handle:
                result.extend(pickle.load(handle))  # written just above by this program
    return result


def read_pages(pdf_path: str) -> List[PageData]:
    """Text, layout and drawn rules of every page, read once for each version of a file."""
    stat = os.stat(pdf_path)
    return _cached_pages(str(pdf_path), stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=4)
def _cached_pages(pdf_path: str, _mtime_ns: int, _size: int) -> List[PageData]:
    doc = pymupdf.open(pdf_path)
    pages = len(doc)
    doc.close()
    processes = min(_MOST_PROCESSES, (os.cpu_count() or 1) - 1)
    if pages >= _PARALLEL_FROM_PAGES and processes > 1:
        try:
            return [PageData(*row) for row in _read_in_processes(pdf_path, pages, processes)]
        except (OSError, RuntimeError, subprocess.SubprocessError, pickle.UnpicklingError, EOFError) as exc:
            print(f"publish gate: reading pages one by one after: {exc}", file=sys.stderr)
    return [PageData(*row) for row in _read_range(pdf_path, 0, pages)]


def load_spans(pdf_path: str) -> List[Span]:
    out: List[Span] = []
    for pn, page in enumerate(read_pages(pdf_path), 1):
        for bi, b in enumerate(page.dict.get("blocks", [])):
            for li, ln in enumerate(b.get("lines", [])):
                for sp in ln.get("spans", []):
                    if sp.get("text", "").strip():
                        out.append(Span(pn, sp["text"], float(sp["size"]), tuple(sp["bbox"]), bi, li, float(sp.get("origin", (0, 0))[1])))
    return out


def page_sizes(pdf_path: str) -> Dict[int, tuple]:
    return {i + 1: (p.width, p.height) for i, p in enumerate(read_pages(pdf_path))}


def page_rules(pdf_path: str) -> Dict[int, List[tuple]]:
    """Thin horizontal drawn rules per page as (x0, y, x1)."""
    return {pn: p.rules for pn, p in enumerate(read_pages(pdf_path), 1) if p.rules}


def full_text(pdf_path: str) -> str:
    return unicodedata.normalize("NFC", "\n".join(p.text for p in read_pages(pdf_path)))


def page_texts(pdf_path: str) -> List[str]:
    return [unicodedata.normalize("NFC", p.text) for p in read_pages(pdf_path)]


# A running foot or folio is short, and is either a bare number or printed again on other pages. Anything else in the
# bottom band is text of the book that ran long, and must be read.
_FURNITURE_MOST_WORDS = 12
_FURNITURE_PAGES = 3
_ROMAN_FOLIO = re.compile(r"[ivxlc]+", re.I)


def _furniture_key(text: str) -> str:
    """The text without its numbers, so that a running foot reads the same on every page."""
    return " ".join("".join(c for c in text if not c.isdigit()).split()).casefold()


def body_blocks(
    pdf_path: str,
    header_frac: float = 0.08,
    footer_frac: float = 0.08,
    exclude_pages: set | None = None,
) -> List[str]:
    """Text of each block that belongs to the book: the top band is dropped, and from the bottom band only folios and
    running feet."""
    skip = set(exclude_pages or set())
    kept: List[tuple] = []  # (text, in the bottom band)
    pages_with: Dict[str, set] = {}
    for pn, page in enumerate(read_pages(pdf_path), 1):
        h = page.height
        for b in page.blocks:
            cy = (b[1] + b[3]) / 2.0
            text = " ".join(str(b[4]).split())
            if not text or cy < h * header_frac:
                continue
            low = cy > h * (1.0 - footer_frac)
            if low:
                pages_with.setdefault(_furniture_key(text), set()).add(pn)
            if pn not in skip:
                kept.append((text, low))

    def furniture(text: str) -> bool:
        if len(text.split()) > _FURNITURE_MOST_WORDS:
            return False
        if not any(c.isalpha() for c in text) or _ROMAN_FOLIO.fullmatch(_furniture_key(text)):
            return True
        return len(pages_with[_furniture_key(text)]) >= _FURNITURE_PAGES

    return [text for text, low in kept if not (low and furniture(text))]


def body_text(
    pdf_path: str,
    header_frac: float = 0.08,
    footer_frac: float = 0.08,
    exclude_pages: set | None = None,
) -> str:
    """The book's own text (see body_blocks; optional TOC pages dropped), blocks joined with a space, NFC."""
    return unicodedata.normalize("NFC", " ".join(body_blocks(pdf_path, header_frac, footer_frac, exclude_pages)))


if __name__ == "__main__":
    _path, _first, _last, _out = sys.argv[1:]
    with open(_out, "wb") as _handle:
        pickle.dump(_read_range(_path, int(_first), int(_last)), _handle)
