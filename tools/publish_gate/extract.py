"""PDF extraction helpers (PyMuPDF). Pure functions, no network."""

from __future__ import annotations

import os
import pickle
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


def body_text(
    pdf_path: str,
    header_frac: float = 0.08,
    footer_frac: float = 0.08,
    exclude_pages: set | None = None,
) -> str:
    """Body-zone text only (running heads/folios and optional TOC pages dropped), blocks joined with a space, NFC."""
    parts: list = []
    skip = set(exclude_pages or set())
    for pn, page in enumerate(read_pages(pdf_path), 1):
        if pn in skip:
            continue
        h = page.height
        for b in page.blocks:
            cy = (b[1] + b[3]) / 2.0
            if cy < h * header_frac or cy > h * (1.0 - footer_frac):
                continue
            t = " ".join(str(b[4]).split())
            if t:
                parts.append(t)
    return unicodedata.normalize("NFC", " ".join(parts))


if __name__ == "__main__":
    _path, _first, _last, _out = sys.argv[1:]
    with open(_out, "wb") as _handle:
        pickle.dump(_read_range(_path, int(_first), int(_last)), _handle)
