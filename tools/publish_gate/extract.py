"""PDF extraction helpers (PyMuPDF). Pure functions, no network."""

from __future__ import annotations

import os
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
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


def load_spans(pdf_path: str) -> List[Span]:
    out: List[Span] = []
    doc = pymupdf.open(pdf_path)
    try:
        for pn, page in enumerate(doc, 1):
            d = page.get_text("dict")
            for bi, b in enumerate(d.get("blocks", [])):
                for li, ln in enumerate(b.get("lines", [])):
                    for sp in ln.get("spans", []):
                        if sp.get("text", "").strip():
                            out.append(Span(pn, sp["text"], float(sp["size"]), tuple(sp["bbox"]), bi, li, float(sp.get("origin", (0, 0))[1])))
    finally:
        doc.close()
    return out


def page_sizes(pdf_path: str) -> Dict[int, tuple]:
    doc = pymupdf.open(pdf_path)
    try:
        return {i + 1: (p.rect.width, p.rect.height) for i, p in enumerate(doc)}
    finally:
        doc.close()


def page_rules(pdf_path: str) -> Dict[int, List[tuple]]:
    """Thin horizontal drawn rules per page as (x0, y, x1)."""
    # Text drawn as outlines makes millions of paths, and several gates ask for the same file.
    stat = os.stat(pdf_path)
    return _page_rules(str(pdf_path), stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=4)
def _page_rules(pdf_path: str, _mtime_ns: int, _size: int) -> Dict[int, List[tuple]]:
    rules: Dict[int, List[tuple]] = {}
    doc = pymupdf.open(pdf_path)
    try:
        for pn, page in enumerate(doc, 1):
            for dr in page.get_drawings():
                r = dr["rect"]
                if r.width >= 20 and r.height <= 2.5:
                    rules.setdefault(pn, []).append((r.x0, (r.y0 + r.y1) / 2.0, r.x1))
    finally:
        doc.close()
    return rules


def full_text(pdf_path: str) -> str:
    doc = pymupdf.open(pdf_path)
    try:
        return unicodedata.normalize("NFC", "\n".join(p.get_text() for p in doc))
    finally:
        doc.close()


def page_texts(pdf_path: str) -> List[str]:
    doc = pymupdf.open(pdf_path)
    try:
        return [unicodedata.normalize("NFC", p.get_text()) for p in doc]
    finally:
        doc.close()


def body_text(
    pdf_path: str,
    header_frac: float = 0.08,
    footer_frac: float = 0.08,
    exclude_pages: set | None = None,
) -> str:
    """Body-zone text only (running heads/folios and optional TOC pages dropped), blocks joined with a space, NFC."""
    parts: list = []
    skip = set(exclude_pages or set())
    doc = pymupdf.open(pdf_path)
    try:
        for pn, page in enumerate(doc, 1):
            if pn in skip:
                continue
            h = page.rect.height
            for b in page.get_text("blocks"):
                cy = (b[1] + b[3]) / 2.0
                if cy < h * header_frac or cy > h * (1.0 - footer_frac):
                    continue
                t = " ".join(str(b[4]).split())
                if t:
                    parts.append(t)
    finally:
        doc.close()
    return unicodedata.normalize("NFC", " ".join(parts))
