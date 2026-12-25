#!/usr/bin/env python3
"""
scripts/ocr_accuracy.py
-----------------------
Measures how accurately scanned pages are read, without typing any reference text: each page of a
digital PDF is turned into an image, read by the server's OCR, and compared with the PDF's own text.

It also shows whether the confidence limit of the defect map fits: which badly read pages it misses,
and which well read pages it flags.

    ./venv/bin/python scripts/ocr_accuracy.py book.pdf --pages 20 --csv accuracy.csv

A page image made this way is cleaner than a real scan, so `--damage` also blurs, tilts, speckles and
shrinks it. The PDF's text layer must be correct; in many PDFs with Indian scripts it is not.
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import sys
import tempfile
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pymupdf
from PIL import Image, ImageFilter

from config.settings import OCR_DEFAULT_DPI
from ocr.language_mapping import map_app_lang_to_tesseract
from ocr.ocr_pipeline import preprocess_image, render_page_to_image
from ocr.tesseract_engine import TesseractEngine
from services.book_quality_state import MAX_UNREAD_SHARE, MIN_OCR_CONFIDENCE

# A page with more wrong characters than this needs a person; at or below the other it can be trusted.
BAD_CER = 0.05
GOOD_CER = 0.02
MIN_PAGE_CHARS = 200
FIELDS = ("page_number", "damage", "cer", "wer", "confidence", "unread", "flagged")


def _speckle(image: Image.Image) -> Image.Image:
    random_bytes = random.Random(0).randbytes(image.width * image.height)
    noise = Image.frombytes("L", image.size, random_bytes)
    specks = noise.point(lambda value: 255 if value < 6 else 0)
    return Image.composite(Image.new("L", image.size, 0), image.convert("L"), specks)


def _shrink(image: Image.Image, factor: float) -> Image.Image:
    small = image.resize((int(image.width * factor), int(image.height * factor)), Image.BILINEAR)
    return small.resize(image.size, Image.BILINEAR)


DAMAGE: Dict[str, Callable[[Image.Image], Image.Image]] = {
    "none": lambda image: image,
    "tilt": lambda image: image.convert("L").rotate(1.5, resample=Image.BICUBIC, fillcolor=255),
    "blur": lambda image: image.filter(ImageFilter.GaussianBlur(2.5)),
    "heavy_blur": lambda image: image.filter(ImageFilter.GaussianBlur(4.5)),
    "speckle": _speckle,
    "low_resolution": lambda image: _shrink(image, 0.3),
}


def normalize(text: str) -> str:
    """Line ends, spacing and Unicode forms are not reading errors."""
    text = unicodedata.normalize("NFC", text).replace("\u00ad", "")
    text = re.sub(r"(?<=[^\W\d_])-\s*\n\s*(?=[a-z])", "", text)
    return " ".join(text.split())


def edit_distance(expected: Sequence[Any], found: Sequence[Any]) -> int:
    previous = list(range(len(found) + 1))
    for i, wanted in enumerate(expected, start=1):
        current = [i]
        for j, got in enumerate(found, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (wanted != got)))
        previous = current
    return previous[-1]


def error_rates(expected: str, found: str) -> Tuple[float, float]:
    """(character error rate, word error rate) of `found` against `expected`."""
    expected, found = normalize(expected), normalize(found)
    words = expected.split()
    return (
        edit_distance(expected, found) / max(1, len(expected)),
        edit_distance(words, found.split()) / max(1, len(words)),
    )


def measure(pdf_path: Path, language: str, damage: Sequence[str], max_pages: int, dpi: int) -> List[Dict[str, Any]]:
    engine = TesseractEngine()
    rows: List[Dict[str, Any]] = []
    measured = 0
    with pymupdf.open(str(pdf_path)) as document, tempfile.TemporaryDirectory() as temp_dir:
        for number, page in enumerate(document, start=1):
            truth = page.get_text()
            if len(normalize(truth)) < MIN_PAGE_CHARS:
                continue
            image = render_page_to_image(page, dpi=dpi)
            for name in damage:
                # A temporary folder makes the engine take the same path as on the server.
                stats: Dict[str, float] = {}
                text, confidence = engine.recognize_with_confidence(
                    preprocess_image(DAMAGE[name](image)),
                    map_app_lang_to_tesseract(language),
                    temp_dir=Path(temp_dir),
                    stats=stats,
                )
                unread = stats.get("unread_share", 0.0)
                cer, wer = error_rates(truth, text)
                rows.append({
                    "page_number": number, "damage": name, "cer": round(cer, 4), "wer": round(wer, 4),
                    "confidence": confidence, "unread": unread,
                    "flagged": confidence < MIN_OCR_CONFIDENCE or unread > MAX_UNREAD_SHARE or not text.strip(),
                })
            measured += 1
            if measured >= max_pages:
                break
    return rows


def summarize(rows: Sequence[Dict[str, Any]]) -> str:
    lines = [f"{'damage':<16}{'pages':>6}{'CER %':>8}{'WER %':>8}{'confidence':>12}{'flagged':>9}"]
    for name in dict.fromkeys(row["damage"] for row in rows):
        group = [row for row in rows if row["damage"] == name]
        mean = {key: sum(row[key] for row in group) / len(group) for key in ("cer", "wer", "confidence")}
        lines.append(
            f"{name:<16}{len(group):>6}{100 * mean['cer']:>8.1f}{100 * mean['wer']:>8.1f}"
            f"{mean['confidence']:>12.0f}{sum(row['flagged'] for row in group):>9}"
        )
    bad = [row for row in rows if row["cer"] > BAD_CER]
    good = [row for row in rows if row["cer"] <= GOOD_CER]
    lines.append(
        f"Defect map limits (confidence {MIN_OCR_CONFIDENCE:.0f}, unread {MAX_UNREAD_SHARE:.0%}): miss {sum(not r['flagged'] for r in bad)} of {len(bad)} badly read "
        f"pages (CER over {BAD_CER:.0%}), flag {sum(r['flagged'] for r in good)} of {len(good)} well read pages."
    )
    missed = [row["confidence"] for row in bad if not row["flagged"]]
    if missed:
        lines.append(f"Highest confidence of a missed bad page: {max(missed):.1f}.")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Character and word error rate of OCR on a digital PDF.")
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--language", default="eng", help="app language code of the book (default: eng)")
    parser.add_argument("--pages", type=int, default=10, help="pages with text to measure (default: 10)")
    parser.add_argument("--damage", nargs="+", choices=list(DAMAGE), default=list(DAMAGE))
    parser.add_argument("--dpi", type=int, default=OCR_DEFAULT_DPI)
    parser.add_argument("--csv", type=Path, help="also save one row for each page and damage")
    args = parser.parse_args(argv)

    rows = measure(args.pdf, args.language, args.damage, args.pages, args.dpi)
    if not rows:
        print(f"No page of {args.pdf.name} has {MIN_PAGE_CHARS} characters of text. Use a digital PDF, not a scan.")
        return 1
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    print(summarize(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
