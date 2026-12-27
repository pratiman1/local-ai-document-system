#!/usr/bin/env python3
"""
tools/release_book_check.py
---------------------------
Pre-release book check: export the same saved translations with the live release and with the new one, and refuse the
new one if any page comes out worse. No AI is called: the translations are already saved.

A "case" is a folder holding `source.pdf`, `pages.json` (the saved translated pages of those pages) and `case.json`.
Cases hold book text, so they stay on the server (`<app>/shared/release_check`) and are never committed.

    python tools/release_book_check.py add --cases DIR --name tables --pdf book.pdf --editable book_editable.json \
        --pages 13-23,281 --target hin
    python tools/release_book_check.py compare --cases DIR --live <release dir> --new <release dir>

`compare` exits 0 when nothing got worse (or there are no cases) and 1 otherwise. `scripts/deploy_remote.sh` runs it
before switching releases.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path

# Data folders of a release: not part of the code, and the check must never write to the live ones.
DATA_NAMES = {"storage", "logs", "models", "artifacts", "exports", "uploads", "venv", "venv_yanfu", ".git", "tests"}

# What the exporter reports about its own output, as page numbers. A page newly listed is worse.
PAGE_FLAGS = {
    "table_mismatch_pages": "broken table",
    "missing_text_pages": "missing text",
    "truncated_pages": "cut-off text",
    "very_small_type_pages": "very small type",
    "unsorted_index_pages": "unsorted index",
}
# Measured here from the PDF itself, so a release cannot look better by checking less.
COUNTS = {
    "pipe_characters": "table bars printed as text",
    "bottom_margin_pages": "pages with text in the bottom margin",
}
BOTTOM_MARGIN_SHARE = 0.035
# How much less of the saved translation may appear on the pages before it counts as lost.
MAX_TRANSLATION_LOST = 0.01


def parse_pages(spec: str) -> list[int]:
    """'13-15,281' -> [13, 14, 15, 281]"""
    pages: list[int] = []
    for part in spec.split(","):
        first, _, last = part.strip().partition("-")
        pages.extend(range(int(first), int(last or first) + 1))
    return pages


def add_case(cases: Path, name: str, pdf: Path, editable: Path, pages: str, source: str, target: str) -> Path:
    import fitz

    saved = json.loads(Path(editable).read_text(encoding="utf-8"))
    saved_pages = saved["pages"] if isinstance(saved, dict) else saved
    by_number = {int(p.get("page_number", i + 1)): p for i, p in enumerate(saved_pages)}
    case = Path(cases) / name
    case.mkdir(parents=True, exist_ok=True)
    with fitz.open(pdf) as book, fitz.open() as sample:
        numbers = parse_pages(pages) if pages else list(range(1, book.page_count + 1))
        picked = []
        for new_number, number in enumerate(numbers, start=1):
            if number < 1 or number > book.page_count or number not in by_number:
                raise ValueError(f"page {number} is not in both the PDF and the saved translation")
            sample.insert_pdf(book, from_page=number - 1, to_page=number - 1)
            picked.append({**by_number[number], "page_number": new_number})
        sample.save(case / "source.pdf")
    (case / "pages.json").write_text(json.dumps(picked, ensure_ascii=False), encoding="utf-8")
    info = {"source_lang": source, "target_lang": target, "book_pages": numbers}
    (case / "case.json").write_text(json.dumps(info), encoding="utf-8")
    return case


def _letters(text: str) -> Counter:
    """Characters that carry meaning: spaces, table bars and rules do not."""
    return Counter(c for c in unicodedata.normalize("NFKC", text) if unicodedata.category(c)[0] in "LMN")


def inspect_pdf(data: bytes, pages: list[dict]) -> dict:
    """Facts about the finished PDF that do not depend on the release's own checks."""
    import fitz

    saved = _letters(" ".join(str(p.get("translated_text") or "") for p in pages))
    drawn: Counter = Counter()
    pipes = low_pages = 0
    with fitz.open(stream=data, filetype="pdf") as doc:
        for page in doc:
            text = page.get_text()
            pipes += text.count("|")
            drawn += _letters(text)
            limit = page.rect.height * (1 - BOTTOM_MARGIN_SHARE)
            low_pages += any(block[3] > limit and str(block[4]).strip() for block in page.get_text("blocks"))
        return {
            "pages": doc.page_count,
            # Counted against the saved translation, so removing leftover source text or a repeat is not a loss.
            "translation_shown": sum((saved & drawn).values()),
            "translation_saved": sum(saved.values()),
            "pipe_characters": pipes,
            "bottom_margin_pages": low_pages,
        }


def measure(code: Path, case: Path) -> dict:
    """Runs inside the copy of a release (see `run_measure`)."""
    sys.path.insert(0, str(code))
    from exporters.universal_exact_exporter import export_exact_pdf_copy

    info = json.loads((case / "case.json").read_text(encoding="utf-8"))
    pages = json.loads((case / "pages.json").read_text(encoding="utf-8"))
    out = export_exact_pdf_copy(
        (case / "source.pdf").read_bytes(),
        translated_pages=pages,
        source_lang=info["source_lang"],
        target_lang=info["target_lang"],
        tenant_id="release_check",
    )
    result = {flag: sorted(int(n) for n in (out.get(flag) or [])) for flag in PAGE_FLAGS}
    result.update(inspect_pdf(out["bytes"], pages))
    return result


def run_measure(release: Path, case: Path, timeout: int) -> dict:
    """Export one case with one release's code, from a copy, so nothing is written to the server's data."""
    release = Path(release).resolve()
    with tempfile.TemporaryDirectory(prefix="release_check_") as tmp:
        code = Path(tmp) / "code"
        shutil.copytree(
            release, code, symlinks=True,
            ignore=lambda folder, names: {"__pycache__", *(DATA_NAMES.intersection(names) if Path(folder) == release else ())},
        )
        (code / "storage").mkdir()
        result = Path(tmp) / "result.json"
        env = {
            **os.environ,
            "APP_STORAGE_DIR": str(code / "storage"),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUTF8": "1",
            "PYTHONPATH": str(code),
        }
        done = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "measure",
             "--code", str(code), "--case", str(Path(case).resolve()), "--out", str(result)],
            cwd=code, env=env, capture_output=True, text=True, errors="replace", timeout=timeout,
        )
        if done.returncode != 0 or not result.is_file():
            raise RuntimeError((done.stderr or done.stdout or "no output").strip()[-1500:])
        return json.loads(result.read_text(encoding="utf-8"))


def worse(live: dict, new: dict) -> list[str]:
    """What the new release does worse than the live one. Page numbers are those of the case."""
    problems = []
    for flag, label in PAGE_FLAGS.items():
        pages = sorted(set(new.get(flag, [])) - set(live.get(flag, [])))
        if pages:
            problems.append(f"{label}: new on page(s) {', '.join(map(str, pages))}")
    for key, label in COUNTS.items():
        if new.get(key, 0) > live.get(key, 0):
            problems.append(f"{label}: {live.get(key, 0)} -> {new.get(key, 0)}")
    lost = live.get("translation_shown", 0) - new.get("translation_shown", 0)
    if lost > live.get("translation_saved", 0) * MAX_TRANSLATION_LOST:
        problems.append(f"translation lost: {lost} fewer of {live.get('translation_saved', 0)} saved characters are shown")
    return problems


def _twice(release: Path, case: Path, timeout: int) -> dict:
    """One failed export of the live release must not quietly leave a case unchecked."""
    try:
        return run_measure(release, case, timeout)
    except (RuntimeError, subprocess.TimeoutExpired, OSError):
        return run_measure(release, case, timeout)


def compare(cases: Path, live: Path, new: Path, timeout: int = 900) -> int:
    found = sorted(p.parent for p in Path(cases).glob("*/case.json"))
    if not found:
        print(f"[book-check] WARNING: no cases in {cases}; the release is NOT checked against any book")
        return 0
    failed = unchecked = 0
    for case in found:
        try:
            after = run_measure(new, case, timeout)
        except (RuntimeError, subprocess.TimeoutExpired, OSError) as exc:
            print(f"[book-check] FAIL {case.name}: the new release could not export it\n{exc}")
            failed += 1
            continue
        try:
            before = _twice(live, case, timeout)
        except (RuntimeError, subprocess.TimeoutExpired, OSError) as exc:
            print(f"[book-check] WARNING {case.name}: the live release could not export it, so nothing to compare\n{exc}")
            unchecked += 1
            continue
        problems = worse(before, after)
        if problems:
            failed += 1
            print(f"[book-check] FAIL {case.name}:")
            for problem in problems:
                print(f"[book-check]   {problem}")
        else:
            print(f"[book-check] ok {case.name}")
    print(f"[book-check] {len(found) - failed - unchecked} of {len(found)} case(s) passed, {unchecked} not compared")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("add", help="save pages of a translated book as a case")
    add.add_argument("--cases", type=Path, required=True)
    add.add_argument("--name", required=True)
    add.add_argument("--pdf", type=Path, required=True)
    add.add_argument("--editable", type=Path, required=True)
    add.add_argument("--pages", default="", help="for example 13-23,281 (default: all)")
    add.add_argument("--source", default="eng")
    add.add_argument("--target", required=True)
    cmp_ = commands.add_parser("compare", help="export every case with both releases")
    cmp_.add_argument("--cases", type=Path, required=True)
    cmp_.add_argument("--live", type=Path, required=True)
    cmp_.add_argument("--new", type=Path, required=True)
    cmp_.add_argument("--timeout", type=int, default=900, help="seconds for one export")
    one = commands.add_parser("measure", help=argparse.SUPPRESS)
    one.add_argument("--code", type=Path, required=True)
    one.add_argument("--case", type=Path, required=True)
    one.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "add":
        case = add_case(args.cases, args.name, args.pdf, args.editable, args.pages, args.source, args.target)
        print(f"[book-check] saved {case}")
        return 0
    if args.command == "compare":
        return compare(args.cases, args.live, args.new, args.timeout)
    args.out.write_text(json.dumps(measure(args.code, args.case)), encoding="utf-8")
    return 0


if __name__ == "__main__":  # the exporter starts worker processes, which import this file again
    raise SystemExit(main())
