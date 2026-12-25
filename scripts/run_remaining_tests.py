"""
Runs every test file that ci.yml does not name, each in its own process, so that a new test file runs by default.

tests/ci_exclusions.txt lists what cannot pass there: one test file or test id per line, then "  # " and the reason.
"""

from __future__ import annotations

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
EXCLUSIONS = ROOT / "tests" / "ci_exclusions.txt"
MINUTES_PER_FILE = 5


def read_exclusions(text: str) -> dict[str, str]:
    reasons: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, _, reason = line.partition("  # ")
        if not reason.strip():
            raise ValueError(f"No reason given for {name.strip()}")
        reasons[name.strip()] = reason.strip()
    return reasons


def remaining_files(files: list[str], workflow: str, exclusions: dict[str, str]) -> list[str]:
    named = set(workflow.split())
    return [f for f in sorted(files) if f not in named and f not in exclusions]


def run_file(name: str, exclusions: dict[str, str]) -> tuple[str, int, str]:
    skipped = [f"--deselect={test}" for test in exclusions if test.startswith(f"{name}::")]
    try:
        done = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *skipped, name],
            cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True, check=False,
            timeout=60 * MINUTES_PER_FILE,
        )  # fmt: skip
    except subprocess.TimeoutExpired:
        return name, 1, f"stopped after {MINUTES_PER_FILE} minutes"
    # pytest ends with 5 when it ran nothing, which is right only for a file whose tests are all excluded.
    code = 0 if done.returncode == 5 and skipped else done.returncode
    return name, code, done.stdout + done.stderr


def main() -> int:
    exclusions = read_exclusions(EXCLUSIONS.read_text(encoding="utf-8"))
    files = [p.relative_to(ROOT).as_posix() for p in (ROOT / "tests").rglob("test_*.py")]
    gone = sorted({test.split("::")[0] for test in exclusions} - set(files))
    names = remaining_files(files, WORKFLOW.read_text(encoding="utf-8"), exclusions)
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 2) as pool:
        results = list(pool.map(lambda name: run_file(name, exclusions), names))
    failed = [r for r in results if r[1] != 0]
    for name, _, output in failed:
        print(f"\n===== {name}\n{output[-6000:]}")
    print(f"\n{len(names)} test files run, {len(failed)} failed, {len(exclusions)} exclusions (tests/ci_exclusions.txt)")
    for name, _, _ in failed:
        print(f"FAILED {name}")
    for name in gone:
        print(f"FAILED tests/ci_exclusions.txt names {name}, which does not exist")
    return 1 if failed or gone else 0


if __name__ == "__main__":
    raise SystemExit(main())
