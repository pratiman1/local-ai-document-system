#!/usr/bin/env python3
"""
scripts/download_models.py
--------------------------
Standalone disk-only CLI helper to inspect and download commercial-safe translation models
to `models/` (never loads weights into RAM/VRAM).

Examples:
    ./venv/bin/python scripts/download_models.py --status
    ./venv/bin/python scripts/download_models.py --all
    ./venv/bin/python scripts/download_models.py --models indictrans2 tiny_aya_ollama
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Callable, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.translation_models import (
    ALLOWLISTED_DOWNLOAD_MODEL_IDS,
    HUMANIZER_OLLAMA_MODELS,
    download_model_to_disk,
    get_model_disk_checklist,
)


def _print_status_table(models_root: Path, probe_ollama: bool = True) -> None:
    rows = get_model_disk_checklist(models_root=models_root, probe_ollama=probe_ollama)
    print(f"{'Model ID':<18} {'Name':<36} {'Disk Status':<20} {'Size (MB)':>9}")
    print("-" * 88)
    for r in rows:
        print(f"{r['model_id']:<18} {r['name']:<36} {r['disk_badge']:<20} {r['disk_size_mb']:>9.1f}")
        if r.get("reason"):
            print(f"    -> {r['reason']}")


def main(
    argv: Optional[List[str]] = None,
    *,
    hf_downloader: Optional[Callable[[str, Path], Path]] = None,
    subprocess_runner: Optional[Callable[..., Any]] = None,
    ct2_converter: Optional[Callable[[Path, Path, str], Path]] = None,
) -> int:
    parser = argparse.ArgumentParser(
        description="Disk-only downloader and status checklist for commercial-safe translation models."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--status", action="store_true", help="Print the server model disk checklist.")
    group.add_argument("--all", action="store_true", help="Download all allowlisted models to disk (never loads RAM).")
    group.add_argument(
        "--models",
        nargs="+",
        metavar="MODEL_ID",
        help=f"Download specific allowlisted model IDs ({', '.join(sorted(ALLOWLISTED_DOWNLOAD_MODEL_IDS))}).",
    )
    group.add_argument(
        "--humanizer-models",
        nargs="+",
        metavar="OLLAMA_TAG",
        help=f"Pull allowlisted Pass-2 Bilingual Humanizer models via Ollama ({', '.join(HUMANIZER_OLLAMA_MODELS.keys())}).",
    )
    parser.add_argument(
        "--models-root",
        default=str(PROJECT_ROOT / "models"),
        help="Target models directory (default: ./models).",
    )
    parser.add_argument(
        "--direction",
        default="en-indic",
        choices=("en-indic", "indic-en", "indic-indic", "all"),
        help="IndicTrans2 direction to download (`all` downloads en-indic, indic-en, and direct indic-indic).",
    )
    args = parser.parse_args(argv)
    models_root = Path(args.models_root)

    if args.status:
        _print_status_table(models_root, probe_ollama=False)
        return 0

    if args.humanizer_models:
        import subprocess as _sp
        runner = subprocess_runner if subprocess_runner is not None else _sp.run
        if subprocess_runner is None and shutil.which("ollama") is None:
            print("[ERROR] Ollama CLI not installed on this machine.", file=sys.stderr)
            return 1
        exit_code = 0
        for tag in args.humanizer_models:
            clean_tag = str(tag).strip()
            if clean_tag not in HUMANIZER_OLLAMA_MODELS:
                print(
                    f"[ERROR] '{clean_tag}' is not in the allowlisted Humanizer Ollama models: "
                    f"{sorted(HUMANIZER_OLLAMA_MODELS.keys())}",
                    file=sys.stderr,
                )
                exit_code = 1
                continue
            ol_env = dict(os.environ)
            if not (ol_env.get("HOME") or "").strip():
                ol_env["HOME"] = "/root" if (hasattr(os, "geteuid") and os.geteuid() == 0) else str(Path.home())
            proc = runner(["ollama", "pull", clean_tag], capture_output=True, text=True, timeout=600, check=False, env=ol_env) if subprocess_runner is None else runner(["ollama", "pull", clean_tag], capture_output=True, text=True, timeout=600, check=False)
            rc = getattr(proc, "returncode", 1)
            if rc == 0:
                print(f"[OK] Pulled humanizer model '{clean_tag}' via Ollama.")
            else:
                err = (getattr(proc, "stderr", "") or getattr(proc, "stdout", "") or f"exit {rc}").strip()[:300]
                print(f"[FAILED] ollama pull {clean_tag}: {err}", file=sys.stderr)
                exit_code = 1
        return exit_code

    targets = sorted(ALLOWLISTED_DOWNLOAD_MODEL_IDS) if args.all else list(args.models or [])
    exit_code = 0

    for mid in targets:
        if mid not in ALLOWLISTED_DOWNLOAD_MODEL_IDS:
            print(f"[ERROR] '{mid}' is not in the commercial-safe allowlist: {sorted(ALLOWLISTED_DOWNLOAD_MODEL_IDS)}", file=sys.stderr)
            exit_code = 1
            continue

        if mid == "tiny_aya_ollama" and subprocess_runner is None and shutil.which("ollama") is None:
            print("[SKIP] Ollama CLI not installed on this machine; skipping tiny_aya_ollama.")
            continue

        dirs_to_fetch = (
            ("en-indic", "indic-en", "indic-indic")
            if (args.direction == "all" and mid in ("indictrans2", "indictrans2_1b", "indictrans2_1b_ct2"))
            else (args.direction if args.direction != "all" else "en-indic",)
        )
        for fetch_dir in dirs_to_fetch:
            try:
                res = download_model_to_disk(
                    mid,
                    allow_download=True,
                    direction=fetch_dir,
                    models_root=models_root,
                    hf_downloader=hf_downloader,
                    subprocess_runner=subprocess_runner,
                    ct2_converter=ct2_converter,
                )
                status = res.get("status", "unknown")
                if status == "requires_hf_token":
                    print(f"[HF_TOKEN REQUIRED] {mid} ({fetch_dir}): {res.get('message')}")
                else:
                    print(f"[OK] {mid} ({fetch_dir}): {res.get('message')}")
            except Exception as exc:
                print(f"[FAILED] {mid} ({fetch_dir}): {exc}", file=sys.stderr)
                exit_code = 1

    print()
    _print_status_table(models_root, probe_ollama=False)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
