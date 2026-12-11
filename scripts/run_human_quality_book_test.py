#!/usr/bin/env python3
"""
scripts/run_human_quality_book_test.py
--------------------------------------
Standalone CLI benchmark that translates a realistic multi-paragraph book excerpt
through Pass 1 (IndicTrans2 / Sarvam) + Pass 2 (Local Ollama Bilingual Humanizer)
and prints a graded human-quality report (fluency score, script check, number preservation).

Examples:
    ./venv/bin/python scripts/run_human_quality_book_test.py --model indictrans2 --target hin
    ./venv/bin/python scripts/run_human_quality_book_test.py --model indictrans2_1b_ct2 --target hin --tone natural_book --humanizer-model qwen2.5:3b-instruct
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.humanizer_engine import (
    HUMANIZER_TONE_PROFILES,
    run_human_quality_book_benchmark,
)
from services.translation_models import ModelMemoryManager


def main(
    argv: Optional[List[str]] = None,
    *,
    translator_override: Optional[Any] = None,
    http_post_fn: Optional[Callable[..., Any]] = None,
) -> int:
    parser = argparse.ArgumentParser(
        description="Run a multi-paragraph Human-Quality Book Translation AI benchmark (Pass 1 + Pass 2)."
    )
    parser.add_argument("--model", default="indictrans2", help="Catalog model_id (e.g. indictrans2, indictrans2_1b_ct2, sarvam_translate).")
    parser.add_argument("--source", default="eng", help="Source language code (default: eng).")
    parser.add_argument("--target", default="hin", help="Target language code (default: hin).")
    parser.add_argument("--tone", default="natural_book", choices=sorted(HUMANIZER_TONE_PROFILES.keys()), help="Editorial tone profile.")
    parser.add_argument("--humanizer-model", default="qwen2.5:3b-instruct", help="Local Ollama model for Pass-2 humanizer.")
    parser.add_argument("--no-humanizer", action="store_true", help="Skip Pass-2 Ollama humanizer and test Pass 1 only.")
    args = parser.parse_args(argv)

    mgr = ModelMemoryManager(models_root=PROJECT_ROOT / "models")
    try:
        tr = translator_override if translator_override is not None else mgr.load_model_into_memory(args.model)
        if hasattr(tr, "configure_decoding"):
            tr.configure_decoding(num_beams=4, batch_size=2)
        report = run_human_quality_book_benchmark(
            tr,
            source_lang=args.source,
            target_lang=args.target,
            tone_profile=args.tone,
            enable_humanizer=(not args.no_humanizer),
            humanizer_model=args.humanizer_model,
            http_post_fn=http_post_fn,
        )
    finally:
        if translator_override is None:
            mgr.unload_active_model()

    print("=" * 78)
    print(f"HUMAN-QUALITY BOOK AI TEST | Engine: {report['engine']} | {args.source} -> {args.target}")
    print("=" * 78)
    print(f"Verdict           : {report['verdict']}")
    print(f"Pass-1 Fluency    : {report['pass1_fluency_score']}/100")
    print(f"Pass-2 Fluency    : {report['pass2_fluency_score']}/100 (Humanizer used: {report['used_humanizer']})")
    print(f"Script Verified   : {report['script_ok']} | Numbers Preserved: {report['numbers_preserved']}")
    print(f"Elapsed           : {report['elapsed_ms']} ms")
    print("-" * 78)
    print("[PASS 1 — NEURAL DRAFT]\n" + report["pass1_draft"])
    if report["used_humanizer"]:
        print("-" * 78)
        print("[PASS 2 — HUMANIZED BOOK OUTPUT]\n" + report["pass2_humanized"])
    print("=" * 78)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
