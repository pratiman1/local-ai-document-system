#!/usr/bin/env python3
"""
scripts/run_batch_books.py
--------------------------
Translates a folder of PDF books into several languages in one run (see `services/batch_book_pipeline.py`).

Without `--rent-h100` or `--cloud` it only reads the books and prints what a run would cost.

    python scripts/run_batch_books.py --input books --batch december --languages hin,tel,mar
    python scripts/run_batch_books.py --input books --batch december --languages hin,tel,mar --rent-h100 --max-server-inr 5000

Run the same command again to continue a batch that was interrupted.
"""

from __future__ import annotations

import argparse
import fcntl
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from exporters.universal_exact_exporter import build_universal_exact_copy
from ocr.ocr_pipeline import run_ocr_job
from services.ai_model_catalog import DEFAULT_FRONTIER_LITERARY_MODEL
from services.ai_usage_ledger import USD_TO_INR_APPROX, set_current_ai_actor
from services.batch_book_pipeline import (
    CLOUD_INR_PER_1000_WORDS,
    BookBatch,
    finish_in_cloud,
    prepare_sources,
    translate_all,
    work_left,
    write_books,
)
from services.book_cost_budget import limit_inr_for_pages
from services.budget_book_translator import cloud_translation_ready
from services.gpu_ephemeral_orchestrator import H100_HOURLY_USD_ESTIMATE, EphemeralGpuLease
from services.hosted_translation_model import HostedModel
from services.runtime_secrets import get_runtime_secrets_service
from services.storage_manager import StorageManager
from services.tenant_context import create_verified_context_issuer, tenant_job_scope

# Published speeds of this model on one H100 start at 1260 tokens a second. The upper end is a hope.
_TOKENS_PER_SECOND = (1260, 3000)
# Guess for Indian scripts, including the proofreading replies.
_TOKENS_PER_WORD = 3.0


def say(text: str) -> None:
    print(time.strftime("%H:%M:%S"), text, flush=True)


def server_estimate(words: int) -> List[Dict[str, float]]:
    """Hours and rupees at the fast and the slow end, without start-up."""
    hours = [words * _TOKENS_PER_WORD / speed / 3600 for speed in reversed(_TOKENS_PER_SECOND)]
    return [{"hours": h, "inr": h * H100_HOURLY_USD_ESTIMATE * USD_TO_INR_APPROX} for h in hours]


def rent_h100(ctx: Any, storage: StorageManager, *, max_usd: float, pages: int) -> EphemeralGpuLease:
    record = get_runtime_secrets_service().vault.get_internal_record("do_personal_access_token") or {}
    token = str(record.get("value") or "").strip()
    node1 = os.environ.get("LOCALAI_NODE1_DROPLET_ID", "").strip()
    if not token or not node1.isdigit():
        raise SystemExit("The DigitalOcean token (Admin, Cloud keys) or LOCALAI_NODE1_DROPLET_ID is missing.")
    return EphemeralGpuLease(
        ctx=ctx,
        storage_manager=storage,
        repo_root=PROJECT_ROOT,
        api_token=token,
        node1_droplet_id=node1,
        total_pages_hint=pages,
        # The watchdog destroys the server after this time even if this program is gone.
        max_runtime_minutes=int(max_usd / H100_HOURLY_USD_ESTIMATE * 60) + 15,
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Translate a folder of PDF books into several languages.")
    parser.add_argument("--input", type=Path, required=True, help="Folder with the PDF books")
    parser.add_argument("--batch", required=True, help="Name of the batch; reuse it to continue")
    parser.add_argument("--languages", required=True, help="Target language codes, for example hin,tel,mar")
    parser.add_argument("--source", default="eng", help="Language of the books (default: eng)")
    engine = parser.add_mutually_exclusive_group()
    engine.add_argument("--rent-h100", action="store_true", help="Rent an H100 (paid) and finish in cloud AI")
    engine.add_argument("--cloud", action="store_true", help="Use cloud AI only (paid)")
    parser.add_argument("--max-server-inr", type=float, help="The most the H100 may cost; required with --rent-h100")
    parser.add_argument("--spend-to-limit", action="store_true", help="Let the stronger model use each book's whole limit")
    args = parser.parse_args(argv)
    if args.rent_h100 and not args.max_server_inr:
        parser.error("--rent-h100 needs --max-server-inr")

    raw_root = os.environ.get("LOCALAI_STORAGE_ROOT", "").strip()
    storage = StorageManager(base_dir=Path(raw_root) if raw_root else None)
    ctx = create_verified_context_issuer("batch_books").issue(tenant_id="batch", user_id="batch", job_id=args.batch)
    set_current_ai_actor(SimpleNamespace(user_id="batch", username="batch", role="admin", tenant_id="batch"))
    files = sorted(p for p in args.input.iterdir() if p.suffix.lower() == ".pdf")
    languages = [code.strip().lower() for code in args.languages.split(",") if code.strip()]
    batch = BookBatch.open(
        storage.base_dir / "batches", args.batch, files=files, source_lang=args.source, languages=languages
    )

    def read_pages(path: Path) -> List[Dict[str, Any]]:
        result = run_ocr_job(str(path), target_lang=args.source, tenant_context=ctx, storage_manager=storage)
        if not result.get("success"):
            raise RuntimeError(result.get("error") or "the text could not be read")
        return result["pages"]

    def render(source_pdf: Path, filename: str, pages: List[Dict[str, Any]], lang: str) -> bytes:
        artifact = build_universal_exact_copy(
            original_filename=filename,
            original_file_bytes=source_pdf.read_bytes(),
            source_pdf_path=str(source_pdf),
            translated_pages=pages,
            source_lang=args.source,
            target_lang=lang,
            doc_stem=Path(filename).stem,
            tenant_id=ctx.tenant_id,
        )
        return bytes(artifact.get("bytes") or b"")

    with open(batch.root / "run.lock", "w") as lock, tenant_job_scope(ctx):
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("This batch is already running.") from None
        prepare_sources(batch, read_pages, say)
        left = work_left(batch)
        limit = sum(limit_inr_for_pages(len(batch.translation(*pair)["pages"])) for pair in batch.pairs())
        fast, slow = server_estimate(left.words)
        say(f"{len(batch.books)} books, {len(batch.languages)} languages, {left.pages} pages to translate.")
        say(f"H100: about {fast['hours']:.1f} to {slow['hours']:.1f} hours, Rs {fast['inr']:.0f} to {slow['inr']:.0f}.")
        say(f"Low-cost cloud AI: about Rs {left.words * CLOUD_INR_PER_1000_WORDS / 1000:.0f}.")
        say(f"Limit for the whole batch at Rs 50 per 400 pages: Rs {limit:.0f}.")
        if not (args.rent_h100 or args.cloud):
            say("Nothing was spent. Add --rent-h100 or --cloud to start.")
            return 0
        if not cloud_translation_ready():
            raise SystemExit("DigitalOcean inference is not set up, and rejected pages need it.")

        if args.rent_h100 and left.pages:
            max_usd = min(args.max_server_inr, limit) / USD_TO_INR_APPROX
            try:
                with rent_h100(ctx, storage, max_usd=max_usd, pages=left.pages) as lease:
                    with HostedModel(lease, max_usd=max_usd, on_status=say) as model:
                        translate_all(batch, model, say)
            except Exception as exc:
                say(f"The H100 part ended early: {type(exc).__name__}: {str(exc)[:300]}")
                left = work_left(batch)
                if left.pages:
                    say(f"{left.pages} pages are still open. Run again, or use --cloud to finish them there.")
                    return 1
        finish_in_cloud(
            batch, stronger_model=DEFAULT_FRONTIER_LITERARY_MODEL, spend_to_limit=args.spend_to_limit, say=say
        )
        rows = write_books(batch, render, say)
    return 0 if all(row["status"] == "ready" for row in rows) else 2


if __name__ == "__main__":
    raise SystemExit(main())
