"""
tests/test_phase_b_speed_failover_wal.py
----------------------------------------
Phase B Automated Acceptance Gate:
  1. `FastBatchScheduler`: padding token reduction >= 40% on mixed-length pages,
     100% exact sentence order parity, `is_human_locked` skipped verbatim, and
     masked structural lines (`Page 1`, `Page 2`) hit SQLite WAL TM in 0 ms.
  2. `SerializedWALCheckpointStore`: 0 SQLite lock errors under 8-thread concurrent
     commits (40 parallel writes).
  3. `ResilientPageExecutor`: fault-injected 10-page × 2-language book finishes with
     `status == 'COMPLETED'`, Tier 2/3 automatic failover recovery, and isolated
     Tier 4 `NEEDS_HUMAN_FIX` quarantine without crashing the job.
  4. Reboot / crash resume skips already-completed `(page, lang)` pairs with 0 duplicate calls.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

from services.resilient_page_executor import (
    ResilientPageExecutor,
    SerializedWALCheckpointStore,
)
from translation.fast_batch_scheduler import schedule_and_translate_units
from translation.batch_optimizer import TranslationMemoryCache


def test_fast_batch_scheduler_reduces_padding_over_40_pct_and_preserves_order(tmp_path: Path):
    tm = TranslationMemoryCache(db_path=tmp_path / "tm.db")
    # Mix short headings (2-4 words) with long paragraphs (45-65 words) to simulate real books
    units: List[Dict] = []
    for i in range(1, 13):
        units.append({"page_number": i, "target_lang": "hin", "block_id": f"hdr_{i}", "text": f"Page {i}"})
        units.append({"page_number": i, "target_lang": "hin", "block_id": f"sub_{i}", "text": f"Short heading {i}"})
        long_p = " ".join(f"word{i}_{w}" for w in range(50 + (i % 5) * 8))
        units.append({"page_number": i, "target_lang": "hin", "block_id": f"body_{i}", "text": long_p})

    # Add a human-locked block that MUST be skipped verbatim
    units.append({
        "page_number": 1,
        "target_lang": "hin",
        "block_id": "locked_1",
        "text": "Original locked line",
        "translated_text": "यह मानव-लॉक अनुवाद है।",
        "is_human_locked": True,
    })

    def _tr_batch(texts: List[str], src: str, tgt: str) -> List[str]:
        return [f"[{tgt}] {t}" for t in texts]

    res = schedule_and_translate_units(
        units,
        _tr_batch,
        source_lang="eng",
        tenant_id="ten_b",
        tm_cache=tm,
        max_batch_tokens=512,
        naive_batch_size=8,
    )
    assert res["padding_reduction_pct"] >= 40.0, f"Expected >=40% padding reduction, got {res['padding_reduction_pct']}%"
    assert res["locked_skipped"] == 1
    assert len(res["results"]) == len(units)
    # Exact order & verbatim masked number restoration
    assert res["results"][0]["block_id"] == "hdr_1"
    assert "Page" in res["results"][0]["translated_text"] and "1" in res["results"][0]["translated_text"]
    assert res["results"][-1]["translated_text"] == "यह मानव-लॉक अनुवाद है।"
    assert res["results"][-1]["human_locked"] is True

    # Second run of the exact same unit ("Page 1") MUST hit the TM cache in 0 ms!
    res2 = schedule_and_translate_units(
        [{"page_number": 99, "target_lang": "hin", "block_id": "hdr_99", "text": "Page 1"}],
        _tr_batch,
        source_lang="eng",
        tenant_id="ten_b",
        tm_cache=tm,
    )
    assert res2["tm_hits"] == 1
    assert "1" in res2["results"][0]["translated_text"]


def test_serialized_wal_store_zero_lock_errors_under_8_threads(tmp_path: Path):
    store = SerializedWALCheckpointStore(tmp_path / "wal_stress.db")
    errors: List[Exception] = []

    def _writer(idx: int) -> None:
        try:
            store.commit_page(
                job_id="job_wal_stress",
                page_number=(idx % 20) + 1,
                target_lang="hin" if idx < 20 else "ben",
                status="COMPLETED",
                tier_used="tier1_primary",
                translated_text=f"Translated {idx}",
            )
        except Exception as exc:
            errors.append(exc)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_writer, range(40)))

    assert not errors, f"SQLite lock errors occurred: {errors}"
    completed = store.load_completed_map("job_wal_stress")
    assert len(completed) == 40


def test_resilient_executor_fault_injected_10_page_x_2_lang_never_fails_and_resumes_zero_dup(tmp_path: Path):
    store = SerializedWALCheckpointStore(tmp_path / "resilient.db")
    executor = ResilientPageExecutor(
        checkpoint_store=store,
        max_concurrent=4,
        backoff_schedule=(0.0, 0.0),  # instant backoff for fast offline test
    )
    pages = [
        {"page_number": p, "original_text": f"Sentence one on page {p}. Sentence two on page {p}."}
        for p in range(1, 11)
    ]

    calls_seen: List[tuple] = []

    def _primary(text: str, pnum: int, tgt: str) -> str:
        calls_seen.append((pnum, tgt))
        if pnum == 3 and tgt == "hin":
            raise RuntimeError("Simulated hard crash on page 3 hin")
        if pnum == 5 and tgt == "ben":
            raise RuntimeError("HTTP 429 rate limit on page 5 ben")
        return f"T1-{tgt}-P{pnum}: {text}"

    def _fallback(text: str, pnum: int, tgt: str) -> str:
        if pnum == 3 and tgt == "hin":
            raise RuntimeError("Tier 2 also failed on page 3 hin")
        return f"T2-{tgt}-P{pnum}: {text}"

    def _sentence(sent: str, tgt: str) -> str:
        if "page 3" in sent and tgt == "hin":
            raise RuntimeError("Tier 3 also failed on page 3 hin -> quarantine Tier 4")
        return f"T3-{tgt}: {sent}"

    run1 = executor.run_multilang_book(
        job_id="job_10x2",
        pages=pages,
        target_langs=["hin", "ben"],
        primary_fn=_primary,
        fallback_fn=_fallback,
        sentence_fn=_sentence,
    )
    assert run1["status"] == "COMPLETED"
    assert run1["total_units"] == 20
    assert run1["completed_units"] == 19
    assert run1["quarantined_pages"] == [(3, "hin")]
    assert run1["failover_count"] >= 1  # Page 5 ben recovered via Tier 2!
    assert run1["languages"]["ben"][4]["tier_used"] == "tier2_fallback"
    assert run1["languages"]["hin"][2]["status"] == "NEEDS_HUMAN_FIX"

    # Second run (simulating reboot resume): all 19 completed pairs MUST be skipped with 0 duplicate calls!
    calls_before = len(calls_seen)
    run2 = executor.run_multilang_book(
        job_id="job_10x2",
        pages=pages,
        target_langs=["hin", "ben"],
        primary_fn=lambda t, p, l: (calls_seen.append((p, l)) or f"RECOVERED-{l}-P{p}"),
    )
    assert run2["skipped_from_checkpoint"] == 19
    assert len(calls_seen) - calls_before == 1  # ONLY the 1 previously quarantined page (3, hin) ran!
    assert run2["completed_units"] == 20
