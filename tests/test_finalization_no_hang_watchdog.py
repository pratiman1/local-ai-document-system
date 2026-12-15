"""
tests/test_finalization_no_hang_watchdog.py
-------------------------------------------
100% offline verification that the 96% finalization stage can NEVER hang for hours:
  1. `export_exact_pdf_copy` emits granular `progress_cb` heartbeats during region translation & reconstruction.
  2. `export_exact_pdf_copy` aborts immediately when `cancel_check()` returns True.
  3. `export_exact_pdf_copy` respects `deadline_monotonic` and finishes cleanly instead of hanging.
  4. `LOCALAI_INDICTRANS_BATCH_SIZE=1` caps batch size to 1 so CPU VPS never swap-thrashes.
"""

from __future__ import annotations

import time
from typing import List, Tuple

import pymupdf
import pytest

from exporters.universal_exact_exporter import export_exact_pdf_copy


def _make_sample_digital_pdf() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 100), "Chapter One: The Journey Begins.", fontsize=14)
    page.insert_text((72, 150), "This is a second paragraph with enough words to translate.", fontsize=12)
    page.insert_text((72, 200), "This is a third paragraph for batch size and heartbeat testing.", fontsize=12)
    out = doc.tobytes(deflate=True)
    doc.close()
    return out


def test_exact_pdf_emits_progress_heartbeats_and_respects_cpu_batch_size(monkeypatch):
    monkeypatch.setenv("LOCALAI_INDICTRANS_BATCH_SIZE", "1")
    src_pdf = _make_sample_digital_pdf()
    events: List[Tuple[float, str]] = []
    batch_sizes_seen: List[int] = []

    def _tr(xs: List[str]) -> List[str]:
        batch_sizes_seen.append(len(xs))
        return [f"हिन्दी: {x}" for x in xs]

    res = export_exact_pdf_copy(
        src_pdf,
        translate_texts_fn=_tr,
        source_lang="eng",
        target_lang="hin",
        doc_stem="demo_book",
        progress_cb=lambda frac, msg: events.append((frac, msg)),
    )
    assert res["bytes"].startswith(b"%PDF")
    assert batch_sizes_seen and max(batch_sizes_seen) == 1, f"Expected CPU batch size 1, saw {batch_sizes_seen}"
    assert len(events) >= 2
    assert any("Reconstructing" in m for _, m in events)


def test_exact_pdf_aborts_immediately_on_cancel_check():
    src_pdf = _make_sample_digital_pdf()
    calls = 0

    def _tr(xs: List[str]) -> List[str]:
        nonlocal calls
        calls += 1
        return [f"हिन्दी: {x}" for x in xs]

    with pytest.raises(InterruptedError):
        export_exact_pdf_copy(
            src_pdf,
            translate_texts_fn=_tr,
            source_lang="eng",
            target_lang="hin",
            doc_stem="demo_book",
            cancel_check=lambda: True,
        )
    assert calls == 0, "Must abort BEFORE invoking translator when cancelled!"


def test_exact_pdf_respects_hard_deadline_and_completes_without_hanging():
    src_pdf = _make_sample_digital_pdf()
    calls = 0

    def _tr(xs: List[str]) -> List[str]:
        nonlocal calls
        calls += 1
        return [f"हिन्दी: {x}" for x in xs]

    # Expired deadline must immediately bypass remaining neural calls and finish cleanly!
    res = export_exact_pdf_copy(
        src_pdf,
        translate_texts_fn=_tr,
        translated_pages=[{"page_number": 1, "translated_text": "अध्याय एक: यात्रा शुरू होती है।"}],
        source_lang="eng",
        target_lang="hin",
        doc_stem="demo_book",
        deadline_monotonic=time.monotonic() - 1.0,
    )
    assert res["bytes"].startswith(b"%PDF")
    assert calls == 0
