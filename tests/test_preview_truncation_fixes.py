"""
tests/test_preview_truncation_fixes.py
--------------------------------------
Comprehensive regression tests verifying Fixes 1–7 for the 1,200-character
`_truncate_preview` (" …") leak across:
  1. 5,000-char page stored in PageQueueStore in full (no trailing ellipsis)
  2. UI preview fields (`ev.original_text`, `ev.translated_text`, `_truncate_preview`) stay capped
  3. Stopped job (`Stop and Keep Pages`) returns full text for every finished page
  4. Simulated crash & resume returns full text for pages finished before crash
  5. ~1,200-char `" …"` page rejected by `looks_truncated`, rejected in `precompleted_pages_by_lang`,
     and never seeded into `TranslationMemoryCache`
  6. Poisoned `TranslationMemoryCache` entry evicted by `get_validated` and re-translated on new job
  7. Legitimate source text ending in ellipsis (`...` / `…`) is NOT flagged
  8. `Bring to Book Library` & Step 4 rebuild (`resolve_preferred_job_bundle_or_pages` +
     `render_job_final_pdf_from_pages`) use full `*_editable.json` when partial bundle is truncated
  + Fix 6 export-time safety net (error runtime incident + `truncated_pages`, non-blocking)
  + Fix 7 `scripts/purge_truncated_tm.py` (`--dry-run` vs `--apply` backup + per-tenant delete + PageQueueStore report-only)
"""

from __future__ import annotations

from dataclasses import replace
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

import pymupdf
import pytest

from exporters.universal_exact_exporter import export_exact_pdf_copy
from scripts.purge_truncated_tm import purge_truncated_tm_and_scan_pages
from services.auth_db import AuthDatabase
from services.background_job_runner import BackgroundJobRunner
from services.runtime_incident_store import get_runtime_incident_store
from services.storage_manager import StorageManager
from services.tenant_context import create_verified_context_issuer
from translation.base_translator import Translator, TranslationOutput
from translation.batch_optimizer import TranslationMemoryCache, compute_tm_key, normalize_segment_text
from translation.quality_checker import looks_truncated
from web_app import (
    PipelineProgressEvent,
    _truncate_preview,
    load_server_settings,
    render_job_final_pdf_from_pages,
    resolve_preferred_job_bundle_or_pages,
    run_multilang_processing_stages,
)


def _build_long_english_page(min_chars: int = 5000, tag: str = "PAGE1") -> str:
    base = (
        f"[{tag}] Grace Abbott and Edith Abbott advanced child welfare legislation across Nebraska and Chicago in 1908. "
        "Jane Addams established Hull House in 1889 to support immigrant families with education, healthcare, and civic reform. "
    )
    chunks: List[str] = []
    total = 0
    idx = 1
    while total < min_chars:
        piece = f"Paragraph {idx}: {base}"
        chunks.append(piece)
        total += len(piece) + 1
        idx += 1
    full = " ".join(chunks)
    # Trim or pad deterministically to exact `min_chars` ending with a period
    if len(full) >= min_chars:
        full = full[: min_chars - 1].rstrip()
        full = full + ("क" * 0) + "."
        if len(full) < min_chars:
            full = full[:-1] + ("a" * (min_chars - len(full))) + "."
    return full


def _build_long_hindi_page(min_chars: int = 5000, tag: str = "पृष्ठ1") -> str:
    base = (
        f"({tag}) ग्रेस एबॉट और एडिथ एबॉट ने 1908 में नेब्रास्का तथा शिकागो में बाल कल्याण कानूनों को आगे बढ़ाया। "
        "जेन एडम्स ने 1889 में हल हाउस की स्थापना की ताकि परिवारों को शिक्षा, स्वास्थ्य और सामाजिक सुधार मिल सके। "
    )
    chunks: List[str] = []
    total = 0
    idx = 1
    while total < min_chars:
        piece = f"अनुच्छेद {idx}: {base}"
        chunks.append(piece)
        total += len(piece) + 1
        idx += 1
    full = " ".join(chunks)
    full = full[: min_chars - 1]
    if len(full) < min_chars - 1:
        full += "क" * ((min_chars - 1) - len(full))
    return full + "।"


def _make_multipage_pdf_bytes(page_texts: List[str]) -> bytes:
    doc = pymupdf.open()
    try:
        for txt in page_texts:
            page = doc.new_page(width=595, height=842)
            rect = pymupdf.Rect(36, 36, 559, 806)
            page.insert_textbox(rect, txt, fontsize=6.5, fontname="helv")
        return doc.tobytes()
    finally:
        doc.close()


class _DeterministicLongHindiTranslator(Translator):
    """Offline test translator that produces > 5,000-char Devanagari pages without external weights."""

    def __init__(self) -> None:
        self.calls: List[str] = []

    def get_name(self) -> str:
        return "DeterministicLongHindiTranslator"

    def is_available(self) -> bool:
        return True

    def supported_pairs(self):
        return [("eng", "hin")]

    def is_pair_supported(self, source: str, target: str) -> bool:
        return (source, target) == ("eng", "hin")

    def get_installation_instructions(self, missing_pair=None) -> str:
        return "Built-in test double"

    def translate(self, text: str, source: str, target: str) -> TranslationOutput:
        self.calls.append(text)
        # Preserve proportional length in Devanagari (>= 1.05x source length) with no ellipsis
        target_len = max(80, len(text) + 40)
        hi = _build_long_hindi_page(min_chars=target_len, tag="अनुवाद")
        return TranslationOutput(translated_text=hi, source_language=source, target_language=target)


# ------------------------------------------------------------------------------
# Tests 1 & 2: 5,000-char full storage in PageQueueStore vs 1,200-char UI preview
# ------------------------------------------------------------------------------
def test_1_and_2_5000_char_page_stored_in_full_while_ui_preview_stays_1200(tmp_path: Path) -> None:
    en_5000 = _build_long_english_page(5000, "P1")
    hi_5000 = _build_long_hindi_page(5000, "प1")
    assert len(en_5000) == 5000
    assert len(hi_5000) == 5000
    assert not hi_5000.endswith(("…", "..."))

    runner = BackgroundJobRunner(store_dir=tmp_path / "pq_store")
    captured_events: List[PipelineProgressEvent] = []

    def _fake_pipeline(*, event_cb: Callable[[PipelineProgressEvent], None], **kwargs: Any) -> Dict[str, Any]:
        ev = PipelineProgressEvent(
            kind="progress",
            fraction=0.50,
            message="Stage 2 of 5: Language Conversion — page 1 of 1",
            stage_num=2,
            completed_pages=1,
            total_pages=1,
            page_number=1,
            original_text=_truncate_preview(en_5000),
            translated_text=_truncate_preview(hi_5000),
            original_text_full=en_5000,
            translated_text_full=hi_5000,
        )
        captured_events.append(ev)
        event_cb(ev)
        # Simulate early stop before final bundle overwrite so PageQueueStore holds live event write!
        raise RuntimeError("stop_before_final_overwrite")

    jid = runner.start_job(
        tenant_id="ten_t1",
        user_id="usr_t1",
        original_filename="long_5000.pdf",
        source_lang="eng",
        target_langs=("hin",),
        runner_fn=_fake_pipeline,
    )
    assert runner.wait_for_job("ten_t1", jid, timeout=5.0)

    # Test 2: UI preview fields on PipelineProgressEvent stay strictly capped at <= 1,202 chars
    assert len(captured_events) == 1
    ev0 = captured_events[0]
    assert ev0.original_text is not None and len(ev0.original_text) <= 1202
    assert ev0.original_text.endswith(" …")
    assert ev0.translated_text is not None and len(ev0.translated_text) <= 1202
    assert ev0.translated_text.endswith(" …")

    # Test 1: PageQueueStore & completed_pages hold the full 5,000-character strings with NO ellipsis
    stored_disk = runner._page_store.load_page("ten_t1", jid, 1)
    assert stored_disk is not None
    assert len(stored_disk["original_text"]) == 5000
    assert len(stored_disk["translated_text"]) == 5000
    assert stored_disk["translated_text"] == hi_5000
    assert not stored_disk["translated_text"].endswith(("…", "..."))


# ------------------------------------------------------------------------------
# Test 3: Stopped job (Stop and Keep Pages) returns full text for finished pages
# ------------------------------------------------------------------------------
def test_3_stopped_job_returns_full_text_for_every_finished_page(tmp_path: Path) -> None:
    runner = BackgroundJobRunner(store_dir=tmp_path / "pq_stop")
    p1_hi = _build_long_hindi_page(5200, "प1")
    p2_hi = _build_long_hindi_page(5300, "प2")
    p1_en = _build_long_english_page(5200, "P1")
    p2_en = _build_long_english_page(5300, "P2")
    ready_to_stop = threading.Event()

    def _stoppable_worker(*, event_cb: Callable[[PipelineProgressEvent], None], controller: Any, **kw: Any) -> Dict[str, Any]:
        for pn, en_s, hi_s in ((1, p1_en, p1_hi), (2, p2_en, p2_hi)):
            event_cb(
                PipelineProgressEvent(
                    kind="progress",
                    fraction=0.3 * pn,
                    message=f"Translated page {pn} of 5",
                    stage_num=4,
                    completed_pages=pn,
                    total_pages=5,
                    page_number=pn,
                    original_text=_truncate_preview(en_s),
                    translated_text=_truncate_preview(hi_s),
                    original_text_full=en_s,
                    translated_text_full=hi_s,
                )
            )
        ready_to_stop.set()
        for _ in range(100):
            if controller.is_cancelled:
                from services.pipeline_controller import JobCancelledByUser

                raise JobCancelledByUser("Stopped by user after page 2")
            time.sleep(0.02)
        return {"pages": []}

    jid = runner.start_job(
        tenant_id="ten_stop",
        user_id="usr_stop",
        original_filename="stop_keep_pages.pdf",
        source_lang="eng",
        target_langs=("hin",),
        runner_fn=_stoppable_worker,
    )
    assert ready_to_stop.wait(timeout=5.0)
    assert runner.cancel_job("ten_stop", jid, user_id="usr_stop")
    assert runner.wait_for_job("ten_stop", jid, timeout=5.0)

    bundle = runner.get_partial_editor_bundle("ten_stop", jid, target_lang="hin", user_id="usr_stop")
    assert bundle is not None
    assert bundle["is_partial_live"] is True
    assert len(bundle["pages"]) == 2
    assert bundle["pages"][0]["translated_text"] == p1_hi
    assert bundle["pages"][1]["translated_text"] == p2_hi
    assert len(bundle["pages"][0]["translated_text"]) == 5200
    assert len(bundle["pages"][1]["translated_text"]) == 5300
    assert not bundle["pages"][0]["translated_text"].endswith(("…", "..."))


# ------------------------------------------------------------------------------
# Test 4: Simulated crash & resume returns full text for pre-crash finished pages
# ------------------------------------------------------------------------------
def test_4_simulated_crash_and_resume_preserves_full_text(tmp_path: Path) -> None:
    q_dir = tmp_path / "crash_pq"
    storage_dir = tmp_path / "storage"
    sm = StorageManager(storage_dir)
    settings = replace(load_server_settings(), storage_root=storage_dir, auth_db_path=tmp_path / "auth.db")
    auth_db = AuthDatabase(settings.auth_db_path)

    p1_en = _build_long_english_page(2600, "CRASH_P1")
    p2_en = _build_long_english_page(2700, "CRASH_P2")
    pdf_bytes = _make_multipage_pdf_bytes([p1_en, p2_en])
    p1_hi_precrash = _build_long_hindi_page(5100, "क्रैश_प1")

    # Step A: Simulate worker writing page 1 to PageQueueStore, then process crashing mid-run
    runner_before = BackgroundJobRunner(store_dir=q_dir)
    crash_gate = threading.Event()
    release_crash = threading.Event()

    def _crashing_worker(*, event_cb: Callable[[PipelineProgressEvent], None], **kw: Any) -> Dict[str, Any]:
        event_cb(
            PipelineProgressEvent(
                kind="progress",
                fraction=0.45,
                message="Translated page 1 of 2",
                stage_num=4,
                completed_pages=1,
                total_pages=2,
                page_number=1,
                original_text=_truncate_preview(p1_en),
                translated_text=_truncate_preview(p1_hi_precrash),
                original_text_full=p1_en,
                translated_text_full=p1_hi_precrash,
            )
        )
        crash_gate.set()
        release_crash.wait(timeout=3.0)
        raise RuntimeError("simulated_crash")

    jid = runner_before.start_job(
        tenant_id="ten_crash",
        user_id="usr_crash",
        job_id="job_crash_01",
        original_filename="crash_book.pdf",
        source_lang="eng",
        target_langs=("hin",),
        runner_fn=_crashing_worker,
    )
    assert crash_gate.wait(timeout=5.0)
    # Force persisted manifest status="running" to mimic sudden SIGKILL before clean exception handler
    manifest_p = q_dir / "ten_crash" / jid / "job_manifest.json"
    m_data = json.loads(manifest_p.read_text(encoding="utf-8"))
    m_data["status"] = "running"
    release_crash.set()
    runner_before.wait_for_job("ten_crash", jid, timeout=5.0)
    manifest_p.write_text(json.dumps(m_data), encoding="utf-8")

    # Step B: New server boot rehydrates interrupted job and loads pre-crash Page 1 from disk
    runner_after = BackgroundJobRunner(store_dir=q_dir)
    assert runner_after.rehydrate_tenant_jobs("ten_crash") >= 1
    restored_p1 = runner_after.get_completed_page("ten_crash", jid, 1, user_id="usr_crash")
    assert restored_p1 is not None
    assert restored_p1["translated_text"] == p1_hi_precrash
    assert len(restored_p1["translated_text"]) == 5100

    # Step C: Resume pipeline with hydrated precompleted page 1 -> page 1 keeps full 5,100 chars, page 2 translates fresh!
    tr = _DeterministicLongHindiTranslator()
    issue_ctx = create_verified_context_issuer("test_preview_truncation")
    ctx = issue_ctx.issue(tenant_id="ten_crash", user_id="usr_crash", job_id="job_crash_01")
    res = run_multilang_processing_stages(
        file_bytes=pdf_bytes,
        original_filename="crash_book.pdf",
        source_lang="eng",
        target_langs=["hin"],
        mode="offline",
        ctx=ctx,
        storage_manager=sm,
        settings=settings,
        auth_db=None,
        translator=tr,
        tm_cache=TranslationMemoryCache(db_path=tmp_path / "tm_crash.db"),
        literary_polish_mode=False,
        translate_images=False,
        precompleted_pages_by_lang={"hin": {1: restored_p1["translated_text"]}},
    )
    pages_out = res["languages"]["hin"]["pages"]
    assert len(pages_out) == 2
    assert len(pages_out[0]["translated_text"]) >= 5000
    assert not pages_out[0]["translated_text"].endswith(("…", "..."))
    assert len(pages_out[1]["translated_text"]) >= 2500
    assert not pages_out[1]["translated_text"].endswith(("…", "..."))


# ------------------------------------------------------------------------------
# Tests 5, 6 & 7: looks_truncated, rejecting cut precompleted pages, blocking TM
# seeding, evicting poisoned TM entries, and allowing legitimate source ellipses
# ------------------------------------------------------------------------------
def test_5_6_7_truncation_detection_poisoned_tm_eviction_and_legit_ellipsis(tmp_path: Path) -> None:
    en_long = _build_long_english_page(2800, "POISON_P1")
    hi_long = _build_long_hindi_page(3200, "पूरा_प1")
    cut_1200_hi = _truncate_preview(hi_long, limit=1200)
    cut_1200_en = _truncate_preview(en_long, limit=1200)

    # Test 5a: looks_truncated detects ~1,200-char " …" with source, without source, AND with preview-cut source
    assert 1190 <= len(cut_1200_hi) <= 1202
    assert looks_truncated(cut_1200_hi, en_long) is True
    assert looks_truncated(cut_1200_hi, None) is True
    assert looks_truncated(cut_1200_hi, cut_1200_en) is True
    assert looks_truncated(hi_long, en_long) is False
    assert looks_truncated(hi_long, None) is False

    # Test 7: Real source text legitimately ending in ellipsis is NOT flagged
    legit_src_short = "Wait for the committee's final welfare report..."
    legit_tgt_short = "समिति की अंतिम कल्याण रिपोर्ट की प्रतीक्षा करें..."
    assert looks_truncated(legit_tgt_short, legit_src_short) is False
    assert looks_truncated(legit_tgt_short, None) is False

    legit_src_1200 = ("Grace Abbott documented child labor reforms in detail. " * 22).strip()[:1197] + "..."
    legit_tgt_1200 = ("ग्रेस एबॉट ने बाल श्रम सुधारों का विस्तार से दस्तावेजीकरण किया। " * 19).strip()[:1197] + "..."
    assert looks_truncated(legit_tgt_1200, legit_src_1200) is False

    # Test 5b & Test 6: Neither cut `precompleted_pages_by_lang` NOR poisoned `translation_memory.db` is replayed!
    storage_dir = tmp_path / "storage_tm"
    sm = StorageManager(storage_dir)
    settings = replace(load_server_settings(), storage_root=storage_dir, auth_db_path=tmp_path / "auth_tm.db")
    auth_db = AuthDatabase(settings.auth_db_path)
    pdf_bytes = _make_multipage_pdf_bytes([en_long])

    # Extract exact Stage-1 text so we can poison the exact Stage-2 TM key in SQLite!
    tm_db = tmp_path / "poisoned_tm.db"
    tm = TranslationMemoryCache(db_path=tm_db)
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as d_tmp:
        extracted_p1 = (d_tmp[0].get_text() or "").strip()
    for cand_src in (en_long, extracted_p1):
        p_key = compute_tm_key(
            tenant_id="ten_tm",
            source_lang="eng",
            target_lang="hin",
            domain="general",
            text=normalize_segment_text(cand_src),
        )
        tm.put_many("ten_tm", [(p_key, cut_1200_hi)])

    tr = _DeterministicLongHindiTranslator()
    issue_ctx = create_verified_context_issuer("test_preview_truncation")
    ctx = issue_ctx.issue(tenant_id="ten_tm", user_id="usr_tm", job_id="job_tm_clean")
    res = run_multilang_processing_stages(
        file_bytes=pdf_bytes,
        original_filename="poison_test.pdf",
        source_lang="eng",
        target_langs=["hin"],
        mode="offline",
        domain_profile="general",
        ctx=ctx,
        storage_manager=sm,
        settings=settings,
        auth_db=None,
        translator=tr,
        tm_cache=tm,
        literary_polish_mode=False,
        translate_images=False,
        precompleted_pages_by_lang={"hin": {1: cut_1200_hi}},
    )
    assert len(tr.calls) >= 1, "Cut precompleted page and poisoned TM entry must both be rejected so translator runs!"
    out_p1 = res["languages"]["hin"]["pages"][0]["translated_text"]
    assert len(out_p1) > 2000
    assert not out_p1.endswith((" …", "...", "…"))

    # Test 5c: Confirm export_exact_pdf_copy never seeds a truncated unit/page into TranslationMemoryCache
    tm_seed_check = TranslationMemoryCache(db_path=tmp_path / "seed_guard.db")
    export_exact_pdf_copy(
        pdf_bytes,
        translate_texts_fn=None,
        translated_pages=[
            {
                "page_number": 1,
                "original_text": en_long,
                "translated_text": cut_1200_hi,
                "units": [{"english_text": en_long, "translated_text": cut_1200_hi}],
            }
        ],
        source_lang="eng",
        target_lang="hin",
        doc_stem="cut_seed_check",
        tenant_id="ten_tm",
        tm_cache=tm_seed_check,
    )
    with sqlite3.connect(str(tmp_path / "seed_guard.db")) as conn:
        cnt = conn.execute("SELECT COUNT(*) FROM translation_memory").fetchone()[0]
    assert cnt == 0, "Truncated page/unit must NEVER be written to TranslationMemoryCache!"


# ------------------------------------------------------------------------------
# Test 8 + Fix 6: Step 4 rebuild & Bring to Book Library prefer full *_editable.json,
# and Fix 6 logs severity="error" runtime incident without blocking export
# ------------------------------------------------------------------------------
def test_8_and_fix6_rebuild_prefers_full_editable_json_and_safety_net_warns(tmp_path: Path) -> None:
    en_long = _build_long_english_page(2600, "REBUILD_P1")
    hi_full = _build_long_hindi_page(3100, "पूर्ण_पुनर्निर्माण")
    hi_cut = _truncate_preview(hi_full, limit=1200)

    src_pdf = tmp_path / "rebuild_sample.pdf"
    src_pdf.write_bytes(_make_multipage_pdf_bytes([en_long]))

    books_root = tmp_path / "books"
    lang_dir = books_root / "rebuild_sample" / "hin"
    lang_dir.mkdir(parents=True, exist_ok=True)
    editable_path = lang_dir / "rebuild_sample_hin_editable.json"
    full_disk_bundle = {
        "original_filename": "rebuild_sample.pdf",
        "doc_stem": "rebuild_sample",
        "book_context": "rebuild_sample",
        "source_lang": "eng",
        "target_lang": "hin",
        "pages": [{"page_number": 1, "original_text": en_long, "translated_text": hi_full}],
    }
    editable_path.write_text(json.dumps(full_disk_bundle, ensure_ascii=False), encoding="utf-8")

    # Partial bundle has cut 1,202-char text (and/or is_partial_live=True)
    truncated_partial_bundle = {
        "original_filename": "rebuild_sample.pdf",
        "target_lang": "hin",
        "is_partial_live": False,
        "pages": [{"page_number": 1, "original_text": _truncate_preview(en_long), "translated_text": hi_cut}],
    }

    chosen = resolve_preferred_job_bundle_or_pages(
        partial_bundle=truncated_partial_bundle,
        books_root=books_root,
        book_context="rebuild_sample",
        doc_stem="rebuild_sample",
        target_lang="hin",
        original_filename="rebuild_sample.pdf",
        job_id="job_reb_1",
    )
    assert chosen is not None
    assert chosen["pages"][0]["translated_text"] == hi_full
    assert not chosen["pages"][0]["translated_text"].endswith(" …")

    rendered_clean = render_job_final_pdf_from_pages(
        {"id": "job_reb_1", "original_filename": "rebuild_sample.pdf", "input_payload_path": str(src_pdf)},
        chosen["pages"],
        target_lang="hin",
        tenant_id="ten_reb",
        translate_images=False,
    )
    assert rendered_clean.get("truncated_pages") == []
    assert rendered_clean["bytes"].startswith(b"%PDF-")

    # Fix 6 verification: If a cut page DOES reach render_job_final_pdf_from_pages, export succeeds
    # (not blocked), `truncated_pages == [1]`, and a severity="error" runtime incident is recorded!
    inc_store = get_runtime_incident_store()
    before_occ = inc_store.get_summary()["open_occurrences"]
    rendered_cut = render_job_final_pdf_from_pages(
        {"id": "job_reb_cut", "original_filename": "rebuild_sample.pdf", "input_payload_path": str(src_pdf)},
        truncated_partial_bundle["pages"],
        target_lang="hin",
        tenant_id="ten_reb",
        translate_images=False,
    )
    assert rendered_cut["bytes"].startswith(b"%PDF-")
    assert rendered_cut["truncated_pages"] == [1]
    assert "page(s) 1" in rendered_cut["truncation_warning"]
    after_occ = inc_store.get_summary()["open_occurrences"]
    assert after_occ > before_occ
    matching_inc = [
        r for r in inc_store.list_incidents(limit=15)
        if r.get("function_name") == "exact_draft_truncated_pages"
    ]
    assert matching_inc and matching_inc[0]["severity"] == "error"


# ------------------------------------------------------------------------------
# Fix 7: scripts/purge_truncated_tm.py (--dry-run vs --apply + PageQueueStore report)
# ------------------------------------------------------------------------------
def test_fix7_purge_truncated_tm_dry_run_and_apply_with_backup(tmp_path: Path) -> None:
    storage_root = tmp_path / "storage"
    tm_path = storage_root / "tenants" / "ten_alpha" / "cache" / "translation_memory.db"
    tm = TranslationMemoryCache(db_path=tm_path)

    good_hi = _build_long_hindi_page(2400, "शुद्ध")
    bad_hi = _truncate_preview(good_hi, limit=1200)
    tm.put_many("ten_alpha", [("key_good", good_hi), ("key_bad_1200", bad_hi)])

    # Also create a truncated PageQueueStore JSON file and verify it is reported but NEVER deleted
    pq_file = storage_root / "page_queue" / "ten_alpha" / "job_old" / "page_00003.json"
    pq_file.parent.mkdir(parents=True, exist_ok=True)
    pq_file.write_text(
        json.dumps({"page_number": 3, "original_text": "hello", "translated_text": bad_hi}, ensure_ascii=False),
        encoding="utf-8",
    )

    dry = purge_truncated_tm_and_scan_pages(storage_root, apply=False, include_system_tmp_queue=False)
    assert dry["total_checked"] == 2
    assert dry["total_matched"] == 1
    assert dry["total_removed"] == 0
    assert len(dry["truncated_page_queue_files"]) == 1
    assert tm.get("key_bad_1200") == bad_hi

    applied = purge_truncated_tm_and_scan_pages(storage_root, apply=True, include_system_tmp_queue=False)
    assert applied["total_checked"] == 2
    assert applied["total_matched"] == 1
    assert applied["total_removed"] == 1
    assert applied["per_tenant"]["ten_alpha"] == {"checked": 2, "matched": 1, "removed": 1}

    # Verify timestamped backup exists and still holds original 2 rows, while live DB has only key_good
    bkp_path = Path(applied["databases"][0]["backup_path"])
    assert bkp_path.is_file()
    with sqlite3.connect(str(bkp_path)) as bconn:
        assert bconn.execute("SELECT COUNT(*) FROM translation_memory").fetchone()[0] == 2
    with sqlite3.connect(str(tm_path)) as lconn:
        rem = lconn.execute("SELECT tm_key FROM translation_memory").fetchall()
    assert rem == [("key_good",)]

    # PageQueueStore file must still exist untouched
    assert pq_file.is_file()
