"""
tests/test_book_library_spotlight_and_outcome_closure.py
--------------------------------------------------------
100% offline verification for:
  1. `build_recent_converted_books_feed()` sorts newest-first, formats clear human
     timestamps + `is_new` (<24h), and excludes `source/` originals & `.json` caches.
  2. `enrich_history_jobs()` includes `bg_jobs` & `durable_jobs` even when `auth_db`
     `jobs` is empty (so My History never shows empty for active/stopped/closed runs).
  3. `render_guided_outcome_workspace()` in `CLOSED` state with `pdf_bytes=None`
     renders `⚡ Generate & Save to Book Library` instead of a blank left column.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, List

from services.book_library_spotlight import build_recent_converted_books_feed
from services.durable_job_store import DurableJobStore
from services.history_recovery import enrich_history_jobs
from web.guided_outcome_workspace import render_guided_outcome_workspace


class _FakeCol:
    def __init__(self, parent: "_FakeSt"):
        self._p = parent

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def button(self, label: str, **kwargs):
        return self._p.button(label, **kwargs)

    def download_button(self, label: str, **kwargs):
        self._p.downloads.append(label)
        return False

    def caption(self, text: str):
        pass

    def markdown(self, text: str, **kwargs):
        pass


class _FakeSt:
    def __init__(self):
        self.session_state: Dict[str, Any] = {}
        self.buttons: List[str] = []
        self.downloads: List[str] = []

    def container(self, **kwargs):
        return _FakeCol(self)

    def columns(self, spec):
        n = len(spec) if isinstance(spec, (list, tuple)) else int(spec)
        return [_FakeCol(self) for _ in range(n)]

    def markdown(self, text: str, **kwargs):
        pass

    def info(self, text: str):
        pass

    def warning(self, text: str):
        pass

    def error(self, text: str):
        pass

    def success(self, text: str):
        pass

    def caption(self, text: str):
        pass

    def button(self, label: str, **kwargs):
        self.buttons.append(label)
        return False

    def rerun(self):
        pass


def test_recent_converted_books_feed_sorts_newest_first_with_timestamps_and_new_badge(tmp_path: Path):
    now = time.time()
    old_pdf = tmp_path / "book_a" / "hin" / "book_a_hin_old.pdf"
    new_pdf = tmp_path / "book_b" / "hin" / "9788117403600_EN-to-HI_EXACT-DRAFT.pdf"
    src_pdf = tmp_path / "source" / "book_b.pdf"
    draft_json = tmp_path / "book_b" / "hin" / "book_b_hin_editable.json"

    for p in (old_pdf, new_pdf, src_pdf, draft_json):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"%PDF-1.4 sample")

    os.utime(old_pdf, (now - 172800, now - 172800))  # 2 days ago
    os.utime(new_pdf, (now - 120, now - 120))        # 2 min ago

    feed = build_recent_converted_books_feed(
        {
            "book_a": [old_pdf],
            "book_b": [new_pdf, draft_json],
            "source": [src_pdf],
        },
        now_ts=now,
    )
    assert len(feed) == 2
    assert feed[0]["filename"] == new_pdf.name
    assert feed[0]["is_new"] is True
    assert "min ago" in feed[0]["timestamp_label"]
    assert feed[0]["lang_label"] == "Hindi (HIN)"
    assert feed[1]["filename"] == old_pdf.name
    assert feed[1]["is_new"] is False


def test_enrich_history_jobs_includes_bg_and_durable_jobs_when_auth_db_empty():
    enriched = enrich_history_jobs(
        [],
        durable_jobs=[
            {
                "id": "job_closed_1",
                "original_filename": "9788117403600-pages-3.pdf",
                "status": "CLOSED",
                "source_lang": "eng",
                "target_lang": "hin",
                "total_units": 10,
                "completed_units": 10,
                "updated_at": "2026-12-15T10:55:16+00:00",
            }
        ],
        bg_jobs=[
            {
                "job_id": "job_bg_only_2",
                "original_filename": "demo_book.pdf",
                "status": "cancelled",
                "source_lang": "eng",
                "target_langs": ["hin"],
                "total_pages": 5,
                "completed_pages_count": 5,
                "updated_at": "2026-12-15T11:05:00+00:00",
            }
        ],
    )
    ids = [j["id"] for j in enriched]
    assert "job_closed_1" in ids
    assert "job_bg_only_2" in ids
    # Sorted newest first
    assert ids[0] == "job_bg_only_2"


def test_closed_guided_workspace_without_pdf_shows_generate_button_not_blank(tmp_path: Path):
    store = DurableJobStore(db_path=tmp_path / "jobs.db", artifacts_root=tmp_path / "artifacts")
    job, _ = store.create_or_get_job(
        user_id="admin",
        tenant_id="ten_1",
        original_filename="9788117403600-pages-3.pdf",
        job_id="job_closed_no_pdf",
    )
    job = store.close_job(job["id"], closed_by="admin")
    fake_st = _FakeSt()
    render_guided_outcome_workspace(
        fake_st,
        job_record=job,
        durable_store=store,
        user_id="admin",
        tenant_id="ten_1",
        pdf_bytes=None,
        on_generate_final_artifacts=lambda _j, _s: {},
    )
    assert any("Generate & Save to Book Library" in b for b in fake_st.buttons)
