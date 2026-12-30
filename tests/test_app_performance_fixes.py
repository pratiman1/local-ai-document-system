"""
tests/test_app_performance_fixes.py
-----------------------------------
Regression tests for the 4 surgical UI responsiveness fixes:
  1. Ollama status & model-list probes are TTL-cached and invalidated on admin actions.
  2. `resolve_job_download_bytes` never triggers synchronous PDF->DOCX conversion on reruns,
     while still reading fresh `.prepared_exports/<stem>.docx` caches when already built.
  3. `detect_duplicate_books` pre-filters by file size (0 hashes for unique sizes) and
     caches SHA-256 digests by `(resolved_path, mtime_ns, size)`.
  4. `get_os_performance_metrics()` uses non-blocking `cpu_percent(interval=None)` (<50 ms warm).
"""

from __future__ import annotations

import io
import json
import os
import time
from pathlib import Path
from unittest.mock import patch

import services.ollama_manager as om
import services.translation_models as tm
from services.library_history_orchestrator import resolve_job_download_bytes
from services.local_document_loader import _FILE_SHA256_CACHE, detect_duplicate_books
from services.system_monitor import get_os_performance_metrics


class _FakeHttpResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
        return False


def test_ollama_status_and_models_are_ttl_cached_and_invalidated():
    om.invalidate_ollama_status_cache()
    calls_om = 0
    calls_tm = 0

    def _fake_urlopen_om(req, timeout=1.0):
        nonlocal calls_om
        calls_om += 1
        return _FakeHttpResp(json.dumps({"models": [{"name": "qwen2.5:3b-instruct"}]}).encode("utf-8"))

    def _fake_urlopen_tm(req, timeout=1.0):
        nonlocal calls_tm
        calls_tm += 1
        return _FakeHttpResp(json.dumps({"models": [{"name": "qwen2.5:3b-instruct"}]}).encode("utf-8"))

    with patch.object(om, "urlopen_no_redirect", _fake_urlopen_om), patch.object(
        tm, "urlopen_no_redirect", _fake_urlopen_tm
    ):
        s1 = om.get_ollama_status("http://127.0.0.1:11434", timeout=0.6)
        s2 = om.get_ollama_status("http://127.0.0.1:11434", timeout=0.6)
        assert s1["running"] is True and s2["running"] is True
        assert calls_om == 1

        m1 = tm._probe_ollama_models("http://127.0.0.1:11434", timeout=0.6)
        m2 = tm._probe_ollama_models("http://127.0.0.1:11434", timeout=0.6)
        assert m1 == (True, ["qwen2.5:3b-instruct"]) and m2 == m1
        assert calls_tm == 1

        # Mutating cached return list must not poison cache
        s1["models"].append("tampered")
        assert om.get_ollama_status("http://127.0.0.1:11434", timeout=0.6)["models"] == ["qwen2.5:3b-instruct"]

        # Invalidation clears BOTH caches immediately
        om.invalidate_ollama_status_cache()
        om.get_ollama_status("http://127.0.0.1:11434", timeout=0.6)
        tm._probe_ollama_models("http://127.0.0.1:11434", timeout=0.6)
        assert calls_om == 2
        assert calls_tm == 2


def test_resolve_job_download_bytes_never_converts_pdf_to_docx_synchronously(tmp_path: Path):
    pdf_p = tmp_path / "book_hin_final.pdf"
    pdf_p.write_bytes(b"%PDF-1.4 sample content")

    with patch(
        "services.library_history_orchestrator.convert_saved_book_file",
        side_effect=AssertionError("Must NOT run synchronous PDF->DOCX conversion on rerun!"),
    ):
        res_no_cache = resolve_job_download_bytes(
            {"id": "j1", "original_filename": "book.pdf", "final_output_path": str(pdf_p)},
            processed_bundle=None,
        )
    assert res_no_cache["pdf_bytes"] == b"%PDF-1.4 sample content"
    assert res_no_cache["docx_bytes"] is None

    # When a fresh `.prepared_exports/<stem>.docx` already exists, it IS returned without conversion
    prep_dir = tmp_path / ".prepared_exports"
    prep_dir.mkdir()
    prep_docx = prep_dir / "book_hin_final.docx"
    prep_docx.write_bytes(b"PK\x03\x04cached-docx")
    future_t = pdf_p.stat().st_mtime + 10
    os.utime(prep_docx, (future_t, future_t))

    with patch(
        "services.library_history_orchestrator.convert_saved_book_file",
        side_effect=AssertionError("Must NOT re-convert when fresh cache exists!"),
    ):
        res_cached = resolve_job_download_bytes(
            {"id": "j1", "original_filename": "book.pdf", "final_output_path": str(pdf_p)},
            processed_bundle=None,
        )
    assert res_cached["pdf_bytes"] == b"%PDF-1.4 sample content"
    assert res_cached["docx_bytes"] == b"PK\x03\x04cached-docx"


def test_detect_duplicate_books_size_prefilters_and_caches_sha256(tmp_path: Path):
    _FILE_SHA256_CACHE.clear()
    unique_a = tmp_path / "unique_a.pdf"
    unique_b = tmp_path / "unique_b.pdf"
    dup_1 = tmp_path / "dup_1.pdf"
    dup_2 = tmp_path / "dup_2.pdf"
    unique_a.write_bytes(b"A" * 100)
    unique_b.write_bytes(b"B" * 200)
    dup_1.write_bytes(b"C" * 300)
    dup_2.write_bytes(b"C" * 300)
    os.utime(dup_1, (1000, 1000))
    os.utime(dup_2, (2000, 2000))

    hashed_paths = []
    import services.local_document_loader as ldl

    orig_sha = ldl._file_sha256

    def _spy_sha(p: Path) -> str:
        hashed_paths.append(p.name)
        return orig_sha(p)

    with patch.object(ldl, "_file_sha256", _spy_sha):
        res = detect_duplicate_books({"Book": [unique_a, unique_b, dup_1, dup_2]})
    assert res["has_duplicates"] is True
    assert res["duplicate_count"] == 1
    assert res["duplicate_groups"][0]["keep"].name == "dup_2.pdf"
    assert res["duplicate_groups"][0]["remove"][0].name == "dup_1.pdf"
    # Unique-sized files must NOT be hashed at all!
    assert "unique_a.pdf" not in hashed_paths
    assert "unique_b.pdf" not in hashed_paths
    assert sorted(hashed_paths) == ["dup_1.pdf", "dup_2.pdf"]


def test_os_performance_metrics_is_non_blocking():
    _ = get_os_performance_metrics()
    t0 = time.perf_counter()
    _ = get_os_performance_metrics()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert dt_ms < 50.0, f"Expected non-blocking OS metrics (<50ms), took {dt_ms:.1f}ms"
