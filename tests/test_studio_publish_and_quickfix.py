"""
tests/test_studio_publish_and_quickfix.py
-----------------------------------------
Regression tests for Page Editing Studio (?tab=word) fixes:
  1. `StorageManager.verify_path_ownership(..., require_job=False)` and `open_owned_file()`
     allow a tenant's own `storage/durable_jobs/<tenant_id>/...` files (fixing Publish Entire Book)
     while strictly rejecting cross-tenant durable_jobs, boundary roots, and `require_job=True`.
  2. Post-publish Book Library redirect targets `"books"` (never stale `"library"`).
  3. All 3 single-page Scoped AI Quick-Fix buttons surface `used_fallback` / `fallback_reason`
     instead of falsely reporting "already clean" or setting `ai_enhanced=True`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.storage_manager import (
    CrossTenantAccessError,
    StorageManager,
)
from services.tenant_context import TenantJobContext


def _make_ctx(tenant_id: str, user_id: str, job_id: str = "job_test_0001"):
    return TenantJobContext.from_verified_auth(tenant_id, user_id=user_id, job_id=job_id)


def test_verify_path_ownership_allows_own_durable_jobs_and_blocks_cross_tenant(tmp_path: Path) -> None:
    prev_mode = os.environ.get("APP_EXECUTION_MODE")
    os.environ["APP_EXECUTION_MODE"] = "server"
    try:
        sm = StorageManager(base_dir=tmp_path)
        ctx_a = _make_ctx("ten_aaaaaaaaaaaa", "usr_111111111111", "job_111111111111")
        ctx_b = _make_ctx("ten_bbbbbbbbbbbb", "usr_222222222222", "job_222222222222")

        own_pdf = tmp_path / "durable_jobs" / "ten_aaaaaaaaaaaa" / "usr_111111111111" / "bg_1" / "input_payload.pdf"
        own_pdf.parent.mkdir(parents=True, exist_ok=True)
        own_pdf.write_bytes(b"%PDF-1.4 tenant-a")

        other_pdf = tmp_path / "durable_jobs" / "ten_bbbbbbbbbbbb" / "usr_222222222222" / "bg_2" / "input_payload.pdf"
        other_pdf.parent.mkdir(parents=True, exist_ok=True)
        other_pdf.write_bytes(b"%PDF-1.4 tenant-b")

        # Same tenant with require_job=False: allowed and readable via open_owned_file
        verified = sm.verify_path_ownership(own_pdf, context=ctx_a, require_job=False)
        assert verified == own_pdf.resolve()
        with sm.open_owned_file(own_pdf, context=ctx_a, require_job=False) as fh:
            assert fh.read() == b"%PDF-1.4 tenant-a"

        # Cross-tenant durable_jobs file: MUST raise CrossTenantAccessError
        try:
            sm.verify_path_ownership(other_pdf, context=ctx_a, require_job=False)
            raise AssertionError("Expected CrossTenantAccessError for cross-tenant durable_jobs file")
        except CrossTenantAccessError:
            pass

        # Boundary root itself: MUST raise CrossTenantAccessError
        durable_root_a = tmp_path / "durable_jobs" / "ten_aaaaaaaaaaaa"
        try:
            sm.verify_path_ownership(durable_root_a, context=ctx_a, require_job=False)
            raise AssertionError("Expected CrossTenantAccessError for durable_jobs tenant root")
        except CrossTenantAccessError:
            pass

        # require_job=True: MUST still reject durable_jobs path (strict job-level isolation preserved)
        try:
            sm.verify_path_ownership(own_pdf, context=ctx_a, require_job=True)
            raise AssertionError("Expected CrossTenantAccessError when require_job=True")
        except CrossTenantAccessError:
            pass
    finally:
        if prev_mode is None:
            os.environ.pop("APP_EXECUTION_MODE", None)
        else:
            os.environ["APP_EXECUTION_MODE"] = prev_mode


def test_studio_publish_redirect_uses_books_and_quickfix_surfaces_fallback() -> None:
    src = (ROOT / "web_app.py").read_text(encoding="utf-8")

    # 1. Post-publish redirect must target real tab key "books" (not stale "library")
    pub_idx = src.index("studio_pub_open_lib_")
    pub_window = src[pub_idx:pub_idx + 500]
    assert '"books"' in pub_window
    assert '"library"' not in pub_window

    # 2. All 3 single-page Quick-Fix handlers must surface used_fallback and fallback_reason
    gram_idx = src.index("insp_pg_gram_")
    fmt_idx = src.index("insp_pg_fmt_")
    sug_idx = src.index("insp_pg_sug_")

    gram_block = src[gram_idx:fmt_idx]
    fmt_block = src[fmt_idx:sug_idx]
    sug_block = src[sug_idx:sug_idx + 1700]

    assert "used_fallback" in gram_block and "fallback_reason" in gram_block
    assert "if not _used_fb_g:" in gram_block and 'cur_page["ai_enhanced"] = True' in gram_block
    assert "used_fallback" in fmt_block and "fallback_reason" in fmt_block
    assert "used_fallback" in sug_block and "fallback_reason" in sug_block
    assert "AI Budget" in sug_block
