"""
tests/test_library_history_determinism.py
-----------------------------------------
100% offline verification matrix (T1-T7) for Book Library & My History determinism:
  - T1: 5-Step & legacy capability determinism across all job states
  - T2: Unified Book Shelf grouping, filtering, and Tree/Flat parity
  - T3: Fresh on-demand download resolver (local disk -> .prepared_exports -> Spaces fallback -> explicit error)
  - T4: Step 4 Final Outcome Hub fresh download resolution (survives F5 reload without processed_bundle)
  - T5: Confirmed atomic delete (Trash + .prepared_exports purge + session token clear + BookLineageStore sync)
  - T6: URL query-param filter & tab sync preserving `sid` and OAuth params
  - T7: Headless pure-Python AST guard (zero PySide6 / ui imports)
"""

from __future__ import annotations

import ast
import os
import time
from pathlib import Path
from unittest.mock import patch

from services.book_lineage_store import BookLineageStore
from services.history_recovery import enrich_history_jobs
from services.library_history_orchestrator import (
    build_unified_book_shelf,
    canonicalize_job_status,
    compute_edition_capabilities,
    compute_history_row_capabilities,
    delete_book_artifact_atomically,
    resolve_fresh_download_artifact,
    resolve_job_download_bytes,
)
from services.storage_manager import StorageManager
from services.tenant_context import TenantJobContext
from services.workflow_navigator import read_url_nav_filters, write_url_nav_filters

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---- T1: 5-Step & Legacy Capability Determinism ----
def test_canonicalize_and_history_capabilities_all_states(tmp_path: Path):
    out_file = tmp_path / "Gita_EN-to-HI_Edited_20261214_v1.pdf"
    out_file.write_bytes(b"%PDF-1.4 sample")

    # RUNNING -> Open Live Progress
    c_run = compute_history_row_capabilities(
        {
            "id": "j_run",
            "original_filename": "Gita.pdf",
            "status": "running",
            "durable_row": {"id": "j_run", "status": "RUNNING"},
            "diagnosis": {},
        }
    )
    assert c_run["canonical_status"] == "RUNNING"
    assert c_run["primary_action"] == "open_live"
    assert c_run["target_tab"] == "translate"
    assert c_run["target_journey_job_id"] == "j_run"

    # PAUSED -> Open & Resume Live
    c_pause = compute_history_row_capabilities(
        {
            "id": "j_pause",
            "original_filename": "Gita.pdf",
            "status": "paused",
            "durable_row": {"id": "j_pause", "status": "PAUSED"},
            "diagnosis": {},
        }
    )
    assert c_pause["canonical_status"] == "PAUSED"
    assert c_pause["primary_action"] == "open_live"
    assert "Resume" in c_pause["primary_label"]

    # ACTION_REQUIRED -> Recover & Resume (Pg X)
    c_act = compute_history_row_capabilities(
        {
            "id": "j_fail",
            "original_filename": "Gita.pdf",
            "status": "failed",
            "durable_row": {"id": "j_fail", "status": "ACTION_REQUIRED", "completed_units": 11},
            "diagnosis": {"resume_from_page": 12, "headline": "Stopped at Pg 12"},
        }
    )
    assert c_act["canonical_status"] == "ACTION_REQUIRED"
    assert c_act["primary_action"] == "open_recovery"
    assert c_act["resume_from_page"] == 12
    assert "Pg 12" in c_act["primary_label"]
    assert c_act["target_journey_job_id"] == "j_fail"

    # NEEDS_REVIEW -> Complete Review & Sign-Off targeting exact output file
    raw_out = tmp_path / "Gita_hin_exact.pdf"
    raw_out.write_bytes(b"%PDF-1.4 raw")
    c_rev = compute_history_row_capabilities(
        {
            "id": "j_rev",
            "original_filename": "Gita.pdf",
            "status": "completed",
            "output_file_path": str(raw_out),
            "durable_row": {"id": "j_rev", "status": "NEEDS_REVIEW", "final_output_path": str(raw_out)},
            "diagnosis": {},
        }
    )
    assert c_rev["canonical_status"] == "NEEDS_REVIEW"
    assert c_rev["primary_action"] == "complete_review"
    assert c_rev["target_tab"] == "word"
    assert c_rev["proofread_target_path"] == str(raw_out)

    # OUTCOME_READY / CLOSED -> View & Download in Library
    c_ready = compute_history_row_capabilities(
        {
            "id": "j_ready",
            "original_filename": "Gita.pdf",
            "status": "completed",
            "output_file_path": str(out_file),
            "durable_row": {"id": "j_ready", "status": "OUTCOME_READY", "final_output_path": str(out_file)},
            "diagnosis": {},
        },
        nyayaflow_enabled=True,
    )
    assert c_ready["canonical_status"] == "OUTCOME_READY"
    assert c_ready["primary_action"] == "view_download"
    assert c_ready["target_tab"] == "books"
    assert c_ready["can_open_step4_hub"] is True
    assert c_ready["can_send_to_nyayaflow"] is True
    assert canonicalize_job_status("completed", durable_row={"status": "CLOSED"}) == "CLOSED"


# ---- T2: Unified Book Shelf & Edition Capability Parity ----
def test_unified_book_shelf_groups_and_filters(tmp_path: Path):
    import pymupdf

    def _tiny_pdf(label: str) -> bytes:
        _d = pymupdf.open()
        _p = _d.new_page(width=595, height=842)
        _p.insert_textbox(pymupdf.Rect(50, 50, 545, 790), (label + " ") * 80, fontsize=14)
        _b = _d.tobytes()
        _d.close()
        return _b

    b_dir = tmp_path / "Gita"
    (b_dir / "source").mkdir(parents=True)
    src_f = b_dir / "source" / "Gita.pdf"
    src_f.write_bytes(_tiny_pdf("Gita source text"))
    ready_f = b_dir / "Gita_hin_edited.pdf"
    ready_f.write_bytes(_tiny_pdf("Gita edited Hindi text"))
    unproof_f = b_dir / "Gita_mal_exact.pdf"
    unproof_f.write_bytes(_tiny_pdf("Gita raw Malayalam text"))

    shelf = build_unified_book_shelf(
        {"Gita": [src_f, ready_f, unproof_f]},
        source_books=[
            {
                "id": "src_1",
                "book_context": "Gita",
                "original_filename": "Gita.pdf",
                "title": "Bhagavad Gita",
                "author": "Vyasa",
                "doc_type": "PDF",
                "page_count": 40,
                "source_lang": "eng",
                "stored_path": str(src_f),
            }
        ],
        nyayaflow_enabled=True,
    )
    assert shelf["summary"]["total_books"] == 1
    assert shelf["summary"]["total_editions"] == 2
    assert shelf["summary"]["ready_editions"] == 1
    assert shelf["summary"]["review_editions"] == 1

    book = shelf["books"][0]
    assert book["title"] == "Bhagavad Gita"
    assert book["source_available"] is True

    by_name = {e["name"]: e["available_actions"] for e in book["editions"]}
    assert by_name["Gita_hin_edited.pdf"]["can_download_original"] is True
    assert by_name["Gita_hin_edited.pdf"]["can_view_preview"] is True
    assert by_name["Gita_hin_edited.pdf"]["can_send_to_nyayaflow"] is True

    # Un-proofread edition is locked from download with explicit disabled_reason
    assert by_name["Gita_mal_exact.pdf"]["can_download_original"] is False
    assert by_name["Gita_mal_exact.pdf"]["primary_action"] == "complete_review"
    assert by_name["Gita_mal_exact.pdf"]["disabled_reason"]

    # Focus filter hides non-matching books and flags has_active_filters
    shelf_empty = build_unified_book_shelf({"Gita": [src_f]}, focus_book="OtherBook")
    assert len(shelf_empty["books"]) == 0
    assert shelf_empty["has_active_filters"] is True


# ---- T3: On-Demand Fresh Artifact Resolver + Stale Cache + Spaces Fallback ----
def test_resolve_fresh_download_artifact_cache_and_spaces(tmp_path: Path):
    src_txt = tmp_path / "Book_hin_edited.txt"
    src_txt.write_text("नमस्ते दुनिया", encoding="utf-8")

    # 1. Local original
    r_orig = resolve_fresh_download_artifact(src_txt, "original")
    assert r_orig["ok"] is True
    assert r_orig["source"] == "local_disk"
    assert r_orig["bytes"] == "नमस्ते दुनिया".encode("utf-8")

    # 2. Fresh prepared cache hit vs stale cache regeneration
    prep_dir = tmp_path / ".prepared_exports"
    prep_dir.mkdir()
    prep_md = prep_dir / "Book_hin_edited.md"
    prep_md.write_bytes(b"OLD_CACHE")
    # Make cache older than source so it must regenerate
    old_t = src_txt.stat().st_mtime - 60
    os.utime(prep_md, (old_t, old_t))

    with patch(
        "services.library_history_orchestrator.convert_saved_book_file",
        return_value={"bytes": b"FRESH_MD", "filename": "Book_hin_edited.md", "mime": "text/markdown"},
    ):
        r_fresh = resolve_fresh_download_artifact(src_txt, "md")
    assert r_fresh["ok"] is True
    assert r_fresh["source"] == "converted_on_demand"
    assert r_fresh["bytes"] == b"FRESH_MD"
    assert prep_md.read_bytes() == b"FRESH_MD"

    # Next call hits fresh cache
    r_hit = resolve_fresh_download_artifact(src_txt, "md")
    assert r_hit["ok"] is True
    assert r_hit["source"] == "prepared_cache"

    # 3. Missing local file -> Spaces fallback
    missing_f = tmp_path / "Gita" / "Gita_hin_edited.pdf"
    ctx = TenantJobContext(tenant_id="ten_demo", user_id="usr_1", job_id="job_1")

    class _FakeSpaces:
        def download_bytes(self, key: str):
            return b"%PDF-SPACES-BYTES" if key.endswith("Gita_hin_edited.pdf") else None

    r_sp = resolve_fresh_download_artifact(missing_f, "original", ctx=ctx, spaces_client=_FakeSpaces(), book_slug="Gita")
    assert r_sp["ok"] is True
    assert r_sp["source"] == "digitalocean_spaces"
    assert r_sp["bytes"] == b"%PDF-SPACES-BYTES"

    # 4. Missing everywhere -> explicit structured error (never silent)
    r_err = resolve_fresh_download_artifact(missing_f, "original")
    assert r_err["ok"] is False
    assert "not present" in r_err["error_message"]


# ---- T4: Step 4 Final Outcome Hub Fresh Resolution (Reload Proof) ----
def test_resolve_job_download_bytes_without_processed_bundle(tmp_path: Path):
    pdf_out = tmp_path / "Final_Outcome.pdf"
    pdf_out.write_bytes(b"%PDF-1.4 FINAL")

    # Even with processed_bundle=None (simulating F5 reload), resolves fresh PDF from disk
    res = resolve_job_download_bytes(
        {"id": "j_step4", "original_filename": "Final_Outcome.pdf", "final_output_path": str(pdf_out)},
        processed_bundle=None,
    )
    assert res["pdf_bytes"] == b"%PDF-1.4 FINAL"

    # Different book in processed_bundle must NOT leak into this job
    res_iso = resolve_job_download_bytes(
        {"id": "j_other", "original_filename": "BookA.pdf", "final_output_path": ""},
        processed_bundle={
            "original_filename": "BookB.pdf",
            "exact_copy": {"format_ext": ".pdf", "bytes": b"%PDF-WRONG-BOOK"},
        },
    )
    assert res_iso["pdf_bytes"] is None


# ---- T5: Atomic Delete & Zero Phantom Reappearance ----
def test_atomic_delete_clears_cache_tokens_and_lineage(tmp_path: Path):
    storage_mgr = StorageManager(tmp_path / "storage")
    ctx = TenantJobContext(tenant_id="ten_del", user_id="usr_1", job_id="job_1")
    book_dir = storage_mgr.get_tenant_root(ctx) / "books" / "Gita"
    book_dir.mkdir(parents=True, exist_ok=True)
    target = book_dir / "Gita_hin_edited.pdf"
    target.write_bytes(b"%PDF-1.4 to-delete")

    prep_dir = book_dir / ".prepared_exports"
    prep_dir.mkdir()
    cached = prep_dir / "Gita_hin_edited.docx"
    cached.write_bytes(b"PK-cached")

    lineage = BookLineageStore(db_path=tmp_path / "lineage.db")
    src_rec, _ = lineage.register_source_book(
        tenant_id=ctx.tenant_id,
        user_id=ctx.user_id,
        book_context="Gita",
        filename="Gita.pdf",
        file_bytes=b"%PDF-1.4 source-book",
        ctx=ctx,
        storage_manager=storage_mgr,
    )
    lineage.register_or_update_translation(
        source_book_id=src_rec["id"],
        tenant_id=ctx.tenant_id,
        user_id=ctx.user_id,
        target_lang="hin",
        output_format="pdf",
        filename=target.name,
        stored_path=str(target),
        status="proofread",
    )

    sess = {
        "active_book_preview_token": f"{target}|original",
        "active_book_preview_override": {"token": f"{target}|original"},
        "prepared_book_dl_token": f"{target}|docx",
        "_pending_delete_book_path": str(target),
        "library_history_revision": 2,
    }
    res = delete_book_artifact_atomically(
        target,
        ctx=ctx,
        storage_manager=storage_mgr,
        session_state=sess,
        lineage_store=lineage,
    )
    assert res["ok"] is True
    assert not target.exists()
    assert not cached.exists()
    assert res["purged_cache_count"] == 1
    assert res["lineage_synced_count"] == 1
    assert "active_book_preview_token" not in sess
    assert "prepared_book_dl_token" not in sess
    assert sess["library_history_revision"] == 3

    # Lineage catalog no longer returns the deleted translation as a phantom
    books = lineage.list_source_books(ctx.tenant_id)
    assert len(books) == 1
    assert books[0]["translations"] == []


# ---- T6: URL Query-Param Sync Preserves `sid` & OAuth Params ----
def test_url_nav_filters_roundtrip_and_preserves_sid():
    qp = {"sid": "signed_session_token_123", "code": "oauth_code", "tab": "books", "q": "Gita", "status": "ready", "book": "Gita"}
    parsed = read_url_nav_filters(qp, valid_tab_keys=["translate", "word", "books", "history"])
    assert parsed == {"tab": "books", "q": "Gita", "status": "ready", "book": "Gita"}

    # Reset filters clears q/status/book but NEVER touches sid or code
    write_url_nav_filters(qp, tab="history", q="", status="all", book="")
    assert qp["sid"] == "signed_session_token_123"
    assert qp["code"] == "oauth_code"
    assert qp["tab"] == "history"
    assert "q" not in qp
    assert "status" not in qp
    assert "book" not in qp


# ---- T4b: enrich_history_jobs merges durable-only jobs & attaches capabilities ----
def test_enrich_history_jobs_merges_durable_and_attaches_capabilities(tmp_path: Path):
    with patch("services.history_recovery.list_available_translation_models", return_value=[]):
        enriched = enrich_history_jobs(
            [],
            durable_jobs=[
                {
                    "id": "dur_only_1",
                    "original_filename": "Ramayana.pdf",
                    "status": "ACTION_REQUIRED",
                    "source_lang": "eng",
                    "target_lang": "hin",
                    "total_units": 30,
                    "completed_units": 9,
                    "error_details": "Worker timed out",
                }
            ],
        )
    assert len(enriched) == 1
    row = enriched[0]
    assert row["id"] == "dur_only_1"
    assert row["canonical_status"] == "ACTION_REQUIRED"
    assert row["available_actions"]["primary_action"] == "open_recovery"
    assert row["available_actions"]["resume_from_page"] == 10
    assert row["available_actions"]["target_journey_job_id"] == "dur_only_1"


# ---- T7: Headless AST Guard ----
def test_orchestrator_is_headless_pure_python():
    for rel in ("services/library_history_orchestrator.py", "services/workflow_navigator.py"):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("PySide6"), f"Forbidden import in {rel}: {alias.name}"
                    assert alias.name != "ui" and not alias.name.startswith("ui."), f"Forbidden import in {rel}: {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("PySide6"), f"Forbidden import in {rel}: {node.module}"
                assert node.module != "ui" and not node.module.startswith("ui."), f"Forbidden import in {rel}: {node.module}"
