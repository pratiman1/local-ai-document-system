"""
tests/test_book_library_dedup.py
--------------------------------
100% offline verification of:
  1. `save_editor_bundle_to_book_folder(..., replace_latest=True)` replacing older duplicates.
  2. `detect_duplicate_books` catching both logical stem duplicates and exact SHA-256 duplicates.
  3. `deduplicate_book_library` keeping the newest copy and cleaning older duplicates safely.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from services.local_document_loader import (
    deduplicate_book_library,
    detect_duplicate_books,
    save_editor_bundle_to_book_folder,
)
from services.storage_manager import StorageManager
from services.tenant_context import TenantJobContext


def test_replace_latest_and_deduplicate_book_library(tmp_path: Path) -> None:
    sm = StorageManager(tmp_path)
    ctx = TenantJobContext.from_verified_auth(
        tenant_id="tenant_lib",
        user_id="user_lib",
        job_id="job_lib_1",
    )
    book_dir = sm.get_tenant_root(ctx) / "books" / "my_novel"
    book_dir.mkdir(parents=True, exist_ok=True)

    # Seed an older copy of the same logical book & format
    older = book_dir / "novel_hin_20261201.txt"
    older.write_text("Old draft text", encoding="utf-8")
    os.utime(older, (time.time() - 3600, time.time() - 3600))

    bundle = {
        "doc_stem": "novel",
        "book_context": "my_novel",
        "target_lang": "hin",
        "pages": [{"page_number": 1, "original_text": "Hello", "translated_text": "नमस्ते (Proofread)"}],
    }
    res = save_editor_bundle_to_book_folder(
        bundle,
        book_context="my_novel",
        export_format="txt",
        ctx=ctx,
        storage_manager=sm,
        replace_latest=True,
    )
    assert Path(res["saved_path"]).is_file()
    assert "novel_hin_20261201.txt" in res["replaced_duplicates"]
    assert not older.exists()

    # Now seed logical + exact SHA-256 duplicates to test 1-click Book Library cleanup
    dup_old = book_dir / "novel_hin_v1.txt"
    dup_old.write_text("Old v1 draft", encoding="utf-8")
    os.utime(dup_old, (time.time() - 7200, time.time() - 7200))

    exact_dup = book_dir / "copy_identical.txt"
    exact_dup.write_bytes(Path(res["saved_path"]).read_bytes())
    os.utime(exact_dup, (time.time() - 1800, time.time() - 1800))

    grouped = {"my_novel": [Path(res["saved_path"]), dup_old, exact_dup]}
    scan = detect_duplicate_books(grouped)
    assert scan["has_duplicates"] is True
    assert scan["duplicate_count"] == 2

    trashed: list[str] = []
    def _mock_soft_delete(p: Path, *, ctx, storage_manager) -> None:
        trashed.append(p.name)
        p.unlink()

    cleaned = deduplicate_book_library(
        grouped,
        ctx=ctx,
        storage_manager=sm,
        soft_delete_fn=_mock_soft_delete,
    )
    assert cleaned["removed_count"] == 2
    assert Path(res["saved_path"]).is_file()
    assert not dup_old.exists()
    assert not exact_dup.exists()
    assert set(trashed) == {"novel_hin_v1.txt", "copy_identical.txt"}


def test_auto_format_and_align_entire_book_all_pages() -> None:
    from services.local_ai_formatter import auto_format_and_align_entire_book

    bundle = {
        "target_lang": "hin",
        "pages": [
            {"page_number": 1, "translated_text": "यह पहली पंक्ति है\nजो टूटी हुई थी ."},
            {"page_number": 2, "translated_text": "यह दूसरी पंक्ति है\nऔर सही होनी चाहिए ."},
        ],
    }
    res = auto_format_and_align_entire_book(
        bundle,
        transport_fn=lambda payload: payload["messages"][1]["content"].replace("\n", " ").replace(" .", "।"),
    )
    assert res["total_pages"] == 2
    assert res["llm_formatted_pages"] == 2
    assert res["alignment_applied"] == "justify"
    assert all(p["alignment"] == "justify" and p["font_family"] == "Noto Serif" for p in bundle["pages"])
    assert "।" in bundle["pages"][0]["translated_text"]

    from services.local_ai_formatter import fix_grammar_entire_book, suggest_word_improvements_entire_book

    g_res = fix_grammar_entire_book(
        bundle,
        transport_fn=lambda payload: payload["messages"][1]["content"] + " (शुद्ध)",
    )
    assert g_res["total_pages"] == 2
    assert g_res["changed_pages"] == 2

    s_res = suggest_word_improvements_entire_book(
        bundle,
        transport_fn=lambda payload: '[{"original_phrase": "पहली", "suggested_phrase": "प्रथम", "reason": "Formal tone"}]',
    )
    assert s_res["total_pages"] == 2
    assert s_res["suggestions_count"] >= 1

    from services.local_ai_formatter import compute_book_quality_scorecard, run_complete_book_ai_pipeline

    pipe_res = run_complete_book_ai_pipeline(
        bundle,
        transport_fn=lambda payload: payload["messages"][1]["content"].split("Current Hindi Translation:\n")[-1].strip(),
    )
    sc = pipe_res["scorecard"]
    assert sc["steps_done"]["translate"] is True
    assert sc["steps_done"]["grammar"] is True
    assert sc["steps_done"]["align"] is True
    assert sc["steps_done"]["humanize"] is True
    assert sc["next_step_key"] == "saved"
    assert sc["approved_pages"] == 2
    assert sc["human_readability"] >= 70


def test_handoff_never_mutates_ai_corr_widget_key_directly() -> None:
    """Guard against StreamlitAPIException: tab_word runs AFTER tab_ai_corr, so it must use _pending_ai_corr_mode."""
    web_src = (Path(__file__).resolve().parents[1] / "web_app.py").read_text(encoding="utf-8")
    word_start = web_src.index("def _render_word_studio_tab(")
    word_end = web_src.index("def _render_ai_correction_tab(")
    word_body = web_src[word_start:word_end]
    assert 'st.session_state["ai_corr_workspace_mode"] =' not in word_body
    assert '_pending_ai_corr_mode' in word_body


def test_build_book_library_tree_classifies_source_converted_and_status(tmp_path: Path) -> None:
    from services.local_document_loader import build_book_library_tree

    bdir = tmp_path / "gita_book"
    bdir.mkdir(parents=True)
    src_f = bdir / "source_gita.pdf"
    src_f.write_bytes(b"%PDF-1.4 source")
    conv_f = bdir / "gita_hin.pdf"
    conv_f.write_bytes(b"%PDF-1.4 converted")
    fin_f = bdir / "gita_hin_edited.pdf"
    fin_f.write_bytes(b"%PDF-1.4 proofread final")

    tree = build_book_library_tree({"gita_book": [src_f, conv_f, fin_f]})
    assert tree["summary"]["total_books"] == 1
    assert tree["summary"]["source_files"] == 1
    assert tree["summary"]["converted_files"] == 2
    assert tree["summary"]["proofread_files"] == 1
    node = tree["books"][0]
    assert node["status"] == "✅ Proofread & Ready"
    assert node["pipeline_gate"]["allow_download"] is True
    assert node["pipeline_gate"]["stage_index"] == 4
    assert node["sources"][0]["name"] == "source_gita.pdf"
    assert any(c["status"] == "✅ Proofread / Final" for c in node["converted"])

    # Source-only book -> Download LOCKED, Next Action = Translate
    tree_src_only = build_book_library_tree({"only_src": [src_f]})
    g1 = tree_src_only["books"][0]["pipeline_gate"]
    assert g1["allow_download"] is False
    assert g1["next_action_type"] == "translate"

    # Converted (not proofread) -> Download LOCKED, Next Action = Proofread & Finalize
    tree_conv_only = build_book_library_tree({"only_conv": [src_f, conv_f]})
    g3 = tree_conv_only["books"][0]["pipeline_gate"]
    assert g3["allow_download"] is False
    assert g3["next_action_type"] == "proofread"


def test_studio_viewers_enforce_single_door_book_library_downloads() -> None:
    """
    Regression guard: Page Editing Studio Final Viewer and Editorial Studio Stage 6
    must NOT expose direct download buttons bypassing Book Library, and the duplicate
    3-Step Book Finishing Guide must stay removed.
    """
    web_src = Path("web_app.py").read_text(encoding="utf-8")
    assert "studio_final_viewer_dl_" not in web_src
    assert "3-Step Book Finishing Guide:" not in web_src
    assert "studio_stage5_publish_btn_" in web_src

    ed_src = Path("services/editorial_studio_ui.py").read_text(encoding="utf-8")
    assert "ed_pub_dl_" not in ed_src
    assert "ed_save_to_book_lib_btn" in ed_src


def test_book_library_has_per_row_proofread_cta_and_persistent_prepared_downloads() -> None:
    """
    Regression guard: Book Library Tree View must show an actionable per-row
    `📝 Proofread Now →` button (instead of dead `⏳ Pending` text) and persist
    prepared cross-format exports on disk (`.prepared_exports`) so refresh never
    resets the Download button back to Prepare.
    """
    web_src = Path("web_app.py").read_text(encoding="utf-8")
    assert "tree_next_proof_" in web_src
    assert 'st.caption("⏳ Pending")' not in web_src
    assert ".prepared_exports" in web_src
    assert "_instant_orig" in web_src
