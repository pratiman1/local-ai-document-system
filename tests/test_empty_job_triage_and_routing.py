"""
Regression tests for Catastrophic Empty-Job Triage, Atomic Permanent Delete
(preserving Source Book PDF), and Guarded Editorial Studio Handoff Routing.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, List

from services.book_quality_benchmark import (
    classify_bundle_empty_triage,
    run_book_deliverable_benchmark,
)
from services.job_recovery import permanently_delete_broken_job_and_artifacts


def test_benchmark_classifies_empty_book_as_catastrophic_and_blocks_4_steps() -> None:
    pages = [
        {
            "page_number": i,
            "original_text": "India's strategic interests in post-Soviet Central Asia span energy, trade, and regional stability across multiple nations.",
            "translated_text": "",
        }
        for i in range(1, 11)
    ]
    bundle = {
        "original_filename": "India_Strategic_Interests.pdf",
        "target_lang": "hin",
        "pages": pages,
        # Simulate stale pipeline flags that previously falsely showed green checkmark
        "step_translation_checked": True,
        "step_grammar_checked": True,
        "step_aligned_to_input": True,
        "step_human_polished": True,
    }
    rep = run_book_deliverable_benchmark(bundle, use_ai_critic=False)
    assert rep["passed"] is False
    assert rep["triage_status"] == "CATASTROPHIC_EMPTY"
    assert rep["recommended_action"] == "delete_and_move_next"
    assert rep["total_output_words"] == 0
    step4_item = next(d for d in rep["deliverables"] if d["key"] == "pipeline_4_steps")
    assert step4_item["passed"] is False

    fast = classify_bundle_empty_triage(bundle)
    assert fast["is_catastrophic_empty"] is True
    assert fast["output_words"] == 0


def test_classify_bundle_empty_triage_passes_normal_translated_book() -> None:
    bundle = {
        "pages": [
            {
                "page_number": i,
                "original_text": "India maintains close diplomatic ties across Central Asia.",
                "translated_text": "भारत मध्य एशिया में घनिष्ठ राजनयिक संबंध बनाए रखता है।",
            }
            for i in range(1, 6)
        ]
    }
    res = classify_bundle_empty_triage(bundle)
    assert res["is_catastrophic_empty"] is False
    assert res["translated_pages"] == 5
    assert res["coverage_ratio"] == 1.0


def test_permanently_delete_broken_job_preserves_source_pdf(tmp_path: Path) -> None:
    src_dir = tmp_path / "source_books"
    src_dir.mkdir(parents=True)
    src_pdf = src_dir / "India_Strategic_Interests.pdf"
    src_pdf.write_bytes(b"%PDF-1.4\n%original-source-book")

    books_dir = tmp_path / "books" / "India_Strategic_Interests" / "hin"
    books_dir.mkdir(parents=True)
    broken_draft = books_dir / "India_hin_editable.json"
    broken_draft.write_text('{"pages": []}', encoding="utf-8")
    broken_pdf = books_dir / "India_EN-to-HI_EXACT-DRAFT.pdf"
    broken_pdf.write_bytes(b"%PDF-1.4\n%empty-broken")

    calls: List[str] = []

    class _FakeDurable:
        def delete_job(self, job_id: str, *, user_id: str, tenant_id: str) -> bool:
            calls.append(f"durable:{job_id}:{user_id}:{tenant_id}")
            return True

    class _FakeAuth:
        def delete_job_for_tenant(self, tenant_id: str, job_id: str) -> bool:
            calls.append(f"auth:{tenant_id}:{job_id}")
            return True

        def clear_studio_draft(self, *, tenant_id: str, doc_key: str, page_number: Any = None) -> None:
            calls.append(f"draft:{tenant_id}:{doc_key}")

    class _FakeLineage:
        def mark_translation_deleted(self, tenant_id: str, stored_path: str) -> int:
            calls.append(f"lineage:{tenant_id}:{Path(stored_path).name}")
            return 1

    bundle = {
        "job_id": "job_broken_123",
        "doc_stem": "India",
        "target_lang": "hin",
        "input_pdf_path": str(src_pdf),
        "editable_draft_path": str(broken_draft),
        "exact_copy_artifact": {"path": str(broken_pdf)},
    }
    res = permanently_delete_broken_job_and_artifacts(
        bundle,
        tenant_id="ten_1",
        user_id="usr_1",
        durable_store=_FakeDurable(),
        auth_db=_FakeAuth(),
        lineage_store=_FakeLineage(),
    )
    assert res["deleted_job"] is True
    assert not broken_draft.exists()
    assert not broken_pdf.exists()
    # Original Source Book PDF MUST remain untouched!
    assert src_pdf.is_file()
    assert res["preserved_source_pdf"] == str(src_pdf)
    assert "durable:job_broken_123:usr_1:ten_1" in calls
    assert "auth:ten_1:job_broken_123" in calls
    assert "draft:ten_1:India_hin" in calls


def test_editorial_studio_handoff_buttons_are_gated_by_ai_corr_studio_enabled() -> None:
    src = Path("web_app.py").read_text(encoding="utf-8")
    tree = ast.parse(src)

    # Walk with parent tracking to verify both editorial handoff buttons live under an `if` referencing ai_corr_studio_enabled
    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent

    checked = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "button":
            kw = {k.arg: k.value for k in node.keywords if k.arg}
            key_src = ast.unparse(kw["key"]) if "key" in kw else ""
            if "handoff_word_to_editorial_" in key_src or "step3_handoff_to_editorial_btn" in key_src:
                checked += 1
                cur: Any = node
                guarded = False
                while cur in parents:
                    cur = parents[cur]
                    if isinstance(cur, ast.If) and "ai_corr_studio_enabled" in ast.unparse(cur.test):
                        guarded = True
                        break
                assert guarded, f"Editorial handoff button {key_src} is not gated by ai_corr_studio_enabled"
    assert checked == 2
