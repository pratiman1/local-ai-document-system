"""
tests/test_first_time_right_pipeline.py
---------------------------------------
100% offline verification matrix (V3-V7) for First-Time-Right Translate & Convert hardening:
  - V3: Post-refinement exact PDF rebuild (final artifact reflects Phase B grammar/naturalness edits)
  - V4: Whole-book coverage (35-page book refines ALL 35 pages — zero silent 25-page cutoff)
  - V5: Diagram & picture parity audit (2/2 intact vs dropped image detection)
  - V6: Auto-heal quality gate (numeric fidelity, Latin leakage, MT calque rewrite, scorecard)
  - V7: Headless pure-Python AST guard (zero PySide6 / ui imports)
"""

from __future__ import annotations

import ast
import io
import time
from pathlib import Path
from unittest.mock import patch

import pymupdf
from PIL import Image

from exporters.format_writers import render_structured_document
from services.background_job_runner import BackgroundJobRunner
from services.first_time_right_gate import (
    audit_diagram_and_image_parity,
    audit_unicode_searchability,
    auto_heal_flagged_pages,
    build_first_time_right_scorecard,
    evaluate_page_first_time_right,
)
from services.indic_model_orchestrator import run_indic_core_refinement_pass

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_pdf_with_images(img_count: int = 2) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text(pymupdf.Point(50, 60), "Chapter 1: System Architecture 2026", fontsize=12)
    for i in range(img_count):
        im = Image.new("RGB", (80, 60), (40 + i * 60, 110, 200))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        y0 = 100 + i * 90
        page.insert_image(pymupdf.Rect(50, y0, 170, y0 + 70), stream=buf.getvalue())
    out = doc.tobytes()
    doc.close()
    return out


# ---- V3: Post-Refinement Exact Artifact Rebuild ----
def test_background_runner_rebuilds_exact_artifact_after_phase_b(tmp_path: Path):
    runner = BackgroundJobRunner(store_dir=tmp_path / "store")

    raw_initial_pdf = render_structured_document(
        [{"page_number": 1, "original_text": "In 1857 this was done.", "translated_text": "1857 में यह ध्यान दिया जाना चाहिए कि यह कार्य किया गया।"}],
        output_format="pdf",
        target_lang="hin",
        doc_stem="book",
    )

    def _fake_runner(**_kwargs):
        return {
            "target_lang": "hin",
            "source_lang": "eng",
            "pages": [
                {
                    "page_number": 1,
                    "original_text": "In 1857 this important work was done.",
                    "translated_text": "1857 में यह ध्यान दिया जाना चाहिए कि यह कार्य किया गया।",
                    "alignment": "justify",
                }
            ],
            "exact_copy_artifact": raw_initial_pdf,
        }

    def _fake_refine(lb, **_kwargs):
        lb["pages"][0]["translated_text"] = "1857 में यह ऐतिहासिक और सटीक कार्य सफलतापूर्वक पूरा हुआ।"
        return {
            "grammar_changed": 1,
            "humanized_pages": 1,
            "auto_healed_pages": 0,
            "benchmark_score": 94,
            "benchmark_grade": "A+",
        }

    with patch("services.indic_model_orchestrator.run_indic_core_refinement_pass", side_effect=_fake_refine):
        jid = runner.start_job(
            tenant_id="ten_ftr",
            user_id="usr_ftr",
            original_filename="history.pdf",
            source_lang="eng",
            target_langs=["hin"],
            runner_fn=_fake_runner,
            runner_kwargs={},
            enable_core_indic_refinement=True,
        )
        for _ in range(80):
            snap = runner.get_job("ten_ftr", jid, user_id="usr_ftr")
            if snap and snap["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)

    snap = runner.get_job("ten_ftr", jid, user_id="usr_ftr")
    assert snap is not None
    assert snap["status"] == "completed"
    bundle = snap.get("result_bundle")
    assert bundle is not None
    art = bundle["exact_copy_artifact"]
    assert art.get("rebuilt_after_refinement") is True

    # Verify the rebuilt PDF actually contains the REFINED Hindi text (not pre-refinement text)
    with pymupdf.open(stream=art["bytes"], filetype="pdf") as d:
        extracted = d[0].get_text()
    assert "ऐतिहासिक" in extracted
    assert "1857" in extracted
    assert bundle["first_time_right_scorecard"]["unicode_searchable"] is True


# ---- V4: Whole-Book Coverage (Zero Silent 25-Page Cutoff) ----
def test_whole_book_refinement_covers_all_35_pages():
    pages = [
        {
            "page_number": i,
            "original_text": f"In year {1900 + i}, the scholar wrote chapter {i}.",
            "translated_text": f"वर्ष {1900 + i} में यह ध्यान दिया जाना चाहिए कि विद्वान ने अध्याय {i} लिखा।",
        }
        for i in range(1, 36)
    ]
    bundle = {"source_lang": "eng", "target_lang": "hin", "pages": pages}

    with patch("services.indic_model_orchestrator.fix_grammar_entire_book", return_value={"changed_pages": 35}), \
         patch("services.indic_model_orchestrator.auto_format_and_align_entire_book", return_value={}), \
         patch("services.indic_model_orchestrator.humanize_literary_entire_book", return_value={"polished_pages": 35}), \
         patch("services.indic_model_orchestrator.run_book_deliverable_benchmark", return_value={"overall_score": 93, "grade": "A+", "passed": True}):
        out = run_indic_core_refinement_pass(bundle)

    assert out["total_pages"] == 35
    assert out["llm_refined_pages"] == 35
    # Verify deterministic anti-calque auto-heal reached page 35 as well
    assert "गौरतलब है कि" in bundle["pages"][34]["translated_text"]


# ---- V5: Diagram & Picture Parity Audit ----
def test_diagram_and_image_parity_audit():
    src_2 = _make_pdf_with_images(2)
    out_2 = _make_pdf_with_images(2)
    out_1 = _make_pdf_with_images(1)

    ok_res = audit_diagram_and_image_parity(src_2, out_2, ext=".pdf")
    assert ok_res["checked"] is True
    assert ok_res["source_images"] == 2
    assert ok_res["output_images"] == 2
    assert ok_res["parity_ok"] is True
    assert "2 / 2" in ok_res["label"]

    bad_res = audit_diagram_and_image_parity(src_2, out_1, ext=".pdf")
    assert bad_res["parity_ok"] is False
    assert bad_res["output_images"] == 1


# ---- V6: Auto-Heal Quality Gate, Unicode Searchability & Scorecard ----
def test_auto_heal_gate_and_publication_scorecard():
    # Dropped number + MT calque fails initial check
    bad_ev = evaluate_page_first_time_right(
        "In 1947, India gained independence with 350 million citizens.",
        "यह ध्यान दिया जाना चाहिए कि भारत को स्वतंत्रता मिली।",
        target_lang="hin",
    )
    assert bad_ev["passed"] is False
    assert "1947" in bad_ev["metrics"]["missing_numbers"]

    pages = [
        {
            "page_number": 1,
            "original_text": "In 1947, India gained independence.",
            "translated_text": "यह ध्यान दिया जाना चाहिए कि भारत को स्वतंत्रता मिली।",
            "alignment": "justify",
        }
    ]

    def _repair(_pg, _ev):
        return "1947 में भारत ने ऐतिहासिक स्वतंत्रता प्राप्त की।"

    healed = auto_heal_flagged_pages(pages, target_lang="hin", repair_fn=_repair)
    assert healed["healed_pages"] == 1
    assert healed["passed_pages"] == 1
    assert pages[0]["auto_healed"] is True
    assert "1947" in pages[0]["translated_text"]

    # Render searchable Hindi PDF & verify scorecard
    pdf_art = render_structured_document(pages, output_format="pdf", target_lang="hin", doc_stem="india_1947")
    uni = audit_unicode_searchability(pdf_art["bytes"], target_lang="hin")
    assert uni["searchable"] is True
    assert uni["replacement_chars"] == 0

    card = build_first_time_right_scorecard(
        {"target_lang": "hin", "pages": pages, "exact_copy_artifact": pdf_art},
        target_lang="hin",
    )
    assert card["unicode_searchable"] is True
    assert card["auto_healed_pages"] == 1
    assert card["overall_score"] >= 85.0
    assert card["overall_grade"] in ("A+", "A")


# ---- V7: Headless AST Guard ----
def test_first_time_right_gate_is_headless_pure_python():
    src = (REPO_ROOT / "services" / "first_time_right_gate.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("PySide6")
                assert alias.name != "ui" and not alias.name.startswith("ui.")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("PySide6")
            assert node.module != "ui" and not node.module.startswith("ui.")
