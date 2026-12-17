"""
The Step 4/5 Outcome Hub and My History -> Bring to Book Library MUST rebuild the final PDF
through ONE shared helper that finds the original source under every known job key.
(Previously History read only `source_file_path` and the Hub only `input_payload_path`, so the
same job produced an exact picture-preserving copy on one button and a plain PDF on the other.)
"""

from __future__ import annotations

import ast
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
WEB_APP = ROOT / "web_app.py"


def _load_helper():
    src = WEB_APP.read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "render_job_final_pdf_from_pages")
    mod = ast.Module(body=[fn], type_ignores=[])
    from typing import Any, Dict, List

    from exporters.format_writers import render_structured_document
    from exporters.universal_exact_exporter import build_universal_exact_copy

    ns = {
        "Any": Any, "Dict": Dict, "List": List, "Path": Path,
        "build_universal_exact_copy": build_universal_exact_copy,
        "render_structured_document": render_structured_document,
    }
    exec(compile(mod, str(WEB_APP), "exec"), ns)
    return ns["render_job_final_pdf_from_pages"]


def _src_pdf(tmp_path: Path) -> Path:
    doc = pymupdf.open()
    pg = doc.new_page(width=400, height=300)
    pg.insert_textbox(pymupdf.Rect(30, 30, 370, 120), "Front office welcomes guests.")
    p = tmp_path / "book.pdf"
    doc.save(str(p))
    doc.close()
    return p


def test_only_one_shared_rebuild_door_in_web_app():
    src = WEB_APP.read_text(encoding="utf-8")
    # 1 call inside the helper + 1 live-pipeline producer call = 2 total
    assert src.count("build_universal_exact_copy(") == 2
    assert src.count("render_job_final_pdf_from_pages(") >= 3  # def + Hub + History


def test_both_job_key_shapes_produce_exact_copy(tmp_path):
    helper = _load_helper()
    src = _src_pdf(tmp_path)
    pages = [{"page_number": 1, "translated_text": "फ्रंट ऑफिस अतिथियों का स्वागत करता है।"}]
    for key in ("input_payload_path", "source_file_path", "local_file_path"):
        res = helper(
            {key: str(src), "original_filename": "book.pdf", "source_lang": "eng"},
            pages, target_lang="hin", tenant_id="t1", translate_images=False,
        )
        assert res.get("preserved_original_format") is True, key
        assert "EXACT-DRAFT" in res["filename"], key
        with pymupdf.open(stream=res["bytes"], filetype="pdf") as out:
            assert "फ्रंट ऑफिस" in out[0].get_text("text"), key
