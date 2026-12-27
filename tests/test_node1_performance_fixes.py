"""
tests/test_node1_performance_fixes.py
-------------------------------------
Regression tests for the Node 1 slowdown fixes:
  1. `convert_saved_book_file` uses standard-named sibling `*_editable.json` via
     `_saved_text_of_pdf` instead of falling back to slow `extract_pdf_pages_structured`.
  2. `_extract_page_images` skips expensive `page.get_image_info(xrefs=True)` on
     image-free pages (`page.get_images(full=False)` is empty), while still
     extracting images on pages that contain them.
  3. Importing `services.gpu_ephemeral_orchestrator` and `scripts.run_gpu_orphan_watchdog`
     does NOT load `torch` or `translation`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_convert_saved_book_file_uses_standard_named_sibling_json(tmp_path: Path):
    import pytest

    pymupdf = pytest.importorskip("pymupdf")
    from services.file_naming import build_standard_output_filename
    from services.local_document_loader import convert_saved_book_file
    from services.storage_manager import StorageManager
    from services.tenant_context import TenantJobContext

    storage_root = tmp_path / "storage"
    sm = StorageManager(base_dir=storage_root)
    ctx = TenantJobContext(tenant_id="ten_perf", user_id="usr_perf", job_id="job_perf")
    book_dir = storage_root / "tenants" / "ten_perf" / "books" / "1_Sample_Book" / "hin"
    book_dir.mkdir(parents=True, exist_ok=True)

    pdf_name = build_standard_output_filename(
        "1_Sample_Book",
        source_lang="eng",
        target_lang="hin",
        stage="EXACT-DRAFT",
        version=1,
        date_str="20261226",
    )
    pdf_path = book_dir / pdf_name
    doc = pymupdf.open()
    doc.new_page(width=595, height=842)
    doc.new_page(width=595, height=842)
    doc.save(str(pdf_path))
    doc.close()

    sib_json = book_dir / "1_Sample_Book_hin_editable.json"
    sib_json.write_text(
        json.dumps(
            {
                "doc_stem": "1_Sample_Book",
                "source_lang": "eng",
                "target_lang": "hin",
                "pages": [
                    {"page_number": 1, "original_text": "Page one.", "translated_text": "पृष्ठ एक।"},
                    {"page_number": 2, "original_text": "Page two.", "translated_text": "पृष्ठ दो।"},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    with patch(
        "services.local_document_loader.extract_pdf_pages_structured",
        side_effect=AssertionError("must not re-parse PDF when standard sibling editable JSON exists"),
    ):
        res = convert_saved_book_file(pdf_path, "docx", ctx=ctx, storage_manager=sm)

    assert res["filename"].endswith(".docx")
    assert len(res["bytes"]) > 100


def test_extract_page_images_skips_get_image_info_when_no_images():
    import pytest

    pytest.importorskip("pymupdf")
    from services.document_model import _extract_page_images

    class _Rect:
        width = 595.0
        height = 842.0

    class _EmptyPage:
        rect = _Rect()

        def get_images(self, full=False):
            return []

        def get_image_info(self, xrefs=True):
            raise AssertionError("get_image_info must not be called on image-free pages")

    class _ImagePage:
        rect = _Rect()

        def __init__(self):
            self.info_called = False

        def get_images(self, full=False):
            return [(7, 0, 100, 100, 8, "DeviceRGB", "", "Im0", "DCTDecode")]

        def get_image_info(self, xrefs=True):
            self.info_called = True
            return [{"xref": 7, "bbox": (50.0, 100.0, 250.0, 300.0)}]

    class _FakeDoc:
        def __init__(self, page):
            self._page = page

        def __getitem__(self, idx):
            return self._page

        def extract_image(self, xref):
            return {"image": b"\xff\xd8\xff\xe0fakejpeg", "ext": "jpeg"}

    assert _extract_page_images(_FakeDoc(_EmptyPage()), 0, byte_budget=[100_000]) == []

    img_page = _ImagePage()
    found = _extract_page_images(_FakeDoc(img_page), 0, byte_budget=[100_000])
    assert img_page.info_called is True
    assert len(found) == 1
    assert found[0]["ext"] == "jpg"


def test_watchdog_imports_do_not_load_torch_or_translation():
    code = (
        "import sys; sys.path.insert(0, '.'); "
        "import services.gpu_ephemeral_orchestrator; "
        "import scripts.run_gpu_orphan_watchdog; "
        "assert 'torch' not in sys.modules, 'torch must not be imported by watchdog'; "
        "assert 'translation' not in sys.modules, 'translation must not be imported by watchdog'; "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout!r} stderr={proc.stderr!r}"
    assert "OK" in proc.stdout
