"""
tests/test_photo_exact_outcome_and_journey.py
---------------------------------------------
100% offline verification that:
  1. Standalone photo inputs (.jpg/.png) NEVER get whited out into text-only PDFs.
  2. resolve_job_download_bytes() returns exact_bytes (.jpg), original_image_bytes,
     and a photo-embedded PDF (never text-only).
  3. Step 4 Final Outcome Hub & Step 5 Closed Receipt display side-by-side Original vs
     Translated Photo previews and the primary 'Download Translated Photo (JPG)' button.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

from exporters.universal_exact_exporter import export_exact_image_copy
from services.durable_job_store import DurableJobStore
from services.library_history_orchestrator import resolve_job_download_bytes
from web.guided_outcome_workspace import render_guided_outcome_workspace


def _make_colored_photo_jpeg(color=(30, 110, 200), size=(320, 200)) -> bytes:
    im = Image.new("RGB", size, color)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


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
        self._p.downloads.append((label, kwargs.get("file_name"), kwargs.get("mime")))
        return False

    def image(self, data, **kwargs):
        self._p.images.append(kwargs.get("caption", ""))

    def caption(self, text: str):
        self._p.captions.append(text)

    def markdown(self, text: str, **kwargs):
        self._p.markdowns.append(text)


class _FakeSt:
    def __init__(self):
        self.session_state: Dict[str, Any] = {}
        self.buttons: List[str] = []
        self.downloads: List[Any] = []
        self.images: List[str] = []
        self.captions: List[str] = []
        self.markdowns: List[str] = []

    def container(self, **kwargs):
        return _FakeCol(self)

    def columns(self, spec):
        n = len(spec) if isinstance(spec, (list, tuple)) else int(spec)
        return [_FakeCol(self) for _ in range(n)]

    def markdown(self, text: str, **kwargs):
        self.markdowns.append(text)

    def info(self, text: str):
        pass

    def warning(self, text: str):
        pass

    def error(self, text: str):
        pass

    def success(self, text: str):
        pass

    def caption(self, text: str):
        self.captions.append(text)

    def image(self, data, **kwargs):
        self.images.append(kwargs.get("caption", ""))

    def button(self, label: str, **kwargs):
        self.buttons.append(label)
        return False

    def download_button(self, label: str, **kwargs):
        self.downloads.append((label, kwargs.get("file_name"), kwargs.get("mime")))
        return False

    def rerun(self):
        pass


def test_export_exact_image_copy_preserves_photo_pixels_when_no_ocr_boxes():
    photo_bytes = _make_colored_photo_jpeg(color=(30, 110, 200), size=(320, 200))
    res = export_exact_image_copy(
        photo_bytes,
        ext=".jpg",
        translate_texts_fn=lambda xs: [f"हिन्दी: {x}" for x in xs],
        translated_pages=[{"page_number": 1, "translated_text": "यह एक सुंदर तस्वीर है।"}],
        source_lang="eng",
        target_lang="hin",
        doc_stem="PHOTO-2026-05-26-16-27-28",
        ocr_boxes_fn=lambda _img, _lang: [],
    )
    assert res["format_ext"] == ".jpg"
    assert res["mime"] == "image/jpeg"
    assert res["preserved_original_format"] is True

    out_im = Image.open(io.BytesIO(res["bytes"])).convert("RGB")
    # Original colored photo pixels at (160, 100) MUST still be blue (NOT whited out!)
    r, g, b = out_im.getpixel((160, 100))
    assert b > 170 and r < 60, f"Photo was whited out! pixel={(r, g, b)}"
    # Caption strip was appended cleanly below original 200px height
    assert out_im.size[1] > 200


def test_resolve_job_download_bytes_preserves_jpg_and_original_photo(tmp_path: Path):
    orig_photo = tmp_path / "PHOTO-2026-05-26-16-27-28.jpg"
    trans_photo = tmp_path / "PHOTO-2026-05-26-16-27-28_EN-to-HI_EXACT-DRAFT.jpg"
    orig_bytes = _make_colored_photo_jpeg(color=(20, 140, 80))
    trans_bytes = _make_colored_photo_jpeg(color=(20, 140, 80), size=(320, 260))
    orig_photo.write_bytes(orig_bytes)
    trans_photo.write_bytes(trans_bytes)

    job_rec = {
        "id": "job_photo_1",
        "original_filename": "PHOTO-2026-05-26-16-27-28.jpg",
        "input_payload_path": str(orig_photo),
        "final_output_path": str(trans_photo),
    }
    resolved = resolve_job_download_bytes(job_rec)
    assert resolved["exact_bytes"] == trans_bytes
    assert resolved["exact_ext"] == ".jpg"
    assert resolved["exact_mime"] == "image/jpeg"
    assert resolved["original_image_bytes"] == orig_bytes
    assert resolved["pdf_bytes"] is not None and resolved["pdf_bytes"].startswith(b"%PDF")


def test_guided_outcome_hub_renders_side_by_side_photo_and_jpg_download(tmp_path: Path):
    store = DurableJobStore(db_path=tmp_path / "jobs.db", artifacts_root=tmp_path / "artifacts")
    job, _ = store.create_or_get_job(
        user_id="admin",
        tenant_id="ten_1",
        original_filename="PHOTO-2026-05-26-16-27-28.jpg",
        job_id="job_photo_ui",
    )
    job = store.approve_review_and_set_outcome(
        job["id"], approved_by="admin", skipped_ai_polish=True, expected_user_id="admin", expected_tenant_id="ten_1"
    )
    orig_bytes = _make_colored_photo_jpeg(color=(20, 140, 80))
    trans_bytes = _make_colored_photo_jpeg(color=(20, 140, 80), size=(320, 260))

    fake_st = _FakeSt()
    render_guided_outcome_workspace(
        fake_st,
        job_record=job,
        durable_store=store,
        user_id="admin",
        tenant_id="ten_1",
        exact_bytes=trans_bytes,
        exact_filename="PHOTO-2026-05-26-16-27-28_EN-to-HI_EXACT-DRAFT.jpg",
        exact_ext=".jpg",
        exact_mime="image/jpeg",
        original_image_bytes=orig_bytes,
    )
    assert len(fake_st.images) == 2
    assert any("Download Translated Photo (JPG)" in lbl for lbl, _, _ in fake_st.downloads)
