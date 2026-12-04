"""
tests/test_phase17_themed_animated_books.py
-------------------------------------------
Phase 17 automated verification for:
1. Headless import guard (zero PySide6 / ui.* imports).
2. Automatic input-book theme extraction (warm manuscript, dark edition, modern colored editorial).
3. Beautiful themed PDF generation (exact page count, 0 graphic collisions, native PDF 1.7 `/Trans`).
4. 100% offline animated HTML5 flipbook (multi-language switcher, 3D animations, RTL, XSS-safe).
5. End-to-end `publish_multilang_documents` with `themed_pdf`, `animated_html`, and `zip`.
"""

from __future__ import annotations

import builtins
import sys
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Any

import pymupdf
import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from exporters.themed_book_exporter import (
    build_animated_flipbook_html,
    build_themed_pdf,
    extract_book_theme,
)
from services.storage_manager import StorageManager
from services.tenant_context import create_verified_context_issuer
import web_app


def _make_themed_input_pdf(
    *,
    bg_rgb=(0.98, 0.95, 0.88),
    accent_rgb=(0.65, 0.18, 0.16),
    text_rgb=(0.12, 0.10, 0.08),
    fontname="tiro",
    pages: int = 2,
) -> bytes:
    doc = pymupdf.open()
    for i in range(pages):
        p = doc.new_page(width=595, height=842)
        p.draw_rect(p.rect, color=bg_rgb, fill=bg_rgb, width=0)
        # Accent banner & vector chart obstacle
        p.draw_rect(pymupdf.Rect(45, 50, 550, 72), color=accent_rgb, fill=accent_rgb, width=0)
        p.insert_text((50, 110), f"Chapter {i + 1}: Book Theme Sample", fontsize=16, fontname=fontname, color=accent_rgb)
        p.insert_textbox(
            pymupdf.Rect(50, 140, 540, 340),
            "This sample book page demonstrates automatic color and typography theme extraction "
            "alongside deterministic graphic-aware text reflow.",
            fontsize=11,
            fontname=fontname,
            color=text_rgb,
        )
        p.draw_rect(pymupdf.Rect(330, 180, 520, 290), color=accent_rgb, fill=(0.92, 0.88, 0.85), width=1.2)
    data = doc.tobytes()
    doc.close()
    return data


def test_01_headless_guard_zero_pyside6_and_ui(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def _blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "PySide6" or name.startswith("PySide6.") or name == "ui" or name.startswith("ui."):
            raise ImportError(f"Blocked forbidden GUI import: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)
    src = Path(_REPO_ROOT, "exporters", "themed_book_exporter.py").read_text(encoding="utf-8")
    assert "import PySide6" not in src and "from PySide6" not in src
    assert "from ui." not in src and "import ui." not in src


def test_02_extract_book_theme_variants() -> None:
    # 1. Warm parchment manuscript
    warm_pdf = _make_themed_input_pdf(bg_rgb=(0.97, 0.93, 0.84), accent_rgb=(0.55, 0.22, 0.14), fontname="tiro")
    t_warm = extract_book_theme(warm_pdf)
    assert t_warm["theme_id"] == "warm_manuscript"
    assert t_warm["is_dark"] is False
    assert t_warm["pdf_transition_style"] == "Fade"
    assert t_warm["animation_style"] == "book-curl"

    # 2. Dark edition book
    dark_pdf = _make_themed_input_pdf(bg_rgb=(0.08, 0.10, 0.14), accent_rgb=(0.25, 0.62, 0.96), text_rgb=(0.95, 0.95, 0.95), fontname="helv")
    t_dark = extract_book_theme(dark_pdf)
    assert t_dark["theme_id"] == "dark_edition"
    assert t_dark["is_dark"] is True
    assert t_dark["pdf_transition_style"] == "Dissolve"
    assert t_dark["animation_style"] == "cinema-dissolve"

    # 3. Modern editorial with emerald accent on crisp white
    mod_pdf = _make_themed_input_pdf(bg_rgb=(1.0, 1.0, 1.0), accent_rgb=(0.08, 0.56, 0.36), fontname="helv")
    t_mod = extract_book_theme(mod_pdf)
    assert t_mod["theme_id"] == "modern_editorial"
    assert t_mod["pdf_transition_style"] == "Push"
    assert t_mod["accent_hex"].startswith("#")


def test_03_build_themed_pdf_exact_pages_transitions_and_zero_collisions() -> None:
    src_pdf = _make_themed_input_pdf(bg_rgb=(1.0, 1.0, 1.0), accent_rgb=(0.15, 0.35, 0.68), fontname="helv", pages=3)
    translated_pages = [
        {"page_number": 1, "translated_text": "Chapter 1 translated text with clean theme formatting."},
        {"page_number": 2, "translated_text": "Chapter 2 translated text preserving exact layout and margins."},
        {"page_number": 3, "translated_text": "Chapter 3 final summary with zero graphic overlap."},
    ]

    res = build_themed_pdf(
        src_pdf,
        translated_pages,
        target_lang="spa",
        book_title="Hospitality Operations Manual",
        language_label="Spanish",
    )
    assert res["input_page_count"] == 3
    assert res["page_count"] == 3
    assert res["collision_count"] == 0
    assert res["total_graphic_overlap_area"] == 0.0
    assert res["pdf_bytes"][:5] == b"%PDF-"

    # Verify native PDF 1.7 /Trans transition dictionary is embedded on every page
    with pymupdf.open(stream=res["pdf_bytes"], filetype="pdf") as out_doc:
        assert len(out_doc) == 3
        for p in out_doc:
            trans_val = out_doc.xref_get_key(p.xref, "Trans")
            assert trans_val[0] == "dict"
            assert "/Type/Trans" in trans_val[1].replace(" ", "")


def test_04_build_animated_flipbook_html_multilang_rtl_and_xss_safe() -> None:
    theme = extract_book_theme(_make_themed_input_pdf())
    res = build_animated_flipbook_html(
        {
            "hin": [
                {"page_number": 1, "original_text": "Welcome to hotel.", "translated_text": "होटल में आपका स्वागत है।"},
                {"page_number": 2, "original_text": "Safe </script><img src=x onerror=alert(1)>", "translated_text": "सुरक्षित पाठ।"},
            ],
            "urd": [
                {"page_number": 1, "original_text": "Welcome to hotel.", "translated_text": "ہوٹل میں خوش آمدید۔"},
            ],
        },
        book_title="Front Office <Guide>",
        theme=theme,
        language_labels={"hin": "Hindi (हिन्दी)", "urd": "Urdu (اردو)"},
        default_lang="hin",
    )
    html_str = res["html"]
    assert res["page_count"] == 2
    assert set(res["languages"]) == {"hin", "urd"}
    # Offline self-contained: no external CDN links
    assert "http://" not in html_str and "https://" not in html_str
    # Theme CSS variables + 3D page-turn animation keyframes present
    assert f"--accent: {theme['accent_hex']}" in html_str
    assert "@keyframes turnNextCurl" in html_str
    assert '"rtl": true' in html_str
    # XSS breakout prevented
    assert "</script><img" not in html_str
    assert "&lt;Guide&gt;" in html_str


def test_05_publish_multilang_documents_themed_pdf_and_animated_html(tmp_path: Path) -> None:
    issuer = create_verified_context_issuer("test_phase17")
    ctx = issuer.issue(tenant_id="ten_theme", user_id="usr_theme", job_id="job_theme_root")
    storage = StorageManager(base_dir=tmp_path / "storage")

    src_pdf_path = tmp_path / "source_book.pdf"
    src_pdf_path.write_bytes(_make_themed_input_pdf(pages=2))

    multi_bundle = {
        "doc_stem": "hotel_ops",
        "book_context": "hotel_ops_book",
        "target_langs": ["hin", "tam"],
        "languages": {
            "hin": {
                "job_id": "job_hin_1",
                "input_pdf_path": str(src_pdf_path),
                "proofreading_complete": True,
                "page_count": 2,
                "export_pages_dict": {
                    "1": {"original_text": "Welcome.", "translated_text": "स्वागत है।"},
                    "2": {"original_text": "Front office.", "translated_text": "फ्रंट ऑफिस विभाग।"},
                },
            },
            "tam": {
                "job_id": "job_tam_1",
                "input_pdf_path": str(src_pdf_path),
                "proofreading_complete": True,
                "page_count": 2,
                "export_pages_dict": {
                    "1": {"original_text": "Welcome.", "translated_text": "வணக்கம்."},
                    "2": {"original_text": "Front office.", "translated_text": "முன் அலுவலகம்."},
                },
            },
        },
    }

    pub = web_app.publish_multilang_documents(
        multi_bundle,
        export_formats=["themed_pdf", "animated_html", "zip"],
        target_langs=["hin", "tam"],
        save_to_book_folder=True,
        book_context="hotel_ops_book",
        ctx=ctx,
        storage_manager=storage,
    )

    assert pub["book_theme"] is not None
    assert pub["animated_book_artifact"] is not None
    assert pub["animated_book_artifact"]["filename"].endswith("_animated_book.html")
    assert "themed_pdf" in pub["per_language"]["hin"]
    assert "animated_html" in pub["per_language"]["hin"]
    assert "themed_pdf" in pub["per_language"]["tam"]
    assert "animated_html" in pub["per_language"]["tam"]

    # Confirm ZIP contains themed PDFs + per-language & unified animated HTML books
    assert pub["zip_artifact"] is not None
    with zipfile.ZipFile(BytesIO(pub["zip_artifact"]["bytes"]), "r") as zf:
        names = set(zf.namelist())
        assert any(n.endswith("hotel_ops_hin_themed.pdf") for n in names)
        assert any(n.endswith("hotel_ops_tam_themed.pdf") for n in names)
        assert any(n.endswith("hotel_ops_animated_book.html") for n in names)


def test_06_anti_oom_decoding_config_and_torchvision_abi_check(tmp_path: Path) -> None:
    from services.self_healer import check_torchvision_abi
    from translation.indictrans2_translator import IndicTrans2Translator

    tr = IndicTrans2Translator(models_root=tmp_path / "models")
    assert 1 <= tr._num_beams <= 5
    assert 1 <= tr._batch_size <= 8
    tr.configure_decoding(num_beams=1, batch_size=2)
    assert tr._num_beams == 1
    assert tr._batch_size == 2

    abi = check_torchvision_abi()
    assert "ok" in abi and "status" in abi and "remediation" in abi


def test_07_persistent_workflow_stepper_and_language_telemetry() -> None:
    from services.background_job_runner import BackgroundJobRunner

    html_run = web_app.build_workflow_stepper_html(
        stage_num=2,
        status="running",
        source_lang="eng",
        target_langs=["hin", "tam"],
        language_status={"hin": "running", "tam": "pending"},
    )
    assert "Parse / OCR" in html_run
    assert "Convert Language" in html_run
    assert "Proofread &amp; Publish" in html_run
    assert "Hindi" in html_run and "Tamil" in html_run

    runner = BackgroundJobRunner()

    class _Ev:
        def __init__(self, frac: float, msg: str, stage_num: int, page_number: int = 1) -> None:
            self.kind = "progress"
            self.fraction = frac
            self.message = msg
            self.stage_num = stage_num
            self.stage_total = 5
            self.completed = page_number
            self.total = 2
            self.page_number = page_number
            self.original_text = "Hello"
            self.translated_text = "नमस्ते"

    def _fake_runner(event_cb=None, **_kwargs):
        if event_cb:
            event_cb(_Ev(0.3, "Language 1 of 2: Hindi — Stage 2 of 5: Language Conversion", 2, 1))
            event_cb(_Ev(0.7, "Language 2 of 2: Tamil — Stage 2 of 5: Language Conversion", 2, 2))
        return {"target_langs": ["hin", "tam"], "languages": {"hin": {"pages": []}, "tam": {"pages": []}}}

    jid = runner.start_job(
        tenant_id="ten_vis",
        user_id="usr_vis",
        original_filename="book.pdf",
        source_lang="eng",
        target_langs=["hin", "tam"],
        runner_fn=_fake_runner,
    )
    assert runner.wait_for_job("ten_vis", jid, timeout=5.0) is True
    done = runner.get_job("ten_vis", jid)
    assert done is not None
    assert done["status"] == "completed"
    assert done["stage_num"] == 6
    assert done["language_status"] == {"hin": "done", "tam": "done"}
    assert len(done["recent_events"]) >= 2
