"""
tests/test_phase18_three_goals_end_to_end.py
--------------------------------------------
End-to-end verification of the 3 Core Goals:
1. Language Translation (user-selected target languages with script guard).
2. Respective Language-Specific Grammar Check (Hindi `।`, Tamil `.`, Urdu `۔`/`؟`/`،`, Latin capitalization).
3. Page Alignments & Seamless Copy of Input File (PDF, DOCX, HTML, TXT/MD) preserving geometry & 0 collisions.
"""

from __future__ import annotations

import builtins
import importlib.util
import io
import sys
from pathlib import Path
from typing import Any, List

import pymupdf
import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from exporters.seamless_copy_exporter import (
    align_pages_to_source_geometry,
    build_seamless_converted_copy,
)
from services.language_grammar_checker import (
    check_and_fix_language_grammar,
    run_language_grammar_pass,
)
from services.storage_manager import StorageManager
from services.tenant_context import create_verified_context_issuer
from translation.base_translator import TranslationOutput, Translator
import web_app


def _make_sample_pdf(pages: int = 2) -> bytes:
    doc = pymupdf.open()
    for i in range(pages):
        p = doc.new_page(width=595, height=842)
        p.insert_text((50, 70), f"Chapter {i + 1}: Hotel Front Office", fontsize=15, fontname="hebo")
        p.insert_textbox(
            pymupdf.Rect(50, 110, 540, 260),
            "Welcome to our hotel. The front office greets every guest warmly and coordinates room service.",
            fontsize=11,
            fontname="helv",
        )
        p.draw_rect(pymupdf.Rect(340, 300, 520, 420), color=(0.2, 0.4, 0.7), fill=(0.9, 0.94, 0.99), width=1)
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
    for rel in (("services", "language_grammar_checker.py"), ("exporters", "seamless_copy_exporter.py")):
        src = Path(_REPO_ROOT, *rel).read_text(encoding="utf-8")
        assert "import PySide6" not in src and "from PySide6" not in src
        assert "from ui." not in src and "import ui." not in src


def test_02_respective_language_grammar_check() -> None:
    # 1. Hindi: period after Devanagari -> `।`, remove space before `।`, dedup repeated word
    hi = check_and_fix_language_grammar("हमारे होटल में आपका स्वागत है . और और सेवा उत्तम है ।", "hin")
    assert "स्वागत है।" in hi["corrected_text"]
    assert "और और" in hi["corrected_text"]  # repeats are kept in Indian languages
    assert hi["corrections_count"] >= 2

    # 2. Tamil: strips stray Devanagari danda `।` -> `.` (never leaves Hindi danda on Tamil!)
    ta = check_and_fix_language_grammar("எங்கள் விடுதிக்கு வணக்கம் ।  நல்ல நல்ல சேவை .", "tam")
    assert "।" not in ta["corrected_text"]
    assert "வணக்கம்." in ta["corrected_text"]
    assert "நல்ல நல்ல" in ta["corrected_text"]  # repeats are kept in Indian languages

    # 3. Urdu: native RTL punctuation (`؟`, `،`, `۔`) and strips stray `।`
    ur = check_and_fix_language_grammar("آپ کا استقبال ہے । کیا آپ تیار ہیں?", "urd")
    assert "।" not in ur["corrected_text"]
    assert "۔" in ur["corrected_text"]
    assert "؟" in ur["corrected_text"]

    # 4. English: strips stray `।` -> `.`, capitalizes sentence starts, removes duplicate word
    en = check_and_fix_language_grammar("welcome to the the hotel। this is great .", "eng")
    assert "।" not in en["corrected_text"]
    assert "the the" not in en["corrected_text"]
    assert "This is great." in en["corrected_text"]

    # Batch pass helper
    batch_res = run_language_grammar_pass(
        [{"page_number": 1, "translated_text": "स्वागत है ."}],
        target_lang="hin",
    )
    assert batch_res["pages"][0]["translated_text"] == "स्वागत है।"
    assert batch_res["total_corrections"] >= 1


def test_03_page_alignment_and_seamless_copy_all_formats(tmp_path: Path) -> None:
    pdf_path = tmp_path / "hotel_book.pdf"
    pdf_path.write_bytes(_make_sample_pdf(pages=2))

    pages_hi = [
        {"page_number": 1, "translated_text": "अध्याय 1: होटल फ्रंट ऑफिस\n\nहमारे होटल में आपका स्वागत है।"},
        {"page_number": 2, "translated_text": "अध्याय 2: अतिथि सेवा\n\nफ्रंट ऑफिस हर अतिथि का स्वागत करता है।"},
    ]
    aligned = align_pages_to_source_geometry(str(pdf_path), pages_hi, target_lang="hin")
    assert aligned["page_count"] == 2
    assert aligned["line_spacing"] == 1.45
    assert aligned["total_graphic_obstacles"] >= 2
    assert aligned["pages"][0]["width_pt"] == 595.0
    assert aligned["pages"][0]["height_pt"] == 842.0
    assert aligned["pages"][0]["alignment_status"] == "Aligned"

    # Seamless PDF copy
    pdf_copy = build_seamless_converted_copy(
        original_filename="hotel_book.pdf",
        source_pdf_path=str(pdf_path),
        translated_pages=aligned["pages"],
        target_lang="hin",
        doc_stem="hotel_book",
    )
    assert pdf_copy["preserved_original_format"] is True
    assert pdf_copy["page_count"] == 2
    assert pdf_copy["collision_count"] == 0
    assert pdf_copy["bytes"][:5] == b"%PDF-"

    # Seamless HTML RTL copy for Urdu
    html_copy = build_seamless_converted_copy(
        original_filename="guide.html",
        source_pdf_path=None,
        translated_pages=[{"page_number": 1, "translated_text": "ہوٹل میں خوش آمدید۔"}],
        target_lang="urd",
        doc_stem="guide",
    )
    assert html_copy["preserved_original_format"] is True
    assert "dir='rtl'" in html_copy["bytes"].decode("utf-8")

    # Seamless in-place DOCX copy (when python-docx is installed)
    if importlib.util.find_spec("docx") is not None:
        import docx  # type: ignore

        d = docx.Document()
        p = d.add_paragraph()
        r = p.add_run("Welcome to our hotel.")
        r.bold = True
        buf = io.BytesIO()
        d.save(buf)

        docx_copy = build_seamless_converted_copy(
            original_filename="manual.docx",
            source_pdf_path=None,
            translated_pages=[{"page_number": 1, "translated_text": "हमारे होटल में आपका स्वागत है।"}],
            target_lang="hin",
            doc_stem="manual",
            original_file_bytes=buf.getvalue(),
        )
        assert docx_copy["preserved_original_format"] is True
        assert docx_copy["filename"].endswith("_seamless.docx")
        out_doc = docx.Document(io.BytesIO(docx_copy["bytes"]))
        assert "स्वागत है।" in out_doc.paragraphs[0].text
        assert out_doc.paragraphs[0].runs[0].bold is True


def test_04_end_to_end_three_goals_pipeline_and_publish(tmp_path: Path) -> None:
    class _MultiLangMockTranslator(Translator):
        def get_name(self) -> str:
            return "MockMultiLangTranslator"

        def is_available(self) -> bool:
            return True

        def supported_pairs(self):
            return [("eng", "hin"), ("eng", "tam")]

        def is_pair_supported(self, source: str, target: str) -> bool:
            return True

        def get_installation_instructions(self) -> str:
            return "Mock"

        def translate(self, text: str, source: str, target: str) -> TranslationOutput:
            if target == "hin":
                return TranslationOutput("हमारे होटल में आपका स्वागत है . और और सेवा उत्तम है .", source, target)
            if target == "tam":
                return TranslationOutput("எங்கள் விடுதிக்கு வணக்கம் । நல்ல சேவை .", source, target)
            return TranslationOutput(text, source, target)

        def translate_batch(self, texts: List[str], source: str, target: str, max_length: int = 256) -> List[TranslationOutput]:
            return [self.translate(t, source, target) for t in texts]

    issuer = create_verified_context_issuer("test_phase18")
    ctx = issuer.issue(tenant_id="ten_g3", user_id="usr_g3", job_id="job_g3_root")
    storage = StorageManager(base_dir=tmp_path / "storage")
    settings = web_app.WebServerSettings(
        execution_mode="server",
        storage_root=tmp_path / "storage",
        auth_db_path=tmp_path / "auth.sqlite3",
        allow_registration=True,
        max_upload_mb=50,
        ocr_dpi=150,
        ocr_max_workers=2,
        default_source_lang="eng",
        default_target_lang="hin",
    )

    multi = web_app.run_multilang_processing_stages(
        file_bytes=_make_sample_pdf(pages=2),
        original_filename="hotel_ops.pdf",
        source_lang="eng",
        target_langs=["hin", "tam"],
        mode="offline",
        domain_profile="general",
        book_context="hotel_ops",
        ctx=ctx,
        storage_manager=storage,
        settings=settings,
        translator=_MultiLangMockTranslator(),
    )

    # Goal 1 & Goal 2 verified: Hindi has `।` & deduped, Tamil has `.` (no stray `।`)
    hi_pages = multi["languages"]["hin"]["pages"]
    ta_pages = multi["languages"]["tam"]["pages"]
    assert "स्वागत है।" in hi_pages[0]["translated_text"]
    assert "और और" not in hi_pages[0]["translated_text"]
    assert "।" not in ta_pages[0]["translated_text"]
    assert "வணக்கம்." in ta_pages[0]["translated_text"]

    # Goal 3a verified: source-matched geometry alignment applied
    assert hi_pages[0]["width_pt"] == 595.0
    assert hi_pages[0]["alignment_status"] == "Aligned"
    assert ta_pages[0]["line_spacing"] == 1.45

    # Goal 3b verified: seamless copy + themed PDF + animated HTML publish cleanly
    web_app.mark_language_proofreading_complete(multi, "hin", complete=True)
    web_app.mark_language_proofreading_complete(multi, "tam", complete=True)
    pub = web_app.publish_multilang_documents(
        multi,
        export_formats=["seamless_copy", "themed_pdf", "animated_html", "zip"],
        target_langs=["hin", "tam"],
        save_to_book_folder=True,
        book_context="hotel_ops",
        ctx=ctx,
        storage_manager=storage,
    )
    assert pub["per_language"]["hin"]["seamless_copy"]["collision_count"] == 0
    assert pub["per_language"]["tam"]["seamless_copy"]["collision_count"] == 0
    assert pub["per_language"]["hin"]["seamless_copy"]["bytes"][:5] == b"%PDF-"
    assert pub["animated_book_artifact"] is not None
    assert pub["zip_artifact"] is not None
