"""
tests/test_client_5_issues_regressions.py
-----------------------------------------
End-to-end regression suite reproducing all 6 client/live H100 issues:
  1. Recently Converted Books duplicate entries, "Converted" language badge on 2-letter ISO tags,
     double-suffixed _EXACT-DRAFT filenames, and root-vs-lang subfolder saves.
  2. My History duplicate multi-language parent/child/superseded cards & in-place resume hydration.
  3. Multi-language (Hindi + Telugu) hydration into Page Editing Studio & Step 4 Outcome Hub download.
  4. PDF -> Word conversion mojibake (`ýǰజz...`) when `/ActualText` is stripped by external converters.
  5. Direct `.docx` tofu boxes (`□□□□` on Latin acronyms like mRNA/CBC/RNA), vanished mixed-block/top
     headings, and collapsed numbered list items (`1.\nRegulation...`).
  6. Pipeline Settings manual model override persistence (Sidebar <-> Preflight <-> Resume <-> Variant
     names) + Page 1 already-translated Devanagari pass-through guard.
"""

from __future__ import annotations

import io
import json
import os
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pymupdf
import pytest


# ---------------------------------------------------------------------------
# Issue 1: Book Library Spotlight, Stem Normalization, Double-Suffix & Lang Dir
# ---------------------------------------------------------------------------

def test_issue1_stem_slug_and_recent_spotlight_dedup(tmp_path: Path) -> None:
    from services.book_library_spotlight import build_recent_converted_books_feed
    from services.file_naming import build_standard_output_filename, sanitize_title_slug
    from services.storage_manager import sanitize_stem

    # 1a. "1. Advanced Genetic Analysis" must not produce double underscores `1__Advanced...`
    assert sanitize_stem("1. Advanced Genetic Analysis") == "1_Advanced_Genetic_Analysis"

    # 1b. Re-saving an already-exported standard filename must strip the old export tail
    already_exported = "1-Advanced-Genetic-Analysis_EN-to-HI_EXACT-DRAFT_20261218_v1.pdf"
    rebuilt_name = build_standard_output_filename(
        already_exported,
        source_lang="eng",
        target_lang="hin",
        stage="EXACT-DRAFT",
        ext="pdf",
        date_str="20261218",
        version=1,
    )
    assert rebuilt_name == "1-Advanced-Genetic-Analysis_EN-to-HI_EXACT-DRAFT_20261218_v1.pdf"
    assert "EXACT-DRAFT-20261218" not in sanitize_title_slug(already_exported)

    # 1c. Simulate the exact 7 live H100 files across 3 split folders
    b1 = tmp_path / "books" / "1._Advanced_Genetic_Analysis" / "hin"
    b2 = tmp_path / "books" / "1_Advanced_Genetic_Analysis"
    b2_hi = b2 / "hin"
    b2_te = b2 / "tel"
    b3 = tmp_path / "books" / "1__Advanced_Genetic_Analysis"
    for d in (b1, b2, b2_hi, b2_te, b3):
        d.mkdir(parents=True, exist_ok=True)

    now = time.time()
    f_old_hi = b1 / "1-Advanced-Genetic-Analysis_EN-to-HI_EXACT-DRAFT_20261218_v1.pdf"
    f_double_hi = b3 / "1-Advanced-Genetic-Analysis-EN-To-HI-EXACT-DRAFT-20261218-V_EN-to-HI_EXACT-DRAFT_20261218_v1.pdf"
    f_root_hi = b2 / "1-Advanced-Genetic-Analysis_EN-to-HI_EXACT-DRAFT_20261218_v1.pdf"
    f_sub_hi = b2_hi / "1-Advanced-Genetic-Analysis_EN-to-HI_EXACT-DRAFT_20261218_v1.pdf"
    f_te_pdf = b2_te / "1_Advanced_Genetic_Analysis_tel_seamless.pdf"
    f_te_docx = b2_te / "1-Advanced-Genetic-Analysis_EN-to-TE_PROOFREAD_20261218_v1.docx"
    f_te_xlsx = b2_te / "1-Advanced-Genetic-Analysis_EN-to-TE_BILINGUAL-QA_20261218_v1.xlsx"

    for idx, fp in enumerate((f_old_hi, f_double_hi, f_sub_hi, f_root_hi, f_te_pdf, f_te_docx, f_te_xlsx)):
        fp.write_bytes(b"%PDF-1.4 dummy" if fp.suffix == ".pdf" else b"PK dummy")
        ts = now - (100 - idx * 5)
        os.utime(fp, (ts, ts))

    grouped = {
        "1._Advanced_Genetic_Analysis": [f_old_hi],
        "1_Advanced_Genetic_Analysis": [f_root_hi, f_sub_hi, f_te_pdf, f_te_docx, f_te_xlsx],
        "1__Advanced_Genetic_Analysis": [f_double_hi],
    }
    feed = build_recent_converted_books_feed(grouped, now_ts=now, limit=12)

    # Every item must resolve a real language label (never generic "Converted")
    assert all(it["lang_label"] != "Converted" for it in feed), [it["lang_label"] for it in feed]
    hi_pdfs = [it for it in feed if it["lang_code"] == "hin" and it["ext"] == ".pdf"]
    assert len(hi_pdfs) == 1, f"Expected 1 canonical Hindi PDF in spotlight, got {len(hi_pdfs)}: {hi_pdfs}"
    # Auxiliary BILINGUAL-QA .xlsx sidecar must not clutter spotlight when primary PDF/DOCX exists
    assert not any("BILINGUAL-QA" in it["filename"] and it["ext"] == ".xlsx" for it in feed)


def test_issue1_save_editor_bundle_writes_into_target_lang_subfolder(tmp_path: Path) -> None:
    from services.local_document_loader import save_editor_bundle_to_book_folder
    from services.storage_manager import StorageManager
    from services.tenant_context import TenantJobContext

    sm = StorageManager(base_dir=tmp_path)
    ctx = TenantJobContext.from_verified_auth(tenant_id="ten_demo", user_id="usr_demo", job_id="job_save_1")
    book_root = tmp_path / "tenants" / "ten_demo" / "books" / "1_Advanced_Genetic_Analysis"
    (book_root / "hin").mkdir(parents=True, exist_ok=True)
    stale_root_copy = book_root / "1-Advanced-Genetic-Analysis_EN-to-HI_EXACT-DRAFT_20261217_v1.txt"
    stale_root_copy.write_text("old draft", encoding="utf-8")

    bundle = {
        "job_id": "job_save_1",
        "doc_stem": "1_Advanced_Genetic_Analysis",
        "book_context": "1. Advanced Genetic Analysis",
        "source_lang": "eng",
        "target_lang": "hin",
        "proofreading_complete": True,
        "pages": [{"page_number": 1, "original_text": "Hello", "translated_text": "नमस्ते"}],
    }
    res = save_editor_bundle_to_book_folder(
        bundle,
        book_context="1. Advanced Genetic Analysis",
        export_format="txt",
        ctx=ctx,
        storage_manager=sm,
        replace_latest=True,
    )
    saved_p = Path(res["saved_path"])
    assert saved_p.parent.name == "hin"
    assert saved_p.parent.parent.name == "1_Advanced_Genetic_Analysis"
    assert not stale_root_copy.exists(), "Legacy root-folder duplicate should be cleaned when replace_latest=True"


# ---------------------------------------------------------------------------
# Issue 2: My History Multi-Language Parent/Child Dedup & Superseded Filtering
# ---------------------------------------------------------------------------

def test_issue2_history_collapses_multilang_parent_and_superseded_runs() -> None:
    from services.history_recovery import enrich_history_jobs

    # Simulate exact live H100 state for `1. Advances in Biochemistry.pdf`:
    # Old run job_579e71515c174258 was superseded ("Re-launched as live job job_d3e1d70e"),
    # leaving old `_hin` (completed) and `_tel` (interrupted) in auth_db, while new run
    # `job_d3e1d70eb6d94279` has parent durable row + `_hin` and `_tel` in auth_db.
    auth_jobs = [
        {
            "id": "job_d3e1d70eb6d94279_tel",
            "original_filename": "1. Advances in Biochemistry.pdf",
            "source_lang": "eng",
            "target_lang": "tel",
            "status": "running",
            "page_count": 288,
            "mode": "offline",
            "created_at": "2026-12-18T08:17:46+00:00",
        },
        {
            "id": "job_d3e1d70eb6d94279_hin",
            "original_filename": "1. Advances in Biochemistry.pdf",
            "source_lang": "eng",
            "target_lang": "hin",
            "status": "completed",
            "page_count": 288,
            "mode": "offline",
            "created_at": "2026-12-18T08:16:50+00:00",
        },
        {
            "id": "job_579e71515c174258_tel",
            "original_filename": "1. Advances in Biochemistry.pdf",
            "source_lang": "eng",
            "target_lang": "tel",
            "status": "interrupted",
            "error_message": "Recovered after unexpected restart",
            "page_count": 0,
            "mode": "offline",
            "created_at": "2026-12-18T08:09:25+00:00",
        },
        {
            "id": "job_579e71515c174258_hin",
            "original_filename": "1. Advances in Biochemistry.pdf",
            "source_lang": "eng",
            "target_lang": "hin",
            "status": "completed",
            "page_count": 288,
            "mode": "offline",
            "created_at": "2026-12-18T07:46:42+00:00",
        },
    ]
    durable_jobs = [
        {
            "id": "job_d3e1d70eb6d94279",
            "original_filename": "1. Advances in Biochemistry.pdf",
            "status": "RUNNING",
            "total_units": 288,
            "completed_units": 140,
            "current_stage_label": "Language 2 of 2: Telugu — Stage 2",
            "checkpoint_data": {"target_langs": ["hin", "tel"]},
            "updated_at": "2026-12-18T08:20:00+00:00",
        },
        {
            "id": "job_579e71515c174258",
            "original_filename": "1. Advances in Biochemistry.pdf",
            "status": "STOPPED",
            "total_units": 288,
            "completed_units": 117,
            "current_stage_label": "Re-launched as live job job_d3e1d70e",
            "checkpoint_data": {"target_langs": ["hin", "tel"]},
            "updated_at": "2026-12-18T08:16:46+00:00",
        },
    ]

    enriched = enrich_history_jobs(auth_jobs, durable_jobs=durable_jobs)
    ids = [r["id"] for r in enriched]
    # Parent `job_d3e1d70eb6d94279` must NOT appear as an extra 3rd card alongside its _hin/_tel children,
    # and superseded `job_579e71515c174258*` rows must be excluded so 0 ghost ACTION_REQUIRED cards appear!
    assert "job_d3e1d70eb6d94279" not in ids
    assert not any(i.startswith("job_579e71515c174258") for i in ids), f"Superseded rows leaked: {ids}"
    assert set(ids) == {"job_d3e1d70eb6d94279_tel", "job_d3e1d70eb6d94279_hin"}


# ---------------------------------------------------------------------------
# Issue 3: Multi-Language Hydration & Step 4 Outcome Hub Language Resolution
# ---------------------------------------------------------------------------

def test_issue3_resolve_job_download_bytes_supports_selected_lang(tmp_path: Path) -> None:
    from services.library_history_orchestrator import resolve_job_download_bytes
    from services.storage_manager import StorageManager
    from services.tenant_context import TenantJobContext

    sm = StorageManager(base_dir=tmp_path)
    ctx = TenantJobContext.from_verified_auth(tenant_id="ten_ml", user_id="usr_ml", job_id="job_ml_1")
    b_root = tmp_path / "tenants" / "ten_ml" / "books" / "My_Bio_Book"
    (b_root / "hin").mkdir(parents=True, exist_ok=True)
    (b_root / "tel").mkdir(parents=True, exist_ok=True)

    hi_pdf = b_root / "hin" / "My-Bio-Book_EN-to-HI_EXACT-DRAFT_20261218_v1.pdf"
    te_pdf = b_root / "tel" / "My-Bio-Book_EN-to-TE_EXACT-DRAFT_20261218_v1.pdf"
    hi_pdf.write_bytes(b"%PDF-1.4 HINDI_BYTES")
    te_pdf.write_bytes(b"%PDF-1.4 TELUGU_BYTES")

    job_rec = {
        "id": "job_ml_1",
        "original_filename": "My_Bio_Book.pdf",
        "checkpoint_data": {
            "book_context": "My_Bio_Book",
            "target_langs": ["hin", "tel"],
            "released_languages": {
                "hin": {"path": str(hi_pdf), "filename": hi_pdf.name},
                "tel": {"path": str(te_pdf), "filename": te_pdf.name},
            },
        },
    }

    res_hi = resolve_job_download_bytes(job_rec, ctx=ctx, storage_manager=sm, selected_lang="hin")
    res_te = resolve_job_download_bytes(job_rec, ctx=ctx, storage_manager=sm, selected_lang="tel")
    assert res_hi["pdf_bytes"] == b"%PDF-1.4 HINDI_BYTES"
    assert res_te["pdf_bytes"] == b"%PDF-1.4 TELUGU_BYTES"
    assert "EN-to-TE" in res_te["exact_filename"]


# ---------------------------------------------------------------------------
# Issue 4: Klingua PDF -> Word Conversion Mojibake (`ýǰజz` Without /ActualText)
# ---------------------------------------------------------------------------

def test_issue4_pdf_indic_text_extracts_clean_unicode_without_actualtext() -> None:
    from exporters.layout_math import _stamp_htmlbox_with_exact_unicode

    tel_sample = "ఫ్యూజన్ జన్యువులు, ఉత్పరివర్తనలు మరియు DNA cancer. Fluorescence పరిశోధనలు."
    doc = pymupdf.open()
    pg = doc.new_page(width=595, height=842)
    ok = _stamp_htmlbox_with_exact_unicode(
        pg,
        pymupdf.Rect(50, 60, 520, 180),
        f'<div dir="ltr">{tel_sample}</div>',
        "div { font-family: sans-serif; font-size: 12pt; line-height: 1.35; }",
        tel_sample,
        target_lang="tel",
    )
    assert ok is True
    pdf_bytes = doc.tobytes(garbage=3, deflate=True)
    doc.close()

    # Strip EVERY /ActualText tag (simulating Microsoft Word / external PDF-to-Word converter)
    d2 = pymupdf.open("pdf", pdf_bytes)
    p2 = d2[0]
    for x in p2.get_xobjects():
        s = d2.xref_stream(x[0])
        if s:
            s2 = re.sub(rb"/Span\s*<<\s*/ActualText[^>]*>>\s*BDC", b"", s).replace(b"EMC", b"")
            d2.update_stream(x[0], s2)
    for cx in p2.get_contents():
        s = d2.xref_stream(cx)
        if s:
            s2 = re.sub(rb"/Span\s*<<\s*/ActualText[^>]*>>\s*BDC", b"", s).replace(b"EMC", b"")
            d2.update_stream(cx, s2)

    extracted = d2[0].get_text("text")
    d2.close()

    for bad_ch in ("ý", "ǰ", "ǫ", "Ɍ", "\ufffd"):
        assert bad_ch not in extracted, f"Mojibake {bad_ch!r} leaked into /ToUnicode stream: {extracted!r}"
    assert "ఫ్యూజన్" in extracted
    assert "ఉత్పరివర్తనలు" in extracted
    assert " మరియు DNA cancer." in " ".join(extracted.split())
    assert "Fluorescence" in extracted


# ---------------------------------------------------------------------------
# Issue 5: Direct `.docx` Tofu Boxes (`□□□`), Vanished Titles & Numbered Lists
# ---------------------------------------------------------------------------

def test_issue5_docx_splits_latin_runs_and_preserves_headings_and_numbered_lists() -> None:
    from exporters.format_writers import write_structured_docx
    from extractors.block_preparer import BlockPreparer
    from services.document_model import build_structured_pages

    # 5a. Build a source PDF matching live H100 Page 39 & Page 40 patterns:
    #     - Top chapter title (`y1 < 65`, large bold 15pt)
    #     - Detached numbered list `1.\nRegulation...`, `2.\nPrevention...`
    #     - Mixed bold heading + regular paragraph inside near proximity
    src_doc = pymupdf.open()
    sp = src_doc.new_page(width=595, height=842)
    sp.insert_text(pymupdf.Point(54, 48), "Chemogenomics Approaches", fontsize=15, fontname="hebo")
    sp.insert_text(
        pymupdf.Point(54, 90),
        "The 5' cap has 4 main functions:",
        fontsize=11,
        fontname="helv",
    )
    sp.insert_text(pymupdf.Point(54, 110), "1.", fontsize=11, fontname="helv")
    sp.insert_text(pymupdf.Point(72, 110), "Regulation of nuclear export.", fontsize=11, fontname="helv")
    sp.insert_text(pymupdf.Point(54, 128), "2.", fontsize=11, fontname="helv")
    sp.insert_text(pymupdf.Point(72, 128), "Prevention of degradation by exonucleases.", fontsize=11, fontname="helv")

    prepared = BlockPreparer(src_doc).prepare_page(sp, page_number=1)
    src_doc.close()

    translatable_texts = [b.text for b in prepared if b.is_translatable]
    assert any("Chemogenomics Approaches" in t for t in translatable_texts), (
        f"Top chapter title was wrongly marked non-translatable: {[b.to_dict() for b in prepared]}"
    )
    list_blocks = [b for b in prepared if b.type == "bullet_item"]
    assert len(list_blocks) == 2, f"Expected 2 distinct numbered list items, got: {[b.to_dict() for b in prepared]}"

    # 5b. Render structured Hindi DOCX with mixed Hindi + Latin acronyms (mRNA, CBC, RNA, DNA)
    pages = [
        {
            "page_number": 1,
            "translated_text": (
                "रसायन आनुवंशिकी दृष्टिकोण\n\n"
                "5' कैप के मुख्य कार्य हैं:\n"
                "1. परमाणु निर्यात का विनियमन।\n"
                "2. एक्सोन्यूक्लियसेज द्वारा mRNA क्षरण की रोकथाम।\n\n"
                "यह यूकेरियोट्स में mRNA के अर्ध-जीवन को बढ़ाता है और CBC तथा RNA कॉम्प्लेक्स DNA से जुड़ते हैं।"
            ),
        }
    ]
    structured = build_structured_pages(pages, target_lang="hin", include_images=False)
    blk_types = [b["type"] for b in structured[0]["blocks"]]
    assert "heading" in blk_types, f"Heading vanished from structured blocks: {structured[0]['blocks']}"
    assert blk_types.count("list_item") == 2, f"Numbered list items collapsed: {structured[0]['blocks']}"

    docx_bytes = write_structured_docx(structured, target_lang="hin", book_title="Chemogenomics")
    with zipfile.ZipFile(io.BytesIO(docx_bytes)) as zf:
        xml_str = zf.read("word/document.xml").decode("utf-8")

    # Every <w:rFonts> must never assign an Indic-only font to w:ascii / w:hAnsi!
    root = ET.fromstring(xml_str)
    w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    for rf in root.iter(f"{{{w_ns}}}rFonts"):
        ascii_font = rf.attrib.get(f"{{{w_ns}}}ascii", "")
        hansi_font = rf.attrib.get(f"{{{w_ns}}}hAnsi", "")
        assert "Devanagari" not in ascii_font and "Telugu" not in ascii_font, (
            f"Indic-only font {ascii_font!r} bound to w:ascii causes □□□□ tofu boxes on Latin acronyms!"
        )
        assert "Devanagari" not in hansi_font and "Telugu" not in hansi_font


# ---------------------------------------------------------------------------
# Issue 6: Pipeline Settings Manual Model Override & Already-Hindi Page 1 Guard
# ---------------------------------------------------------------------------

def test_issue6_model_override_variant_names_and_already_hindi_passthrough(tmp_path: Path) -> None:
    from services.translation_models import build_translator_for_selection
    from translation.translation_pipeline import GlossaryManager, ConsistencyMemory, translate_units_batch

    # 6a. Distinct IndicTrans2 variants (`indictrans2`, `indictrans2_1b`, `indictrans2_1b_ct2`)
    #     must instantiate distinct translators with their own models_root and clear variant names
    for sub in ("indictrans2", "indictrans2-1b", "indictrans2-ct2"):
        (tmp_path / sub / "en-indic").mkdir(parents=True, exist_ok=True)
    tr_200m = build_translator_for_selection("indictrans2", models_root=tmp_path)
    tr_1b = build_translator_for_selection("indictrans2_1b", models_root=tmp_path)
    tr_ct2 = build_translator_for_selection("indictrans2_1b_ct2", models_root=tmp_path)

    assert tr_200m is not tr_1b
    assert Path(getattr(tr_200m, "models_root")).name == "indictrans2"
    assert Path(getattr(tr_1b, "models_root")).name == "indictrans2-1b"
    assert Path(getattr(tr_ct2, "models_root")).name == "indictrans2-ct2"
    assert tr_200m.get_name() != tr_1b.get_name()

    # 6b. Already-Hindi Page 1 units fed into an `eng -> hin` run whose English tokenizer
    #     would otherwise return `""` must pass through verbatim without empty-output crash!
    class _StrictLatinOnlyStubTranslator:
        def get_name(self) -> str:
            return "StubEnIndic"

        def translate_batch(self, texts, source="eng", target="hin", **kw):
            from translation.base_translator import TranslationOutput
            outs = []
            for t in texts:
                # Simulates IndicTrans2 en-indic returning "" on pure Devanagari input
                if any("\u0900" <= ch <= "\u097F" for ch in t) and not any("A" <= ch <= "z" for ch in t):
                    outs.append(TranslationOutput(translated_text="", engine_name="StubEnIndic"))
                else:
                    outs.append(TranslationOutput(translated_text="अनुवादित पाठ", engine_name="StubEnIndic"))
            return outs

    units = [
        {
            "unit_id": "p1_u1",
            "page": 1,
            "block_type": "heading",
            "bbox": [51.1, 296.0, 560.9, 314.0],
            "font_size": 18.0,
            "is_bold": False,
            "alignment": "left",
            "english_text": "कोशिका जीवविज्ञान और आणविक जीवविज्ञान में आनुवंशिक विश्लेषण का",
            "is_translatable": True,
        },
        {
            "unit_id": "p1_u2",
            "page": 1,
            "block_type": "heading",
            "bbox": [271.3, 318.0, 340.7, 336.0],
            "font_size": 18.0,
            "is_bold": False,
            "alignment": "center",
            "english_text": "विश्वकोश",
            "is_translatable": True,
        },
    ]
    gm = GlossaryManager(domain_profile="general")
    cm = ConsistencyMemory(glossary_manager=gm, source_lang="eng", target_lang="hin")
    out_units = translate_units_batch(
        units=units,
        page_number=1,
        translator=_StrictLatinOnlyStubTranslator(),
        glossary_manager=gm,
        consistency_memory=cm,
        post_editor=None,
        source_lang="eng",
        target_lang="hin",
    )
    assert "कोशिका जीवविज्ञान" in out_units[0]["translated_text"]
    assert "विश्वकोश" in out_units[1]["translated_text"]


def test_issue2_and_6_in_place_resume_preserves_same_job_id_and_selected_model(tmp_path: Path) -> None:
    from services.durable_job_store import DurableJobStore

    store = DurableJobStore(db_path=tmp_path / "durable_jobs.db", artifacts_root=tmp_path / "durable_artifacts")
    row1, created1 = store.create_or_get_job(
        user_id="usr_1",
        tenant_id="ten_1",
        original_filename="1. Advances in Biochemistry.pdf",
        job_id="job_same_card_1",
        total_units=288,
        input_bytes=b"%PDF-1.4 SAMPLE",
        checkpoint_data={
            "source_lang": "eng",
            "target_langs": ["hin", "tel"],
            "book_context": "Advances_in_Biochemistry",
            "selected_model_id": "indictrans2_1b",
            "released_languages": {"hin": {"path": "/tmp/hin.pdf"}},
        },
    )
    assert created1 is True
    assert row1["id"] == "job_same_card_1"

    store.update_job_progress("job_same_card_1", status="INTERRUPTED", completed_units=117)

    # Resuming in-place on the SAME job_id must succeed without UNIQUE constraint crash,
    # keep 1 single row in durable_jobs.db, and preserve `released_languages` + `selected_model_id`!
    row2, created2 = store.create_or_get_job(
        user_id="usr_1",
        tenant_id="ten_1",
        original_filename="1. Advances in Biochemistry.pdf",
        job_id="job_same_card_1",
        total_units=288,
        checkpoint_data={
            "source_lang": "eng",
            "target_langs": ["hin", "tel"],
            "book_context": "Advances_in_Biochemistry",
            "selected_model_id": "indictrans2_1b",
        },
    )
    assert created2 is True
    assert row2["id"] == "job_same_card_1"
    assert row2["status"] == "QUEUED"
    assert row2["checkpoint_data"]["selected_model_id"] == "indictrans2_1b"
    assert "hin" in row2["checkpoint_data"]["released_languages"]
    assert len(store.list_jobs_for_user(user_id="usr_1", tenant_id="ten_1")) == 1


def test_step3_hydrated_multi_bundle_has_page_count_doc_stem_and_exact_artifact(tmp_path: Path) -> None:
    from web_app import normalize_hydrated_multi_bundle

    books_root = tmp_path / "books"
    hi_dir = books_root / "1_Advanced_Genetic_Analysis" / "hin"
    hi_dir.mkdir(parents=True, exist_ok=True)
    hi_pdf = hi_dir / "1-Advanced-Genetic-Analysis_EN-to-HI_EXACT-DRAFT_20261219_v1.pdf"
    hi_pdf.write_bytes(b"%PDF-1.4 SAMPLE_HI_PDF")

    langs_map = {
        "hin": {
            "pages": [
                {"page_number": 1, "original_text": "Page 1", "translated_text": "पृष्ठ 1"},
                {"page_number": 2, "original_text": "Page 2", "translated_text": "पृष्ठ 2"},
            ],
            "book_context": "1_Advanced_Genetic_Analysis",
        }
    }
    mb = normalize_hydrated_multi_bundle(
        original_filename="1. Advanced Genetic Analysis.pdf",
        source_lang="eng",
        languages=langs_map,
        book_context="1_Advanced_Genetic_Analysis",
        books_root=books_root,
    )
    # Must NEVER raise KeyError('page_count') or KeyError('doc_stem') in Step 3 / Step 4!
    assert mb["page_count"] == 2
    assert mb["doc_stem"] == "1_Advanced_Genetic_Analysis"
    assert mb["book_context"] == "1_Advanced_Genetic_Analysis"
    assert mb["original_filename"] == "1. Advanced Genetic Analysis.pdf"
    assert mb["target_langs"] == ["hin"]
    # Hydrated language bundle must also auto-attach on-disk exact_copy_artifact so Step 3 Download appears!
    eart = mb["languages"]["hin"].get("exact_copy_artifact")
    assert isinstance(eart, dict)
    assert eart["path"] == str(hi_pdf)
    assert eart["format_ext"] == ".pdf"
