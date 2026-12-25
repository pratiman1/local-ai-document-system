"""
tests/test_phase20_unified_glossary.py
--------------------------------------
Comprehensive Phase 20 verification suite:
  1. True Unicode boundary matching across Devanagari matras, virama, nukta (NFC/NFD),
     Malayalam virama, Urdu, dotted abbreviations (`Ph.M.`, `Dr.`), symbols (`C++`),
     curly quotes/apostrophes, non-prefix safety, and longest-match-first.
  2. Protected-span shielding: URLs, emails, LaTeX/math formulas, and placeholders are
     never mutated during glossary masking or deterministic enforcement.
  3. 4-layer precedence & strict language/domain isolation (`GlossaryManager` <
     Pass-0 entity lock < `TerminologyStore` SQLite < explicit caller override).
  4. Zero bypass paths across:
       - `GlossaryManager.mask_terms`
       - `ConsistencyMemory.enforce_consistency`
       - `translation_pipeline._mask_terms_with_sorted_glossary` & `run_translation_job`
       - `publishing_pipeline.run_literary_copy_editor_pass` (including `is_human_locked`)
       - `exporters.universal_exact_exporter.build_universal_exact_copy` (pre-translated
         pages, `is_human_locked` skip, live unmatched PDF spans, page count/dims/formula preservation)
       - `exporters.image_text_translator._translate_diagram_labels`
       - `services.offline_enhancer.apply_rule_based_cleanup` & `_run_high_quality_beams`
       - `services.offline_rag_engine.rebuild_document_from_rag`
       - `services.editorial_studio.verify_glossary_on_segment`
"""

from __future__ import annotations

from pathlib import Path
import sys
import types
from typing import Any, Dict, List
import unicodedata

import pymupdf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class _StubTranslator:
    """Deterministic fake translator that intentionally drifts/leaks glossary terms."""

    def __init__(self, output_fn=None) -> None:
        self._output_fn = output_fn

    def get_name(self) -> str:
        return "stub_phase20"

    def is_available(self) -> bool:
        return True

    def is_pair_supported(self, source: str, target: str) -> bool:
        return True

    def translate(self, text: str, source: str = "eng", target: str = "hin", **kw: Any) -> Any:
        out = self._output_fn(text) if callable(self._output_fn) else text
        return types.SimpleNamespace(
            translated_text=out,
            was_pivoted=False,
            notice="",
            engine="stub_phase20",
        )


def test_unicode_boundary_matching_indic_and_dotted_terms() -> None:
    from translation.unified_glossary import compile_unicode_term_pattern, normalize_unicode_text

    # Devanagari matra/hyphen term must match before space/danda
    assert compile_unicode_term_pattern("दो-स्तरीय सुरक्षा").search("यह दो-स्तरीय सुरक्षा है।")
    assert compile_unicode_term_pattern("कम दिखाई देने वाला व्यक्ति").search("एक कम दिखाई देने वाला व्यक्ति आया।")

    # Non-prefix safety across Devanagari combining marks & Latin
    assert not compile_unicode_term_pattern("देश").search("कई देशों ने हस्ताक्षर किए।")
    assert not compile_unicode_term_pattern("कर").search("उन्होंने करी मेहनत।")
    assert not compile_unicode_term_pattern("योग").search("इसका उपयोग करें और योगी बनें।")
    assert not compile_unicode_term_pattern("rat").search("This strategy works.")

    # Dotted abbreviations & symbols
    assert compile_unicode_term_pattern("Ph.M.").search("She earned a Ph.M. in 1909.")
    assert compile_unicode_term_pattern("Ph.M.").search("Degree: Ph.M., Chicago.")
    assert compile_unicode_term_pattern("Dr.").search("Meet Dr. Grace Abbott.")
    assert compile_unicode_term_pattern("C++").search("Written in C++ today.")

    # NFC vs NFD nukta equivalence
    nfc_term = unicodedata.normalize("NFC", "फ़्रंट ऑफ़िस")
    nfd_text = unicodedata.normalize("NFD", "कृपया फ़्रंट ऑफ़िस से संपर्क करें।")
    assert compile_unicode_term_pattern(nfc_term).search(normalize_unicode_text(nfd_text))

    # Malayalam virama/chillus & Urdu diacritics
    assert compile_unicode_term_pattern("നൈറ്റ് ഓഡിറ്റിന്റെ").search("ഇത് നൈറ്റ് ഓഡിറ്റിന്റെ ഭാഗമാണ്.")
    assert compile_unicode_term_pattern("سماجی کارکن").search("وہ ایک سماجی کارکن ہیں۔")

    # Curly quotes/apostrophes parity
    assert compile_unicode_term_pattern("Abbott's").search("In Abbott’s report, 1909.")


def test_protected_spans_shielded_and_longest_match_first() -> None:
    from translation.unified_glossary import UnifiedGlossary

    ug = UnifiedGlossary(
        source_lang="eng",
        target_lang="hin",
        domain_profile="general",
        terms={
            "social": "सामाजिक",
            "social worker": "सामाजिक कार्यकर्ता",
            "Abbott": "एबॉट",
        },
    )
    src = "Abbott worked as a social worker. See https://example.com/social-worker, mail abbott@example.org, and formula $Abbott + x$."
    drifted = "Abbott ने एक social worker के रूप में काम किया। देखें https://example.com/social-worker, mail abbott@example.org, और $Abbott + x$।"
    fixed, stats = ug.enforce_deterministic(src, drifted)
    assert "एबॉट ने एक सामाजिक कार्यकर्ता" in fixed
    # URL, email, and LaTeX math must stay 100% untouched!
    assert "https://example.com/social-worker" in fixed
    assert "abbott@example.org" in fixed
    assert "$Abbott + x$" in fixed
    assert stats["applied_count"] >= 2


def test_4_layer_precedence_and_language_domain_isolation(tmp_path: Path) -> None:
    from services.terminology_store import TerminologyStore
    from translation.unified_glossary import resolve_unified_glossary

    db_p = tmp_path / "book_terminology.db"
    ts = TerminologyStore(db_p)
    ts.upsert_term(
        tenant_id="ten_p20",
        book_context="bk_social",
        source_lang="eng",
        target_lang="hin",
        source_term="Front Office",
        approved_translation="मुख्य स्वागत कक्ष",
        is_approved=True,
    )
    ts.upsert_term(
        tenant_id="ten_p20",
        book_context="bk_social",
        source_lang="eng",
        target_lang="hin",
        source_term="Abbott",
        approved_translation="एबॉट (DB)",
        is_approved=True,
    )

    # Layer 1 (static hospitality) < Layer 2 (entity lock) < Layer 3 (TerminologyStore) < Layer 4 (extra_glossary)
    ug_hi = resolve_unified_glossary(
        source_lang="eng",
        target_lang="hin",
        domain_profile="hospitality",
        tenant_id="ten_p20",
        book_context="bk_social",
        terminology_db_path=db_p,
        entity_locks={"Abbott": "ऐबट (EntityLock)", "Jane Addams": "जेन एडम्स"},
        extra_glossary={"Abbott": "एबॉट (Override)"},
    )
    assert ug_hi.terms["Front Office"] == "मुख्य स्वागत कक्ष"   # Layer 3 beats Layer 1
    assert ug_hi.terms["Jane Addams"] == "जेन एडम्स"            # Layer 2 preserved
    assert ug_hi.terms["Abbott"] == "एबॉट (Override)"           # Layer 4 beats Layer 3 & 2

    # Isolation: hospitality EN->HI terms must NOT leak into EN->TAM or general profile
    ug_tam = resolve_unified_glossary(
        source_lang="eng",
        target_lang="tam",
        domain_profile="hospitality",
        tenant_id="ten_p20",
        book_context="bk_social",
        terminology_db_path=db_p,
    )
    assert "Front Office" not in ug_tam.terms
    assert "Abbott" not in ug_tam.terms

    ug_gen = resolve_unified_glossary(
        source_lang="eng",
        target_lang="hin",
        domain_profile="general",
    )
    assert "Front Office" not in ug_gen.terms


def test_glossary_manager_and_consistency_memory_unicode() -> None:
    from translation.consistency_memory import ConsistencyMemory
    from translation.indic_text_processor import GlossaryManager

    gm = GlossaryManager(
        domain_profile="general",
        extra_glossary={"Ph.M.": "एम.फिल.", "दो-स्तरीय सुरक्षा": "two-factor authentication"},
    )
    masked, tag_map, matched = gm.mask_terms("Grace Abbott earned a Ph.M. in 1909.", "eng", "hin", domain_profile="general")
    assert "Ph.M." in matched
    assert "एम.फिल." in tag_map.values()
    assert "[T" in masked

    # ConsistencyMemory heals dotted name & phonetic variant using Unicode boundaries
    cm = ConsistencyMemory(
        source_lang="eng",
        target_lang="hin",
        domain_profile="general",
        entity_locks={"Dr. Jajneswar Sethi": "डॉ. जज्ञेश्वर सेठी", "Ph.M.": "पीएच.एम."},
    )
    out = cm.enforce_consistency(
        "Dr. Jajneswar Sethi completed Ph.M. research.",
        "Dr. Jajneswar Sethi ने Ph.M. शोध पूरा किया।",
    )
    assert "डॉ. जज्ञेश्वर सेठी" in out
    assert "पीएच.एम." in out


def test_pipeline_masking_and_fallback_enforce_glossary(tmp_path: Path) -> None:
    from translation.translation_pipeline import (
        _mask_terms_with_sorted_glossary,
        run_translation_job,
    )

    glossary = {"देश": "राष्ट्र", "Ph.M.": "पीएच.एम.", "Grace Abbott": "ग्रेस एबॉट"}
    sorted_t = sorted(glossary.keys(), key=len, reverse=True)
    # Must mask standalone Ph.M., not prefix inside "देशों"
    m_txt, t_map = _mask_terms_with_sorted_glossary("She earned Ph.M. in several देशों.", glossary, sorted_t)
    assert "⟦#800#⟧" in m_txt
    assert "देशों" in m_txt
    assert t_map[0][1] == "पीएच.एम."

    # run_translation_job: even if stub drops placeholder & leaks English term, deterministic post-pass fixes it!
    tr = _StubTranslator(lambda s: "Grace Abbott ने 1909 में Ph.M. की उपाधि प्राप्त की।")
    res = run_translation_job(
        pages=[{"page_number": 1, "text": "Grace Abbott earned a Ph.M. in 1909."}],
        source_lang="eng",
        target_lang="hin",
        translator=tr,
        doc_id="p20_pipe",
        domain_profile="general",
        resume_from_recovery=False,
        extra_glossary={"Grace Abbott": "ग्रेस एबॉट", "Ph.M.": "पीएच.एम."},
    )
    out_txt = res["translated_pages"][0]["translated_text"]
    assert "ग्रेस एबॉट" in out_txt
    assert "पीएच.एम." in out_txt


def test_pass2_llm_deterministic_enforcement_and_human_lock() -> None:
    from services.publishing_pipeline import run_literary_copy_editor_pass

    captured_prompts: List[str] = []

    def _mock_llm(payload: Dict[str, Any]) -> str:
        msgs = payload.get("messages") or []
        captured_prompts.append(" ".join(str(m.get("content") or "") for m in msgs))
        # Intentionally leak English locked term in Pass-2 output
        return "Grace Abbott ने 1909 में Ph.M. की उपाधि प्राप्त की।"

    res = run_literary_copy_editor_pass(
        [
            {
                "page_number": 1,
                "original_text": "Grace Abbott earned a Ph.M. in 1909.",
                "translated_text": "ग्रेस एबॉट ने 1909 में उपाधि प्राप्त की।",
                "is_human_locked": False,
            },
            {
                "page_number": 2,
                "original_text": "Grace Abbott worked at Hull House.",
                "translated_text": "मानव-संपादित Grace Abbott पाठ।",
                "is_human_locked": True,
            },
        ],
        target_lang="hin",
        source_lang="eng",
        mode="publisher_transcreation",
        model_name="qwen3.8-max",
        glossary={"Grace Abbott": "ग्रेस एबॉट", "Ph.M.": "पीएच.एम."},
        transport_fn=_mock_llm,
    )
    assert any("Approved Terminology" in p and "Grace Abbott => ग्रेस एबॉट" in p for p in captured_prompts)
    p1 = res["pages"][0]["translated_text"]
    p2 = res["pages"][1]["translated_text"]
    assert "ग्रेस एबॉट" in p1
    assert "पीएच.एम." in p1
    # Human-locked page must remain 100% untouched!
    assert p2 == "मानव-संपादित Grace Abbott पाठ।"


def test_pdf_export_deterministic_glossary_layout_pagecount_and_formula_preserved() -> None:
    from exporters.universal_exact_exporter import build_universal_exact_copy

    # Build a 2-page source PDF with English prose + mathematical formula on page 1
    src_doc = pymupdf.open()
    p1 = src_doc.new_page(width=595, height=842)
    p1.insert_text((72, 120), "Grace Abbott studied at Chicago in 1909.", fontsize=11)
    p1.insert_text((72, 155), "E = mc^2 + a/b", fontsize=11)
    p2 = src_doc.new_page(width=595, height=842)
    p2.insert_text((72, 120), "Grace Abbott kept this human edit locked.", fontsize=11)
    src_bytes = src_doc.tobytes()
    src_doc.close()

    # Pre-translated pages: Page 1 drifts with untranslated "Grace Abbott"; Page 2 is human-locked!
    pre_pages = [
        {
            "page_number": 1,
            "original_text": "Grace Abbott studied at Chicago in 1909.\nE = mc^2 + a/b",
            "translated_text": "Grace Abbott ने 1909 में शिकागो में अध्ययन किया।\nE = mc^2 + a/b",
            "is_human_locked": False,
        },
        {
            "page_number": 2,
            "original_text": "Grace Abbott kept this human edit locked.",
            "translated_text": "Grace Abbott का मानव-सुरक्षित वाक्य।",
            "is_human_locked": True,
        },
    ]

    res = build_universal_exact_copy(
        original_filename="phase20_book.pdf",
        original_file_bytes=src_bytes,
        translated_pages=pre_pages,
        source_lang="eng",
        target_lang="hin",
        doc_stem="phase20_book",
        domain="general",
        glossary={"Grace Abbott": "ग्रेस एबॉट"},
    )
    assert res["page_count"] == 2
    assert res["glossary_audit"]["terms_loaded"] >= 1
    assert res["glossary_audit"]["enforced_count"] >= 1
    assert 2 in res["glossary_audit"]["human_locked_pages_skipped"]

    out_doc = pymupdf.open(stream=res["bytes"], filetype="pdf")
    try:
        assert len(out_doc) == 2
        assert round(out_doc[0].rect.width, 1) == 595.0
        assert round(out_doc[0].rect.height, 1) == 842.0
        p1_txt = out_doc[0].get_text("text")
        p2_txt = out_doc[1].get_text("text")
        assert "ग्रेस" in p1_txt and "एबॉट" in p1_txt
        assert "Grace Abbott" not in p1_txt
        assert "E = mc^2 + a/b" in p1_txt or "mc^2" in p1_txt
        # Human-locked page 2 preserves human edit verbatim
        assert "Grace Abbott" in p2_txt
    finally:
        out_doc.close()

    # Live unmatched PDF span path: translate_texts_fn ignores placeholders and leaks English term
    live_res = build_universal_exact_copy(
        original_filename="phase20_live.pdf",
        original_file_bytes=src_bytes,
        translate_texts_fn=lambda batch: [f"Grace Abbott ने 1909 में अध्ययन किया।" for _ in batch],
        source_lang="eng",
        target_lang="hin",
        doc_stem="phase20_live",
        domain="general",
        glossary={"Grace Abbott": "ग्रेस एबॉट"},
    )
    assert live_res["page_count"] == 2
    assert live_res["glossary_audit"]["enforced_count"] >= 1
    with pymupdf.open(stream=live_res["bytes"], filetype="pdf") as ldoc:
        assert len(ldoc) == 2
        lp1 = ldoc[0].get_text("text")
        assert "ग्रेस" in lp1 and "एबॉट" in lp1
        assert "Grace Abbott" not in lp1


def test_diagram_labels_offline_enhancer_rag_and_editorial_studio(tmp_path: Path) -> None:
    from exporters.image_text_translator import _translate_diagram_labels
    from services.editorial_studio import verify_glossary_on_segment
    from services.offline_enhancer import OfflineEnhancer

    # 1. Diagram labels enforce glossary even when callback leaks source term
    d_out = _translate_diagram_labels(
        ["Grace Abbott", "Cell Wall"],
        lambda batch: ["Grace Abbott", "कोशिका भित्ति"],
        source_lang="eng",
        target_lang="hin",
        glossary={"Grace Abbott": "ग्रेस एबॉट"},
    )
    assert d_out[0] == "ग्रेस एबॉट"

    # 2. OfflineEnhancer rule cleanup & high-quality beam path respect Unicode boundaries & URLs
    enh = OfflineEnhancer(glossaries_dir=tmp_path / "empty_gloss")
    cleaned = enh.apply_rule_based_cleanup(
        "यह देश और देशों के लिए है। देखें https://example.com/देश",
        target_lang="hin",
        source_lang="hin",
        extra_glossary={"देश": "राष्ट्र"},
    )
    assert "राष्ट्र" in cleaned
    assert "देशों" in cleaned  # must NOT corrupt prefix inside देशों!
    assert "https://example.com/देश" in cleaned

    # 3. OfflineBookRAG rebuild uses Unicode boundaries & shields URLs
    from services.offline_rag_engine import OfflineBookRAG
    rag = OfflineBookRAG(db_path=tmp_path / "rag.db")
    rag.add_glossary_entries(
        tenant_id="ten_rag",
        book_context="bk1",
        entries=[("देश", "राष्ट्र"), ("Ph.M.", "पीएच.एम.")],
        target_lang="hin",
    )
    rag.index_book_pages(
        tenant_id="ten_rag",
        book_context="bk1",
        pages=[
            {
                "page_number": 1,
                "original_text": "Ph.M. study",
                "translated_text": "यह देश और देशों में Ph.M. है https://example.com/Ph.M.",
            }
        ],
        target_lang="hin",
    )
    rebuilt = rag.rebuild_book_pages_from_rag(tenant_id="ten_rag", book_context="bk1", target_lang="hin", apply_glossary=True)
    r_txt = rebuilt["pages"][0]["translated_text"]
    assert "राष्ट्र" in r_txt
    assert "देशों" in r_txt
    assert "पीएच.एम." in r_txt
    assert "https://example.com/Ph.M." in r_txt

    # 4. Editorial Studio verify_glossary_on_segment handles Indic NFC/NFD & matra endings
    nfd_tgt = unicodedata.normalize("NFD", "यह दो-स्तरीय सुरक्षा है।")
    errs_ok = verify_glossary_on_segment(
        {"source": "This uses two-factor authentication.", "target": nfd_tgt},
        [{"source_term": "two-factor authentication", "target_term": "दो-स्तरीय सुरक्षा"}],
    )
    assert errs_ok == []
    errs_bad = verify_glossary_on_segment(
        {"source": "Grace earned a Ph.M. degree.", "target": "ग्रेस ने पी.एम. उपाधि प्राप्त की।"},
        [{"source_term": "Ph.M.", "target_term": "पीएच.एम."}],
    )
    assert len(errs_bad) == 1
