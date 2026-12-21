from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from config.language_profiles import (
    LANGUAGE_PROFILES,
    count_target_script_chars,
    get_language_profile,
)
from config.languages import SUPPORTED_LANGUAGES
from ocr.tesseract_engine import TesseractEngine
from services.publishing_pipeline import (
    build_literary_rewrite_prompt,
    run_literary_copy_editor_pass,
)
from services.terminology_store import TerminologyStore
from services.translation_qa_engine import (
    QA_AUTHORSHIP_DISCLAIMER,
    QA_ERROR_CATEGORIES,
    apply_qa_issue_decision,
    auto_fix_safe_qa_issues,
    run_translation_qa_audit,
)


def test_all_13_language_profiles_complete() -> None:
    assert set(SUPPORTED_LANGUAGES.keys()) == set(LANGUAGE_PROFILES.keys())
    for code in SUPPORTED_LANGUAGES:
        prof = get_language_profile(code)
        assert prof.code == code
        assert prof.unicode_ranges
        assert prof.grammar_checklist.strip()
        assert prof.sentence_terminator in (".", "।", "۔")
    assert get_language_profile("urd").is_rtl is True
    assert get_language_profile("hin").is_rtl is False
    assert get_language_profile("hi").code == "hin"
    assert get_language_profile("te").code == "tel"

    in_ur, fg_ur = count_target_script_chars("یہ ایک مستند اردو جملہ ہے۔", "urd")
    assert in_ur > 10 and fg_ur == 0
    in_te, fg_te = count_target_script_chars("ఇది ఒక English sentence inside Telugu", "tel")
    assert in_te >= 4 and fg_te >= 15


def test_bilingual_pass2_sends_source_and_draft_and_locks_human_pages() -> None:
    seen_prompts = []

    def _fake_llm(payload):
        sys_m = payload["messages"][0]["content"]
        usr_m = payload["messages"][1]["content"]
        seen_prompts.append((sys_m, usr_m))
        if "తెలుగు" in sys_m or "Telugu" in sys_m:
            return "ఆమె 1995 లో విశ్వవిద్యాలయం నుండి పట్టభద్రురాలైంది."
        return "वह 1995 में विश्वविद्यालय से स्नातक हुईं।"

    pages = [
        {
            "page_number": 1,
            "original_text": "She graduated from the university in 1995.",
            "translated_text": "वह 1995 में विश्वविद्यालय से स्नातक हुआ था।",
        },
        {
            "page_number": 2,
            "original_text": "Human locked source.",
            "translated_text": "मानव द्वारा लॉक किया गया पाठ।",
            "is_human_locked": True,
        },
    ]
    res = run_literary_copy_editor_pass(
        pages,
        source_lang="eng",
        target_lang="hin",
        mode="all_pages",
        glossary={"University": "विश्वविद्यालय"},
        transport_fn=_fake_llm,
    )
    assert res["polished_pages"] == 1
    assert res["pages"][0]["translated_text"] == "वह 1995 में विश्वविद्यालय से स्नातक हुईं।"
    # Human-locked page must remain completely untouched
    assert res["pages"][1]["translated_text"] == "मानव द्वारा लॉक किया गया पाठ।"
    assert len(seen_prompts) == 1
    sys_p, usr_p = seen_prompts[0]
    assert "University => विश्वविद्यालय" in sys_p
    assert "<source_text>" in usr_p and "She graduated from the university in 1995." in usr_p
    assert "<draft_translation>" in usr_p

    # Telugu uses Telugu profile checklist
    te_prompt = build_literary_rewrite_prompt("tel", source_lang="eng")
    assert "Telugu" in te_prompt and "ASCII period" in te_prompt


def test_bilingual_pass2_flags_failed_and_unsafe_chunks_manual_review() -> None:
    def _corrupt_num_llm(_payload):
        return "वह 1999 में विश्वविद्यालय से स्नातक हुईं।"  # 1995 -> 1999 mismatch!

    pages = [
        {
            "page_number": 1,
            "original_text": "She graduated in 1995 with 42 honors.",
            "translated_text": "वह 1995 में 42 सम्मानों के साथ स्नातक हुईं।",
        }
    ]
    res = run_literary_copy_editor_pass(
        pages,
        source_lang="eng",
        target_lang="hin",
        mode="all_pages",
        transport_fn=_corrupt_num_llm,
    )
    assert res["safety_rejected"] == 1
    assert res["pages"][0]["needs_manual_review"] is True
    assert "1995" in res["pages"][0]["translated_text"]
    assert 1 in res["manual_review_needed_pages"]


def test_qa_engine_detects_all_categories_and_protects_urdu_rtl() -> None:
    pages = [
        {
            "page_number": 1,
            "original_text": (
                "Grace Abbott was a Social Worker in 1905.\n\n"
                "This second paragraph contains many important historical facts and details about reform movements.\n\n"
                "• Item one\n• Item two\n• Item three\n\n"
                "Trailing fourth paragraph completely omitted from translation."
            ),
            "translated_text": (
                "ग्रेस एबॉट ने 1905 में के के साथ दिन के अंत में काम किया।\n\n"
                "दूसरा अनुच्छेद।\n\n"
                "• एक बिंदु"
            ),
        },
        {
            "page_number": 2,
            "original_text": "Jane Addams founded Hull House in 1889.",
            "translated_text": "जेन एडम्स ने 1889 में हल हाउस की स्थापना की।",
        },
        {
            "page_number": 3,
            "original_text": "Jane Addams won the Nobel Prize.",
            "translated_text": "Jane Addams ने नोबेल पुरस्कार जीता।",
        },
    ]

    def _fake_qa_llm(payload):
        if "Jane Addams" in payload["messages"][1]["content"]:
            return "[]"
        return json.dumps([
            {
                "error_category": "Mistranslation",
                "severity": "critical",
                "problem_description": "Incorrect meaning for Social Worker.",
                "suggested_correction": "ग्रेस एबॉट 1905 में एक सामाजिक कार्यकर्ता थीं।",
                "confidence_score": 0.94,
            }
        ], ensure_ascii=False)

    rep = run_translation_qa_audit(
        pages,
        source_lang="eng",
        target_lang="hin",
        glossary={"Social Worker": "सामाजिक कार्यकर्ता"},
        use_llm=True,
        transport_fn=_fake_qa_llm,
    )
    assert rep["authorship_disclaimer"] == QA_AUTHORSHIP_DISCLAIMER
    cats = {it["error_category"] for it in rep["issues"]}
    assert "Mistranslation" in cats
    assert "Missing Content" in cats
    assert "Grammar" in cats
    assert "Unnatural Translation" in cats
    assert "Terminology" in cats
    assert "Transliteration" in cats
    assert "Formatting" in cats
    for it in rep["issues"]:
        assert it["error_category"] in QA_ERROR_CATEGORIES
        assert 0.0 <= it["confidence_score"] <= 1.0

    # Urdu RTL text with Arabic comma & full stop must have ZERO false Spelling flags
    ur_rep = run_translation_qa_audit(
        [{"page_number": 1, "original_text": "He was a great scholar, and writer.", "translated_text": "وہ ایک عظیم عالم، اور مصنف تھے۔"}],
        source_lang="eng",
        target_lang="urd",
    )
    assert not [i for i in ur_rep["issues"] if i["error_category"] == "Spelling"]

    # Telugu with stray Arabic comma MUST flag Spelling and suggest clean fix
    te_rep = run_translation_qa_audit(
        [{"page_number": 1, "original_text": "She read, and wrote.", "translated_text": "ఆమె చదివింది، మరియు రాసింది।"}],
        source_lang="eng",
        target_lang="tel",
    )
    te_sp = [i for i in te_rep["issues"] if i["error_category"] == "Spelling"]
    assert len(te_sp) >= 1
    assert any("," in i["suggested_correction"] for i in te_sp)

    # Approve / Reject / Auto-fix respect is_human_locked
    bundle = {"target_lang": "tel", "pages": [{"page_number": 1, "original_text": "She read, and wrote.", "translated_text": "ఆమె చదివింది، మరియు రాసింది।"}]}
    fx = auto_fix_safe_qa_issues(bundle, te_rep)
    assert fx["applied"] >= 1
    assert "،" not in bundle["pages"][0]["translated_text"]

    # Human lock protects page from subsequent auto-fix
    bundle_locked = {"target_lang": "tel", "pages": [{"page_number": 1, "original_text": "She read, and wrote.", "translated_text": "ఆమె చదివింది، మరియు రాసింది।", "is_human_locked": True}]}
    te_rep2 = run_translation_qa_audit(bundle_locked["pages"], source_lang="eng", target_lang="tel")
    fx2 = auto_fix_safe_qa_issues(bundle_locked, te_rep2)
    assert fx2["skipped_locked"] >= 1
    assert "،" in bundle_locked["pages"][0]["translated_text"]

    dec_res = apply_qa_issue_decision(bundle_locked, te_rep2, te_rep2["issues"][0]["issue_id"], "manual_edit", manual_text="ఆమె చదివి, రాసింది.")
    assert dec_res["ok"] is True
    assert bundle_locked["pages"][0]["is_human_locked"] is True
    assert bundle_locked["pages"][0]["translated_text"] == "ఆమె చదివి, రాసింది."


def test_terminology_store_multilang_and_tenant_isolation(tmp_path: Path) -> None:
    store = TerminologyStore(tmp_path / "book_terminology.db")
    n_hi = store.seed_default_terms(tenant_id="ten_a", book_context="Book1", source_lang="eng", target_lang="hin")
    n_te = store.seed_default_terms(tenant_id="ten_a", book_context="Book1", source_lang="eng", target_lang="tel")
    assert n_hi >= 4 and n_te >= 4

    # Re-seeding never overwrites user edit
    store.upsert_term(
        tenant_id="ten_a",
        book_context="Book1",
        source_lang="eng",
        target_lang="hin",
        source_term="Social Worker",
        approved_translation="समाज सेवक",
        term_category="Academic",
        is_approved=True,
    )
    assert store.seed_default_terms(tenant_id="ten_a", book_context="Book1", source_lang="eng", target_lang="hin") == 0
    hi_gloss = store.export_approved_glossary(tenant_id="ten_a", book_context="Book1", source_lang="eng", target_lang="hin")
    te_gloss = store.export_approved_glossary(tenant_id="ten_a", book_context="Book1", source_lang="eng", target_lang="tel")
    assert hi_gloss["Social Worker"] == "समाज सेवक"
    assert te_gloss["Social Worker"] == "సామాజిక కార్యకర్త"
    # Tenant isolation
    assert store.export_approved_glossary(tenant_id="ten_b", book_context="Book1", source_lang="eng", target_lang="hin") == {}


def test_adaptive_ocr_retry_picks_higher_confidence(tmp_path: Path) -> None:
    img = Image.new("RGB", (800, 400), color="white")
    eng = TesseractEngine(oem=3, psm=3)
    calls = []

    def _fake_cli(_img, _lang, *, oem, psm, effective_temp_dir, tessdata_dir):
        calls.append((oem, psm, effective_temp_dir))
        if len(calls) == 1:
            return "noisy txt", 58.0
        return "clean accurate text", 91.5

    with (
        patch.object(eng, "is_available", return_value=True),
        patch.object(eng, "is_language_installed", return_value=True),
        patch("ocr.tesseract_engine.is_server_mode", return_value=True),
        patch.object(eng, "_run_cli_tsv", side_effect=_fake_cli),
    ):
        txt, conf = eng.recognize_with_confidence(img, language="hin", temp_dir=tmp_path)

    assert len(calls) == 2
    assert calls[0][:2] == (3, 3)
    assert calls[1][:2] == (1, 6)
    assert txt == "clean accurate text"
    assert conf == 91.5


def test_split_aligned_paragraphs_handles_single_newline_source() -> None:
    from services.translation_qa_engine import split_aligned_paragraphs
    src = "Line one\nLine two\nLine three"
    tgt = "पंक्ति एक\n\nपंक्ति दो\n\nपंक्ति तीन"
    aligned = split_aligned_paragraphs(src, tgt)
    assert len(aligned) == 1
    assert aligned[0][0] == 1
    assert "Line one" in aligned[0][1] and "पंक्ति तीन" in aligned[0][2]


def test_ai_model_critic_skips_blank_cover_pages() -> None:
    from services.book_quality_benchmark import _run_ai_model_critic

    en_prose = " ".join(["history"] * 45)
    hi_prose = " ".join(["इतिहास"] * 35)
    pages = [
        {"page_number": 1, "original_text": "", "translated_text": ""},
        {"page_number": 2, "original_text": "", "translated_text": ""},
        {"page_number": 3, "original_text": en_prose, "translated_text": hi_prose},
        {"page_number": 4, "original_text": en_prose, "translated_text": hi_prose},
        {"page_number": 5, "original_text": en_prose, "translated_text": hi_prose},
        {"page_number": 10, "original_text": "", "translated_text": ""},
    ]
    reports = [
        {"page_number": 1, "page_score": 0},
        {"page_number": 2, "page_score": 0},
        {"page_number": 3, "page_score": 82},
        {"page_number": 4, "page_score": 78},
        {"page_number": 5, "page_score": 90},
        {"page_number": 10, "page_score": 0},
    ]
    seen_prompts = []

    def _fake_critic(payload):
        seen_prompts.append(payload["messages"][1]["content"])
        return json.dumps({
            "model_overall_score": 91,
            "human_likeness_score": 90,
            "meaning_fidelity_score": 92,
            "verdict": "Human-Grade Ready",
            "editor_summary": "Clean formal prose.",
            "flagged_notes": [],
        })

    res = _run_ai_model_critic(pages, reports, target_lang="hin", model_name="llama3.3-70b-instruct", transport_fn=_fake_critic)
    assert res["used_ai"] is True
    assert res["model_overall_score"] == 91
    assert set(res["sampled_pages"]) == {3, 4, 5}
    for blank_pg in (1, 2, 10):
        assert blank_pg not in res["sampled_pages"]
        assert f"--- PAGE {blank_pg} ---" not in seen_prompts[0]

    # Only blank pages: must NOT call LLM and must return used_ai=False
    blank_only_pages = [
        {"page_number": 1, "original_text": "", "translated_text": ""},
        {"page_number": 2, "original_text": "", "translated_text": ""},
    ]
    blank_only_reports = [{"page_number": 1, "page_score": 0}, {"page_number": 2, "page_score": 0}]
    calls = []
    res_blank = _run_ai_model_critic(
        blank_only_pages,
        blank_only_reports,
        target_lang="hin",
        model_name="llama3.3-70b-instruct",
        transport_fn=lambda p: calls.append(p) or "{}",
    )
    assert res_blank["used_ai"] is False
    assert res_blank["model_overall_score"] is None
    assert calls == []
