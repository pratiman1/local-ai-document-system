"""
Commit 2 Regression Tests:
  1. Front-matter drop-cap rejoin (`K\\nI\\nP\\nEYA NTERNATIONAL RESS LLP` ->
     `KEYA INTERNATIONAL PRESS LLP`) and spaced publication year (`Published in India, 20 2 5`).
  2. Header/footer stripping never removes bullet lines, numbered body lines, or table rows.
  3. `(2 वोल। सेट)` -> `(2 वोल. सेट)` and `"Contd..."` -> `"जारी..."` without false truncation.
  4. IUPAC single-letter table codes (`A, C, D, E`) stay Latin inside `Code | Meaning` tables
     without masking `"A"` / `"I"` inside prose lines.
  5. Same-page second-word phonetic drift healing (`सीज़र चावेज़` + `सीज़र शावेज़`,
     `लॉस एंजिल्स` + `लॉस एंजेल्स` -> single canonical rendering).
  6. Stray Perso-Arabic punctuation (`،`, `؛`, `؟`) cleaned in Telugu/Hindi while Urdu (`urd`)
     remains 100% untouched.
  7. Bullet glyphs (`•`) excluded from `3x` repetitive sentence-starter counts.
  8. `smart_flagged` Pass-2 polish triggers on calques even when readability >= 80, AND
     auto-reverts any LLM rewrite that drops a sentence (`audit_page_sentence_parity`).
"""

from __future__ import annotations

from services.human_authenticity_gate import run_blind_human_authenticity_certification
from services.language_grammar_checker import check_and_fix_language_grammar
from services.originality_audit import detect_mt_patterns
from services.publishing_pipeline import (
    clean_ocr_and_deduplicate_pages,
    run_literary_copy_editor_pass,
)
from translation.consistency_memory import ConsistencyMemory
from translation.hindi_rules import apply_pre_editor_hindi_rules
from translation.quality_checker import looks_truncated
from translation.token_masker import mask_non_translatable_tokens, unmask_non_translatable_tokens


def test_front_matter_dropcap_spaced_year_and_protected_headers():
    pages = [
        {
            "page_number": 4,
            "text": (
                "Distributed By\nK\nI\nP\nEYA NTERNATIONAL RESS LLP\n"
                "Published in India, 20 2 5\n"
                "• Key bullet point kept intact"
            ),
        },
        {"page_number": 5, "text": "• Key bullet point kept intact\nBody page text five."},
        {"page_number": 6, "text": "• Key bullet point kept intact\nBody page text six."},
        {"page_number": 7, "text": "• Key bullet point kept intact\nBody page text seven."},
    ]
    res = clean_ocr_and_deduplicate_pages(pages)
    p4_txt = res["pages"][0]["text"]
    assert "KEYA INTERNATIONAL PRESS LLP" in p4_txt
    assert "2025" in p4_txt
    assert "20 2 5" not in p4_txt
    # Bullet line appearing on every page MUST NOT be stripped as a running footer
    assert "• Key bullet point kept intact" in res["pages"][0]["text"]


def test_contd_ellipsis_not_false_truncation_and_hindi_vol_danda():
    src = "Biophysics\n38\nContd...\nNucleic Acid Code\nMeaning\nU Uracil\nR G A (puRine)\nY T C (pYrimidine)"
    tr = "बायोफिजिक्स 38\nइसके बावजूद...\nन्यूक्लिक एसिड कोड\nअर्थ\nU यूरैसिल\nR प्यूरीन\nY पाइरीमिडीन"
    fixed = apply_pre_editor_hindi_rules(src, tr, target_lang="hin", domain_profile="general")
    assert "जारी..." in fixed
    assert "इसके बावजूद..." not in fixed
    assert looks_truncated(fixed, src) is False
    assert looks_truncated("जारी...", "Contd...") is False
    # Volume abbreviation inside parentheses keeps period, not danda
    assert "(2 वोल. सेट)" in apply_pre_editor_hindi_rules(
        "ISBN 978-93-5524-922-7 (2 vols. set)",
        "ISBN 978-93-5524-922-7 (2 वोल। सेट)",
        target_lang="hin",
        domain_profile="general",
    )


def test_iupac_single_letter_table_codes_masked_but_prose_safe():
    table_text = "Amino Acid Code\nD\nAspartic acid\nE\nGlutamic acid\nF\nPhenylalanine\nG\nGlycine"
    masked, tmap = mask_non_translatable_tokens(table_text)
    assert set(["D", "E", "F", "G"]).issubset(set(tmap.values()))
    assert unmask_non_translatable_tokens(masked, tmap) == table_text

    prose = "A student read a book. I agree with the conclusion."
    _pm, pmap = mask_non_translatable_tokens(prose)
    assert "A" not in pmap.values()
    assert "I" not in pmap.values()


def test_same_page_second_word_phonetic_drift_healed():
    mem = ConsistencyMemory(
        source_lang="eng",
        target_lang="hin",
        domain_profile="general",
        entity_locks={
            "Cesar Chavez": "सीज़र चावेज़",
            "Los Angeles": "लॉस एंजिल्स",
        },
    )
    en = "Cesar Chavez walked in Los Angeles. Later, Cesar Chavez led a march in Los Angeles."
    hi = "सीज़र चावेज़ लॉस एंजिल्स में चले। बाद में, सीज़र शावेज़ ने लॉस एंजेल्स में एक मार्च का नेतृत्व किया।"
    out = mem.enforce_consistency(en, hi)
    assert out.count("सीज़र चावेज़") == 2
    assert "सीज़र शावेज़" not in out
    assert out.count("लॉस एंजिल्स") == 2
    assert "लॉस एंजेल्स" not in out


def test_stray_rtl_punctuation_stripped_in_indic_but_urdu_untouched():
    te = check_and_fix_language_grammar("ఇది ఒక పరీక్ష، మరియు ఇది రెండవ భాగం؛ సమాధానం؟", "tel")
    assert "،" not in te["corrected_text"]
    assert "؛" not in te["corrected_text"]
    assert "؟" not in te["corrected_text"]
    assert "normalized_stray_rtl_punctuation" in te["applied_rules"]

    hi = check_and_fix_language_grammar("यह एक परीक्षण، है।", "hin")
    assert "،" not in hi["corrected_text"]
    assert "," in hi["corrected_text"]

    # Urdu MUST remain 100% untouched!
    ur = check_and_fix_language_grammar("یہ ایک تجربہ، ہے؟", "urd")
    assert "،" in ur["corrected_text"]
    assert "؟" in ur["corrected_text"]


def test_bullet_glyphs_excluded_from_repetitive_sentence_starters():
    segs = [
        {
            "id": "p49",
            "chapter": 3,
            "target": "• पहला बिंदु\n• दूसरा बिंदु\n• तीसरा बिंदु\n• चौथा बिंदु",
        }
    ]
    hits = detect_mt_patterns(segs)
    assert not any("•" in h["pattern"] for h in hits)


def test_smart_flagged_triggers_on_calque_and_pass2_reverts_dropped_line():
    # Page readability is high (~94 >= 80), yet contains passive calque 'द्वारा किया गया था'
    pages = [
        {
            "page_number": 1,
            "original_text": "The experiment was conducted by researchers. Data was recorded carefully. Results showed clear gains. Further tests confirmed stability.",
            "translated_text": "यह प्रयोग शोधकर्ताओं द्वारा किया गया था। डेटा सावधानीपूर्वक दर्ज किया गया। परिणामों ने स्पष्ट लाभ दिखाया। आगे के परीक्षणों ने स्थिरता की पुष्टि की।",
        }
    ]
    calls = {"n": 0}

    def _good_polish(payload):
        calls["n"] += 1
        return "शोधकर्ताओं ने यह प्रयोग किया। डेटा सावधानीपूर्वक दर्ज किया गया। परिणामों ने स्पष्ट लाभ दिखाया। आगे के परीक्षणों ने स्थिरता की पुष्टि की।"

    res = run_literary_copy_editor_pass(
        pages,
        target_lang="hin",
        mode="smart_flagged",
        quality_threshold=80,
        transport_fn=_good_polish,
    )
    assert calls["n"] >= 1
    assert res["polished_pages"] == 1
    assert "द्वारा किया गया था" not in res["pages"][0]["translated_text"]

    # Now verify Pass-2 REVERTS an LLM rewrite that silently drops 3 sentences!
    def _dropping_llm(_sys, _usr):
        return "शोधकर्ताओं ने प्रयोग किया।"

    cert = run_blind_human_authenticity_certification(
        pages,
        target_lang="hin",
        auto_polish=True,
        target_score=99,
        max_llm_pages=5,
        llm_fn=_dropping_llm,
    )
    # Original 4 sentences MUST be retained intact (never replaced by 1-sentence summary!)
    final_txt = cert["updated_pages"][0]["translated_text"]
    assert "स्थिरता" in final_txt
    assert "डेटा" in final_txt
