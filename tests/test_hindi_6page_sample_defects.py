"""
tests/test_hindi_6page_sample_defects.py
----------------------------------------
Reproducing regression suite for all 6 defects from the 6-page sample
`India's Strategic Interests_FINAL (1).pdf`:
1. Email masked as ONE indivisible span (`info@writerschoice.in` never becomes `जानकारी@ एन.टी.000`)
   and numeric placeholders `⟦#000#⟧` (plus legacy `एन.टी। 000` recovery) survive NMT cleanly.
2. `[नोट (Note)]: "कॉपीराइट संपादक"` prefix stripped cleanly.
3. Textual running headers (`VI INDIA'S STRATEGIC INTERESTS IN THE POST-SOVIET CENTRAL ASIA`)
   are translated (never skipped verbatim in English), while pure page numbers stay passthrough.
4. Title-Case English leaks on Page 6 (`Prof.`, `Central Asia`, `Both पक्ष`, `Foreign देशों`,
   `Soviet Union`, `Republic of India`, `Ltd`) are repaired in Hindi while `DS450.A783153`,
   URLs, and emails stay intact.
5. Period-to-danda (`OfflineEnhancer.apply_rule_based_cleanup`) preserves `.` in abbreviations
   (`डॉ.`, `प्रो.`, `डी. के.`, `आई.एस.बी.एन.`) while still converting sentence-ending periods to `।`.
6. Cross-page duplicate opening paragraph (`strip_duplicated_prev_context`) and inconsistent
   Devanagari name spellings (`जगनेश्वर सेठी` / `जज्ञेश्वर सेठी` / `ज्ञानेश्वर सेठी` / `जजनेश्वर सेठी`)
   are cleaned and unified across unlocked pages (strictly honoring `is_human_locked=True`).
"""

from __future__ import annotations

from types import SimpleNamespace

from services.human_authenticity_gate import enforce_canonical_name_consistency
from services.humanizer_engine import strip_duplicated_prev_context
from services.offline_enhancer import apply_rule_based_cleanup
from translation.hindi_rules import apply_pre_editor_hindi_rules
from translation.token_masker import (
    mask_non_translatable_tokens,
    unmask_non_translatable_tokens,
)
from translation.translation_pipeline import translate_units_batch


def test_email_masked_indivisibly_and_numeric_placeholder_survives_nmt():
    src = "Email: info@writerschoice.in | Web: www.writerschoice.in | ISBN 978-93-89000-01-2 | LCC DS450.A783153"
    masked, tmap = mask_non_translatable_tokens(src)
    # Full email MUST be masked as a single placeholder (info@ must NOT remain exposed!)
    assert "info@" not in masked
    assert "writerschoice.in" not in masked
    assert "NT" not in masked  # No ASCII 'NT' letters for IndicTrans2 to transliterate to एन.टी.!
    assert "⟦#000#⟧" in masked

    # Restore exact placeholders AND verify legacy Devanagari 'एन.टी। 000' recovery also works
    restored = unmask_non_translatable_tokens(masked, tmap)
    assert "info@writerschoice.in" in restored
    assert "www.writerschoice.in" in restored
    assert "978-93-89000-01-2" in restored
    assert "DS450.A783153" in restored

    legacy_corrupted = "आई.एस.बी.एन.: एन.टी। 000 और वेब: एनटी001"
    legacy_fixed = unmask_non_translatable_tokens(
        legacy_corrupted,
        {"⟦NT000⟧": "978-93-89000-01-2", "⟦NT001⟧": "www.writerschoice.in"},
    )
    assert "978-93-89000-01-2" in legacy_fixed
    assert "www.writerschoice.in" in legacy_fixed


def test_note_bilingual_prefix_stripped_and_title_case_leaks_fixed_in_hindi():
    assert apply_pre_editor_hindi_rules("Copyright Editor", '[नोट (Note)]: "कॉपीराइट संपादक"', target_lang="hin") == "कॉपीराइट संपादक"
    assert apply_pre_editor_hindi_rules("Pages cm", '[नोट (Note)]: "पृष्ठ सेमी"', target_lang="hin") == "पृष्ठ सेमी"

    leaked = (
        "Prof. श्याम सुंदर ने कहा कि Both पक्ष और Foreign देशों के साथ "
        "Republic of India का Central Asia और Soviet Union तथा Tajikistan में सहयोग है।"
    )
    fixed = apply_pre_editor_hindi_rules("Prof. Shyam Sundar said...", leaked, target_lang="hin")
    for bad in ("Prof.", "Both ", "Foreign ", "Republic of India", "Central Asia", "Soviet Union", "Tajikistan"):
        assert bad not in fixed
    assert "प्रो." in fixed
    assert "दोनों पक्ष" in fixed
    assert "विदेशी देशों" in fixed
    assert "भारत गणराज्य" in fixed
    assert "मध्य एशिया" in fixed
    assert "सोवियत संघ" in fixed
    assert "ताजिकिस्तान" in fixed

    # Non-Hindi targets (English & Urdu) MUST remain 100% untouched!
    assert apply_pre_editor_hindi_rules("Central Asia", "Central Asia and Soviet Union", target_lang="eng") == "Central Asia and Soviet Union"
    assert apply_pre_editor_hindi_rules("Central Asia", "یہ سوویت یونین کے ساتھ ہے", target_lang="urd") == "یہ سوویت یونین کے ساتھ ہے"


def test_running_header_is_translated_while_page_number_stays_passthrough():
    called = []

    class _FakeTranslator:
        def get_name(self):
            return "FakeHeaderTranslator"

        def is_available(self):
            return True

        def is_pair_supported(self, s, t):
            return True

        def translate_batch(self, texts, source="eng", target="hin", max_length=256):
            called.extend(texts)
            return [SimpleNamespace(translated_text="उत्तर-सोवियत मध्य एशिया में भारत के रणनीतिक हित") for _ in texts]

        def translate(self, text, source="eng", target="hin"):
            called.append(text)
            return SimpleNamespace(translated_text="उत्तर-सोवियत मध्य एशिया में भारत के रणनीतिक हित")

    units = [
        {
            "unit_id": "hdr1",
            "english_text": "VI INDIA'S STRATEGIC INTERESTS IN THE POST-SOVIET CENTRAL ASIA",
            "block_type": "header",
            "is_translatable": False,
        },
        {
            "unit_id": "pg1",
            "english_text": "42",
            "block_type": "page_number",
            "is_translatable": False,
        },
    ]
    out = translate_units_batch(units, page_number=6, translator=_FakeTranslator(), source_lang="eng", target_lang="hin")
    assert len(called) == 1
    assert "भारत के रणनीतिक हित" in out[0]["translated_text"]
    assert out[1]["translated_text"] == "42"


def test_abbreviations_preserved_from_period_to_danda_conversion():
    text = "डॉ. सेठी और प्रो. आचार्य ने डी. के. प्रिंटवर्ल्ड के आई.एस.बी.एन. पर लिखा. यह एक अच्छा अध्याय है."
    cleaned = apply_rule_based_cleanup(text, target_lang="hin")
    assert "डॉ." in cleaned and "डॉ।" not in cleaned
    assert "प्रो." in cleaned and "प्रो।" not in cleaned
    assert "डी. के." in cleaned and "के।" not in cleaned
    assert "आई.एस.बी.एन." in cleaned and "एन।" not in cleaned
    # Actual sentence-ending periods MUST still become Devanagari danda '।'
    assert "लिखा।" in cleaned
    assert "है।" in cleaned


def test_cross_page_duplicate_stripping_and_canonical_name_consistency():
    prev_p5 = "रूस स्वयं एक मज़बूत भागीदार है; अतः यदि मास्को मध्य एशिया के विकास हेतु क्षेत्रीय शक्तियों को एकजुट करे तो सभी राज्यों को लाभ होगा।"
    cand_p6 = (
        "चूँकि रूस स्वयं एक मज़बूत भागीदार है, अतः यदि मास्को मध्य एशिया के विकास हेतु क्षेत्रीय शक्तियों को एकजुट करे तो सभी राज्यों को लाभ होगा। "
        "इस पुस्तक में भारतीय विदेश नीति के नए आयामों पर विस्तृत चर्चा की गई है।"
    )
    deduped = strip_duplicated_prev_context(cand_p6, prev_p5)
    assert "रूस स्वयं एक मज़बूत भागीदार" not in deduped
    assert "भारतीय विदेश नीति के नए आयामों" in deduped

    pages = [
        {"page_number": 1, "translated_text": "संपादक जज्ञेश्वर सेठी ने इस पुस्तक का संपादन किया।"},
        {"page_number": 2, "translated_text": "डॉ. जज्ञेश्वर सेठी की भूमिका महत्वपूर्ण है।"},
        {"page_number": 3, "translated_text": "डॉ. जगनेश्वर सेठी ने निष्कर्ष लिखा।"},
        {"page_number": 4, "translated_text": "डॉ. जजनेश्वर सेठी द्वारा लिखित।"},
        {"page_number": 5, "translated_text": "डॉ. ज्ञानेश्वर सेठी मानव-लॉक्ड।", "is_human_locked": True},
    ]
    reps = enforce_canonical_name_consistency(pages, target_lang="hin")
    assert reps
    # Majority spelling 'जज्ञेश्वर सेठी' applied to unlocked pages 3 & 4
    assert "जज्ञेश्वर सेठी" in pages[2]["translated_text"]
    assert "जज्ञेश्वर सेठी" in pages[3]["translated_text"]
    # Human-locked page 5 MUST remain 100% untouched!
    assert "ज्ञानेश्वर सेठी" in pages[4]["translated_text"]


def test_commit_a_suffix_bounded_org_span_mask_positive_and_negative_cases():
    # Positive: multi-word corporate / publisher entity spans ending in explicit legal/org suffixes
    pos_src = (
        "Distributor By KEYA INTERNATIONAL PRESS LLP. "
        "Co-published with ACME PVT. LTD., OXFORD UNIVERSITY PRESS, THOMSON PRESS (INDIA) LTD., and ACME TECH PRIVATE LIMITED."
    )
    masked, tmap = mask_non_translatable_tokens(pos_src)
    restored_vals = set(tmap.values())
    assert "KEYA INTERNATIONAL PRESS LLP" in restored_vals
    assert "ACME PVT. LTD." in restored_vals
    assert "OXFORD UNIVERSITY PRESS" in restored_vals
    assert "THOMSON PRESS (INDIA) LTD." in restored_vals
    assert "ACME TECH PRIVATE LIMITED" in restored_vals
    assert unmask_non_translatable_tokens(masked, tmap) == pos_src

    # Negative: ALL-CAPS running headers, chapter headings, and standalone PRESS/PUBLISHERS phrases MUST NOT be masked!
    for neg_heading in (
        "VI INDIA'S STRATEGIC INTERESTS IN THE POST-SOVIET CENTRAL ASIA",
        "ACKNOWLEDGEMENTS",
        "FREEDOM OF THE PRESS",
        "THE INDIAN PRESS",
        "INDIAN PUBLISHERS AND PUBLICATIONS",
    ):
        neg_masked, neg_map = mask_non_translatable_tokens(neg_heading)
        assert neg_map == {}, f"Expected zero masked spans for '{neg_heading}', got {neg_map}"
        assert neg_masked == neg_heading


def test_commit_a_inline_bullet_presplit_and_initial_degree_period_guard():
    from exporters.universal_exact_exporter import _translate_unique_texts
    from services.language_grammar_checker import check_and_fix_language_grammar

    bullet_src = "Janie Porter Barrett • Bruno Latour • Claus Offe • Wyndham Deedes • Viqar un Nisa Noon"
    seen_batches = []

    def _fake_batch_fn(items):
        seen_batches.append(list(items))
        mapping = {
            "Janie Porter Barrett": "जेनी पोर्टर बैरेट।",
            "Bruno Latour": "ब्रूनो लातूर।",
            "Claus Offe": "क्लॉस ऑफे।",
            "Wyndham Deedes": "विंडहैम डीड्स।",
            "Viqar un Nisa Noon": "विकार उन निसा नून।",
        }
        return [mapping.get(it, it) for it in items]

    out_list = _translate_unique_texts([bullet_src], _fake_batch_fn, source_lang="eng", target_lang="hin")
    assert len(out_list) == 1
    out_bullet = out_list[0]
    assert out_bullet.count("•") == 4
    assert "।" not in out_bullet
    assert "ब्रूनो लातूर" in out_bullet and "क्लॉस ऑफे" in out_bullet and "विकार उन निसा नून" in out_bullet

    # Language grammar checker must preserve periods on Devanagari honorifics, initials & degrees while converting sentence ends
    raw_hi = (
        "डॉ. सेठी और प्रो. आचार्य ने डी.के. प्रिंटवर्ल्ड के आई.एस.बी.एन. का उल्लेख किया. "
        "1909 में एबॉट ने राजनीति विज्ञान में पीएच. एम. प्राप्त की. "
        "राष्ट्रपति फ्रैंकलिन डी. रूजवेल्ट और ओथमन ए. एबॉट ने (3 वोल. सेट) पढ़ा."
    )
    fixed_hi = check_and_fix_language_grammar(raw_hi, target_lang="hin")["corrected_text"]
    assert "डॉ." in fixed_hi and "डॉ।" not in fixed_hi
    assert "प्रो." in fixed_hi and "प्रो।" not in fixed_hi
    assert "डी.के." in fixed_hi and "डी.के।" not in fixed_hi
    assert "आई.एस.बी.एन." in fixed_hi and "आई.एस.बी.एन।" not in fixed_hi
    assert "पीएच.एम." in fixed_hi and "पीएच।" not in fixed_hi
    assert "फ्रैंकलिन डी. रूजवेल्ट" in fixed_hi and "डी।" not in fixed_hi
    assert "ओथमन ए. एबॉट" in fixed_hi and "ए।" not in fixed_hi
    assert "(3 वोल. सेट)" in fixed_hi and "वोल।" not in fixed_hi
    assert "उल्लेख किया।" in fixed_hi
    assert "प्राप्त की।" in fixed_hi
    assert "पढ़ा।" in fixed_hi

    # Strict no-op blast-radius checks for Urdu (`urd`) and English (`eng`)
    urdu_src = "ڈاکٹر سیٹھی اور پروفیسر آچاریہ نے یہ فیصلہ کیا تھا۔"
    eng_src = "Dr. Sethi and Prof. Acharya received a Ph.M. from Franklin D. Roosevelt."
    assert check_and_fix_language_grammar(urdu_src, target_lang="urd")["corrected_text"] == urdu_src
    assert check_and_fix_language_grammar(eng_src, target_lang="eng")["corrected_text"] == eng_src
    assert apply_pre_editor_hindi_rules(eng_src, urdu_src, target_lang="urd") == urdu_src
    assert apply_pre_editor_hindi_rules(eng_src, eng_src, target_lang="eng") == eng_src


def test_commit_a_tm_human_lock_migration_precedence_and_seed_export(tmp_path):
    import sqlite3
    from translation.batch_optimizer import TranslationMemoryCache

    db_file = tmp_path / "legacy_tm.db"
    # 1. Create a legacy 3-column translation_memory table (without is_human_locked)
    with sqlite3.connect(str(db_file)) as conn:
        conn.execute(
            "CREATE TABLE translation_memory (tm_key TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, translated_text TEXT NOT NULL)"
        )
        conn.execute("INSERT INTO translation_memory VALUES ('k_legacy', 'ten_a', 'पुरानी मशीन पंक्ति')")

    tm = TranslationMemoryCache(db_path=db_file)
    assert tm.get("k_legacy") == "पुरानी मशीन पंक्ति"
    assert not tm.is_key_human_locked("k_legacy")

    # 2. Human Studio save locks k_human=1 and upgrades k_legacy to human-locked
    tm.put_many("ten_a", [("k_human", "मानव स्वीकृत अनुवाद"), ("k_legacy", "मानव संशोधित पंक्ति")], is_human_locked=True)
    assert tm.is_key_human_locked("k_human")
    assert tm.is_key_human_locked("k_legacy")

    # 3. Subsequent machine / GPU handoff put_many(is_human_locked=False) MUST NOT overwrite locked rows!
    tm.put_many(
        "ten_a",
        [("k_human", "मशीन ओवरराइट प्रयास"), ("k_legacy", "मशीन ओवरराइट 2"), ("k_machine", "नई मशीन पंक्ति")],
        is_human_locked=False,
    )
    assert tm.get("k_human") == "मानव स्वीकृत अनुवाद"
    assert tm.get("k_legacy") == "मानव संशोधित पंक्ति"
    assert tm.get("k_machine") == "नई मशीन पंक्ति"

    # Verify across a brand-new SQLite instance + seed export into fresh ephemeral worker_tm.db
    tm_reloaded = TranslationMemoryCache(db_path=db_file)
    assert tm_reloaded.get("k_human") == "मानव स्वीकृत अनुवाद"
    exported = tm_reloaded.export_human_locked_entries(tenant_id="ten_a")
    assert {r["tm_key"] for r in exported} == {"k_human", "k_legacy"}

    ephemeral_worker_tm = TranslationMemoryCache(db_path=tmp_path / "worker_tm.db")
    seeded_cnt = ephemeral_worker_tm.import_human_locked_entries(exported)
    assert seeded_cnt == 2
    assert ephemeral_worker_tm.get("k_human") == "मानव स्वीकृत अनुवाद"
    assert ephemeral_worker_tm.is_key_human_locked("k_human")
    assert ephemeral_worker_tm.get("k_machine") is None
