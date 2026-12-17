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
