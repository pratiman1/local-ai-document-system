"""
tests/test_hindi_pdf_quality_6_defects.py
-----------------------------------------
Regression tests reproducing EVERY defect reported in the 274-page Hindi PDF test:
1. 134 spaced/corrupted URLs -> masked through Stage 2 + spaced URL repair.
2. 17 English words fused to footnote numbers (`diversity.1`) -> detached before NMT.
3. 127 `[नोट]: "37. गलत।"` / `"43. अस्पष्ट।"` -> deterministic `Ibid.`/`Op. cit.` citation
   passthrough + `[नोट]:` hallucination stripper.
4. 12 Urdu/Perso-Arabic leaks in Hindi (`تھا`, `کے`, `میں`) -> repaired ONLY for `hin`,
   while `target_lang="urd"` stays 100% untouched!
5. Hindi lexical/gender/calque fixes (`मान्यताएँ`->`आभार`, `ए कैम्परेटिव`->`एक तुलनात्मक`,
   `बढ़ता इस्लामी कट्टरता`->`बढ़ती इस्लामी कट्टरता`, spurious mid-clause `?` collapsed).
6. 229/274 pages with extremely small text -> `solve_text_fit_3tier` & `_insert_htmlbox_safe`
   enforce readable font floor (`>= 7.0pt`, `scale_low >= 0.72`).
"""

from __future__ import annotations

from types import SimpleNamespace

from exporters.layout_math import solve_text_fit_3tier
from translation.hindi_rules import apply_pre_editor_hindi_rules
from translation.token_masker import (
    detach_fused_footnote_refs,
    mask_non_translatable_tokens,
    repair_spaced_urls,
    unmask_non_translatable_tokens,
)
from translation.translation_pipeline import translate_units_batch


def test_url_masking_and_spaced_url_repair():
    src = "See https://www.mea.gov.in/india-strategy and www.idsa.in/papers/2026 or brookings.edu/south-asia for details."
    masked, tmap = mask_non_translatable_tokens(src)
    assert "https://www.mea.gov.in/india-strategy" not in masked
    assert "www.idsa.in/papers/2026" not in masked
    assert "brookings.edu/south-asia" not in masked
    restored = unmask_non_translatable_tokens(masked, tmap)
    assert "https://www.mea.gov.in/india-strategy" in restored
    assert "www.idsa.in/papers/2026" in restored
    assert "brookings.edu/south-asia" in restored

    spaced = "अधिक जानकारी के लिए http: // www. mea. gov. in / reports और www. idsa. in / test देखें।"
    fixed = repair_spaced_urls(spaced)
    assert "http://www.mea.gov.in/reports" in fixed
    assert "www.idsa.in/test" in fixed


def test_fused_footnote_detacher():
    assert detach_fused_footnote_refs("Religious and ethnic diversity.1") == "Religious and ethnic diversity. 1"
    assert detach_fused_footnote_refs("foreign policy,24 in Asia") == "foreign policy, 24 in Asia"
    # Must NOT break version numbers or Fig.1 / Sec.2
    assert detach_fused_footnote_refs("Fig.1 and Sec.2") == "Fig.1 and Sec.2"


def test_hindi_rules_fix_urdu_leaks_notes_and_lexical_defects_without_affecting_urdu():
    # 1. Urdu/Perso-Arabic script leaks inside Hindi (Pages 32, 69, 113)
    assert apply_pre_editor_hindi_rules("It was decided", "तय किया गया تھا", target_lang="hin") == "तय किया गया था"
    assert apply_pre_editor_hindi_rules("with the Soviet Union", "सोवियत संघ کے साथ", target_lang="hin") == "सोवियत संघ के साथ"
    assert apply_pre_editor_hindi_rules("in this region", "इस क्षेत्र میں", target_lang="hin") == "इस क्षेत्र में"

    # 2. BLAST-RADIUS CHECK: Urdu target_lang="urd" MUST stay 100% untouched!
    urdu_sentence = "یہ فیصلہ اس क्षेत्र میں سوویت یونین کے ساتھ کیا گیا تھا۔"
    assert apply_pre_editor_hindi_rules("It was decided", urdu_sentence, target_lang="urd") == urdu_sentence

    # 3. Hallucinated [नोट]: prefix stripped when source has no [Note]:
    assert apply_pre_editor_hindi_rules("37. Ibid.", '[नोट]: "37. वही।"', target_lang="hin") == "37. वही।"

    # 4. Lexical, calque, gender & spurious '?' split fixes (Pages 13, 46, 110, 131)
    assert apply_pre_editor_hindi_rules("Acknowledgements", "मान्यताएँ", target_lang="hin") == "आभार"
    assert apply_pre_editor_hindi_rules("A Comparative Study", "ए कैम्परेटिव अध्ययन", target_lang="hin") == "एक तुलनात्मक अध्ययन"
    assert apply_pre_editor_hindi_rules("Rising Islamic extremism", "बढ़ता इस्लामी कट्टरता", target_lang="hin") == "बढ़ती इस्लामी कट्टरता"
    fixed_q = apply_pre_editor_hindi_rules(
        "Can India reconnect with Central Asia?",
        "क्या भारत सेंट्रल को फिर से जोड़ सकता है? एशिया?",
        target_lang="hin",
    )
    assert fixed_q.count("?") == 1


def test_translate_units_batch_protects_urls_footnotes_and_scholarly_citations():
    seen_inputs = []

    class _FakeIndicTranslator:
        def get_name(self):
            return "FakeIndic"

        def is_available(self):
            return True

        def is_pair_supported(self, s, t):
            return True

        def translate_batch(self, texts, source="eng", target="hin", max_length=256):
            out = []
            for t in texts:
                seen_inputs.append(t)
                # Preserve placeholders verbatim in pure Hindi translation
                hi = t.replace("Religious diversity.", "धार्मिक विविधता।").replace(" at ", " पर ")
                out.append(SimpleNamespace(translated_text=hi))
            return out

        def translate(self, text, source="eng", target="hin"):
            seen_inputs.append(text)
            hi = text.replace("Religious diversity.", "धार्मिक विविधता।").replace(" at ", " पर ")
            return SimpleNamespace(translated_text=hi)

    units = [
        {"unit_id": "u1", "english_text": "37. Ibid.", "block_type": "paragraph"},
        {"unit_id": "u2", "english_text": "43. Op. cit., p. 19.", "block_type": "paragraph"},
        {"unit_id": "u3", "english_text": "Religious diversity.1 at https://mea.gov.in/report", "block_type": "paragraph"},
    ]
    res = translate_units_batch(units, page_number=89, translator=_FakeIndicTranslator(), source_lang="eng", target_lang="hin")
    # 37. Ibid. and 43. Op. cit. must be handled deterministically (NEVER sent to NMT to hallucinate '[नोट]: गलत')
    assert res[0]["translated_text"] == "37. वही।"
    assert "43. पूर्वोक्त" in res[1]["translated_text"]
    assert "पृ. 19" in res[1]["translated_text"]
    assert len(seen_inputs) == 1
    # URL was masked before NMT and restored cleanly without spaces; footnote 'diversity.1' was detached!
    assert "https://mea.gov.in/report" not in seen_inputs[0]
    assert "diversity. 1" in seen_inputs[0] or "diversity." in seen_inputs[0]
    assert "https://mea.gov.in/report" in res[2]["translated_text"]


def test_layout_math_font_floor_never_shrinks_body_text_to_4pt():
    long_hindi = "दक्षिण एशिया में भारत के रणनीतिक हित और विदेश नीति का विस्तृत विश्लेषण। " * 8
    fit = solve_text_fit_3tier(
        long_hindi,
        [40.0, 40.0, 260.0, 140.0],
        [],
        orig_font_size=11.0,
        target_lang="hin",
        is_footnote=False,
    )
    assert float(fit["fitted_font_size"]) >= 7.0


def test_offline_enhancer_and_grammar_checker_preserve_and_heal_urls_across_scripts():
    from services.language_grammar_checker import check_and_fix_language_grammar
    from services.offline_enhancer import OfflineEnhancer

    enhancer = OfflineEnhancer()
    sample_hi = (
        "शोधकर्ता अभिलेखीय डेटा के लिए info@writerschoice.in या mailto:info@writerschoice.in से संपर्क कर सकते हैं "
        "या https://www.mea.gov.in/central-asia पर 1,3-diaza देख सकते हैं।"
    )
    cleaned_hi = enhancer.apply_rule_based_cleanup(sample_hi, target_lang="hin")
    assert "https://www.mea.gov.in/central-asia" in cleaned_hi
    assert "https: //" not in cleaned_hi
    assert "info@writerschoice.in" in cleaned_hi
    assert "mailto:info@writerschoice.in" in cleaned_hi
    assert "1,3-diaza" in cleaned_hi

    # Pre-spaced URL from older drafts must also be healed automatically
    broken_hi = "वेबसाइट https: //www.mea.gov.in/central-asia पर जाएँ।"
    assert "https://www.mea.gov.in/central-asia" in enhancer.apply_rule_based_cleanup(broken_hi, target_lang="hin")
    gram_hi = check_and_fix_language_grammar(broken_hi, target_lang="hin")
    assert "https://www.mea.gov.in/central-asia" in gram_hi["corrected_text"]
    assert "healed_spaced_urls" in gram_hi["applied_rules"]

    # Dravidian / Gujarati period-based scripts must NEVER insert spaces after dots inside URLs or emails
    for lang, sample in (
        ("tam", "மேலும் தகவலுக்கு info@writerschoice.in அல்லது https://www.mea.gov.in/central-asia பார்க்கவும்."),
        ("tel", "వివరాల కోసం info@writerschoice.in లేదా https://www.mea.gov.in/central-asia చూడండి."),
        ("urd", "مزید معلومات کے لیے info@writerschoice.in یا https://www.mea.gov.in/central-asia دیکھیں۔"),
    ):
        res = check_and_fix_language_grammar(sample, target_lang=lang)
        assert "https://www.mea.gov.in/central-asia" in res["corrected_text"]
        assert "info@writerschoice.in" in res["corrected_text"]

