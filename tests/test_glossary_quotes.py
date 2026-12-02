"""
tests/test_glossary_quotes.py
-----------------------------
Unit tests for Step 3: Robust Glossary Term Matching & Restoration
Validates:
1. Curly quotes around terms: “Mail and Key Rack.”
2. Possessive variants: Mail and Key Rack's and Mail and Key Rack’s
3. Multiple tag occurrences in a single block restored completely without deletion
4. pigeon hole, doorknob, and house telephones
5. Visitor (आगंतुक) vs guest (अतिथि)
"""

import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pytest
from translation.indic_text_processor import GlossaryManager


def test_mail_and_key_rack_curly_quotes():
    gm = GlossaryManager()
    sent = 'This is because the visitor’s key is in the “Mail and Key Rack.” The message clerk copies the slip of paper.'
    masked, tag_map, matched = gm.mask_terms(sent, "eng", "hin")
    assert "Mail and Key Rack" in matched
    assert any("मेल और चाबी रैक" in v for v in tag_map.values())
    assert "“[T" in masked

    # Restoration
    restored, all_found = gm.restore_terms('यह इसलिए है क्योंकि चाबी "[T1]" में है।', {"[T1]": "मेल और चाबी रैक"})
    assert all_found is True
    assert '"मेल और चाबी रैक"' in restored


def test_mail_and_key_rack_possessive_both_quotes():
    gm = GlossaryManager()
    # Test straight apostrophe
    s_straight = "outside of the Mail and Key Rack's pigeon hole."
    masked1, tag_map1, matched1 = gm.mask_terms(s_straight, "eng", "hin")
    assert any("Mail and Key Rack" in m for m in matched1)
    assert any("pigeon hole" in m for m in matched1)

    # Test curly apostrophe
    s_curly = "outside of the Mail and Key Rack’s pigeon hole."
    masked2, tag_map2, matched2 = gm.mask_terms(s_curly, "eng", "hin")
    assert any("Mail and Key Rack" in m for m in matched2)
    assert any("pigeon hole" in m for m in matched2)


def test_multiple_occurrences_of_same_tag_restored():
    """Ensure count=1 bug is fixed and all occurrences of [T1] are restored."""
    gm = GlossaryManager()
    simulated_trans = 'चाबी "[T1]" में है और [T1] के बाहर रखी है।'
    tag_map = {"[T1]": "मेल और चाबी रैक"}
    restored, all_found = gm.restore_terms(simulated_trans, tag_map)
    assert all_found is True
    assert restored.count("मेल और चाबी रैक") == 2
    assert "[T1]" not in restored
    assert '""' not in restored


def test_doorknob_and_house_telephones():
    gm = GlossaryManager()
    sent = "These cards are put on the doorknob of the room, or contact through the hotel’s house telephones."
    masked, tag_map, matched = gm.mask_terms(sent, "eng", "hin")
    assert any("doorknob" in m for m in matched)
    assert any("house telephone" in m for m in matched)
    assert any("दरवाज़े का हैंडल" in v for v in tag_map.values())
    assert any("हाउस फ़ोन" in v for v in tag_map.values())


def test_oblique_forms_before_postpositions():
    """Validates hindi_oblique is chosen when tag precedes postpositions (से, में, को, पर, etc.)."""
    gm = GlossaryManager()

    # Case 1: 'in-house guest' followed by 'से' -> 'होटल में ठहरे हुए अतिथि से'
    sent1 = "There are only two methods for an in-house guest to be contacted:"
    masked1, tag_map1, _ = gm.mask_terms(sent1, "eng", "hin")
    assert "[T1]" in masked1
    # Simulated model output with postposition 'से'
    trans1 = "एक [T1] से संपर्क करने के लिए केवल दो तरीके हैं:"
    restored1, _ = gm.restore_terms(trans1, tag_map1)
    assert "होटल में ठहरे हुए अतिथि से" in restored1
    assert "होटल में ठहरा हुआ अतिथि से" not in restored1

    # Case 2: 'in-house guest' without postposition -> stays direct 'होटल में ठहरा हुआ अतिथि'
    trans2 = "[T1] रिसेप्शन पर पहुंचा।"
    restored2, _ = gm.restore_terms(trans2, tag_map1)
    assert "होटल में ठहरा हुआ अतिथि रिसेप्शन" in restored2

    # Case 3: 'doorknob' followed by 'पर' -> 'दरवाज़े के हैंडल पर'
    sent3 = "The card is hung on the doorknob."
    masked3, tag_map3, _ = gm.mask_terms(sent3, "eng", "hin")
    trans3 = "कार्ड को [T1] पर लटकाया जाता है।"
    restored3, _ = gm.restore_terms(trans3, tag_map3)
    assert "दरवाज़े के हैंडल पर" in restored3

    # Case 4: Multiple postpositions (को, में, के लिए)
    sent4 = "The in-house guest was given a key."
    masked4, tag_map4, _ = gm.mask_terms(sent4, "eng", "hin")
    trans4 = "[T1] को कमरा दिया गया।"
    restored4, _ = gm.restore_terms(trans4, tag_map4)
    assert "होटल में ठहरे हुए अतिथि को" in restored4


def test_visarga_colon_normalization():
    """Trailing ः -> : ONLY when English ends with :, while preserving genuine visarga words."""
    from translation.indic_text_processor import normalize_visarga_colon

    # Case 1: English ends with : and Hindi ends with ः -> converted to :
    en1 = "There are only two methods for an in-house guest to be contacted:"
    hi1 = "एक होटल में ठहरे हुए अतिथि से संपर्क करने के लिए केवल दो तरीके हैंः"
    norm1 = normalize_visarga_colon(en1, hi1)
    assert norm1.endswith(":")
    assert "तरीके हैं:" in norm1
    assert "ः" not in norm1

    # Case 2: English does NOT end with : -> trailing ः is NOT converted
    en2 = "There are only two methods for an in-house guest to be contacted."
    hi2 = "एक होटल में ठहरे हुए अतिथि से संपर्क करने के लिए केवल दो तरीके हैंः"
    norm2 = normalize_visarga_colon(en2, hi2)
    assert norm2.endswith("ः")

    # Case 3: Genuine visarga words (अतः, प्रातः, पुनः, स्वतः) are preserved even if English ends with :
    en3 = "Note the conclusion:"
    hi3 = "निष्कर्ष इस प्रकार है अतः"
    norm3 = normalize_visarga_colon(en3, hi3)
    assert norm3.endswith("अतः")
    assert not norm3.endswith("अत:")

    en4 = "Morning schedule:"
    hi4 = "दैनिक कार्य समय प्रातः"
    norm4 = normalize_visarga_colon(en4, hi4)
    assert norm4.endswith("प्रातः")
