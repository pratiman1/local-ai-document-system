"""
tests/test_hindi_rules.py
-------------------------
Unit tests validating deterministic Hindi rules in translation/hindi_rules.py.
Covers the exact sentences from the hospitality textbook:
1. telephone operator in source -> टेलीफ़ोन ऑपरेटर (not संचालक)
2. "hidden under the door" -> logged to human_review_flags.md, draft kept
3. "Top Copy" -> "ऊपर की प्रति", "Second Copy" -> "दूसरी प्रति"
4. "top two" -> "शीर्ष दो" / "शीर्ष दो की दो प्रतियां" -> "ऊपर की दो प्रतियां"
5. "make sure they understand it" -> "यह सुनिश्चित करना चाहिए कि वे इसे समझ गए हैं"
6. repeated word pattern "X के लिए X" (e.g. "जवाबदेही के लिए जवाबदेही") -> single "X" ("जवाबदेही")
7. "job roles" -> "कार्य-भूमिकाएँ" (not "नौकरी की भूमिकाएँ")
8. "दृश्य से दिखाया गया है" -> "दृश्य रूप से दिखाया गया है"
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pytest
from translation.hindi_rules import apply_pre_editor_hindi_rules


def test_rule_telephone_operator():
    en = "In the event of a phone call, the operator will link it to the guest's room."
    hi_draft = "फोन आने की स्थिति में, संचालक इसे अतिथि के कमरे से जोड़ देगा।"
    res = apply_pre_editor_hindi_rules(en, hi_draft, page_number=25)
    assert "संचालक" not in res
    assert "टेलीफ़ोन ऑपरेटर" in res
    assert res == "फोन आने की स्थिति में, टेलीफ़ोन ऑपरेटर इसे अतिथि के कमरे से जोड़ देगा।"


def test_rule_hidden_under_the_door():
    en = "The Top Copy is sent to the room and hidden under the door."
    hi_draft = "शीर्ष प्रति कमरे में भेजी जाती है और दरवाजे के नीचे छिपी होती है।"
    flags_path = ROOT_DIR / "human_review_flags.md"
    orig_content = flags_path.read_text(encoding="utf-8") if flags_path.exists() else ""

    res = apply_pre_editor_hindi_rules(en, hi_draft, page_number=25)
    # Draft is retained faithfully (not rewritten)
    assert "दरवाजे के नीचे छिपी होती है" in res
    assert "ऊपर की प्रति" in res

    # Check human review flag was logged
    new_content = flags_path.read_text(encoding="utf-8") if flags_path.exists() else ""
    assert "hidden under the door" in new_content


def test_rule_top_copy_and_second_copy():
    en = "The Top Copy is sent to the room. The Second Copy is put in the right place."
    hi_draft = "शीर्ष प्रति कमरे में भेजी जाती है। दूसरी प्रति सही जगह पर रखी जाती है।"
    res = apply_pre_editor_hindi_rules(en, hi_draft, page_number=25)
    assert "शीर्ष प्रति" not in res
    assert "ऊपर की प्रति" in res
    assert "दूसरी प्रति" in res


def test_rule_top_two_copies():
    en = "Two copies of the top two are sent to an Information Clerk."
    hi_draft = "शीर्ष दो की दो प्रतियां एक सूचना क्लर्क को भेजी जाती हैं।"
    res = apply_pre_editor_hindi_rules(en, hi_draft, page_number=25)
    assert "शीर्ष दो की दो प्रतियां" not in res
    assert "ऊपर की दो प्रतियां" in res
    assert res == "ऊपर की दो प्रतियां एक सूचना क्लर्क को भेजी जाती हैं।"


def test_rule_make_sure_they_understand_it():
    en = "Before hanging up, it is important to read the message back to the person who called and make sure they understand it."
    hi_draft = "फोन रखने से पहले, संदेश को उस व्यक्ति को वापस पढ़ना महत्वपूर्ण है जिसने फोन किया है और सुनिश्चित करें कि वे इसे समझते हैं।"
    res = apply_pre_editor_hindi_rules(en, hi_draft, page_number=25)
    assert "सुनिश्चित करें कि वे इसे समझते हैं" not in res
    assert "यह सुनिश्चित करना चाहिए कि वे इसे समझ गए हैं" in res


def test_rule_repeated_word_pattern():
    en = "A structure is a framework that establishes decision-making and operational accountability for accountability."
    hi_draft = "एक संरचना एक ऐसी रूपरेखा है जो कर्तव्यों और संचार के माध्यमों को आवंटित करके निर्णय लेने और परिचालन जवाबदेही के लिए जवाबदेही स्थापित करती है।"
    res = apply_pre_editor_hindi_rules(en, hi_draft, page_number=12)
    assert "जवाबदेही के लिए जवाबदेही" not in res
    assert "परिचालन जवाबदेही स्थापित" in res


def test_rule_job_roles():
    en = "An organization chart is a diagram that illustrates how different job roles are connected in an organisation."
    hi_draft = "एक संगठन चार्ट एक आरेख है जो दर्शाता है कि किसी संगठन में विभिन्न नौकरी की भूमिकाएँ कैसे जुड़ी हुई हैं।"
    res = apply_pre_editor_hindi_rules(en, hi_draft, page_number=12)
    assert "नौकरी की भूमिकाएँ" not in res
    assert "कार्य-भूमिकाएँ" in res


def test_rule_visually_depicted():
    en = "This is visually depicted in an organizational chart."
    hi_corrupt = "यह एक संगठनात्मक चार्ट में दृश्य से दिखाया गया है।"
    res = apply_pre_editor_hindi_rules(en, hi_corrupt, page_number=12)
    assert "दृश्य से दिखाया गया है" not in res
    assert "दृश्य रूप से दिखाया गया है" in res


def test_rule_figure_to_chitra():
    en = "As shown in Figure 1.1, the organization structure is clear."
    hi = "जैसा कि आंकड़ा 1.1 में दिखाया गया है, संगठन संरचना स्पष्ट है।"
    res = apply_pre_editor_hindi_rules(en, hi, page_number=12)
    assert "आंकड़ा 1.1" not in res
    assert "चित्र 1.1" in res


def test_rule_he_or_she():
    en = "He (or she) coordinates with the front desk."
    hi = "वह (या वह) फ्रंट डेस्क के साथ समन्वय करता है।"
    res = apply_pre_editor_hindi_rules(en, hi, page_number=15)
    assert "वह (या वह)" not in res
    assert "वह (पुरुष या महिला)" in res


def test_rule_lucrative():
    en = "Front office management provides lucrative career opportunities."
    hi = "फ्रंट ऑफिस प्रबंधन आकर्षक करियर के अवसर प्रदान करता है।"
    res = apply_pre_editor_hindi_rules(en, hi, page_number=10)
    assert "आकर्षक" not in res
    assert "लाभदायक" in res


def test_rule_back_office():
    en = "The back office handles accounting and records."
    hi = "पिछला कार्यालय लेखांकन और रिकॉर्ड संभालता है।"
    res = apply_pre_editor_hindi_rules(en, hi, page_number=13)
    assert "पिछला कार्यालय" not in res
    assert "बैक ऑफिस" in res


def test_rule_heading_glossary_forms():
    en = "Night Auditor, Concierge, Bell Captain, Senior Bell Captain, and Assistant Front Office Manager."
    hi = "रात्रि लेखा परीक्षक, द्वारपाल, घंटी कप्तान, वरिष्ठ घंटी कप्तान, और सहायक सामने के कार्यालय प्रबंधक।"
    res = apply_pre_editor_hindi_rules(en, hi, page_number=15)
    assert "नाइट ऑडिटर" in res
    assert "कंसीयर्ज" in res
    assert "बेल कैप्टन" in res
    assert "सीनियर बेल कैप्टन" in res
    assert "असिस्टेंट फ्रंट ऑफिस मैनेजर" in res


def test_rule_visarga_colon():
    en = "Concierge: Duties and responsibilities."
    hi = "द्वारपालः कर्तव्य और जिम्मेदारियां।"
    res = apply_pre_editor_hindi_rules(en, hi, page_number=20)
    assert "द्वारपालः" not in res
    assert "कंसीयर्ज:" in res


def test_rule_comma_shift():
    hi = "फ्रंट ऑफिस, में काम करने वाले कर्मचारियों को फ्रंट ऑफिस, का ज्ञान होना चाहिए, बेल कैप्टन, की देखरेख में।"
    res = apply_pre_editor_hindi_rules("Dummy source", hi, page_number=15)
    assert "फ्रंट ऑफिस, में" not in res
    assert "फ्रंट ऑफिस में" in res
    assert "फ्रंट ऑफिस, का" not in res
    assert "फ्रंट ऑफिस का" in res
    assert "बेल कैप्टन, की" not in res
    assert "बेल कैप्टन की" in res


def test_rule_bracketed_acronyms():
    en = "Property Management System (PMS) is essential."
    hi = "प्रॉपर्टी मैनेजमेंट सिस्टम () आवश्यक है।"
    res = apply_pre_editor_hindi_rules(en, hi, page_number=17)
    assert "()" not in res
    assert "(PMS)" in res


def test_rule_duplicate_customers_clients():
    en = "Serving customers or clients with care."
    hi = "ग्राहकों या ग्राहकों की देखभाल के साथ सेवा करना।"
    res = apply_pre_editor_hindi_rules(en, hi, page_number=14)
    assert "ग्राहकों या ग्राहकों" not in res
    assert "ग्राहकों या क्लाइंट्स" in res


def test_rule_visitor_guest_never_mehman():
    en_guest = "All guests must register."
    hi_guest = "सभी मेहमानों को पंजीकरण कराना होगा।"
    res_g = apply_pre_editor_hindi_rules(en_guest, hi_guest, page_number=15)
    assert "मेहमानों" not in res_g
    assert "अतिथियों" in res_g

    en_vis = "All visitors must wait at the lobby."
    hi_vis = "सभी मेहमान लॉबी में प्रतीक्षा करें।"
    res_v = apply_pre_editor_hindi_rules(en_vis, hi_vis, page_number=15)
    assert "मेहमान" not in res_v
    assert "आगंतुक" in res_v


def test_rule_hospitality_terms():
    en = "In this session, guest enjoyment and staff diplomacy are valued in 5-star hotels."
    hi = "इस सत्र में, अतिथि आनंद और कर्मचारियों की कूटनीति 5 सितारा होटलों में महत्वपूर्ण हैं।"
    res = apply_pre_editor_hindi_rules(en, hi, page_number=11)
    assert "इस सत्र में" not in res
    assert "इस अध्याय में" in res
    assert "संतुष्टि" in res
    assert "व्यवहार-कुशलता" in res
    assert "5-स्टार" in res


def test_rule_front_office_consistency():
    en = "The Front Office is crucial. Visit the front office department."
    hi1 = "सामने का कार्यालय महत्वपूर्ण है।"
    hi2 = "अग्रिम कार्यालय विभाग में जाएँ।"
    res1 = apply_pre_editor_hindi_rules(en, hi1, page_number=11)
    res2 = apply_pre_editor_hindi_rules(en, hi2, page_number=11)
    assert "सामने का कार्यालय" not in res1
    assert "अग्रिम कार्यालय" not in res2
    assert "फ्रंट ऑफिस" in res1
    assert "फ्रंट ऑफिस" in res2


def test_rule_city_ledger_consistency():
    en = "Post non-guest charges to the City Ledger account."
    hi1 = "गैर-अतिथि शुल्क नगरपालिका खाता बही खाते में दर्ज करें।"
    hi2 = "खाते को शहर बहीखाता में स्थानांतरित करें।"
    res1 = apply_pre_editor_hindi_rules(en, hi1, page_number=17)
    res2 = apply_pre_editor_hindi_rules(en, hi2, page_number=17)
    assert "नगरपालिका खाता बही" not in res1
    assert "शहर बहीखाता" not in res2
    assert "सिटी लेजर" in res1
    assert "सिटी लेजर" in res2
