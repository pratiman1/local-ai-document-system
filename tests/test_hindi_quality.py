"""
tests/test_hindi_quality.py
---------------------------
Comprehensive validation suite for Step 5 Automatic Quality Checks:
Verifies detection of:
1. Table B Forbidden terms (सामने का कार्यालय, सामने की मेज, कब्जा/कब्ज़ा, उपज, कबूतर, दरवाजे की नोक, घर में रहने वाले, घर का टेलीफोन, सत्र).
2. Formatting and token anomalies (dot leaders, spaced section numbers, empty quotes, unbalanced brackets, dangling words).
3. Entity preservation (ISBN, email, URL, LC/DDC).
4. Automated logging to human_review_flags.md.
"""

import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pytest
from translation.quality_checker import (
    check_hindi_quality,
    log_human_review_flag,
    HindiQualityReport,
    QualityIssue,
)


def test_forbidden_terms_detection():
    # 1. सामने का कार्यालय / सामने के कार्यालय (Front Office)
    rep = check_hindi_quality("Front Office operations", "होटल में सामने का कार्यालय महत्वपूर्ण है।", auto_log_flags=False)
    assert not rep.is_valid
    assert any("सामने क" in t for t in rep.forbidden_terms_found)

    rep2 = check_hindi_quality("Front office departments", "होटल में सामने के कार्यालय का महत्व है।", auto_log_flags=False)
    assert not rep2.is_valid
    assert any("सामने क" in t for t in rep2.forbidden_terms_found)

    # 1a. अग्रिम कार्यालय (Front Office)
    rep_agrim = check_hindi_quality("Front office operations", "होटल में अग्रिम कार्यालय महत्वपूर्ण है।", auto_log_flags=False)
    assert not rep_agrim.is_valid
    assert any("अग्रिम" in t for t in rep_agrim.forbidden_terms_found)

    # 1b. नगरपालिका खाता बही (City Ledger)
    rep_cl = check_hindi_quality("Transfer to city ledger", "खाते को नगरपालिका खाता बही में स्थानांतरित करें।", auto_log_flags=False)
    assert not rep_cl.is_valid
    assert any("नगरपालिका" in t for t in rep_cl.forbidden_terms_found)

    # 1b. संचालक where operator is meant
    rep_op = check_hindi_quality("Telephone operator connects call", "टेलीफोन संचालक कॉल जोड़ता है।", auto_log_flags=False)
    assert not rep_op.is_valid
    assert any("संचालक" in t for t in rep_op.forbidden_terms_found)

    # 1c. आगंतुक where guest / visitor is meant
    rep_ag = check_hindi_quality("Guest arrival", "होटल में आगंतुक आते हैं।", auto_log_flags=False)
    assert not rep_ag.is_valid
    assert any("आगंतुक" in t for t in rep_ag.forbidden_terms_found)

    # 2. सामने की मेज (Front Desk)
    rep = check_hindi_quality("Front desk agent", "सामने की मेज पर अतिथि आते हैं।", auto_log_flags=False)
    assert not rep.is_valid
    assert "सामने की मेज" in rep.forbidden_terms_found

    # 3. कब्जा / कब्ज़ा in occupancy context
    rep = check_hindi_quality("Room occupancy percentage", "इस महीने कक्ष कब्जा 85% रहा।", auto_log_flags=False)
    assert not rep.is_valid
    assert any("कब्जा" in t for t in rep.forbidden_terms_found)

    # 4. उपज in yield context
    rep = check_hindi_quality("Yield management strategies", "राजस्व उपज प्रबंधन महत्वपूर्ण है।", auto_log_flags=False)
    assert not rep.is_valid
    assert any("उपज" in t for t in rep.forbidden_terms_found)

    # 5. कबूतर (pigeon hole in hotel key rack)
    rep = check_hindi_quality("Mail and key rack pigeon hole", "कबूतर का छेद चाबियाँ रखने के लिए है।", auto_log_flags=False)
    assert not rep.is_valid
    assert "कबूतर" in rep.forbidden_terms_found

    # 6. दरवाजे की नोक (doorknob)
    rep = check_hindi_quality("Hang the tag on the doorknob", "टैग को दरवाजे की नोक पर लटकाएं।", auto_log_flags=False)
    assert not rep.is_valid
    assert "दरवाजे की नोक" in rep.forbidden_terms_found

    # 7. घर में रहने वाले (in-house guest)
    rep = check_hindi_quality("In-house guests list", "घर में रहने वाले अतिथियों की सूची तैयार करें।", auto_log_flags=False)
    assert not rep.is_valid
    assert "घर में रहने वाले" in rep.forbidden_terms_found

    # 8. घर का टेलीफोन (house telephone)
    rep = check_hindi_quality("House telephone instructions", "लॉबी में घर का टेलीफोन उपलब्ध है।", auto_log_flags=False)
    assert not rep.is_valid
    assert "घर का टेलीफोन" in rep.forbidden_terms_found

    # 9. सत्र where chapter is meant
    rep = check_hindi_quality("In this chapter we explore hotel front office", "इस सत्र में हम फ्रंट ऑफिस को समझेंगे।", auto_log_flags=False)
    assert not rep.is_valid
    assert any("सत्र" in t for t in rep.forbidden_terms_found)


def test_formatting_anomalies_detection():
    # Stray dot leaders (4 or more dots)
    rep = check_hindi_quality("Preface ......... 5", "प्रस्तावना ........ 5", auto_log_flags=False)
    assert not rep.is_valid
    assert "stray_dot_leaders" in rep.formatting_errors_found

    # Spaced numbers like "1. 2"
    rep = check_hindi_quality("1.2 Front Office", "1. 2 फ्रंट ऑफिस विभाग", auto_log_flags=False)
    assert not rep.is_valid
    assert "spaced_number" in rep.formatting_errors_found

    # Empty quote token
    rep = check_hindi_quality('The term "" is defined', 'पद "" परिभाषित है।', auto_log_flags=False)
    assert not rep.is_valid
    assert "empty_quote" in rep.formatting_errors_found

    # Unbalanced brackets
    rep = check_hindi_quality("Front Office (FO", "फ्रंट ऑफिस (एफओ", auto_log_flags=False)
    assert not rep.is_valid
    assert any("unbalanced" in e for e in rep.formatting_errors_found)

    # Dangling word at sentence end
    rep = check_hindi_quality("Front office duties.", "फ्रंट ऑफिस के कार्य और ।", auto_log_flags=False)
    assert not rep.is_valid
    assert "dangling_word" in rep.formatting_errors_found

    # Unbalanced quotes
    rep_q = check_hindi_quality("Quote test", "फ्रंट ऑफिस \"कहा गया है।", auto_log_flags=False)
    assert not rep_q.is_valid
    assert any("unbalanced" in e for e in rep_q.formatting_errors_found)

    # Untranslated English paragraph
    rep_eng = check_hindi_quality("English paragraph", "This is an untranslated English sentence left behind in the document.", auto_log_flags=False)
    assert not rep_eng.is_valid
    assert "untranslated_paragraph" in rep_eng.formatting_errors_found

    # Nukta inconsistency
    rep_nukta = check_hindi_quality("Loud voice", "लाउडस्पीकर की आवाज बहुत तेज थी।", auto_log_flags=False)
    assert not rep_nukta.is_valid
    assert "nukta_inconsistency" in rep_nukta.formatting_errors_found


def test_entity_preservation_detection():
    # Missing ISBN
    orig = "Published under ISBN 978-1-83926-051-3 by Artzbooks."
    hi_corrupt = "आर्ट्ज़बुक्स द्वारा प्रकाशित।"
    rep = check_hindi_quality(orig, hi_corrupt, auto_log_flags=False)
    assert not rep.is_valid
    assert any("ISBN" in e for e in rep.entity_mismatches_found)

    # Preserved ISBN
    hi_good = "ISBN 978-1-83926-051-3 आर्ट्ज़बुक्स द्वारा प्रकाशित।"
    rep_good = check_hindi_quality(orig, hi_good, auto_log_flags=False)
    assert not any("ISBN" in e for e in rep_good.entity_mismatches_found)

    # Missing email
    orig_email = "Contact author at editor@hospitality.ac.uk for queries."
    hi_no_email = "प्रश्नों के लिए संपादक से संपर्क करें।"
    rep_email = check_hindi_quality(orig_email, hi_no_email, auto_log_flags=False)
    assert not rep_email.is_valid
    assert any("Email" in e for e in rep_email.entity_mismatches_found)

    # Missing URL
    orig_url = "Visit https://www.hospitality-textbooks.org for resources."
    hi_no_url = "संसाधनों के लिए वेबसाइट देखें।"
    rep_url = check_hindi_quality(orig_url, hi_no_url, auto_log_flags=False)
    assert not rep_url.is_valid
    assert any("URL" in e for e in rep_url.entity_mismatches_found)


def test_valid_hindi_text_passes():
    orig = "1.2 Organizational structure of front office in a luxury hotel."
    hi = "1.2 एक लक्ज़री होटल में फ्रंट ऑफिस की संगठनात्मक संरचना।"
    rep = check_hindi_quality(orig, hi, page_number=2, auto_log_flags=False)
    assert rep.is_valid is True
    assert len(rep.issues) == 0
    assert len(rep.forbidden_terms_found) == 0


def test_human_review_logging(tmp_path):
    log_file = tmp_path / "test_review_flags.md"
    log_human_review_flag(15, "Forbidden Term", "Found कबूतर in text", file_path=str(log_file))
    assert log_file.exists()
    content = log_file.read_text(encoding="utf-8")
    assert "# Human Review Flags" in content
    assert "Page 15" in content
    assert "Forbidden Term" in content
    assert "Found कबूतर in text" in content


def test_missing_content_noun_flagging():
    orig = "The structure establishes decision-making accountability and operational responsibility."
    hi_incomplete = "संरचना निर्णय लेने की जवाबदेही स्थापित करती है।"
    rep = check_hindi_quality(orig, hi_incomplete, page_number=12, auto_log_flags=False)
    assert not rep.is_valid
    assert "responsibility" in rep.missing_nouns_found
    assert any(iss.category == "missing_noun" for iss in rep.issues)
