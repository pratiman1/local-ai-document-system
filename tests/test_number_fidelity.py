"""Numbers must count as equal however they are written, and a real change must never pass."""

import sys
import time
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.languages import SUPPORTED_LANGUAGES
from config.number_words import CARDINALS
from services.book_quality_benchmark import analyze_page_word_readability
from services.enhance_safety_checker import EnhanceSafetyChecker
from services.number_fidelity import AMBIGUOUS_WORDS, compare_numbers

SAME_NUMBERS = [
    # native digits, alone or attached to a word
    ("hin", "in 1756", "१७५६ में"),
    ("hin", "in 1756", "1756में"),
    ("mar", "in 1756", "१७५६ मध्ये"),
    ("ben", "in 1756", "১৭৫৬ সালে"),
    ("asm", "in 1756", "১৭৫৬ চনত"),
    ("guj", "in 1756", "૧૭૫૬ માં"),
    ("pan", "in 1756", "੧੭੫੬ ਵਿੱਚ"),
    ("ori", "in 1756", "୧୭୫୬ ରେ"),
    ("tam", "in 1756", "௧௭௫௬ இல்"),
    ("tel", "in 1756", "౧౭౫౬ లో"),
    ("kan", "in 1756", "೧೭೫೬ ರಲ್ಲಿ"),
    ("mal", "in 1756", "൧൭൫൬ ൽ"),
    ("urd", "in 1756", "۱۷۵۶ میں"),
    # lakh and crore
    ("hin", "sold 1,250,000 copies", "12,50,000 प्रतियाँ बिकीं"),
    ("hin", "sold 1,250,000 copies", "१२.५ लाख प्रतियाँ बिकीं"),
    ("hin", "5 million people", "50 लाख लोग"),
    ("hin", "520,000 people", "5 लाख 20 हज़ार लोग"),
    ("hin", "5-10 million people", "50 लाख से 1 करोड़ लोग"),
    ("tel", "50 million people", "5 కోట్ల మంది"),
    ("mal", "50 million people", "5 കോടി ജനങ്ങൾ"),
    ("urd", "25,000 people", "۲۵،۰۰۰ لوگ"),
    ("hin", "5 Arab countries", "5 अरब देश"),
    ("hin", "5 symptoms and 3 goals", "5 लक्षण और 3 लक्ष्य"),
    # dates
    ("hin", "On 26/01/1950", "26-01-1950 को"),
    ("hin", "On 26/01/1950", "२६ जनवरी १९५० को"),
    ("tam", "On 1950-01-26", "26 ஜனவரி 1950 அன்று"),
    ("hin", "On January 26, 1950", "26 जनवरी 1950 को"),
    ("hin", "during 1756-57", "1756-1757 के दौरान"),
    # verse references
    ("hin", "Gita 2.47", "गीता २:४७"),
    ("hin", "Gita 2.47", "गीता, अध्याय 2, श्लोक 47"),
    # words and Roman numerals
    ("hin", "the 19th century", "उन्नीसवीं सदी"),
    ("mar", "the 19th century", "एकोणिसाव्या शतकात"),
    ("ben", "the 19th century", "ঊনবিংশ শতাব্দী"),
    ("hin", "5 kings", "पांच राजा"),
    ("hin", "three kings", "3 राजा"),
    ("hin", "three hundred and fifty men", "350 आदमी"),
    ("hin", "150,000 men", "डेढ़ लाख आदमी"),
    ("hin", "3.5 years", "साढ़े तीन साल"),
    ("tel", "47 boys", "నలభై ఏడు పిల్లలు"),
    ("tel", "26 years old", "ఇరవై ఆరేళ్ల వయసు"),
    ("tel", "20 years", "ఇరవయ్యేళ్లు"),
    ("tel", "over 100 years", "వందేళ్లకు పైగా"),
    ("tel", "over 100 people", "వందకు పైగా"),
    ("tel", "100 percent", "నూటికి నూరు శాతం"),
    ("tel", "10,000 people", "పదివేల మంది"),
    ("tel", "500 people", "ఐదువందల మంది"),
    ("tel", "10 people", "పదిమంది"),
    ("tel", "the 21st century", "ఇరవై ఒకటవ శతాబ్దం"),
    ("tel", "the 5th day", "ఐదో రోజు"),
    ("tam", "300 men", "முந்நூறு பேர்"),
    ("hin", "Chapter IV", "अध्याय 4"),
    ("hin", "Henry VIII", "हेनरी 8वें"),
    ("hin", "CO2 rose by 5%", "कार्बन डाइऑक्साइड 5 प्रतिशत बढ़ी"),
]

DIFFERENT_NUMBERS = [
    ("hin", "In 1756", "1765 में"),
    ("hin", "In 1756", "१७६५ में"),
    ("hin", "In 1756 he won", "वह जीता"),
    ("hin", "In 1756 he won", "1756 में वह 99 बार जीता"),
    ("hin", "5 cows and 5 goats", "5 गाय और 6 बकरियाँ"),
    ("hin", "5 cows and 5 goats", "5 गाय और बकरियाँ"),
    ("hin", "5 million people", "5 हजार लोग"),
    ("hin", "5 million people", "5 लोग"),
    ("hin", "5.5 lakh", "5 लाख"),
    ("hin", "12,50,000", "1,25,000"),
    ("hin", "Gita 2.47", "गीता २.७४"),
    ("hin", "3.5 kg", "35 किलो"),
    ("hin", "3.5 kg", "3 या 5 किलो"),
    ("hin", "On 26/01/1950", "26 फरवरी 1950 को"),
    ("hin", "On 26/01/1950", "26/02/1950 को"),
    ("hin", "Section 1.2.3", "धारा 1.3.2"),
    ("hin", "Call 0120 555", "120 555 पर कॉल करें"),
    ("hin", "the 19th century", "अठारहवीं सदी"),
    ("hin", "5 kings", "चार राजा"),
    # "एक" is mostly an article, and Tamil "ஆறு" is also a river: neither proves a digit was kept
    ("tel", "10,000 people", "పదిమంది"),
    ("tel", "100 people", "ఐదువందల మంది"),
    ("tel", "26 years old", "ఇరవై ఏడేళ్ల వయసు"),
    ("tel", "500 people", "వందలాది మంది"),
    ("hin", "a king had 1 horse", "एक राजा के पास घोड़ा था"),
    ("tam", "6 boats on the river", "ஆறு மீது படகுகள்"),
]


@pytest.mark.parametrize("lang,source,output", SAME_NUMBERS)
def test_same_number_written_differently_is_not_a_mismatch(lang, source, output):
    assert compare_numbers(source, output, target_lang=lang) == ([], [])


@pytest.mark.parametrize("lang,source,output", DIFFERENT_NUMBERS)
def test_changed_missing_or_invented_number_is_reported(lang, source, output):
    diff = compare_numbers(source, output, target_lang=lang)
    assert diff.missing or diff.added


@pytest.mark.parametrize("lang", sorted(CARDINALS))
def test_number_words_of_every_language(lang):
    for n, word in enumerate(CARDINALS[lang].split("|")):
        if any(part in AMBIGUOUS_WORDS for part in word.split()):
            continue
        assert compare_numbers(f"No. {n} here", word, target_lang=lang) == ([], []), (n, word)
        assert compare_numbers(f"No. {n + 1} here", word, target_lang=lang).missing, (n + 1, word)


def test_every_supported_indian_language_has_number_words():
    assert set(CARDINALS) == {code for code, info in SUPPORTED_LANGUAGES.items() if info.is_indic}


def test_safety_checker_accepts_a_draft_number_corrected_from_the_source():
    flags = EnhanceSafetyChecker.check_safety(
        source_text="She graduated in 1995.",
        current_text="वह 1999 में स्नातक हुईं।",
        enhanced_text="वह 1995 में स्नातक हुईं।",
        target_lang="hin",
    )["flags"]
    assert not any("umber" in f for f in flags)


def test_safety_checker_does_not_excuse_a_loss_when_the_source_has_no_numbers():
    flags = EnhanceSafetyChecker.check_safety(
        source_text="She graduated early.",
        current_text="वह 1995 में स्नातक हुईं।",
        enhanced_text="वह जल्दी स्नातक हुईं।",
        target_lang="hin",
    )["flags"]
    assert any("Number mismatch" in f for f in flags)


def test_benchmark_no_longer_reports_native_digits_as_missing():
    good = analyze_page_word_readability("The fort fell in 1756.", "किला १७५६ में गिर गया।", target_lang="hin")
    bad = analyze_page_word_readability("The fort fell in 1756.", "किला १७६५ में गिर गया।", target_lang="hin")
    assert good["missing_numbers"] == []
    assert bad["missing_numbers"] == ["1756"]


@pytest.mark.parametrize(
    "text",
    ["5" + "\t" * 20000 + ".", "5 lakh 3" + "\t" * 20000 + ".", "5" + "\t" * 20000 + "-5", "00," * 20000, "0" * 20000 + ","],
    ids=["tabs", "tabs-after-unit", "tabs-before-dash", "comma-groups", "zeros"],
)
def test_long_runs_do_not_make_the_check_slow(text):
    # Took over 10 seconds each for tabs and comma groups when the patterns could backtrack.
    started = time.perf_counter()
    compare_numbers(text, "6")
    compare_numbers("6", text)
    assert time.perf_counter() - started < 4


def test_a_changed_digit_in_a_very_long_number_is_still_found():
    number = "1234567890" * 10
    assert not compare_numbers(number, number)[0]
    changed = number[:70] + "9" + number[71:]
    assert compare_numbers(number, changed)[0]
