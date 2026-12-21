"""
config/language_profiles.py
---------------------------
Central language-profile registry covering all 13 supported languages in KLINGUA AI
(`eng`, `hin`, `tam`, `tel`, `mar`, `ben`, `guj`, `pan`, `kan`, `mal`, `ori`, `asm`, `urd`).

Provides script Unicode blocks, RTL direction, sentence terminators, family-specific
grammar & register checklists, common MT calques, and seed academic/biographical terms
for Pass-2 bilingual editing, 9-category QA validation, and Terminology Management.

100% pure-Python — zero PySide6 and zero `streamlit` imports.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Tuple

from config.languages import SUPPORTED_LANGUAGES


@dataclass(frozen=True)
class LanguageProfile:
    code: str
    name: str
    native_name: str
    script_name: str
    family: str  # indo_aryan | eastern_indic | dravidian | perso_arabic | latin
    is_rtl: bool
    sentence_terminator: str
    unicode_ranges: Tuple[Tuple[int, int], ...]
    grammar_checklist: str
    common_calques: Tuple[Tuple[str, str], ...] = ()
    default_academic_terms: Dict[str, str] = field(default_factory=dict)


_LANG_ALIASES: Dict[str, str] = {
    "hi": "hin", "hindi": "hin",
    "mr": "mar", "marathi": "mar",
    "bn": "ben", "bengali": "ben",
    "as": "asm", "assamese": "asm",
    "or": "ori", "odia": "ori", "oriya": "ori",
    "pa": "pan", "punjabi": "pan",
    "gu": "guj", "gujarati": "guj",
    "ta": "tam", "tamil": "tam",
    "te": "tel", "telugu": "tel",
    "kn": "kan", "kannada": "kan",
    "ml": "mal", "malayalam": "mal",
    "ur": "urd", "urdu": "urd",
    "en": "eng", "english": "eng",
}

_PROTECTED_TOKEN_RE = re.compile(
    r"https?://\S+|\bwww\.\S+|[\w.+-]+@[\w.-]+\.\w+"
    r"|\b[A-Z]{2,8}(?:-\d+)?\b"
    r"|\b\d+(?:[.,:/-]\d+)*%?\b",
)

# Common proper/brand/metadata words allowed in Latin inside Indic text
_LATIN_ALLOWLIST_LOW = frozenset({
    "isbn", "issn", "http", "https", "www", "pdf", "docx", "xlsx", "pptx", "json", "html",
    "covid", "unesco", "unicef", "isro", "nasa", "niti", "sebi", "nato", "asean", "saarc",
    "brics", "ussr", "unsc", "iaea", "opec", "drdo", "barc", "ctbt", "oecd", "interpol",
    "ieee", "dna", "rna", "mrna", "atp", "fret", "secis", "xna", "pcr", "elisa", "hplc",
    "iupac", "ph", "ltd", "pvt", "llp", "inc", "corp", "plc", "gmbh", "univ", "press",
    "vol", "pp", "ed", "eds", "ibid", "et", "al", "fig", "table", "page", "pages",
    "affymetrix", "google", "microsoft", "linux", "python", "android", "iphone",
})

LANGUAGE_PROFILES: Dict[str, LanguageProfile] = {
    "hin": LanguageProfile(
        code="hin",
        name="Hindi",
        native_name="हिन्दी",
        script_name="Devanagari",
        family="indo_aryan",
        is_rtl=False,
        sentence_terminator="।",
        unicode_ranges=((0x0900, 0x097F),),
        grammar_checklist=(
            "Use formal, natural book-grade Hindi in SOV word order. "
            "Verify exact masculine/feminine gender, singular/plural number, tense, ergative 'ने', "
            "postpositions (का/की/के, में, से, पर), and verb agreement. "
            "Keep consistent honorifics (आप/वे rather than mixing तुम/तू). "
            "Use Devanagari danda `।` at sentence ends while preserving dots in abbreviations (`डॉ.`, `प्रो.`, `वोल.`)."
        ),
        common_calques=(
            ("Literal passive calque ('द्वारा किया गया था')", r"द्वारा\s+किया\s+गया\s+था"),
            ("Literal filler ('यह कहा जा सकता है कि')", r"यह\s+कहा\s+जा\s+सकता\s+है\s+कि"),
            ("Literal filler ('यह ध्यान देने योग्य है कि')", r"यह\s+ध्यान\s+देने\s+योग्य\s+है\s+कि"),
            ("Wordy calque ('इस तथ्य के बावजूद कि')", r"इस\s+तथ्य\s+के\s+बावजूद\s+कि"),
            ("Literal idiom ('दिन के अंत में')", r"दिन\s+के\s+अंत\s+में"),
            ("Literal idiom ('अपना मन बना')", r"अपना\s+मन\s+बना(?:या|ली|लिया)"),
            ("MT cliché ('एक महत्वपूर्ण भूमिका निभाता')", r"एक\s+महत्वपूर्ण\s+भूमिका\s+निभाता"),
        ),
        default_academic_terms={
            "Social Worker": "सामाजिक कार्यकर्ता",
            "Social Work": "सामाजिक कार्य",
            "Biography": "जीवनी",
            "University": "विश्वविद्यालय",
            "Institution": "संस्थान",
            "Research": "शोध",
            "Professor": "प्रोफेसर",
            "Society": "समाज",
        },
    ),
    "mar": LanguageProfile(
        code="mar",
        name="Marathi",
        native_name="मराठी",
        script_name="Devanagari",
        family="indo_aryan",
        is_rtl=False,
        sentence_terminator=".",
        unicode_ranges=((0x0900, 0x097F),),
        grammar_checklist=(
            "Use standard formal Marathi (शुद्ध प्रमाण मराठी) in natural SOV order. "
            "Verify all 3 grammatical genders (पुल्लिंगी/स्त्रीलिंगी/नपुंसकलिंगी), number, tense, "
            "ergative 'ने/नी' constructions, and Marathi-specific retroflex 'ळ' & anusvara usage. "
            "Keep consistent formal register (तुम्ही/आपण) and do not leak Hindi phrasing or verbs."
        ),
        common_calques=(
            ("Hindi verb bleed ('है'/'हैं')", r"(?:^|\s)(?:है|हैं|था|थी|थे)(?=\s|[.!?।]|$)"),
            ("Literal passive calque ('द्वारे केले गेले होते')", r"द्वारे\s+केले\s+गेले\s+होते"),
        ),
        default_academic_terms={
            "Social Worker": "सामाजिक कार्यकर्ते",
            "Social Work": "समाजकार्य",
            "Biography": "चरित्र",
            "University": "विद्यापीठ",
            "Institution": "संस्था",
            "Research": "संशोधन",
        },
    ),
    "guj": LanguageProfile(
        code="guj",
        name="Gujarati",
        native_name="ગુજરાતી",
        script_name="Gujarati",
        family="indo_aryan",
        is_rtl=False,
        sentence_terminator=".",
        unicode_ranges=((0x0A80, 0x0AFF),),
        grammar_checklist=(
            "Use formal published-book Gujarati in natural SOV order. "
            "Verify all 3 genders (પુલ્લિંગ/સ્ત્રીલિંગ/નપુંસકલિંગ), number, tense, postpositions, "
            "and consistent respectful honorifics (તમે/આપ). End sentences with ASCII period `.` (never Devanagari `।`)."
        ),
        common_calques=(
            ("Literal passive calque ('દ્વારા કરવામાં આવ્યું હતું')", r"દ્વારા\s+કરવામાં\s+આવ્યું\s+હતું"),
        ),
        default_academic_terms={
            "Social Worker": "સામાજિક કાર્યકર",
            "Social Work": "સામાજિક કાર્ય",
            "Biography": "જીવનચરિત્ર",
            "University": "યુનિવર્સિટી",
            "Research": "સંશોધન",
        },
    ),
    "pan": LanguageProfile(
        code="pan",
        name="Punjabi",
        native_name="ਪੰਜਾਬੀ",
        script_name="Gurmukhi",
        family="indo_aryan",
        is_rtl=False,
        sentence_terminator="।",
        unicode_ranges=((0x0A00, 0x0A7F),),
        grammar_checklist=(
            "Use formal standard Punjabi in Gurmukhi script with natural SOV order. "
            "Verify masculine/feminine gender, number, tense, postpositions (ਨੇ/ਦਾ/ਦੀ/ਦੇ), "
            "proper bindi/tippi/addak diacritics, and honorific consistency (ਤੁਸੀਂ). Use danda `।`."
        ),
        common_calques=(
            ("Literal passive calque ('ਦੁਆਰਾ ਕੀਤਾ ਗਿਆ ਸੀ')", r"ਦੁਆਰਾ\s+ਕੀਤਾ\s+ਗਿਆ\s+ਸੀ"),
        ),
        default_academic_terms={
            "Social Worker": "ਸਮਾਜਿਕ ਕਾਰਕੁਨ",
            "Social Work": "ਸਮਾਜਿਕ ਕਾਰਜ",
            "Biography": "ਜੀਵਨੀ",
            "University": "ਯੂਨੀਵਰਸਿਟੀ",
            "Research": "ਖੋਜ",
        },
    ),
    "ben": LanguageProfile(
        code="ben",
        name="Bengali",
        native_name="বাংলা",
        script_name="Bengali",
        family="eastern_indic",
        is_rtl=False,
        sentence_terminator="।",
        unicode_ranges=((0x0980, 0x09FF),),
        grammar_checklist=(
            "Use polished formal Chalit Bhasha (চলিত ভাষা) suitable for published Bengali books. "
            "Verify verb person/honorific agreement (আপনি/তিনি vs তুমি/সে), classifier suffixes (-টি/-টা/-জন), "
            "natural SOV clause flow, and Bengali danda `।` sentence terminator."
        ),
        common_calques=(
            ("Literal passive calque ('দ্বারা করা হয়েছিল')", r"দ্বারা\s+করা\s+হয়েছিল"),
            ("MT filler ('এটা বলা যেতে পারে যে')", r"এটা\s+বলা\s+যেতে\s+পারে\s+যে"),
        ),
        default_academic_terms={
            "Social Worker": "সমাজকর্মী",
            "Social Work": "সমাজকর্ম",
            "Biography": "জীবনী",
            "University": "বিশ্ববিদ্যালয়",
            "Research": "গবেষণা",
        },
    ),
    "asm": LanguageProfile(
        code="asm",
        name="Assamese",
        native_name="অসমীয়া",
        script_name="Bengali-Assamese",
        family="eastern_indic",
        is_rtl=False,
        sentence_terminator="।",
        unicode_ranges=((0x0980, 0x09FF),),
        grammar_checklist=(
            "Use authentic standard Assamese (প্ৰামাণিক অসমীয়া) — keep Assamese `ৰ` and `ৱ` (never replace with Bengali `র`/`ব`). "
            "Verify verb person/honorific agreement, Assamese classifiers (-জন/-টো/-খন), natural SOV flow, and danda `।`."
        ),
        common_calques=(
            ("Bengali 'র' bleed instead of Assamese 'ৰ'", r"র"),
        ),
        default_academic_terms={
            "Social Worker": "সমাজকৰ্মী",
            "Social Work": "সমাজকৰ্ম",
            "Biography": "জীৱনী",
            "University": "বিশ্ববিদ্যালয়",
            "Research": "গৱেষণা",
        },
    ),
    "ori": LanguageProfile(
        code="ori",
        name="Odia",
        native_name="ଓଡ଼ିଆ",
        script_name="Odia",
        family="eastern_indic",
        is_rtl=False,
        sentence_terminator="।",
        unicode_ranges=((0x0B00, 0x0B7F),),
        grammar_checklist=(
            "Use formal published-book Odia (ମାନକ ଓଡ଼ିଆ) in natural SOV word order. "
            "Verify verb person/honorific agreement (ଆପଣ/ସେମାନେ), classifiers, postpositions, and danda `।`."
        ),
        common_calques=(
            ("Literal passive calque ('ଦ୍ୱାରା କରାଯାଇଥିଲା')", r"ଦ୍ୱାରା\s+କରାଯାଇଥିଲା"),
        ),
        default_academic_terms={
            "Social Worker": "ସାମାଜିକ କର୍ମୀ",
            "Social Work": "ସାମାଜିକ କାର୍ଯ୍ୟ",
            "Biography": "ଜୀବନୀ",
            "University": "ବିଶ୍ୱବିଦ୍ୟାଳୟ",
            "Research": "ଗବେଷଣା",
        },
    ),
    "tel": LanguageProfile(
        code="tel",
        name="Telugu",
        native_name="తెలుగు",
        script_name="Telugu",
        family="dravidian",
        is_rtl=False,
        sentence_terminator=".",
        unicode_ranges=((0x0C00, 0x0C7F),),
        grammar_checklist=(
            "Use polished formal written Telugu (వ్యావహారిక ప్రామాణిక తెలుగు) suitable for published books. "
            "Verify Dravidian agglutinative case suffixes (-ను/-లో/-తో/-కి/-కు), gender/number/person verb endings "
            "(అతడు/ఆమె/వారు), natural SOV chaining, and avoid literal English passive constructions. "
            "End sentences with ASCII period `.` (never Devanagari `।` or Arabic `،`)."
        ),
        common_calques=(
            ("Literal passive calque ('ద్వారా చేయబడింది')", r"ద్వారా\s+చేయబడింది"),
            ("Literal 'Contd...' mistranslation ('అయినప్పటికీ...')", r"^\s*అయినప్పటికీ\s*(?:\.\.\.|…)"),
        ),
        default_academic_terms={
            "Social Worker": "సామాజిక కార్యకర్త",
            "Social Work": "సామాజిక సేవ",
            "Biography": "జీవిత చరిత్ర",
            "University": "విశ్వవిద్యాలయం",
            "Research": "పరిశోధన",
        },
    ),
    "tam": LanguageProfile(
        code="tam",
        name="Tamil",
        native_name="தமிழ்",
        script_name="Tamil",
        family="dravidian",
        is_rtl=False,
        sentence_terminator=".",
        unicode_ranges=((0x0B80, 0x0BFF),),
        grammar_checklist=(
            "Use clear formal written Tamil (செந்தமிழ் / நவீன இலக்கியத் தமிழ்) suitable for published books. "
            "Verify sandhi (வல்லினம் மிகும்/மிகா இடங்கள்), case suffixes, gender/number/honorific verb endings "
            "(அவர்/அவர்கள்), and natural SOV flow. Use ASCII period `.` (never Devanagari `।`)."
        ),
        common_calques=(
            ("Literal passive calque ('மூலம் செய்யப்பட்டது')", r"மூலம்\s+செய்யப்பட்டது"),
        ),
        default_academic_terms={
            "Social Worker": "சமூகப் பணியாளர்",
            "Social Work": "சமூகப் பணி",
            "Biography": "வாழ்க்கை வரலாறு",
            "University": "பல்கலைக்கழகம்",
            "Research": "ஆராய்ச்சி",
        },
    ),
    "kan": LanguageProfile(
        code="kan",
        name="Kannada",
        native_name="ಕನ್ನಡ",
        script_name="Kannada",
        family="dravidian",
        is_rtl=False,
        sentence_terminator=".",
        unicode_ranges=((0x0C80, 0x0CFF),),
        grammar_checklist=(
            "Use formal standard written Kannada (ಗ್ರಾಂಥಿಕ/ಪ್ರಮಾಣಿತ ಕನ್ನಡ) in natural SOV order. "
            "Verify agglutinative case suffixes, gender/number/honorific verb endings, natural clause linking, "
            "and avoid literal English passives. Use ASCII period `.` (never Devanagari `।`)."
        ),
        common_calques=(
            ("Literal passive calque ('ಮೂಲಕ ಮಾಡಲ್ಪಟ್ಟಿತು')", r"ಮೂಲಕ\s+ಮಾಡಲ್ಪಟ್ಟಿತು"),
        ),
        default_academic_terms={
            "Social Worker": "ಸಾಮಾಜಿಕ ಕಾರ್ಯಕರ್ತ",
            "Social Work": "ಸಾಮಾಜಿಕ ಕಾರ್ಯ",
            "Biography": "ಜೀವನಚರಿತ್ರೆ",
            "University": "ವಿಶ್ವವಿದ್ಯಾಲಯ",
            "Research": "ಸಂಶೋಧನೆ",
        },
    ),
    "mal": LanguageProfile(
        code="mal",
        name="Malayalam",
        native_name="മലയാളം",
        script_name="Malayalam",
        family="dravidian",
        is_rtl=False,
        sentence_terminator=".",
        unicode_ranges=((0x0D00, 0x0D7F),),
        grammar_checklist=(
            "Use formal literary Malayalam (പ്രമാണ മലയാളം) in natural SOV order. "
            "Verify proper chillu letters, case suffixes, tense/aspect endings, respectful register, "
            "and avoid literal English passive calques. Use ASCII period `.` (never Devanagari `।`)."
        ),
        common_calques=(
            ("Literal passive calque ('വഴി ചെയ്യപ്പെട്ടു')", r"വഴി\s+ചെയ്യപ്പെട്ടു"),
        ),
        default_academic_terms={
            "Social Worker": "സാമൂഹിക പ്രവർത്തകൻ",
            "Social Work": "സാമൂഹിക പ്രവർത്തനം",
            "Biography": "ജീവചരിത്രം",
            "University": "സർവ്വകലാശാല",
            "Research": "ഗവേഷണം",
        },
    ),
    "urd": LanguageProfile(
        code="urd",
        name="Urdu",
        native_name="اردو",
        script_name="Perso-Arabic (Nastaliq RTL)",
        family="perso_arabic",
        is_rtl=True,
        sentence_terminator="۔",
        unicode_ranges=((0x0600, 0x06FF), (0x0750, 0x077F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)),
        grammar_checklist=(
            "Use polished formal literary Urdu (فصیح اردو) in right-to-left Perso-Arabic script. "
            "Verify masculine/feminine gender, singular/plural, tense, izafat/postposition agreement, "
            "and respectful register (آپ). Strictly preserve Urdu punctuation (`،`, `؟`, `۔`) and never insert Devanagari `।`."
        ),
        common_calques=(
            ("Literal passive calque ('کے ذریعے کیا گیا تھا')", r"کے\s+ذریعے\s+کیا\s+گیا\s+تھا"),
        ),
        default_academic_terms={
            "Social Worker": "سماجی کارکن",
            "Social Work": "سماجی بہبود",
            "Biography": "سوانح عمری",
            "University": "یونیورسٹی",
            "Research": "تحقیق",
        },
    ),
    "eng": LanguageProfile(
        code="eng",
        name="English",
        native_name="English",
        script_name="Latin",
        family="latin",
        is_rtl=False,
        sentence_terminator=".",
        unicode_ranges=((0x0041, 0x005A), (0x0061, 0x007A)),
        grammar_checklist=(
            "Use crisp, publication-grade literary English in natural SVO order. "
            "Verify article usage (a/an/the), subject-verb agreement, tense consistency, "
            "and idiomatic clarity without inventing or omitting facts."
        ),
        common_calques=(
            ("AI filler ('it is important to note')", r"\bit\s+is\s+important\s+to\s+note\b"),
            ("AI cliché ('delve into')", r"\bdelve\s+into\b"),
            ("AI cliché ('tapestry of')", r"\btapestry\s+of\b"),
            ("AI transition overuse ('furthermore,')", r"\bfurthermore\s*,"),
        ),
        default_academic_terms={},
    ),
}


def normalize_lang_code(code: str) -> str:
    clean = (code or "eng").strip().lower().split("_")[0].split("-")[0]
    return _LANG_ALIASES.get(clean, clean)


def get_language_profile(code: str) -> LanguageProfile:
    norm = normalize_lang_code(code)
    if norm in LANGUAGE_PROFILES:
        return LANGUAGE_PROFILES[norm]
    if norm in SUPPORTED_LANGUAGES:
        info = SUPPORTED_LANGUAGES[norm]
        return LanguageProfile(
            code=norm,
            name=info.name,
            native_name=info.native_name,
            script_name=info.name,
            family="indo_aryan" if info.is_indic else "latin",
            is_rtl=(norm == "urd"),
            sentence_terminator=".",
            unicode_ranges=((0x0041, 0x007A),) if not info.is_indic else (),
            grammar_checklist=f"Use formal, natural, grammatically accurate published-book {info.name}.",
        )
    return LANGUAGE_PROFILES["eng"]


def _in_ranges(cp: int, ranges: Tuple[Tuple[int, int], ...]) -> bool:
    for lo, hi in ranges:
        if lo <= cp <= hi:
            return True
    return False


def count_target_script_chars(text: str, lang_code: str) -> Tuple[int, int]:
    """
    Counts `(in_script_letters, foreign_script_letters)` while ignoring protected literals
    (URLs, emails, digits, acronyms, and common brand/metadata tokens).
    """
    profile = get_language_profile(lang_code)
    cleaned = _PROTECTED_TOKEN_RE.sub(" ", text or "")
    # For non-Latin scripts, drop allowlisted Latin acronyms/metadata words
    if profile.family != "latin":
        cleaned = re.sub(
            r"\b[A-Za-z]{2,}\b",
            lambda m: " " if m.group(0).lower() in _LATIN_ALLOWLIST_LOW else m.group(0),
            cleaned,
        )

    in_script = 0
    foreign = 0
    for ch in cleaned:
        if not ch.isalpha():
            continue
        cp = ord(ch)
        if profile.unicode_ranges and _in_ranges(cp, profile.unicode_ranges):
            in_script += 1
        elif profile.family == "latin" and (0x00C0 <= cp <= 0x024F):
            in_script += 1
        else:
            foreign += 1
    return in_script, foreign
