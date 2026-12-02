"""
translation/indictrans2_mapping.py
----------------------------------
Language code normalization, mapping, and script resolution for AI4Bharat IndicTrans2.
Converts application 2-letter ISO-639-1, 3-letter ISO-639-2/3, or Flores-200 language codes
to canonical 3-letter app codes ('eng', 'hin', 'tam', ...) and IndicTrans2 Flores-200
format ('hin_Deva', 'tam_Taml', 'eng_Latn').
Determines model direction: 'en-indic', 'indic-en', 'indic-indic', or 'same_language'.

Does not modify config/languages.py.
"""

from typing import Dict, Optional, Set, Tuple


# Map application 3-letter codes to IndicTrans2 Flores-200 codes (lang_Script)
APP_TO_INDICTRANS_LANG: Dict[str, str] = {
    "eng": "eng_Latn",
    "hin": "hin_Deva",
    "tam": "tam_Taml",
    "tel": "tel_Telu",
    "mar": "mar_Deva",
    "ben": "ben_Beng",
    "guj": "guj_Gujr",
    "pan": "pan_Guru",
    "kan": "kan_Knda",
    "mal": "mal_Mlym",
    "ori": "ory_Orya",  # Flores-200 uses 'ory_Orya' for Odia
    "asm": "asm_Beng",
    "urd": "urd_Arab",
}

# Reverse mapping from IndicTrans2 Flores-200 code to application 3-letter code
INDICTRANS_TO_APP_LANG: Dict[str, str] = {
    v: k for k, v in APP_TO_INDICTRANS_LANG.items()
}

# ISO-639-1 (2-letter) and alternate ISO-639-3 aliases -> canonical 3-letter app codes
LANGUAGE_CODE_ALIASES: Dict[str, str] = {
    "en": "eng",
    "english": "eng",
    "hi": "hin",
    "hindi": "hin",
    "ta": "tam",
    "tamil": "tam",
    "te": "tel",
    "telugu": "tel",
    "mr": "mar",
    "marathi": "mar",
    "bn": "ben",
    "bengali": "ben",
    "gu": "guj",
    "gujarati": "guj",
    "pa": "pan",
    "punjabi": "pan",
    "kn": "kan",
    "kannada": "kan",
    "ml": "mal",
    "malayalam": "mal",
    "or": "ori",
    "ory": "ori",
    "odia": "ori",
    "as": "asm",
    "assamese": "asm",
    "ur": "urd",
    "urdu": "urd",
}

# Expected dominant Unicode script name (matching translation.language_detector.SCRIPT_RANGES)
TARGET_LANG_EXPECTED_SCRIPT: Dict[str, str] = {
    "eng": "Latin",
    "hin": "Devanagari",
    "mar": "Devanagari",
    "tam": "Tamil",
    "tel": "Telugu",
    "ben": "Bengali",
    "asm": "Bengali",
    "guj": "Gujarati",
    "pan": "Gurmukhi",
    "kan": "Kannada",
    "mal": "Malayalam",
    "ori": "Odia",
    "urd": "Urdu",
}

# Unicode codepoint ranges per expected script for script-validation checks
EXPECTED_SCRIPT_RANGES: Dict[str, Tuple[int, int]] = {
    "Latin": (0x0041, 0x007A),
    "Devanagari": (0x0900, 0x097F),
    "Bengali": (0x0980, 0x09FF),
    "Gurmukhi": (0x0A00, 0x0A7F),
    "Gujarati": (0x0A80, 0x0AFF),
    "Odia": (0x0B00, 0x0B7F),
    "Tamil": (0x0B80, 0x0BFF),
    "Telugu": (0x0C00, 0x0C7F),
    "Kannada": (0x0C80, 0x0CFF),
    "Malayalam": (0x0D00, 0x0D7F),
    "Urdu": (0x0600, 0x06FF),
}

# Set of all Indic 3-letter codes supported in the application
INDIC_APP_LANGS: Set[str] = {
    "hin", "tam", "tel", "mar", "ben",
    "guj", "pan", "kan", "mal", "ori", "asm", "urd"
}

# Human-readable labels for the 3 model directions
DIRECTION_NAMES: Dict[str, str] = {
    "en-indic": "English to Indic (22 languages)",
    "indic-en": "Indic to English (22 languages)",
    "indic-indic": "Indic to Indic (Direct Indian Language Translation)",
}

# Approximate download and disk sizes for IndicTrans2 distilled models
MODEL_SIZES_INFO: Dict[str, Dict[str, str]] = {
    "en-indic": {
        "params": "200M (distilled)",
        "download_size": "~800 MB - 1 GB",
        "disk_size": "~850 MB",
        "huggingface_repo": "ai4bharat/indictrans2-en-indic-dist-200M",
    },
    "indic-en": {
        "params": "200M (distilled)",
        "download_size": "~800 MB - 1 GB",
        "disk_size": "~850 MB",
        "huggingface_repo": "ai4bharat/indictrans2-indic-en-dist-200M",
    },
    "indic-indic": {
        "params": "320M (distilled)",
        "download_size": "~1.2 GB - 1.5 GB",
        "disk_size": "~1.4 GB",
        "huggingface_repo": "ai4bharat/indictrans2-indic-indic-dist-320M",
    },
}


def normalize_language_code(code: Optional[str]) -> str:
    """
    Normalizes any supported 2-letter ISO-639-1, 3-letter ISO-639-2/3, language name,
    or Flores-200 code (e.g., 'hi', 'hin', 'HIN', 'hin_Deva', 'en', 'eng_Latn', 'ory')
    into the canonical lowercase 3-letter application code (e.g., 'hin', 'eng', 'ori').
    Unknown codes are returned lowercased and stripped without crashing.
    """
    if not code or not isinstance(code, str):
        return ""
    raw = code.strip()
    if raw in INDICTRANS_TO_APP_LANG:
        return INDICTRANS_TO_APP_LANG[raw]
    lower = raw.lower()
    # Case-insensitive Flores-200 check (e.g. 'hin_deva')
    for flores, app_code in INDICTRANS_TO_APP_LANG.items():
        if flores.lower() == lower:
            return app_code
    if lower in APP_TO_INDICTRANS_LANG:
        return lower
    return LANGUAGE_CODE_ALIASES.get(lower, lower)


def get_expected_script(lang_code: str) -> Optional[str]:
    """Returns the expected Unicode script name for a normalized language code."""
    return TARGET_LANG_EXPECTED_SCRIPT.get(normalize_language_code(lang_code))


def app_code_to_indictrans(code: str) -> Optional[str]:
    """Converts an application language code (e.g. 'hin' or 'hi') to IndicTrans2 Flores-200 ('hin_Deva')."""
    return APP_TO_INDICTRANS_LANG.get(normalize_language_code(code))


def indictrans_to_app_code(flores_code: str) -> Optional[str]:
    """Converts a Flores-200 code (e.g. 'hin_Deva') to application 3-letter code ('hin')."""
    if not flores_code:
        return None
    stripped = flores_code.strip()
    if stripped in INDICTRANS_TO_APP_LANG:
        return INDICTRANS_TO_APP_LANG[stripped]
    for flores, app_code in INDICTRANS_TO_APP_LANG.items():
        if flores.lower() == stripped.lower():
            return app_code
    return None


def is_indic_language(code: str) -> bool:
    """Returns True if the normalized language code is a scheduled Indian language."""
    return normalize_language_code(code) in INDIC_APP_LANGS


def get_model_direction(source: str, target: str) -> Optional[str]:
    """
    Determines which IndicTrans2 model direction is required for a given language pair.

    Returns:
        'en-indic'      if English -> Indic
        'indic-en'      if Indic -> English
        'indic-indic'   if Indic -> Indic (and source != target)
        'same_language' if source == target (and both are non-empty)
        None            if pair is not supported by IndicTrans2
    """
    src = normalize_language_code(source)
    tgt = normalize_language_code(target)

    if not src or not tgt:
        return None

    if src == tgt:
        return "same_language"

    src_is_indic = is_indic_language(src)
    tgt_is_indic = is_indic_language(tgt)

    if src == "eng" and tgt_is_indic:
        return "en-indic"
    elif src_is_indic and tgt == "eng":
        return "indic-en"
    elif src_is_indic and tgt_is_indic:
        return "indic-indic"

    return None


def get_direction_display_name(direction: str) -> str:
    """Returns a friendly description for a model direction."""
    return DIRECTION_NAMES.get(direction, direction)
