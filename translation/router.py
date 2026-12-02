"""
translation/router.py
---------------------
Translation Engine Router & Arbitrator.
Exclusively routes translation requests to AI4Bharat IndicTrans2.
Argos Translate has been completely removed.
"""

from typing import Dict, Any, Optional
from translation.translator_factory import get_translator
from translation.indictrans2_mapping import (
    get_model_direction,
    is_indic_language,
    normalize_language_code,
    APP_TO_INDICTRANS_LANG,
)

SUPPORTED_INDIC_LANG_NAMES = [
    "Hindi (हिन्दी)", "Tamil (தமிழ்)", "Telugu (తెలుగు)", "Marathi (मराठी)",
    "Bengali (বাংলা)", "Gujarati (ગુજરાતી)", "Punjabi (ਪੰਜਾਬੀ)", "Kannada (ಕನ್ನಡ)",
    "Malayalam (മലയാളം)", "Odia (ଓଡ଼ିଆ)", "Assamese (অসমীয়া)", "Urdu (اردو)"
]


def get_language_display_name(code: str) -> str:
    """Returns human-friendly English display name for a language code."""
    from config.languages import SUPPORTED_LANGUAGES
    norm = normalize_language_code(code)
    info = SUPPORTED_LANGUAGES.get(norm)
    if info:
        return info.name
    return (code or "").upper()


def resolve_translation_route(
    source: str,
    target: str,
    engine_preference: str = "indictrans2_only",
    compare_mode: bool = False,
    indictrans2_instance=None,
) -> Dict[str, Any]:
    """
    Routes translation requests strictly to AI4Bharat IndicTrans2.
    Argos Translate has been completely removed.

    Parameters:
        source (str): Source language code (2-letter, 3-letter, or Flores-200).
        target (str): Target language code (2-letter, 3-letter, or Flores-200).
        engine_preference (str): Preserved for parameter compatibility.
        compare_mode (bool): Compare mode is not active with single engine.
        indictrans2_instance: Optional injected IndicTrans2Translator instance.

    Returns:
        Dict[str, Any]: Route resolution dictionary.
    """
    src = normalize_language_code(source)
    tgt = normalize_language_code(target)

    from_name = get_language_display_name(src)
    to_name = get_language_display_name(tgt)

    # 1. Same-language bypass check
    if src == tgt:
        return {
            "status": "same_language",
            "route_type": "same_language",
            "primary_engine": "indictrans2",
            "secondary_engine": None,
            "can_compare": False,
            "is_ready": True,
            "can_translate": True,
            "source_code": src,
            "target_code": tgt,
            "source_name": from_name,
            "target_name": to_name,
            "status_label": "Ready (same language)",
            "status_line": f"{from_name} to {to_name} (same language)",
            "tooltip": f"Source and target languages are both '{from_name}'. Translation is bypassed.",
            "message": f"Source and target languages are both '{from_name}'. Translation skipped.",
            "notice": "",
        }

    # 2. Check if the language pair is supported by IndicTrans2
    # IndicTrans2 supports:
    # - English to any Indic language (en-indic)
    # - Any Indic language to English (indic-en)
    # - Any Indic language to another Indic language (indic-indic)
    direction = get_model_direction(src, tgt)
    if not direction:
        supported_list_str = ", ".join(SUPPORTED_INDIC_LANG_NAMES)
        err_msg = (
            f"This language pair ({from_name} to {to_name}) is not supported. "
            f"IndicTrans2 is the exclusive offline translation engine and supports English and Indian languages: {supported_list_str}."
        )
        return {
            "status": "language_not_supported",
            "route_type": "unsupported",
            "primary_engine": "indictrans2",
            "secondary_engine": None,
            "can_compare": False,
            "is_ready": False,
            "can_translate": False,
            "source_code": src,
            "target_code": tgt,
            "source_name": from_name,
            "target_name": to_name,
            "status_label": "Language Not Supported",
            "status_line": f"{from_name} to {to_name} (unsupported language pair)",
            "tooltip": err_msg,
            "message": err_msg,
            "notice": "Language pair not supported by IndicTrans2.",
        }

    # 3. Instantiate IndicTrans2 translator
    indic = indictrans2_instance or get_translator("indictrans2")
    indic_route = indic.get_route_details(src, tgt)
    indic_ready = indic_route.get("can_translate", False)

    if indic_ready:
        return {
            "status": "ready_indictrans2",
            "route_type": "direct",
            "primary_engine": "indictrans2",
            "secondary_engine": None,
            "can_compare": False,
            "is_ready": True,
            "can_translate": True,
            "source_code": src,
            "target_code": tgt,
            "source_name": from_name,
            "target_name": to_name,
            "status_label": "Ready (IndicTrans2 direct)",
            "status_line": f"{from_name} to {to_name}: IndicTrans2 ({direction})",
            "tooltip": indic_route.get("tooltip", f"IndicTrans2 {direction} model is ready."),
            "message": f"{from_name} to {to_name} (IndicTrans2 direct)",
            "notice": "",
        }

    # 4. Model missing on disk in models/indictrans2/
    msg = (
        f"IndicTrans2 model for {from_name} to {to_name} ({direction}) is not installed. "
        f"Place model weights in models/indictrans2/{direction}/."
    )
    return {
        "status": "model_missing",
        "route_type": "model_missing",
        "primary_engine": "indictrans2",
        "secondary_engine": None,
        "can_compare": False,
        "is_ready": False,
        "can_translate": False,
        "source_code": src,
        "target_code": tgt,
        "source_name": from_name,
        "target_name": to_name,
        "status_label": "IndicTrans2 Model Missing",
        "status_line": f"{from_name} to {to_name} (model missing in models/indictrans2/{direction}/)",
        "tooltip": msg,
        "message": msg,
        "notice": f"Place IndicTrans2 {direction} model in models/indictrans2/{direction}/.",
    }
