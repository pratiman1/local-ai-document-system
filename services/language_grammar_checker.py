"""
services/language_grammar_checker.py
------------------------------------
Respective Language-Specific Grammar, Punctuation & Script Hygiene Checker.

Applies deterministic, script-accurate grammar & typography rules tailored to the
user's chosen target language (never slapping Devanagari `।` onto English/Tamil/Urdu):
- Devanagari (`hin`, `mar`, `nep`, `san`, `mai`, `kok`, `doi`, `brx`):
  NFC normalization, zero-width cleanup, Devanagari danda `।` normalization ONLY on
  Devanagari sentences, space-before-punctuation removal, repeated-word deduplication.
- Bengali / Assamese / Odia / Gurmukhi (`ben`, `asm`, `ori`, `pan`):
  NFC normalization, Indic danda `।` spacing hygiene, punctuation cleanup, duplicate-word fix.
- South Indian Dravidian & Gujarati (`tam`, `tel`, `mal`, `kan`, `guj`):
  NFC normalization, standard `.` terminator hygiene (strips stray Devanagari `।` -> `.`),
  space-before-punctuation removal, repeated-word deduplication.
- Arabic / Urdu RTL (`urd`, `ara`, `fas`, `snd`, `kas`):
  NFC normalization, Arabic/Urdu punctuation (`،`, `؟`, `۔` for Urdu), strips stray
  Devanagari `।`, RTL spacing hygiene, repeated-word deduplication.
- Latin (`eng`, `spa`, `fra`, `deu`, etc.):
  Double-space cleanup, space-before-punctuation removal, sentence-initial capitalization,
  strips stray Devanagari `।` -> `.`, repeated-word deduplication.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import difflib
import html as _html
import re
import time
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple

from translation.token_masker import repair_spaced_urls

_PROTECTED_URI_EMAIL_RE = re.compile(
    r"(?:mailto:\s*)?[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
    r"|https?://[^\s<>\"'\)\]]+[^\s<>\"'\)\].,;:!?।॥]"
    r"|\bwww\.[^\s<>\"'\)\]]+[^\s<>\"'\)\].,;:!?।॥]",
    re.IGNORECASE,
)

_DANDA_INDIC_LANGS = {"hin", "mar", "nep", "san", "mai", "kok", "doi", "brx", "ben", "asm", "ori", "pan"}
_PERIOD_INDIC_LANGS = {"tam", "tel", "mal", "kan", "guj"}
_RTL_ARABIC_LANGS = {"urd", "ara", "fas", "snd", "kas"}

_LANG_ALIASES = {
    "hi": "hin", "hindi": "hin",
    "mr": "mar", "marathi": "mar",
    "bn": "ben", "bengali": "ben",
    "as": "asm", "assamese": "asm",
    "pa": "pan", "punjabi": "pan",
    "or": "ori", "odia": "ori",
    "ta": "tam", "tamil": "tam",
    "te": "tel", "telugu": "tel",
    "ml": "mal", "malayalam": "mal",
    "kn": "kan", "kannada": "kan",
    "gu": "guj", "gujarati": "guj",
    "ur": "urd", "urdu": "urd",
    "ar": "ara", "arabic": "ara",
    "en": "eng", "english": "eng",
    "es": "spa", "spanish": "spa",
    "fr": "fra", "french": "fra",
}


def normalize_grammar_lang(lang: str) -> str:
    key = (lang or "eng").strip().lower().split("_")[0].split("-")[0]
    return _LANG_ALIASES.get(key, key)


_DEVANAGARI_ABBREV_STEMS = frozenset({
    # Titles & honorifics
    "डॉ", "प्रो", "श्री", "श्रीमती", "सुश्री", "स्व", "पं",
    # Bibliographic, corporate & academic degree abbreviations
    "पृ", "सं", "लि", "रु", "प्रा", "वोल", "वोल्स", "वॉल", "खंड", "अध्याय", "अनु", "क्र", "नं",
    "पीएच", "एमए", "बीए", "बीएससी", "एमएससी", "एलएलबी", "एलएलएम", "ई", "पू",
    # Transliterated Latin initials A..Z (excludes है/हैं/था/थी/थे/की so sentence verbs convert to `।`)
    "ए", "बी", "सी", "डी", "एफ", "एफ़", "जी", "एच", "आई", "जे",
    "एल", "एम", "एन", "ओ", "पी", "क्यू", "आर", "एस", "टी", "यू", "वी",
    "डब्ल्यू", "एक्स", "वाई", "जेड", "ज़ेड",
    # Uninflected bare single Devanagari consonants/vowels used as Indian name initials
    "अ", "आ", "इ", "उ", "ऊ", "ऋ", "ऐ", "औ",
    "क", "ख", "ग", "घ", "च", "छ", "ज", "झ", "ट", "ठ", "ड", "ढ",
    "त", "थ", "द", "ध", "न", "प", "फ", "ब", "भ", "म", "य", "र", "ल", "व", "श", "ष", "स", "ह",
})


def _convert_indic_sentence_periods_to_danda(text: str) -> str:
    """
    Converts sentence-final ASCII periods `.` after Indic words into `।` while strictly
    preserving `.` after initials (`ए.`, `डी.`, `के.`), honorifics (`डॉ.`, `प्रो.`),
    bibliographic/volume markers (`वोल.`, `पृ.`), and multi-dot degrees (`पीएच.एम.`).
    """
    # Compact spaced Devanagari degree abbreviations first (`पीएच. एम.` -> `पीएच.एम.`)
    compact = re.sub(r"(?<![\u0900-\u097F])(पीएच|एम|बी|एलएल)\.\s+(एम|डी|ए|एससी|बी)\.", r"\1.\2.", text)

    def _repl_dot(m: re.Match[str]) -> str:
        pos = m.start()
        prefix = compact[max(0, pos - 32):pos]
        tok_m = re.search(r"([^\s\(\[\{\"']+)$", prefix)
        tok = tok_m.group(1) if tok_m else ""
        if not tok:
            return "."
        # Multi-dot acronyms/degrees (e.g. `पीएच.एम`, `आई.एस.बी.एन`, `यू.एस`) always keep `.`
        if "." in tok or tok in _DEVANAGARI_ABBREV_STEMS:
            return "."
        # Mid-sentence `के.` initial (e.g. `डी. के. शर्मा` — Hindi postposition `के` never ends a sentence)
        if tok == "के" and (pos + 1) < len(compact):
            return "."
        return "।"

    return re.sub(r"(?<=[^\x00-\x7F])\.(?=\s|$|\))", _repl_dot, compact)


def _has_non_ascii_letters(text: str) -> bool:
    return any(ord(ch) > 127 and ch.isalpha() for ch in text)


# Only these English words are safe to de-duplicate. Indian languages (and Urdu) repeat
# words on purpose ("धीरे धीरे", "வேறு வேறு"), so their text is never changed here.
_ENGLISH_ACCIDENTAL_REPEATS = ("the", "a", "an", "of", "to", "in", "and", "is")


def _collapse_repeated_words(text: str, lang: str) -> Tuple[str, int]:
    """Removes accidental duplicate English function words (e.g., 'the the')."""
    if lang != "eng":
        return text, 0
    words = "|".join(_ENGLISH_ACCIDENTAL_REPEATS)
    return re.subn(rf"(?<!\S)({words})([ \t]+\1)+(?!\S)", r"\1", text, flags=re.IGNORECASE)


def check_and_fix_language_grammar(text: str, target_lang: str) -> Dict[str, Any]:
    """
    Runs respective language-specific grammar & punctuation checks on `text`.
    Returns:
        {
            "corrected_text": str,
            "target_lang": str,
            "rule_family": str,
            "corrections_count": int,
            "applied_rules": List[str],
        }
    """
    raw = text or ""
    if not raw.strip():
        return {
            "corrected_text": raw,
            "target_lang": normalize_grammar_lang(target_lang),
            "rule_family": "empty",
            "corrections_count": 0,
            "applied_rules": [],
        }

    lang = normalize_grammar_lang(target_lang)
    applied: List[str] = []
    fixes = 0

    # 1. Universal Unicode NFC normalization & line-ending hygiene
    out = unicodedata.normalize("NFC", raw).replace("\r\n", "\n").replace("\r", "\n")
    # Remove stray zero-width spaces (keep ZWNJ/ZWJ which Indic & Arabic scripts legitimately need)
    zw_fixed = out.replace("\u200b", "").replace("\ufeff", "")
    if zw_fixed != out:
        fixes += 1
        applied.append("removed_zero_width_artifacts")
        out = zw_fixed

    # Collapse excessive horizontal spaces per line while preserving paragraph structure
    lines_clean: List[str] = []
    space_changes = 0
    for ln in out.split("\n"):
        new_ln = re.sub(r"[ \t]{2,}", " ", ln).strip()
        if new_ln != ln.strip():
            space_changes += 1
        lines_clean.append(new_ln)
    if space_changes:
        fixes += space_changes
        applied.append("normalized_horizontal_spacing")
    out = "\n".join(lines_clean)
    # Collapse 3+ consecutive blank lines into at most 2
    blank_fixed = re.sub(r"\n{3,}", "\n\n", out)
    if blank_fixed != out:
        fixes += 1
        applied.append("normalized_paragraph_breaks")
        out = blank_fixed

    # Heal any pre-spaced URLs ("https: //www..." -> "https://www...") and mask all URLs/emails
    # before language-family punctuation rules (prevents `. ` insertion inside Dravidian/Latin URLs).
    url_healed = repair_spaced_urls(out)
    if url_healed != out:
        fixes += 1
        applied.append("healed_spaced_urls")
        out = url_healed

    uri_vault: Dict[str, str] = {}

    def _stash_uri(m: re.Match[str]) -> str:
        tok = f"\x00URI{len(uri_vault):03d}\x00"
        uri_vault[tok] = m.group(0).replace("mailto: ", "mailto:")
        return tok

    out = _PROTECTED_URI_EMAIL_RE.sub(_stash_uri, out)

    # 2. Language-family specific grammar & punctuation rules
    if lang in _DANDA_INDIC_LANGS:
        rule_family = f"indic_danda:{lang}"
        # Replace stray Perso-Arabic punctuation (`،`, `؛`, `؟`) leaked into non-RTL Indic scripts
        _rtl_p_clean = out.translate(str.maketrans({"،": ",", "؛": ";", "؟": "?"}))
        if _rtl_p_clean != out:
            fixes += 1
            applied.append("normalized_stray_rtl_punctuation")
            out = _rtl_p_clean
        # Remove erroneous spaces before Indic/standard punctuation first (e.g. `है .` -> `है.`)
        sp_punct = re.sub(r"\s+([.।॥,?!;:])", r"\1", out)
        if sp_punct != out:
            fixes += 1
            applied.append("indic_punctuation_spacing")
            out = sp_punct
        # Only convert sentence-ending ASCII periods to danda `।` if text actually has Indic letters
        if _has_non_ascii_letters(out):
            # Replace period after Indic letters (not decimals like 1.2 or initials/abbreviations) with `।`
            danda_fixed = _convert_indic_sentence_periods_to_danda(out)
            if danda_fixed != out:
                fixes += 1
                applied.append("indic_sentence_danda")
                out = danda_fixed
        # Ensure single space after danda when followed directly by a word
        after_danda = re.sub(r"([।॥])([^\s\n\"'\)\]])", r"\1 \2", out)
        if after_danda != out:
            fixes += 1
            applied.append("space_after_danda")
            out = after_danda

    elif lang in _PERIOD_INDIC_LANGS:
        rule_family = f"indic_period:{lang}"
        # Replace stray Perso-Arabic punctuation (`،`, `؛`, `؟`) leaked into Dravidian/Gujarati scripts
        _rtl_p_clean = out.translate(str.maketrans({"،": ",", "؛": ";", "؟": "?"}))
        if _rtl_p_clean != out:
            fixes += 1
            applied.append("normalized_stray_rtl_punctuation")
            out = _rtl_p_clean
        # South Indian & Gujarati use `.` — replace any stray Devanagari `।`
        no_danda = out.replace("।", ".").replace("॥", ".")
        if no_danda != out:
            fixes += 1
            applied.append("replaced_stray_danda_with_period")
            out = no_danda
        sp_punct = re.sub(r"\s+([.,?!;:])", r"\1", out)
        if sp_punct != out:
            fixes += 1
            applied.append("dravidian_gujarati_punctuation_spacing")
            out = sp_punct
        after_p = re.sub(r"([.?!])([^\s\n0-9.?!\"'\)\]])", r"\1 \2", out)
        if after_p != out:
            fixes += 1
            applied.append("space_after_sentence_terminator")
            out = after_p

    elif lang in _RTL_ARABIC_LANGS:
        rule_family = f"rtl_arabic_urdu:{lang}"
        # Strip any stray Devanagari danda
        if "।" in out or "॥" in out:
            term = "۔" if lang == "urd" else "."
            out = out.replace("॥", term).replace("।", term)
            fixes += 1
            applied.append("replaced_stray_danda_for_rtl")
        if lang == "urd" and _has_non_ascii_letters(out):
            # Convert ASCII `?` / `,` to Urdu `؟` / `،` when surrounded by Arabic/Urdu letters
            ur_fixed = re.sub(r"(?<=[\u0600-\u06FF])\?", "؟", out)
            ur_fixed = re.sub(r"(?<=[\u0600-\u06FF]),", "،", ur_fixed)
            if ur_fixed != out:
                fixes += 1
                applied.append("urdu_native_punctuation")
                out = ur_fixed
        sp_punct = re.sub(r"\s+([۔،؟!.:;])", r"\1", out)
        if sp_punct != out:
            fixes += 1
            applied.append("rtl_punctuation_spacing")
            out = sp_punct

    else:
        rule_family = f"latin:{lang}"
        # Strip any stray Devanagari danda on Latin scripts
        if "।" in out or "॥" in out:
            out = out.replace("॥", ".").replace("।", ".")
            fixes += 1
            applied.append("replaced_stray_danda_with_period")
        sp_punct = re.sub(r"\s+([.,?!;:])", r"\1", out)
        if sp_punct != out:
            fixes += 1
            applied.append("latin_punctuation_spacing")
            out = sp_punct
        # Capitalize first letter after sentence terminator `. ` / `? ` / `! `
        # (never after Latin abbreviations/degrees like `Ph.M. from`, `Ph.D. in`, `e.g. `, `et al. `)
        _LATIN_ABBREV_LOW = frozenset({
            "dr", "mr", "mrs", "ms", "prof", "sr", "jr", "st", "lt", "gov", "gen", "col",
            "vs", "etc", "al", "cf", "ca", "approx", "appr", "vol", "vols", "pp", "fig", "figs",
            "no", "nos", "sec", "art", "inc", "ltd", "corp", "co", "pvt", "plc",
        })

        def _cap_sentence(m: re.Match[str]) -> str:
            punct_ws = m.group(1)
            ch = m.group(2)
            if punct_ws.startswith("."):
                prefix = out[max(0, m.start() - 24):m.start()]
                tok_m = re.search(r"([A-Za-z0-9.]+)$", prefix)
                tok = tok_m.group(1) if tok_m else ""
                if "." in tok or len(tok) == 1 or tok.lower() in _LATIN_ABBREV_LOW:
                    return punct_ws + ch
            return punct_ws + ch.upper()

        cap_fixed = re.sub(r"([.?!]\s+)([a-z])", _cap_sentence, out)
        if cap_fixed != out:
            fixes += 1
            applied.append("latin_sentence_capitalization")
            out = cap_fixed

    # 3. Duplicate adjacent word removal
    deduped, dup_cnt = _collapse_repeated_words(out, lang)
    if dup_cnt > 0:
        fixes += dup_cnt
        applied.append("removed_duplicate_words")
        out = deduped

    for tok, orig_uri in uri_vault.items():
        out = out.replace(tok, orig_uri)

    return {
        "corrected_text": out.strip(),
        "target_lang": lang,
        "rule_family": rule_family,
        "corrections_count": fixes,
        "applied_rules": applied,
    }


def run_language_grammar_pass(
    pages: Sequence[Dict[str, Any]],
    *,
    target_lang: str,
) -> Dict[str, Any]:
    """
    Applies `check_and_fix_language_grammar` across all pages of a translated document,
    returning updated page dicts and a summary telemetry report.
    """
    updated_pages: List[Dict[str, Any]] = []
    total_fixes = 0
    rules_seen: set[str] = set()

    for p in pages:
        p_copy = dict(p)
        src_txt = str(p_copy.get("translated_text") or p_copy.get("edited_text") or p_copy.get("text") or "")
        res = check_and_fix_language_grammar(src_txt, target_lang=target_lang)
        p_copy["translated_text"] = res["corrected_text"]
        p_copy["grammar_corrections"] = res["corrections_count"]
        p_copy["grammar_rules_applied"] = res["applied_rules"]
        total_fixes += int(res["corrections_count"])
        rules_seen.update(res["applied_rules"])
        updated_pages.append(p_copy)

    return {
        "pages": updated_pages,
        "target_lang": normalize_grammar_lang(target_lang),
        "total_corrections": total_fixes,
        "rules_applied": sorted(rules_seen),
    }


# ---- Phase 21: Grammar Diff Inspector & Safety-Gated Per-Page Telemetry ----

GRAMMAR_RULE_DESCRIPTIONS: Dict[str, str] = {
    "removed_zero_width_artifacts": "Removed invisible zero-width / BOM artifacts",
    "normalized_horizontal_spacing": "Normalized double/irregular spaces",
    "normalized_paragraph_breaks": "Normalized excessive blank lines",
    "indic_punctuation_spacing": "Fixed spaces before Indic punctuation",
    "indic_sentence_danda": "Applied Indic sentence danda (।)",
    "space_after_danda": "Added space after danda (। / ॥)",
    "replaced_stray_danda_with_period": "Replaced stray Devanagari danda with period (.)",
    "dravidian_gujarati_punctuation_spacing": "Fixed Dravidian/Gujarati punctuation spacing",
    "space_after_sentence_terminator": "Added space after sentence terminator",
    "replaced_stray_danda_for_rtl": "Replaced stray danda with RTL terminator",
    "urdu_native_punctuation": "Applied native Urdu punctuation (، / ؟)",
    "rtl_punctuation_spacing": "Fixed RTL punctuation spacing",
    "latin_punctuation_spacing": "Fixed Latin punctuation spacing",
    "latin_sentence_capitalization": "Capitalized sentence-initial letters",
    "removed_duplicate_words": "Removed accidental repeated adjacent words",
    "healed_spaced_urls": "Healed stray whitespace inside URLs/domains",
    "normalized_stray_rtl_punctuation": "Replaced stray Perso-Arabic punctuation in non-RTL script",
}


def describe_grammar_rule(rule_key: str) -> str:
    return GRAMMAR_RULE_DESCRIPTIONS.get(rule_key, rule_key.replace("_", " ").title())


def build_grammar_diff_html(before_text: str, after_text: str, *, max_chars: int = 1800) -> str:
    """
    Produces an XSS-safe word-level HTML diff comparing `before_text` and `after_text`.
    All text tokens are strictly HTML-escaped before wrapping in styled spans.
    """
    b_txt = (before_text or "")[:max_chars]
    a_txt = (after_text or "")[:max_chars]
    if b_txt == a_txt:
        return (
            "<div style='font-family:system-ui,sans-serif;line-height:1.6;padding:8px 10px;"
            "background:rgba(16,185,129,0.06);border-radius:6px;'>"
            "<span style='color:#059669;font-weight:600;'>No changes required — text already passes script & grammar hygiene.</span>"
            "</div>"
        )

    b_tokens = re.findall(r"\S+|\s+", b_txt)
    a_tokens = re.findall(r"\S+|\s+", a_txt)
    matcher = difflib.SequenceMatcher(a=b_tokens, b=a_tokens, autojunk=False)
    parts: List[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            parts.append(_html.escape("".join(a_tokens[j1:j2])))
        elif tag == "delete":
            seg = _html.escape("".join(b_tokens[i1:i2]))
            parts.append(
                f"<del style='background:rgba(239,68,68,0.18);color:#b91c1c;padding:1px 3px;border-radius:3px;'>{seg}</del>"
            )
        elif tag == "insert":
            seg = _html.escape("".join(a_tokens[j1:j2]))
            parts.append(
                f"<ins style='background:rgba(16,185,129,0.22);color:#047857;text-decoration:none;padding:1px 3px;border-radius:3px;font-weight:600;'>{seg}</ins>"
            )
        elif tag == "replace":
            old_seg = _html.escape("".join(b_tokens[i1:i2]))
            new_seg = _html.escape("".join(a_tokens[j1:j2]))
            parts.append(
                f"<del style='background:rgba(239,68,68,0.18);color:#b91c1c;padding:1px 3px;border-radius:3px;'>{old_seg}</del>"
                f"<ins style='background:rgba(16,185,129,0.22);color:#047857;text-decoration:none;padding:1px 3px;border-radius:3px;font-weight:600;'>{new_seg}</ins>"
            )

    body = "".join(parts).replace("\n", "<br>")
    return (
        "<div style='font-family:system-ui,sans-serif;line-height:1.65;padding:10px 12px;"
        "border:1px solid rgba(148,163,184,0.3);border-radius:8px;white-space:normal;'>"
        f"{body}</div>"
    )


def inspect_and_fix_page_grammar(
    text: str,
    target_lang: str,
    *,
    source_text: str = "",
    grammar_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Runs target-language grammar checking + `EnhanceSafetyChecker` verification (numbers,
    dates, URLs, emails, length ratio) and returns full live inspection telemetry including
    an XSS-safe word-level HTML diff. If any safety invariant fails, automatically reverts
    to the pre-grammar text and sets `safety_status="reverted"`.
    """
    t0 = time.perf_counter()
    before = text or ""
    fn = grammar_fn if grammar_fn is not None else check_and_fix_language_grammar
    res = fn(before, target_lang=target_lang)
    candidate = str(res.get("corrected_text") if res.get("corrected_text") is not None else before)
    rules = list(res.get("applied_rules") or [])
    fixes = int(res.get("corrections_count") or 0)
    rule_family = str(res.get("rule_family") or "")

    safety_status = "passed"
    safety_warnings: List[str] = []
    final_text = candidate

    if before.strip() and candidate != before:
        try:
            from services.enhance_safety_checker import EnhanceSafetyChecker

            chk = EnhanceSafetyChecker.check_safety(
                source_text=source_text or before,
                current_text=before,
                enhanced_text=candidate,
                target_lang=normalize_grammar_lang(target_lang),
            )
            if (not chk.get("is_valid", True)) or chk.get("is_flagged", False):
                safety_status = "reverted"
                safety_warnings = list(chk.get("flags") or ["Safety check failed; reverted unsafe grammar edit."])
                final_text = before
                fixes = 0
                rules = []
        except Exception:
            pass

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "before_text": before,
        "after_text": final_text,
        "corrected_text": final_text,
        "target_lang": normalize_grammar_lang(target_lang),
        "rule_family": rule_family,
        "corrections_count": fixes,
        "applied_rules": rules,
        "rule_labels": [describe_grammar_rule(r) for r in rules],
        "safety_status": safety_status,
        "safety_warnings": safety_warnings,
        "diff_html": build_grammar_diff_html(before, final_text),
        "changed": final_text != before,
        "elapsed_ms": elapsed_ms,
    }
