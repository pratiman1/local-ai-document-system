"""
translation/hindi_rules.py
--------------------------
Deterministic pre-editor and post-editor Hindi rules with explicit language gating
and domain profile isolation.

- Executes ONLY when `normalize_language_code(target_lang) == "hin"`. Non-Hindi
  targets are returned completely untouched.
- General Hindi linguistic rules (safe for any Hindi document):
  - Repeated word pattern "X के लिए X" -> single "X"
  - "दृश्य से दिखाया गया है" -> "दृश्य रूप से दिखाया गया है"
  - "वह (या वह)" -> "वह (पुरुष या महिला)"
  - Comma shift before Hindi postpositions (e.g. "..., में" -> "... में")
  - Preserving source bracketed acronyms "(PMS)" when dropped as "()"
  - Visarga colon normalization when source contains ":"
  - "Figure N" -> "चित्र N"
- Hospitality-domain rules (opt-in via `domain_profile="hospitality"`):
  - telephone operator -> टेलीफ़ोन ऑपरेटर (not संचालक)
  - "hidden under the door" human-review flag
  - "Top Copy" / "Second Copy" / "top two"
  - "make sure they understand it"
  - "job roles" -> "कार्य-भूमिकाएँ"
  - "lucrative" -> "लाभदायक"
  - "front office" / "city ledger" / "back office"
  - Night Auditor / Concierge / Bell Captain / Senior Bell Captain / Assistant Front Office Manager
  - "ग्राहकों या ग्राहकों" -> "ग्राहकों या क्लाइंट्स"
  - visitor (आगंतुक) vs guest (अतिथि), never मेहमान
  - "इस सत्र में" -> "इस अध्याय में", enjoyment -> संतुष्टि, diplomacy -> व्यवहार-कुशलता, stars -> स्टार होटल
"""

import re
from typing import Optional
from translation.domain_profiles import (
    HOSPITALITY_DOMAIN_PROFILE,
    normalize_domain_profile,
)
from translation.indictrans2_mapping import normalize_language_code
from translation.quality_checker import log_human_review_flag

# Safe Devanagari word boundaries (matras and viramas are combining characters
# in Unicode and fail with standard Python ASCII \b, while dandas \u0964, \u0965 are punctuation)
DEV_LB = r"(?<![\u0900-\u0963\u0970-\u097F\w])"
DEV_RB = r"(?![\u0900-\u0963\u0970-\u097F\w])"


def apply_pre_editor_hindi_rules(
    en_source: str,
    hi_text: str,
    page_number: int = 1,
    *,
    target_lang: str = "hin",
    domain_profile: str = HOSPITALITY_DOMAIN_PROFILE,
) -> str:
    """
    Applies deterministic Hindi cleanup rules.
    - Immediately returns `hi_text` unchanged when `target_lang` is not Hindi (`hin`).
    - Applies general Hindi syntactic rules for all profiles.
    - Applies hospitality-domain terminology rules ONLY when `domain_profile == "hospitality"`.
    """
    if not hi_text:
        return hi_text

    if normalize_language_code(target_lang) != "hin":
        return hi_text

    profile = normalize_domain_profile(domain_profile, default=HOSPITALITY_DOMAIN_PROFILE)
    res = hi_text
    src = en_source or ""

    # =========================================================================
    # GENERAL HINDI SYNTACTIC & FORMATTING RULES (safe for all Hindi documents)
    # =========================================================================

    # 0a. Strip hallucinated '[नोट]: ...' / '[नोट (Note)]: ...' / '[Note]: ...' prefixes
    # when source has no [Note]:
    if not re.search(r"\[?\s*note\s*\]?\s*:", src, re.IGNORECASE):
        res = re.sub(
            r'^\s*\[\s*(?:नोट(?:\s*\(\s*Note\s*\))?|Note)\s*\]\s*:\s*"?([^"\n]+?)"?\s*$',
            r"\1",
            res,
            flags=re.MULTILINE | re.IGNORECASE,
        )
        res = re.sub(r"\[\s*(?:नोट(?:\s*\(\s*Note\s*\))?|Note)\s*\]\s*:\s*", "", res, flags=re.IGNORECASE)

    # 0a1. Repair letter-by-letter transliterated acronyms with inner dandas
    # (e.g. "ए। टी। पी।" -> "ATP", "डी। एन। ए।" -> "DNA", "मैसेंजर आर। एन। ए।" -> "mRNA")
    _ACRONYM_DANDA_REPAIRS = (
        (r"मैसेंजर\s+आर्?[।.,]\s*एन्?[।.,]\s*ए[।.]?", "mRNA"),
        (r"एम[।.,]\s*आर्?[।.,]\s*एन्?[।.,]\s*ए[।.]?", "mRNA"),
        (r"एम[।.,]\s*आर्?[।.,]\s*एन्?ए", "mRNA"),
        (r'एम[।.,]\s*आर्?[।.,]?\s*["\']?(?:NE|एन[।.,]?\s*ई[।.]?)', "mRNA"),
        (r"\(एम[।.]\s*आर्?[।.]?(?=\s)", "(mRNA)"),
        (r"3-एम[।.]\s*आ[इई][।.]?", "3-MI"),
        (r"6-एम[।.]\s*आ[इई][।.]?", "6-MI"),
        (r"6-MI\s*आ[इई][।.]?,?", "6-MI,"),
        (r"6-मी[।.]", "6-MI"),
        (r"6-एम(?=\s*,)", "6-MI"),
        (r"6-एमएपी", "6-MAP"),
        (r"6[.\-\s]+एम[।.]?\s*ए[।.]?\s*प[िी][।.]?", "6-MAP"),
        (r"पाय(?:र?रो|रो)लो[\-\u2010-\u2015\s]*(?:डीसी|dC)", "pyrrolo-dC"),
        (r"एफिमेट्रिक्स", "Affymetrix"),
        (r"वी[।.]\s*आई[।.]?", "VI"),
        (r"tC\s*ओ[।.]?", "tCO"),
        (r"TC\s*निट्रो", "tCnitro"),
        (r"FRET\s*-\s*", "FRET-"),
        (r"डी[।.]\s*एन्?[।.]\s*ए[।.]?", "DNA"),
        (r"टी[।.]\s*आर्?[।.]\s*एन्?[।.]\s*ए[।.]?", "tRNA"),
        (r"आर्?[।.]\s*आर्?[।.]\s*एन्?[।.]\s*ए[।.]?", "rRNA"),
        (r"आर्?[।.]\s*एन्?[।.]\s*ए[।.]?", "RNA"),
        (r"ए[।.]\s*टी[।.]\s*पी[।.]?", "ATP"),
        (r"ए[।.]\s*डी[।.]\s*पी[।.]?", "ADP"),
        (r"जी[।.]\s*टी[।.]\s*पी[।.]?", "GTP"),
        (r"पी[।.]\s*सी[।.]\s*आर[।.]?", "PCR"),
        (r"यू[।.]\s*टी[।.]\s*आर[।.]?", "UTR"),
        (r"एच[।.]\s*जी[।.]\s*एन[।.]\s*सी[।.]?", "HGNC"),
        (r"एन[।.]\s*ए[।.]\s*डी[।.]\s*एच[।.]?", "NADH"),
        (r"एन[।.]\s*ए[।.]\s*डी[।.]?", "NAD"),
        (r"एफ[।.]\s*आर[।.]\s*ई[।.]\s*टी[।.]?", "FRET"),
        (r"एस[।.]\s*ई[।.]\s*सी[।.]\s*आई[।.]\s*एस[।.]?", "SECIS"),
        (r"क्स[।.]\s*एन[।.]\s*ए[।.]?", "XNA"),
        (r"टी[।.]\s*ए[।.]\s*एल[।.]?", "TAL"),
        (r"टी[।.]\s*स[ीि][।.]\s*ओ[।.]?", "tCO"),
        (r"(?<![।.]\s)टी[।.]\s*स[ीि][।.]?(?!\s*(?:ओ|[\u0900-\u097F]{1,3}[।.]))", "tC"),
        (r"जी[।.]\s*एम[।.]?", "GM"),
        (r"जी[।.]\s*सी[।.]?", "GC"),
        (r"ए[।.]\s*यू[।.]?", "AU"),
        (r"एन[।.]\s*ई[।.]?", "NE"),
        (r"2-?ए[।.]\s*पी[।.]?", "2-AP"),
        (r"ए[।.]\s*पी[।.]?", "AP"),
        (r"डी[।.]\s*सी[।.]?", "dC"),
        (r"पाय(?:र?रो|रो)लो[\-\u2010-\u2015\s]*(?:डी[।.]?\s*सी[।.]?|dC)", "pyrrolo-dC"),
        # Also fix 2-AP -> 2AP corruption when source had 2-AP
        (r"\b2AP\b", "2-AP"),
    )
    for _apat, _arep in _ACRONYM_DANDA_REPAIRS:
        res = re.sub(_apat, _arep, res)

    # Generic second safety net: any remaining letter-by-letter Devanagari acronym with inner dandas
    # (e.g. "ए। टी। सी। जी। ए।" -> "ATCGA", "आर। ऐन।" -> "RN") mapped back to Latin letters
    _DEV_LETTER_TO_LATIN = {
        "ए": "A", "बी": "B", "बि": "B", "सी": "C", "सि": "C", "डी": "D", "डि": "D",
        "ई": "E", "इ": "I", "एफ": "F", "एफ़": "F", "फ़": "F",
        "जी": "G", "जि": "G", "एच": "H", "एच्": "H", "आई": "I", "आइ": "I",
        "जे": "J", "के": "K", "एल": "L", "एल्": "L", "एम": "M", "एम्": "M",
        "एन": "N", "एन्": "N", "ऐन": "N", "ऐन्": "N", "ओ": "O",
        "पी": "P", "पि": "P", "क्यू": "Q", "आर": "R", "आर्": "R",
        "एस": "S", "एस्": "S", "टी": "T", "टि": "T", "यू": "U",
        "वी": "V", "डब्ल्यू": "W", "एक्स": "X", "क्स": "X", "वाई": "Y", "जेड": "Z", "ज़ेड": "Z",
    }

    def _repair_generic_acronym_danda(m: re.Match) -> str:
        raw_m = m.group(0)
        trail = " " if raw_m and raw_m[-1].isspace() else ""
        toks = [t.strip() for t in re.split(r"[।.]\s*", raw_m) if t.strip()]
        if len(toks) >= 2 and all(t in _DEV_LETTER_TO_LATIN for t in toks):
            cand_latin = "".join(_DEV_LETTER_TO_LATIN[t] for t in toks)
            # Only collapse back to an unspaced Latin acronym (e.g. FRET, ATCGA, GM) if that unspaced
            # acronym actually existed in `src` (prevents turning spaced initials `D. K.` into `DK`).
            if not src or re.search(rf"(?<![A-Za-z]){re.escape(cand_latin)}(?![A-Za-z])", src, re.IGNORECASE):
                return cand_latin + trail
        return raw_m

    # Heal NMT-emitted dandas on academic degrees (`पीएच। एम।` -> `पीएच.एम.`) and initials/titles
    # (`फ्रैंकलिन डी। रूजवेल्ट` -> `फ्रैंकलिन डी. रूजवेल्ट`, `(2 वोल। सेट)` -> `(2 वोल. सेट)`) BEFORE generic acronym repair
    res = re.sub(r"(?<![\u0900-\u097F])(पीएच|एम|बी|एलएल)[।.]\s*(एम|डी|ए|एससी|बी)(?![\u0900-\u097F])[।.]?", r"\1.\2.", res)
    res = re.sub(
        r"(?<![\u0900-\u097F])(डॉ|प्रो|श्री|श्रीमती|सुश्री|स्व|पं|पृ|सं|लि|प्रा|वोल|वोल्स|वॉल|पीएच|"
        r"ए|बी|सी|डी|एफ|एफ़|जी|एच|आई|जे|एल|एम|एन|ओ|पी|क्यू|आर|एस|टी|यू|वी|डब्ल्यू)[।](?=\s+[\u0900-\u097FA-Za-z]|\s*[\)\]:])",
        r"\1.",
        res,
    )
    # Deterministic table continuation marker repair (`Contd...` mistranslated as `इसके बावजूद...` -> `जारी...`)
    if re.search(r"\b(?:contd|continued)\s*(?:\.\.\.|…)", src, re.IGNORECASE):
        res = re.sub(r"इसके\s+बावजूद\s*(?:\.\.\.|…)", "जारी...", res)

    res = re.sub(r"(?:[\u0900-\u097F]{1,4}[।.]\s*){2,}", _repair_generic_acronym_danda, res)

    if re.search(r"\btC\b", src):
        res = re.sub(r"(?<![A-Za-z])TC(?![A-Za-z])", "tC", res)

    # Normalize standalone or trailing lowercase Roman numeral TOC page markers ("vi" / "Contents vi" -> "VI" / "सामग्री VI")
    if re.fullmatch(r"(?:i{1,3}|iv|vi{0,3}|ix|xi{0,3}|xiv|xv|xvi{0,3}|xix|xx)", src.strip()) and res.strip() == src.strip():
        res = src.strip().upper()
    else:
        _ROMAN_LC_M = re.search(r"\b(i{1,3}|iv|vi{0,3}|ix|xi{0,3}|xiv|xv|xvi{0,3}|xix|xx)\s*$", src.strip())
        if _ROMAN_LC_M:
            _rom_lc = _ROMAN_LC_M.group(1)
            res = re.sub(r"(?<=[\u0900-\u097F\s])\b" + re.escape(_rom_lc) + r"\b(?=\s*$)", _rom_lc.upper(), res)

    # Remove accidental doubled 2-word Hindi phrases ("आसपास के आसपास के" -> "आसपास के")
    res = re.sub(r"([\u0900-\u097F]{2,}\s+[\u0900-\u097F]{1,6})\s+\1(?=\s|$|[।,.])", r"\1", res)
    # Ensure a space after comma ONLY when NOT preceded by a digit (NEVER splits 1,3-diaza, 2,4-D, 1,2,3-triol, 1,5 mg!)
    res = re.sub(r"(?<!\d),([A-Za-z\u0900-\u097F]|\d+-)", r", \1", res)
    # Restore dropped "(" before "100 गुना" when source had "(appr. 100" / "(approximately 100"
    if re.search(r"\((?:appr\.|approximately)\s*100", src, re.IGNORECASE) and res.count(")") > res.count("("):
        res = re.sub(r"[।.]?\s+(?=(?:लगभग\s+)?100\s+गुना)", " (", res, count=1)
    # Balance unmatched single closing parenthesis when source had balanced parens
    if src.count("(") == src.count(")") and res.count(")") > res.count("("):
        # Remove stray extra ")" that has no matching "("
        _bal = 0
        _chars = []
        for _ch in res:
            if _ch == "(":
                _bal += 1
                _chars.append(_ch)
            elif _ch == ")":
                if _bal > 0:
                    _bal -= 1
                    _chars.append(_ch)
            else:
                _chars.append(_ch)
        res = "".join(_chars)

    # Fix 4: Repair "1 प्रतिशत" -> "1%" whenever the English source wrote a literal percentage (e.g. "1%", "70-95%")
    if "%" in src:
        for _pm in re.finditer(r"(\d+(?:[.,\-–]\d+)*)\s*%", src):
            _num_part = _pm.group(1)
            res = re.sub(rf"(?<!\d){re.escape(_num_part)}\s*प्रतिशत\b", f"{_num_part}%", res)

    # Extra 3: One Latin script for DNA/RNA/mRNA/ATP/mtDNA — rewrite standalone Devanagari
    # acronym spellings back to Latin forms (skipping inside longer Hindi words).
    _DEV_ACRONYM_TO_LATIN = (
        (rf"{DEV_LB}एमटीडीएनए{DEV_RB}", "mtDNA"),
        (rf"{DEV_LB}एमआरएनए{DEV_RB}", "mRNA"),
        (rf"{DEV_LB}टीआरएनए{DEV_RB}", "tRNA"),
        (rf"{DEV_LB}आरआरएनए{DEV_RB}", "rRNA"),
        (rf"{DEV_LB}सीडीएनए{DEV_RB}", "cDNA"),
        (rf"{DEV_LB}डीएनएचिप्स{DEV_RB}", "DNA चिप्स"),
        (rf"{DEV_LB}डीएनएचिप{DEV_RB}", "DNA चिप"),
        (rf"{DEV_LB}डीएनए{DEV_RB}", "DNA"),
        (rf"{DEV_LB}आरएनए{DEV_RB}", "RNA"),
        (rf"{DEV_LB}एटीपी{DEV_RB}", "ATP"),
        (rf"{DEV_LB}एडीपी{DEV_RB}", "ADP"),
        (rf"{DEV_LB}जीटीपी{DEV_RB}", "GTP"),
        (rf"{DEV_LB}पीसीआर{DEV_RB}", "PCR"),
    )
    for _dpat, _drep in _DEV_ACRONYM_TO_LATIN:
        res = re.sub(_dpat, _drep, res)

    # Extra 1 / Item 6: Canonical glossary safety net with proper Hindi grammar & scope
    if re.search(r"\bsenescence\b", src, re.IGNORECASE):
        res = re.sub(rf"{DEV_LB}(?:सेनसेन्स|सेनेसेन्स|संवेदना|संवेदन|वृद्धावस्था){DEV_RB}", "सेनेसेंस", res)
    if re.search(r"\bquiescence\b", src, re.IGNORECASE):
        res = re.sub(rf"{DEV_LB}(?:क्वाइसेंस|शांति|शांतता){DEV_RB}", "क्वाइएसेंस", res)
    if re.search(r"\bdamage\b", src, re.IGNORECASE):
        res = re.sub(rf"{DEV_LB}(?:नुकसान|हानि){DEV_RB}", "क्षति", res)
    # Scope guard: NEVER replace "परिवर्तन" (change) with "उत्परिवर्तन" when English also says "change"!
    if re.search(r"\bmutations?\b", src, re.IGNORECASE) and not re.search(r"\bchanges?\b", src, re.IGNORECASE):
        res = re.sub(rf"{DEV_LB}परिवर्तन{DEV_RB}", "उत्परिवर्तन", res)
    # Grammar guard: "induction of X" -> "X के प्रेरण को" (never bare "को प्रेरण")
    if re.search(r"\binduction\b", src, re.IGNORECASE):
        res = re.sub(rf"{DEV_LB}को\s+शामिल\s+करना{DEV_RB}", "के प्रेरण को", res)
        res = re.sub(rf"{DEV_LB}को\s+प्रेरण{DEV_RB}", "के प्रेरण को", res)
        res = re.sub(rf"{DEV_LB}शामिल\s+करना{DEV_RB}", "प्रेरण", res)

    # 0a2 / Extra 2: Fix glued sentence joins & Latin<->Devanagari joins ("DNAनुकसान", "विश्लेषण32", "clay.These", "है।यह")
    from translation.token_masker import repair_glued_joins
    res = repair_glued_joins(res)

    # 0a3. Repair residual Title-Case & scientific prose English leaks inside Hindi sentences
    # Only replaces known English prose words adjacent to Devanagari; preserves protected acronyms/URLs/emails.
    _HI_LATIN_LEAK_MAP = (
        (r"\bRepublic\s+of\s+India\b", "भारत गणराज्य"),
        (r"\bCentral\s+Asian\b", "मध्य एशियाई"),
        (r"\bCentral\s+Asia\b", "मध्य एशिया"),
        (r"\bSoviet\s+Union\b", "सोवियत संघ"),
        (r"\bTajikistan\b", "ताजिकिस्तान"),
        (r"\bProf\.", "प्रो."),
        (r"\bDr\.", "डॉ."),
        (r"\bBoth\s+(?=[\u0900-\u097F])", "दोनों "),
        (r"\bForeign\s+(?=[\u0900-\u097F])", "विदेशी "),
        (r"\bHowever,?\s+(?=[\u0900-\u097F])", "हालाँकि, "),
        (r"\bTherefore,?\s+(?=[\u0900-\u097F])", "इसलिए, "),
        (r"\bMoreover,?\s+(?=[\u0900-\u097F])", "इसके अलावा, "),
        (r"\bThese\s+(?=[\u0900-\u097F])", "ये "),
        (r"\bThis\s+(?=[\u0900-\u097F])", "यह "),
        (r"\bLtd\.?\b", "लि."),
        (r"\bPvt\.?\b", "प्रा."),
    )
    for _lpat, _lrep in _HI_LATIN_LEAK_MAP:
        res = re.sub(_lpat, _lrep, res)

    # 0b. Repair Urdu/Perso-Arabic script leaks inside Hindi (STRICTLY target_lang == 'hin'!)
    if re.search(r"[\u0600-\u06FF]", res):
        _URDU_TO_HI_WORDS = {
            "تھا": "था", "تھی": "थी", "تھے": "थे", "تھیں": "थीं",
            "کے": "के", "کی": "की", "کا": "का", "کو": "को",
            "میں": "में", "سے": "से", "پر": "پر", "نے": "ने",
            "ہے": "है", "ہیں": "हैं", "ہو": "हो", "ہوا": "हुआ", "ہوئی": "हुई", "ہوئے": "हुए",
            "اور": "और", "یا": "या", "نہیں": "नहीं", "بھی": "भी",
            "یہ": "यह", "وہ": "वह", "اس": "इस", "ان": "इन", "جو": "जो",
            "گیا": "गया", "گئی": "गई", "گئے": "गए", "کر": "कर", "کرتا": "करता", "کرتے": "करते",
            "ساتھ": "साथ", "لیے": "लिए", "بعد": "बाद", "پہلے": "पहले", "تک": "तक",
        }
        _URDU_TO_HI_WORDS["پر"] = "पर"
        _URDU_CHAR_MAP = {
            "ا": "अ", "آ": "आ", "ب": "ब", "پ": "प", "ت": "त", "ٹ": "ट", "ث": "स",
            "ج": "ज", "چ": "च", "ح": "ह", "خ": "ख", "د": "द", "ڈ": "ड", "ذ": "ज़",
            "ر": "र", "ڑ": "ड़", "ز": "ज़", "ژ": "झ", "س": "स", "ش": "श", "ص": "स",
            "ض": "ज़", "ط": "त", "ظ": "ज़", "ع": "अ", "غ": "ग़", "ف": "फ़", "ق": "क़",
            "ک": "क", "گ": "ग", "ل": "ल", "م": "म", "ن": "न", "ں": "ं", "و": "व",
            "ہ": "ह", "ھ": "ह", "ء": "", "ی": "य", "ے": "े",
        }

        def _fix_urdu_seq(m: re.Match) -> str:
            tok = m.group(0)
            if tok in _URDU_TO_HI_WORDS:
                return _URDU_TO_HI_WORDS[tok]
            return "".join(_URDU_CHAR_MAP.get(ch, "") for ch in tok)

        res = re.sub(r"[\u0600-\u06FF]+", _fix_urdu_seq, res)

    # 0c. High-frequency Hindi book lexical, calque & gender-agreement repairs
    if re.search(r"\bAcknowledgements?\b", src, re.IGNORECASE):
        res = re.sub(rf"{DEV_LB}मान्यताएँ{DEV_RB}", "आभार", res)
    res = re.sub(rf"{DEV_LB}ए\s+कैम्परेटिव{DEV_RB}", "एक तुलनात्मक", res)
    res = re.sub(rf"{DEV_LB}बढ़ता(\s+[\u0900-\u097F]+)?\s+कट्टरता{DEV_RB}", r"बढ़ती\1 कट्टरता", res)
    # Collapse spurious mid-sentence '?' split when English source has only 1 '?'
    if src.count("?") == 1 and res.count("?") > 1:
        parts_q = [pq.strip() for pq in res.split("?") if pq.strip()]
        if len(parts_q) >= 2:
            res = " ".join(parts_q) + "?"

    # Repeated word pattern "X के लिए X" (e.g. "जवाबदेही के लिए जवाबदेही") -> single "X"
    res = re.sub(
        rf"{DEV_LB}([\u0900-\u0963\u0970-\u097F\w]+)\s+के\s+(?:लिए|लिये)\s+\1{DEV_RB}",
        r"\1",
        res,
    )

    # "दृश्य से दिखाया गया है" -> "दृश्य रूप से दिखाया गया है"
    res = re.sub(rf"{DEV_LB}दृश्य\s+से\s+दिखाया\s+गया\s+है{DEV_RB}", "दृश्य रूप से दिखाया गया है", res)
    res = re.sub(rf"{DEV_LB}दृश्य\s+से\s+प्रदर्शित{DEV_RB}", "दृश्य रूप से प्रदर्शित", res)

    # "Figure N" -> "चित्र N" (not "आंकड़ा N")
    if re.search(r"\bFigure\b", src, re.IGNORECASE):
        res = re.sub(rf"{DEV_LB}(?:आंकड़ा|आंकड़े|आकृति|फिगर)\s*(\d+(?:\.\d+)*){DEV_RB}", r"चित्र \1", res)
        res = re.sub(rf"{DEV_LB}(?:आंकड़ा|आंकड़े|आकृति|फिगर){DEV_RB}", "चित्र", res)

    # "He (or she)" -> "वह (पुरुष या महिला)" form; no "वह (या वह)"
    res = re.sub(rf"{DEV_LB}वह\s*\(\s*(?:या\s+)?वह\s*\){DEV_RB}", "वह (पुरुष या महिला)", res)
    if re.search(r"\bhe\s*\(\s*or\s+she\s*\)\b", src, re.IGNORECASE) or re.search(r"\bhe\s+or\s+she\b", src, re.IGNORECASE):
        res = re.sub(rf"{DEV_LB}वह\s*\(\s*(?:या\s+)?(?:वह|स्त्री|महिला)\s*\){DEV_RB}", "वह (पुरुष या महिला)", res)

    # Comma shift before Hindi postpositions: never produce "..., में", "..., का", "..., की"
    res = re.sub(r",\s*(में|का|के|की|को|से|पर|द्वारा)", r" \1", res)

    # Preserve source bracketed acronyms "(ACR)" if collapsed to "()"
    src_acronyms = re.findall(r"\(([A-Z&]{2,6})\)", src)
    if src_acronyms:
        for acr in src_acronyms:
            if f"({acr})" not in res:
                if re.search(r"\(\s*\)", res):
                    res = re.sub(r"\(\s*\)", f"({acr})", res, count=1)

    # Visarga colon normalization when English source contains ":"
    GENUINE_VISARGA = {"अतः", "प्रातः", "पुनः", "स्वतः", "मूलतः", "क्रमशः", "फलतः", "विशेषतः", "प्रायः", "दुःख"}
    if ":" in src:
        def _replace_visarga(m):
            full = m.group(1)
            if full in GENUINE_VISARGA:
                return full
            base = full[:-1]
            return base + ":"
        res = re.sub(r"([\u0900-\u0963\u0970-\u097F\w]+ः)(?=\s|$|[\"'\)\]])", _replace_visarga, res)

    if profile != HOSPITALITY_DOMAIN_PROFILE:
        return res

    # =========================================================================
    # HOSPITALITY DOMAIN PROFILE RULES (opt-in only)
    # =========================================================================

    # 1. telephone operator in source -> टेलीफ़ोन ऑपरेटर (not संचालक)
    if re.search(r"\b(?:telephone\s+)?operator\b", src, re.IGNORECASE) or re.search(r"\b(?:call|phone)\b", src, re.IGNORECASE):
        res = re.sub(rf"{DEV_LB}टेलीफ़ोन\s+संचालक{DEV_RB}", "टेलीफ़ोन ऑपरेटर", res)
        res = re.sub(rf"{DEV_LB}टेलीफोन\s+संचालक{DEV_RB}", "टेलीफ़ोन ऑपरेटर", res)
        res = re.sub(rf"{DEV_LB}फ़ोन\s+संचालक{DEV_RB}", "टेलीफ़ोन ऑपरेटर", res)
        res = re.sub(rf"{DEV_LB}फोन\s+संचालक{DEV_RB}", "टेलीफ़ोन ऑपरेटर", res)
        res = re.sub(rf"{DEV_LB}संचालक{DEV_RB}", "टेलीफ़ोन ऑपरेटर", res)
        res = re.sub(rf"{DEV_LB}संचालकों{DEV_RB}", "टेलीफ़ोन ऑपरेटरों", res)

    # 2. "hidden under the door" -> flag for human review in human_review_flags.md, keep draft
    if re.search(r"\bhidden\s+under\s+the\s+door\b", src, re.IGNORECASE):
        log_human_review_flag(
            page_number=page_number,
            reason="Ambiguous/literal source phrase: 'hidden under the door' (likely intended 'slipped under the door')",
            details=f"Retained draft text faithfully without inventing: '{res[:90]}...'",
        )

    # 3. "Top Copy" -> "ऊपर की प्रति", "Second Copy" -> "दूसरी प्रति"
    res = re.sub(rf"{DEV_LB}शीर्ष\s+प्रति{DEV_RB}", "ऊपर की प्रति", res)
    res = re.sub(rf"{DEV_LB}शीर्ष\s+प्रतियां{DEV_RB}", "ऊपर की प्रतियां", res)
    res = re.sub(rf"{DEV_LB}शीर्ष\s+प्रतियों{DEV_RB}", "ऊपर की प्रतियों", res)
    res = re.sub(rf"{DEV_LB}टॉप\s+कॉपी{DEV_RB}", "ऊपर की प्रति", res)
    res = re.sub(rf"{DEV_LB}सेकंड\s+कॉपी{DEV_RB}", "दूसरी प्रति", res)
    res = re.sub(rf"{DEV_LB}दूसरी\s+कॉपी{DEV_RB}", "दूसरी प्रति", res)

    # 4. "top two" -> "शीर्ष दो" / fix "शीर्ष दो की दो प्रतियां" -> "ऊपर की दो प्रतियां"
    res = re.sub(rf"{DEV_LB}शीर्ष\s+दो\s+की\s+दो\s+प्रतियां{DEV_RB}", "ऊपर की दो प्रतियां", res)
    res = re.sub(rf"{DEV_LB}शीर्ष\s+दो\s+की\s+दो\s+प्रतियों{DEV_RB}", "ऊपर की दो प्रतियों", res)
    res = re.sub(rf"{DEV_LB}टॉप\s+टू\s+की\s+दो\s+प्रतियां{DEV_RB}", "ऊपर की दो प्रतियां", res)
    res = re.sub(rf"{DEV_LB}शीर्ष\s+दो\s+की\s+दो\s+कॉपी{DEV_RB}", "ऊपर की दो प्रतियां", res)

    # 5. "make sure they understand it" -> "यह सुनिश्चित करना चाहिए कि वे इसे समझ गए हैं"
    if re.search(r"\bmake\s+sure\s+they\s+understand\s+it\b", src, re.IGNORECASE):
        res = re.sub(
            rf"{DEV_LB}(?:और\s+)?सुनिश्चित\s+करें\s+कि\s+वे\s+इसे\s+समझते\s+हैं{DEV_RB}",
            "और यह सुनिश्चित करना चाहिए कि वे इसे समझ गए हैं",
            res,
        )
        res = re.sub(
            rf"{DEV_LB}(?:और\s+)?सुनिश्चित\s+करें\s+कि\s+वे\s+इसे\s+समझें{DEV_RB}",
            "और यह सुनिश्चित करना चाहिए कि वे इसे समझ गए हैं",
            res,
        )
        res = re.sub(
            rf"{DEV_LB}(?:और\s+)?यह\s+सुनिश्चित\s+करें\s+कि\s+वे\s+इसे\s+समझते\s+हैं{DEV_RB}",
            "और यह सुनिश्चित करना चाहिए कि वे इसे समझ गए हैं",
            res,
        )

    # 7. "job roles" -> "कार्य-भूमिकाएँ" (not "नौकरी की भूमिकाएँ")
    res = re.sub(rf"{DEV_LB}नौकरी\s+की\s+भूमिकाएँ{DEV_RB}", "कार्य-भूमिकाएँ", res)
    res = re.sub(rf"{DEV_LB}नौकरी\s+की\s+भूमिकाओं{DEV_RB}", "कार्य-भूमिकाओं", res)
    res = re.sub(rf"{DEV_LB}नौकरी\s+की\s+भूमिका{DEV_RB}", "कार्य-भूमिका", res)
    res = re.sub(rf"{DEV_LB}नौकरी\s+भूमिकाएँ{DEV_RB}", "कार्य-भूमिकाएँ", res)
    res = re.sub(rf"{DEV_LB}नौकरी\s+भूमिकाओं{DEV_RB}", "कार्य-भूमिकाओं", res)
    res = re.sub(rf"{DEV_LB}नौकरी\s+भूमिका{DEV_RB}", "कार्य-भूमिका", res)

    # 11. "lucrative" -> "लाभदायक"
    if re.search(r"\blucrative\b", src, re.IGNORECASE):
        res = re.sub(rf"{DEV_LB}(?:आकर्षक|फायदेमंद){DEV_RB}", "लाभदायक", res)

    # 12. "front office", "city ledger", "back office"
    res = re.sub(rf"{DEV_LB}सामने\s*क[ाेी]\s*कार्यालय{DEV_RB}", "फ्रंट ऑफिस", res)
    res = re.sub(rf"{DEV_LB}अग्रिम\s*कार्यालय{DEV_RB}", "फ्रंट ऑफिस", res)
    res = re.sub(rf"{DEV_LB}(?:नगर\s*पालिका\s*खाता\s*बही|नगरपालिका\s*खाताबही|शहर\s*(?:का\s*)?बहीखाता){DEV_RB}", "सिटी लेजर", res)
    res = re.sub(rf"{DEV_LB}(?:पिछला|पीछे\s+का)\s+कार्यालय{DEV_RB}", "बैक ऑफिस", res)
    res = re.sub(rf"{DEV_LB}बैक-ऑफिस{DEV_RB}", "बैक ऑफिस", res)
    res = re.sub(rf"{DEV_LB}बैककार्यालय{DEV_RB}", "बैक ऑफिस", res)

    # 13. Heading glossary forms (Night Auditor, Concierge, Bell Captain, etc.)
    res = re.sub(rf"{DEV_LB}(?:कंसीर्ज|कोंसिएर्ज|कॉन्सिएर्ज|कौन्सिएर्ज){DEV_RB}", "कंसीयर्ज", res)
    if re.search(r"\bconcierge\b", src, re.IGNORECASE) or "द्वारपाल" in res:
        res = re.sub(rf"{DEV_LB}द्वारपाल{DEV_RB}", "कंसीयर्ज", res)
        res = re.sub(rf"{DEV_LB}द्वारपालों{DEV_RB}", "कंसीयर्जों", res)

    res = re.sub(rf"{DEV_LB}(?:रात्रि|रात\s+के)\s+लेखा\s*परीक्षक{DEV_RB}", "नाइट ऑडिटर", res)
    res = re.sub(rf"{DEV_LB}नाइट\s+परीक्षक{DEV_RB}", "नाइट ऑडिटर", res)
    res = re.sub(rf"{DEV_LB}(?:घंटी|घंटी\s+के)\s+कप्तान{DEV_RB}", "बेल कैप्टन", res)
    res = re.sub(rf"{DEV_LB}वरिष्ठ\s+(?:घंटी\s+कप्तान|बेल\s+कैप्टन){DEV_RB}", "सीनियर बेल कैप्टन", res)
    res = re.sub(rf"{DEV_LB}सहायक\s+(?:सामने\s+के\s+कार्यालय|फ्रंट\s+ऑफिस)\s+प्रबंधक{DEV_RB}", "असिस्टेंट फ्रंट ऑफिस मैनेजर", res)

    # 14. Concierge visarga form
    res = re.sub(r"(?:कंसीयर्ज|द्वारपाल)ः", "कंसीयर्ज:", res)

    # 17. Duplicate word "ग्राहकों या ग्राहकों"
    res = re.sub(rf"{DEV_LB}ग्राहकों\s+या\s+ग्राहकों{DEV_RB}", "ग्राहकों या क्लाइंट्स", res)

    # 18. Visitor vs Guest distinction (never मेहमान in hospitality profile)
    if re.search(r"\bvisitors\b", src, re.IGNORECASE):
        res = re.sub(rf"{DEV_LB}(?:मेहमानों|अतिथियों){DEV_RB}", "आगंतुकों", res)
        res = re.sub(rf"{DEV_LB}(?:मेहमान|अतिथि){DEV_RB}", "आगंतुकों", res)
    elif re.search(r"\bvisitor\b", src, re.IGNORECASE):
        res = re.sub(rf"{DEV_LB}(?:मेहमानों|अतिथियों){DEV_RB}", "आगंतुकों", res)
        res = re.sub(rf"{DEV_LB}(?:मेहमान|अतिथि){DEV_RB}", "आगंतुक", res)

    res = re.sub(rf"{DEV_LB}मेहमानों{DEV_RB}", "अतिथियों", res)
    res = re.sub(rf"{DEV_LB}मेहमान{DEV_RB}", "अतिथि", res)

    # 19. Hospitality textbook terms
    res = re.sub(rf"{DEV_LB}इस\s+सत्र\s+में{DEV_RB}", "इस अध्याय में", res)
    if re.search(r"\benjoyment\b", src, re.IGNORECASE):
        res = re.sub(rf"{DEV_LB}(?:आनंद|मज़ा|मजे){DEV_RB}", "संतुष्टि", res)
    if re.search(r"\bdiplomacy\b", src, re.IGNORECASE):
        res = re.sub(rf"{DEV_LB}कूटनीति{DEV_RB}", "व्यवहार-कुशलता", res)
    if re.search(r"\bstars?\b", src, re.IGNORECASE):
        res = re.sub(rf"{DEV_LB}सितारा\s+होटल{DEV_RB}", "स्टार होटल", res)
        res = re.sub(rf"{DEV_LB}सितारे\s+होटल{DEV_RB}", "स्टार होटल", res)
        res = re.sub(rf"{DEV_LB}(\d+)\s*सितारा{DEV_RB}", r"\1-स्टार", res)
        res = re.sub(rf"{DEV_LB}(\d+)\s*सितारे{DEV_RB}", r"\1-स्टार", res)
        res = re.sub(rf"{DEV_LB}(\d+)\s*स्टार{DEV_RB}", r"\1-स्टार", res)

    return res
