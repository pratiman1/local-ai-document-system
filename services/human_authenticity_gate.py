"""
services/human_authenticity_gate.py
-----------------------------------
Blind "Claude / ChatGPT-Style" Human-Translation Authenticity Gate & Closed-Loop
Auto-Humanizer for Klingua AI.

Evaluates translated book pages against the 6 concrete signals LLMs and human
editors use to distinguish authentic human translation from machine translation:
  1. Zero English-to-Indic Calques (literal word-for-word idioms/constructions)
  2. Natural SOV Sentence Flow & Varied Rhythm (burstiness CV, no robotic starts)
  3. Honorific & Register Consistency (no accidental आप / तुम / तू mixing)
  4. Idiom & Metaphor Localization (no literal English idiom translations)
  5. Zero Untranslated English Leaks & Clean Indic Punctuation (danda `।`, NFC Unicode)
  6. 100% Factual & Book-Bible Fidelity (numbers, dates, proper nouns locked)

Any page scoring below `target_score` (default 90) has ONLY its flagged MT-sounding
paragraphs rewritten via the active AI engine (DigitalOcean Serverless Inference
`llama3.3-70b-instruct` -> Local Ollama -> Deterministic Anti-Calque Rules),
guarded by `EnhanceSafetyChecker` so zero numbers/facts are altered, and re-scored.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import json
import math
import os
import re
import unicodedata
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from config.languages import SUPPORTED_LANGUAGES
from services.enhance_safety_checker import EnhanceSafetyChecker
from services.local_ai_formatter import fix_indic_punctuation_and_spacing
from services.originality_audit import compute_burstiness, detect_mt_patterns

# Common literal English->Hindi/Indic calques that LLMs immediately spot as MT
_CALQUE_REPLACEMENTS: Tuple[Tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"अपना\s+मन\s+बना(?:या|ली|लिया)"), "तय किया", "Literal calque for 'made up one's mind'"),
    (re.compile(r"दिन\s+के\s+अंत\s+में"), "आख़िरकार", "Literal calque for 'at the end of the day'"),
    (re.compile(r"यह\s+ध्यान\s+देने\s+योग्य\s+है\s+कि"), "ग़ौरतलब है कि", "Robotic MT transition 'it is worth noting that'"),
    (re.compile(r"इस\s+तथ्य\s+के\s+बावजूद\s+कि"), "हालाँकि", "Wordy MT calque for 'despite the fact that'"),
    (re.compile(r"एक\s+महत्वपूर्ण\s+भूमिका\s+निभाता\s+है"), "अहम भूमिका निभाता है", "Overused MT cliché 'plays an important role'"),
    (re.compile(r"बर्फ\s+तोड़(?:ना|ने|ी|ा)"), "चुप्पी तोड़ना", "Literal calque for 'break the ice'"),
    (re.compile(r"आँख\s+से\s+आँख\s+मिला(?:ना|कर\s+सहमत)"), "एकमत होना", "Literal calque for 'see eye to eye'"),
    (re.compile(r"टुकड़ा\s+(?:का|की)\s+केक"), "बेहद आसान काम", "Literal calque for 'piece of cake'"),
    (re.compile(r"दिल\s+से\s+सीख(?:ना|ा|ी)"), "ज़बानी याद करना", "Literal calque for 'learn by heart'"),
    (re.compile(r"अंतिम\s+लेकिन\s+कम\s+नहीं"), "अंत में, पर कम महत्वपूर्ण नहीं", "Literal calque for 'last but not least'"),
)

_HONORIFIC_AAP_RE = re.compile(r"(?:^|\s)(?:आप|आपको|आपका|आपकी|आपके|आपने)(?=\s|[।,.!?]|$)")
_HONORIFIC_TUM_RE = re.compile(r"(?:^|\s)(?:तुम|तुम्हें|तुम्हारा|तुम्हारी|तुम्हारे|तुमने)(?=\s|[।,.!?]|$)")
_HONORIFIC_TU_RE = re.compile(r"(?:^|\s)(?:तू|तुझे|तेरा|तेरी|तेरे|तूने)(?=\s|[।,.!?]|$)")

_LATIN_LEAK_RE = re.compile(r"\b[A-Za-z]{4,}\b")
_ROMAN_NUMERAL_RE = re.compile(r"^[IVXLCDM]+$")
_ALLOWED_ACRONYMS = frozenset({
    "http", "https", "isbn", "issn", "html", "docx", "xlsx", "pptx", "json", "yaml",
    "covid", "unesco", "unicef", "isro", "nasa", "niti", "sebi", "wifi", "bluetooth",
    "android", "iphone", "google", "microsoft", "linux", "ubuntu", "python",
    "nato", "asean", "saarc", "brics", "ussr", "unsc", "iaea", "opec", "drdo", "barc",
    "ctbt", "bimstec", "quad", "aukus", "oecd", "interpol", "press", "univ", "ibid",
    "page", "pages", "table", "figure", "edition", "series", "delhi", "india",
})
_NON_LATIN_LANGS = frozenset({
    "hin", "mar", "nep", "san", "ben", "asm", "tam", "tel", "mal",
    "kan", "guj", "pan", "ori", "urd", "ara", "kas", "kok", "mai",
    "mni", "sat", "snd", "doi", "brx",
})
_DEVANAGARI_LANGS = frozenset({"hin", "mar", "nep", "san", "kok", "mai", "doi", "brx"})
_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
_INDIC_DIGIT_TRANS = str.maketrans(
    "०१२३४५६७८९"  # Devanagari
    "০১২৩৪৫৬৭৮৯"  # Bengali
    "੦੧੨੩੪੫੬੭੮੯"  # Gurmukhi
    "૦૧૨૩૪૫૬૭૮૯"  # Gujarati
    "୦୧୨୩୪୫୬୭୮୯"  # Odia
    "௦௧௨௩௪௫௬௭௮௯"  # Tamil
    "౦౧౨౩౪౫౬౭౮౯"  # Telugu
    "೦೧೨೩೪೫೬೭೮೯"  # Kannada
    "൦൧൨൩൪൫൬൭൮൯"  # Malayalam
    "٠١٢٣٤٥٦٧٨٩"  # Arabic-Indic
    "۰۱۲۳۴۵۶۷۸۹",  # Extended Arabic-Indic / Urdu
    "0123456789" * 11,
)


def _normalize_digits_ascii(text: str) -> str:
    return (text or "").translate(_INDIC_DIGIT_TRANS)


def _lang_display(code: str) -> str:
    c = (code or "hin").strip().lower()
    if c in SUPPORTED_LANGUAGES:
        return SUPPORTED_LANGUAGES[c].name
    return c.upper()


_AUDIT_ABBREV_SET = frozenset({
    "dr.", "prof.", "mr.", "mrs.", "ms.", "fig.", "figs.", "eq.", "vol.",
    "no.", "pp.", "al.", "etc.", "vs.", "e.g.", "i.e.", "sec.", "art.",
})


def _split_audit_sentences(text: str) -> List[str]:
    """Splits page prose into logical sentences for alignment parity checking (zero external deps)."""
    clean = re.sub(r"[ \t]+", " ", (text or "").replace("\r\n", "\n")).strip()
    if not clean:
        return []
    raw_chunks = re.split(r"\n\s*\n|(?<=[.!?।॥۔؟])\s+", clean)
    sents: List[str] = []
    for ch in raw_chunks:
        c = ch.strip()
        if not c:
            continue
        if sents:
            prev_last = sents[-1].split()[-1].lower().lstrip("([\"'“‘")
            if prev_last in _AUDIT_ABBREV_SET:
                sents[-1] = f"{sents[-1]} {c}"
                continue
        words = re.findall(r"[\u0900-\u097F\u0980-\u0DFF\u0600-\u06FF\w]+", c)
        if len(words) >= 3:
            sents.append(c)
        elif sents:
            sents[-1] = f"{sents[-1]} {c}"
    return sents


def audit_page_sentence_parity(
    source_text: str,
    translated_text: str,
    *,
    prev_page_translated_tail: str = "",
    target_lang: str = "hin",
) -> Dict[str, Any]:
    """
    Zero-bloat Gale-Church + Anchor-Aware Dynamic-Programming Sentence-Alignment Parity Auditor:
      - Allows valid `1:1`, `1:2` (literary split), and `2:1` (literary merge) transitions.
      - Flags `1:0` silently dropped source sentences (`signal = 'sentence_parity'`).
      - Flags Page `N -> N+1` duplicated boundary sentences (`signal = 'cross_page_duplicate'`).
    """
    src_sents = _split_audit_sentences(source_text)
    tgt_sents = _split_audit_sentences(translated_text)

    def _word_toks(s: str) -> List[str]:
        return re.findall(r"[\u0900-\u097F\u0980-\u0DFF\u0600-\u06FF\w]{2,}", s.lower())

    cross_page_dup = False
    if (prev_page_translated_tail or "").strip() and tgt_sents:
        prev_sents = _split_audit_sentences(prev_page_translated_tail)
        tail_ref = prev_sents[-1] if prev_sents else prev_page_translated_tail.strip()
        tail_set = set(_word_toks(tail_ref))
        head_set = set(_word_toks(tgt_sents[0]))
        if len(tail_set) >= 5 and len(head_set) >= 5:
            overlap = len(head_set & tail_set) / float(max(1, len(head_set)))
            if overlap >= 0.72:
                cross_page_dup = True

    m_cnt = len(src_sents)
    n_cnt = len(tgt_sents)
    if m_cnt < 3 or n_cnt == 0:
        return {
            "dropped_source_indices": [],
            "cross_page_duplicate": cross_page_dup,
            "src_sentence_count": m_cnt,
            "tgt_sentence_count": n_cnt,
        }

    src_wc = [max(1, len(_word_toks(s))) for s in src_sents]
    tgt_wc = [max(1, len(_word_toks(s))) for s in tgt_sents]
    src_nums = [set(_NUM_RE.findall(_normalize_digits_ascii(s))) for s in src_sents]
    tgt_nums = [set(_NUM_RE.findall(_normalize_digits_ascii(s))) for s in tgt_sents]

    exp_ratio = 1.08 if (target_lang or "").strip().lower() in _NON_LATIN_LANGS else 1.0
    inf = 1e9
    dp = [[inf] * (n_cnt + 1) for _ in range(m_cnt + 1)]
    back: List[List[Optional[Tuple[int, int]]]] = [[None] * (n_cnt + 1) for _ in range(m_cnt + 1)]
    dp[0][0] = 0.0

    def _pair_cost(sw: int, tw: int, s_num_set: set, t_num_set: set, base_pen: float = 0.0) -> float:
        l_cost = abs(math.log((tw + 2.0) / ((sw * exp_ratio) + 2.0)))
        a_pen = 1.25 if (s_num_set and not s_num_set.issubset(t_num_set)) else 0.0
        return base_pen + l_cost + a_pen

    drop_cost = 1.15
    extra_cost = 1.15

    for i in range(m_cnt + 1):
        for j in range(n_cnt + 1):
            if i == 0 and j == 0:
                continue
            best_c = inf
            best_step: Optional[Tuple[int, int]] = None
            if i >= 1 and dp[i - 1][j] + drop_cost < best_c:
                best_c = dp[i - 1][j] + drop_cost
                best_step = (1, 0)
            if j >= 1 and dp[i][j - 1] + extra_cost < best_c:
                best_c = dp[i][j - 1] + extra_cost
                best_step = (0, 1)
            if i >= 1 and j >= 1:
                c11 = dp[i - 1][j - 1] + _pair_cost(src_wc[i - 1], tgt_wc[j - 1], src_nums[i - 1], tgt_nums[j - 1], 0.0)
                if c11 < best_c:
                    best_c = c11
                    best_step = (1, 1)
            if i >= 1 and j >= 2:
                c12 = dp[i - 1][j - 2] + _pair_cost(
                    src_wc[i - 1],
                    tgt_wc[j - 2] + tgt_wc[j - 1],
                    src_nums[i - 1],
                    tgt_nums[j - 2] | tgt_nums[j - 1],
                    0.14,
                )
                if c12 < best_c:
                    best_c = c12
                    best_step = (1, 2)
            if i >= 2 and j >= 1:
                c21 = dp[i - 2][j - 1] + _pair_cost(
                    src_wc[i - 2] + src_wc[i - 1],
                    tgt_wc[j - 1],
                    src_nums[i - 2] | src_nums[i - 1],
                    tgt_nums[j - 1],
                    0.18,
                )
                if c21 < best_c:
                    best_c = c21
                    best_step = (2, 1)
            dp[i][j] = best_c
            back[i][j] = best_step

    dropped: List[int] = []
    ci, cj = m_cnt, n_cnt
    while ci > 0 or cj > 0:
        stp = back[ci][cj]
        if stp is None:
            break
        di, dj = stp
        if di == 1 and dj == 0:
            dropped.append(ci)  # 1-based sentence index on page
        ci -= di
        cj -= dj
    dropped.reverse()

    total_sw = max(1, sum(src_wc))
    total_tw = sum(tgt_wc)
    # Require genuine word-volume deficit (< 0.80x) alongside DP (1,0) drop so natural literary merges never false-flag
    confirmed_drops = dropped if (dropped and (total_tw / float(total_sw)) < 0.80) else []
    return {
        "dropped_source_indices": confirmed_drops,
        "cross_page_duplicate": cross_page_dup,
        "src_sentence_count": m_cnt,
        "tgt_sentence_count": n_cnt,
    }


def audit_page_human_authenticity(
    source_text: str,
    translated_text: str,
    *,
    target_lang: str = "hin",
    page_number: int = 1,
    prev_page_translated_tail: str = "",
) -> Dict[str, Any]:
    """
    Deterministic blind audit of a single translated page against the 6 signals
    Claude / ChatGPT use to detect machine translation.
    Returns score (0-100), verdict, and concrete per-signal issues.
    """
    src = (source_text or "").strip()
    tgt = unicodedata.normalize("NFC", (translated_text or "").strip())
    lang = (target_lang or "hin").strip().lower()
    issues: List[Dict[str, str]] = []

    if not tgt:
        return {
            "page_number": int(page_number),
            "score": 0,
            "verdict": "Empty Translation",
            "passed": False,
            "calques": [],
            "english_leaks": [],
            "honorific_drift": False,
            "missing_numbers": [],
            "burstiness_cv": 0.0,
            "issues": [{"signal": "completeness", "detail": "Translated page is empty."}],
        }

    # 1. Calque & MT pattern detection
    calques_found: List[str] = []
    for pat, _repl, desc in _CALQUE_REPLACEMENTS:
        if pat.search(tgt):
            calques_found.append(desc)
            issues.append({"signal": "calque", "detail": desc})
    _seg_item = [{"id": str(page_number), "source": src, "target": tgt, "text": tgt}]
    mt_hits = detect_mt_patterns(_seg_item)
    for mh in mt_hits[:4]:
        desc = str(mh.get("pattern") or mh.get("detail") or "Repetitive MT pattern")
        if desc not in calques_found:
            calques_found.append(desc)
            issues.append({"signal": "mt_pattern", "detail": desc})

    # 2. Natural rhythm / burstiness
    burst = compute_burstiness(_seg_item)
    cv = float(burst.get("cv", 0.35) or 0.0)
    sent_count = int(burst.get("sentence_count", 0) or 0)
    rhythm_penalty = 0
    if sent_count >= 4 and cv < 0.16:
        rhythm_penalty = 8
        issues.append({"signal": "rhythm", "detail": f"Uniform mechanical sentence lengths (CV={cv:.2f})."})

    # 3. Honorific / register drift (Hindi/Devanagari)
    honorific_drift = False
    if lang in ("hin", "urd"):
        n_aap = len(_HONORIFIC_AAP_RE.findall(tgt))
        n_tum = len(_HONORIFIC_TUM_RE.findall(tgt))
        n_tu = len(_HONORIFIC_TU_RE.findall(tgt))
        distinct_regs = sum(1 for c in (n_aap, n_tum, n_tu) if c >= 2)
        if distinct_regs >= 2:
            honorific_drift = True
            issues.append({
                "signal": "honorific_drift",
                "detail": f"Mixed honorific registers on same page (आप:{n_aap}, तुम:{n_tum}, तू:{n_tu}).",
            })

    # 4. Untranslated English leaks & Devanagari punctuation hygiene
    english_leaks: List[str] = []
    punct_penalty = 0
    if lang in _NON_LATIN_LANGS:
        raw_lat = _LATIN_LEAK_RE.findall(tgt)
        english_leaks = [
            w for w in raw_lat
            if w.lower() not in _ALLOWED_ACRONYMS
            and not (w.isupper() and len(w) <= 6)
            and not _ROMAN_NUMERAL_RE.match(w)
        ][:10]
        if english_leaks:
            issues.append({
                "signal": "english_leak",
                "detail": f"Untranslated English words: {', '.join(english_leaks[:5])}",
            })
    if lang in _DEVANAGARI_LANGS:
        # Flag ASCII periods used at sentence ends instead of danda `।`
        ascii_ends = len(re.findall(r"[\u0900-\u097F]\.(?:\s|$)", tgt))
        if ascii_ends >= 2:
            punct_penalty = min(8, ascii_ends * 2)
            issues.append({
                "signal": "punctuation",
                "detail": f"{ascii_ends} sentence(s) end with ASCII '.' instead of Devanagari danda '।'.",
            })

    # 5. Factual & numeric fidelity against source (normalize localized Indic digits first)
    src_nums = set(_NUM_RE.findall(_normalize_digits_ascii(src)))
    tgt_nums = set(_NUM_RE.findall(_normalize_digits_ascii(tgt)))
    missing_nums = sorted(n for n in src_nums if n not in tgt_nums)
    if missing_nums:
        issues.append({
            "signal": "factual_numbers",
            "detail": f"Numbers from source missing in output: {', '.join(missing_nums[:5])}",
        })

    # 6. Zero-bloat DP Sentence-Alignment Parity & Cross-Page Boundary Duplicate Audit
    parity = audit_page_sentence_parity(
        src,
        tgt,
        prev_page_translated_tail=prev_page_translated_tail,
        target_lang=lang,
    )
    dropped_sents = parity["dropped_source_indices"]
    has_cross_dup = bool(parity["cross_page_duplicate"])
    if dropped_sents:
        issues.append({
            "signal": "sentence_parity",
            "detail": (
                f"{len(dropped_sents)} source sentence(s) appear dropped or unaligned "
                f"(sentence #{', #'.join(str(x) for x in dropped_sents[:4])}; "
                f"source={parity['src_sentence_count']} vs output={parity['tgt_sentence_count']})."
            ),
        })
    if has_cross_dup:
        issues.append({
            "signal": "cross_page_duplicate",
            "detail": "Opening sentence duplicates the previous page's closing sentence (cross-page bleed).",
        })

    # Compute weighted score (0-100)
    score = 100
    score -= min(30, len(calques_found) * 9)
    score -= rhythm_penalty
    score -= 10 if honorific_drift else 0
    score -= min(20, len(english_leaks) * 4)
    score -= punct_penalty
    score -= min(18, len(missing_nums) * 6)
    score -= min(24, len(dropped_sents) * 12) if dropped_sents else 0
    score -= 15 if has_cross_dup else 0
    score = max(0, min(100, int(score)))

    if score >= 92:
        verdict = "Indistinguishable from Human Translation"
    elif score >= 85:
        verdict = "High-Quality Human-Like Translation"
    elif score >= 70:
        verdict = "Readable — Minor MT Fingerprints Detected"
    else:
        verdict = "Machine-Translated Fingerprints Detected — Auto-Polish Needed"

    return {
        "page_number": int(page_number),
        "score": score,
        "verdict": verdict,
        "passed": score >= 90,
        "calques": calques_found,
        "english_leaks": english_leaks,
        "honorific_drift": honorific_drift,
        "missing_numbers": missing_nums,
        "burstiness_cv": round(cv, 3),
        "issues": issues,
    }


def _deterministic_anti_calque_cleanup(text: str, target_lang: str) -> str:
    """Fast, zero-LLM deterministic anti-calque & Indic punctuation polish."""
    out = unicodedata.normalize("NFC", text or "")
    for pat, repl, _ in _CALQUE_REPLACEMENTS:
        out = pat.sub(repl, out)
    out = fix_indic_punctuation_and_spacing(out, target_lang=target_lang)
    return out


def _call_active_humanizer_llm(
    source_text: str,
    draft_text: str,
    *,
    target_lang: str,
    tone_profile: str,
    issues_hint: str,
    llm_fn: Optional[Callable[[str, str], str]] = None,
) -> Tuple[str, str]:
    """
    Rewrites flagged MT sentences into authentic, native human prose via:
      1. Injected `llm_fn` (for deterministic offline tests)
      2. `RuntimeSecretsService.call_active_ai_polisher` (DO llama3.3-70b-instruct -> Local Ollama)
      3. Deterministic anti-calque fallback (never crashes or hangs).
    Returns `(rewritten_text, engine_used)`.
    """
    lang_name = _lang_display(target_lang)
    sys_prompt = (
        f"You are an acclaimed senior literary book translator and native {lang_name} editor. "
        f"Your ONLY job is to polish a draft translation so that a blind human reviewer (or Claude/ChatGPT) "
        f"cannot distinguish it from a book translated by a master human translator.\n"
        f"Rules:\n"
        f"1. Eliminate all literal English-order calques and robotic transitions; use natural {lang_name} SOV cadence and varied sentence rhythm.\n"
        f"2. Localize idioms naturally into authentic {lang_name} expressions.\n"
        f"3. Keep honorifics/register consistent throughout ({tone_profile}).\n"
        f"4. NEVER alter numbers, dates, or factual meaning. Transliterate/translate all proper names, places, and Title-Case words into native {lang_name} script — NEVER copy English words into {lang_name} (keep Latin ONLY for URLs, emails, ISBNs, and catalog codes). NEVER add [नोट]/[Note] prefixes or explanations.\n"
        f"5. Return ONLY the polished {lang_name} text."
    )
    user_prompt = (
        f"Detected MT issues to fix: {issues_hint or 'Improve literary naturalness and remove literal phrasing'}\n\n"
        f"Original Source:\n{source_text[:2800]}\n\n"
        f"Draft {lang_name} Translation to Polish:\n{draft_text[:3200]}"
    )

    if callable(llm_fn):
        try:
            res = str(llm_fn(sys_prompt, user_prompt) or "").strip()
            if res:
                return res, "custom_llm"
        except Exception:
            pass

    try:
        from services.runtime_secrets import get_runtime_secrets_service
        rts = get_runtime_secrets_service()
        do_cfg = rts.get_do_inference_config()
        call_res = rts.call_active_ai_polisher(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            purpose="human_authenticity_polish",
            prefer_do_inference=bool(do_cfg.get("configured")),
            temperature=0.25,
            timeout=35.0,
            action_label="Blind Human-Translation Polish",
        )
        if call_res.get("ok") and str(call_res.get("text") or "").strip():
            return str(call_res["text"]).strip(), str(call_res.get("provider") or "active_llm")
    except Exception:
        pass

    return _deterministic_anti_calque_cleanup(draft_text, target_lang), "deterministic_rules"


def run_blind_human_authenticity_certification(
    pages: Sequence[Dict[str, Any]],
    *,
    target_lang: str = "hin",
    tone_profile: str = "natural_book",
    auto_polish: bool = True,
    target_score: int = 90,
    max_llm_pages: int = 25,
    llm_fn: Optional[Callable[[str, str], str]] = None,
) -> Dict[str, Any]:
    """
    Runs the Blind Human-Translation Authenticity Gate across `pages`.
    When `auto_polish=True`, rewrites ONLY flagged pages (< `target_score`) using
    the active AI engine + `EnhanceSafetyChecker` zero-hallucination guard, then
    re-audits to produce a final certified score and updated page list.
    """
    safety = EnhanceSafetyChecker()
    updated_pages: List[Dict[str, Any]] = [dict(p) for p in (pages or [])]
    page_reports: List[Dict[str, Any]] = []
    polished_pages = 0
    reverted_pages = 0
    engines_used: List[str] = []

    from translation.token_masker import (
        mask_non_translatable_tokens,
        unmask_non_translatable_tokens,
        verify_mask_survival,
    )

    llm_budget = max(0, int(max_llm_pages))

    # Pass 1: Fast deterministic pre-audit + anti-calque cleanup + exact ascending LLM budget selection
    pre_states: List[Dict[str, Any]] = []
    llm_tasks: List[Tuple[int, str, str, str]] = []
    prev_p_num: Optional[int] = None
    prev_tr_tail = ""
    for idx, pg in enumerate(updated_pages):
        p_num = int(pg.get("page_number", idx + 1))
        src = str(pg.get("original_text") or pg.get("source_text") or pg.get("text") or "")
        cur_tr = str(pg.get("translated_text") or pg.get("edited_text") or pg.get("text") or "")
        eff_prev_tail = prev_tr_tail if (prev_p_num is not None and p_num == prev_p_num + 1) else ""

        rep_before = audit_page_human_authenticity(
            src,
            cur_tr,
            target_lang=target_lang,
            page_number=p_num,
            prev_page_translated_tail=eff_prev_tail,
        )
        is_locked = bool(pg.get("is_human_locked"))
        needs_polish = (not is_locked) and bool(auto_polish and rep_before["score"] < int(target_score) and cur_tr.strip())
        cleaned = ""
        rep_clean: Optional[Dict[str, Any]] = None
        token_map: Dict[str, str] = {}
        use_llm = False

        if needs_polish:
            cleaned = _deterministic_anti_calque_cleanup(cur_tr, target_lang)
            rep_clean = audit_page_human_authenticity(
                src,
                cleaned,
                target_lang=target_lang,
                page_number=p_num,
                prev_page_translated_tail=eff_prev_tail,
            )
            if rep_clean["score"] < int(target_score) and llm_budget > 0:
                llm_budget -= 1
                use_llm = True
                hint = "; ".join(it["detail"] for it in rep_clean["issues"][:4])
                masked_draft, token_map = mask_non_translatable_tokens(cleaned)
                llm_tasks.append((idx, src, masked_draft, hint))

        pre_states.append({
            "idx": idx,
            "p_num": p_num,
            "src": src,
            "cur_tr": cur_tr,
            "is_locked": is_locked,
            "needs_polish": needs_polish,
            "rep_before": rep_before,
            "cleaned": cleaned,
            "rep_clean": rep_clean,
            "token_map": token_map,
            "use_llm": use_llm,
        })
        prev_p_num = p_num
        prev_tr_tail = cur_tr[-360:] if cur_tr else ""

    # Pass 2: Fan out LLM polish calls concurrently across up to 16 workers (`LOCALAI_OLLAMA_PARALLEL`)
    # propagating ContextVars so tenant isolation & request-scoped credentials stay 100% intact.
    llm_results_by_idx: Dict[int, Tuple[str, str]] = {}
    if llm_tasks:
        try:
            from services.local_ai_formatter import resolve_ollama_parallel_workers
            max_llm_workers = max(1, min(16, int(resolve_ollama_parallel_workers())))
        except Exception:
            try:
                max_llm_workers = max(1, min(16, int(os.environ.get("LOCALAI_OLLAMA_PARALLEL", "16"))))
            except ValueError:
                max_llm_workers = 4

        def _run_one_llm(task_tuple: Tuple[int, str, str, str]) -> Tuple[int, str, str]:
            t_idx, t_src, t_masked, t_hint = task_tuple
            out_txt, eng_name = _call_active_humanizer_llm(
                t_src,
                t_masked,
                target_lang=target_lang,
                tone_profile=tone_profile,
                issues_hint=t_hint,
                llm_fn=llm_fn,
            )
            return t_idx, out_txt, eng_name

        if len(llm_tasks) >= 2 and max_llm_workers >= 2:
            import contextvars
            from concurrent.futures import ThreadPoolExecutor

            eff_w = min(len(llm_tasks), max_llm_workers)
            with ThreadPoolExecutor(max_workers=eff_w) as pool:
                futs = [
                    pool.submit(contextvars.copy_context().run, _run_one_llm, task_t)
                    for task_t in llm_tasks
                ]
                for fut in futs:
                    r_idx, r_out, r_eng = fut.result()
                    llm_results_by_idx[r_idx] = (r_out, r_eng)
        else:
            for task_t in llm_tasks:
                r_idx, r_out, r_eng = _run_one_llm(task_t)
                llm_results_by_idx[r_idx] = (r_out, r_eng)

    # Pass 3: Deterministic mask-survival + zero-hallucination safety gate + sequential cross-page tail audit
    prev_p_num = None
    prev_tr_tail = ""
    for st_item in pre_states:
        idx = int(st_item["idx"])
        pg = updated_pages[idx]
        p_num = int(st_item["p_num"])
        src = str(st_item["src"])
        cur_tr = str(st_item["cur_tr"])
        eff_prev_tail = prev_tr_tail if (prev_p_num is not None and p_num == prev_p_num + 1) else ""
        rep_before = st_item["rep_before"]
        final_rep = rep_before

        if st_item["is_locked"]:
            final_rep["score_before"] = rep_before["score"]
            final_rep["human_locked"] = True
            page_reports.append(final_rep)
            prev_p_num = p_num
            prev_tr_tail = cur_tr[-360:] if cur_tr else ""
            continue

        if st_item["needs_polish"]:
            cleaned = str(st_item["cleaned"])
            token_map = st_item["token_map"]
            candidate_text = cleaned
            engine = "deterministic_rules"
            if st_item["use_llm"] and idx in llm_results_by_idx:
                llm_out, engine = llm_results_by_idx[idx]
                unmasked = unmask_non_translatable_tokens(llm_out, token_map)
                candidate_text = _deterministic_anti_calque_cleanup(unmasked, target_lang)

            surv = verify_mask_survival(candidate_text, token_map)
            chk = safety.check_safety(src, cur_tr, candidate_text, target_lang=target_lang)
            parity_before = audit_page_sentence_parity(src, cur_tr, target_lang=target_lang)
            parity_after = audit_page_sentence_parity(src, candidate_text, target_lang=target_lang)
            no_new_drops = len(parity_after["dropped_source_indices"]) <= len(parity_before["dropped_source_indices"])
            if (
                surv["all_survived"]
                and chk.get("is_valid", True)
                and not chk.get("is_flagged", False)
                and no_new_drops
                and candidate_text.strip()
            ):
                rep_after = audit_page_human_authenticity(
                    src,
                    candidate_text,
                    target_lang=target_lang,
                    page_number=p_num,
                    prev_page_translated_tail=eff_prev_tail,
                )
                if rep_after["score"] >= rep_before["score"]:
                    pg["translated_text"] = candidate_text
                    if "edited_text" in pg:
                        pg["edited_text"] = candidate_text
                    final_rep = rep_after
                    if candidate_text != cur_tr:
                        polished_pages += 1
                        if engine not in engines_used:
                            engines_used.append(engine)
                else:
                    reverted_pages += 1
            else:
                reverted_pages += 1

        final_rep["score_before"] = rep_before["score"]
        page_reports.append(final_rep)
        final_page_txt = str(pg.get("translated_text") or pg.get("edited_text") or cur_tr or "")
        prev_p_num = p_num
        prev_tr_tail = final_page_txt[-360:] if final_page_txt else ""

    scores = [r["score"] for r in page_reports]
    overall = int(round(sum(scores) / len(scores))) if scores else 0
    flagged_reports = [r for r in page_reports if r["score"] < int(target_score)]
    flagged_after = [r["page_number"] for r in flagged_reports]
    certified_pages_count = len(page_reports) - len(flagged_after)
    total_calques = sum(len(r.get("calques") or []) for r in page_reports)
    certified = overall >= int(target_score) and len(flagged_after) == 0

    signal_counts: Dict[str, int] = {}
    for fr in flagged_reports:
        seen_sigs = set()
        for iss in fr.get("issues") or []:
            sig = str(iss.get("signal") or "other")
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                signal_counts[sig] = signal_counts.get(sig, 0) + 1

    worst_pages = [
        {
            "page_number": int(fr["page_number"]),
            "score": int(fr["score"]),
            "verdict": str(fr.get("verdict") or ""),
            "top_issue": str(((fr.get("issues") or [{}])[0]).get("detail") or "Minor MT phrasing"),
        }
        for fr in sorted(flagged_reports, key=lambda x: (int(x["score"]), int(x["page_number"])))[:10]
    ]

    if overall >= 92:
        verdict = "🏆 Certified Human-Translated Book (Indistinguishable from Human Translation)"
    elif overall >= 85:
        verdict = "✅ High-Quality Human-Like Translation"
    else:
        verdict = "⚠️ MT Fingerprints Remaining — Polish Flagged Pages in Studio"

    if str(target_lang or "hin").strip().lower() in ("hin", "hi"):
        enforce_canonical_name_consistency(updated_pages, target_lang=target_lang)

    return {
        "overall_score": overall,
        "certified": certified,
        "verdict": verdict,
        "target_lang": target_lang,
        "total_pages": len(page_reports),
        "certified_pages_count": certified_pages_count,
        "polished_pages": polished_pages,
        "reverted_pages": reverted_pages,
        "flagged_pages": flagged_after,
        "remaining_calques": total_calques,
        "signal_counts": signal_counts,
        "worst_pages": worst_pages,
        "llm_cap_hit": bool(auto_polish and len(flagged_after) > 0 and llm_budget == 0),
        "engines_used": engines_used or ["deterministic_rules"],
        "page_reports": page_reports,
        "updated_pages": updated_pages,
    }


def format_authenticity_certificate_markdown(report: Dict[str, Any], book_title: str = "Translated Book") -> str:
    """Renders a clean, client-shareable Human-Translation Authenticity Certificate in Markdown."""
    lines = [
        f"# Human-Translation Authenticity Certificate — {book_title}",
        "",
        f"- **Verdict:** {report.get('verdict', '')}",
        f"- **Overall Authenticity Score:** **{report.get('overall_score', 0)} / 100**",
        f"- **Pages Audited:** {report.get('total_pages', 0)} · **Auto-Polished:** {report.get('polished_pages', 0)} · **Remaining MT Calques:** {report.get('remaining_calques', 0)}",
        f"- **Active Polish Engine(s):** {', '.join(report.get('engines_used') or ['deterministic_rules'])}",
        "",
        "## Per-Page Breakdown",
        "| Page | Before | After | Verdict | Remaining Issues |",
        "|---:|---:|---:|---|---|",
    ]
    for pr in (report.get("page_reports") or [])[:50]:
        iss = "; ".join(i.get("detail", "") for i in (pr.get("issues") or [])[:2]) or "None"
        lines.append(
            f"| {pr.get('page_number')} | {pr.get('score_before', pr.get('score'))} | "
            f"**{pr.get('score')}** | {pr.get('verdict', '')} | {iss} |"
        )
    return "\n".join(lines) + "\n"


def enforce_canonical_name_consistency(
    pages: Sequence[Dict[str, Any]],
    *,
    target_lang: str = "hin",
) -> Dict[str, str]:
    """
    Unifies inconsistent Devanagari transliterations of the same recurring personal name
    across pages (e.g. `जगनेश्वर सेठी`, `जज्ञेश्वर सेठी`, `ज्ञानेश्वर सेठी`, `जजनेश्वर सेठी`)
    by locking onto the first/majority spelling sharing the same surname and >= 0.62
    SequenceMatcher ratio on the given name. Strictly skips `is_human_locked == True` pages.
    Returns a dict mapping replaced variants -> canonical spelling.
    """
    if str(target_lang or "").strip().lower() not in ("hin", "hi"):
        return {}
    from collections import Counter
    from difflib import SequenceMatcher

    _SURNAME_SKIP = frozenset({
        "का", "के", "की", "को", "से", "में", "पर", "ने", "है", "हैं", "था", "थी", "थे",
        "और", "या", "एक", "यह", "वह", "इस", "उस", "भी", "ही", "नहीं", "किया", "कहा",
        "गया", "गई", "गए", "होता", "होती", "होते", "द्वारा", "लिए", "साथ", "बाद",
        "एशिया", "भारत", "रूस", "चीन", "देश", "देशों", "राज्य", "क्षेत्र", "संघ", "नीति",
    })
    pair_counts: Counter[Tuple[str, str]] = Counter()
    pair_first_seen: Dict[Tuple[str, str], int] = {}
    name_pat = re.compile(r"([\u0900-\u0963\u0970-\u097F]{4,})\s+([\u0900-\u0963\u0970-\u097F]{3,})")

    for idx, pg in enumerate(pages or []):
        txt = str(pg.get("translated_text") or pg.get("edited_text") or "")
        for m in name_pat.finditer(txt):
            first, last = m.group(1), m.group(2)
            if first in _SURNAME_SKIP or last in _SURNAME_SKIP:
                continue
            pair = (first, last)
            pair_counts[pair] += 1
            if pair not in pair_first_seen:
                pair_first_seen[pair] = idx

    # Group by surname; find close spelling variants of the same given name
    by_surname: Dict[str, List[Tuple[str, int, int]]] = {}
    for (first, last), cnt in pair_counts.items():
        by_surname.setdefault(last, []).append((first, cnt, pair_first_seen[(first, last)]))

    replacements: Dict[str, str] = {}
    for last, entries in by_surname.items():
        if len(entries) < 2:
            continue
        # Sort by highest frequency, then earliest appearance
        entries.sort(key=lambda x: (-x[1], x[2]))
        canon_first = entries[0][0]
        for other_first, _cnt, _seen in entries[1:]:
            if other_first == canon_first:
                continue
            sim = SequenceMatcher(None, canon_first, other_first).ratio()
            # Must share first consonant cluster or high phonetic similarity (>= 0.60)
            if sim >= 0.60 and (canon_first[0] == other_first[0] or sim >= 0.72):
                replacements[f"{other_first} {last}"] = f"{canon_first} {last}"

    if not replacements:
        return {}

    for pg in pages or []:
        if bool(pg.get("is_human_locked")):
            continue
        for field_k in ("translated_text", "edited_text"):
            val = pg.get(field_k)
            if isinstance(val, str) and val:
                new_val = val
                for bad, good in replacements.items():
                    if bad in new_val:
                        new_val = new_val.replace(bad, good)
                pg[field_k] = new_val
    return replacements
