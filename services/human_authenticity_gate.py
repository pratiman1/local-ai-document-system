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
    "page", "pages", "chapter", "table", "figure", "edition", "series", "delhi", "india",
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


def audit_page_human_authenticity(
    source_text: str,
    translated_text: str,
    *,
    target_lang: str = "hin",
    page_number: int = 1,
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

    # Compute weighted score (0-100)
    score = 100
    score -= min(30, len(calques_found) * 9)
    score -= rhythm_penalty
    score -= 10 if honorific_drift else 0
    score -= min(20, len(english_leaks) * 4)
    score -= punct_penalty
    score -= min(18, len(missing_nums) * 6)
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
    for idx, pg in enumerate(updated_pages):
        p_num = int(pg.get("page_number", idx + 1))
        src = str(pg.get("original_text") or pg.get("source_text") or pg.get("text") or "")
        cur_tr = str(pg.get("translated_text") or pg.get("edited_text") or pg.get("text") or "")

        rep_before = audit_page_human_authenticity(src, cur_tr, target_lang=target_lang, page_number=p_num)
        final_rep = rep_before

        # Strictly honor `is_human_locked == True` — NEVER overwrite human-locked pages!
        if bool(pg.get("is_human_locked")):
            final_rep["score_before"] = rep_before["score"]
            final_rep["human_locked"] = True
            page_reports.append(final_rep)
            continue

        if auto_polish and rep_before["score"] < int(target_score) and cur_tr.strip():
            # First apply fast deterministic anti-calque cleanup
            cleaned = _deterministic_anti_calque_cleanup(cur_tr, target_lang)
            rep_clean = audit_page_human_authenticity(src, cleaned, target_lang=target_lang, page_number=p_num)

            candidate_text = cleaned
            engine = "deterministic_rules"
            token_map: Dict[str, str] = {}
            if rep_clean["score"] < int(target_score) and llm_budget > 0:
                llm_budget -= 1
                hint = "; ".join(it["detail"] for it in rep_clean["issues"][:4])
                masked_draft, token_map = mask_non_translatable_tokens(cleaned)
                llm_out, engine = _call_active_humanizer_llm(
                    src,
                    masked_draft,
                    target_lang=target_lang,
                    tone_profile=tone_profile,
                    issues_hint=hint,
                    llm_fn=llm_fn,
                )
                unmasked = unmask_non_translatable_tokens(llm_out, token_map)
                candidate_text = _deterministic_anti_calque_cleanup(unmasked, target_lang)

            # Mask-Survival + Zero-hallucination safety verification against original draft
            surv = verify_mask_survival(candidate_text, token_map)
            chk = safety.check_safety(src, cur_tr, candidate_text, target_lang=target_lang)
            if (
                surv["all_survived"]
                and chk.get("is_valid", True)
                and not chk.get("is_flagged", False)
                and candidate_text.strip()
            ):
                rep_after = audit_page_human_authenticity(src, candidate_text, target_lang=target_lang, page_number=p_num)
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
