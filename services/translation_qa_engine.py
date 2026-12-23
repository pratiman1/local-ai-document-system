"""
services/translation_qa_engine.py
---------------------------------
Universal, All-Languages 9-Category Bilingual Translation Quality Assurance (QA) Engine
for KLINGUA AI (`eng`, `hin`, `tam`, `tel`, `mar`, `ben`, `guj`, `pan`, `kan`, `mal`,
`ori`, `asm`, `urd`).

Combines:
  1. Deterministic multilingual validators (zero LLM cost):
       - Missing Content / Added Content (paragraph parity, sentence parity, numbers/URLs)
       - Spelling & Script Purity (foreign script leaks, stray punctuation, repeated words)
       - Unnatural Translation (language-specific MT calques & repetitive starters)
       - Terminology (enforces approved book glossary per `(source_lang, target_lang)`)
       - Transliteration (detects cross-page inconsistent spellings of proper names)
       - Formatting (headings, bullet/list counts, pipe-table structure)
  2. Optional Bilingual LLM Semantic Audit (DO Serverless Inference primary -> Ollama fallback):
       - Audits Mistranslation, Grammar (gender/number/tense/suffix/honorific agreement),
         and Unnatural Translation side-by-side (`source_para` vs `target_para`).
  3. Safe Human-Lock Decision & Auto-Fix Helpers:
       - `approve`, `manual_edit`, `reject` decisions permanently lock human edits (`is_human_locked=True`).
       - `auto_fix_safe_qa_issues` never overwrites human-locked pages.

100% pure-Python — zero PySide6 and zero `streamlit` imports.
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from collections import Counter, defaultdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from config.language_profiles import (
    count_target_script_chars,
    get_language_profile,
    normalize_lang_code,
)
from services.enhance_safety_checker import EnhanceSafetyChecker
from services.human_authenticity_gate import audit_page_sentence_parity
from services.local_ai_formatter import _call_local_chat_completion_with_reason
from services.originality_audit import detect_mt_patterns
from services.runtime_incident_store import record_runtime_incident

logger = logging.getLogger(__name__)

QA_ERROR_CATEGORIES: Tuple[str, ...] = (
    "Mistranslation",
    "Missing Content",
    "Added Content",
    "Grammar",
    "Spelling",
    "Unnatural Translation",
    "Terminology",
    "Transliteration",
    "Formatting",
)

QA_AUTHORSHIP_DISCLAIMER = (
    "Quality scores measure translation fidelity, grammar, and fluency only — "
    "never treat an AI quality score as proof of human or AI authorship."
)

_NUM_TOKEN_RE = re.compile(r"\b\d{1,4}(?:[.,]\d+)?%?\b")
_URL_EMAIL_RE = re.compile(
    r"https?://\S+|\bwww\.\S+|[\w.+-]+@[\w.-]+\.\w+",
    re.IGNORECASE,
)
_BULLET_LINE_RE = re.compile(r"^\s*(?:[•●▪◦■◆*\-–—]|\d+[.)])\s+", re.MULTILINE)
_PIPE_TABLE_LINE_RE = re.compile(r"^\s*.*\|.*\|.*$", re.MULTILINE)
_REPEATED_WORD_RE = re.compile(r"(?<!\S)([^\s.,!?।॥۔؟;:()\[\]{}\"'/\\]{2,})\s+\1(?!\S)")
_PROPER_SPAN_RE = re.compile(r"\b(?:Dr\.|Prof\.|Mr\.|Mrs\.|Ms\.)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}\b|\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,}){1,2}\b")
_STOP_PROPER = frozenset({"The", "This", "That", "These", "Those", "However", "Therefore", "Chapter", "Section", "Figure", "Table"})

_INDIC_DIGIT_TRANS = str.maketrans(
    "०१२३४५६७८९"
    "০১২৩৪৫৬৭৮৯"
    "੦੧੨੩੪੫੬੭੮੯"
    "૦૧૨૩૪૫૬૭૮૯"
    "୦୧୨୩୪୫୬୭୮୯"
    "௦௧௨௩௪௫௬௭௮௯"
    "౦౧౨౩౪౫౬౭౮౯"
    "೦೧೨೩೪೫೬೭೮೯"
    "൦൧൨൩൪൫൬൭൮൯"
    "٠١٢٣٤٥٦٧٨٩"
    "۰۱۲۳۴۵۶۷۸۹",
    "0123456789" * 11,
)


def _ascii_digits(text: str) -> str:
    return (text or "").translate(_INDIC_DIGIT_TRANS)


def split_aligned_paragraphs(source_text: str, target_text: str) -> List[Tuple[int, str, str]]:
    """
    Aligns paragraphs 1..N between `source_text` and `target_text`.
    Preserves trailing unmatched paragraphs so missing or added content is always surfaced.
    Handles mismatched newline styles (e.g. single-`\\n` PyMuPDF source vs `\\n\\n` translated text)
    so editors are never flooded with false `Added Content` cards.
    """
    src_norm = (source_text or "").replace("\r\n", "\n").strip()
    tgt_norm = (target_text or "").replace("\r\n", "\n").strip()
    src_raw = [p.strip() for p in re.split(r"\n\s*\n", src_norm) if p.strip()]
    tgt_raw = [p.strip() for p in re.split(r"\n\s*\n", tgt_norm) if p.strip()]
    if not src_raw and not tgt_raw:
        return []
    # When one side uses single `\n` (common on PyMuPDF raw pages) and the other uses `\n\n`,
    # compare as a single aligned page block instead of creating N-1 bogus Added Content issues.
    if (len(src_raw) == 1 and len(tgt_raw) > 1 and "\n" in src_raw[0]) or (
        len(tgt_raw) == 1 and len(src_raw) > 1 and "\n" in tgt_raw[0]
    ):
        return [(1, src_norm, tgt_norm)]
    n = max(len(src_raw), len(tgt_raw))
    out: List[Tuple[int, str, str]] = []
    for idx in range(n):
        sp = src_raw[idx] if idx < len(src_raw) else ""
        tp = tgt_raw[idx] if idx < len(tgt_raw) else ""
        out.append((idx + 1, sp, tp))
    return out


def _make_issue(
    *,
    page_number: int,
    paragraph_number: int,
    source_lang: str,
    target_lang: str,
    original_text: str,
    existing_translation: str,
    problem_description: str,
    error_category: str,
    severity: str = "medium",
    suggested_correction: str = "",
    confidence_score: float = 0.85,
    detector: str = "deterministic",
) -> Dict[str, Any]:
    cat = error_category if error_category in QA_ERROR_CATEGORIES else "Unnatural Translation"
    return {
        "issue_id": f"qa_{uuid.uuid4().hex[:10]}",
        "page_number": int(page_number),
        "paragraph_number": int(paragraph_number),
        "source_lang": normalize_lang_code(source_lang),
        "target_lang": normalize_lang_code(target_lang),
        "original_text": original_text,
        "existing_translation": existing_translation,
        "problem_description": problem_description,
        "error_category": cat,
        "severity": severity,
        "suggested_correction": suggested_correction or "",
        "confidence_score": round(max(0.0, min(1.0, float(confidence_score))), 2),
        "detector": detector,
        "status": "pending",
    }


def _check_paragraph_deterministic(
    *,
    page_number: int,
    paragraph_number: int,
    src_p: str,
    tgt_p: str,
    source_lang: str,
    target_lang: str,
    glossary: Dict[str, str],
) -> List[Dict[str, Any]]:
    issues: List[Dict[str, Any]] = []
    profile = get_language_profile(target_lang)
    tgt_code = profile.code

    # 1. Missing / Added paragraph
    if src_p.strip() and not tgt_p.strip():
        issues.append(_make_issue(
            page_number=page_number,
            paragraph_number=paragraph_number,
            source_lang=source_lang,
            target_lang=tgt_code,
            original_text=src_p,
            existing_translation="",
            problem_description="Source paragraph is completely missing from the translation.",
            error_category="Missing Content",
            severity="critical",
            confidence_score=0.99,
        ))
        return issues

    if tgt_p.strip() and not src_p.strip():
        issues.append(_make_issue(
            page_number=page_number,
            paragraph_number=paragraph_number,
            source_lang=source_lang,
            target_lang=tgt_code,
            original_text="",
            existing_translation=tgt_p,
            problem_description="Extra paragraph appears in translation with no matching source paragraph.",
            error_category="Added Content",
            severity="medium",
            confidence_score=0.80,
        ))
        return issues

    src_words = len(src_p.split())
    tgt_words = len(tgt_p.split())
    if src_words >= 12:
        ratio = tgt_words / float(max(1, src_words))
        if ratio < 0.45:
            issues.append(_make_issue(
                page_number=page_number,
                paragraph_number=paragraph_number,
                source_lang=source_lang,
                target_lang=tgt_code,
                original_text=src_p,
                existing_translation=tgt_p,
                problem_description=f"Severe length drop ({tgt_words} target words vs {src_words} source words; ratio {ratio:.2f}). Possible omitted clause.",
                error_category="Missing Content",
                severity="critical",
                confidence_score=0.88,
            ))
        elif ratio > 2.60:
            issues.append(_make_issue(
                page_number=page_number,
                paragraph_number=paragraph_number,
                source_lang=source_lang,
                target_lang=tgt_code,
                original_text=src_p,
                existing_translation=tgt_p,
                problem_description=f"Unexpected expansion ({tgt_words} target words vs {src_words} source words; ratio {ratio:.2f}). Check for duplicated or added text.",
                error_category="Added Content",
                severity="medium",
                confidence_score=0.78,
            ))

    # Sentence parity check
    if src_words >= 10:
        parity = audit_page_sentence_parity(src_p, tgt_p, target_lang=tgt_code)
        dropped = parity.get("dropped_source_indices") or []
        if dropped:
            issues.append(_make_issue(
                page_number=page_number,
                paragraph_number=paragraph_number,
                source_lang=source_lang,
                target_lang=tgt_code,
                original_text=src_p,
                existing_translation=tgt_p,
                problem_description=f"Sentence-parity check detected {len(dropped)} possibly omitted sentence(s) (index {dropped[:5]}).",
                error_category="Missing Content",
                severity="high",
                confidence_score=0.82,
            ))

    # Numbers & URLs/emails survival
    src_nums = Counter(_NUM_TOKEN_RE.findall(_ascii_digits(src_p)))
    tgt_nums = Counter(_NUM_TOKEN_RE.findall(_ascii_digits(tgt_p)))
    missing_nums = [num for num, cnt in src_nums.items() if tgt_nums[num] < cnt and len(num) >= 2]
    if missing_nums:
        issues.append(_make_issue(
            page_number=page_number,
            paragraph_number=paragraph_number,
            source_lang=source_lang,
            target_lang=tgt_code,
            original_text=src_p,
            existing_translation=tgt_p,
            problem_description=f"Missing number(s)/date(s) from source: {', '.join(missing_nums[:6])}.",
            error_category="Missing Content",
            severity="critical",
            confidence_score=0.95,
        ))
    src_urls = [u.rstrip(".,;:!?।॥)") for u in _URL_EMAIL_RE.findall(src_p)]
    missing_urls = [u for u in src_urls if u not in tgt_p]
    if missing_urls:
        issues.append(_make_issue(
            page_number=page_number,
            paragraph_number=paragraph_number,
            source_lang=source_lang,
            target_lang=tgt_code,
            original_text=src_p,
            existing_translation=tgt_p,
            problem_description=f"Missing or altered URL/email literal(s): {', '.join(missing_urls[:3])}.",
            error_category="Formatting",
            severity="high",
            confidence_score=0.96,
        ))

    # 2. Script purity & punctuation spelling hygiene (Urdu RTL protected!)
    in_sc, foreign_sc = count_target_script_chars(tgt_p, tgt_code)
    total_sc = in_sc + foreign_sc
    if total_sc >= 12 and foreign_sc >= 6 and (foreign_sc / float(total_sc)) >= 0.15:
        issues.append(_make_issue(
            page_number=page_number,
            paragraph_number=paragraph_number,
            source_lang=source_lang,
            target_lang=tgt_code,
            original_text=src_p,
            existing_translation=tgt_p,
            problem_description=(
                f"Detected {foreign_sc} non-{profile.script_name} letters "
                f"({foreign_sc * 100 // total_sc}% of paragraph). Check for untranslated words or wrong-script bleed."
            ),
            error_category="Spelling",
            severity="high",
            confidence_score=0.90,
        ))

    # Stray Arabic comma/semicolon in NON-RTL Indic languages
    _punct_running = tgt_p
    if not profile.is_rtl and re.search(r"[،؛؟]", _punct_running):
        _punct_running = _punct_running.replace("،", ",").replace("؛", ";").replace("؟", "?")
        issues.append(_make_issue(
            page_number=page_number,
            paragraph_number=paragraph_number,
            source_lang=source_lang,
            target_lang=tgt_code,
            original_text=src_p,
            existing_translation=tgt_p,
            problem_description=f"Stray Perso-Arabic punctuation found in {profile.name} text.",
            error_category="Spelling",
            severity="medium",
            suggested_correction=_punct_running,
            confidence_score=0.97,
        ))

    # Stray Devanagari danda `।` inside Dravidian / Gujarati / Urdu / English text
    if profile.sentence_terminator != "।" and "।" in _punct_running:
        repl_t = "۔" if tgt_code == "urd" else "."
        _punct_running = _punct_running.replace("।", repl_t)
        issues.append(_make_issue(
            page_number=page_number,
            paragraph_number=paragraph_number,
            source_lang=source_lang,
            target_lang=tgt_code,
            original_text=src_p,
            existing_translation=tgt_p,
            problem_description=f"Stray Devanagari danda '।' found in {profile.name} text (expected '{repl_t}').",
            error_category="Spelling",
            severity="medium",
            suggested_correction=_punct_running,
            confidence_score=0.96,
        ))

    # Adjacent duplicate word check (e.g., `के के`)
    dup_m = _REPEATED_WORD_RE.search(tgt_p)
    if dup_m:
        fixed_dup = _REPEATED_WORD_RE.sub(r"\1", tgt_p)
        issues.append(_make_issue(
            page_number=page_number,
            paragraph_number=paragraph_number,
            source_lang=source_lang,
            target_lang=tgt_code,
            original_text=src_p,
            existing_translation=tgt_p,
            problem_description=f"Repeated adjacent word detected: '{dup_m.group(1)} {dup_m.group(1)}'.",
            error_category="Grammar",
            severity="medium",
            # Repetition is often correct grammar in Indian languages: flag for a
            # human, and keep the score below the auto-fix threshold.
            suggested_correction=fixed_dup,
            confidence_score=0.87 if tgt_code == "eng" else 0.60,
        ))

    # 3. Unnatural Translation (language-profile calques + repetitive starters)
    for label, pat in profile.common_calques:
        if re.search(pat, tgt_p, re.MULTILINE | re.IGNORECASE):
            issues.append(_make_issue(
                page_number=page_number,
                paragraph_number=paragraph_number,
                source_lang=source_lang,
                target_lang=tgt_code,
                original_text=src_p,
                existing_translation=tgt_p,
                problem_description=f"Unnatural / machine-like phrasing: {label}.",
                error_category="Unnatural Translation",
                severity="medium",
                confidence_score=0.86,
            ))
    mt_hits = detect_mt_patterns([{"id": str(paragraph_number), "source": src_p, "target": tgt_p}])
    for mh in mt_hits:
        if "Repetitive sentence starter" in str(mh.get("pattern") or ""):
            issues.append(_make_issue(
                page_number=page_number,
                paragraph_number=paragraph_number,
                source_lang=source_lang,
                target_lang=tgt_code,
                original_text=src_p,
                existing_translation=tgt_p,
                problem_description=str(mh["pattern"]),
                error_category="Unnatural Translation",
                severity="low",
                confidence_score=0.80,
            ))

    # 4. Terminology check against approved glossary
    for src_term, approved_tgt in glossary.items():
        st_clean = str(src_term or "").strip()
        at_clean = str(approved_tgt or "").strip()
        if not st_clean or not at_clean or len(st_clean) < 3:
            continue
        if re.search(r"\b" + re.escape(st_clean) + r"\b", src_p, re.IGNORECASE):
            if at_clean not in tgt_p:
                issues.append(_make_issue(
                    page_number=page_number,
                    paragraph_number=paragraph_number,
                    source_lang=source_lang,
                    target_lang=tgt_code,
                    original_text=src_p,
                    existing_translation=tgt_p,
                    problem_description=(
                        f"Glossary term '{st_clean}' should be rendered as '{at_clean}'."
                    ),
                    error_category="Terminology",
                    severity="high",
                    confidence_score=0.90,
                ))

    # 5. Formatting structure parity (bullets / numbered lists / pipe tables)
    src_bullets = len(_BULLET_LINE_RE.findall(src_p))
    tgt_bullets = len(_BULLET_LINE_RE.findall(tgt_p))
    if src_bullets >= 2 and abs(src_bullets - tgt_bullets) >= 1:
        issues.append(_make_issue(
            page_number=page_number,
            paragraph_number=paragraph_number,
            source_lang=source_lang,
            target_lang=tgt_code,
            original_text=src_p,
            existing_translation=tgt_p,
            problem_description=f"List formatting mismatch: source has {src_bullets} list item(s), translation has {tgt_bullets}.",
            error_category="Formatting",
            severity="medium",
            confidence_score=0.89,
        ))
    src_tables = len(_PIPE_TABLE_LINE_RE.findall(src_p))
    tgt_tables = len(_PIPE_TABLE_LINE_RE.findall(tgt_p))
    if src_tables >= 2 and tgt_tables < src_tables:
        issues.append(_make_issue(
            page_number=page_number,
            paragraph_number=paragraph_number,
            source_lang=source_lang,
            target_lang=tgt_code,
            original_text=src_p,
            existing_translation=tgt_p,
            problem_description=f"Table structure mismatch: source has {src_tables} row(s), translation has {tgt_tables}.",
            error_category="Formatting",
            severity="high",
            confidence_score=0.91,
        ))

    return issues


def _audit_transliteration_consistency(
    aligned_items: Sequence[Tuple[int, int, str, str]],
    *,
    source_lang: str,
    target_lang: str,
) -> List[Dict[str, Any]]:
    """
    Flags proper-name/institution terms that appear on multiple paragraphs/pages with
    inconsistent presence of Latin bleed vs target-script transliteration.
    """
    profile = get_language_profile(target_lang)
    if profile.family == "latin":
        return []
    seen_latin_leak: Dict[str, List[Tuple[int, int, str, str]]] = defaultdict(list)
    seen_translit_ok: Dict[str, int] = defaultdict(int)
    for pn, pno, sp, tp in aligned_items:
        if not sp or not tp:
            continue
        for m in _PROPER_SPAN_RE.finditer(sp):
            term = m.group(0).strip().rstrip(".,;:")
            first_w = term.split()[0]
            if first_w in _STOP_PROPER or len(term) < 4:
                continue
            if re.search(r"\b" + re.escape(term) + r"\b", tp):
                seen_latin_leak[term].append((pn, pno, sp, tp))
            else:
                seen_translit_ok[term] += 1

    issues: List[Dict[str, Any]] = []
    for term, leak_locs in seen_latin_leak.items():
        if seen_translit_ok.get(term, 0) >= 1:
            pn, pno, sp, tp = leak_locs[0]
            issues.append(_make_issue(
                page_number=pn,
                paragraph_number=pno,
                source_lang=source_lang,
                target_lang=profile.code,
                original_text=sp,
                existing_translation=tp,
                problem_description=(
                    f"Inconsistent transliteration: '{term}' appears in English here but is transliterated into {profile.name} elsewhere ({seen_translit_ok[term]} place(s))."
                ),
                error_category="Transliteration",
                severity="high",
                confidence_score=0.92,
            ))
    return issues


def _run_llm_paragraph_audit(
    *,
    page_number: int,
    paragraph_number: int,
    src_p: str,
    tgt_p: str,
    source_lang: str,
    target_lang: str,
    glossary: Dict[str, str],
    model_name: str,
    transport_fn: Optional[Callable[[Dict[str, Any]], str]],
) -> Tuple[List[Dict[str, Any]], bool]:
    """Runs bilingual LLM semantic QA; returns `(issues, failed_flag)`."""
    profile = get_language_profile(target_lang)
    src_profile = get_language_profile(source_lang)
    gloss_hint = ", ".join(f"{k}=>{v}" for k, v in list(glossary.items())[:25])
    sys_prompt = (
        f"You are a strict bilingual {src_profile.name}-to-{profile.name} translation QA auditor. "
        f"Compare <source> and <translation> carefully. {profile.grammar_checklist} "
        "Report ONLY real errors using these exact categories: "
        + ", ".join(QA_ERROR_CATEGORIES)
        + ". Return a valid JSON array of objects (empty [] if clean), each with keys: "
        "error_category, severity ('critical'|'high'|'medium'|'low'), problem_description, "
        "suggested_correction (full corrected paragraph or empty string), confidence_score (0.0 to 1.0). "
        "Do NOT invent facts or claim authorship."
    )
    if gloss_hint:
        sys_prompt += f" Approved glossary: {gloss_hint}."
    user_prompt = f"<source>\n{src_p}\n</source>\n\n<translation>\n{tgt_p}\n</translation>"

    raw: Optional[str] = None
    last_reason = ""
    for attempt in range(2):
        raw, last_reason = _call_local_chat_completion_with_reason(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            model_name=model_name,
            transport_fn=transport_fn,
        )
        if raw:
            break
        if transport_fn is not None or attempt >= 1:
            break
        time.sleep(0.5)

    if not raw:
        record_runtime_incident(
            "services.translation_qa_engine",
            "llm_paragraph_audit",
            RuntimeError(last_reason or "empty_llm_qa_response"),
            context=f"p{page_number}_para{paragraph_number}_{profile.code}",
            severity="warning",
        )
        return [], True

    m = re.search(r"\[[\s\S]*\]", raw)
    if not m:
        return [], True
    try:
        parsed = json.loads(m.group(0))
    except Exception as _j_exc:
        record_runtime_incident(
            "services.translation_qa_engine",
            "llm_qa_json_parse",
            _j_exc,
            context=f"p{page_number}_para{paragraph_number}",
            severity="warning",
        )
        return [], True

    if not isinstance(parsed, list):
        return [], True

    out: List[Dict[str, Any]] = []
    for item in parsed[:5]:
        if not isinstance(item, dict):
            continue
        cat = str(item.get("error_category") or "Unnatural Translation").strip()
        if cat not in QA_ERROR_CATEGORIES:
            cat = "Unnatural Translation"
        desc = str(item.get("problem_description") or "").strip()
        if not desc:
            continue
        out.append(_make_issue(
            page_number=page_number,
            paragraph_number=paragraph_number,
            source_lang=source_lang,
            target_lang=profile.code,
            original_text=src_p,
            existing_translation=tgt_p,
            problem_description=desc,
            error_category=cat,
            severity=str(item.get("severity") or "medium").lower(),
            suggested_correction=str(item.get("suggested_correction") or "").strip(),
            confidence_score=float(item.get("confidence_score", 0.80) or 0.80),
            detector="bilingual_llm",
        ))
    return out, False


def run_translation_qa_audit(
    pages: Sequence[Dict[str, Any]],
    *,
    source_lang: str = "eng",
    target_lang: str = "hin",
    glossary: Optional[Dict[str, str]] = None,
    use_llm: bool = False,
    model_name: str = "",
    transport_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
    page_numbers: Optional[Sequence[int]] = None,
    max_llm_paragraphs: int = 60,
) -> Dict[str, Any]:
    """Runs the 9-category bilingual QA audit across selected or all pages."""
    src_code = normalize_lang_code(source_lang)
    tgt_code = normalize_lang_code(target_lang)
    eff_glossary = dict(glossary or {})
    allowed_pns = {int(p) for p in page_numbers} if page_numbers else None

    issues: List[Dict[str, Any]] = []
    aligned_all: List[Tuple[int, int, str, str]] = []
    manual_review_pages: set[int] = set()
    manual_review_paras = 0
    pages_checked = 0
    paras_checked = 0
    llm_calls_used = 0

    for idx, pg in enumerate(pages, start=1):
        pn = int(pg.get("page_number") or idx)
        if allowed_pns is not None and pn not in allowed_pns:
            continue
        orig_txt = str(pg.get("original_text") or "")
        tgt_txt = str(pg.get("translated_text") or "")
        if not orig_txt.strip() and not tgt_txt.strip():
            continue
        pages_checked += 1
        aligned = split_aligned_paragraphs(orig_txt, tgt_txt)
        for pno, sp, tp in aligned:
            paras_checked += 1
            aligned_all.append((pn, pno, sp, tp))
            issues.extend(_check_paragraph_deterministic(
                page_number=pn,
                paragraph_number=pno,
                src_p=sp,
                tgt_p=tp,
                source_lang=src_code,
                target_lang=tgt_code,
                glossary=eff_glossary,
            ))
            if use_llm and sp.strip() and tp.strip() and llm_calls_used < max(1, int(max_llm_paragraphs)):
                llm_calls_used += 1
                llm_issues, failed = _run_llm_paragraph_audit(
                    page_number=pn,
                    paragraph_number=pno,
                    src_p=sp,
                    tgt_p=tp,
                    source_lang=src_code,
                    target_lang=tgt_code,
                    glossary=eff_glossary,
                    model_name=model_name,
                    transport_fn=transport_fn,
                )
                issues.extend(llm_issues)
                if failed:
                    manual_review_paras += 1
                    manual_review_pages.add(pn)

    issues.extend(_audit_transliteration_consistency(
        aligned_all, source_lang=src_code, target_lang=tgt_code
    ))

    for pg in pages:
        if pg.get("needs_manual_review"):
            manual_review_pages.add(int(pg.get("page_number") or 0))

    summary = _summarize_issues(
        issues=issues,
        total_pages_translated=pages_checked,
        total_paragraphs_checked=paras_checked,
        needs_manual_review_paragraphs=manual_review_paras,
    )
    return {
        "source_lang": src_code,
        "target_lang": tgt_code,
        "issues": issues,
        "summary": summary,
        "needs_manual_review_pages": sorted(p for p in manual_review_pages if p > 0),
        "authorship_disclaimer": QA_AUTHORSHIP_DISCLAIMER,
    }


def _summarize_issues(
    *,
    issues: Sequence[Dict[str, Any]],
    total_pages_translated: int,
    total_paragraphs_checked: int,
    needs_manual_review_paragraphs: int = 0,
) -> Dict[str, Any]:
    by_cat: Dict[str, int] = {c: 0 for c in QA_ERROR_CATEGORIES}
    corrected_paras: set[Tuple[int, int]] = set()
    pending_cnt = 0
    crit_mistrans = 0
    for it in issues:
        cat = str(it.get("error_category") or "")
        if cat in by_cat:
            by_cat[cat] += 1
        st_val = str(it.get("status") or "pending")
        if st_val == "pending":
            pending_cnt += 1
        elif st_val == "approved":
            corrected_paras.add((int(it.get("page_number", 0)), int(it.get("paragraph_number", 0))))
        if cat == "Mistranslation" and str(it.get("severity") or "").lower() in ("critical", "high"):
            crit_mistrans += 1
    return {
        "total_pages_translated": int(total_pages_translated),
        "total_paragraphs_checked": int(total_paragraphs_checked),
        "issues_detected": len(issues),
        "critical_mistranslations": crit_mistrans,
        "grammar_errors": by_cat["Grammar"],
        "missing_content": by_cat["Missing Content"],
        "terminology_inconsistencies": by_cat["Terminology"] + by_cat["Transliteration"],
        "corrected_paragraphs": len(corrected_paras),
        "pending_human_reviews": pending_cnt,
        "needs_manual_review_paragraphs": int(needs_manual_review_paragraphs),
        "by_category": by_cat,
    }


def apply_qa_issue_decision(
    bundle: Dict[str, Any],
    qa_report: Dict[str, Any],
    issue_id: str,
    decision: str,
    *,
    manual_text: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Applies a human decision (`approve` | `reject` | `manual_edit`) to a QA issue.
    Approved or manually edited paragraphs set `is_human_locked=True` so future AI passes
    never overwrite human edits.
    """
    dec = (decision or "").strip().lower()
    if dec not in ("approve", "reject", "manual_edit"):
        raise ValueError(f"Unsupported QA decision: {decision!r}")

    issues = qa_report.get("issues") or []
    target_issue = next((it for it in issues if it.get("issue_id") == issue_id), None)
    if target_issue is None:
        return {"ok": False, "error": f"Issue {issue_id!r} not found."}

    if dec == "reject":
        target_issue["status"] = "rejected"
        qa_report["summary"] = _summarize_issues(
            issues=issues,
            total_pages_translated=int(qa_report.get("summary", {}).get("total_pages_translated", 0)),
            total_paragraphs_checked=int(qa_report.get("summary", {}).get("total_paragraphs_checked", 0)),
            needs_manual_review_paragraphs=int(qa_report.get("summary", {}).get("needs_manual_review_paragraphs", 0)),
        )
        return {"ok": True, "status": "rejected", "issue_id": issue_id}

    new_para = (manual_text if dec == "manual_edit" else target_issue.get("suggested_correction")) or ""
    new_para = str(new_para).strip()
    if not new_para:
        return {"ok": False, "error": "Replacement text is empty."}

    pn = int(target_issue["page_number"])
    pno = int(target_issue["paragraph_number"])
    pages = bundle.get("pages") or []
    page_obj = next((p for idx, p in enumerate(pages, start=1) if int(p.get("page_number") or idx) == pn), None)
    if page_obj is None:
        return {"ok": False, "error": f"Page {pn} not found in bundle."}

    paras = [p.strip() for p in re.split(r"\n\s*\n", str(page_obj.get("translated_text") or "").replace("\r\n", "\n")) if p.strip()]
    while len(paras) < pno:
        paras.append("")
    paras[pno - 1] = new_para
    page_obj["translated_text"] = "\n\n".join(p for p in paras if p)
    page_obj["is_human_locked"] = True
    page_obj["edited"] = True
    target_issue["existing_translation"] = new_para
    target_issue["status"] = "approved"
    qa_report["summary"] = _summarize_issues(
        issues=issues,
        total_pages_translated=int(qa_report.get("summary", {}).get("total_pages_translated", 0)),
        total_paragraphs_checked=int(qa_report.get("summary", {}).get("total_paragraphs_checked", 0)),
        needs_manual_review_paragraphs=int(qa_report.get("summary", {}).get("needs_manual_review_paragraphs", 0)),
    )
    return {"ok": True, "status": "approved", "issue_id": issue_id, "page_number": pn}


def auto_fix_safe_qa_issues(
    bundle: Dict[str, Any],
    qa_report: Dict[str, Any],
    *,
    min_confidence: float = 0.85,
) -> Dict[str, Any]:
    """
    Applies high-confidence suggested corrections ONLY on unlocked pages (`not is_human_locked`)
    when `EnhanceSafetyChecker` confirms zero factual/number corruption.
    """
    pages = bundle.get("pages") or []
    page_map = {int(p.get("page_number") or idx): p for idx, p in enumerate(pages, start=1)}
    tgt_lang = str(qa_report.get("target_lang") or bundle.get("target_lang") or "hin")
    applied = 0
    skipped_locked = 0
    skipped_unsafe = 0

    for it in qa_report.get("issues") or []:
        if str(it.get("status") or "pending") != "pending":
            continue
        sug = str(it.get("suggested_correction") or "").strip()
        if not sug or float(it.get("confidence_score") or 0.0) < float(min_confidence):
            continue
        pn = int(it["page_number"])
        pno = int(it["paragraph_number"])
        pg = page_map.get(pn)
        if pg is None:
            continue
        if pg.get("is_human_locked"):
            skipped_locked += 1
            continue
        cur_p = str(it.get("existing_translation") or "")
        safety = EnhanceSafetyChecker.check_safety(
            source_text=str(it.get("original_text") or cur_p),
            current_text=cur_p,
            enhanced_text=sug,
            target_lang=tgt_lang,
        )
        if not safety.get("is_valid") or any("Number mismatch" in f for f in safety.get("flags", [])):
            skipped_unsafe += 1
            continue
        paras = [p.strip() for p in re.split(r"\n\s*\n", str(pg.get("translated_text") or "").replace("\r\n", "\n")) if p.strip()]
        if 1 <= pno <= len(paras):
            paras[pno - 1] = sug
            pg["translated_text"] = "\n\n".join(paras)
            pg["edited"] = True
            it["existing_translation"] = sug
            it["status"] = "approved"
            applied += 1

    qa_report["summary"] = _summarize_issues(
        issues=qa_report.get("issues") or [],
        total_pages_translated=int(qa_report.get("summary", {}).get("total_pages_translated", 0)),
        total_paragraphs_checked=int(qa_report.get("summary", {}).get("total_paragraphs_checked", 0)),
        needs_manual_review_paragraphs=int(qa_report.get("summary", {}).get("needs_manual_review_paragraphs", 0)),
    )
    return {"applied": applied, "skipped_locked": skipped_locked, "skipped_unsafe": skipped_unsafe}
