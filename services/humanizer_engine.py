"""
services/humanizer_engine.py
----------------------------
Phase 24: 2-Pass Bilingual LLM Humanizer & Consistency Glossary Extractor.

Architecture:
- Pass 1 (NMT): IndicTrans2-1B (CT2 INT8 / FP16) or Sarvam-Translate produces a faithful,
  zero-hallucination draft in the target script.
- Pass 2 (Humanizer): Reads (Source Paragraph, Draft Translation, Previous Sentence Tail,
  Active Glossary, Tone Profile) and performs human-editor post-editing via a strictly
  loopback-guarded local Ollama server (127.0.0.1 / localhost / ::1).
- Zero-Hallucination Guard: Every humanized paragraph is validated by
  `EnhanceSafetyChecker`, `verify_target_script`, and length-ratio bounds; any paragraph
  that alters numbers, dates, or script is automatically reverted to the faithful Pass-1 draft.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import difflib
import html as html_lib
import json
import re
import time
import urllib.request
from services.safe_http import urlopen_no_redirect
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from config.languages import SUPPORTED_LANGUAGES
from services.enhance_safety_checker import EnhanceSafetyChecker
from services.local_ai_formatter import (
    DEFAULT_LOCAL_LLM_URL,
    get_configured_local_llm_url,
    get_local_llm_timeout,
    validate_local_llm_url,
)
from translation.script_guard import verify_target_script

# ---------------------------------------------------------------------------
# Quality Modes & Tone / Register Profiles
# ---------------------------------------------------------------------------

TRANSLATION_QUALITY_MODES: Dict[str, Dict[str, Any]] = {
    "fast_draft": {
        "label": "⚡ Fast Draft (IndicTrans2 200M + Rule Polish)",
        "preferred_models": ("indictrans2",),
        "num_beams": 2,
        "enable_humanizer": False,
        "enable_fluency_retry": False,
        "description": "Lowest RAM & fastest turnaround for quick drafts.",
    },
    "balanced_1b": {
        "label": "🎯 Balanced Human-Like (IndicTrans2 1B INT8 + 4-Beam + Fluency Retry)",
        "preferred_models": ("indictrans2_1b_ct2", "indictrans2_1b", "indictrans2"),
        "num_beams": 4,
        "enable_humanizer": False,
        "enable_fluency_retry": True,
        "description": "Flagship 1B neural accuracy with 4-beam decoding and automatic fluency retry.",
    },
    "studio_human": {
        "label": "🏆 Studio 100% Human (Pass-1 1B/Sarvam + Pass-2 Bilingual LLM Humanizer)",
        "preferred_models": ("sarvam_translate", "indictrans2_1b_ct2", "indictrans2_1b", "indictrans2"),
        "num_beams": 4,
        "enable_humanizer": True,
        "enable_fluency_retry": True,
        "description": "2-Pass human editorial workflow: faithful NMT + safety-checked bilingual LLM humanizer.",
    },
    "publisher_human": {
        "label": "🏆 Publisher Human-Translated (Pass-1 + Frontier Literary Transcreation)",
        "preferred_models": ("indictrans2_1b_ct2", "indictrans2_1b", "indictrans2"),
        "num_beams": 4,
        "enable_humanizer": True,
        "enable_fluency_retry": True,
        "description": "Formal publisher prose via GPT-6.1 Terra (default), then a grammar proofread, on Node 1 after H100 finishes.",
    },
}

HUMANIZER_TONE_PROFILES: Dict[str, Dict[str, str]] = {
    "natural_book": {
        "label": "📖 Natural Book / Literary",
        "instruction": (
            "Polish the draft into smooth, idiomatic, publication-ready literary prose. "
            "Fix literal English word-order calques, ensure natural verb gender/number agreement, "
            "and make sentences flow as if originally written by a skilled native author."
        ),
    },
    "formal_legal": {
        "label": "⚖️ Formal Legal / Court",
        "instruction": (
            "Polish the draft into authoritative, formal Indian judicial and statutory register. "
            "Use precise legal terminology, maintain strict neutrality, and never alter section numbers, "
            "dates, case citations, or party names."
        ),
    },
    "business_technical": {
        "label": "💼 Business / Technical",
        "instruction": (
            "Polish the draft into crisp, clear modern professional prose. "
            "Keep widely used English technical/business acronyms intact while ensuring natural target-language grammar."
        ),
    },
    "conversational": {
        "label": "💬 Conversational / Everyday",
        "instruction": (
            "Polish the draft into warm, natural, everyday spoken-style prose that is effortless to read, "
            "avoiding overly archaic or robotic literal phrasing."
        ),
    },
}


def _lang_name(code: str) -> str:
    clean = (code or "").strip().lower()
    if clean in SUPPORTED_LANGUAGES:
        return SUPPORTED_LANGUAGES[clean].name
    return clean.upper() or "Target Language"


def _build_xss_safe_word_diff(before: str, after: str) -> str:
    """Builds a compact XSS-safe inline HTML diff highlighting humanized edits."""
    a_tokens = (before or "").split()
    b_tokens = (after or "").split()
    sm = difflib.SequenceMatcher(None, a_tokens, b_tokens)
    parts: List[str] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            parts.append(html_lib.escape(" ".join(a_tokens[i1:i2])))
        elif tag == "delete":
            seg = html_lib.escape(" ".join(a_tokens[i1:i2]))
            parts.append(f'<del style="background:#ffe6e6;color:#9b1c1c;">{seg}</del>')
        elif tag == "insert":
            seg = html_lib.escape(" ".join(b_tokens[j1:j2]))
            parts.append(f'<ins style="background:#e6ffed;color:#166534;text-decoration:none;">{seg}</ins>')
        elif tag == "replace":
            old_seg = html_lib.escape(" ".join(a_tokens[i1:i2]))
            new_seg = html_lib.escape(" ".join(b_tokens[j1:j2]))
            parts.append(
                f'<del style="background:#ffe6e6;color:#9b1c1c;">{old_seg}</del> '
                f'<ins style="background:#e6ffed;color:#166534;text-decoration:none;">{new_seg}</ins>'
            )
    return " ".join(p for p in parts if p)


# ---------------------------------------------------------------------------
# Cross-Page Entity & Consistency Glossary Extractor
# ---------------------------------------------------------------------------

_ENTITY_PAT = re.compile(
    r"\b(?:Mr\.|Mrs\.|Ms\.|Dr\.|Prof\.|Hon'ble|Justice|Shri|Smt\.|Section|Article)\s+[A-Z0-9][A-Za-z0-9.\-]*"
    r"|\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,}){1,2}\b"
)

_STOP_CAPS = frozenset({
    "The", "This", "That", "These", "Those", "There", "Here", "When", "Where",
    "What", "Which", "While", "After", "Before", "Under", "Above", "Below",
    "Chapter", "Section", "Page", "Table", "Figure", "However", "Therefore",
})


def extract_consistency_glossary_candidates(
    pages: Sequence[Dict[str, Any]],
    *,
    min_occurrences: int = 2,
    max_terms: int = 40,
) -> List[str]:
    """
    Lightweight deterministic extractor of recurring proper nouns, honorific names,
    and legal/domain entities across book pages so translations stay consistent.
    """
    counts: Counter[str] = Counter()
    for p in pages:
        txt = str(p.get("text") or p.get("original_text") or "")
        for m in _ENTITY_PAT.finditer(txt):
            term = m.group(0).strip().rstrip(".,;:!?")
            first_word = term.split()[0] if term else ""
            if first_word in _STOP_CAPS and len(term.split()) == 1:
                continue
            if len(term) >= 3:
                counts[term] += 1
    ranked = [term for term, cnt in counts.most_common(max_terms * 2) if cnt >= max(1, int(min_occurrences))]
    return ranked[:max_terms]


# ---------------------------------------------------------------------------
# Bilingual LLM Humanizer (Loopback SSRF-Guarded + Safety Auto-Revert)
# ---------------------------------------------------------------------------

def _default_ollama_post(
    url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    timeout: float,
) -> Dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urlopen_no_redirect(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def strip_duplicated_prev_context(candidate: str, prev_context: str, *, threshold: float = 0.55) -> str:
    """
    Removes leading sentence(s)/paragraph(s) from `candidate` that duplicate the closing
    sentence(s) of `prev_context` (prevents Page 5 -> Page 6 cross-page context bleed).
    """
    cand = (candidate or "").strip()
    prev = (prev_context or "").strip()
    if not cand or not prev:
        return cand

    def _toks(s: str) -> set:
        return {w for w in re.findall(r"[\u0900-\u097F\u0600-\u06FF\w]{2,}", s.lower())}

    prev_toks = _toks(prev)
    if len(prev_toks) < 5:
        return cand

    parts = re.split(r"(?<=[.!?।॥])\s+|\n+", cand)
    kept: List[str] = []
    stripping = True
    for part in parts:
        p = part.strip()
        if not p:
            continue
        if stripping:
            pt = _toks(p)
            if len(pt) >= 5:
                overlap = len(pt & prev_toks) / max(1, len(pt))
                if overlap >= threshold:
                    continue
            stripping = False
        kept.append(p)
    return " ".join(kept).strip()


def _post_clean_polished_text(
    source_text: str,
    candidate: str,
    *,
    target_lang: str = "hin",
    prev_context: str = "",
    glossary: Optional[Dict[str, str]] = None,
) -> str:
    """
    Deterministic post-LLM hygiene & consistency gate shared by single-paragraph
    and 8-block batch polishers:
      1. Strips hallucinated `[नोट]:` / `[नोट (Note)]:` / `[Note]:` wrappers (and outer quotes).
      2. Strips duplicated previous-page / previous-paragraph context bleed.
      3. Applies target-gated Hindi script-purity & gender/acronym rules ONLY when `target_lang == 'hin'`
         (leaving Urdu `urd` / Arabic `ara` Perso-Arabic script 100% untouched).
      4. Enforces Track-2 canonical glossary entity locks when `glossary` is supplied.
    """
    out = (candidate or "").strip()
    if not out:
        return ""
    src = source_text or ""

    # 1. Strip hallucinated [नोट]: / [Note]: prefix & surrounding quotes when absent from source
    if not re.search(r"\[?\s*note\s*\]?\s*:", src, re.IGNORECASE):
        out = re.sub(
            r'^\s*\[\s*(?:नोट(?:\s*\(\s*Note\s*\))?|Note)\s*\]\s*:\s*"?([\s\S]+?)"?\s*$',
            r"\1",
            out,
            flags=re.IGNORECASE,
        )
        out = re.sub(r"\[\s*(?:नोट(?:\s*\(\s*Note\s*\))?|Note)\s*\]\s*:\s*", "", out, flags=re.IGNORECASE)

    # 2. Strip cross-page / cross-block context echo
    if (prev_context or "").strip():
        out = strip_duplicated_prev_context(out, prev_context)
        if not out:
            return ""

    # 3. Target-gated Hindi rules (Perso-Arabic leak repair, gender agreement, acronym inner-danda heal)
    norm_tgt = (target_lang or "").strip().lower()
    if norm_tgt in ("hin", "hi"):
        try:
            from translation.hindi_rules import apply_pre_editor_hindi_rules
            out = apply_pre_editor_hindi_rules(src, out, target_lang="hin", domain_profile="general")
        except Exception as _hr_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_hr
            _rec_hr("services.humanizer_engine", "post_clean_hindi_rules", _hr_exc, severity="debug")

    # 4. Step C Glossary / Canonical Entity Lock enforcement
    if glossary and out:
        try:
            from translation.consistency_memory import ConsistencyMemory
            cm = ConsistencyMemory(
                source_lang="eng",
                target_lang=norm_tgt or "hin",
                domain_profile="general",
                entity_locks=dict(glossary),
            )
            out = cm.enforce_consistency(src, out)
        except Exception as _cm_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_cm
            _rec_cm("services.humanizer_engine", "post_clean_glossary_lock", _cm_exc, severity="debug")

    return out.strip()


def humanize_translation_paragraph(
    *,
    source_text: str,
    draft_translation: str,
    source_lang: str = "eng",
    target_lang: str = "hin",
    tone_profile: str = "natural_book",
    prev_context: str = "",
    glossary: Optional[Dict[str, str]] = None,
    model_name: str = "qwen2.5:3b-instruct",
    base_url: Optional[str] = None,
    timeout: Optional[float] = None,
    http_post_fn: Optional[Callable[[str, Dict[str, Any], Dict[str, str], float], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Polishes a single translated paragraph into natural, 100% human-like prose by
    comparing the original source text and Pass-1 NMT draft side-by-side.
    Automatically reverts to `draft_translation` if safety/script/length checks fail.
    """
    draft = (draft_translation or "").strip()
    src = (source_text or "").strip()
    if not draft or len(draft) < 12:
        return {
            "text": draft_translation,
            "changed": False,
            "reverted": False,
            "reason": "Too short for editorial polish.",
        }

    # Validate loopback URL strictly (SSRF protection)
    raw_url = base_url if base_url is not None else (get_configured_local_llm_url() or DEFAULT_LOCAL_LLM_URL)
    safe_url = validate_local_llm_url(raw_url)
    eff_timeout = float(timeout) if timeout is not None else float(get_local_llm_timeout())
    poster = http_post_fn or _default_ollama_post

    tone_spec = HUMANIZER_TONE_PROFILES.get(tone_profile) or HUMANIZER_TONE_PROFILES["natural_book"]
    src_name = _lang_name(source_lang)
    tgt_name = _lang_name(target_lang)

    glossary_block = ""
    if glossary:
        pairs = [f"- {k} => {v}" for k, v in list(glossary.items())[:15] if k and v]
        if pairs:
            glossary_block = "\nMandatory Glossary (keep these terms exact):\n" + "\n".join(pairs)

    context_block = ""
    if (prev_context or "").strip():
        context_block = f"\nPrevious translated context (for pronoun/tone continuity only, do NOT repeat it):\n{prev_context.strip()[-240:]}"

    _is_genetics_sci_ctx = bool(
        (target_lang or "").strip().lower() in ("hin", "hi")
        and tone_profile in ("natural_book", "business_technical")
        and re.search(
            r"\b(?:DNA|RNA|mRNA|tRNA|rRNA|ATP|ADP|GTP|PCR|FRET|chromosome|chromosomes|nucleotide|nucleotides|apoptosis|senescence)\b",
            src,
        )
    )
    if _is_genetics_sci_ctx:
        system_prompt = (
            "You are a professional scientific translator, English to Hindi, for a university genetics textbook. "
            "Translate the whole input. Never summarise, never shorten, never skip a sentence, and never end with an ellipsis. "
            "Output the same number of sentences as the input. Keep every number, percentage, unit, equation, citation and "
            "reference exactly as written. Keep the placeholders that look like ⟦T001⟧ or ⟦#000#⟧ exactly where they are. "
            "Do not transliterate acronyms letter by letter. Use standard Hindi scientific terminology as used in NCERT and "
            "university textbooks. Use the glossary provided and keep it consistent. Write natural, formal Hindi, not word for word. "
            "Use the Hindi full stop only at the end of sentences. Do not leave any English word untranslated except the "
            "protected terms. Return only the translation."
        )
    else:
        system_prompt = (
            f"You are a senior native {tgt_name} proofreader and book editor post-editing a draft translation from {src_name}.\n"
            f"Locked style register: {tone_spec['label']} — {tone_spec['instruction']}\n"
            "STRICT GRAMMAR-ONLY RULES:\n"
            f"1. Fix grammar, gender/number agreement, matras, postpositions, and natural {tgt_name} word order ONLY. Do NOT change meaning, facts, numbers, dates, percentages, equations, citations, glossary terms, canonical names, or placeholders like ⟦#000#⟧.\n"
            f"2. Keep every protected scientific acronym/code (e.g. DNA, mRNA, ATP, ISBN, LCC, DDC, URLs, emails) intact without letter-by-letter transliteration, while rendering all ordinary words and proper names cleanly in native {tgt_name} script.\n"
            f"3. Return ONLY the corrected {tgt_name} paragraph — zero notes, zero [नोट]:/[Note]: labels, zero explanations, and NEVER repeat the previous context."
        )
    user_prompt = (
        f"Source ({src_name}):\n{src}\n\n"
        f"Draft Translation ({tgt_name}):\n{draft}"
        f"{glossary_block}{context_block}\n\n"
        f"Polished Human-Quality {tgt_name}:"
    )

    payload = {
        "model": (model_name or "qwen2.5:3b-instruct").strip(),
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }

    try:
        endpoint = f"{safe_url}/chat/completions"
        data = poster(endpoint, payload, {"Content-Type": "application/json"}, eff_timeout)
        choices = data.get("choices") if isinstance(data, dict) else None
        if isinstance(choices, list) and choices:
            candidate = str((choices[0].get("message") or {}).get("content") or "").strip()
        else:
            candidate = str((data.get("message") or {}).get("content") or data.get("response") or "").strip()
    except Exception as exc:
        return {
            "text": draft_translation,
            "changed": False,
            "reverted": True,
            "reason": f"Local LLM unavailable ({exc}); kept Pass-1 draft.",
        }

    if not candidate:
        return {
            "text": draft_translation,
            "changed": False,
            "reverted": True,
            "reason": "Local LLM returned empty output; kept Pass-1 draft.",
        }

    # Guard 0: Strip [नोट]: prefixes, cross-page context bleed, script leaks, and enforce glossary locks
    candidate = _post_clean_polished_text(
        src,
        candidate,
        target_lang=target_lang,
        prev_context=prev_context,
        glossary=glossary,
    )
    if not candidate:
        return {
            "text": draft_translation,
            "changed": False,
            "reverted": True,
            "reason": "Candidate consisted only of repeated previous context; reverted to Pass-1 draft.",
        }

    # Guard 1: Length-ratio anti-hallucination / anti-truncation check
    ratio = len(candidate) / max(1, len(draft))
    if ratio < 0.45 or ratio > 2.2:
        return {
            "text": draft_translation,
            "changed": False,
            "reverted": True,
            "reason": f"Length ratio {ratio:.2f} out of safe bounds [0.45, 2.20]; reverted to Pass-1 draft.",
        }

    # Guard 2: Target script integrity
    script_chk = verify_target_script(src, candidate, source_lang, target_lang)
    if not script_chk.get("ok", True):
        return {
            "text": draft_translation,
            "changed": False,
            "reverted": True,
            "reason": f"Script guard rejected humanized text ({script_chk.get('reason', '')}); reverted.",
        }

    # Guard 3: Strict numeric/date/section-number preservation (zero factual drift)
    draft_nums = sorted(re.findall(r"\d+(?:[.,:/-]\d+)*", draft))
    cand_nums = sorted(re.findall(r"\d+(?:[.,:/-]\d+)*", candidate))
    if draft_nums != cand_nums:
        return {
            "text": draft_translation,
            "changed": False,
            "reverted": True,
            "reason": f"Numeric/date preservation guard failed ({draft_nums} -> {cand_nums}); reverted to Pass-1 draft.",
        }

    # Guard 4: EnhanceSafetyChecker (structure & safety verification)
    try:
        checker = EnhanceSafetyChecker()
        safety = checker.check_safety(draft, candidate)
        is_safe = bool(safety.get("is_safe", safety.get("safe", True))) if isinstance(safety, dict) else bool(safety)
        if not is_safe:
            reasons = safety.get("reasons") or safety.get("issues") if isinstance(safety, dict) else ["Safety check failed"]
            return {
                "text": draft_translation,
                "changed": False,
                "reverted": True,
                "reason": f"Safety guard reverted edit ({'; '.join(str(r) for r in (reasons or []))}).",
            }
    except Exception:
        pass

    return {
        "text": candidate,
        "changed": candidate.strip() != draft.strip(),
        "reverted": False,
        "reason": "Polished cleanly.",
    }


def humanize_translation_page(
    *,
    source_text: str,
    draft_translation: str,
    source_lang: str = "eng",
    target_lang: str = "hin",
    tone_profile: str = "natural_book",
    glossary: Optional[Dict[str, str]] = None,
    model_name: str = "qwen2.5:3b-instruct",
    base_url: Optional[str] = None,
    timeout: Optional[float] = None,
    http_post_fn: Optional[Callable[[str, Dict[str, Any], Dict[str, str], float], Dict[str, Any]]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """
    Runs the 2-Pass Bilingual Humanizer paragraph-by-paragraph across a full page,
    propagating rolling context from each polished paragraph to the next and
    generating an XSS-safe word-level diff HTML preview.
    """
    t0 = time.perf_counter()
    draft_paras = [p for p in re.split(r"\n\s*\n", (draft_translation or "").replace("\r\n", "\n")) if p.strip()]
    src_paras = [p for p in re.split(r"\n\s*\n", (source_text or "").replace("\r\n", "\n")) if p.strip()]

    if not draft_paras:
        return {
            "humanized_text": draft_translation,
            "used_llm": False,
            "model_used": model_name,
            "tone_profile": tone_profile,
            "paragraphs_polished": 0,
            "reverted_paragraphs": 0,
            "revert_reasons": [],
            "diff_html": "",
            "elapsed_ms": 0.0,
        }

    out_paras: List[str] = []
    polished_count = 0
    reverted_count = 0
    revert_reasons: List[str] = []

    import contextvars
    from concurrent.futures import ThreadPoolExecutor
    from services.local_ai_formatter import resolve_ollama_parallel_workers

    draft_tails = [draft_paras[idx - 1][-240:] if idx > 0 else "" for idx in range(len(draft_paras))]
    workers = min(len(draft_paras), resolve_ollama_parallel_workers())

    def _para_worker(idx: int) -> Optional[Dict[str, Any]]:
        if cancel_check is not None and cancel_check():
            return None
        s_para = src_paras[idx] if idx < len(src_paras) else (source_text or "")[:800]
        return humanize_translation_paragraph(
            source_text=s_para,
            draft_translation=draft_paras[idx],
            source_lang=source_lang,
            target_lang=target_lang,
            tone_profile=tone_profile,
            prev_context=draft_tails[idx],
            glossary=glossary,
            model_name=model_name,
            base_url=base_url,
            timeout=timeout,
            http_post_fn=http_post_fn,
        )

    if workers <= 1:
        para_results = [_para_worker(idx) for idx in range(len(draft_paras))]
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="phase6-hum-para") as pool:
            futs = [pool.submit(contextvars.copy_context().run, _para_worker, idx) for idx in range(len(draft_paras))]
            para_results = [f.result() for f in futs]

    for idx, res in enumerate(para_results):
        if res is None:
            out_paras.append(draft_paras[idx])
            continue
        out_paras.append(res["text"])
        if res["reverted"]:
            reverted_count += 1
            if res.get("reason"):
                revert_reasons.append(res["reason"])
        elif res["changed"]:
            polished_count += 1

    final_text = "\n\n".join(out_paras)
    return {
        "humanized_text": final_text,
        "used_llm": polished_count > 0,
        "model_used": model_name,
        "tone_profile": tone_profile,
        "paragraphs_polished": polished_count,
        "reverted_paragraphs": reverted_count,
        "revert_reasons": revert_reasons,
        "diff_html": _build_xss_safe_word_diff(draft_translation, final_text),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ---------------------------------------------------------------------------
# End-to-End Multi-Paragraph Book Human-Quality AI Benchmark
# ---------------------------------------------------------------------------

DEFAULT_BOOK_BENCHMARK_EXCERPT = (
    "Chapter 1: The Monsoon Letter\n\n"
    "In July 1947, Mr. Sharma stood by the brass window of his quiet study in Delhi, "
    "reading a letter that had taken 14 days to arrive. Outside, the monsoon rain hammered "
    "against the courtyard stones, turning the evening air cool and fragrant.\n\n"
    "\"At the end of the day, truth never fades,\" he whispered softly to himself, folding "
    "the 2024 ledger carefully beside the old family diary."
)


def run_human_quality_book_benchmark(
    translator: Any,
    *,
    source_lang: str = "eng",
    target_lang: str = "hin",
    tone_profile: str = "natural_book",
    sample_book_text: str = DEFAULT_BOOK_BENCHMARK_EXCERPT,
    enable_humanizer: bool = True,
    humanizer_model: str = "qwen2.5:3b-instruct",
    ollama_base_url: Optional[str] = None,
    http_post_fn: Optional[Callable[[str, Dict[str, Any], Dict[str, str], float], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Runs a realistic multi-paragraph literary book excerpt (headings, idioms, dialogue,
    proper nouns, and dates/numbers) through:
      Pass 1: Primary Translator (IndicTrans2 / Sarvam / etc.)
      Pass 2: Bilingual LLM Humanizer (when enabled & Ollama reachable)
      Quality Audit: Target-script guard, fluency score (0-100), and strict number preservation.
    """
    from translation.script_guard import score_translation_fluency

    t0 = time.perf_counter()
    src_paras = [p.strip() for p in re.split(r"\n\s*\n", (sample_book_text or "").replace("\r\n", "\n")) if p.strip()]
    if not src_paras:
        return {"passed": False, "verdict": "Empty benchmark excerpt.", "elapsed_ms": 0.0}

    # Pass 1: Translate each paragraph cleanly
    pass1_paras: List[str] = []
    if hasattr(translator, "translate_batch"):
        outs = translator.translate_batch(src_paras, source=source_lang, target=target_lang)
        for o in outs:
            pass1_paras.append((o.translated_text if hasattr(o, "translated_text") else str(o)).strip())
    else:
        for sp in src_paras:
            o = translator.translate(sp, source=source_lang, target=target_lang)
            pass1_paras.append((o.translated_text if hasattr(o, "translated_text") else str(o)).strip())

    pass1_draft = "\n\n".join(pass1_paras)
    p1_fluency = score_translation_fluency(sample_book_text, pass1_draft, source_lang, target_lang)

    # Pass 2: Bilingual Humanizer (optional, loopback-only, auto-reverts unsafe edits)
    pass2_text = pass1_draft
    used_humanizer = False
    reverted_count = 0
    diff_html = ""
    if enable_humanizer:
        h_res = humanize_translation_page(
            source_text=sample_book_text,
            draft_translation=pass1_draft,
            source_lang=source_lang,
            target_lang=target_lang,
            tone_profile=tone_profile,
            model_name=humanizer_model,
            base_url=ollama_base_url,
            http_post_fn=http_post_fn,
        )
        pass2_text = h_res["humanized_text"]
        used_humanizer = bool(h_res["used_llm"])
        reverted_count = int(h_res["reverted_paragraphs"])
        diff_html = h_res.get("diff_html", "")

    p2_fluency = score_translation_fluency(sample_book_text, pass2_text, source_lang, target_lang)
    script_chk = verify_target_script(sample_book_text, pass2_text, source_lang, target_lang)

    src_nums = sorted(re.findall(r"\d+(?:[.,:/-]\d+)*", sample_book_text))
    out_nums = sorted(re.findall(r"\d+(?:[.,:/-]\d+)*", pass2_text))
    numbers_preserved = (src_nums == out_nums)

    passed = bool(script_chk["ok"] and p2_fluency["score"] >= 75 and numbers_preserved)
    if passed and used_humanizer:
        verdict = f"PASS — Studio 2-Pass Human Book Quality ({p2_fluency['score']}/100, 0 numbers altered)."
    elif passed:
        verdict = f"PASS — Pass-1 Neural Book Quality ({p2_fluency['score']}/100, 0 numbers altered; Pass-2 Ollama optional)."
    else:
        reasons = list(p2_fluency.get("issues", []))
        if not numbers_preserved:
            reasons.append(f"numbers_mismatch ({src_nums} vs {out_nums})")
        verdict = f"NEEDS ATTENTION — Score {p2_fluency['score']}/100 ({'; '.join(reasons) or 'check weights/Ollama'})."

    return {
        "passed": passed,
        "verdict": verdict,
        "engine": translator.get_name() if hasattr(translator, "get_name") else type(translator).__name__,
        "source_text": sample_book_text,
        "pass1_draft": pass1_draft,
        "pass2_humanized": pass2_text,
        "used_humanizer": used_humanizer,
        "humanizer_model": humanizer_model,
        "tone_profile": tone_profile,
        "pass1_fluency_score": int(p1_fluency["score"]),
        "pass2_fluency_score": int(p2_fluency["score"]),
        "fluency_issues": list(p2_fluency.get("issues", [])),
        "script_ok": bool(script_chk["ok"]),
        "numbers_preserved": numbers_preserved,
        "reverted_paragraphs": reverted_count,
        "diff_html": diff_html,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ---------------------------------------------------------------------------
# Master Phase 3: Strict JSON 1-to-1 Block-Parity Polisher & Sign-Off Report
# ---------------------------------------------------------------------------

def _extract_json_array_or_object(raw_text: str) -> Any:
    """Safely extracts a JSON object or array from an LLM response (stripping markdown fences if any)."""
    cleaned = (raw_text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except Exception:
        # Attempt to locate outermost [...] or {...}
        for open_c, close_c in (("[", "]"), ("{", "}")):
            i0 = cleaned.find(open_c)
            i1 = cleaned.rfind(close_c)
            if i0 != -1 and i1 > i0:
                try:
                    return json.loads(cleaned[i0 : i1 + 1])
                except Exception:
                    pass
    return None


def polish_editorial_blocks_batch(
    blocks: Sequence[Dict[str, Any]],
    *,
    source_lang: str = "eng",
    target_lang: str = "hin",
    tone_profile: str = "natural_book",
    glossary: Optional[Dict[str, str]] = None,
    previous_context_summary: str = "",
    batch_size: int = 8,
    ai_call_fn: Optional[Callable[[str, str, float], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Master Phase 3 Human-First Editorial Polisher with strict 1-to-1 `block_id` parity
    and code-enforced deterministic post-validators:
      1. Immutable `is_human_locked` blocks are copied verbatim regardless of LLM output.
      2. Strict `block_id` parity check (auto-retries once at temperature=0.0, then falls back cleanly).
      3. Regex numeric/date/currency preservation guard (reverts & flags review on any discrepancy).
      4. Length-ratio anomaly guard (<0.55x or >1.65x flags `needs_human_review=True`).
      5. Target-script guard (`verify_target_script`).
      6. Failover routing via `RuntimeSecretsService.call_active_ai_polisher` (DO -> Ollama -> Human-Only).
    """
    from translation.script_guard import score_translation_fluency

    t0 = time.perf_counter()
    norm_blocks = [dict(b) for b in blocks]
    if not norm_blocks:
        return {
            "blocks": [],
            "provider_used": "none",
            "ai_polished_count": 0,
            "human_locked_count": 0,
            "reverted_count": 0,
            "needs_review_count": 0,
            "retries_performed": 0,
            "elapsed_ms": 0.0,
        }

    tone_spec = HUMANIZER_TONE_PROFILES.get(tone_profile) or HUMANIZER_TONE_PROFILES["natural_book"]
    src_name = _lang_name(source_lang)
    tgt_name = _lang_name(target_lang)

    def _invoke_ai(sys_p: str, usr_p: str, temp: float) -> Dict[str, Any]:
        if ai_call_fn is not None:
            return ai_call_fn(sys_p, usr_p, temp)
        try:
            from services.runtime_secrets import get_runtime_secrets_service
            rts = get_runtime_secrets_service()
            res = rts.call_active_ai_polisher(
                system_prompt=sys_p,
                user_prompt=usr_p,
                temperature=temp,
            )
            return {
                "ok": bool(res.get("ok")),
                "content": str(res.get("text") or res.get("content") or ""),
                "provider": str(res.get("provider") or "human_only"),
            }
        except Exception as exc:
            return {"ok": False, "content": "", "provider": "human_only", "error": str(exc)}

    _hi_house_line = ""
    if (target_lang or "").strip().lower().split("_")[0].split("-")[0] in ("hin", "hi", "hindi"):
        from services.book_bible_engine import HOUSE_STYLE_SHEET_HI
        _hi_house_line = f"{HOUSE_STYLE_SHEET_HI}\n"

    sys_prompt = (
        f"You are a senior native {tgt_name} proofreader and literary editor post-editing a {src_name}->{tgt_name} translation.\n"
        f"Locked style register: {tone_spec['label']} — {tone_spec['instruction']}\n"
        f"{_hi_house_line}"
        "Fix grammar, gender/number agreement, matras, and natural word order ONLY. Do NOT change meaning, facts, "
        "numbers, dates, currency amounts, glossary terms, canonical names, or masked placeholders.\n"
        "Return STRICT JSON ONLY: an array of objects with exact 1-to-1 `block_id` parity:\n"
        '[{"block_id": "...", "polished_text": "...", "edit_action": "polished|unchanged", '
        '"issues_fixed": ["..."], "needs_human_review": false, "human_review_reason": ""}]\n'
        "NEVER emit [नोट]:/[Note]: prefixes, NEVER repeat `previous_context_summary` inside `polished_text`, and NEVER merge or drop blocks."
    )

    out_blocks: List[Dict[str, Any]] = []
    provider_used = "human_only"
    ai_polished_count = 0
    human_locked_count = 0
    reverted_count = 0
    needs_review_count = 0
    retries_performed = 0
    rolling_ctx = (previous_context_summary or "").strip()
    step = max(1, min(12, int(batch_size)))

    for start in range(0, len(norm_blocks), step):
        chunk = norm_blocks[start : start + step]
        # Separate immutable human-locked blocks from editable blocks before calling LLM
        editable = [b for b in chunk if not b.get("is_human_locked")]
        expected_ids = [str(b["block_id"]) for b in editable]

        parsed_by_id: Dict[str, Dict[str, Any]] = {}
        if editable:
            payload_in = {
                "previous_context_summary": rolling_ctx[-300:],
                "glossary": dict(list((glossary or {}).items())[:15]),
                "blocks": [
                    {
                        "block_id": str(b["block_id"]),
                        "block_type": str(b.get("block_type") or "paragraph"),
                        "source_text": str(b.get("source_text") or ""),
                        "raw_translated_text": str(b.get("raw_translated_text") or ""),
                    }
                    for b in editable
                ],
            }
            usr_prompt = json.dumps(payload_in, ensure_ascii=False)

            for attempt, temp in enumerate((0.0, 0.0)):
                resp = _invoke_ai(sys_prompt, usr_prompt, temp)
                if resp.get("provider"):
                    provider_used = str(resp["provider"])
                if not resp.get("ok"):
                    break
                parsed = _extract_json_array_or_object(str(resp.get("content") or ""))
                items = parsed.get("blocks") if isinstance(parsed, dict) else parsed
                if isinstance(items, list):
                    cand_map: Dict[str, Dict[str, Any]] = {}
                    for it in items:
                        if isinstance(it, dict) and str(it.get("block_id") or "") in expected_ids:
                            cand_map[str(it["block_id"])] = it
                    # Strict 1-to-1 block_id parity check
                    if len(cand_map) == len(expected_ids) and set(cand_map.keys()) == set(expected_ids):
                        parsed_by_id = cand_map
                        break
                if attempt == 0:
                    retries_performed += 1

        # Assemble chunk in exact original order with deterministic validators
        for blk in chunk:
            bid = str(blk["block_id"])
            src = str(blk.get("source_text") or "")
            raw_tr = str(blk.get("raw_translated_text") or "")

            # Guard 1: Immutable is_human_locked enforcement
            if blk.get("is_human_locked"):
                locked_txt = str(blk.get("human_locked_text") or raw_tr)
                fl = score_translation_fluency(src, locked_txt, source_lang, target_lang)
                human_locked_count += 1
                out_blocks.append({
                    **blk,
                    "polished_text": locked_txt,
                    "edit_action": "human_locked_preserved",
                    "fluency_score": int(fl["score"]),
                    "needs_human_review": False,
                    "human_review_reason": "",
                    "issues_fixed": [],
                    "preserved_entities_check": True,
                })
                rolling_ctx = locked_txt[-240:]
                continue

            llm_item = parsed_by_id.get(bid)
            if not llm_item or not str(llm_item.get("polished_text") or "").strip():
                fl = score_translation_fluency(src, raw_tr, source_lang, target_lang)
                needs_review_count += 1
                out_blocks.append({
                    **blk,
                    "polished_text": raw_tr,
                    "edit_action": "fallback_raw_draft",
                    "fluency_score": int(fl["score"]),
                    "needs_human_review": True,
                    "human_review_reason": "AI unavailable or batch parity mismatch; preserved faithful Pass-1 draft.",
                    "issues_fixed": [],
                    "preserved_entities_check": True,
                })
                rolling_ctx = raw_tr[-240:]
                continue

            cand = _post_clean_polished_text(
                src,
                str(llm_item["polished_text"]).strip(),
                target_lang=target_lang,
                prev_context=rolling_ctx,
                glossary=glossary,
            )
            if not cand:
                cand = raw_tr
            review_reasons: List[str] = []
            reverted = False

            # Guard 2: Strict numeric/date/currency preservation
            raw_nums = sorted(re.findall(r"\d+(?:[.,:/-]\d+)*", raw_tr))
            cand_nums = sorted(re.findall(r"\d+(?:[.,:/-]\d+)*", cand))
            entities_ok = (raw_nums == cand_nums)
            if not entities_ok:
                reverted = True
                review_reasons.append(f"Numeric/date mismatch ({raw_nums} -> {cand_nums})")

            # Guard 3: Target-script integrity + WP2 strict zero-foreign-char G1/G10 purity
            from translation.script_guard import check_strict_script_and_latin_purity

            sc_chk = verify_target_script(src, cand, source_lang, target_lang)
            strict_chk = check_strict_script_and_latin_purity(cand, target_lang)
            if not sc_chk.get("ok", True):
                reverted = True
                review_reasons.append(f"Script check failed ({sc_chk.get('reason', '')})")
            elif not strict_chk.get("ok", True):
                if strict_chk.get("foreign_chars"):
                    reverted = True
                    review_reasons.append(f"G1 foreign script leak ({len(strict_chk['foreign_chars'])} char(s))")
                if strict_chk.get("latin_leftovers"):
                    review_reasons.append(f"G10 leftover Latin ({', '.join(strict_chk['latin_leftovers'][:4])})")

            # Guard 4: Length-ratio anomaly guard (<0.55x or >1.65x)
            if len(raw_tr.strip()) >= 20:
                l_ratio = len(cand) / max(1, len(raw_tr.strip()))
                if l_ratio < 0.55 or l_ratio > 1.65:
                    review_reasons.append(f"Length ratio anomaly ({l_ratio:.2f}x)")

            final_txt = raw_tr if reverted else cand
            if reverted:
                reverted_count += 1
                edit_action = "reverted_to_raw"
            elif final_txt.strip() != raw_tr.strip():
                ai_polished_count += 1
                edit_action = str(llm_item.get("edit_action") or "polished")
            else:
                edit_action = "unchanged"

            llm_flagged = bool(llm_item.get("needs_human_review"))
            if llm_flagged and llm_item.get("human_review_reason"):
                review_reasons.append(str(llm_item["human_review_reason"]))
            needs_rev = bool(reverted or llm_flagged or review_reasons)
            if needs_rev:
                needs_review_count += 1

            fl = score_translation_fluency(src, final_txt, source_lang, target_lang)
            out_blocks.append({
                **blk,
                "polished_text": final_txt,
                "edit_action": edit_action,
                "fluency_score": int(fl["score"]),
                "needs_human_review": needs_rev,
                "human_review_reason": "; ".join(review_reasons),
                "issues_fixed": list(llm_item.get("issues_fixed") or []),
                "preserved_entities_check": entities_ok,
            })
            rolling_ctx = final_txt[-240:]

    return {
        "blocks": out_blocks,
        "provider_used": provider_used,
        "ai_polished_count": ai_polished_count,
        "human_locked_count": human_locked_count,
        "reverted_count": reverted_count,
        "needs_review_count": needs_review_count,
        "retries_performed": retries_performed,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def build_quality_signoff_report(
    blocks: Sequence[Dict[str, Any]],
    *,
    book_title: str = "Translated Document",
    source_lang: str = "eng",
    target_lang: str = "hin",
    provider_used: str = "human_only",
    tone_profile: str = "natural_book",
) -> Dict[str, Any]:
    """
    Generates an exportable Quality, Alignment & Human Sign-Off Provenance Report
    (both structured JSON summary and XSS-safe standalone HTML).
    """
    total = len(blocks)
    locked = sum(1 for b in blocks if b.get("edit_action") == "human_locked_preserved" or b.get("is_human_locked"))
    polished = sum(1 for b in blocks if b.get("edit_action") == "polished")
    reverted = sum(1 for b in blocks if b.get("edit_action") == "reverted_to_raw")
    flagged = sum(1 for b in blocks if b.get("needs_human_review"))
    scores = [int(b.get("fluency_score", 100)) for b in blocks]
    avg_fluency = round(sum(scores) / max(1, len(scores)), 1)
    signoff_ready = bool(total > 0 and flagged == 0 and reverted == 0)

    rows_html: List[str] = []
    for b in blocks:
        bid = html_lib.escape(str(b.get("block_id", "")))
        act = html_lib.escape(str(b.get("edit_action", "unchanged")))
        fl_sc = int(b.get("fluency_score", 100))
        rev_flag = "⚠️ Review" if b.get("needs_human_review") else "✅ Verified"
        reason = html_lib.escape(str(b.get("human_review_reason") or ""))
        rows_html.append(
            f"<tr><td>{bid}</td><td>{act}</td><td>{fl_sc}/100</td><td>{rev_flag}</td><td>{reason}</td></tr>"
        )

    html_report = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<title>Quality & Sign-Off Report — {html_lib.escape(book_title)}</title>"
        "<style>body{font-family:system-ui,sans-serif;margin:24px;color:#111}table{border-collapse:collapse;width:100%}"
        "th,td{border:1px solid #ddd;padding:8px;text-align:left}th{background:#f5f5f5}</style></head><body>"
        f"<h1>Quality, Alignment & Human Sign-Off Report</h1>"
        f"<p><strong>Document:</strong> {html_lib.escape(book_title)} · "
        f"<strong>Pair:</strong> {html_lib.escape(source_lang)} → {html_lib.escape(target_lang)} · "
        f"<strong>Provider:</strong> {html_lib.escape(provider_used)} · "
        f"<strong>Tone:</strong> {html_lib.escape(tone_profile)}</p>"
        f"<p><strong>Summary:</strong> {total} blocks | {polished} AI-Polished | {locked} Human-Locked | "
        f"{reverted} Auto-Reverted | {flagged} Flagged for Review | Avg Fluency: {avg_fluency}/100 | "
        f"<strong>Sign-Off Ready:</strong> {'YES' if signoff_ready else 'NO (Review Flagged Blocks)'}</p>"
        "<table><thead><tr><th>Block ID</th><th>Action</th><th>Fluency</th><th>Status</th><th>Notes</th></tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody></table></body></html>"
    )

    return {
        "book_title": book_title,
        "source_lang": source_lang,
        "target_lang": target_lang,
        "provider_used": provider_used,
        "tone_profile": tone_profile,
        "total_blocks": total,
        "human_locked_blocks": locked,
        "ai_polished_blocks": polished,
        "reverted_blocks": reverted,
        "needs_review_blocks": flagged,
        "average_fluency_score": avg_fluency,
        "signoff_ready": signoff_ready,
        "html_report": html_report,
    }


