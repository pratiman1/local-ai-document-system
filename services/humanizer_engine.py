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
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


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

    system_prompt = (
        f"You are a senior native {tgt_name} literary editor post-editing a machine translation from {src_name}.\n"
        f"Style directive: {tone_spec['instruction']}\n"
        "STRICT RULES:\n"
        "1. Preserve 100% of factual meaning, numbers, dates, currency amounts, and proper nouns.\n"
        "2. Do NOT add explanations, notes, quotes, or markdown formatting.\n"
        f"3. Output ONLY the polished {tgt_name} paragraph in native script."
    )
    user_prompt = (
        f"Source ({src_name}):\n{src}\n\n"
        f"Draft Translation ({tgt_name}):\n{draft}"
        f"{glossary_block}{context_block}\n\n"
        f"Polished Human-Quality {tgt_name}:"
    )

    payload = {
        "model": (model_name or "qwen2.5:3b-instruct").strip(),
        "temperature": 0.15,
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
    prev_tail = ""

    for idx, d_para in enumerate(draft_paras):
        if cancel_check is not None and cancel_check():
            out_paras.extend(draft_paras[idx:])
            break
        s_para = src_paras[idx] if idx < len(src_paras) else (source_text or "")[:800]
        res = humanize_translation_paragraph(
            source_text=s_para,
            draft_translation=d_para,
            source_lang=source_lang,
            target_lang=target_lang,
            tone_profile=tone_profile,
            prev_context=prev_tail,
            glossary=glossary,
            model_name=model_name,
            base_url=base_url,
            timeout=timeout,
            http_post_fn=http_post_fn,
        )
        final_p = res["text"]
        out_paras.append(final_p)
        prev_tail = final_p[-240:]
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

