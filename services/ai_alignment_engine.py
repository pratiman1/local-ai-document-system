"""
services/ai_alignment_engine.py
-------------------------------
Dedicated Structural Input-vs-Output AI Alignment Engine & Interactive Grammar Benchmark
for KLINGUA AI Live Conversion Workflow and Page Editing Studio.

Capabilities:
  1. `extract_input_layout_blueprint`: Measures the Input Page's exact structural layout
     (paragraphs, heading lines, bullet/numbered lists, dominant alignment & RTL/LTR direction).
  2. `score_alignment_parity`: Computes a 0–100% Alignment Parity Score comparing the Output
     Page directly against the Input Page blueprint and lists concrete structural mismatches.
  3. `ai_align_page_to_input`: Uses an explicit AI Alignment Model (DigitalOcean Serverless
     Inference / Local Ollama `qwen2.5:3b-instruct` / deterministic structural mirror fallback)
     to restructure the Output Page so paragraphs, headings, lists, and alignment match the
     Input Page 1-to-1 WITHOUT altering facts, dates, or numbers (`EnhanceSafetyChecker`).
  4. `run_grammar_check_and_benchmark`: Re-runs Grammar Check with a user-selected suggested
     model and produces a Before → After Grammar Benchmark Scorecard + Word-Level Diff HTML.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from services.book_quality_benchmark import analyze_page_word_readability
from services.enhance_safety_checker import EnhanceSafetyChecker
from services.local_ai_formatter import (
    _call_local_chat_completion_with_reason,
    _resolve_language_name,
    build_word_diff_html,
    fix_indic_punctuation_and_spacing,
    join_broken_lines,
)
from services.ollama_manager import get_ollama_status, normalize_ollama_host
from services.runtime_secrets import get_runtime_secrets_service

_RTL_LANGS = frozenset({"urd", "ara", "snd", "kas"})
_BULLET_RE = re.compile(r"^\s*(?:[-•*▪●]|\d+[.)]|[a-zA-Z][.)]|\(\d+\))\s+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?।॥])\s+")


def _split_paragraphs(text: str) -> List[str]:
    return [p.strip() for p in re.split(r"\n\s*\n+", (text or "").strip()) if p.strip()]


def _is_heading_line(para: str) -> bool:
    lines = [ln.strip() for ln in (para or "").splitlines() if ln.strip()]
    if len(lines) != 1:
        return False
    ln = lines[0]
    if len(ln) > 85 or ln.endswith((".", "।", "?", "!")):
        return False
    words = ln.split()
    return 1 <= len(words) <= 12


def _count_list_lines(text: str) -> int:
    return sum(1 for ln in (text or "").splitlines() if _BULLET_RE.match(ln))


def extract_input_layout_blueprint(
    original_text: str,
    *,
    target_lang: str = "hin",
) -> Dict[str, Any]:
    """Extracts the structural layout blueprint of an Input Page for 1-to-1 output mirroring."""
    src = (original_text or "").strip()
    paras = _split_paragraphs(src)
    heading_indices = [i + 1 for i, p in enumerate(paras) if _is_heading_line(p)]
    bullet_lines = _count_list_lines(src)
    line_count = len([ln for ln in src.splitlines() if ln.strip()])
    lang = (target_lang or "hin").strip().lower()
    is_rtl = lang in _RTL_LANGS

    if is_rtl:
        rec_align = "right"
    elif bullet_lines >= 3 or (len(paras) <= 1 and line_count <= 4):
        rec_align = "left"
    else:
        rec_align = "justify"

    return {
        "paragraph_count": len(paras),
        "heading_count": len(heading_indices),
        "heading_indices": heading_indices,
        "bullet_lines": bullet_lines,
        "non_empty_lines": line_count,
        "recommended_alignment": rec_align,
        "direction": "rtl" if is_rtl else "ltr",
        "paragraph_lengths": [len(p.split()) for p in paras[:20]],
    }


def score_alignment_parity(
    original_text: str,
    translated_text: str,
    *,
    target_lang: str = "hin",
    current_alignment: str = "justify",
) -> Dict[str, Any]:
    """
    Compares the Output Page's structure and alignment against the Input Page's layout blueprint.
    Returns a 0–100% `parity_score` and explicit list of structural mismatches.
    """
    bp = extract_input_layout_blueprint(original_text, target_lang=target_lang)
    tgt = (translated_text or "").strip()
    out_paras = _split_paragraphs(tgt)
    out_headings = sum(1 for p in out_paras if _is_heading_line(p))
    out_bullets = _count_list_lines(tgt)

    mismatches: List[str] = []
    score = 100

    # 1. Paragraph count parity (up to -40 pts)
    in_p = bp["paragraph_count"]
    out_p = len(out_paras)
    if in_p > 0:
        if out_p == 0:
            score -= 60
            mismatches.append("Output page is empty.")
        else:
            diff_p = abs(in_p - out_p)
            if diff_p > 0:
                pen = min(40, int(round((diff_p / float(max(1, in_p))) * 45.0)))
                score -= pen
                mismatches.append(f"Paragraph count differs: Input has {in_p} paragraph(s), Output has {out_p}.")

    # 2. Heading structure parity (up to -15 pts)
    if bp["heading_count"] > 0 and out_headings == 0:
        score -= 15
        mismatches.append(f"Input has {bp['heading_count']} standalone heading(s), Output merged them into body text.")

    # 3. Bullet / numbered list parity (up to -20 pts)
    if bp["bullet_lines"] > 0 and out_bullets < bp["bullet_lines"]:
        pen = min(20, (bp["bullet_lines"] - out_bullets) * 6)
        score -= pen
        mismatches.append(f"List structure drift: Input has {bp['bullet_lines']} bullet/numbered line(s), Output has {out_bullets}.")

    # 4. Text alignment & RTL/LTR direction match (up to -15 pts)
    rec_align = bp["recommended_alignment"]
    cur_a = (current_alignment or "").strip().lower()
    if bp["direction"] == "rtl" and cur_a != "right":
        score -= 15
        mismatches.append(f"RTL language (`{target_lang}`) should be Right-aligned (currently `{cur_a or 'unset'}`).")
    elif bp["direction"] == "ltr" and rec_align == "justify" and cur_a == "left" and in_p >= 2:
        score -= 8
        mismatches.append("Book prose is currently Left-aligned; Input layout recommends Justified alignment.")

    score = max(0, min(100, score))
    return {
        "parity_score": score,
        "input_blueprint": bp,
        "output_paragraphs": out_p,
        "output_headings": out_headings,
        "output_bullets": out_bullets,
        "recommended_alignment": rec_align,
        "direction": bp["direction"],
        "mismatches": mismatches,
        "is_aligned": score >= 88 and len(mismatches) == 0,
    }


def _deterministic_mirror_paragraphs(original_text: str, translated_text: str) -> str:
    """
    Deterministic fallback structural aligner: redistributes sentences in `translated_text`
    proportionally to match the Input Page's exact paragraph count & list breaks.
    """
    in_paras = _split_paragraphs(original_text)
    tgt = (translated_text or "").strip()
    if len(in_paras) <= 1 or not tgt:
        return tgt
    out_paras = _split_paragraphs(tgt)
    if len(out_paras) == len(in_paras):
        return "\n\n".join(out_paras)

    # Split translated text into sentences and distribute proportionally to input paragraph weights
    flat = " ".join(out_paras)
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(flat) if s.strip()]
    if len(sents) < len(in_paras):
        return tgt

    weights = [max(1, len(p.split())) for p in in_paras]
    tot_w = float(sum(weights))
    rebuilt: List[str] = []
    cursor = 0
    for idx, w in enumerate(weights):
        remaining_paras = len(weights) - idx - 1
        if remaining_paras == 0:
            chunk = sents[cursor:]
        else:
            share = max(1, int(round((w / tot_w) * len(sents))))
            max_take = max(1, len(sents) - cursor - remaining_paras)
            take = min(share, max_take)
            chunk = sents[cursor : cursor + take]
            cursor += take
        if chunk:
            rebuilt.append(" ".join(chunk))
    return "\n\n".join(rebuilt) if rebuilt else tgt


def ai_align_page_to_input(
    original_text: str,
    translated_text: str,
    *,
    target_lang: str = "hin",
    current_alignment: str = "left",
    model_name: str = "qwen2.5:3b-instruct",
    transport_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
) -> Dict[str, Any]:
    """
    Uses an explicit AI Alignment Model (DigitalOcean AI / Local Ollama + deterministic mirror fallback)
    to restructure `translated_text` so its paragraphs, headings, lists, and alignment match
    `original_text` 1-to-1 while strictly preserving every fact and number.
    """
    t0 = time.monotonic()
    before_score = score_alignment_parity(
        original_text, translated_text, target_lang=target_lang, current_alignment=current_alignment
    )
    bp = before_score["input_blueprint"]
    rec_align = bp["recommended_alignment"]
    lang_name = _resolve_language_name(target_lang)

    sys_prompt = (
        f"You are a precision {lang_name} Book Typesetter & Structural Alignment Specialist. "
        "Your ONLY job is to align the TRANSLATED PAGE so its exact paragraph count, standalone headings, "
        "bullet/numbered lists, and blank-line structure mirror the INPUT PAGE 1-to-1. "
        "STRICT RULES: (1) Do NOT drop, invent, or alter any facts, dates, or numbers. "
        f"(2) Output MUST have exactly {bp['paragraph_count']} paragraph(s) separated by blank lines "
        f"and preserve {bp['heading_count']} heading(s) and {bp['bullet_lines']} list line(s). "
        "(3) Return ONLY the restructured translated page text with no commentary."
    )
    user_prompt = (
        f"[INPUT PAGE STRUCTURE: {bp['paragraph_count']} paragraphs, {bp['heading_count']} headings, "
        f"{bp['bullet_lines']} list lines, alignment={rec_align}]\n\n"
        f"[INPUT PAGE]:\n{(original_text or '').strip()[:3000]}\n\n"
        f"[TRANSLATED PAGE TO ALIGN]:\n{(translated_text or '').strip()[:3500]}"
    )

    cand, fail_reason = _call_local_chat_completion_with_reason(
        system_prompt=sys_prompt,
        user_prompt=user_prompt,
        model_name=model_name,
        transport_fn=transport_fn,
    )

    aligned_text = (translated_text or "").strip()
    engine_used = "deterministic_mirror"
    used_ai = False

    if cand:
        safety = EnhanceSafetyChecker.check_safety(
            source_text=original_text or translated_text,
            current_text=translated_text,
            enhanced_text=cand,
            target_lang=target_lang,
        )
        num_bad = any("Number mismatch" in f for f in safety.get("flags", []))
        if not num_bad and len(cand.strip()) >= max(10, int(len(aligned_text) * 0.60)):
            aligned_text = cand.strip()
            engine_used = f"ai_alignment:{model_name}"
            used_ai = True

    if not used_ai:
        aligned_text = _deterministic_mirror_paragraphs(original_text, aligned_text)

    after_score = score_alignment_parity(
        original_text, aligned_text, target_lang=target_lang, current_alignment=rec_align
    )
    elapsed = round(time.monotonic() - t0, 2)

    return {
        "aligned_text": aligned_text,
        "recommended_alignment": rec_align,
        "direction": bp["direction"],
        "before_parity_score": before_score["parity_score"],
        "after_parity_score": after_score["parity_score"],
        "before_mismatches": before_score["mismatches"],
        "after_mismatches": after_score["mismatches"],
        "used_ai": used_ai,
        "engine_used": engine_used,
        "fallback_reason": "" if used_ai else (fail_reason or "Used deterministic structural mirror."),
        "elapsed_seconds": elapsed,
        "diff_html": build_word_diff_html(translated_text or "", aligned_text),
    }


def run_grammar_check_and_benchmark(
    original_text: str,
    translated_text: str,
    *,
    target_lang: str = "hin",
    model_name: str = "qwen2.5:3b-instruct",
    page_number: int = 1,
    transport_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
) -> Dict[str, Any]:
    """
    Re-runs Grammar Check on a page with the user's selected model and benchmarks
    Before vs. After Grammar & Readability quality with inline word-level diff.
    """
    t0 = time.monotonic()
    before_txt = (translated_text or "").strip()
    before_audit = analyze_page_word_readability(
        original_text, before_txt, target_lang=target_lang, page_number=page_number
    )
    lang_name = _resolve_language_name(target_lang)

    sys_prompt = (
        f"You are a strict {lang_name} Grammar & Proofreading Editor. "
        "Fix all grammar, gender/number/postposition agreement, spelling, matra, and punctuation errors "
        "so the prose reads like authentic human writing. "
        "Strictly preserve every number, date, proper noun, and paragraph break. "
        "Return ONLY the corrected text with no commentary."
    )
    cand, fail_reason = _call_local_chat_completion_with_reason(
        system_prompt=sys_prompt,
        user_prompt=before_txt,
        model_name=model_name,
        transport_fn=transport_fn,
    )

    after_txt = before_txt
    used_ai = False
    engine_used = "offline_indic_rules"

    if cand:
        safety = EnhanceSafetyChecker.check_safety(
            source_text=original_text or before_txt,
            current_text=before_txt,
            enhanced_text=cand,
            target_lang=target_lang,
        )
        num_bad = any("Number mismatch" in f for f in safety.get("flags", []))
        if not num_bad and cand.strip():
            after_txt = cand.strip()
            used_ai = True
            engine_used = f"ai_grammar:{model_name}"

    if not used_ai:
        after_txt = fix_indic_punctuation_and_spacing(join_broken_lines(before_txt), target_lang=target_lang)

    after_audit = analyze_page_word_readability(
        original_text, after_txt, target_lang=target_lang, page_number=page_number
    )
    changed = after_txt != before_txt
    elapsed = round(time.monotonic() - t0, 2)

    return {
        "page_number": page_number,
        "before_text": before_txt,
        "after_text": after_txt,
        "changed": changed,
        "before_score": int(before_audit["readability_score"]),
        "after_score": int(after_audit["readability_score"]),
        "before_overall": int(before_audit["page_score"]),
        "after_overall": int(after_audit["page_score"]),
        "delta": int(after_audit["readability_score"]) - int(before_audit["readability_score"]),
        "before_issues": before_audit["issues"] + before_audit["critical_issues"],
        "after_issues": after_audit["issues"] + after_audit["critical_issues"],
        "missing_numbers_after": after_audit["missing_numbers"],
        "used_ai": used_ai,
        "engine_used": engine_used,
        "fallback_reason": "" if used_ai else (fail_reason or "Applied deterministic offline Indic grammar rules."),
        "elapsed_seconds": elapsed,
        "diff_html": build_word_diff_html(before_txt, after_txt),
    }


def get_suggested_grammar_and_alignment_models(*, probe_ollama: bool = True) -> List[Tuple[str, str]]:
    """
    Returns prioritized `(model_id, display_label)` options for Grammar Re-Run and AI Alignment:
      1. DigitalOcean Serverless Inference models (if configured)
      2. Installed Local Ollama models (`qwen2.5:3b-instruct`, `qwen2.5:1.5b-instruct`, etc.)
      3. Deterministic Offline Rules fallback
    """
    options: List[Tuple[str, str]] = []
    seen = set()

    rts = get_runtime_secrets_service()
    do_cfg = rts.get_do_inference_config()
    if do_cfg.get("configured"):
        for m in rts.get_available_do_models() or [do_cfg.get("polish_model") or "llama3.3-70b-instruct"]:
            if m and m not in seen:
                seen.add(m)
                options.append((m, f"☁️ DigitalOcean AI — {m} (Best Quality)"))

    if probe_ollama:
        ol_host, ol_src = rts.resolve("ollama_host_url", require_enabled=True)
        if ol_src != "disabled":
            st = get_ollama_status(normalize_ollama_host(ol_host or "http://127.0.0.1:11434"), timeout=0.6)
            for m in (st.get("models") or []):
                if m and m not in seen:
                    seen.add(m)
                    tag = " (Recommended Offline)" if "3b" in m else " (Fast Offline)"
                    options.append((m, f"🖥️ Local Ollama — {m}{tag}"))

    if not options:
        options.append(("qwen2.5:3b-instruct", "🖥️ Local Ollama — qwen2.5:3b-instruct (Offline Rules Fallback)"))
    return options
