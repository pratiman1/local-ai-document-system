"""
services/book_quality_benchmark.py
----------------------------------
Deliverable-Aware Input-vs-Output Book Translation Benchmark & Human-Readability Audit Engine.

Evaluates a translated book across 6 publication-grade pillars BEFORE the Final Output Viewer
unlocks, combining deterministic word-by-word analysis with an optional AI Model Critic
(Local Ollama / Cloud Serverless Inference):

  1. Translation Completeness   — page coverage, paragraph parity, word-level untranslated leakage,
                                  omission/truncation ratio vs Input.
  2. Factual & Numeric Integrity — verifies every number/year/percentage from Input exists in Output.
  3. Word-by-Word Readability    — scans every word for broken Unicode, OCR garbage, consecutive
                                  duplicate words, orphan punctuation, and awkward run-on sentences.
  4. Human Naturalness & Rhythm  — burstiness (sentence length CV) + MT calque / AI-cliché detector.
  5. Structural & Alignment Parity — paragraph count & alignment consistency against Input.
  6. AI Model Critic (Optional)  — sends worst/representative Input-vs-Output pages to the active
                                  LLM to judge human-likeness, meaning fidelity, and exact word issues.

Also provides `auto_fix_flagged_benchmark_pages(...)` for closed-loop self-healing of only the
pages that scored below benchmark, then re-runs the benchmark automatically.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from services.book_quality_state import OPEN_BOOK_SCORE_LIMIT, open_page_numbers
from services.local_ai_formatter import (
    _call_local_chat_completion_with_reason,
    _resolve_language_name,
    auto_format_and_align_entire_book,
    correct_translation_entire_book,
    fix_grammar_entire_book,
    humanize_literary_entire_book,
)
from services.originality_audit import compute_burstiness, detect_mt_patterns
from services.number_fidelity import compare_numbers
from services.publishing_pipeline import score_human_readability

BENCHMARK_PASS_SCORE = 85
BENCHMARK_NATURALNESS_MIN = 75
BENCHMARK_READABILITY_MIN = 80

_NON_LATIN_LANGS = frozenset({
    "hin", "mar", "nep", "san", "ben", "asm", "tam", "tel", "mal",
    "kan", "guj", "pan", "ori", "urd", "ara", "kas", "kok", "mai",
    "mni", "sat", "snd", "doi", "brx",
})

_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
_LATIN_WORD_RE = re.compile(r"\b[A-Za-z]{3,}\b")
_DUP_WORD_RE = re.compile(r"\b([^\s.,!?।॥;:\"'()\[\]{}]{2,})\s+\1\b", re.IGNORECASE)
_GARBAGE_RE = re.compile(r"[¦§¤¶¬~^]{2,}|(?:\|\s*){2,}|[\uFFFD]")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?।॥])\s+|\n+")
_WORD_RE = re.compile(r"[^\s.,!?।॥;:\"'()\[\]{}]+")

# Common acronyms / tech tokens allowed in non-Latin translations
_ALLOWED_LATIN_TOKENS = frozenset({
    "pdf", "docx", "html", "http", "https", "www", "isbn", "issn", "url",
    "api", "cpu", "gpu", "ram", "usb", "phd", "mbbs", "ias", "ips", "fir",
    "gst", "tds", "rbi", "sebi", "niti", "isro", "nasa", "unesco", "unicef",
    "who", "wto", "imf", "gdp", "emi", "otp", "pan", "upi", "pin", "dna",
    "rna", "hiv", "covid", "usa", "uk", "uae", "eu", "un", "ai", "ml",
})


def _extract_paragraphs(text: str) -> List[str]:
    return [p.strip() for p in re.split(r"\n\s*\n+", (text or "").strip()) if p.strip()]


def _extract_words(text: str) -> List[str]:
    return [w for w in _WORD_RE.findall(text or "") if w.strip()]


def _extract_numbers(text: str) -> List[str]:
    return _NUM_RE.findall(text or "")


def _grade_from_score(score: int) -> Tuple[str, str]:
    if score >= 92:
        return "A+", "Human-Grade Publication Ready"
    if score >= 85:
        return "A", "Publication Ready"
    if score >= 75:
        return "B", "Good — Minor Polish Recommended"
    if score >= 60:
        return "C", "Needs Targeted Polish"
    return "D", "Requires Rework Before Delivery"


def analyze_page_word_readability(
    source_text: str,
    translated_text: str,
    *,
    target_lang: str = "hin",
    page_number: int = 1,
) -> Dict[str, Any]:
    """
    Deep per-page Input-vs-Output word readability, completeness, and integrity audit.
    """
    src = (source_text or "").strip()
    tgt = (translated_text or "").strip()
    lang = (target_lang or "hin").strip().lower()

    src_words = _extract_words(src)
    tgt_words = _extract_words(tgt)
    src_paras = _extract_paragraphs(src)
    tgt_paras = _extract_paragraphs(tgt)

    issues: List[str] = []
    critical_issues: List[str] = []

    # 1. Empty / untranslated check
    if src and not tgt:
        return {
            "page_number": page_number,
            "src_words": len(src_words),
            "tgt_words": 0,
            "src_paras": len(src_paras),
            "tgt_paras": 0,
            "completeness_score": 0,
            "factual_score": 0,
            "readability_score": 0,
            "structural_score": 0,
            "page_score": 0,
            "leaked_words": [],
            "duplicate_words": [],
            "missing_numbers": _extract_numbers(src)[:10],
            "issues": ["Translated text is completely empty."],
            "critical_issues": ["Empty translation on non-empty source page."],
            "needs_fix": True,
        }

    # 2. Completeness & Length Parity
    completeness = 100
    if src_words:
        ratio = len(tgt_words) / float(max(1, len(src_words)))
        if ratio < 0.35:
            completeness -= 55
            critical_issues.append(f"Severe omission suspected (output/input word ratio {ratio:.2f}).")
        elif ratio < 0.55:
            completeness -= 25
            issues.append(f"Short translation ratio ({ratio:.2f}) — verify no sentences were skipped.")
        elif ratio > 2.4:
            completeness -= 20
            issues.append(f"Unusually verbose output ratio ({ratio:.2f}) — check for repetition.")

    # Untranslated Latin word leakage for non-Latin target scripts
    leaked_words: List[str] = []
    if lang in _NON_LATIN_LANGS and tgt:
        raw_latin = _LATIN_WORD_RE.findall(tgt)
        for tok in raw_latin:
            low = tok.lower()
            if low in _ALLOWED_LATIN_TOKENS:
                continue
            # Ignore likely single capitalized proper nouns when rare; flag lowercase common English leaks
            if tok[0].islower() or low in {"the", "and", "that", "this", "with", "from", "have", "were", "their", "which"}:
                leaked_words.append(tok)
        if leaked_words:
            leak_ratio = len(leaked_words) / float(max(1, len(tgt_words)))
            pen = min(45, len(leaked_words) * 4 + int(leak_ratio * 100))
            completeness -= pen
            issues.append(f"Untranslated source words leaked: {', '.join(leaked_words[:6])}")

    completeness = max(0, min(100, completeness))

    # 3. Factual & Numeric Integrity
    missing_nums = compare_numbers(src, tgt, target_lang=lang).missing
    factual = 100
    if missing_nums:
        factual = max(20, 100 - len(missing_nums) * 18)
        critical_issues.append(f"Missing/altered number(s): {', '.join(missing_nums[:6])}")

    # 4. Word-by-Word Human Readability
    base_hr = score_human_readability(src, tgt, target_lang=lang)
    readability = int(base_hr.get("score", 85))

    dup_matches = [m.group(1) for m in _DUP_WORD_RE.finditer(tgt)]
    if dup_matches:
        readability -= min(20, len(dup_matches) * 6)
        issues.append(f"Repeated consecutive word(s): {', '.join(dup_matches[:4])}")

    if _GARBAGE_RE.search(tgt):
        readability -= 20
        issues.append("Contains stray OCR/encoding artifacts.")

    # Check overly long unpunctuated run-on sentences (> 55 words)
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(tgt) if s.strip()]
    long_sents = [len(_extract_words(s)) for s in sents if len(_extract_words(s)) > 55]
    if long_sents:
        readability -= min(15, len(long_sents) * 5)
        issues.append(f"{len(long_sents)} run-on sentence(s) (>55 words) reduce human readability.")

    for flag in base_hr.get("flags", []):
        if flag not in issues:
            issues.append(flag)

    readability = max(0, min(100, readability))

    # 5. Structural & Paragraph Parity
    structural = 100
    if len(src_paras) >= 2 and len(tgt_paras) > 0:
        p_diff = abs(len(src_paras) - len(tgt_paras))
        if p_diff > max(2, int(len(src_paras) * 0.45)):
            structural -= min(30, p_diff * 5)
            issues.append(f"Paragraph count drift (Input: {len(src_paras)} vs Output: {len(tgt_paras)}).")
    structural = max(0, min(100, structural))

    page_score = int(round(
        completeness * 0.30
        + factual * 0.20
        + readability * 0.35
        + structural * 0.15
    ))

    return {
        "page_number": page_number,
        "src_words": len(src_words),
        "tgt_words": len(tgt_words),
        "src_paras": len(src_paras),
        "tgt_paras": len(tgt_paras),
        "completeness_score": completeness,
        "factual_score": factual,
        "readability_score": readability,
        "structural_score": structural,
        "page_score": page_score,
        "leaked_words": leaked_words[:10],
        "duplicate_words": dup_matches[:6],
        "missing_numbers": missing_nums[:10],
        "issues": issues,
        "critical_issues": critical_issues,
        "needs_fix": bool(critical_issues) or page_score < BENCHMARK_PASS_SCORE,
    }


def _run_ai_model_critic(
    pages: Sequence[Dict[str, Any]],
    page_reports: Sequence[Dict[str, Any]],
    *,
    target_lang: str,
    model_name: str,
    max_sample_pages: int = 3,
    transport_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
) -> Dict[str, Any]:
    """
    Runs a fast AI Model Critic over up to `max_sample_pages` representative/lowest-scoring pages
    to evaluate Input-vs-Output human-likeness, meaning fidelity, and natural word flow.
    """
    if not pages:
        return {
            "used_ai": False,
            "model": model_name,
            "model_overall_score": None,
            "human_likeness_score": None,
            "meaning_fidelity_score": None,
            "verdict": "Not Evaluated",
            "editor_summary": "No pages to evaluate.",
            "flagged_notes": [],
            "fallback_reason": "No pages available.",
        }

    # Pick up to max_sample_pages from REAL non-empty prose pages only —
    # never send blank/cover/image-only pages (which cause false 0/100 critic verdicts).
    by_pg = {int(p.get("page_number", idx + 1)): p for idx, p in enumerate(pages)}
    sorted_reps = sorted(page_reports, key=lambda r: int(r.get("page_score", 100)))

    tier1_nums: List[int] = []
    tier2_nums: List[int] = []
    for rep in sorted_reps:
        pn = int(rep["page_number"])
        pg = by_pg.get(pn)
        if pg is None:
            continue
        src_wc = len(str(pg.get("original_text") or "").split())
        tgt_wc = len(str(pg.get("translated_text") or "").split())
        if src_wc >= 40 and tgt_wc >= 30:
            if pn not in tier1_nums:
                tier1_nums.append(pn)
        elif src_wc >= 5 and tgt_wc >= 5:
            if pn not in tier2_nums:
                tier2_nums.append(pn)

    chosen_nums: List[int] = []
    for pn in tier1_nums + tier2_nums:
        if pn not in chosen_nums:
            chosen_nums.append(pn)
        if len(chosen_nums) >= max_sample_pages:
            break

    # Resolve actual effective model name for display/calls (DO Serverless Inference primary)
    effective_model = (model_name or "").strip()
    if transport_fn is None and (not effective_model or ":" in effective_model):
        try:
            from services.runtime_secrets import get_runtime_secrets_service
            ai_sum = get_runtime_secrets_service().get_active_ai_subsystem_summary()
            if ai_sum.get("do_inference_configured"):
                effective_model = str(ai_sum.get("do_polish_model") or "llama3.3-70b-instruct")
        except Exception as _ai_sum_exc:
            from services.runtime_incident_store import record_runtime_incident
            record_runtime_incident("services.book_quality_benchmark", "resolve_critic_model", _ai_sum_exc, severity="debug")
    if not effective_model:
        effective_model = model_name or "llama3.3-70b-instruct"

    if not chosen_nums:
        return {
            "used_ai": False,
            "model": effective_model,
            "sampled_pages": [],
            "model_overall_score": None,
            "human_likeness_score": None,
            "meaning_fidelity_score": None,
            "verdict": "System Deep Audit Only",
            "editor_summary": "No non-empty prose pages available for AI critic sampling; deterministic benchmark used.",
            "flagged_notes": [],
            "fallback_reason": "No non-empty prose pages available.",
        }

    samples_block: List[str] = []
    for pn in chosen_nums:
        pg = by_pg[pn]
        src_snip = str(pg.get("original_text") or "").strip()[:700]
        tgt_snip = str(pg.get("translated_text") or "").strip()[:700]
        samples_block.append(
            f"--- PAGE {pn} ---\n[INPUT]:\n{src_snip}\n[OUTPUT]:\n{tgt_snip}"
        )

    lang_name = _resolve_language_name(target_lang)
    sys_prompt = (
        f"You are a Senior {lang_name} Literary Editor & Translation Quality Benchmark Judge. "
        "Compare the INPUT (source) and OUTPUT (translated) excerpts strictly for: "
        "(1) completeness & meaning fidelity, (2) word-by-word human readability, and "
        "(3) natural human-translated prose (not robotic MT). "
        "Return ONLY valid JSON with keys: "
        '{"model_overall_score": int 0-100, "human_likeness_score": int 0-100, '
        '"meaning_fidelity_score": int 0-100, '
        '"verdict": "Human-Grade Ready" | "Needs Targeted Polish" | "Requires Rework", '
        '"editor_summary": "1-2 concise sentences", '
        '"flagged_notes": ["Page X: concrete issue & better human phrasing"]}.'
    )

    raw_resp, fail_reason = _call_local_chat_completion_with_reason(
        system_prompt=sys_prompt,
        user_prompt="\n\n".join(samples_block),
        model_name=effective_model,
        transport_fn=transport_fn,
    )

    if raw_resp:
        try:
            m = re.search(r"\{.*\}", raw_resp, re.DOTALL)
            data = json.loads(m.group(0) if m else raw_resp)
            if isinstance(data, dict) and "model_overall_score" in data:
                m_ov = max(0, min(100, int(data.get("model_overall_score", 85))))
                m_hl = max(0, min(100, int(data.get("human_likeness_score", m_ov))))
                m_mf = max(0, min(100, int(data.get("meaning_fidelity_score", m_ov))))
                verdict = str(data.get("verdict") or ("Human-Grade Ready" if m_ov >= 85 else "Needs Targeted Polish")).strip()
                summary = str(data.get("editor_summary") or "AI critic completed Input-vs-Output review.").strip()
                notes = [str(x).strip() for x in (data.get("flagged_notes") or []) if str(x).strip()][:8]
                return {
                    "used_ai": True,
                    "model": effective_model,
                    "sampled_pages": chosen_nums,
                    "model_overall_score": m_ov,
                    "human_likeness_score": m_hl,
                    "meaning_fidelity_score": m_mf,
                    "verdict": verdict,
                    "editor_summary": summary,
                    "flagged_notes": notes,
                    "fallback_reason": "",
                }
        except Exception:
            fail_reason = "AI model critic returned non-JSON output; using deterministic deep audit."

    return {
        "used_ai": False,
        "model": effective_model,
        "sampled_pages": chosen_nums,
        "model_overall_score": None,
        "human_likeness_score": None,
        "meaning_fidelity_score": None,
        "verdict": "System Deep Audit Only",
        "editor_summary": "Deterministic word-by-word & structural benchmark completed (AI critic offline/skipped).",
        "flagged_notes": [],
        "fallback_reason": fail_reason or "AI critic unavailable.",
    }


def run_book_deliverable_benchmark(
    bundle: Dict[str, Any],
    *,
    model_name: str = "",
    use_ai_critic: bool = True,
    pass_threshold: int = BENCHMARK_PASS_SCORE,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    transport_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
) -> Dict[str, Any]:
    """
    Runs the full Deliverable-Aware Input-vs-Output Book Translation Benchmark.
    Stores the resulting report on `bundle["benchmark_report"]` so the UI knows
    exactly whether the deliverable is verified human-grade and ready for Final Viewer.
    """
    pages = sorted(bundle.get("pages") or [], key=lambda p: int(p.get("page_number", 0)))
    target_lang = str(bundle.get("target_lang") or "hin").strip().lower()
    total_pages = len(pages)

    if total_pages == 0:
        empty_rep = {
            "overall_score": 0,
            "grade": "D",
            "grade_label": "No Pages Found",
            "passed": False,
            "pass_threshold": pass_threshold,
            "total_pages": 0,
            "pillars": {
                "completeness": 0,
                "factual_integrity": 0,
                "word_readability": 0,
                "human_naturalness": 0,
                "structural_parity": 0,
            },
            "deliverables": [],
            "flagged_page_numbers": [],
            "page_reports": [],
            "mt_calques": [],
            "burstiness": {"cv": 0.0, "burstiness_score": 0, "sentence_count": 0},
            "ai_critic": {"used_ai": False, "verdict": "No Pages", "editor_summary": "Upload a book first.", "flagged_notes": []},
        }
        bundle["benchmark_report"] = empty_rep
        return empty_rep

    page_reports: List[Dict[str, Any]] = []
    segments_for_audit: List[Dict[str, Any]] = []
    for idx, pg in enumerate(pages, start=1):
        pn = int(pg.get("page_number", idx))
        if progress_cb is not None:
            progress_cb(min(0.65, 0.65 * idx / max(1, total_pages)), f"Benchmarking Page {pn}/{total_pages} (Input vs Output)...")
        rep = analyze_page_word_readability(
            str(pg.get("original_text") or ""),
            str(pg.get("translated_text") or ""),
            target_lang=target_lang,
            page_number=pn,
        )
        page_reports.append(rep)
        segments_for_audit.append({
            "id": f"p{pn:03d}",
            "chapter": 1,
            "source": str(pg.get("original_text") or ""),
            "target": str(pg.get("translated_text") or ""),
        })

    if progress_cb is not None:
        progress_cb(0.75, "Analyzing human rhythm, burstiness & MT calques...")

    mt_calques = detect_mt_patterns(segments_for_audit)
    burstiness = compute_burstiness(segments_for_audit)

    # Pillar averages across all pages
    avg_completeness = int(round(sum(r["completeness_score"] for r in page_reports) / float(total_pages)))
    avg_factual = int(round(sum(r["factual_score"] for r in page_reports) / float(total_pages)))
    avg_readability = int(round(sum(r["readability_score"] for r in page_reports) / float(total_pages)))
    avg_structural = int(round(sum(r["structural_score"] for r in page_reports) / float(total_pages)))

    # Human Naturalness combines burstiness + calque freedom + readability
    calque_penalty = min(35, len(mt_calques) * 7)
    burst_score = int(burstiness.get("burstiness_score", 80))
    if int(burstiness.get("sentence_count", 0)) < 3:
        # Very short 1-2 sentence test books shouldn't be unfairly penalized for burstiness
        burst_score = max(burst_score, 85)
    human_naturalness = max(0, min(100, int(round(burst_score * 0.45 + avg_readability * 0.55 - calque_penalty))))

    # Optional AI Model Critic
    if use_ai_critic:
        if progress_cb is not None:
            progress_cb(0.85, f"Running AI Model Critic ({model_name or 'auto'}) on Input vs Output...")
        ai_critic = _run_ai_model_critic(
            pages,
            page_reports,
            target_lang=target_lang,
            model_name=model_name,
            transport_fn=transport_fn,
        )
    else:
        ai_critic = {
            "used_ai": False,
            "model": model_name,
            "sampled_pages": [],
            "model_overall_score": None,
            "human_likeness_score": None,
            "meaning_fidelity_score": None,
            "verdict": "System Deep Audit Only",
            "editor_summary": "Ran deterministic system benchmark (AI critic disabled).",
            "flagged_notes": [],
            "fallback_reason": "",
        }

    # Composite overall score
    sys_score = (
        avg_completeness * 0.25
        + avg_factual * 0.15
        + avg_readability * 0.25
        + human_naturalness * 0.25
        + avg_structural * 0.10
    )
    if ai_critic.get("used_ai") and isinstance(ai_critic.get("model_overall_score"), int):
        overall_score = int(round(sys_score * 0.70 + float(ai_critic["model_overall_score"]) * 0.30))
    else:
        overall_score = int(round(sys_score))

    open_pages = open_page_numbers(pages)
    if open_pages:
        overall_score = min(overall_score, OPEN_BOOK_SCORE_LIMIT)

    grade, grade_label = _grade_from_score(overall_score)

    total_critical = sum(len(r["critical_issues"]) for r in page_reports)
    untranslated_pages = sum(1 for r in page_reports if r["tgt_words"] == 0 and r["src_words"] > 0)
    translated_pages_count = max(0, total_pages - untranslated_pages)
    coverage_ratio = round(translated_pages_count / float(max(1, total_pages)), 4)
    total_input_words = sum(r["src_words"] for r in page_reports)
    total_output_words = sum(r["tgt_words"] for r in page_reports)
    flagged_pages = sorted({int(r["page_number"]) for r in page_reports if r["needs_fix"]} | set(open_pages))

    is_catastrophic_empty = bool(
        (total_input_words >= 50 and total_output_words == 0)
        or (total_pages >= 3 and coverage_ratio < 0.15)
        or (overall_score < 20 and untranslated_pages >= max(3, int(total_pages * 0.70)))
    )

    all_4_steps = bool(
        bundle.get("step_translation_checked")
        and bundle.get("step_grammar_checked")
        and bundle.get("step_aligned_to_input")
        and bundle.get("step_human_polished")
    ) and not is_catastrophic_empty

    deliverables = [
        {
            "key": "pipeline_4_steps",
            "label": "All 4 AI Enhancement Sequences Completed",
            "passed": all_4_steps,
            "detail": (
                "Blocked — output is empty/corrupted (0 translated words); delete this job instead of polishing."
                if is_catastrophic_empty
                else "Translation → Grammar → Alignment → Human Polish"
            ),
        },
        {
            "key": "zero_empty_pages",
            "label": "100% Page Translation Coverage (Zero Missing Pages)",
            "passed": untranslated_pages == 0,
            "detail": f"{translated_pages_count}/{total_pages} pages translated",
        },
        {
            "key": "zero_critical_errors",
            "label": "Zero Critical Omission or Numeric Mismatches",
            "passed": total_critical == 0,
            "detail": f"{total_critical} critical issue(s) detected",
        },
        {
            "key": "zero_open_pages",
            "label": "Every Page Polished or Reviewed",
            "passed": not open_pages,
            "detail": f"{total_pages - len(open_pages)}/{total_pages} pages settled",
        },
        {
            "key": "word_readability",
            "label": f"Word-by-Word Human Readability (>= {BENCHMARK_READABILITY_MIN}/100)",
            "passed": avg_readability >= BENCHMARK_READABILITY_MIN,
            "detail": f"{avg_readability}/100 across {total_output_words} words",
        },
        {
            "key": "human_naturalness",
            "label": f"Human-Translated Naturalness & Rhythm (>= {BENCHMARK_NATURALNESS_MIN}/100)",
            "passed": human_naturalness >= BENCHMARK_NATURALNESS_MIN,
            "detail": f"{human_naturalness}/100 · {len(mt_calques)} MT calque(s) · Burstiness CV {burstiness.get('cv', 0.0)}",
        },
        {
            "key": "overall_benchmark",
            "label": f"Overall Publication Benchmark (>= {pass_threshold}/100)",
            "passed": overall_score >= pass_threshold,
            "detail": f"{overall_score}/100 ({grade} — {grade_label})",
        },
    ]

    passed = (
        not is_catastrophic_empty
        and overall_score >= pass_threshold
        and untranslated_pages == 0
        and total_critical == 0
        and not open_pages
        and avg_readability >= BENCHMARK_READABILITY_MIN
    )

    if is_catastrophic_empty:
        triage_status = "CATASTROPHIC_EMPTY"
        recommended_action = "delete_and_move_next"
    elif passed:
        triage_status = "PASS_READY"
        recommended_action = "deliver_to_library"
    else:
        triage_status = "POLISH_RECOVERABLE"
        recommended_action = "auto_fix_flagged"

    if progress_cb is not None:
        progress_cb(1.0, f"Benchmark complete: {overall_score}/100 ({grade})")

    report = {
        "overall_score": overall_score,
        "grade": grade,
        "grade_label": grade_label,
        "passed": passed,
        "triage_status": triage_status,
        "recommended_action": recommended_action,
        "coverage_ratio": coverage_ratio,
        "translated_pages_count": translated_pages_count,
        "pass_threshold": pass_threshold,
        "total_pages": total_pages,
        "total_input_words": total_input_words,
        "total_output_words": total_output_words,
        "pillars": {
            "completeness": avg_completeness,
            "factual_integrity": avg_factual,
            "word_readability": avg_readability,
            "human_naturalness": human_naturalness,
            "structural_parity": avg_structural,
        },
        "deliverables": deliverables,
        "flagged_page_numbers": flagged_pages,
        "page_reports": page_reports,
        "mt_calques": mt_calques[:15],
        "burstiness": burstiness,
        "ai_critic": ai_critic,
    }
    bundle["benchmark_report"] = report
    return report


def classify_bundle_empty_triage(bundle: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Fast pre-benchmark check detecting catastrophically empty / corrupted book bundles
    (e.g. 0 translated words or <15% page coverage on a multi-page book) so Studio and
    Editorial Studio can immediately recommend deleting the broken job instead of polishing.
    """
    if not isinstance(bundle, dict):
        return {
            "is_catastrophic_empty": False,
            "total_pages": 0,
            "translated_pages": 0,
            "input_words": 0,
            "output_words": 0,
            "coverage_ratio": 1.0,
        }
    pages = bundle.get("pages") or []
    total_pages = len(pages)
    if total_pages == 0:
        return {
            "is_catastrophic_empty": False,
            "total_pages": 0,
            "translated_pages": 0,
            "input_words": 0,
            "output_words": 0,
            "coverage_ratio": 0.0,
        }
    in_words = 0
    out_words = 0
    tr_pages = 0
    for pg in pages:
        src = str(pg.get("original_text") or pg.get("source_text") or "").strip()
        tgt = str(pg.get("translated_text") or pg.get("edited_text") or "").strip()
        sw = len(src.split()) if src else 0
        tw = len(tgt.split()) if tgt else 0
        in_words += sw
        out_words += tw
        if tw > 0 or sw == 0:
            tr_pages += 1
    cov = round(tr_pages / float(max(1, total_pages)), 4)
    bm = bundle.get("benchmark_report")
    bm_cat = isinstance(bm, dict) and bm.get("triage_status") == "CATASTROPHIC_EMPTY"
    is_cat = bool(
        bm_cat
        or (in_words >= 50 and out_words == 0)
        or (total_pages >= 3 and cov < 0.15 and in_words >= 50)
    )
    return {
        "is_catastrophic_empty": is_cat,
        "total_pages": total_pages,
        "translated_pages": tr_pages,
        "input_words": in_words,
        "output_words": out_words,
        "coverage_ratio": cov,
    }


def auto_fix_flagged_benchmark_pages(
    bundle: Dict[str, Any],
    *,
    model_name: str = "qwen2.5:1.5b-instruct",
    use_ai_critic: bool = True,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    transport_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
) -> Dict[str, Any]:
    """
    Closed-loop self-healing: takes pages flagged by `bundle["benchmark_report"]`,
    runs targeted Translation Correction + Grammar + Alignment + Human Polish ONLY on those
    flagged pages, merges them back, and re-runs the full benchmark.
    """
    prev_rep = bundle.get("benchmark_report") or run_book_deliverable_benchmark(
        bundle, model_name=model_name, use_ai_critic=False, transport_fn=transport_fn
    )
    flagged_nums = set(int(n) for n in (prev_rep.get("flagged_page_numbers") or []))
    all_pages = bundle.get("pages") or []
    target_pages = [p for p in all_pages if int(p.get("page_number", 0)) in flagged_nums]

    if not target_pages:
        new_rep = run_book_deliverable_benchmark(
            bundle,
            model_name=model_name,
            use_ai_critic=use_ai_critic,
            progress_cb=progress_cb,
            transport_fn=transport_fn,
        )
        return {"fixed_pages": 0, "before_score": prev_rep.get("overall_score", 0), "after_score": new_rep["overall_score"], "report": new_rep}

    sub_bundle = {
        "target_lang": bundle.get("target_lang", "hin"),
        "source_lang": bundle.get("source_lang", "eng"),
        "pages": target_pages,
    }

    def _sub_cb(base: float, span: float):
        def _cb(c: int, t: int, msg: str) -> None:
            if progress_cb is not None:
                progress_cb(min(0.8, base + span * c / max(1, t)), msg)
        return _cb

    correct_translation_entire_book(sub_bundle, model_name=model_name, progress_cb=_sub_cb(0.0, 0.25), transport_fn=transport_fn)
    fix_grammar_entire_book(sub_bundle, model_name=model_name, progress_cb=_sub_cb(0.25, 0.20), transport_fn=transport_fn)
    auto_format_and_align_entire_book(sub_bundle, model_name=model_name, progress_cb=_sub_cb(0.45, 0.15), transport_fn=transport_fn)
    humanize_literary_entire_book(sub_bundle, model_name=model_name, progress_cb=_sub_cb(0.60, 0.20), transport_fn=transport_fn)

    for pg in target_pages:
        pg["approved"] = True

    new_rep = run_book_deliverable_benchmark(
        bundle,
        model_name=model_name,
        use_ai_critic=use_ai_critic,
        progress_cb=lambda f, m: progress_cb(0.80 + 0.20 * f, m) if progress_cb else None,
        transport_fn=transport_fn,
    )
    return {
        "fixed_pages": len(target_pages),
        "before_score": int(prev_rep.get("overall_score", 0)),
        "after_score": int(new_rep.get("overall_score", 0)),
        "report": new_rep,
    }
