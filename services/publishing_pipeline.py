"""
services/publishing_pipeline.py
-------------------------------
Human-Grade Publishing Pipeline addressing machine-translation & OCR artifacts:
  1. Stage A — Pre-Translation OCR Cleanup & Duplicate Heading/Header Filter:
     - Detects repeated running headers/footers across pages (>= 40% frequency) and strips noise.
     - Removes consecutive duplicate headings/lines (e.g. overlapping OCR/PDF headers).
     - Repairs broken OCR hyphenation (`hist-\\nory` -> `history`) and stray OCR symbols.
  2. Stage B — Pass 0 "Book Bible" Entity & Terminology Extractor:
     - Extracts recurring proper nouns, historical titles, communities & places before translation.
     - Formats a compact terminology grounding block & optionally seeds `OfflineBookRAG`.
  3. Stage C — Pass 2 "Human Literary Copy-Editor" (Local Ollama / Cloud AI):
     - Rewrites literal NMT drafts into natural target-language prose (e.g. English SVO ->
       natural Hindi SOV), fixing gender/number/postposition agreement and removing calques
       using 2-sentence sliding context from the previous page + Book Bible glossary.
     - Strictly verified by `EnhanceSafetyChecker` (rejects any rewrite that alters numbers/dates).
  4. Stage D — Deterministic Per-Page Human-Readability Quality Gate (0–100 Score):
     - Scores each page for stray Latin/OCR garbage, repeated consecutive sentences, literal
       calques, length-ratio anomalies, and script purity.
     - Enables `smart_flagged` mode: re-polishes ONLY pages scoring < 80/100 for fast CPU VPS runs.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from config.languages import SUPPORTED_LANGUAGES
from services.enhance_safety_checker import EnhanceSafetyChecker
from services.local_ai_formatter import (
    _call_local_chat_completion_with_reason,
    _resolve_language_name,
    check_local_llm_health,
)

# Common English stopwords / sentence-starters excluded from Book Bible proper-noun extraction
_STOP_CAPS = frozenset({
    "The", "This", "That", "These", "Those", "There", "Their", "They", "Then", "Thus",
    "When", "Where", "While", "Which", "What", "Who", "Whom", "Whose", "Why", "How",
    "After", "Before", "During", "Under", "Over", "Between", "Among", "Into", "From",
    "With", "Without", "About", "Above", "Below", "Since", "Until", "Although", "Though",
    "However", "Moreover", "Furthermore", "Therefore", "Because", "Since", "Also", "Only",
    "Some", "Many", "Most", "Much", "More", "Each", "Every", "Both", "Such", "Other",
    "Another", "First", "Second", "Third", "Chapter", "Section", "Page", "Figure", "Table",
    "Note", "Part", "Book", "Volume", "Appendix", "Introduction", "Conclusion", "Summary",
})

# Literal English-to-Hindi calque patterns commonly produced by NMT
_HINDI_CALQUE_PATTERNS: Tuple[re.Pattern, ...] = (
    re.compile(r"द्वारा\s+किया\s+गया\s+था"),       # heavy passive calque ("was done by")
    re.compile(r"यह\s+कहा\s+जा\s+सकता\s+है\s+कि"),  # "it can be said that"
    re.compile(r"के\s+मामले\s+में"),                 # "in the case of"
    re.compile(r"एक\s+महत्वपूर्ण\s+भूमिका\s+निभाता"),  # literal "plays an important role"
)

_OCR_GARBAGE_RE = re.compile(r"[¦§¤¶¬~^]{2,}|(?:\|\s*){2,}|[\uFFFD]")
_BROKEN_HYPHEN_RE = re.compile(r"([A-Za-z]{2,})-\s*\n\s*([a-z]{2,})")
_PROPER_NOUN_RE = re.compile(r"\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,}){0,3})\b")


# ------------------------------------------------------------------
# Stage A — Pre-Translation OCR Repair & Duplicate Heading Filter
# ------------------------------------------------------------------

def _normalize_line_key(line: str) -> str:
    return re.sub(r"[\W_]+", " ", (line or "").lower()).strip()


def clean_ocr_and_deduplicate_pages(pages: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Cleans OCR noise and removes repeated running headers/footers and consecutive duplicate
    headings BEFORE translation so IndicTrans2 receives clean, non-redundant source sentences.
    """
    page_list = [dict(p) for p in pages]
    n_pages = len(page_list)
    if n_pages == 0:
        return {"pages": [], "headers_removed": 0, "duplicate_lines_removed": 0, "ocr_repairs": 0}

    # 1. Detect running headers/footers appearing on >= 40% of pages (when >= 3 pages)
    top_counts: Counter[str] = Counter()
    bot_counts: Counter[str] = Counter()
    if n_pages >= 3:
        for pg in page_list:
            raw = str(pg.get("cleaned_text") or pg.get("text") or "").strip()
            lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
            if not lines:
                continue
            if len(lines[0]) <= 80:
                k_top = _normalize_line_key(lines[0])
                if k_top:
                    top_counts[k_top] += 1
            if len(lines) >= 2 and len(lines[-1]) <= 80:
                k_bot = _normalize_line_key(lines[-1])
                if k_bot:
                    bot_counts[k_bot] += 1

    min_repeat = max(3, int(round(n_pages * 0.40)))
    running_headers = {k for k, c in top_counts.items() if c >= min_repeat}
    running_footers = {k for k, c in bot_counts.items() if c >= min_repeat}

    headers_removed = 0
    duplicate_lines_removed = 0
    ocr_repairs = 0

    cleaned_pages: List[Dict[str, Any]] = []
    for pg in page_list:
        raw = str(pg.get("cleaned_text") or pg.get("text") or "")
        # Repair broken OCR hyphenation across line breaks
        repaired, hyp_cnt = _BROKEN_HYPHEN_RE.subn(r"\1\2", raw)
        ocr_repairs += hyp_cnt
        # Strip stray OCR symbol garbage
        repaired, garb_cnt = _OCR_GARBAGE_RE.subn(" ", repaired)
        ocr_repairs += garb_cnt

        raw_lines = repaired.replace("\r\n", "\n").splitlines()
        out_lines: List[str] = []
        prev_norm = ""
        non_empty_indices = [i for i, ln in enumerate(raw_lines) if ln.strip()]
        first_ne = non_empty_indices[0] if non_empty_indices else -1
        last_ne = non_empty_indices[-1] if non_empty_indices else -1

        for idx, ln in enumerate(raw_lines):
            stripped = re.sub(r"[ \t]{2,}", " ", ln).strip()
            if not stripped:
                if out_lines and out_lines[-1] != "":
                    out_lines.append("")
                continue
            norm_k = _normalize_line_key(stripped)
            # Drop detected running header/footer
            if idx == first_ne and norm_k in running_headers:
                headers_removed += 1
                continue
            if idx == last_ne and norm_k in running_footers:
                headers_removed += 1
                continue
            # Drop consecutive duplicate line / repeated heading
            if norm_k and norm_k == prev_norm and len(norm_k) >= 4:
                duplicate_lines_removed += 1
                continue
            prev_norm = norm_k
            out_lines.append(stripped)

        final_txt = "\n".join(out_lines).strip()
        final_txt = re.sub(r"\n{3,}", "\n\n", final_txt)
        pg["text"] = final_txt
        pg["cleaned_text"] = final_txt
        cleaned_pages.append(pg)

    return {
        "pages": cleaned_pages,
        "headers_removed": headers_removed,
        "duplicate_lines_removed": duplicate_lines_removed,
        "ocr_repairs": ocr_repairs,
    }


# ------------------------------------------------------------------
# Stage B — Pass 0 "Book Bible" Entity & Terminology Extractor
# ------------------------------------------------------------------

def extract_book_bible_entities(
    pages: Sequence[Dict[str, Any]],
    *,
    min_freq: int = 2,
    max_terms: int = 40,
) -> List[Dict[str, Any]]:
    """
    Scans all pages to extract recurring Proper Nouns, historical terms, communities,
    dynasties, and place names so they stay 100% consistent across long books.
    """
    counts: Counter[str] = Counter()
    for pg in pages:
        txt = str(pg.get("original_text") or pg.get("cleaned_text") or pg.get("text") or "")
        for m in _PROPER_NOUN_RE.finditer(txt):
            phrase = m.group(1).strip()
            parts = phrase.split()
            if not parts:
                continue
            if len(parts) == 1 and parts[0] in _STOP_CAPS:
                continue
            if parts[0] in _STOP_CAPS and len(parts) > 1:
                phrase = " ".join(parts[1:])
                if not phrase or phrase in _STOP_CAPS:
                    continue
            counts[phrase] += 1

    ranked = [
        {"term": term, "count": cnt}
        for term, cnt in counts.most_common(max_terms * 2)
        if cnt >= max(1, int(min_freq))
    ]
    return ranked[:max_terms]


def format_book_bible_prompt_block(
    entities: Sequence[Dict[str, Any]],
    *,
    glossary_entries: Sequence[Dict[str, Any]] = (),
    max_chars: int = 600,
) -> str:
    """Formats extracted Book Bible entities + glossary rules into a compact LLM grounding block."""
    lines: List[str] = []
    if glossary_entries:
        lines.append("Locked Book Terminology (MUST use exact target spelling):")
        for g in list(glossary_entries)[:12]:
            lines.append(f"- {g.get('source_term', '')} => {g.get('target_term', '')}")
    if entities:
        top_terms = ", ".join(str(e["term"]) for e in list(entities)[:20])
        lines.append(f"Key Recurring Names & Historical Terms (keep spelling consistent across all pages): {top_terms}")
    block = "\n".join(lines).strip()
    if len(block) > max_chars:
        block = block[: max_chars - 3].rstrip() + "..."
    return block


# ------------------------------------------------------------------
# Stage D — Per-Page Human-Readability Quality Gate (0–100 Score)
# ------------------------------------------------------------------

def score_human_readability(
    original_text: str,
    translated_text: str,
    *,
    target_lang: str = "hin",
) -> Dict[str, Any]:
    """
    Computes a deterministic Human-Readability Score (0–100) per page to catch:
      - OCR garbage symbols
      - Stray untranslated Latin/English words in non-Latin scripts
      - Consecutive repeated sentences/headings
      - Literal English-to-Hindi calque constructions
      - Severe length-ratio anomalies (dropped or bloated translation)
    """
    orig = (original_text or "").strip()
    trans = (translated_text or "").strip()
    if not trans:
        return {"score": 0, "grade": "Needs Polish", "flags": ["empty_translation"]}

    score = 100
    flags: List[str] = []
    lang = (target_lang or "hin").strip().lower()

    # 1. OCR garbage characters
    if _OCR_GARBAGE_RE.search(trans):
        score -= 20
        flags.append("ocr_corruption_artifacts")

    # 2. Repeated consecutive sentences / headings
    sents = [s.strip() for s in re.split(r"[.!?।॥۔\n]+", trans) if len(s.strip()) >= 12]
    rep_cnt = 0
    for i in range(1, len(sents)):
        if _normalize_line_key(sents[i]) == _normalize_line_key(sents[i - 1]):
            rep_cnt += 1
    if rep_cnt > 0:
        score -= min(25, rep_cnt * 12)
        flags.append(f"repeated_sentences:{rep_cnt}")

    # 3. Stray Latin words in non-Latin target script
    if lang != "eng":
        latin_words = re.findall(r"\b[A-Za-z]{4,}\b", trans)
        total_words = max(1, len(trans.split()))
        latin_ratio = len(latin_words) / float(total_words)
        if latin_ratio > 0.25:
            score -= 30
            flags.append("heavy_untranslated_latin")
        elif latin_ratio > 0.10:
            score -= 12
            flags.append("stray_latin_tokens")

    # 4. Literal English-to-Hindi calques
    if lang in ("hin", "mar", "nep"):
        calque_hits = sum(1 for pat in _HINDI_CALQUE_PATTERNS if pat.search(trans))
        if calque_hits > 0:
            score -= min(18, calque_hits * 6)
            flags.append(f"literal_calques:{calque_hits}")

    # 5. Severe length ratio anomaly (relative to non-empty source)
    if len(orig) >= 40:
        ratio = len(trans) / float(max(1, len(orig)))
        if ratio < 0.35 or ratio > 2.8:
            score -= 18
            flags.append("length_ratio_anomaly")

    score = max(0, min(100, int(score)))
    if score >= 85:
        grade = "Publish-Ready"
    elif score >= 70:
        grade = "Good"
    else:
        grade = "Needs Polish"
    return {"score": score, "grade": grade, "flags": flags}


# ------------------------------------------------------------------
# Stage C — Pass 2 "Human Literary Copy-Editor"
# ------------------------------------------------------------------

def build_literary_rewrite_prompt(
    target_lang: str,
    *,
    domain_profile: str = "general",
    book_bible_block: str = "",
) -> str:
    """Builds a publishing-house Literary Copy-Editor prompt for natural human-grade prose."""
    lang_name = _resolve_language_name(target_lang)
    sov_hint = (
        f"Restructure any literal English Subject-Verb-Object phrasing into idiomatic, natural {lang_name} "
        "Subject-Object-Verb prose. Fix gender, number, tense, and postposition agreement."
        if (target_lang or "").strip().lower() != "eng"
        else "Polish awkward phrasing into crisp, publication-grade literary English."
    )
    parts = [
        f"You are a senior {lang_name} book copy-editor preparing a {domain_profile} manuscript for commercial publication.",
        sov_hint,
        "Eliminate mechanical machine-translation stiffness and remove duplicate/corrupted OCR fragments.",
        "STRICTLY preserve all historical dates, numbers, statistics, proper nouns, and factual meaning.",
        "Do NOT add new facts or commentary. Return ONLY the polished book page text.",
    ]
    if book_bible_block.strip():
        parts.append(book_bible_block.strip())
    return " ".join(parts)


def _tail_context(text: str, max_chars: int = 240) -> str:
    clean = (text or "").strip()
    if len(clean) <= max_chars:
        return clean
    return clean[-max_chars:].lstrip()


def run_literary_copy_editor_pass(
    pages: Sequence[Dict[str, Any]],
    *,
    target_lang: str = "hin",
    mode: str = "smart_flagged",
    model_name: str = "qwen2.5:1.5b-instruct",
    domain_profile: str = "general",
    book_bible_block: str = "",
    quality_threshold: int = 80,
    base_url: Optional[str] = None,
    transport_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
    max_workers: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Scores every page for human readability and optionally runs the Pass 2 Literary Copy-Editor:
      - `mode="off"`           : Scores pages only (0 LLM calls, instant).
      - `mode="smart_flagged"` : Polishes ONLY pages scoring < `quality_threshold` (fast on CPU VPS).
      - `mode="all_pages"`     : Polishes every page concurrently across `OLLAMA_NUM_PARALLEL` workers
                                 using immutable Pass-1 2-sentence sliding context tails.
    Every LLM rewrite is verified via `EnhanceSafetyChecker` so numbers/dates are never corrupted.
    """
    import contextvars
    from concurrent.futures import ThreadPoolExecutor
    from services.local_ai_formatter import resolve_ollama_parallel_workers

    norm_mode = (mode or "off").strip().lower()
    if norm_mode not in ("off", "smart_flagged", "all_pages"):
        norm_mode = "off"

    # Skip LLM probing if mode is off; otherwise check Admin Vault (DO Inference/External) + Ollama
    llm_ready = transport_fn is not None
    active_provider = "injected" if transport_fn is not None else "human_only"
    if not llm_ready and norm_mode != "off":
        if base_url is None:
            try:
                from services.runtime_secrets import get_runtime_secrets_service
                rts = get_runtime_secrets_service()
                ai_sum = rts.get_active_ai_subsystem_summary()
                if ai_sum.get("active_provider") != "human_only":
                    llm_ready = True
                    active_provider = str(ai_sum["active_provider"])
            except Exception as _rts_exc:
                from services.runtime_incident_store import record_runtime_incident
                record_runtime_incident("services.publishing_pipeline", "probe_runtime_secrets", _rts_exc, severity="debug")
        if not llm_ready:
            health = check_local_llm_health(base_url=base_url, timeout=1.0)
            llm_ready = bool(health.get("available"))
            if llm_ready:
                active_provider = "ollama"
            pulled = health.get("models") or []
            if llm_ready and pulled and model_name not in pulled:
                model_name = pulled[0]

    sys_prompt = build_literary_rewrite_prompt(
        target_lang,
        domain_profile=domain_profile,
        book_bible_block=book_bible_block,
    )

    page_copies: List[Dict[str, Any]] = [dict(pg) for pg in pages]
    total_pgs = len(page_copies)
    draft_tails: List[str] = [
        _tail_context(str(page_copies[i - 1].get("translated_text") or "")) if i > 0 else ""
        for i in range(total_pgs)
    ]

    polish_jobs: List[Tuple[int, str, str, str]] = []
    pre_scores: List[Dict[str, Any]] = []
    for i, p_copy in enumerate(page_copies):
        orig = str(p_copy.get("original_text") or "")
        trans = str(p_copy.get("translated_text") or "")
        q_before = score_human_readability(orig, trans, target_lang=target_lang)
        pre_scores.append(q_before)
        should_polish = (
            llm_ready
            and not bool(p_copy.get("is_human_locked"))
            and bool(trans.strip())
            and (
                norm_mode == "all_pages"
                or (norm_mode == "smart_flagged" and q_before["score"] < int(quality_threshold))
            )
        )
        if should_polish:
            polish_jobs.append((i, orig, trans, draft_tails[i]))

    def _polish_one_page(job_item: Tuple[int, str, str, str]) -> Tuple[int, Optional[str], bool]:
        idx_j, _orig_j, trans_j, prev_tail_j = job_item
        user_prompt = (
            f"<previous_page_ending>\n{prev_tail_j}\n</previous_page_ending>\n\n"
            f"<page_to_polish>\n{trans_j}\n</page_to_polish>"
            if prev_tail_j
            else trans_j
        )
        cand, _reason = _call_local_chat_completion_with_reason(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            model_name=model_name,
            base_url=base_url,
            transport_fn=transport_fn,
        )
        if not cand:
            return idx_j, None, False
        cleaned_cand = re.sub(
            r"<previous_page_ending>[\s\S]*?</previous_page_ending>", "", cand
        )
        cleaned_cand = re.sub(r"</?page_to_polish>", "", cleaned_cand).strip()
        safety = EnhanceSafetyChecker.check_safety(
            source_text=trans_j,
            current_text=trans_j,
            enhanced_text=cleaned_cand,
            target_lang=target_lang,
        )
        num_corrupted = any("Number mismatch" in f for f in safety.get("flags", []))
        if safety.get("is_valid") and not num_corrupted and cleaned_cand:
            return idx_j, cleaned_cand, False
        return idx_j, None, True

    polish_results: Dict[int, Tuple[Optional[str], bool]] = {}
    if polish_jobs:
        # Longest-Page-First (LPT) scheduling across OLLAMA_NUM_PARALLEL=8 slots eliminates tail stragglers
        # while `polish_results[j_i]` preserves 100% deterministic original page order `0 .. N-1`.
        scheduled_jobs = sorted(polish_jobs, key=lambda jb: -len(jb[2]))
        workers = min(len(scheduled_jobs), resolve_ollama_parallel_workers(max_workers))
        if workers <= 1:
            for jb in scheduled_jobs:
                j_i, acc_txt, rej = _polish_one_page(jb)
                polish_results[j_i] = (acc_txt, rej)
        else:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="phase6-polish") as pool:
                futs = [pool.submit(contextvars.copy_context().run, _polish_one_page, jb) for jb in scheduled_jobs]
                for fut in futs:
                    j_i, acc_txt, rej = fut.result()
                    polish_results[j_i] = (acc_txt, rej)

    out_pages: List[Dict[str, Any]] = []
    polished_count = 0
    flagged_count = 0
    safety_rejected_count = 0

    for i, p_copy in enumerate(page_copies):
        orig = str(p_copy.get("original_text") or "")
        trans = str(p_copy.get("translated_text") or "")
        if i in polish_results:
            acc_txt, was_rej = polish_results[i]
            if acc_txt:
                trans = acc_txt
                p_copy["translated_text"] = trans
                p_copy["literary_polished"] = True
                polished_count += 1
            elif was_rej:
                safety_rejected_count += 1
            q_after = score_human_readability(orig, trans, target_lang=target_lang)
        else:
            q_after = pre_scores[i]
        p_copy["readability_score"] = q_after["score"]
        p_copy["readability_grade"] = q_after["grade"]
        p_copy["readability_flags"] = q_after["flags"]
        if q_after["score"] < int(quality_threshold):
            flagged_count += 1
        out_pages.append(p_copy)

    avg_score = round(
        sum(int(p.get("readability_score", 0)) for p in out_pages) / max(1, len(out_pages)),
        1,
    )
    human_review_pages = [
        int(p.get("page_number", idx + 1))
        for idx, p in enumerate(out_pages)
        if int(p.get("readability_score", 100)) < int(quality_threshold)
    ]
    return {
        "pages": out_pages,
        "average_readability_score": avg_score,
        "polished_pages": polished_count,
        "flagged_pages": flagged_count,
        "safety_rejected": safety_rejected_count,
        "mode_used": norm_mode,
        "llm_available": llm_ready,
        "active_provider": active_provider,
        "human_review_recommended": bool(human_review_pages or (norm_mode != "off" and not llm_ready)),
        "human_review_pages": human_review_pages,
    }
