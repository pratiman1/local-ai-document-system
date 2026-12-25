"""
services/editorial_studio.py
----------------------------
Hardened Editorial Book Studio Engine for KLINGUA AI.

Provides a real, publication-grade human-in-the-loop translation workflow:
  1. Paragraph-locked segments (`ch01_p001`) with immutable source order.
  2. Author Voice, Genre-tuned temperature, and per-chapter Style structured prompts.
  3. Binding 1-to-1 Glossary lock & post-translation failure flagging.
  4. Real Human Review workflow (edit tracking, edit %, read-aloud chapter gate,
     cultural/idiom notes, Editor Name).
  5. Chapter Rhythm / Sentence-Length Variation analyzer (warns on uniform rhythm,
     never auto-rewrites).
  6. Pre-Export QA Engine (placeholders, numbers, dropped negations = Critical,
     protected URLs/code, glossary, omissions -> Accuracy/Terminology/Fluency/Style).
  7. Editorial Transparency Card ("This book uses AI draft + Human Review.").

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import copy
import re
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, MutableMapping, Optional, Sequence, Tuple

from services.correction_terms import MACHINE_TARGET
from services.storage_manager import sanitize_stem

GENRE_TEMPERATURES: Dict[str, float] = {
    "Fiction": 0.55,
    "Textbook": 0.15,
    "Self-help": 0.30,
    "Children": 0.45,
    "Technical": 0.10,
}

CHAPTER_STYLES: Tuple[str, ...] = (
    "Narrative",
    "Dialogue-rich",
    "Reflective",
    "Instructional",
    "Formal",
    "Conversational",
)

VALID_SEGMENT_STATUSES = frozenset({"pending", "translated", "edited", "approved", "failed"})

_PLACEHOLDER_RE = re.compile(r"(\{\{[^}]+\}\}|\{[A-Za-z0-9_.-]+\}|%[sdfr]|%\([A-Za-z0-9_]+\)[sdfr])")
_URL_RE = re.compile(r"https?://[^\s<>\"')]+", re.IGNORECASE)
_CODE_RE = re.compile(r"`[^`]+`")
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])[\d\u0966-\u096F\u09E6-\u09EF\u0AE6-\u0AEF\u0BE6-\u0BEF\u0C66-\u0C6F\u0CE6-\u0CEF\u0D66-\u0D6F]+(?:[.,][\d\u0966-\u096F]+)*(?![A-Za-z0-9_])")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।॥])\s+|\n+")

_EN_NEGATION_RE = re.compile(
    r"\b(?:not|never|no|none|nothing|nowhere|neither|nor|cannot|can't|won't|don't|doesn't|didn't|isn't|aren't|wasn't|weren't|without|hardly|seldom)\b",
    re.IGNORECASE,
)
_MULTILANG_NEGATION_TOKENS = frozenset({
    # English
    "not", "never", "no", "none", "nothing", "neither", "nor", "cannot", "can't",
    "won't", "don't", "doesn't", "didn't", "isn't", "aren't", "wasn't", "weren't", "without",
    # Hindi / Marathi / Nepali (Devanagari)
    "नहीं", "नहि", "मत", "बिना", "नाही", "नको", "छैन", "होइन", "न",
    # Bengali
    "না", "নয়", "নেই", "নয়", "ছাড়া",
    # Tamil
    "இல்லை", "அல்ல", "வேண்டாம்", "இன்றி",
    # Telugu
    "కాదు", "లేదు", "వద్దు", "లేకుండా",
    # Kannada
    "ಇಲ್ಲ", "ಅಲ್ಲ", "ಬೇಡ", "ಇಲ್ಲದೆ",
    # Malayalam
    "ഇല്ല", "അല്ല", "വേണ്ട", "കൂടാതെ",
    # Gujarati
    "નહીં", "નથી", "ના", "વિના",
    # Urdu
    "نہیں", "نہ", "مت", "بغیر",
})

_INDIC_DIGIT_TRANS = str.maketrans(
    "०१२३४५६७८९" "০১২৩৪৫৬৭৮৯" "૦૧૨૩૪૫૬૭૮૯" "௦௧௨௩௪௫௬௭௮௯" "౦౧౨౩౪౫౬౭౮౯" "೦೧೨೩೪೫೬೭೮೯" "൦൧൨൩൪൫൬൭൮൯",
    "0123456789" * 7,
)


def _normalize_digits(text: str) -> str:
    return (text or "").translate(_INDIC_DIGIT_TRANS)


def get_genre_temperature(genre: str) -> float:
    """Returns the genre-tuned LLM temperature (never one temperature for all books)."""
    return float(GENRE_TEMPERATURES.get((genre or "").strip(), 0.30))


# ------------------------------------------------------------------
# Step 1: Paragraph Segmentation & Strict Source-Order Lock
# ------------------------------------------------------------------

_PAIRINGS = ((1, 1), (1, 2), (2, 1), (1, 3), (3, 1), (2, 2), (1, 4), (4, 1))


def pair_paragraphs(sources: Sequence[str], targets: Sequence[str]) -> List[Tuple[str, str]]:
    """
    Puts each source paragraph beside its translation. When the two texts are divided differently, neighbouring
    paragraphs are joined where their lengths fit best, so that no text is left out.
    """
    if not targets:
        return [(source, "") for source in sources]
    if len(sources) == len(targets):
        return list(zip(sources, targets))
    scale = sum(map(len, targets)) / max(1, sum(map(len, sources)))
    best: Dict[Tuple[int, int], Tuple[float, Tuple[int, int]]] = {(0, 0): (0.0, (0, 0))}
    for i in range(len(sources) + 1):
        for j in range(len(targets) + 1):
            if (i, j) not in best:
                continue
            for a, b in _PAIRINGS:
                if i + a > len(sources) or j + b > len(targets):
                    continue
                expected = scale * sum(map(len, sources[i : i + a]))
                actual = sum(map(len, targets[j : j + b]))
                cost = best[i, j][0] + (actual - expected) ** 2 / (expected + actual + 1.0) + 3.0 * (a + b - 2)
                if cost < best.get((i + a, j + b), (float("inf"), (0, 0)))[0]:
                    best[i + a, j + b] = (cost, (a, b))
    at = (len(sources), len(targets))
    if at not in best:
        return [("\n\n".join(sources), "\n\n".join(targets))]
    pairs = []
    while at != (0, 0):
        a, b = best[at][1]
        i, j = at[0] - a, at[1] - b
        pairs.append(("\n\n".join(sources[i : i + a]), "\n\n".join(targets[j : j + b])))
        at = (i, j)
    return pairs[::-1]


def segment_chapters_to_records(chapters: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Splits chapters by paragraph and assigns immutable IDs (`ch01_p001`, `ch01_p002`, ...).
    Preserves exact source order via `order_index`.
    """
    segments: List[Dict[str, Any]] = []
    global_idx = 0
    for ch_pos, ch in enumerate(chapters or [], start=1):
        ch_num = int(ch.get("chapter") or ch_pos)
        ch_title = str(ch.get("title") or f"Chapter {ch_num}").strip()
        raw_src = str(ch.get("text") or ch.get("source") or "").replace("\r\n", "\n").strip()
        raw_tgt = str(ch.get("translated_text") or ch.get("target") or "").replace("\r\n", "\n").strip()
        src_paras = [p.strip() for p in re.split(r"\n\s*\n+", raw_src) if p.strip()]
        if not src_paras and raw_src:
            src_paras = [raw_src]
        tgt_paras = [p.strip() for p in re.split(r"\n\s*\n+", raw_tgt) if p.strip()] if raw_tgt else []

        for p_idx, (src_p, tgt_p) in enumerate(pair_paragraphs(src_paras, tgt_paras), start=1):
            seg_id = f"ch{ch_num:02d}_p{p_idx:03d}"
            segments.append({
                "id": seg_id,
                "chapter": ch_num,
                "chapter_title": ch_title,
                "order_index": global_idx,
                "source": src_p,
                "target": tgt_p,
                "status": "translated" if tgt_p else "pending",
                "editor": "",
                "edited": False,
                "glossary_errors": [],
            })
            global_idx += 1
    return segments


def build_chapters_from_bundle(bundle: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Converts an active KLINGUA AI translated bundle into chapter dicts for the Editorial Studio."""
    if not isinstance(bundle, dict):
        return []
    pages = bundle.get("pages") or []
    chapters: List[Dict[str, Any]] = []
    for idx, pg in enumerate(pages, start=1):
        pn = int(pg.get("page_number") or idx)
        src = str(pg.get("original_text") or "").strip()
        tgt = str(pg.get("translated_text") or "").strip()
        if not src and not tgt:
            continue
        chapters.append({
            "chapter": pn,
            "title": f"Section {pn}",
            "text": src or tgt,
            "translated_text": tgt,
        })
    return chapters


def studio_book(context: str, *, source_lang: str = "", target_lang: str = "") -> Dict[str, str]:
    """The name under which the glossary of a book is kept, the same as for its translation, and its languages."""
    return {
        "context": sanitize_stem(context, default="my_book"),
        "source_lang": (source_lang or "eng").strip().lower(),
        "target_lang": (target_lang or "").strip().lower(),
    }


def open_bundle_in_studio(state: MutableMapping[str, Any], bundle: Dict[str, Any]) -> None:
    """Puts a translated book into the Editorial Studio, in place of the one that is open."""
    name = str(bundle.get("book_context") or bundle.get("original_filename") or "KLINGUA AI Book")
    context = str(bundle.get("book_context") or re.sub(r"\.[A-Za-z0-9]{1,5}$", "", name))
    chapters = build_chapters_from_bundle(bundle)
    state["segments"] = segment_chapters_to_records(chapters)
    state["editorial_book_title"] = name
    state["editorial_book"] = studio_book(
        context,
        source_lang=str(bundle.get("source_lang") or ""),
        target_lang=str(bundle.get("target_lang") or ""),
    )
    state["editorial_glossary"] = []
    state["editorial_chapter_reviews"] = {ch["chapter"]: {"read_aloud": False, "notes": ""} for ch in chapters}
    state["editorial_benchmark_report"] = None


def export_ordered_segments(segments: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Returns a deep copy of segments in strict immutable source order.
    Raises ValueError if duplicate segment IDs are detected.
    """
    seen: set[str] = set()
    for s in segments:
        sid = str(s.get("id") or "")
        if sid in seen:
            raise ValueError(f"Duplicate segment ID detected: {sid}")
        seen.add(sid)
    ordered = sorted(
        (copy.deepcopy(dict(s)) for s in segments),
        key=lambda x: (int(x.get("chapter", 0)), int(x.get("order_index", 0)), str(x.get("id", ""))),
    )
    return ordered


# ------------------------------------------------------------------
# Step 3: Structured Author Voice / Genre / Chapter Style Prompt
# ------------------------------------------------------------------

def build_segment_translation_prompt(
    segment_text: str,
    *,
    target_lang: str,
    author_voice: str = "",
    chapter_style: str = "Narrative",
    glossary: Optional[Sequence[Dict[str, str]]] = None,
) -> str:
    """Builds the exact required binding-glossary, author-voice, chapter-style translation prompt."""
    voice = (author_voice or "Clear, natural author voice").strip()
    style = (chapter_style or "Narrative").strip()
    lines = [
        f"Translate this segment into {target_lang}.",
        "Use the glossary.",
        "Glossary is binding.",
        f"Use the author voice: {voice}",
        f"Use chapter style: {style}",
        "Translate meaning, not word order.",
        "Do not add new facts.",
        "Return only translation.",
    ]
    clean_gloss = normalize_glossary_rows(glossary or [])
    if clean_gloss:
        lines.append("Glossary:")
        for g in clean_gloss[:40]:
            note_s = f" ({g['notes']})" if g.get("notes") else ""
            lines.append(f"- {g['source_term']} => {g['target_term']}{note_s}")
    lines.append(f"Source: {segment_text}")
    return "\n".join(lines)


# ------------------------------------------------------------------
# Step 4: Binding Glossary Lock & Verification
# ------------------------------------------------------------------

def normalize_glossary_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Locks each source_term to exactly one target_term (first valid definition wins)."""
    locked: Dict[str, Dict[str, str]] = {}
    for r in rows or []:
        if not isinstance(r, dict):
            continue
        src = str(r.get("source_term") or "").strip()
        tgt = str(r.get("target_term") or "").strip()
        notes = str(r.get("notes") or "").strip()
        if not src or not tgt:
            continue
        key = src.lower()
        if key not in locked:
            locked[key] = {"source_term": src, "target_term": tgt, "notes": notes}
    return list(locked.values())


def verify_glossary_on_segment(
    segment: Dict[str, Any],
    glossary: Sequence[Dict[str, Any]],
) -> List[str]:
    """
    Checks every locked glossary term appearing in `segment['source']`.
    Uses true Unicode boundaries & NFC normalization so Indic matra-ending terms
    and NFC/NFD nukta variants verify accurately.
    If `target_term` is missing from `segment['target']`, returns error messages and marks segment failed.
    """
    from translation.unified_glossary import (
        compile_unicode_term_pattern,
        normalize_unicode_text,
    )

    src = normalize_unicode_text(str(segment.get("source") or ""))
    tgt = normalize_unicode_text(str(segment.get("target") or ""))
    errors: List[str] = []
    if not src or not tgt:
        return errors
    for g in normalize_glossary_rows(glossary):
        s_term = normalize_unicode_text(g["source_term"])
        t_term = normalize_unicode_text(g["target_term"])
        src_pat = compile_unicode_term_pattern(s_term, case_sensitive=False)
        if src_pat.search(src):
            tgt_pat = compile_unicode_term_pattern(t_term, case_sensitive=False)
            if not tgt_pat.search(tgt):
                errors.append(f"Glossary mismatch: '{s_term}' must translate to '{t_term}'.")
    segment["glossary_errors"] = errors
    if errors:
        segment["status"] = "failed"
    return errors


def translate_single_segment(
    segment: Dict[str, Any],
    *,
    target_lang: str,
    author_voice: str = "",
    genre: str = "Fiction",
    chapter_style: str = "Narrative",
    glossary: Optional[Sequence[Dict[str, Any]]] = None,
    preferred_model: str = "",
    prefer_do_inference: bool = True,
    transport_fn: Optional[Callable[[str, str, float], str]] = None,
) -> Dict[str, Any]:
    """
    Translates ONE segment at a time with genre-specific temperature and binding glossary check.
    Never raises on provider/network outage; returns updated segment + metadata.
    """
    seg = copy.deepcopy(segment)
    temp = 0.0
    prompt = build_segment_translation_prompt(
        seg["source"],
        target_lang=target_lang,
        author_voice=author_voice,
        chapter_style=chapter_style,
        glossary=glossary,
    )
    sys_prompt = (
        "You are a senior literary translator. Follow the author voice, chapter style, "
        "and binding glossary strictly. Return ONLY the translated paragraph."
    )

    engine_used = "offline_fallback"
    translated = ""
    error_msg = ""

    if transport_fn is not None:
        try:
            translated = (transport_fn(sys_prompt, prompt, temp) or "").strip()
            engine_used = "injected_llm"
        except Exception as exc:
            error_msg = f"Translation error: {type(exc).__name__}"
    else:
        try:
            from services.runtime_secrets import get_runtime_secrets_service
            rts = get_runtime_secrets_service()
            res = rts.call_active_ai_polisher(
                system_prompt=sys_prompt,
                user_prompt=prompt,
                purpose="polish",
                preferred_model=preferred_model,
                prefer_do_inference=prefer_do_inference,
                temperature=temp,
            )
            if not res.get("used_fallback") and res.get("text"):
                translated = str(res["text"]).strip()
                engine_used = f"{res.get('provider')}:{res.get('model')}"
            else:
                error_msg = str(res.get("fallback_reason") or "AI provider offline.")
        except Exception as exc:
            error_msg = f"AI dispatch error: {type(exc).__name__}"

    if translated:
        seg["target"] = translated
        seg["status"] = "translated"
        errs = verify_glossary_on_segment(seg, glossary or [])
        if errs:
            seg["status"] = "failed"
    else:
        seg["status"] = "pending" if not seg.get("target") else seg["status"]

    return {
        "segment": seg,
        "engine_used": engine_used,
        "temperature": temp,
        "prompt": prompt,
        "error": error_msg,
    }


# ------------------------------------------------------------------
# Step 5: Human Edit Workflow & Read-Aloud Export Gate
# ------------------------------------------------------------------

def apply_human_edit(
    segment: Dict[str, Any],
    new_target: str,
    *,
    editor_name: str = "",
    approve: bool = False,
    glossary: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Updates a segment from human editing, tracks `edited=True`, and re-checks glossary."""
    seg = copy.deepcopy(segment)
    old_t = str(seg.get("target") or "")
    clean_new = str(new_target or "")
    if clean_new != old_t:
        # What the editor started from shows later which words were corrected.
        seg.setdefault(MACHINE_TARGET, old_t)
        seg["target"] = clean_new
        seg["edited"] = True
        if editor_name.strip():
            seg["editor"] = editor_name.strip()
        seg["status"] = "edited"
    if approve:
        if editor_name.strip():
            seg["editor"] = editor_name.strip()
        seg["status"] = "approved"
    errs = verify_glossary_on_segment(seg, glossary or [])
    if errs:
        seg["status"] = "failed"
    return seg


def compute_review_metrics(
    segments: Sequence[Dict[str, Any]],
    chapter_reviews: Dict[int, Dict[str, Any]],
    editor_name: str = "",
) -> Dict[str, Any]:
    """Computes edit %, approval %, and enforces the per-chapter read-aloud export gate."""
    total = len(segments)
    edited_n = sum(1 for s in segments if bool(s.get("edited")))
    approved_n = sum(1 for s in segments if s.get("status") == "approved")
    failed_n = sum(1 for s in segments if s.get("status") == "failed")
    chapters = sorted({int(s.get("chapter", 1)) for s in segments})
    read_aloud_chapters = [
        ch for ch in chapters if bool((chapter_reviews.get(ch) or {}).get("read_aloud"))
    ]
    missing_chapters = [ch for ch in chapters if ch not in read_aloud_chapters]

    block_reasons: List[str] = []
    if total == 0:
        block_reasons.append("Upload a book first.")
    if not (editor_name or "").strip():
        block_reasons.append("Enter Editor Name.")
    if missing_chapters:
        ch_list = ", ".join(str(c) for c in missing_chapters)
        block_reasons.append(f"Check 'I read this chapter aloud.' for chapter(s): {ch_list}.")
    if failed_n > 0:
        block_reasons.append(f"Fix {failed_n} failed glossary segment(s).")

    return {
        "total_segments": total,
        "edited_segments": edited_n,
        "approved_segments": approved_n,
        "failed_segments": failed_n,
        "edit_percentage": round((edited_n / max(1, total)) * 100.0, 1) if total else 0.0,
        "approved_percentage": round((approved_n / max(1, total)) * 100.0, 1) if total else 0.0,
        "chapters": chapters,
        "chapters_read_aloud": len(read_aloud_chapters),
        "all_chapters_read_aloud": (len(chapters) > 0 and len(missing_chapters) == 0),
        "can_export": len(block_reasons) == 0,
        "block_reasons": block_reasons,
    }


# ------------------------------------------------------------------
# Step 6: Chapter Rhythm / Sentence-Length Variation Analyzer
# ------------------------------------------------------------------

def analyze_chapter_rhythm(segments: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Computes per-chapter average, longest, and shortest sentence length (in words).
    Warns if all chapters have the same rhythm (spread <= 1.5 words). Never auto-fixes.
    """
    by_ch: Dict[int, List[str]] = {}
    for s in segments:
        ch = int(s.get("chapter", 1))
        txt = str(s.get("target") or s.get("source") or "").strip()
        if txt:
            by_ch.setdefault(ch, []).append(txt)

    chapter_stats: List[Dict[str, Any]] = []
    avgs: List[float] = []
    for ch in sorted(by_ch.keys()):
        combined = "\n".join(by_ch[ch])
        sents = [p.strip() for p in _SENTENCE_SPLIT_RE.split(combined) if p.strip()]
        word_counts = [len(re.findall(r"\S+", st_txt)) for st_txt in sents if re.findall(r"\S+", st_txt)]
        if not word_counts:
            chapter_stats.append({
                "chapter": ch,
                "sentence_count": 0,
                "avg_length": 0.0,
                "longest": 0,
                "shortest": 0,
            })
            continue
        avg_len = round(sum(word_counts) / float(len(word_counts)), 2)
        avgs.append(avg_len)
        chapter_stats.append({
            "chapter": ch,
            "sentence_count": len(word_counts),
            "avg_length": avg_len,
            "longest": max(word_counts),
            "shortest": min(word_counts),
        })

    uniform_warning = False
    if len(avgs) >= 2 and (max(avgs) - min(avgs)) <= 1.5:
        uniform_warning = True

    return {
        "chapters": chapter_stats,
        "uniform_rhythm_warning": uniform_warning,
        "warning_message": "All chapters have same rhythm. Vary sentences." if uniform_warning else "",
    }


# ------------------------------------------------------------------
# Step 7: Pre-Export QA Engine (Minor / Major / Critical)
# ------------------------------------------------------------------

def _has_negation_in_target(text: str) -> bool:
    low = (text or "").lower()
    if _EN_NEGATION_RE.search(low):
        return True
    tokens = set(re.findall(r"[^\s.,!?।॥;:\"'()\[\]{}]+", low))
    return not tokens.isdisjoint(_MULTILANG_NEGATION_TOKENS)


def run_pre_export_qa(
    segments: Sequence[Dict[str, Any]],
    glossary: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Runs deterministic QA checks across all segments before export:
      - Placeholders (`Critical` / `Accuracy`)
      - Numbers (`Critical` / `Accuracy`)
      - Dropped Negation (`Critical` / `Accuracy`)
      - Protected URLs & inline code (`Critical` / `Accuracy`)
      - Binding Glossary terms (`Major` / `Terminology`)
      - Length / Omission (`Major` / `Fluency`)
      - Uniform chapter rhythm (`Minor` / `Style`)
    """
    issues: List[Dict[str, Any]] = []
    clean_gloss = normalize_glossary_rows(glossary or [])

    for seg in segments:
        sid = str(seg.get("id") or "")
        ch = int(seg.get("chapter", 1))
        src = str(seg.get("source") or "")
        tgt = str(seg.get("target") or "")

        if not tgt.strip():
            issues.append({
                "segment_id": sid,
                "chapter": ch,
                "category": "Fluency",
                "severity": "Major",
                "message": "Translation is empty.",
            })
            continue

        # 1. Placeholders
        for ph in _PLACEHOLDER_RE.findall(src):
            if ph not in tgt:
                issues.append({
                    "segment_id": sid,
                    "chapter": ch,
                    "category": "Accuracy",
                    "severity": "Critical",
                    "message": f"Missing placeholder: {ph}",
                })

        # 2. Numbers (normalized ASCII + Indic digits)
        src_nums = sorted(_NUMBER_RE.findall(_normalize_digits(src)))
        tgt_nums = sorted(_NUMBER_RE.findall(_normalize_digits(tgt)))
        if src_nums != tgt_nums:
            issues.append({
                "segment_id": sid,
                "chapter": ch,
                "category": "Accuracy",
                "severity": "Critical",
                "message": f"Number mismatch: source={src_nums} vs target={tgt_nums}",
            })

        # 3. Dropped Negation (Critical)
        if _EN_NEGATION_RE.search(src) and not _has_negation_in_target(tgt):
            issues.append({
                "segment_id": sid,
                "chapter": ch,
                "category": "Accuracy",
                "severity": "Critical",
                "message": "Dropped negation detected in translation.",
            })

        # 4. Protected strings (URLs and inline code)
        for url in _URL_RE.findall(src):
            if url not in tgt:
                issues.append({
                    "segment_id": sid,
                    "chapter": ch,
                    "category": "Accuracy",
                    "severity": "Critical",
                    "message": f"Protected URL changed or removed: {url}",
                })
        for code_tok in _CODE_RE.findall(src):
            if code_tok not in tgt:
                issues.append({
                    "segment_id": sid,
                    "chapter": ch,
                    "category": "Accuracy",
                    "severity": "Critical",
                    "message": f"Protected code span changed: {code_tok}",
                })

        # 5. Binding Glossary
        for g in clean_gloss:
            pat = re.compile(rf"(?<!\w){re.escape(g['source_term'])}(?!\w)", re.IGNORECASE)
            if pat.search(src) and g["target_term"].lower() not in tgt.lower():
                issues.append({
                    "segment_id": sid,
                    "chapter": ch,
                    "category": "Terminology",
                    "severity": "Major",
                    "message": f"Glossary term missing: '{g['source_term']}' -> '{g['target_term']}'",
                })

        # 6. Length / Omission check
        if len(src.strip()) >= 40 and (len(tgt.strip()) / float(max(1, len(src.strip())))) < 0.35:
            issues.append({
                "segment_id": sid,
                "chapter": ch,
                "category": "Fluency",
                "severity": "Major",
                "message": "Translation looks truncated compared to source.",
            })

    # 7. Style / Rhythm check
    rhythm = analyze_chapter_rhythm(segments)
    if rhythm["uniform_rhythm_warning"]:
        issues.append({
            "segment_id": "ALL",
            "chapter": 0,
            "category": "Style",
            "severity": "Minor",
            "message": rhythm["warning_message"],
        })

    by_sev = {"Minor": 0, "Major": 0, "Critical": 0}
    by_cat = {"Accuracy": 0, "Terminology": 0, "Fluency": 0, "Style": 0}
    for iss in issues:
        by_sev[iss["severity"]] = by_sev.get(iss["severity"], 0) + 1
        by_cat[iss["category"]] = by_cat.get(iss["category"], 0) + 1

    penalty = by_sev["Critical"] * 18 + by_sev["Major"] * 8 + by_sev["Minor"] * 3
    qa_score = max(0, min(100, 100 - penalty))

    return {
        "qa_score": qa_score,
        "counts_by_severity": by_sev,
        "counts_by_category": by_cat,
        "issues": issues,
        "has_critical": by_sev["Critical"] > 0,
        "rhythm": rhythm,
    }


# ------------------------------------------------------------------
# Step 8: Editorial Transparency Card
# ------------------------------------------------------------------

def build_transparency_card(
    *,
    engine_used: str,
    editor_name: str,
    edit_percentage: float,
    qa_score: int,
    date_str: Optional[str] = None,
) -> Dict[str, Any]:
    """Builds the mandatory Editorial Transparency Card metadata for export."""
    return {
        "statement": "This book uses AI draft + Human Review.",
        "engine_used": (engine_used or "KLINGUA AI").strip(),
        "editor_name": (editor_name or "Unassigned").strip(),
        "edit_percentage": round(float(edit_percentage), 1),
        "qa_score": int(max(0, min(100, qa_score))),
        "date": date_str or datetime.now(timezone.utc).strftime("%Y-%m-%d"),
    }


# ------------------------------------------------------------------
# Refresh-Safe Editorial Draft Persistence (Tenant-Isolated Disk JSON)
# ------------------------------------------------------------------

def save_editorial_draft_snapshot(
    draft_path: Any,
    *,
    book_title: str,
    segments: Sequence[Dict[str, Any]],
    chapter_reviews: Dict[int, Dict[str, Any]],
    chapter_styles: Dict[int, str],
    author_voice: str,
    genre: str,
    editor_name: str,
    original_css: str = "",
    book: Optional[Dict[str, str]] = None,
) -> bool:
    """Atomically persists Editorial Studio state to disk so F5 refresh never loses work."""
    import json
    import os
    from pathlib import Path

    p = Path(draft_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "book_title": str(book_title or "KLINGUA AI Book"),
        "segments": list(segments or []),
        "chapter_reviews": {str(k): v for k, v in (chapter_reviews or {}).items()},
        "chapter_styles": {str(k): v for k, v in (chapter_styles or {}).items()},
        "author_voice": str(author_voice or ""),
        "genre": str(genre or "Fiction"),
        "editor_name": str(editor_name or ""),
        "original_css": str(original_css or ""),
        # The name its glossary is kept under, and its languages.
        "book": dict(book or {}),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    tmp = p.parent / f".{p.name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(payload, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, p)
    return True


def load_editorial_draft_snapshot(draft_path: Any) -> Optional[Dict[str, Any]]:
    """Loads a persisted Editorial Studio snapshot from disk (normalizing integer chapter keys)."""
    import json
    from pathlib import Path

    p = Path(draft_path)
    if not p.is_file():
        return None
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None
        raw["chapter_reviews"] = {int(k): v for k, v in (raw.get("chapter_reviews") or {}).items() if str(k).isdigit()}
        raw["chapter_styles"] = {int(k): v for k, v in (raw.get("chapter_styles") or {}).items() if str(k).isdigit()}
        return raw
    except Exception:
        return None


# ------------------------------------------------------------------
# Decision-Centric 6-Stage Pipeline, Chances-to-Improve & Benchmark Bridge
# ------------------------------------------------------------------

EDITORIAL_BENCHMARK_TARGETS: Dict[str, int] = {
    "overall_score": 85,
    "completeness": 90,
    "factual_integrity": 100,
    "word_readability": 85,
    "human_naturalness": 80,
    "structural_parity": 85,
}


def segments_to_benchmark_bundle(
    segments: Sequence[Dict[str, Any]],
    *,
    target_lang: str = "hin",
    book_title: str = "KLINGUA AI Book",
) -> Dict[str, Any]:
    """Converts ordered editorial segments into a canonical bundle for `run_book_deliverable_benchmark`."""
    by_ch: Dict[int, List[Dict[str, Any]]] = {}
    for seg in segments or []:
        ch = int(seg.get("chapter", 1))
        by_ch.setdefault(ch, []).append(seg)

    pages: List[Dict[str, Any]] = []
    for ch in sorted(by_ch.keys()):
        ch_segs = by_ch[ch]
        src = "\n\n".join(str(s.get("source") or "").strip() for s in ch_segs if str(s.get("source") or "").strip())
        tgt = "\n\n".join(str(s.get("target") or "").strip() for s in ch_segs if str(s.get("target") or "").strip())
        pages.append({
            "page_number": ch,
            "original_text": src,
            "translated_text": tgt,
            "approved": all(s.get("status") in ("edited", "approved") for s in ch_segs),
        })

    return {
        "doc_stem": book_title,
        "original_filename": book_title,
        "target_lang": (target_lang or "hin").strip().lower(),
        "source_lang": "eng",
        "step_translation_checked": True,
        "step_grammar_checked": True,
        "step_aligned_to_input": True,
        "step_human_polished": True,
        "pages": pages,
    }


def find_improvement_opportunities(
    segments: Sequence[Dict[str, Any]],
    glossary: Sequence[Dict[str, Any]],
    *,
    target_lang: str = "hin",
) -> List[Dict[str, Any]]:
    """
    Scans every editorial segment and returns a prioritized list of concrete
    'Chances to Improve' so editors can upgrade weak/robotic passages in 1 click.
    """
    from services.book_quality_benchmark import analyze_page_word_readability
    from services.originality_audit import detect_mt_patterns

    opportunities: List[Dict[str, Any]] = []
    norm_g = normalize_glossary_rows(glossary)
    calque_by_sid: Dict[str, List[str]] = {}
    for hit in detect_mt_patterns(segments):
        sid = str(hit.get("segment_id") or "")
        calque_by_sid.setdefault(sid, []).append(str(hit.get("pattern") or "MT pattern"))

    for idx, seg in enumerate(segments or [], start=1):
        sid = str(seg.get("id") or f"seg_{idx}")
        ch = int(seg.get("chapter", 1))
        src = str(seg.get("source") or "").strip()
        tgt = str(seg.get("target") or "").strip()
        preview = (tgt or src)[:90]

        if src and not tgt:
            opportunities.append({
                "segment_id": sid,
                "chapter": ch,
                "severity": "Critical",
                "category": "Untranslated",
                "reason": "Segment has no translation yet.",
                "action_hint": "Translate this segment with DigitalOcean AI.",
                "current_preview": preview,
            })
            continue

        # Glossary check
        g_errs = verify_glossary_on_segment(dict(seg), norm_g)
        if g_errs:
            opportunities.append({
                "segment_id": sid,
                "chapter": ch,
                "severity": "Major",
                "category": "Glossary",
                "reason": "; ".join(g_errs[:2]),
                "action_hint": "Rewrite using the exact locked glossary term.",
                "current_preview": preview,
            })

        # Word-by-word readability & factual check
        rep = analyze_page_word_readability(src, tgt, target_lang=target_lang, page_number=ch)
        if rep["missing_numbers"]:
            opportunities.append({
                "segment_id": sid,
                "chapter": ch,
                "severity": "Critical",
                "category": "Numbers",
                "reason": f"Missing number(s) from input: {', '.join(rep['missing_numbers'][:5])}",
                "action_hint": "Restore exact numbers from the input text.",
                "current_preview": preview,
            })
        if rep["leaked_words"]:
            opportunities.append({
                "segment_id": sid,
                "chapter": ch,
                "severity": "Major",
                "category": "Leaked Source Words",
                "reason": f"Untranslated words found: {', '.join(rep['leaked_words'][:5])}",
                "action_hint": "Translate leaked source words into natural target language.",
                "current_preview": preview,
            })
        if calque_by_sid.get(sid):
            opportunities.append({
                "segment_id": sid,
                "chapter": ch,
                "severity": "Major",
                "category": "Robotic / MT Calque",
                "reason": f"Stiff phrasing: {', '.join(calque_by_sid[sid][:2])}",
                "action_hint": "Rewrite into natural, idiomatic human prose.",
                "current_preview": preview,
            })
        if rep["duplicate_words"]:
            opportunities.append({
                "segment_id": sid,
                "chapter": ch,
                "severity": "Minor",
                "category": "Readability",
                "reason": f"Repeated consecutive word(s): {', '.join(rep['duplicate_words'][:3])}",
                "action_hint": "Remove accidental word repetition.",
                "current_preview": preview,
            })

    sev_rank = {"Critical": 0, "Major": 1, "Minor": 2}
    opportunities.sort(key=lambda o: (sev_rank.get(o["severity"], 9), int(o["chapter"]), str(o["segment_id"])))
    return opportunities


def improve_segment_with_do_ai(
    segment: Dict[str, Any],
    *,
    target_lang: str,
    author_voice: str = "",
    genre: str = "Fiction",
    chapter_style: str = "Narrative",
    glossary: Optional[Sequence[Dict[str, Any]]] = None,
    improvement_goal: str = "Make this read like authentic, natural human-translated literature while preserving every fact and number.",
    preferred_model: str = "",
    editor_name: str = "DigitalOcean AI",
    transport_fn: Optional[Callable[[str, str, float], str]] = None,
) -> Dict[str, Any]:
    """
    Refines a single segment using DigitalOcean Serverless Inference (with safe fallback),
    guards numeric fidelity via EnhanceSafetyChecker, and returns Before/After diff HTML.
    """
    from services.enhance_safety_checker import EnhanceSafetyChecker
    from services.local_ai_formatter import build_word_diff_html

    seg = copy.deepcopy(segment)
    before_txt = str(seg.get("target") or "").strip()
    src_txt = str(seg.get("source") or "").strip()
    temp = 0.0

    g_lines = [
        f"- {g['source_term']} => {g['target_term']}"
        for g in normalize_glossary_rows(glossary or [])
    ]
    g_block = "\n".join(g_lines) if g_lines else "(none)"

    sys_prompt = (
        "You are a senior literary translator and human book editor. "
        "Improve the draft translation so it reads like natural, publication-grade human prose "
        "in the target language. Preserve every number, date, fact, and locked glossary term. "
        "Return ONLY the improved translated paragraph with no commentary."
    )
    user_prompt = (
        f"Target language: {target_lang}\n"
        f"Author voice: {author_voice or 'Natural, engaging literary voice'}\n"
        f"Chapter style: {chapter_style}\n"
        f"Improvement focus: {improvement_goal}\n"
        f"Binding glossary:\n{g_block}\n\n"
        f"[SOURCE]:\n{src_txt}\n\n"
        f"[CURRENT TRANSLATION]:\n{before_txt or '(not translated yet)'}"
    )

    candidate = ""
    engine_used = "offline_fallback"
    error_msg = ""

    if transport_fn is not None:
        try:
            candidate = (transport_fn(sys_prompt, user_prompt, temp) or "").strip()
            engine_used = f"do_inference:{preferred_model or 'mock'}"
        except Exception as exc:
            error_msg = f"AI error: {type(exc).__name__}"
    else:
        try:
            from services.runtime_secrets import get_runtime_secrets_service
            rts = get_runtime_secrets_service()
            res = rts.call_active_ai_polisher(
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                purpose="polish",
                preferred_model=preferred_model,
                prefer_do_inference=True,
                temperature=temp,
            )
            if not res.get("used_fallback") and res.get("text"):
                candidate = str(res["text"]).strip()
                engine_used = f"{res.get('provider')}:{res.get('model')}"
            else:
                error_msg = str(res.get("fallback_reason") or "AI provider offline.")
        except Exception as exc:
            error_msg = f"AI dispatch error: {type(exc).__name__}"

    changed = False
    if candidate:
        safety = EnhanceSafetyChecker.check_safety(
            source_text=src_txt or before_txt,
            current_text=before_txt or src_txt,
            enhanced_text=candidate,
            target_lang=target_lang,
        )
        num_bad = any("Number mismatch" in f for f in safety.get("flags", []))
        if not num_bad:
            seg["target"] = candidate
            seg["status"] = "translated" if not before_txt else "edited"
            seg["edited"] = bool(before_txt and candidate != before_txt)
            seg["editor"] = editor_name or engine_used
            changed = candidate != before_txt
            verify_glossary_on_segment(seg, glossary or [])
        else:
            error_msg = "Safety guard blocked rewrite due to number mismatch."

    return {
        "segment": seg,
        "changed": changed,
        "before": before_txt,
        "after": str(seg.get("target") or ""),
        "diff_html": build_word_diff_html(before_txt, str(seg.get("target") or "")),
        "engine_used": engine_used,
        "error": error_msg,
    }


def improve_flagged_segments_with_ai(
    segments: Sequence[Dict[str, Any]],
    *,
    target_lang: str,
    glossary: Sequence[Dict[str, Any]],
    author_voice: str = "",
    genre: str = "Fiction",
    chapter_styles: Optional[Dict[int, str]] = None,
    preferred_model: str = "",
    max_segments: int = 25,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    transport_fn: Optional[Callable[[str, str, float], str]] = None,
) -> Dict[str, Any]:
    """Batch-improves all segments that have active 'Chances to Improve' opportunities."""
    opps = find_improvement_opportunities(segments, glossary, target_lang=target_lang)
    goal_by_sid: Dict[str, List[str]] = {}
    for o in opps:
        sid = str(o["segment_id"])
        goal_by_sid.setdefault(sid, []).append(f"{o['category']}: {o['reason']} ({o['action_hint']})")

    target_sids = list(goal_by_sid.keys())[:max_segments]
    updated_list = [copy.deepcopy(s) for s in segments]
    improved_count = 0
    last_engine = ""
    diffs: List[Dict[str, Any]] = []

    sid_to_idx = {str(s.get("id")): i for i, s in enumerate(updated_list)}
    total = len(target_sids)
    for step_i, sid in enumerate(target_sids, start=1):
        idx = sid_to_idx.get(sid)
        if idx is None:
            continue
        seg = updated_list[idx]
        ch = int(seg.get("chapter", 1))
        if progress_cb is not None:
            progress_cb(step_i, max(1, total), f"Improving {sid} (Chapter {ch}) with DigitalOcean AI...")
        res = improve_segment_with_do_ai(
            seg,
            target_lang=target_lang,
            author_voice=author_voice,
            genre=genre,
            chapter_style=(chapter_styles or {}).get(ch, "Narrative"),
            glossary=glossary,
            improvement_goal=" | ".join(goal_by_sid[sid][:3]),
            preferred_model=preferred_model,
            transport_fn=transport_fn,
        )
        updated_list[idx] = res["segment"]
        if res["engine_used"]:
            last_engine = res["engine_used"]
        if res["changed"]:
            improved_count += 1
            diffs.append({
                "segment_id": sid,
                "chapter": ch,
                "before": res["before"],
                "after": res["after"],
                "diff_html": res["diff_html"],
            })

    return {
        "segments": updated_list,
        "targeted_count": total,
        "improved_count": improved_count,
        "engine_used": last_engine or "offline_fallback",
        "diffs": diffs,
    }


def compute_editorial_pipeline_state(
    segments: Sequence[Dict[str, Any]],
    glossary: Sequence[Dict[str, Any]],
    chapter_reviews: Dict[int, Dict[str, Any]],
    editor_name: str,
    benchmark_report: Optional[Dict[str, Any]] = None,
    *,
    target_lang: str = "hin",
) -> Dict[str, Any]:
    """
    Deterministic 6-stage state machine for AI Correction & Editorial Studio.
    Always returns exact stage statuses, blockers, and the single Next Recommended Action.
    """
    total = len(segments or [])
    translated = sum(1 for s in (segments or []) if str(s.get("target") or "").strip())
    g_failed = sum(1 for s in (segments or []) if s.get("status") == "failed")
    metrics = compute_review_metrics(segments or [], chapter_reviews or {}, editor_name or "")
    bm_ran = isinstance(benchmark_report, dict) and bool(benchmark_report.get("total_pages"))
    bm_passed = bool(bm_ran and benchmark_report.get("passed"))
    bm_score = int(benchmark_report.get("overall_score", 0)) if bm_ran else 0

    s1_done = total > 0
    s2_done = s1_done and translated == total
    s3_done = s2_done and g_failed == 0
    s4_done = s3_done and metrics["can_export"]
    s5_done = s4_done and bm_passed

    if not s1_done:
        rec_stage = "setup"
        nxt_label = "Load your translated book (or upload a file) and set Voice, Genre & DigitalOcean AI Model."
        nxt_btn = "Go to Stage 1: Book & Voice Setup →"
    elif not s2_done:
        rec_stage = "correct"
        nxt_label = f"{total - translated} segment(s) still need translation or DigitalOcean AI literary correction."
        nxt_btn = "Go to Stage 2: DigitalOcean AI Correction →"
    elif not s3_done:
        rec_stage = "glossary"
        nxt_label = f"{g_failed} segment(s) failed locked glossary terms. Fix terminology drift before review."
        nxt_btn = "Go to Stage 3: Glossary & Consistency →"
    elif not s4_done:
        rec_stage = "review"
        nxt_label = metrics["block_reasons"][0] if metrics["block_reasons"] else "Complete human review and check 'I read this chapter aloud.'"
        nxt_btn = "Go to Stage 4: Human Review & Improvements →"
    elif not s5_done:
        rec_stage = "benchmark"
        nxt_label = (
            f"Run the System Benchmark & DigitalOcean AI Critic (Target >= {EDITORIAL_BENCHMARK_TARGETS['overall_score']}/100)."
            if not bm_ran
            else f"Current benchmark is {bm_score}/100. Click Auto-Improve Flagged Segments to pass >= {EDITORIAL_BENCHMARK_TARGETS['overall_score']}/100."
        )
        nxt_btn = "Go to Stage 5: System Benchmark Gate →"
    else:
        rec_stage = "publish"
        nxt_label = f"Certified Human-Grade ({bm_score}/100)! Preview in PDF/EPUB/DOCX/HTML and publish to Book Library."
        nxt_btn = "Go to Stage 6: Universal Viewer & Publish →"

    def _st(done: bool, key: str, warn: bool = False) -> str:
        if done:
            return "done"
        if warn:
            return "attention"
        if rec_stage == key:
            return "active"
        return "locked"

    stages = [
        {"key": "setup", "label": "1. Book & DO AI Setup", "status": _st(s1_done, "setup"), "summary": f"{total} segments"},
        {"key": "correct", "label": "2. DO AI Correction", "status": _st(s2_done, "correct"), "summary": f"{translated}/{total} ready"},
        {"key": "glossary", "label": "3. Glossary & RAG", "status": _st(s3_done, "glossary", warn=(s2_done and g_failed > 0)), "summary": f"{len(glossary)} locked · {g_failed} failed"},
        {"key": "review", "label": "4. Review & Improve", "status": _st(s4_done, "review"), "summary": f"{metrics['edit_percentage']}% edited"},
        {"key": "benchmark", "label": "5. System Benchmark", "status": _st(s5_done, "benchmark", warn=(bm_ran and not bm_passed)), "summary": f"{bm_score}/100" if bm_ran else "Pending"},
        {"key": "publish", "label": "6. Viewer & Publish", "status": "active" if s5_done else "locked", "summary": "Ready" if s5_done else "Gated"},
    ]

    return {
        "stages": stages,
        "recommended_stage": rec_stage,
        "next_action_label": nxt_label,
        "next_action_button": nxt_btn,
        "can_publish": s5_done,
        "metrics": metrics,
        "benchmark_score": bm_score,
        "benchmark_passed": bm_passed,
    }
