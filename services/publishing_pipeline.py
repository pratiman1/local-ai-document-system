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

import logging
import re
import threading
import time
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

from config.language_profiles import get_language_profile
from config.languages import SUPPORTED_LANGUAGES
from services.ai_model_catalog import DEFAULT_FRONTIER_LITERARY_MODEL, FRONTIER_LITERARY_MODELS  # noqa: F401
from services.book_proofreader import ProofreadResult, proofread_pages
from services.book_quality_state import mark_not_polished, mark_polished, mark_proofread, summarize_book_quality
from services.book_style_guide import terms_for_page
from services.page_break_sentences import split_header
from services.front_matter_guard import (
    postclean_front_matter_translation,
    preclean_front_matter_source,
)

# A full page takes a frontier model longer than the 45 s that suits short local requests.
FRONTIER_TIMEOUT_SECONDS = 180.0
PROVIDER_FAILURE_LIMIT = 8


def _norm_hi_house_style(target_lang: str) -> bool:
    code = (target_lang or "").strip().lower().split("_")[0].split("-")[0]
    return code in ("hin", "hi", "hindi")


def build_publisher_transcreation_prompt(
    target_lang: str,
    *,
    source_lang: str = "eng",
    domain_profile: str = "general",
    book_bible_block: str = "",
    glossary_block: str = "",
    has_draft: bool = True,
    style: str = "",
) -> str:
    """
    Gate-0 validated Formal Publisher Register prompt (ChatGPT: 'A person's translation
    of an English textbook — Grammar: Clean, Faithful: High') across all 13 languages.
    `has_draft=False` asks for a translation straight from the source. `style` is the brief of the book's
    style guide: with it the tone follows the book, because a novel must not sound like a textbook.
    """
    profile = get_language_profile(target_lang)
    src_name = _resolve_language_name(source_lang) if source_lang else "source language"
    lang_name = profile.name or _resolve_language_name(target_lang)
    tone = "crisp, formal, authoritative" if not style else "publication-ready"
    house = "a premier academic publishing house" if not style else "a leading publishing house"
    context_rule = (
        "<previous_page_ending> and <next_page_beginning>, when given, only show the text around this page: never "
        "translate them. When the page starts or stops in the middle of a sentence, translate only the part on this "
        "page, worded so that it continues the sentence across the page break. "
    )
    calques = ", ".join(quote for label, _ in profile.common_calques for quote in re.findall(r"\('(.+)'\)", label))
    parts = [
        (
            f"You are a senior {src_name}-to-{lang_name} literary book translator for {house}, "
            f"producing final publication-ready {domain_profile} prose."
        ),
        (
            (
                "Compare <source_text> and <draft_translation> side-by-side and render the paragraph in "
                if has_draft
                else "Translate all of <source_text>. Write "
            )
            + f"{tone} published-book {lang_name} — as written by a seasoned human translator working to a publisher's style guide."
        ),
        context_rule,
        profile.grammar_checklist,
        (
            f"Take in the whole paragraph first, then say it the way a good {lang_name} author would. "
            f"Follow the thought and emphasis of {lang_name}, not the clause order of the source: split or join sentences, "
            "vary their length, and use the connecting words, verbs and idioms that the language really uses. "
            "Replace an idiom or image by one that has the same effect. Dialogue sounds spoken, and humour, irony and "
            "feeling stay as strong as in the source. Prefer living, well-known words to rare or bookish ones, unless "
            "the subject needs the technical term."
        ),
        (
            "Keep the form of the page: every heading, paragraph, list entry and table row of <source_text> stays on its "
            "own and in its place, with an empty line wherever <source_text> has one, and ' | ' stays between the cells "
            "of a table row."
        ),
        (
            "Keep sentences crisp with proper terminators (no comma-splice run-ons). "
            "Avoid stacking English introductory transitions (such as literal 'As a result, for example') "
            "and avoid mechanically repeating comparative fillers"
            + (" (such as 'अधिक' more than twice per paragraph). " if profile.code == "hin" else ". ")
            + (f"Avoid phrases that give away a machine translation: {calques}. " if calques else "")
            + "Restructure stiff word-for-word syntax naturally while keeping all scholarly terminology accurate."
        ),
        (
            "For front-matter, imprint, and TOC pages: keep standalone alphabet index headings (`A`..`Z`, `I`, `J`, `K`) "
            "as Latin letters (NEVER translate `I` as a pronoun!), use proper publishing terms for volume sets and websites, "
            "preserve broken drop-cap publisher names as clean complete names, and keep every phone number, pincode, ISBN, URL, and email verbatim."
        ),
        (
            "STRICTLY preserve 100% of facts, dates, numbers, citations, headings, and meaning. "
            "Do NOT omit, summarize, invent facts, or complete unfinished opening clauses from the previous page. "
            f"Return ONLY the final {lang_name} text — zero intro preambles, zero markdown dividers (`---`), zero XML tags. "
            "NEVER output terminology mapping notes (`X => Y`), editorial checklists, or commentary. "
            + (
                "If <draft_translation> contains stray text from another page, translate strictly from <source_text>."
                if has_draft
                else ""
            )
        ),
    ]
    if _norm_hi_house_style(target_lang) and not style:
        from services.book_bible_engine import HOUSE_STYLE_SHEET_HI
        parts.append(HOUSE_STYLE_SHEET_HI)
    if style:
        parts.append(
            f"Style guide of this book, which decides tone, register and forms of address: {style} "
            "Where it asks for a warmer or simpler voice than the grammar notes above, follow the style guide."
        )
    if book_bible_block.strip():
        parts.append(book_bible_block.strip())
    if glossary_block.strip():
        parts.append(glossary_block.strip())
    parts.append("Use every term listed in <terms> in exactly that form, adding only the case endings the sentence needs.")
    return " ".join(parts)
from services.enhance_safety_checker import EnhanceSafetyChecker
from services.local_ai_formatter import (
    _call_local_chat_completion_with_reason,
    _resolve_language_name,
    check_local_llm_health,
)
from translation.script_guard import (
    bracketed_source_terms,
    formula_code,
    has_invented_table,
    is_target_script_clean,
    source_symbols,
    without_model_notes,
    words_in_foreign_letters,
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
_CUT_OFF = "cut off"
_SMALLEST_SPLIT_CHARS = 300
_BROKEN_HYPHEN_RE = re.compile(r"([A-Za-z]{2,})-\s*\n\s*([a-z]{2,})")
_PROPER_NOUN_RE = re.compile(r"\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,}){0,3})\b")
_SPACED_PUB_YEAR_RE = re.compile(
    r"(?i)((?:published|copyright|edition|first|reprint|©)[^\n]{0,36}?)\b(19|20)\s+(\d)\s+(\d)\b"
)
_PUB_SUFFIX_WORDS = frozenset({"LLP", "LTD", "LTD.", "PRESS", "PUBLISHERS", "COMPANY", "PVT", "PVT.", "INC", "INC."})


def _rejoin_front_matter_dropcaps(lines: List[str]) -> Tuple[List[str], int]:
    """
    Rejoins stacked single-letter vertical drop-cap lines directly above partial ALL-CAPS
    corporate/publisher lines (e.g. `K\\nI\\nP\\nEYA NTERNATIONAL RESS LLP` ->
    `KEYA INTERNATIONAL PRESS LLP`).
    """
    out: List[str] = []
    repairs = 0
    i = 0
    n = len(lines)
    while i < n:
        s = lines[i].strip()
        if len(s) == 1 and "A" <= s <= "Z":
            j = i
            letters: List[str] = []
            while j < n:
                sj = lines[j].strip()
                if len(sj) == 1 and "A" <= sj <= "Z":
                    letters.append(sj)
                    j += 1
                else:
                    break
            if len(letters) >= 2 and j < n:
                target_ln = lines[j].strip()
                words = target_ln.split()
                has_pub_suffix = any(w.upper() in _PUB_SUFFIX_WORDS for w in words)
                # Ensure enough leading ALL-CAPS words to receive the stacked initials
                if has_pub_suffix and len(words) >= len(letters):
                    lead_caps = words[: len(letters)]
                    if all(w.isupper() and w.isalpha() and len(w) >= 2 for w in lead_caps):
                        rejoined_lead = [ch + w for ch, w in zip(letters, lead_caps)]
                        out.append(" ".join(rejoined_lead + words[len(letters) :]))
                        repairs += 1
                        i = j + 1
                        continue
            out.extend(lines[i:j])
            i = j
            continue
        out.append(lines[i])
        i += 1
    return out, repairs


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
    for pg_idx, pg in enumerate(page_list, start=1):
        pnum_pg = int(pg.get("page_number", pg_idx) or pg_idx)
        raw = str(pg.get("cleaned_text") or pg.get("text") or "")
        # Repair broken OCR hyphenation across line breaks
        repaired, hyp_cnt = _BROKEN_HYPHEN_RE.subn(r"\1\2", raw)
        ocr_repairs += hyp_cnt
        # Strip stray OCR symbol garbage
        repaired, garb_cnt = _OCR_GARBAGE_RE.subn(" ", repaired)
        ocr_repairs += garb_cnt
        # Repair spaced 4-digit publication years (`Published in India, 20 2 5` -> `Published in India, 2025`)
        repaired, yr_cnt = _SPACED_PUB_YEAR_RE.subn(r"\1\2\3\4", repaired)
        ocr_repairs += yr_cnt

        raw_lines = repaired.replace("\r\n", "\n").splitlines()
        if pnum_pg <= 6:
            raw_lines, dc_cnt = _rejoin_front_matter_dropcaps(raw_lines)
            ocr_repairs += dc_cnt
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
            _protected_body_line = (
                stripped.startswith(("•", "●", "▪", "-", "–", "*"))
                or bool(re.match(r"^\d+[.)]\s", stripped))
                or ("|" in stripped)
            )
            # Drop detected running header/footer (never drop bullets, numbered body lines, or table rows)
            if not _protected_body_line and idx == first_ne and norm_k in running_headers:
                headers_removed += 1
                continue
            if not _protected_body_line and idx == last_ne and norm_k in running_footers:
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

    book_text = "\n".join(str(pg.get("original_text") or pg.get("cleaned_text") or pg.get("text") or "") for pg in pages)
    small = Counter(re.findall(r"\b[a-z]{2,}\b", book_text))
    ranked = [
        {"term": term, "count": cnt}
        for term, cnt in counts.most_common(max_terms * 4)
        # A word that is as common in small letters only stood at the start of a sentence or in a title.
        if cnt >= max(1, int(min_freq)) and small[term.lower()] < cnt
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
        lines.append(f"Key Recurring Names & Historical Terms (write each in the script of the translation, spelled the same way on all pages): {top_terms}")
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

    # 4. Literal calques. Hindi has its own list, the other languages use the one in their profile.
    if lang in ("hin", "mar", "nep"):
        calque_hits = sum(1 for pat in _HINDI_CALQUE_PATTERNS if pat.search(trans))
    else:
        calque_hits = sum(1 for _label, pat in get_language_profile(lang).common_calques if re.search(pat, trans))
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
    source_lang: str = "eng",
    domain_profile: str = "general",
    book_bible_block: str = "",
    glossary_block: str = "",
) -> str:
    """Builds a bilingual, language-profile-driven Literary Copy-Editor prompt."""
    profile = get_language_profile(target_lang)
    src_name = _resolve_language_name(source_lang) if source_lang else "source language"
    lang_name = profile.name or _resolve_language_name(target_lang)
    parts = [
        (
            f"You are a senior bilingual {src_name}-to-{lang_name} book editor preparing a "
            f"{domain_profile} manuscript for commercial publication."
        ),
        (
            "Compare <source_text> and <draft_translation> side-by-side: "
            "correct mistranslations, wrong word choices, omitted clauses, and added claims "
            "so the meaning strictly matches <source_text>."
        ),
        profile.grammar_checklist,
        (
            "Translate idioms and expressions by meaning rather than word-for-word. "
            "Eliminate mechanical machine-translation stiffness and keep paragraph flow natural and readable. "
            "Keep transliteration of personal names, universities, and institutions consistent — "
            "never translate proper names as ordinary words."
        ),
        (
            "STRICTLY preserve all historical dates, numbers, statistics, citations, headings, list markers, "
            "and factual meaning. Do NOT invent information, simplify, summarize, or add commentary. "
            f"Return ONLY the polished {lang_name} translation with zero XML tags or notes."
        ),
    ]
    if _norm_hi_house_style(target_lang):
        from services.book_bible_engine import HOUSE_STYLE_SHEET_HI
        parts.append(HOUSE_STYLE_SHEET_HI)
    if book_bible_block.strip():
        parts.append(book_bible_block.strip())
    if glossary_block.strip():
        parts.append(glossary_block.strip())
    return " ".join(parts)


def _format_glossary_block(glossary: Optional[Dict[str, str]], max_terms: int = 40) -> str:
    if not glossary:
        return ""
    pairs = []
    for k, v in list(glossary.items())[:max_terms]:
        sk = str(k or "").strip()
        sv = str(v or "").strip()
        if sk and sv:
            pairs.append(f"{sk} => {sv}")
    if not pairs:
        return ""
    return "Approved Terminology (use EXACTLY): " + "; ".join(pairs) + "."


def _split_into_chunks(text: str, max_chunk_chars: int = 650) -> Tuple[List[str], str]:
    clean_pt = (text or "").strip()
    if not clean_pt:
        return [], "\n\n"
    if len(clean_pt) <= max_chunk_chars:
        return [clean_pt], "\n\n"
    for sep_pat, join_sep in ((r"\n\s*\n", "\n\n"), (r"\n", "\n"), (r"(?<=[।॥.!?۔])\s+", " ")):
        parts = [p.strip() for p in re.split(sep_pat, clean_pt) if p.strip()]
        if len(parts) > 1:
            chunks: List[str] = []
            cur = ""
            for pr in parts:
                if not cur:
                    cur = pr
                elif len(cur) + len(join_sep) + len(pr) <= max_chunk_chars:
                    cur = f"{cur}{join_sep}{pr}"
                else:
                    chunks.append(cur)
                    cur = pr
            if cur:
                chunks.append(cur)
            if len(chunks) > 1:
                return chunks, join_sep
    return [clean_pt], "\n\n"


def _align_source_target_chunks(
    orig_text: str,
    trans_text: str,
    max_chunk_chars: int = 650,
) -> Tuple[List[Tuple[str, str]], str]:
    """
    Aligns source and target paragraphs into `(src_chunk, tgt_chunk)` pairs so Pass-2
    always sees the corresponding original text alongside the draft translation.
    """
    tgt_chunks, join_sep = _split_into_chunks(trans_text, max_chunk_chars=max_chunk_chars)
    if not tgt_chunks:
        return [], "\n\n"
    clean_src = (orig_text or "").strip()
    if not clean_src:
        return [("", tc) for tc in tgt_chunks], join_sep

    src_paras = [p.strip() for p in re.split(r"\n\s*\n", clean_src) if p.strip()]
    if len(src_paras) <= 1:
        src_paras = [p.strip() for p in clean_src.splitlines() if p.strip()]
    if len(tgt_chunks) == 1:
        return [(clean_src, tgt_chunks[0])], join_sep

    # Proportional grouping preserves paragraph order even when line counts differ slightly
    if len(src_paras) >= len(tgt_chunks):
        n_src = len(src_paras)
        n_tgt = len(tgt_chunks)
        paired: List[Tuple[str, str]] = []
        for idx, tc in enumerate(tgt_chunks):
            lo = int(idx * n_src / n_tgt)
            hi = int((idx + 1) * n_src / n_tgt)
            hi = max(lo + 1, hi)
            paired.append(("\n\n".join(src_paras[lo:hi]), tc))
        return paired, join_sep

    # Fewer source paragraphs than target chunks: fall back to sentence split proportionally
    src_sents = [s.strip() for s in re.split(r"(?<=[.!?।॥۔])\s+", clean_src) if s.strip()]
    if len(src_sents) >= len(tgt_chunks):
        n_src = len(src_sents)
        n_tgt = len(tgt_chunks)
        paired_s: List[Tuple[str, str]] = []
        for idx, tc in enumerate(tgt_chunks):
            lo = int(idx * n_src / n_tgt)
            hi = max(lo + 1, int((idx + 1) * n_src / n_tgt))
            paired_s.append((" ".join(src_sents[lo:hi]), tc))
        return paired_s, join_sep

    return [(clean_src if idx == 0 else "", tc) for idx, tc in enumerate(tgt_chunks)], join_sep


def paragraph_count(text: str) -> int:
    return sum(1 for part in re.split(r"\n\s*\n", text or "") if part.strip())


def with_paragraph_breaks(source: str, translation: str) -> str:
    """The translation with empty lines between its paragraphs when it has them as single lines."""
    lines = [line.strip() for line in translation.splitlines() if line.strip()]
    wanted = paragraph_count(source)
    if wanted >= 2 and paragraph_count(translation) == 1 and len(lines) == wanted:
        return "\n\n".join(lines)
    return translation


def page_tail(text: str, max_chars: int = 240) -> str:
    clean = (text or "").strip()
    if len(clean) <= max_chars:
        return clean
    return clean[-max_chars:].lstrip()


def unfinished_page_continuation(text: str, next_text: str, max_chars: int = 240) -> str:
    """The start of the next page when `text` stops in the middle of a sentence, otherwise nothing."""
    text = _strip_standalone_folio_lines(text)
    if not text or re.search(r"[.!?।॥۔:]['\"’”)\]]*$", text):
        return ""
    return _strip_standalone_folio_lines(split_header(next_text.lstrip())[1])[:max_chars].rstrip()


def _strip_standalone_folio_lines(text: str) -> str:
    """Strips only bare leading/trailing 1-4 digit running page-number lines for safety checks."""
    t = (text or "").strip()
    t = re.sub(r"^\s*\d{1,4}\s*\n+", "", t)
    t = re.sub(r"\n+\s*\d{1,4}\s*$", "", t)
    return t.strip()


def _only_leftover_words(reason: str) -> bool:
    """True when a translated page is complete and only holds words left in other letters: it is still proofread."""
    return bool(reason) and not any(
        name in reason
        for name in (
            "wrong_script", "number_mismatch", "coverage_ratio", "safety", "failed", "missing_outcome",
            "transport_error", "empty", "parity",
        )
    ) and reason.startswith(("G1 ", "G10 "))


_QUOTED_PROMPT_PARTS = re.compile(
    r"<(previous_page_ending|next_page_beginning|terms|rejected_attempt|source_text|script_purity_correction)>"
    r"[\s\S]*?</\1>"
)
_PROMPT_TAGS = re.compile(r"</?(?:page_to_polish|draft_translation)>")


def _without_prompt_parts(answer: str) -> str:
    """
    The answer of the model without parts of the prompt that it repeated. Only the tags of the prompt are known here:
    in a book, "<" and ">" are signs such as "a < b", and everything between them is text.
    """
    return _PROMPT_TAGS.sub("", _QUOTED_PROMPT_PARTS.sub("", answer)).strip()


def run_literary_copy_editor_pass(
    pages: Sequence[Dict[str, Any]],
    *,
    target_lang: str = "hin",
    source_lang: str = "eng",
    mode: str = "smart_flagged",
    model_name: str = "",
    domain_profile: str = "general",
    book_bible_block: str = "",
    glossary: Optional[Dict[str, str]] = None,
    quality_threshold: int = 88,
    max_polish_pages: int = 80,
    base_url: Optional[str] = None,
    transport_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
    max_workers: Optional[int] = None,
    service_answers: bool = False,
    proofreader_model: str = "",
    previous_endings: Optional[Dict[int, str]] = None,
    next_beginnings: Optional[Dict[int, str]] = None,
    style: str = "",
    guide_terms: Optional[Dict[str, str]] = None,
    bible: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Scores every page for human readability and optionally runs the bilingual Pass 2
    Literary Copy-Editor comparing `<source_text>` + `<draft_translation>` side-by-side:
      - `mode="off"`           : Scores pages only (0 LLM calls, instant).
      - `mode="smart_flagged"` : Polishes ONLY pages scoring < `quality_threshold` or with calques/drops.
      - `mode="all_pages"`     : Polishes every page concurrently using sliding context tails.
    Every LLM rewrite is verified via `EnhanceSafetyChecker` + sentence parity; any failed
    or safety-rejected chunk is flagged `needs_manual_review = True` (never silently dropped).
    A page without a draft whose translation only failed the number check stays empty and gets that text as
    `rejected_text`, so that the caller can still use it when no attempt succeeds.
    A page that was due for polish but never reached the model gets `polish_status = "not_polished"`.
    With `proofreader_model`, every fully polished page is then proofread by that model.
    `service_answers` says that the AI is known to answer, so no single request is sent ahead to find out.
    `previous_endings` (page number -> text) replaces the end of the previous draft page as context.
    `next_beginnings` (page number -> text) shows how a page that stops in mid-sentence goes on.
    `style` and `guide_terms` come from the book's style guide (`book_style_guide`).
    In `publisher_transcreation` mode a page without a draft is translated straight from its source.
    `average_readability_score` is the book score: open pages lower it (see `book_quality_state`).
    """
    import contextvars
    from concurrent.futures import ThreadPoolExecutor
    from services.local_ai_formatter import resolve_ollama_parallel_workers

    norm_mode = (mode or "off").strip().lower()
    if norm_mode not in ("off", "smart_flagged", "all_pages", "publisher_transcreation"):
        norm_mode = "off"
    is_pub_trans = (norm_mode == "publisher_transcreation")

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
                if is_pub_trans and ai_sum.get("do_inference_configured"):
                    active_provider = "do_inference"
                    if not model_name:
                        model_name = DEFAULT_FRONTIER_LITERARY_MODEL
            except Exception as _rts_exc:
                from services.runtime_incident_store import record_runtime_incident
                record_runtime_incident("services.publishing_pipeline", "probe_runtime_secrets", _rts_exc, severity="debug")
        if not llm_ready:
            health = check_local_llm_health(base_url=base_url, timeout=1.0)
            llm_ready = bool(health.get("available"))
            if llm_ready:
                active_provider = "ollama"
            pulled = health.get("models") or []
            if llm_ready and pulled and (not model_name or model_name not in pulled):
                model_name = pulled[0]

    sys_prompt_no_draft = ""
    from translation.unified_glossary import resolve_unified_glossary
    active_gloss = resolve_unified_glossary(
        source_lang=source_lang,
        target_lang=target_lang,
        domain_profile=domain_profile,
        extra_glossary=glossary,
    )
    if is_pub_trans:
        sys_prompt, sys_prompt_no_draft = (
            build_publisher_transcreation_prompt(
                target_lang,
                source_lang=source_lang,
                domain_profile=domain_profile,
                book_bible_block=book_bible_block,
                has_draft=has_draft,
                style=style,
            )
            for has_draft in (True, False)
        )
    else:
        sys_prompt = build_literary_rewrite_prompt(
            target_lang,
            source_lang=source_lang,
            domain_profile=domain_profile,
            book_bible_block=book_bible_block,
            glossary_block=_format_glossary_block(glossary),
        )

    page_copies: List[Dict[str, Any]] = [dict(pg) for pg in pages]
    total_pgs = len(page_copies)
    draft_tails: List[str] = [
        page_tail(str(page_copies[i - 1].get("translated_text") or "")) if i > 0 else ""
        for i in range(total_pgs)
    ]
    if previous_endings is not None:
        draft_tails = [
            str(previous_endings.get(int(p.get("page_number") or i + 1)) or "") for i, p in enumerate(page_copies)
        ]

    from services.human_authenticity_gate import audit_page_sentence_parity
    from services.originality_audit import detect_mt_patterns

    candidate_polish_items: List[Tuple[int, int, str, str, str]] = []
    pre_scores: List[Dict[str, Any]] = []
    for i, p_copy in enumerate(page_copies):
        pn_i = int(p_copy.get("page_number") or (i + 1))
        orig = preclean_front_matter_source(str(p_copy.get("original_text") or ""), page_number=pn_i)
        trans = str(p_copy.get("translated_text") or "")
        q_before = score_human_readability(orig, trans, target_lang=target_lang)
        pre_scores.append(q_before)
        if bool(p_copy.get("is_human_locked")) or not (trans.strip() or (is_pub_trans and orig.strip())):
            continue
        if norm_mode in ("all_pages", "publisher_transcreation"):
            candidate_polish_items.append((q_before["score"], i, orig, trans, draft_tails[i]))
        else:
            calque_cnt = len(detect_mt_patterns([{"id": str(i + 1), "source": orig, "target": trans}]))
            dropped_cnt = len(audit_page_sentence_parity(orig, trans, target_lang=target_lang)["dropped_source_indices"])
            if q_before["score"] < int(quality_threshold) or calque_cnt > 0 or dropped_cnt > 0:
                priority_score = q_before["score"] - (calque_cnt * 6) - (dropped_cnt * 15)
                candidate_polish_items.append((priority_score, i, orig, trans, draft_tails[i]))
    due_for_polish = {it[1] for it in candidate_polish_items}
    if not llm_ready or norm_mode == "off":
        candidate_polish_items = []

    if norm_mode == "smart_flagged" and max_polish_pages > 0 and len(candidate_polish_items) > int(max_polish_pages):
        candidate_polish_items.sort(key=lambda it: (it[0], it[1]))
        candidate_polish_items = sorted(candidate_polish_items[: int(max_polish_pages)], key=lambda it: it[1])
    polish_jobs: List[Tuple[int, str, str, str]] = [(i, orig, trans, tail) for _ps, i, orig, trans, tail in candidate_polish_items]

    # Fan out multi-paragraph/long pages into aligned `(src_chunk, tgt_chunk)` pairs;
    # keep full front-matter/TOC/prose pages intact in publisher_transcreation mode.
    eff_chunk_chars = 3800 if is_pub_trans else 650
    chunk_tasks: List[Tuple[int, int, str, str, str]] = []
    page_raw_chunks: Dict[int, Tuple[List[Tuple[str, str]], str]] = {}
    for i, orig_i, trans_i, page_prev_tail in polish_jobs:
        if is_pub_trans and not trans_i.strip():
            source_chunks, p_sep = _split_into_chunks(orig_i, max_chunk_chars=eff_chunk_chars)
            paired_chunks = [(chunk, "") for chunk in source_chunks]
        else:
            paired_chunks, p_sep = _align_source_target_chunks(orig_i, trans_i, max_chunk_chars=eff_chunk_chars)
        if not paired_chunks:
            continue
        page_raw_chunks[i] = (paired_chunks, p_sep)
        for c_idx, (src_c, tgt_c) in enumerate(paired_chunks):
            prev_src, prev_tgt = paired_chunks[c_idx - 1]
            c_prev = page_prev_tail if c_idx == 0 else page_tail(prev_tgt or prev_src)
            chunk_tasks.append((i, c_idx, src_c, tgt_c, c_prev))

    # Circuit breaker: if the provider has not answered once and keeps failing, stop calling it.
    # Without this a dead provider costs one timeout per chunk (hours on a whole book).
    cloud_only = is_pub_trans and transport_fn is None and base_url is None and active_provider == "do_inference"
    frontier_timeout = FRONTIER_TIMEOUT_SECONDS if cloud_only else None
    breaker_lock = threading.Lock()
    breaker = {"answered": False, "failures": 0, "reason": ""}

    number_problems: Dict[int, str] = {}
    # Complete, readable translations whose only fault is a number, for pages that have no other text.
    wrong_number_texts: Dict[Tuple[int, int], str] = {}

    def _polish_one_chunk(
        task_item: Tuple[int, int, str, str, str], rejected: str = ""
    ) -> Tuple[int, int, Optional[str], str]:
        p_idx, c_idx, src_chunk, tgt_chunk, prev_tail_c = task_item
        prompt_parts: List[str] = []
        if prev_tail_c:
            prompt_parts.append(f"<previous_page_ending>\n{prev_tail_c}\n</previous_page_ending>")
        if src_chunk.strip():
            prompt_parts.append(f"<source_text>\n{src_chunk}\n</source_text>")
            if active_gloss.has_terms:
                _chunk_terms = active_gloss.find_matching_terms(src_chunk, max_terms=40)
                if _chunk_terms:
                    prompt_parts.append(f"<approved_terminology>\n{_format_glossary_block(_chunk_terms, max_terms=40)}\n</approved_terminology>")
        if is_pub_trans:
            following = str((next_beginnings or {}).get(int(page_copies[p_idx].get("page_number") or p_idx + 1)) or "")
            if following and c_idx == len(page_raw_chunks[p_idx][0]) - 1:
                prompt_parts.append(f"<next_page_beginning>\n{following}\n</next_page_beginning>")
            terms = terms_for_page(src_chunk or tgt_chunk, approved=glossary, guide_terms=guide_terms)
            if terms:
                listed = "\n".join(f"{source} => {target}" for source, target in terms.items())
                prompt_parts.append(f"<terms>\n{listed}\n</terms>")
        if tgt_chunk.strip() or not is_pub_trans:
            prompt_parts.append(f"<draft_translation>\n{tgt_chunk}\n</draft_translation>")
        if rejected:
            prompt_parts.append(f"<rejected_attempt>\nAn earlier translation of this page {rejected}\n</rejected_attempt>")
        user_prompt = "\n\n".join(prompt_parts)

        with breaker_lock:
            if not breaker["answered"] and breaker["failures"] >= PROVIDER_FAILURE_LIMIT:
                return p_idx, c_idx, None, f"ai_provider_unavailable: {breaker['reason']}"

        cand: Optional[str] = None
        last_reason = ""
        for attempt in range(3):
            cand, last_reason = _call_local_chat_completion_with_reason(
                system_prompt=sys_prompt if tgt_chunk.strip() or not is_pub_trans else sys_prompt_no_draft,
                user_prompt=user_prompt,
                model_name=model_name,
                base_url=base_url,
                temperature=0.0,
                timeout=frontier_timeout,
                transport_fn=transport_fn,
                cloud_only=cloud_only,
            )
            if cand:
                break
            low_r = (last_reason or "").lower()
            transient_tokens = ("timeout", "timed out", "429", "502", "503", "504", "rate")
            if is_pub_trans:
                transient_tokens = transient_tokens + ("offline", "empty", "connection", "reset", "eof")
            transient = any(tok in low_r for tok in transient_tokens)
            # A provider that has never answered and timed out once is not retried.
            timed_out_cold = not breaker["answered"] and ("timed out" in low_r or "timeout" in low_r)
            if not transient or timed_out_cold or attempt >= 2 or transport_fn is not None:
                break
            time.sleep((0.8 if is_pub_trans else 0.5) * (2 ** attempt))

        with breaker_lock:
            if cand or _CUT_OFF in last_reason:
                breaker["answered"] = True
            else:
                breaker["failures"] += 1
                breaker["reason"] = last_reason or "empty"

        if not cand and is_pub_trans and _CUT_OFF in last_reason and len(src_chunk) >= _SMALLEST_SPLIT_CHARS:
            # The model went on until its length limit, often in a formula read as loose signs. Half of the text
            # is another request, which mostly ends well.
            halves, join = _split_into_chunks(src_chunk, max_chunk_chars=len(src_chunk) // 2 + 1)
            if len(halves) > 1:
                parts, tail = [], prev_tail_c
                for half in halves:
                    parts.append(_polish_one_chunk((p_idx, c_idx, half, "", tail), rejected))
                    if parts[-1][2] in (None, "", "__SAFETY_REJECTED__"):
                        break
                    tail = page_tail(half)
                else:
                    reasons = dict.fromkeys(part[3] for part in parts if part[3])
                    return p_idx, c_idx, join.join(str(part[2]) for part in parts), ", ".join(reasons)
                # What was kept of a part is not the text of the page.
                wrong_number_texts.pop((p_idx, c_idx), None)

        if not cand:
            logger.warning("Pass-2 chunk failed on page_idx=%d chunk=%d: %s", p_idx, c_idx, last_reason or "empty")
            return p_idx, c_idx, None, (last_reason or "llm_empty_response")

        cleaned_cand = _without_prompt_parts(cand)
        cleaned_cand = without_model_notes(src_chunk, cleaned_cand).strip()
        pn_eff = int(page_copies[p_idx].get("page_number") or (p_idx + 1))
        cleaned_cand = postclean_front_matter_translation(
            src_chunk, cleaned_cand, target_lang=target_lang, page_number=pn_eff
        )
        if not cleaned_cand:
            return p_idx, c_idx, None, "empty_after_cleanup"

        codes = formula_code(src_chunk, cleaned_cand)
        if codes and is_pub_trans:
            if not rejected:
                return _polish_one_chunk(
                    task_item,
                    f"wrote formulas as code: {' '.join(codes[:6])}. Translate the page again. Copy every formula "
                    "with the same signs, letters and figures as in <source_text>, without LaTeX and without $.",
                )
            return p_idx, c_idx, "__SAFETY_REJECTED__", "formula_code"

        # WP2: Run strict G1+G10 reader-level script_guard on Pass-2 output (including TOC & headings);
        # retry once at temperature=0.0 if any foreign-script or unapproved Latin token slipped through.
        from translation.script_guard import enforce_segment_script_purity

        def _retry_purity_at_zero(_seg_src: str, seg_dirty: str, _zero_t: float) -> str:
            purity_prompt = (
                f"{user_prompt}\n\n"
                "<script_purity_correction>\n"
                f"Your previous output contained foreign-script or untranslated Latin characters:\n{seg_dirty}\n"
                f"Rewrite ONLY in pure native {target_lang} script (preserving numbers, URLs, emails, ISBNs, "
                "acronyms, single-letter index headings, and Ph.M./Ph.D. degrees verbatim).\n"
                "</script_purity_correction>"
            )
            r_cand, _ = _call_local_chat_completion_with_reason(
                system_prompt=sys_prompt,
                user_prompt=purity_prompt,
                model_name=model_name,
                base_url=base_url,
                temperature=0.0,
                timeout=frontier_timeout,
                transport_fn=transport_fn,
                cloud_only=cloud_only,
            )
            if not r_cand:
                return ""
            rc = without_model_notes(src_chunk, _without_prompt_parts(r_cand)).strip()
            return postclean_front_matter_translation(src_chunk, rc, target_lang=target_lang, page_number=pn_eff)

        if not is_pub_trans or is_target_script_clean(cleaned_cand, target_lang):
            purity_res = enforce_segment_script_purity(
                source_text=src_chunk,
                translated_text=cleaned_cand,
                target_lang=target_lang,
                retry_fn=_retry_purity_at_zero,
                # Units, symbols and original terms in brackets are right, so they need no second attempt.
                extra_latin_allow=source_symbols(src_chunk) | bracketed_source_terms(src_chunk, cleaned_cand),
            )
            cleaned_cand = str(purity_res["text"] or cleaned_cand).strip()
            purity_flagged_reason = str(purity_res["reason"] or "") if purity_res.get("needs_manual_review") else ""
            purity_retried = bool(purity_res.get("retried"))
        else:
            purity_flagged_reason = "wrong_script"
            purity_retried = False

        # Phase 20: Deterministic post-Pass-2 glossary enforcement so LLM drift is always repaired.
        if active_gloss.has_terms and not bool(page_copies[p_idx].get("is_human_locked")):
            cleaned_cand, _ = active_gloss.enforce_deterministic(
                src_chunk,
                cleaned_cand,
                is_human_locked=bool(page_copies[p_idx].get("is_human_locked")),
            )

        if is_pub_trans and src_chunk.strip():
            safety_ref = _strip_standalone_folio_lines(src_chunk)
            safety_enh = _strip_standalone_folio_lines(cleaned_cand)
        else:
            safety_ref = tgt_chunk
            safety_enh = cleaned_cand
        c_safety = EnhanceSafetyChecker.check_safety(
            source_text=src_chunk or tgt_chunk,
            current_text=safety_ref,
            enhanced_text=safety_enh,
            target_lang=target_lang,
        )
        if is_pub_trans:
            # In publisher_transcreation mode allow natural human sentence merging/splitting
            # and restoring numbers from precleaned English `<source_text>`; reject dropped or
            # invented numbers, safety failures, and word-count ratio outside [0.55, 2.0].
            number_flags = [
                f for f in c_safety.get("flags", []) if "Number mismatch" in f or "Unmatched new numbers" in f
            ]
            c_num_bad = bool(number_flags)
            base_wc = max(1, len((src_chunk or tgt_chunk).split()))
            cand_wc = len(cleaned_cand.split())
            cov_ratio = cand_wc / float(base_wc)
            c_cov_bad = (base_wc >= 15) and (cov_ratio < 0.55 or cov_ratio > 2.0)
            if not is_target_script_clean(cleaned_cand, target_lang):
                return p_idx, c_idx, "__SAFETY_REJECTED__", "wrong_script"
            foreign = words_in_foreign_letters(src_chunk, cleaned_cand, target_lang)
            if foreign and not rejected and not purity_retried:
                again = _polish_one_chunk(
                    task_item,
                    f"had words in the letters of another language: {', '.join(foreign[:10])}. Translate the page again "
                    "and write those words in the target language.",
                )
                if again[2] and again[2] != "__SAFETY_REJECTED__":
                    return again
            if has_invented_table(src_chunk, cleaned_cand):
                if not rejected:
                    again = _polish_one_chunk(
                        task_item,
                        "wrote a Markdown table. Translate the page again. Write each table row of <source_text> as one "
                        "line of its own with the same cells in the same order, and add no lines such as |---|---|.",
                    )
                    if again[2] and again[2] != "__SAFETY_REJECTED__":
                        return again
                purity_flagged_reason = "invented_table"
            cleaned_cand = with_paragraph_breaks(src_chunk, cleaned_cand)
            wanted, kept = paragraph_count(src_chunk), paragraph_count(cleaned_cand)
            if wanted >= 3 and kept < 0.7 * wanted and not rejected and not c_num_bad and not c_cov_bad:
                again = _polish_one_chunk(
                    task_item,
                    f"ran paragraphs together: {kept} instead of {wanted}. Translate the page again. Keep every heading, "
                    "paragraph and table row of <source_text> on its own, with an empty line between them.",
                )
                if again[2] and again[2] != "__SAFETY_REJECTED__" and paragraph_count(again[2]) > kept:
                    return again
            if c_safety.get("is_valid") and not c_num_bad and not c_cov_bad:
                return p_idx, c_idx, cleaned_cand, purity_flagged_reason
            if c_num_bad and not c_cov_bad:
                if c_safety.get("is_valid"):
                    wrong_number_texts[(p_idx, c_idx)] = cleaned_cand
                if not rejected:
                    return _polish_one_chunk(
                        task_item,
                        f"failed the number check. {'; '.join(number_flags)}. Translate the page again. Keep each number "
                        "that <source_text> writes in digits in digits, and add no other digits.",
                    )
                number_problems[p_idx] = "; ".join(number_flags)
            rej_reason = "coverage_ratio_out_of_bounds" if c_cov_bad else ("number_mismatch" if c_num_bad else "safety_check_rejected")
            return p_idx, c_idx, "__SAFETY_REJECTED__", rej_reason

        c_num_bad = any("Number mismatch" in f for f in c_safety.get("flags", []))

        parity_ref = src_chunk if src_chunk.strip() else tgt_chunk
        c_parity_bad = bool(
            audit_page_sentence_parity(parity_ref, cleaned_cand, target_lang=target_lang)["dropped_source_indices"]
        )
        if c_safety.get("is_valid") and not c_num_bad and not c_parity_bad:
            return p_idx, c_idx, cleaned_cand, purity_flagged_reason
        rej_reason = "sentence_parity_drop" if c_parity_bad else ("number_mismatch" if c_num_bad else "safety_check_rejected")
        return p_idx, c_idx, "__SAFETY_REJECTED__", rej_reason

    polish_results: Dict[int, Tuple[Optional[str], bool, str]] = {}
    if chunk_tasks:
        scheduled_chunks = sorted(chunk_tasks, key=lambda tk: -len(tk[3]))
        default_w = 10 if is_pub_trans else resolve_ollama_parallel_workers(max_workers)
        eff_max_w = int(max_workers) if (max_workers is not None and max_workers > 0) else default_w
        workers = min(len(scheduled_chunks), max(1, eff_max_w))
        chunk_outcomes: Dict[Tuple[int, int], Tuple[Optional[str], str]] = {}
        if not service_answers:
            # Probe with one chunk first: if nothing answers, do not queue the rest behind the same timeout.
            first, scheduled_chunks = scheduled_chunks[0], scheduled_chunks[1:]
            pi, ci, c_out, c_rsn = _polish_one_chunk(first)
            chunk_outcomes[(pi, ci)] = (c_out, c_rsn)
            if not breaker["answered"]:
                breaker["failures"] = PROVIDER_FAILURE_LIMIT

        if workers <= 1:
            for tk in scheduled_chunks:
                pi, ci, c_out, c_rsn = _polish_one_chunk(tk)
                chunk_outcomes[(pi, ci)] = (c_out, c_rsn)
        else:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="phase6-polish") as pool:
                futs = [pool.submit(contextvars.copy_context().run, _polish_one_chunk, tk) for tk in scheduled_chunks]
                for fut in futs:
                    pi, ci, c_out, c_rsn = fut.result()
                    chunk_outcomes[(pi, ci)] = (c_out, c_rsn)

        for i, orig_i, trans_i, _ in polish_jobs:
            raw_cs, join_sep = page_raw_chunks.get(i) or ([], "\n\n")
            if not raw_cs:
                continue
            rebuilt_cs: List[str] = []
            complete_cs: List[str] = []
            any_polished_c = False
            any_rejected_c = False
            fail_reasons: List[str] = []
            for c_idx, (_orig_src_c, orig_tgt_c) in enumerate(raw_cs):
                out_c, rsn_c = chunk_outcomes.get((i, c_idx), (None, "missing_outcome"))
                accepted = out_c if out_c != "__SAFETY_REJECTED__" else None
                complete_cs.append(accepted or orig_tgt_c or wrong_number_texts.get((i, c_idx), ""))
                if out_c == "__SAFETY_REJECTED__":
                    any_rejected_c = True
                    fail_reasons.append(rsn_c or "safety_rejected")
                    rebuilt_cs.append(orig_tgt_c)
                elif out_c:
                    any_polished_c = True
                    rebuilt_cs.append(out_c)
                    # Leftover words are marked when the PDF is made; a wrong table can only be seen here.
                    if rsn_c == "invented_table":
                        fail_reasons.append(rsn_c)
                else:
                    fail_reasons.append(rsn_c or "llm_failed")
                    rebuilt_cs.append(orig_tgt_c)
            reason_summary = ", ".join(dict.fromkeys(r for r in fail_reasons if r))
            if not trans_i.strip() and all(c.strip() for c in complete_cs):
                page_copies[i]["rejected_text"] = join_sep.join(complete_cs).strip()
            if not any_polished_c:
                polish_results[i] = (None, any_rejected_c, reason_summary)
                continue
            merged_cand = join_sep.join(rebuilt_cs).strip()
            if is_pub_trans and orig_i.strip():
                page_safety_ref = _strip_standalone_folio_lines(orig_i)
                page_safety_enh = _strip_standalone_folio_lines(merged_cand)
            else:
                page_safety_ref = trans_i
                page_safety_enh = merged_cand
            safety = EnhanceSafetyChecker.check_safety(
                source_text=page_safety_ref if is_pub_trans else _strip_standalone_folio_lines(orig_i),
                current_text=page_safety_ref,
                enhanced_text=page_safety_enh,
                target_lang=target_lang,
            )
            num_corrupted = any(
                ("Number mismatch" in f or "Unmatched new numbers" in f) for f in safety.get("flags", [])
            )
            if safety.get("is_valid") and not num_corrupted and merged_cand:
                polish_results[i] = (merged_cand, any_rejected_c, reason_summary)
            else:
                if not safety.get("is_valid"):
                    page_copies[i].pop("rejected_text", None)
                polish_results[i] = (None, True, "page_safety_or_number_mismatch")

    def _ask_proofreader(system_prompt: str, user_prompt: str) -> Tuple[Optional[str], str]:
        return _call_local_chat_completion_with_reason(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model_name=proofreader_model,
            base_url=base_url,
            temperature=0.0,
            timeout=frontier_timeout,
            transport_fn=transport_fn,
            cloud_only=cloud_only,
        )

    proofread: Dict[int, ProofreadResult] = {}
    if proofreader_model:
        proofread = proofread_pages(
            {
                i: (str(page_copies[i].get("original_text") or ""), text)
                for i, (text, _rejected, reason) in polish_results.items()
                if text and (reason in ("", "invented_table") or _only_leftover_words(reason))
            },
            target_lang=target_lang,
            ask=_ask_proofreader,
            glossary=glossary,
            guide_terms=guide_terms,
            max_workers=max_workers or 10,
        )

    out_pages: List[Dict[str, Any]] = []
    polished_count = 0
    safety_rejected_count = 0
    manual_review_needed_pages: List[int] = []

    for i, p_copy in enumerate(page_copies):
        orig = str(p_copy.get("original_text") or "")
        trans = str(p_copy.get("translated_text") or "")
        if i in polish_results:
            acc_txt, was_rej, rsn_txt = polish_results[i]
            if acc_txt and not rsn_txt:
                p_copy.pop("rejected_text", None)
            if acc_txt:
                trans = acc_txt
                p_copy["translated_text"] = trans
                p_copy["literary_polished"] = True
                polished_count += 1
            elif was_rej:
                safety_rejected_count += 1
            if rsn_txt and not p_copy.get("is_human_locked"):
                p_copy["needs_manual_review"] = True
                p_copy["manual_review_reason"] = rsn_txt
                p_copy["polish_status"] = "partly_polished" if acc_txt else "not_polished"
                if i in number_problems:
                    p_copy["number_problem"] = number_problems[i]
                if acc_txt and i in proofread:
                    trans = proofread[i].text
                    p_copy["translated_text"] = trans
                manual_review_needed_pages.append(int(p_copy.get("page_number", i + 1)))
            elif acc_txt:
                mark_polished(p_copy)
                if i in proofread:
                    trans = proofread[i].text
                    p_copy["translated_text"] = trans
                    mark_proofread(p_copy, proofread[i])
                    if p_copy.get("needs_manual_review"):
                        manual_review_needed_pages.append(int(p_copy.get("page_number", i + 1)))
            q_after = score_human_readability(orig, trans, target_lang=target_lang)
        else:
            if i in due_for_polish:
                mark_not_polished(p_copy)
            elif p_copy.get("polish_status") == "not_polished":
                p_copy.pop("polish_status")  # an earlier run wanted to polish it, this one does not
            q_after = pre_scores[i]
        if norm_mode != "off" and not p_copy.get("is_human_locked") and trans.strip():
            cleaned_final = postclean_front_matter_translation(
                orig,
                trans,
                target_lang=target_lang,
                page_number=int(p_copy.get("page_number") or (i + 1)),
            )
            if bible is not None:
                from services.book_bible_engine import enforce_book_bible_and_honorifics

                enf_b = enforce_book_bible_and_honorifics(
                    source_text=orig,
                    translated_text=cleaned_final,
                    bible=bible,
                    is_human_locked=bool(p_copy.get("is_human_locked")),
                )
                cleaned_final = str(enf_b["text"] or cleaned_final)
                p_copy["bible_provisional"] = bool(enf_b.get("provisional", False))
                if enf_b.get("fuzzy_flags"):
                    p_copy["bible_fuzzy_flags"] = enf_b["fuzzy_flags"]
            if cleaned_final != trans:
                trans = cleaned_final
                p_copy["translated_text"] = trans
                q_after = score_human_readability(orig, trans, target_lang=target_lang)
        foreign = [] if p_copy.get("is_human_locked") else words_in_foreign_letters(orig, trans, target_lang)
        p_copy.pop("foreign_words", None)
        if foreign:
            p_copy["foreign_words"] = foreign[:10]
            p_copy["needs_manual_review"] = True
            p_copy["manual_review_reason"] = "foreign_letters"
            manual_review_needed_pages.append(int(p_copy.get("page_number", i + 1)))
        p_copy["readability_score"] = q_after["score"]
        p_copy["readability_grade"] = q_after["grade"]
        p_copy["readability_flags"] = q_after["flags"]
        out_pages.append(p_copy)

    book_quality = summarize_book_quality(out_pages)
    human_review_pages = sorted(
        set(
            int(p.get("page_number", idx + 1))
            for idx, p in enumerate(out_pages)
            if int(p.get("readability_score", 100)) < int(quality_threshold)
        )
        | set(manual_review_needed_pages)
        | set(book_quality["open_pages"])
    )
    return {
        "pages": out_pages,
        "average_readability_score": book_quality["book_score"],
        "text_readability_score": book_quality["text_score"],
        "book_quality": book_quality,
        "polished_pages": polished_count,
        "proofread_pages": sum(1 for r in proofread.values() if r.done),
        "proofread_corrections": sum(len(r.corrections) for r in proofread.values()),
        "flagged_pages": len(human_review_pages),
        "safety_rejected": safety_rejected_count,
        "mode_used": norm_mode,
        "llm_available": llm_ready,
        "active_provider": active_provider,
        "human_review_recommended": bool(human_review_pages or (norm_mode != "off" and not llm_ready)),
        "human_review_pages": human_review_pages,
        "manual_review_needed_pages": sorted(set(manual_review_needed_pages)),
    }


def apply_polish_result_to_payload(payload: Dict[str, Any], polish_result: Dict[str, Any]) -> None:
    """Puts the pages of a later polish pass, and the score that belongs to them, into a saved book."""
    payload["pages"] = polish_result["pages"]
    payload["publishing_quality"] = {
        **(payload.get("publishing_quality") or {}),
        **{
            key: polish_result[key]
            for key in (
                "average_readability_score", "text_readability_score", "polished_pages", "flagged_pages",
                "proofread_pages", "proofread_corrections", "stronger_model_pages", "ai_cost_inr", "ai_cost_limit_inr",
            )
            if key in polish_result
        },
    }
    payload["step_human_polished"] = polish_result["book_quality"]["is_ready"]
