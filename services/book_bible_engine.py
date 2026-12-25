"""
services/book_bible_engine.py
-----------------------------
WP3: Entry- & Paragraph-Boundary Chunker, Central Hindi Directorate (2024) + CSTT
Book Bible Extractor (`bible/<book_id>.json`), House Style Sheet, and Post-Pass-2
Bible + Biographical Honorific Enforcer.

Guarantees:
1. Entry- & paragraph-level chunking (`build_entry_Aware_chunks` / `build_entry_aware_chunks`):
   - NEVER chunks by page boundary and NEVER splits a sentence across chunks.
   - Stitches mid-sentence page breaks into one continuous paragraph before chunking.
   - Injects ONLY the bible entries that actually occur in that chunk, plus a short
     running summary of the entry and the previous 2-3 source/target sentence pairs.
2. Whole-book Book Bible generation (`extract_and_propose_book_bible`):
   - Extracts persons, organisations, places, academic degrees (`Ph.M., Ph.D., M.S.W., LL.D.`),
     and CSTT social-science terminology across the whole English book.
   - Normalises Hindi renderings to Central Hindi Directorate (2024) rules (`ऑ` for English
     half-open 'o', nukta only for foreign sounds, zero word-final halant, anusvara normalisation).
   - Writes `bible/<book_id>.json` with `status: "proposed"` (`provisional_until_locked: True`
     until human editor sets `status: "locked"`).
3. Post-Pass-2 Bible & Honorific Enforcer (`enforce_book_bible_and_honorifics`):
   - Replaces exact orthographic/terminology variant matches automatically using true Devanagari
     grapheme/matra boundaries (never corrupting longer words), flags fuzzy matches, enforces
     biographical plural honorifics (`वे/उन्होंने/उन्हें` instead of `उसने/उसको` outside quotes),
     and NEVER touches `is_human_locked` segments.

100% pure-Python — zero PySide6 and zero `ui/` or `streamlit` imports.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

HOUSE_STYLE_SHEET_HI: str = (
    "KLINGUA House Style Sheet (Hindi Published Book Standard): "
    "1) Register: crisp, formal, authoritative literary/academic Hindi (राजभाषा/साहित्यिक मानक हिंदी). "
    "2) Honorifics: always use respectful plural third-person pronouns and verb agreement (वे/उन्होंने, उन्हें, उनके, थीं/थे) "
    "for biographical, historical, and scholarly subjects — NEVER use informal singular उसने or उसको outside direct quotations. "
    "3) Numerals & Literals: keep international Arabic numerals (0-9), dates, percentages, ISBNs, URLs, emails, and academic degrees "
    "(Ph.M., Ph.D., M.S.W., LL.D.) verbatim. "
    "4) Punctuation & Danda: terminate declarative Hindi sentences with purna viram (।), never an ASCII period (.), while keeping "
    "periods inside abbreviations (डॉ., प्रो., यू.एस., डी.सी., Ph.M., Ph.D.). "
    "5) Orthography (Central Hindi Directorate 2024): use चंद्र (ऑ/ॉ) for English half-open 'o' (एबॉट, कॉलेज, रॉकफ़ोर्ड), "
    "use nukta (क़, ख़, ग़, ज़, फ़) strictly for foreign sounds, avoid word-final halant (्), use standard anusvara (ं), "
    "and balance opening/closing quotation marks (“…” or \"…\")."
)

# Official Commission for Scientific & Technical Terminology (CSTT — shabd.education.gov.in) Social Sciences terms
CSTT_SOCIAL_SCIENCE_TERMS: Dict[str, Tuple[str, List[str]]] = {
    "social work": ("सामाजिक कार्य", ["समाज सेवा"]),
    "social worker": ("सामाजिक कार्यकर्ता", ["समाजसेवक", "समाज सेविका", "समाज सेवक", "सामाजिक सेविका"]),
    "child welfare": ("बाल कल्याण", []),
    "settlement house": ("सेटलमेंट हाउस", ["बस्ती-गृह", "बस्ती गृह"]),
    "child labour": ("बाल श्रम", ["बाल मजदूरी"]),
    "juvenile delinquency": ("किशोर अपराध", ["बाल अपराध"]),
    "public welfare": ("लोक कल्याण", []),
    "political science": ("राजनीति विज्ञान", ["राजनीति शास्त्र"]),
    "social reform": ("सामाजिक सुधार", []),
    "social reformer": ("समाज सुधारक", []),
    "social security": ("सामाजिक सुरक्षा", []),
    "case management": ("केस प्रबंधन", []),
    "community organizing": ("सामुदायिक संगठन", []),
    "higher education": ("उच्च शिक्षा", []),
    "graduate school": ("स्नातकोत्तर विद्यालय", ["स्नातक विद्यालय"]),
    "correspondence courses": ("पत्राचार पाठ्यक्रम", []),
    "world peace": ("विश्व शांति", []),
    "public health": ("लोक स्वास्थ्य", []),
}

ACADEMIC_DEGREE_TABLE: Dict[str, List[str]] = {
    "Ph.M.": ["पी.एम.", "पीएच.एम.", "पीएच. एम.", "पी.एच.एम."],
    "Ph.D.": ["पीएच.डी.", "पी.एच.डी.", "पीएचडी", "पीएच. डी."],
    "M.S.W.": ["एम.एस.डब्ल्यू.", "एमएसडब्ल्यू"],
    "LL.D.": ["एल.एल.डी.", "एलएल.डी."],
}

_CHD_KNOWN_PROPER_RENDERINGS: Dict[str, Tuple[str, str, List[str]]] = {
    "Abbott": ("एबॉट", "person", ["ऐबट", "एबट", "ऐबॉट"]),
    "Grace Abbott": ("ग्रेस एबॉट", "person", ["ग्रेस ऐबट", "ग्रेस एबट"]),
    "Edith Abbott": ("एडिथ एबॉट", "person", ["एडिथ ऐबट", "इदिथ ऐबट"]),
    "Addams": ("एडम्स", "person", ["ऐडम्स"]),
    "Jane Addams": ("जेन एडम्स", "person", ["जेन ऐडम्स"]),
    "Abramovitz": ("अब्रामोविट्ज़", "person", ["अब्रामोवित्ज़", "अब्रामोविट्ज"]),
    "Mimi Abramovitz": ("मिमी अब्रामोविट्ज़", "person", ["मिमी अब्रामोवित्ज़"]),
    "Breckinridge": ("ब्रेकिनरिज", "person", ["ब्रेकनरिज"]),
    "Sophonisba Breckinridge": ("सोफ़ोनिस्बा ब्रेकिनरिज", "person", ["सोफोनिस्बा ब्रेकिनरिज"]),
    "Rockford": ("रॉकफ़ोर्ड", "place", ["रॉकफ़र्ड", "रॉकफोर्ड", "रॉकफर्ड"]),
    "Hull House": ("हल हाउस", "organisation", ["हुल हाउस"]),
    "Toynbee Hall": ("टॉयनबी हॉल", "organisation", ["टॉयनबी हाल"]),
    "Chicago": ("शिकागो", "place", []),
    "Nebraska": ("नेब्रास्का", "place", []),
    "Grand Island": ("ग्रैंड आइलैंड", "place", []),
    "University of Chicago": ("शिकागो विश्वविद्यालय", "organisation", []),
}

_ORG_KEYWORDS = frozenset({
    "University", "College", "School", "Institute", "Association", "League",
    "Bureau", "Administration", "Hall", "House", "Society", "Seminary", "Committee",
    "Commission", "Press", "Foundation", "Federation", "Council", "Centre", "Center",
})
_PLACE_KEYWORDS = frozenset({
    "Chicago", "Nebraska", "Illinois", "London", "Massachusetts", "Connecticut",
    "Omaha", "Cedarville", "Freeport", "Rockford", "Madrid", "Europe", "Washington",
    "New Haven", "Grand Island", "India", "Jaipur", "New Delhi", "United States",
})
_STOP_TITLE_WORDS = frozenset({
    "The", "This", "That", "These", "Those", "In", "On", "At", "By", "For", "From",
    "With", "During", "After", "Before", "While", "When", "Where", "However", "Although",
    "Meanwhile", "Then", "Volume", "Chapter", "Contents", "Preface", "Biography",
    "Education", "Career", "Organisation", "Organization", "Early Life", "Index",
    "Bibliography", "All Rights Reserved", "First",
})

_QUOTE_SPAN_RE = re.compile(r"[\"\u201c\u2018'][^\"\u201d\u2019']{1,260}[\"\u201d\u2019']")
_EN_TERM_PUNCT_RE = re.compile(r"[.?!][\"\u201d\u2019')\]]*\s*$")
_ENTRY_HEADING_RE = re.compile(r"^[A-Z][A-Za-z.'\-]+(?:\s+[A-Z][A-Za-z.'\-]+){1,3}$")
_SUBHEADING_STOPLIST = frozenset({
    "Early Life", "Life and Education", "Awards and Honours", "Awards and Honors",
    "Religion and Religious Motives", "Deciding to Begin a Settlement House",
    "Hull House", "Social Work", "Table of Contents",
})


def apply_chd_2024_orthography(hindi_text: str) -> str:
    """
    Normalises a proposed Hindi Devanagari rendering according to Central Hindi Directorate (2024):
      1. NFC Unicode composition.
      2. Strip spurious word-final halant (`्`) on adapted proper nouns/loanwords.
      3. Normalise homorganic nasal+halant clusters before stops to standard anusvara (`ं`) where standard.
    """
    out = unicodedata.normalize("NFC", (hindi_text or "").strip())
    if not out or not re.search(r"[\u0900-\u097F]", out):
        return out
    # Rule: No word-final virama/halant (`\u094d`) at end of Hindi words
    out = re.sub(r"\u094d(?=$|[\s,.;:।॥?!)\]])", "", out)
    # Normalise panchamakshar + virama to anusvara (`ं`) for modern CHD standard consistency
    out = re.sub(r"ङ\u094d(?=[कखगघ])", "ं", out)
    out = re.sub(r"ञ\u094d(?=[चछजझ])", "ं", out)
    out = re.sub(r"ण\u094d(?=[टठडढ])", "ं", out)
    return unicodedata.normalize("NFC", out).strip()


def _is_entry_heading(para: str) -> bool:
    s = " ".join((para or "").split()).strip()
    if not s or len(s) > 52 or s in _STOP_TITLE_WORDS or s in _SUBHEADING_STOPLIST:
        return False
    if any(ch in s for ch in ".:;!?•0123456789") and not re.search(r"\b[A-Z]\.\s*[A-Z]", s):
        return False
    if not _ENTRY_HEADING_RE.match(s):
        return False
    words = s.split()
    if any(w in _ORG_KEYWORDS for w in words):
        return False
    return 2 <= len(words) <= 4


def _split_clean_sentences(text: str) -> List[str]:
    """Splits a paragraph into complete sentences without breaking abbreviations (`Ph.M.`, `Ph.D.`, `U.S.`, `Dr.`)."""
    protected = (text or "").strip()
    if not protected:
        return []
    abbr_pat = re.compile(
        r"\b(?:Ph\.M\.|Ph\.D\.|M\.S\.W\.|LL\.D\.|B\.A\.|M\.A\.|U\.S\.|U\.K\.|D\.C\.|Dr\.|Prof\.|Rev\.|Mr\.|Mrs\.|Ms\.|Lt\.|Gov\.|Vols?\.|[A-Z]\.)"
    )
    vault: Dict[str, str] = {}

    def _mask_ab(m: re.Match[str]) -> str:
        k = f"__AB{len(vault)}__"
        vault[k] = m.group(0)
        return k

    tmp = abbr_pat.sub(_mask_ab, protected)
    raw_sents = [s.strip() for s in re.split(r"(?<=[.?!।॥])\s+", tmp) if s.strip()]
    out: List[str] = []
    for rs in raw_sents:
        for k, v in vault.items():
            rs = rs.replace(k, v)
        out.append(rs)
    return out


def match_bible_entries_in_chunk(chunk_source_text: str, bible: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Returns ONLY the Book Bible entries whose English `source` term occurs in `chunk_source_text`."""
    if not bible or not (chunk_source_text or "").strip():
        return []
    matched: List[Dict[str, Any]] = []
    src = chunk_source_text
    for ent in bible.get("entries") or []:
        st = str(ent.get("source") or "").strip()
        canon = str(ent.get("canonical") or "").strip()
        if not st or not canon:
            continue
        escaped = re.escape(st)
        # Handle dotted degrees (`Ph.M.`) as well as regular words/phrases (with optional plural `s`)
        if st.endswith("."):
            pat = re.compile(rf"(?<![A-Za-z]){escaped}", re.IGNORECASE)
        else:
            pat = re.compile(rf"(?<![A-Za-z]){escaped}s?(?![A-Za-z])", re.IGNORECASE)
        if pat.search(src):
            matched.append({"source": st, "canonical": canon, "category": ent.get("category", "term")})
    return matched


def build_entry_aware_chunks(
    pages: Sequence[Dict[str, Any]],
    *,
    bible: Optional[Dict[str, Any]] = None,
    max_chunk_chars: int = 1400,
    prior_sentence_pairs: Optional[Sequence[Tuple[str, str]]] = None,
) -> List[Dict[str, Any]]:
    """
    Chunks a book across page boundaries strictly by **entry and paragraph boundaries**
    (never by page, and never splitting a sentence across chunks):
      1. Stitches mid-sentence paragraphs split across a page boundary (`p_i` -> `p_{i+1}`).
      2. Groups paragraphs under their active entry heading (`entry_title`).
      3. Packs complete paragraphs (or complete sentences if a single paragraph exceeds
         `max_chunk_chars`) into chunks without ever crossing an entry boundary.
      4. Injects per-chunk:
         - `injected_bible_entries`: ONLY the bible entries occurring in that chunk
         - `entry_summary`: concise running summary of the current entry
         - `previous_sentence_pairs`: rolling last 2-3 `(source_sent, target_sent)` pairs
    """
    # Step 1: Collect ordered paragraphs across pages, stitching mid-sentence cross-page breaks
    raw_paras: List[Tuple[int, str, str]] = []  # (origin_page, source_para, existing_target_para)
    for idx, pg in enumerate(pages or []):
        pnum = int(pg.get("page_number") or (idx + 1))
        s_txt = str(pg.get("original_text") or pg.get("source_text") or pg.get("cleaned_text") or pg.get("text") or "").strip()
        t_txt = str(pg.get("translated_text") or "").strip()
        if not s_txt:
            continue
        s_blocks = [b.strip() for b in re.split(r"\n\s*\n", s_txt.replace("\r\n", "\n")) if b.strip()]
        t_blocks = [b.strip() for b in re.split(r"\n\s*\n", t_txt.replace("\r\n", "\n")) if b.strip()] if t_txt else []
        for b_i, sb in enumerate(s_blocks):
            tb = t_blocks[b_i] if len(t_blocks) == len(s_blocks) else ""
            if (
                raw_paras
                and b_i == 0
                and not _is_entry_heading(sb)
                and not _is_entry_heading(raw_paras[-1][1])
                and not _EN_TERM_PUNCT_RE.search(raw_paras[-1][1])
                and (sb[0].islower() or raw_paras[-1][1].endswith((",", "—", "-", "and", "or", "of", "the", "a", "an", "to", "in")))
            ):
                prev_pg, prev_s, prev_t = raw_paras[-1]
                stitched_s = f"{prev_s.rstrip()} {sb.lstrip()}".strip()
                stitched_t = f"{prev_t.rstrip()} {tb.lstrip()}".strip() if (prev_t or tb) else ""
                raw_paras[-1] = (prev_pg, stitched_s, stitched_t)
            else:
                raw_paras.append((pnum, sb, tb))

    # Step 2: Segment paragraphs into entries and pack chunks cleanly
    chunks: List[Dict[str, Any]] = []
    current_entry = "Front Matter / General"
    entry_opening_sentence = ""
    rolling_pairs: List[Tuple[str, str]] = list(prior_sentence_pairs or [])[-3:]

    buf_paras: List[str] = []
    buf_t_paras: List[str] = []
    buf_pages: List[int] = []

    def _flush_buffer() -> None:
        nonlocal buf_paras, buf_t_paras, buf_pages, rolling_pairs
        if not buf_paras:
            return
        chunk_src = "\n\n".join(buf_paras).strip()
        chunk_tgt = "\n\n".join(p for p in buf_t_paras if p).strip()
        matched_bible = match_bible_entries_in_chunk(chunk_src, bible)
        summary_str = (
            f"Entry: {current_entry} — {entry_opening_sentence}"
            if entry_opening_sentence
            else f"Entry: {current_entry}"
        )
        chunks.append({
            "chunk_id": f"entry_chunk_{len(chunks) + 1:04d}",
            "entry_title": current_entry,
            "page_numbers": sorted(set(buf_pages)),
            "source_text": chunk_src,
            "draft_target_text": chunk_tgt,
            "injected_bible_entries": matched_bible,
            "entry_summary": summary_str[:260],
            "previous_sentence_pairs": list(rolling_pairs[-3:]),
        })
        s_sents = _split_clean_sentences(chunk_src)
        t_sents = _split_clean_sentences(chunk_tgt) if chunk_tgt else []
        for idx_s, ss in enumerate(s_sents[-3:]):
            ts = t_sents[idx_s] if idx_s < len(t_sents) else ""
            rolling_pairs.append((ss, ts))
        rolling_pairs = rolling_pairs[-3:]
        buf_paras = []
        buf_t_paras = []
        buf_pages = []

    for pnum, sp, tp in raw_paras:
        if _is_entry_heading(sp):
            _flush_buffer()
            current_entry = " ".join(sp.split())
            entry_opening_sentence = ""
            buf_paras.append(sp)
            buf_t_paras.append(tp)
            buf_pages.append(pnum)
            continue

        if not entry_opening_sentence:
            first_sents = _split_clean_sentences(sp)
            if first_sents:
                entry_opening_sentence = first_sents[0][:180]

        if len(sp) > max_chunk_chars:
            _flush_buffer()
            # Oversized single paragraph: pack complete sentences (NEVER split mid-sentence!)
            sents = _split_clean_sentences(sp)
            cur_s_grp: List[str] = []
            for s_item in sents:
                cand_len = sum(len(x) for x in cur_s_grp) + len(cur_s_grp) + len(s_item)
                if cur_s_grp and cand_len > max_chunk_chars:
                    buf_paras = [" ".join(cur_s_grp)]
                    buf_t_paras = [""]
                    buf_pages = [pnum]
                    _flush_buffer()
                    cur_s_grp = [s_item]
                else:
                    cur_s_grp.append(s_item)
            if cur_s_grp:
                buf_paras = [" ".join(cur_s_grp)]
                buf_t_paras = [tp]
                buf_pages = [pnum]
                _flush_buffer()
            continue

        cur_len = sum(len(x) for x in buf_paras) + 2 * len(buf_paras)
        if buf_paras and (cur_len + 2 + len(sp) > max_chunk_chars):
            _flush_buffer()
        buf_paras.append(sp)
        buf_t_paras.append(tp)
        buf_pages.append(pnum)

    _flush_buffer()
    return chunks


# Alias preserving exact capitalization used in caller/test specs
build_entry_Aware_chunks = build_entry_aware_chunks


def extract_and_propose_book_bible(
    english_source_text: str,
    *,
    book_id: str,
    title: str = "",
    output_path: Optional[Path | str] = None,
    transliterate_fn: Optional[Callable[[str], str]] = None,
) -> Dict[str, Any]:
    """
    Whole-book NER + CHD (2024) + CSTT Book Bible extractor:
      - Extracts recurring persons, organisations, places, academic degrees, and CSTT terms;
      - Applies Central Hindi Directorate (2024) orthography rules;
      - Writes `bible/<book_id>.json` with `status: "proposed"` (`provisional_until_locked: True`).
    """
    src = unicodedata.normalize("NFC", english_source_text or "")
    entries: List[Dict[str, Any]] = []
    seen_lower: Set[str] = set()

    # 1. Academic degrees & scholarly abbreviations present in source
    for deg, bad_vars in ACADEMIC_DEGREE_TABLE.items():
        if re.search(rf"(?<![A-Za-z]){re.escape(deg)}", src):
            seen_lower.add(deg.lower())
            entries.append({
                "source": deg,
                "canonical": deg,
                "category": "degree",
                "rule": "Keep standard international academic degree abbreviation in Latin",
                "known_variants": list(bad_vars),
            })

    # 2. Official CSTT Social Sciences terminology present in source
    for en_term, (hi_canon, hi_vars) in CSTT_SOCIAL_SCIENCE_TERMS.items():
        if re.search(rf"(?<![A-Za-z]){re.escape(en_term)}s?(?![A-Za-z])", src, re.IGNORECASE):
            seen_lower.add(en_term.lower())
            entries.append({
                "source": en_term,
                "canonical": apply_chd_2024_orthography(hi_canon),
                "category": "term_cstt",
                "rule": "CSTT (shabd.education.gov.in) Social Sciences Glossary",
                "known_variants": list(hi_vars),
            })

    # 3. Curated CHD-2024 proper nouns present in source
    for en_name, (hi_canon, cat, k_vars) in _CHD_KNOWN_PROPER_RENDERINGS.items():
        if en_name.lower() in seen_lower:
            continue
        if re.search(rf"(?<![A-Za-z]){re.escape(en_name)}(?![A-Za-z])", src):
            seen_lower.add(en_name.lower())
            entries.append({
                "source": en_name,
                "canonical": apply_chd_2024_orthography(hi_canon),
                "category": cat,
                "rule": "Central Hindi Directorate (2024) Devanagari Transliteration",
                "known_variants": list(k_vars),
            })

    # 4. Regex NER scan across whole book for recurring multi-word & single-word proper entities
    ner_counts: Counter[str] = Counter()
    for m in re.finditer(r"\b([A-Z][a-z]{2,}(?:\s+(?:of|for|the|and|[A-Z]\.|[A-Z][a-z]{2,})){0,4})\b", src):
        cand = " ".join(m.group(1).split()).strip()
        first_w = cand.split()[0]
        if cand in _STOP_TITLE_WORDS or first_w in _STOP_TITLE_WORDS or len(cand) < 4:
            continue
        if cand.lower() in seen_lower:
            continue
        ner_counts[cand] += 1

    for cand, freq in ner_counts.most_common(40):
        if freq < 2 and cand not in _PLACE_KEYWORDS and not any(w in _ORG_KEYWORDS for w in cand.split()):
            continue
        if cand.lower() in seen_lower:
            continue
        words = cand.split()
        if any(w in _ORG_KEYWORDS for w in words):
            cat = "organisation"
        elif cand in _PLACE_KEYWORDS or any(w in _PLACE_KEYWORDS for w in words):
            cat = "place"
        else:
            cat = "person"
        hi_prop = ""
        if callable(transliterate_fn):
            try:
                hi_prop = apply_chd_2024_orthography(str(transliterate_fn(cand) or "").strip())
            except Exception as _tr_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                _rec_inc("services.book_bible_engine", "transliterate_entity", _tr_exc, severity="debug")
                hi_prop = ""
        if hi_prop and re.search(r"[\u0900-\u097F]", hi_prop):
            seen_lower.add(cand.lower())
            entries.append({
                "source": cand,
                "canonical": hi_prop,
                "category": cat,
                "frequency": freq,
                "rule": "Central Hindi Directorate (2024) auto-proposed — requires editor approval",
                "known_variants": [],
            })

    clean_id = re.sub(r"[^A-Za-z0-9._\-]+", "_", (book_id or "book")).strip("_") or "book"
    is_biographical = bool(re.search(r"\b(?:biography|biographical|born\s+in|graduated\s+from)\b", src, re.I))
    bible_doc: Dict[str, Any] = {
        "book_id": clean_id,
        "title": title or clean_id,
        "status": "proposed",
        "provisional_until_locked": True,
        "standard": "Central Hindi Directorate (2024) + CSTT (shabd.education.gov.in)",
        "biographical_honorifics": is_biographical,
        "keep_latin": [
            "Ph.M.", "Ph.D.", "M.S.W.", "LL.D.", "B.A.", "M.A.",
            "CSWE", "WRI", "US", "UK", "U.S.", "D.C.", "ISBN", "ISSN", "LLP",
        ],
        "entries": entries,
    }

    dest = Path(output_path) if output_path is not None else (Path(__file__).resolve().parents[1] / "bible" / f"{clean_id}.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(bible_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return bible_doc


def _compile_hindi_variant_pattern(variant: str) -> re.Pattern[str]:
    """Compiles a true Devanagari/Latin boundary regex so matra-ending words match cleanly without prefix corruption."""
    v = unicodedata.normalize("NFC", variant.strip())
    esc = re.escape(v)
    if re.search(r"[A-Za-z]", v) and not re.search(r"[\u0900-\u097F]", v):
        if v.endswith("."):
            return re.compile(rf"(?<![A-Za-z]){esc}")
        return re.compile(rf"(?<![A-Za-z]){esc}(?![A-Za-z])")
    # Not preceded by any Devanagari char; not followed by Devanagari letter/matra/digit (unless trailing period)
    if v.endswith("."):
        return re.compile(rf"(?<![\u0900-\u097F]){esc}")
    return re.compile(rf"(?<![\u0900-\u097F]){esc}(?![\u0900-\u0963\u0966-\u097F])")


def enforce_book_bible_and_honorifics(
    *,
    source_text: str,
    translated_text: str,
    bible: Optional[Dict[str, Any]],
    is_human_locked: bool = False,
) -> Dict[str, Any]:
    """
    Post-Pass-2 deterministic Book Bible & Biographical Honorific Enforcer:
      - Leaves `is_human_locked=True` segments 100% untouched.
      - Replaces exact `known_variants` + deterministic CHD-2024 orthographic drift variants
        with each entry's `canonical` rendering (longest variants first so full names like
        `ग्रेस ऐबट -> ग्रेस एबॉट` replace before surname `ऐबट -> एबॉट`).
      - Flags fuzzy near-matches (similarity in `[0.80, 1.0)`) for editor review without auto-mutating them.
      - Enforces biographical plural honorifics (`उसने -> उन्होंने`, `उसको -> उन्हें`) outside direct quotes.
      - Marks `provisional = (bible.status != "locked")` per WP3 human-gate contract.
    """
    raw = unicodedata.normalize("NFC", translated_text or "")
    if is_human_locked or not bible or not raw.strip():
        return {
            "text": raw,
            "replacements_count": 0,
            "applied_replacements": [],
            "fuzzy_flags": [],
            "honorifics_fixed": 0,
            "provisional": bool(bible and str(bible.get("status") or "proposed") != "locked"),
        }

    from tools.publish_gate.toc_and_bible import _auto_orthographic_variants

    entries = list(bible.get("entries") or [])
    # Build (variant, canonical, source_term) sorted longest-first
    replacement_rules: List[Tuple[str, str, str]] = []
    canonical_tokens: List[Tuple[str, str]] = []
    for ent in entries:
        src_t = str(ent.get("source") or "").strip()
        canon = unicodedata.normalize("NFC", str(ent.get("canonical") or "").strip())
        if not src_t or not canon:
            continue
        if " " not in canon and re.search(r"[\u0900-\u097F]", canon) and len(canon) >= 4:
            canonical_tokens.append((src_t, canon))
        all_vars = set(ent.get("known_variants") or [])
        if ent.get("category") != "degree":
            all_vars |= _auto_orthographic_variants(canon)
        all_vars.discard(canon)
        for v in all_vars:
            vn = unicodedata.normalize("NFC", str(v or "").strip())
            if vn and vn != canon:
                replacement_rules.append((vn, canon, src_t))

    replacement_rules.sort(key=lambda item: len(item[0]), reverse=True)

    cur = raw
    total_repls = 0
    applied: List[Dict[str, Any]] = []
    for var_str, canon_str, src_t in replacement_rules:
        pat = _compile_hindi_variant_pattern(var_str)
        cur_new, n_sub = pat.subn(canon_str, cur)
        if n_sub > 0:
            cur = cur_new
            total_repls += n_sub
            applied.append({"source": src_t, "from": var_str, "to": canon_str, "count": n_sub})

    # Enforce biographical plural honorifics outside direct quotation spans
    honorifics_fixed = 0
    if bible.get("biographical_honorifics", False):
        quote_vault: Dict[str, str] = {}

        def _stash_q(m: re.Match[str]) -> str:
            qk = f"__QSPAN{len(quote_vault)}__"
            quote_vault[qk] = m.group(0)
            return qk

        masked_q = _QUOTE_SPAN_RE.sub(_stash_q, cur)
        masked_q, n_usne = re.subn(r"(?<![\u0900-\u097F])उसने(?![\u0900-\u097F])", "उन्होंने", masked_q)
        masked_q, n_usko = re.subn(r"(?<![\u0900-\u097F])उसको(?![\u0900-\u097F])", "उन्हें", masked_q)
        honorifics_fixed = n_usne + n_usko
        for qk, qv in quote_vault.items():
            masked_q = masked_q.replace(qk, qv)
        cur = masked_q

    # Scan remaining Devanagari words for fuzzy near-misses against single-word proper-noun canonicals
    fuzzy_flags: List[Dict[str, Any]] = []
    deva_words = set(re.findall(r"[\u0900-\u097F]{4,}", cur))
    all_canons = {c for _, c in canonical_tokens}
    for dw in sorted(deva_words):
        if dw in all_canons:
            continue
        for src_t, canon_w in canonical_tokens:
            if abs(len(dw) - len(canon_w)) > 2:
                continue
            ratio = SequenceMatcher(None, dw, canon_w).ratio()
            if 0.82 <= ratio < 1.0:
                fuzzy_flags.append({
                    "source": src_t,
                    "canonical": canon_w,
                    "found_fuzzy": dw,
                    "similarity": round(ratio, 3),
                })

    is_provisional = str(bible.get("status") or "proposed").strip().lower() != "locked"
    return {
        "text": cur,
        "replacements_count": total_repls,
        "applied_replacements": applied,
        "fuzzy_flags": fuzzy_flags,
        "honorifics_fixed": honorifics_fixed,
        "provisional": is_provisional,
    }
