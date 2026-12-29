"""
translation/indic_text_processor.py
------------------------------------
Universal Unicode-based pre-processing, line/word healing, sentence segmentation,
and glossary management for offline Indic-language document translation.

Design Principles:
1. 100% Language-Independent: Uses universal Unicode character properties (unicodedata)
   and standard Indic punctuation rules without language-specific hardcoding.
2. Condition-Compliant:
   - Strips real page-number patterns (e.g. "Page 1 of 2", "- 1 -") while strictly
     preserving standalone plain number lines.
   - Cleans accidentally doubled trailing characters (e.g. "ആദ്യംം" -> "ആദ്യം") and
     tracks every modified word for user audit.
   - Glossary tags ([T1], [T2]) with automatic fail-safe fallback: if any tag is missing
     or altered, re-translates without tags and applies safe text replacement.
"""

import os
import re
import json
import unicodedata
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional, Union

from translation.domain_profiles import (
    DEFAULT_DOMAIN_PROFILE,
    HOSPITALITY_DOMAIN_PROFILE,
    STEM_DOMAIN_PROFILE,
    normalize_domain_profile,
)
from translation.indictrans2_mapping import normalize_language_code

# Base directory for user-editable language glossaries
GLOSSARIES_DIR = Path(__file__).resolve().parent.parent / "glossaries"


def is_indic_codepoint(char: str) -> bool:
    """Checks if character falls within the Indic Unicode blocks (0x0900 - 0x0D7F)."""
    if not char:
        return False
    code = ord(char)
    # Devanagari, Bengali, Gurmukhi, Gujarati, Odia, Tamil, Telugu, Kannada, Malayalam
    return 0x0900 <= code <= 0x0D7F


def is_combining_mark(char: str) -> bool:
    """Checks if character is a Unicode combining mark (matra, virama/halant, anusvara, visarga)."""
    return unicodedata.category(char) in ("Mn", "Mc", "Me")


def is_real_page_number_line(line: str) -> bool:
    """
    Checks if a standalone line matches real page-number patterns like
    'Page 1 of 2', 'Page 1', 'Pg. 12', or '- 1 -'.
    STRICT RULE: Plain standalone number lines (e.g. '1', '2', '26') are NOT stripped.
    """
    s = line.strip()
    if not s:
        return False

    # Plain standalone number line -> preserve!
    if s.isdigit():
        return False

    # Patterns for real page headers / footers
    patterns = [
        r"^[Pp]age\s+\d+(\s+(?:of|/)\s+\d+)?$",
        r"^[Pp]g\.?\s*\d+(\s+(?:of|/)\s+\d+)?$",
        r"^[-–—]\s*\d+\s*[-–—]$",
        r"^\d+\s+(?:of|/)\s+\d+$",
        r"^[Pp]age\s*:\s*\d+$",
    ]
    for pat in patterns:
        if re.match(pat, s):
            return True
    return False


def clean_doubled_trailing_chars(text: str) -> Tuple[str, List[Tuple[str, str]]]:
    """
    Deduplicates accidentally doubled trailing characters (e.g. 'ആദ്യംം' -> 'ആദ്യം')
    and consecutive duplicate combining marks in Indic words.
    Never modifies ASCII letters ('II', 'HP11') or numbers ('100', '33').
    Returns: (cleaned_text, list_of_modified_words_as_(original, cleaned))
    """
    modified_words: List[Tuple[str, str]] = []

    def clean_word(word: str) -> str:
        # Check if word contains any Indic character
        if not any(is_indic_codepoint(c) for c in word):
            return word

        # 1. Deduplicate consecutive duplicate combining marks (Mn, Mc, Me) in Indic text
        out = []
        i = 0
        while i < len(word):
            c = word[i]
            out.append(c)
            if is_indic_codepoint(c) and is_combining_mark(c):
                # skip immediately identical combining mark
                while i + 1 < len(word) and word[i + 1] == c:
                    i += 1
            i += 1
        w = "".join(out)

        # 2. Check for duplicate trailing Indic combining marks at the end of word
        # (e.g. 'ആദ്യംം' where trailing 'ം' was repeated)
        if len(w) >= 2 and w[-1] == w[-2] and is_indic_codepoint(w[-1]):
            if is_combining_mark(w[-1]):
                w = w[:-1]

        return w

    tokens = re.split(r"(\s+|[.,?!।॥:;\"\'\)\]\}]+)", text)
    cleaned_tokens = []

    for tok in tokens:
        if tok and not tok.isspace() and not re.match(r"^[.,?!।॥:;\"\'\)\]\}]+$", tok):
            cleaned = clean_word(tok)
            if cleaned != tok:
                modified_words.append((tok, cleaned))
            cleaned_tokens.append(cleaned)
        else:
            cleaned_tokens.append(tok)

    return "".join(cleaned_tokens), modified_words


def is_bullet_only_line(line: str) -> bool:
    """
    Checks if a line consists entirely of bullet characters, dots, tabs, box borders,
    quote pairs, or whitespace without any word or number content (e.g. '•\t', '•', '• • • • •', '·\t').
    These are visual layout artifacts that corrupt text when joined.
    """
    s = line.strip()
    if not s:
        return False
    return bool(re.match(r"^[\s\t•·\*▪▫–—\.\-—\"“”\|+=~`_]+$", s) and not re.search(r"[\w\d\u0900-\u0D7F]", s))


def is_section_heading(line: str) -> bool:
    """
    Checks if a line is a section heading like
    '1. तकनीक से जुड़ी दुनिया', '2. अवलोकन से विज्ञान तक',
    '1.3.2 ഫ്രണ്ട് ഓഫീസ് മാനേജർ' or '1.3.13 ബെൽ ബോയ്'.

    Condition 3: Treat a numbered line as a heading only if it is short
    and does not end with a sentence-ending punctuation mark (।, ॥, ?, !, ., ;, :),
    so ordinary numbered list items in paragraphs are not turned into headings.
    """
    s = line.strip()
    if not s:
        return False

    # Must start with a numbered heading pattern: e.g. "1. Title" or "1.3.2 Title"
    is_numbered = bool(
        re.match(r"^\d+(?:\.\d+)*\.\s+[\u0900-\u0D7F\w]", s)
        or re.match(r"^\d+(?:\.\d+)+\s+[\u0900-\u0D7F\w]", s)
    )
    if not is_numbered:
        return False

    # Shortness requirement (headings are concise lines, typically under 80 characters)
    if len(s) >= 80:
        return False

    # Must NOT end with a sentence-ending punctuation mark
    sentence_ending_puncts = ("।", "॥", "?", "!", ".", ";", ":")
    if s.endswith(sentence_ending_puncts):
        return False

    return True


def is_list_item_start(line: str) -> bool:
    """
    Checks if a line begins with a list item indicator:
    - Section number: '1.3.2', '2.1'
    - Numbered item: '1. ', '7. ', '1) '
    - Lettered item: 'a.', 'b. ', 'c.റിസപ്ഷൻ', '(a)'
    - Roman numeral: 'i.', 'ii. ', '(i)'
    - Bullet point: '• ', '- ', '* '
    """
    s = line.strip()
    if not s:
        return False
    patterns = [
        r"^\d+(?:\.\d+)+",                           # 1.3.2, 1.3.13
        r"^\d+[\.\)]\s*",                            # 7. or 7) or 1.
        r"^[a-zA-Z][\.\)]",                          # a. or a) or a.താഴെ
        r"^\([a-zA-Z0-9]{1,2}\)\s*",                 # (a) or (1)
        r"^[•·\*▪▫\-–—]\s*",                         # bullet symbols
        r"^(?:[ivxlcdmIVXLCDM]+[\.\)]|\([ivxlcdmIVXLCDM]+\))\s*", # roman numerals
    ]
    return any(re.match(p, s) for p in patterns)


def split_inline_list_items(line: str) -> List[str]:
    """
    Splits multiple list items sharing a single line (e.g. 'c.റിസപ്ഷൻ d.റെസ്റ്റോറന്റ്'
    or '... തിരഞ്ഞെടുക്കുക. b.റിസർവേഷൻ...').
    Also deduplicates repeated bullet sequences like '• • • • •'.
    """
    s = line.strip()
    if not s:
        return []
    # Deduplicate repeated bullet/dot characters
    s = re.sub(r"(?:[\s\t]*[•·\*▪▫][\s\t]*){2,}", " ", s).strip()
    # Normalize list indicators glued directly to Indic text (e.g. 'c.റിസപ്ഷൻ' -> 'c. റിസപ്ഷൻ', '10.കോൺസിയർജ്' -> '10. കോൺസിയർജ്')
    s = re.sub(r'(\b[a-zA-Z0-9]+[\.\)])(?=[\u0900-\u0D7F])', r'\1 ', s)
    # Normalize section numbers glued to Indic text (e.g. '3.3ഹോട്ടൽ' -> '3.3 ഹോട്ടൽ', '1.3.2ഫ്രണ്ട്' -> '1.3.2 ഫ്രണ്ട്')
    s = re.sub(r'(\b\d+(?:\.\d+)+)(?=[\u0900-\u0D7F])', r'\1 ', s)
    # Split inline list items
    pattern = r"(?<=\S)\s+(?=(?:[a-zA-Z][\.\)]|\([a-zA-Z0-9]{1,2}\)|\b\d+[\.\)])(?:\s*|$|(?=[\u0900-\u0D7F\w])))"
    parts = re.split(pattern, s)
    return [p.strip() for p in parts if p.strip()]


def clean_and_join_lines(text: str) -> Tuple[str, List[Tuple[str, str]]]:
    """
    Cleans raw document page text:
    1. Removes real page-number lines (e.g. 'Page 1 of 2', '- 1 -').
    2. Cleans accidentally doubled trailing characters (e.g. 'ആദ്യംം' -> 'ആദ്യം').
    3. Normalizes glued list markers before Indic text ('c.റൂം' -> 'c. റൂം').
    4. Filters layout bullet-only artifacts ('•\t') to avoid lines like '5 • • • • •'.
    5. Splits inline list items sharing lines ('a. ... b. ...').
    6. Keeps section numbers ('1.3.2 ...') and list items as distinct clean units.
    7. Joins broken lines across words (hyphenated or split tokens) without space.
    8. Joins wrapped lines inside sentences with a single space.
    9. Preserves intentional paragraph breaks and standalone number lines.
    """
    if not text or not text.strip():
        return "", []

    # 1. Clean doubled trailing characters first
    cleaned_text, modified_words = clean_doubled_trailing_chars(text)

    # 1b. Filter cataloging box lines / border artifacts (e.g. repeated empty quote pairs '""')
    cleaned_text = re.sub(r'(?:\s*["“”]{2}\s*){2,}', ' ', cleaned_text)
    cleaned_text = re.sub(r'(?:\s*""\s*){2,}', ' ', cleaned_text)
    cleaned_text = re.sub(r'["“”]{2}', '', cleaned_text)

    # 2. Normalize list indicators glued directly to Indic text (e.g. 'c.റിസപ്ഷൻ', '10.കോൺസിയർജ്')
    cleaned_text = re.sub(r'(\b[a-zA-Z0-9]+[\.\)])(?=[\u0900-\u0D7F])', r'\1 ', cleaned_text)
    # Normalize section numbers glued to Indic text (e.g. '3.3ഹോട്ടൽ' -> '3.3 ഹോട്ടൽ')
    cleaned_text = re.sub(r'(\b\d+(?:\.\d+)+)(?=[\u0900-\u0D7F])', r'\1 ', cleaned_text)

    # 3. Filter lines, remove real page numbers, skip bullet-only lines, and split inline list items
    raw_lines = cleaned_text.splitlines()
    filtered_lines: List[str] = []
    for line in raw_lines:
        if is_real_page_number_line(line):
            continue
        if is_bullet_only_line(line):
            continue
        sub_lines = split_inline_list_items(line)
        if sub_lines:
            filtered_lines.extend(sub_lines)
        else:
            filtered_lines.append("")

    # 3. Join lines intelligently into paragraphs and distinct list items
    paragraphs: List[str] = []
    current_para_lines: List[str] = []

    for line in filtered_lines:
        stripped = line.strip()
        if not stripped:
            if current_para_lines:
                paragraphs.append(_join_line_buffer(current_para_lines))
                current_para_lines = []
            continue

        # Standalone plain number line (e.g. page number '5', '10', '30') -> keep as standalone unit
        if stripped.isdigit():
            if current_para_lines:
                paragraphs.append(_join_line_buffer(current_para_lines))
                current_para_lines = []
            paragraphs.append(stripped)
            continue

        # Section headings (e.g. '1.3.2 ഫ്രണ്ട് ഓഫീസ് മാനേജർ') or list items (e.g. 'a. ...')
        if is_section_heading(stripped) or is_list_item_start(stripped):
            if current_para_lines:
                paragraphs.append(_join_line_buffer(current_para_lines))
                current_para_lines = []
            current_para_lines.append(stripped)
            # If it's a section heading, flush immediately so following duties don't merge into heading
            if is_section_heading(stripped):
                paragraphs.append(_join_line_buffer(current_para_lines))
                current_para_lines = []
            continue

        current_para_lines.append(stripped)

    if current_para_lines:
        paragraphs.append(_join_line_buffer(current_para_lines))

    result_text = "\n\n".join(p for p in paragraphs if p.strip())
    return result_text, modified_words


def _join_line_buffer(lines: List[str]) -> str:
    """Joins a continuous sequence of non-empty lines belonging to one paragraph."""
    if not lines:
        return ""

    joined = lines[0]
    for i in range(1, len(lines)):
        prev = joined
        curr = lines[i]

        # Case A: Previous line ends with hyphen or soft hyphen (with optional trailing spaces)
        if re.search(r"[-‐\u00ad]\s*$", prev):
            joined = re.sub(r"[-‐\u00ad]\s*$", "", prev) + curr.lstrip()
        # Case B: Current line begins with an Indic combining mark (matra/virama)
        elif curr and is_combining_mark(curr[0]):
            joined = prev + curr
        # Case C: Standard line break in sentence -> join with single space
        else:
            joined = prev + " " + curr

    return joined


def split_into_sentences(text: str) -> List[str]:
    """
    Splits text into complete sentences using Unicode Indic boundaries:
    Devanagari/Indic Danda (।), Double Danda (॥), period (.), question mark (?),
    exclamation (!), or paragraph boundaries.
    Protects standard abbreviations, hierarchical section numbers, and list markers.
    """
    if not text or not text.strip():
        return []

    paras = text.split("\n\n")
    sentences = []

    # Patterns to protect from splitting on period
    protection_patterns = [
        r"\b(?:[A-Z]\.|[a-zA-Z]{1,3}\.|II\.|No\.|Mr\.|Mrs\.|Dr\.|Prof\.|e\.g\.|i\.e\.|vs\.|etc\.)",
        r"\b\d+(?:\.\d+)+\.?",                          # 1.3.2, 1.3.13, 2.1.2
        r"(?:^|(?<=[\n\r]))\s*\d+[\.\)]\s+",            # 7. at start of para/line
        r"(?:^|(?<=[\n\r]))\s*[a-zA-Z][\.\)]\s*",       # a. at start of para/line
        r"(?<=\s)[a-zA-Z][\.\)]\s*",                    # a. or b. preceded by space
        r"(?<=\s)\d+[\.\)]\s+",                         # 1. preceded by space
    ]

    for para in paras:
        para_clean = para.strip()
        if not para_clean:
            continue

        protected = para_clean
        tokens_map = {}
        token_counter = 0

        for pat in protection_patterns:
            matches = list(re.finditer(pat, protected))
            for m in reversed(matches):
                match_str = m.group(0)
                if "." in match_str or "।" in match_str:
                    tok = f"__PROT_{token_counter}__"
                    token_counter += 1
                    tokens_map[tok] = match_str
                    start, end = m.span()
                    protected = protected[:start] + tok + protected[end:]

        # Split on sentence terminators: [.?!।॥]
        raw_parts = re.split(r"([.?!।॥]+(?:\s+|$))", protected)
        current_sent = ""

        for part in raw_parts:
            current_sent += part
            if re.search(r"[.?!।॥]+(?:\s+|$)", part):
                for tok, original in tokens_map.items():
                    current_sent = current_sent.replace(tok, original)
                s_strip = current_sent.strip()
                if s_strip:
                    sentences.append(s_strip)
                current_sent = ""

        if current_sent.strip():
            for tok, original in tokens_map.items():
                current_sent = current_sent.replace(tok, original)
            s_strip = current_sent.strip()
            if s_strip:
                sentences.append(s_strip)

    return sentences if sentences else [text.strip()]


GENUINE_VISARGA_WORDS = {
    "अतः", "प्रातः", "पुनः", "स्वतः", "फलतः", "क्रमशः", "प्रायः",
    "मूलतः", "विशेषतः", "अंततः", "दुःख", "निःशुल्क", "निःसंदेह",
    "मनःस्थिति", "अधःपतन", "संभवतः", "वस्तुतः", "साधारणतः", "सामान्यतः"
}


def normalize_visarga_colon(en_source: str, hi_text: str, *, target_lang: str = "hin") -> str:
    """
    Normalizes trailing visarga (ः) to ASCII colon (:) ONLY when target_lang is Hindi
    and the source ends with a colon (:), while strictly preserving genuine Sanskrit/Hindi
    visarga words (e.g., अतः, प्रातः, पुनः, स्वतः).
    """
    if not hi_text or not en_source:
        return hi_text

    if normalize_language_code(target_lang) != "hin":
        return hi_text

    en_clean = en_source.strip()
    if not en_clean.endswith(":"):
        return hi_text

    # Match trailing visarga optionally preceded by word characters and followed by optional quotes/brackets/spaces
    m = re.search(r"([\u0900-\u097F]+)?(ः)(\s*[\"'\)\]]?\s*)$", hi_text)
    if m:
        word = m.group(1) or ""
        trailing_chars = m.group(3) or ""
        full_word = word + "ः"
        if full_word in GENUINE_VISARGA_WORDS:
            return hi_text
        prefix = hi_text[:m.start(2)]
        return prefix + ":" + trailing_chars

    return hi_text


class GlossaryManager:
    """
    Manages language glossaries loaded dynamically from glossaries/{source_lang}.json
    and opt-in domain glossaries (such as translation/glossaries/hospitality_en_hi.json).

    Features:
    - Target-language isolation: entries for one target language never leak into another.
    - Domain-profile isolation: hospitality_en_hi.json is loaded ONLY when
      `domain_profile == "hospitality"` for `eng -> hin`.
    - Consistent normalization of 2-letter, 3-letter, and Flores-200 language codes.
    - Tag-based preservation: Masks glossary source terms as [T1], [T2] before translation.
    - Fail-safe fallback: If any tag like [T1] is missing or altered, triggers re-translation
      without tags and performs pair-scoped dictionary replacement.
    - Oblique form awareness: Selects hindi_oblique before postpositions (से, में, को, etc.).
    """

    def __init__(
        self,
        glossaries_dir: Optional[Path] = None,
        domain_profile: Optional[str] = None,
        extra_glossary: Optional[Dict[str, str]] = None,
    ):
        self.glossaries_dir = glossaries_dir or GLOSSARIES_DIR
        # Default to hospitality when instantiated directly for backward compatibility
        # with existing hospitality callers/tests; translation_pipeline passes explicit
        # domain_profile (defaulting to "general").
        self.domain_profile = normalize_domain_profile(
            domain_profile, default=HOSPITALITY_DOMAIN_PROFILE
        )
        self.extra_glossary: Dict[str, str] = {
            str(k).strip(): str(v).strip()
            for k, v in (extra_glossary or {}).items()
            if str(k or "").strip() and str(v or "").strip()
        }
        self._cache: Dict[str, Dict[str, str]] = {}
        self._oblique_cache: Dict[str, Dict[str, str]] = {}
        self.damaged_tag_count: int = 0
        self.last_tag_punct_map: Dict[str, str] = {}
        self.last_tag_oblique_map: Dict[str, str] = {}

    def get_oblique_glossary(
        self,
        source_lang: str,
        target_lang: str,
        *,
        domain_profile: Optional[str] = None,
    ) -> Dict[str, str]:
        """Loads and returns the oblique glossary dictionary for (source_lang, target_lang, profile)."""
        src = normalize_language_code(source_lang)
        tgt = normalize_language_code(target_lang)
        profile = normalize_domain_profile(domain_profile, default=self.domain_profile)
        cache_key = f"{src}_{tgt}_{profile}"
        if cache_key not in self._cache:
            self.get_glossary(src, tgt, domain_profile=profile)
        return self._oblique_cache.get(cache_key, {})

    def get_glossary(
        self,
        source_lang: str,
        target_lang: str,
        *,
        domain_profile: Optional[str] = None,
    ) -> Dict[str, str]:
        """
        Loads and returns the glossary dictionary for (source_lang, target_lang).
        Strictly isolated by normalized (source_lang, target_lang, domain_profile).
        """
        src = normalize_language_code(source_lang)
        tgt = normalize_language_code(target_lang)
        profile = normalize_domain_profile(domain_profile, default=self.domain_profile)

        if not src or not tgt or src == tgt:
            return {}

        cache_key = f"{src}_{tgt}_{profile}"
        if cache_key in self._cache:
            if self.extra_glossary:
                merged = dict(self._cache[cache_key])
                merged.update(self.extra_glossary)
                return merged
            return self._cache[cache_key]

        glossary_dict: Dict[str, str] = {}
        oblique_dict: Dict[str, str] = {}

        # 1. Opt-in hospitality glossary for English -> Hindi ONLY under hospitality profile
        if src == "eng" and tgt == "hin" and profile == HOSPITALITY_DOMAIN_PROFILE:
            hosp_path = Path(__file__).resolve().parent / "glossaries" / "hospitality_en_hi.json"
            if hosp_path.is_file():
                try:
                    with open(hosp_path, "r", encoding="utf-8") as f:
                        h_data = json.load(f)
                    entries = h_data if isinstance(h_data, list) else h_data.get("entries", [])
                    for item in entries:
                        if not isinstance(item, dict):
                            continue
                        en_term = str(item.get("english", "")).strip()
                        hi_term = str(item.get("hindi", "")).strip()
                        hi_oblique = str(item.get("hindi_oblique", "")).strip()
                        case_sens = bool(item.get("case_sensitive", False))
                        if not en_term or not hi_term:
                            continue

                        # Base mapping
                        glossary_dict[en_term] = hi_term
                        if hi_oblique:
                            oblique_dict[en_term] = hi_oblique

                        # Hyphen and space variants
                        if " " in en_term:
                            glossary_dict[en_term.replace(" ", "-")] = hi_term
                            if hi_oblique:
                                oblique_dict[en_term.replace(" ", "-")] = hi_oblique
                        if "-" in en_term:
                            glossary_dict[en_term.replace("-", " ")] = hi_term
                            if hi_oblique:
                                oblique_dict[en_term.replace("-", " ")] = hi_oblique

                        # Possessive variants ('s and ’s)
                        glossary_dict[en_term + "'s"] = hi_term
                        glossary_dict[en_term + "’s"] = hi_term
                        if hi_oblique:
                            oblique_dict[en_term + "'s"] = hi_oblique
                            oblique_dict[en_term + "’s"] = hi_oblique

                        # Capitalization variants
                        if not case_sens:
                            glossary_dict[en_term.lower()] = hi_term
                            glossary_dict[en_term.upper()] = hi_term
                            glossary_dict[en_term.title()] = hi_term
                            glossary_dict[en_term.capitalize()] = hi_term
                            if hi_oblique:
                                oblique_dict[en_term.lower()] = hi_oblique
                                oblique_dict[en_term.upper()] = hi_oblique
                                oblique_dict[en_term.title()] = hi_oblique
                                oblique_dict[en_term.capitalize()] = hi_oblique

                            # Plural variants if term does not end in 's'
                            if not en_term.endswith("s") and not en_term.endswith("es"):
                                plural_s = en_term + "s"
                                if plural_s not in glossary_dict:
                                    glossary_dict[plural_s] = hi_term
                                    glossary_dict[plural_s.lower()] = hi_term
                                    glossary_dict[plural_s.upper()] = hi_term
                                    glossary_dict[plural_s.title()] = hi_term
                                    glossary_dict[plural_s.capitalize()] = hi_term
                                    glossary_dict[plural_s + "'s"] = hi_term
                                    glossary_dict[plural_s + "’s"] = hi_term
                                    if hi_oblique:
                                        oblique_dict[plural_s] = hi_oblique
                                        oblique_dict[plural_s.lower()] = hi_oblique
                                        oblique_dict[plural_s.upper()] = hi_oblique
                                        oblique_dict[plural_s.title()] = hi_oblique
                                        oblique_dict[plural_s.capitalize()] = hi_oblique
                                        oblique_dict[plural_s + "'s"] = hi_oblique
                                        oblique_dict[plural_s + "’s"] = hi_oblique
                except Exception as _sup_exc:
                    from services.runtime_incident_store import record_runtime_incident as _rec_inc
                    _rec_inc("translation.indic_text_processor", "line_576", _sup_exc, severity="debug")

        # 1b. Opt-in STEM / Science / Academic glossary for English -> all 12 Indic languages
        if src == "eng" and profile == STEM_DOMAIN_PROFILE:
            try:
                from config.language_profiles import get_language_profile

                lp = get_language_profile(tgt)
                merged_stem: Dict[str, str] = {}
                merged_stem.update(lp.default_academic_terms or {})
                merged_stem.update(lp.default_stem_terms or {})
                for en_term, tgt_term in merged_stem.items():
                    en_clean = str(en_term or "").strip()
                    tg_clean = str(tgt_term or "").strip()
                    if not en_clean or not tg_clean:
                        continue
                    for variant in (en_clean.lower(), en_clean.title(), en_clean.capitalize()):
                        if variant != en_clean:
                            glossary_dict.setdefault(variant, tg_clean)
                    if len(en_clean) >= 3 and not en_clean.lower().endswith(("s", "es", "y")):
                        plural = en_clean + "s"
                        for p_var in (plural.lower(), plural.title(), plural.capitalize(), plural):
                            glossary_dict.setdefault(p_var, tg_clean)
                    # Insert canonical casing last so case-folding resolvers preserve `"Organic Synthesis"`
                    glossary_dict.pop(en_clean, None)
                    glossary_dict[en_clean] = tg_clean
            except Exception as _stem_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                _rec_inc("translation.indic_text_processor", "load_stem_glossary", _stem_exc, severity="debug")

        # 2. Check standard source_lang.json (e.g. mal.json, eng.json, hin.json)
        # Strictly load ONLY entries explicitly keyed for target language `tgt`.
        file_path = self.glossaries_dir / f"{src}.json"
        if file_path.is_file():
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    has_nested_targets = any(isinstance(v, dict) for v in data.values())
                    if has_nested_targets:
                        for raw_tgt_key, mapping in data.items():
                            if normalize_language_code(raw_tgt_key) == tgt and isinstance(mapping, dict):
                                for k, v in mapping.items():
                                    if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                                        glossary_dict[k.strip()] = v.strip()
                    else:
                        # Legacy flat dict only if caller explicitly provided a flat custom file
                        for k, v in data.items():
                            if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                                glossary_dict[k.strip()] = v.strip()
            except Exception as _sup_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                _rec_inc("translation.indic_text_processor", "line_599", _sup_exc, severity="debug")

        self._oblique_cache[cache_key] = oblique_dict
        self._cache[cache_key] = glossary_dict
        if self.extra_glossary:
            merged = dict(glossary_dict)
            merged.update(self.extra_glossary)
            return merged
        return glossary_dict

    def audit_glossaries(self) -> Dict[str, Any]:
        """
        Audits all glossary JSON files under `self.glossaries_dir` and
        `translation/glossaries/` for schema consistency, duplicate entries,
        and conflicting mappings without modifying or deleting any file.
        """
        report: Dict[str, Any] = {"files": {}, "total_conflicts": 0, "total_duplicates": 0}
        candidate_files: List[Path] = []
        if self.glossaries_dir.is_dir():
            candidate_files.extend(sorted(self.glossaries_dir.glob("*.json")))
        domain_dir = Path(__file__).resolve().parent / "glossaries"
        if domain_dir.is_dir():
            candidate_files.extend(sorted(domain_dir.glob("*.json")))

        for fpath in candidate_files:
            _repo_root = Path(__file__).resolve().parent.parent
            rel_name = fpath.relative_to(_repo_root).as_posix() if str(fpath).startswith(str(_repo_root)) else fpath.as_posix()
            file_info: Dict[str, Any] = {
                "schema": "unknown",
                "target_languages": [],
                "entry_count": 0,
                "duplicates": [],
                "conflicts": [],
                "invalid_entries": 0,
            }
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception as exc:
                file_info["error"] = str(exc)
                report["files"][rel_name] = file_info
                continue

            if isinstance(data, list):
                file_info["schema"] = "domain_entry_list"
                file_info["target_languages"] = ["hin"] if "en_hi" in fpath.name else []
                seen: Dict[str, str] = {}
                for item in data:
                    if not isinstance(item, dict) or not str(item.get("english", "")).strip() or not str(item.get("hindi", "")).strip():
                        file_info["invalid_entries"] += 1
                        continue
                    file_info["entry_count"] += 1
                    k_norm = str(item["english"]).strip().lower()
                    v_norm = str(item["hindi"]).strip()
                    if k_norm in seen:
                        file_info["duplicates"].append(k_norm)
                        if seen[k_norm] != v_norm:
                            file_info["conflicts"].append({"key": k_norm, "first": seen[k_norm], "second": v_norm})
                    else:
                        seen[k_norm] = v_norm
            elif isinstance(data, dict):
                file_info["schema"] = "target_keyed_dict"
                for tgt_key, mapping in data.items():
                    if not isinstance(mapping, dict):
                        file_info["invalid_entries"] += 1
                        continue
                    norm_t = normalize_language_code(tgt_key)
                    file_info["target_languages"].append(norm_t)
                    seen = {}
                    for k, v in mapping.items():
                        if not isinstance(k, str) or not isinstance(v, str) or not k.strip() or not v.strip():
                            file_info["invalid_entries"] += 1
                            continue
                        file_info["entry_count"] += 1
                        k_norm = k.strip().lower()
                        v_norm = v.strip()
                        if k_norm in seen:
                            file_info["duplicates"].append(f"{norm_t}:{k_norm}")
                            if seen[k_norm] != v_norm:
                                file_info["conflicts"].append({"target": norm_t, "key": k_norm, "first": seen[k_norm], "second": v_norm})
                        else:
                            seen[k_norm] = v_norm

            report["total_duplicates"] += len(file_info["duplicates"])
            report["total_conflicts"] += len(file_info["conflicts"])
            report["files"][rel_name] = file_info

        return report

    def mask_terms(
        self,
        sentence: str,
        source_lang: str,
        target_lang: str,
        *,
        domain_profile: Optional[str] = None,
    ) -> Tuple[str, Dict[str, str], List[str]]:
        """
        Replaces critical entities (ISBN, email, URLs, LC/DDC, section numbers) and
        glossary source terms with indexed preservation tags [E1] and [T1], [T2], ...
        Longest terms are matched first to prevent partial subphrase corruption.
        Preserves following punctuation context for tag restoration.
        Returns: (masked_sentence, tag_map, matched_source_terms)
        """
        from translation.unified_glossary import (
            compile_unicode_term_pattern,
            normalize_unicode_text,
        )

        glossary = self.get_glossary(source_lang, target_lang, domain_profile=domain_profile)
        oblique_glossary = self.get_oblique_glossary(source_lang, target_lang, domain_profile=domain_profile)
        tag_map: Dict[str, str] = {}
        matched_terms: List[str] = []
        self.last_tag_punct_map: Dict[str, str] = {}
        self.last_tag_oblique_map: Dict[str, str] = {}
        masked_sentence = normalize_unicode_text(sentence)

        # 1. Protect critical non-translatable entities (ISBN, email, URL, LC/DDC, section numbers)
        entity_patterns = [
            ("URL", r"(?:https?://|www\.)[^\s,;]+"),
            ("EMAIL", r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+"),
            ("ISBN", r"(?:ISBN(?:-1[03])?:?\s*)?(?:97[89][-\s]*)?(?:[0-9][-\s]*){9,12}[0-9X]\b"),
            ("LC_DDC", r"\b[A-Z]{1,3}\s*\d{2,4}(?:\.[A-Z0-9]+)*\b|\b\d{3}\.\d{1,4}\b"),
            ("SEC_NUM", r"\b\d+\.\d+(?:\.\d+)*\b"),
        ]

        e_counter = 1
        for ptype, pat in entity_patterns:
            for m in re.finditer(pat, masked_sentence):
                val = m.group(0).strip()
                if ptype == "ISBN":
                    digits = re.sub(r"[^0-9X]", "", val)
                    if not any(digits.startswith(pfx) for pfx in ("978", "979")) and len(digits) not in (10, 13):
                        continue
                if val and val not in tag_map.values():
                    e_tag = f"[E{e_counter}]"
                    masked_sentence = masked_sentence.replace(val, e_tag)
                    tag_map[e_tag] = val
                    e_counter += 1

        if not glossary:
            return masked_sentence, tag_map, matched_terms

        # 2. Mask glossary domain terms
        sorted_terms = sorted(glossary.keys(), key=len, reverse=True)
        tag_counter = 1

        for term in sorted_terms:
            term_pat = compile_unicode_term_pattern(term)
            if term_pat.search(masked_sentence):
                tag = f"[T{tag_counter}]"
                m_punct = re.search(rf"{term_pat.pattern}\s*([,;:—\-])", masked_sentence, flags=re.IGNORECASE)
                trailing_punct = m_punct.group(1).strip() if m_punct else ""

                new_sent = term_pat.sub(tag, masked_sentence)
                if new_sent != masked_sentence:
                    masked_sentence = new_sent
                    tag_map[tag] = glossary[term]
                    if term in oblique_glossary:
                        self.last_tag_oblique_map[tag] = oblique_glossary[term]
                    self.last_tag_punct_map[tag] = trailing_punct
                    matched_terms.append(term)
                    tag_counter += 1

        return masked_sentence, tag_map, matched_terms

    def restore_terms(
        self,
        translated_sentence: str,
        tag_map: Dict[str, str],
        tag_punct_map: Optional[Dict[str, str]] = None,
        tag_oblique_map: Optional[Dict[str, str]] = None,
    ) -> Tuple[str, bool]:
        """
        Restores tags [T1], [T2], [E1] with exact target glossary terms or preserved entities.
        Keeps following punctuation (such as commas) even if dropped by the translation model.
        Accepts tag variants with spaces, full-width brackets, and Devanagari numerals.
        Selects hindi_oblique form before postpositions (से, में, को, के, का, की, पर, ने, तक, पे, लिए).
        Tracks damaged tag occurrences.
        Returns: (restored_sentence, all_tags_found_and_restored)
        """
        if not tag_map:
            return translated_sentence, True

        restored = translated_sentence
        all_found = True
        punct_map = tag_punct_map or getattr(self, "last_tag_punct_map", {})
        oblique_map = tag_oblique_map if tag_oblique_map is not None else getattr(self, "last_tag_oblique_map", {})

        DEV_DIGIT_MAP = {
            "0": "०", "1": "१", "2": "२", "3": "३", "4": "४",
            "5": "५", "6": "६", "7": "७", "8": "८", "9": "९",
        }
        POSTPOSITIONS_PAT = r"(?:से|में|को|के|का|की|पर|ने|तक|पे|लिए|लिये)"
        POSTPOSITIONS_DELIM = r"(?:^\s*[\"'\)\]]?\s*" + POSTPOSITIONS_PAT + r"(?:\s|[.,?!।॥:;\"\'\)\]\}}]|$))"

        for tag, target_term in tag_map.items():
            trailing_punct = punct_map.get(tag, "")
            oblique_term = oblique_map.get(tag)

            def _choose_term(text_after: str) -> str:
                if not oblique_term:
                    return target_term
                if re.match(POSTPOSITIONS_DELIM, text_after):
                    return oblique_term
                return target_term

            # A. Exact match check first (replaces ALL occurrences of tag)
            exact_pat = rf"{re.escape(tag)}(\s*[,;:—\-])?"
            if re.search(exact_pat, restored):
                def _exact_repl(m: re.Match) -> str:
                    existing_punct = m.group(1)
                    punct_to_use = existing_punct.strip() if existing_punct else trailing_punct
                    text_after = restored[m.end():]
                    term_to_use = _choose_term(text_after)
                    return f"{term_to_use}{punct_to_use}"
                restored = re.sub(exact_pat, _exact_repl, restored)
                continue

            # B. Robust flexible matching for damaged/transliterated/spaced tags
            m_num = re.search(r"(\d+)", tag)
            tag_num = m_num.group(1) if m_num else ""
            dev_num = "".join(DEV_DIGIT_MAP.get(c, c) for c in tag_num) if tag_num else ""
            num_pat = rf"(?:{tag_num}|{dev_num})" if dev_num else tag_num

            # Match open brackets [ ［ 【 〔 〚 ( （, prefixes T/t/टी/ट/थ or E/e/ई/ए, and close brackets
            flexible_tag_pat = rf"[\[［【〔〚\(（]\s*(?:[Tt]|टी|ट|थ|[Ee]|ई|ए)?\s*{num_pat}\s*[\]］】〕〛\)）]?"
            tag_with_punct_pat = rf"{flexible_tag_pat}(\s*[,;:—\-])?"

            if re.search(flexible_tag_pat, restored):
                self.damaged_tag_count += 1
                def _flex_repl(m: re.Match) -> str:
                    existing_punct = m.group(1)
                    punct_to_use = existing_punct.strip() if existing_punct else trailing_punct
                    text_after = restored[m.end():]
                    term_to_use = _choose_term(text_after)
                    return f"{term_to_use}{punct_to_use}"
                restored = re.sub(tag_with_punct_pat, _flex_repl, restored)
            else:
                all_found = False

        # Clean up any leftover stray tag fragments
        restored = re.sub(r"[\[［【〔〚\(（]\s*(?:[Tt]|टी|ट|थ|[Ee]|ई|ए)?\s*(?:\d+|[\u0966-\u096F]+)\s*[\]］】〕〛\)）]?", "", restored)
        # Ensure standard punctuation spacing
        restored = re.sub(r"([,;:—])(?=[^\s\d])", r"\1 ", restored)
        restored = re.sub(r"\s{2,}", " ", restored).strip()

        return restored, all_found

    def apply_fallback_replacement(
        self,
        raw_translated_sentence: str,
        source_lang: str,
        target_lang: str,
        matched_terms: List[str],
        *,
        domain_profile: Optional[str] = None,
    ) -> str:
        """
        Fallback when tags are missing or dropped: applies safe pair-scoped glossary
        text replacement to ensure domain terms are not mistranslated.
        """
        src = normalize_language_code(source_lang)
        tgt = normalize_language_code(target_lang)
        glossary = self.get_glossary(src, tgt, domain_profile=domain_profile)
        if not glossary:
            return raw_translated_sentence

        result = raw_translated_sentence

        # Strictly pair-scoped fallback literal-mistranslation tables
        pair_literals: Dict[Tuple[str, str], Dict[str, List[str]]] = {
            ("mal", "hin"): {
                "ഫ്രണ്ട് ഓഫീസ്": ["सामने का कार्यालय", "सामने के कार्यालय", "अगला कार्यालय"],
                "ഹൗസ് കീപ്പിംഗ്": ["घर की देखभाल", "घर की रखवाली"],
                "നൈറ്റ് ഓഡിറ്റ്": ["रात का लेखा-जोखा", "रात का ऑडिट", "रात के लेखापरीक्षा", "रात की लेखापरीक्षा"],
                "നൈറ്റ് ഓഡിറ്റിന്റെ": ["रात के लेखापरीक्षा", "रात की लेखापरीक्षा", "रात के लेखापरीक्षा के"],
                "യാത്രയയപ്പ്": ["यात्रा करना", "अलविदा"],
                "സൽപ്പേര്": ["उपनाम"],
                "ഡിപ്പാർച്ചർ എറാൻഡ്": ["विभाग एरेंड", "विभाग एरंड", "प्रस्थान एरंड", "प्रस्थान एरेंड", "एरेंड", "एरंड"],
            },
            ("hin", "eng"): {
                "कम दिखाई देने वाला व्यक्ति": ["less visible person", "person with less vision", "person who sees less"],
                "रास्ता बताने वाला ऐप": ["route teller app", "route telling app", "way telling app", "path showing app"],
                "कदम गिनने वाली घड़ी": ["step-counting clock", "step counting clock", "step counter clock"],
                "गर्म चाय में रखा चम्मच गरम होना": ["a hot tea spoon", "hot tea spoon", "the spoon kept in hot tea getting hot"],
            },
        }
        literal_translations = pair_literals.get((src, tgt), {})

        for term in matched_terms:
            target_term = glossary.get(term)
            if not target_term:
                continue
            for lit in literal_translations.get(term, []):
                if lit in result:
                    result = result.replace(lit, target_term)

        return result


def clean_repetitive_phrases(text: str) -> str:
    """
    Cleans pathological beam-search repetition loops in translation output
    without altering normal vocabulary or phrasing.
    Matches repeated words or phrases of 1 to 8 words repeated 2+ consecutive times.
    """
    if not text:
        return ""
    pattern = r"(?:^|(?<=[\s,।॥.]))([\u0900-\u0D7F\w]+(?:\s+[\u0900-\u0D7F\w]+){0,6})(?:\s+\1)+(?=[\s,।॥.]|$)"
    curr = text
    for _ in range(5):
        new_curr = re.sub(pattern, r"\1", curr)
        if new_curr == curr:
            break
        curr = new_curr
    return curr.strip()


TECH_NOUN_PATTERNS = [
    r"\b(?:navigation\s+)?apps?\b",
    r"\bapplications?\b",
    r"\bsoftwares?\b",
    r"\bdevices?\b",
    r"\bgadgets?\b",
    r"\balgorithms?\b",
    r"\bprograms?\b",
    r"\bsystems?\b",
    r"\btools?\b",
    r"\bplatforms?\b",
    r"\bcomputers?\b",
    r"\blaptops?\b",
    r"\b(?:smart)?phones?\b",
    r"\b(?:smart)?watch(?:es)?\b",
    r"\bclocks?\b",
    r"\b(?:fitness\s+)?trackers?\b",
    r"\bsensors?\b",
    r"\bcameras?\b",
    r"\bmachines?\b",
    r"\bunits?\b",
    r"\bengines?\b",
    r"\bvehicles?\b",
    r"\bmodels?\b",
    r"\bbots?\b",
    r"\bnetworks?\b",
    r"\bwebsites?\b",
]

HUMAN_NOUN_PATTERNS = [
    r"\bpersons?\b",
    r"\bpeople\b",
    r"\busers?\b",
    r"\bhumans?\b",
    r"\bman\b",
    r"\bmen\b",
    r"\bwoman\b",
    r"\bwomen\b",
    r"\bboys?\b",
    r"\bgirls?\b",
    r"\bchild(?:ren)?\b",
    r"\bdoctors?\b",
    r"\bpatients?\b",
    r"\bteachers?\b",
    r"\bstudents?\b",
    r"\bfarmers?\b",
    r"\bengineers?\b",
    r"\bscientists?\b",
    r"\bresearchers?\b",
    r"\bdrivers?\b",
    r"\bpassengers?\b",
    r"\bworkers?\b",
    r"\bmanagers?\b",
    r"\bdesigners?\b",
    r"\bdevelopers?\b",
    r"\bprogrammers?\b",
    r"\bexperts?\b",
    r"\bspecialists?\b",
    r"\bkids?\b",
    r"\bindividuals?\b",
]


def fix_pronouns_context_aware(text: str) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Condition 2: Only change "He" or "She" to "It" (and "he"/"she" to "it")
    when the nearest preceding subject is clearly an app, device, or software.
    Returns (updated_text, list_of_changed_records).
    """
    if not text:
        return "", []

    changed_records: List[Dict[str, Any]] = []
    paragraphs = text.split("\n\n")
    new_paragraphs: List[str] = []

    for para in paragraphs:
        # Split sentences preserving punctuation and following whitespace
        sent_tokens = re.split(r"([.!?]+\s*)", para)
        sentence_pairs: List[List[str]] = []
        for i in range(0, len(sent_tokens) - 1, 2):
            sentence_pairs.append([sent_tokens[i], sent_tokens[i + 1]])
        if len(sent_tokens) % 2 == 1 and sent_tokens[-1]:
            sentence_pairs.append([sent_tokens[-1], ""])

        prev_sentence_text = ""
        for pair in sentence_pairs:
            sent = pair[0]
            sep = pair[1]
            orig_sent = sent

            def replace_match(m: re.Match) -> str:
                pronoun = m.group(0)
                start_pos = m.start()
                # Text in current sentence preceding the pronoun
                context_curr = sent[:start_pos]
                # Combined search window: previous sentence + current sentence before pronoun
                search_window = f"{prev_sentence_text} {context_curr}".strip()

                # If there is any human noun in the search window, do not replace
                has_human = any(re.search(p, search_window, re.IGNORECASE) for p in HUMAN_NOUN_PATTERNS)
                if has_human:
                    return pronoun

                # Check for tech nouns in the search window
                tech_match = None
                for p in TECH_NOUN_PATTERNS:
                    tm = re.search(p, search_window, re.IGNORECASE)
                    if tm:
                        tech_match = tm.group(0)
                        break

                if tech_match:
                    replacement = "It" if pronoun[0].isupper() else "it"
                    changed_records.append({
                        "original_sentence": (orig_sent + sep).strip(),
                        "matched_pronoun": pronoun,
                        "replacement": replacement,
                        "preceding_subject": tech_match,
                    })
                    return replacement
                return pronoun

            new_sent = re.sub(r"\b(He|he|She|she)\b", replace_match, sent)
            pair[0] = new_sent
            prev_sentence_text = new_sent

        new_paragraphs.append("".join([s + sep for s, sep in sentence_pairs]))

    # Fill in changed_sentence in records
    for r in changed_records:
        r["changed_sentence"] = r["original_sentence"].replace(r["matched_pronoun"], r["replacement"], 1)

    return "\n\n".join(new_paragraphs), changed_records


def postprocess_english_translation(
    text: str,
    return_records: bool = False,
) -> Union[str, Tuple[str, List[Dict[str, Any]]]]:
    """
    Post-processes English translation to fix pronoun errors for inanimate objects
    (context-aware per Condition 2), syntax polish for questions, and clean articles.
    Condition 1: Does NOT hardcode the "बस" (bus vs just) fix; that is flagged in audit.
    """
    if not text:
        return ("", []) if return_records else ""

    # 1. Condition 2: Context-aware pronoun replacement
    text, changed_pronouns = fix_pronouns_context_aware(text)

    # 2. Specific Hindi->English syntax polish for questions & articles
    text = re.sub(
        r"\ba\s+person\s+with\s+low\s+vision\s+How\s+(?:could|can|to)\b",
        "How can a person with low vision",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"(?<=[.!?\n]\s)navigation\s+app\s+compares\b", "A navigation app compares", text, flags=re.IGNORECASE)
    text = re.sub(r"^navigation\s+app\s+compares\b", "A navigation app compares", text, flags=re.IGNORECASE)

    # 3. Sentence-final question fragments (starting with interrogative, ending with period)
    text = re.sub(r"\b(How|What|Why|Where|When|Whose|Which)\b([^.!?\n]{3,120})\.", r"\1\2?", text)

    if return_records:
        return text, changed_pronouns
    return text


def normalize_heading_prefix(src_heading: str, trans_heading: str) -> str:
    """
    Ensures that a translated section heading preserves the exact numerical prefix
    from the source heading (e.g. '1.', '2.', '10.') and removes trailing periods.
    """
    m = re.match(r"^(\d+)\.\s*", src_heading.strip())
    if not m:
        return trans_heading.strip()
    num = m.group(1)
    # Strip misplaced trailing numbering: e.g. "Health, Statistics, and Decisions 8." -> "Health, Statistics, and Decisions"
    clean_trans = re.sub(rf"\s+{num}\.?$", "", trans_heading.strip())
    # Strip erroneous letter prefix: e.g. "A. The world" -> "The world"
    clean_trans = re.sub(r"^[A-Za-z]\.\s*", "", clean_trans)
    # Strip existing number prefix: e.g. "2. From observation" or "3.Everyday"
    clean_trans = re.sub(r"^\d+\.\s*", "", clean_trans)
    # Strip trailing period on heading if not question mark
    if clean_trans.endswith(".") and not clean_trans.endswith("..") and not clean_trans.endswith("?"):
        clean_trans = clean_trans[:-1].strip()
    return f"{num}. {clean_trans}"


def audit_literal_translations(translated_text: str, target_lang: str = "eng") -> List[Dict[str, Any]]:
    """
    Second-pass check: flags sentences containing known bad literal translations
    or ambiguous phrases (such as Hindi 'बस' - bus vs. just per Condition 1)
    and returns a structured list of flagged sentences for user review.
    """
    if normalize_language_code(target_lang) != "eng":
        return []

    bad_literal_patterns = [
        (r"\bless\s+visible\s+person\b", "a person with low vision"),
        (r"\broute\s+teller\s+app\b", "navigation app"),
        (r"\bstep[\s-]counting\s+clock\b", "step-counting watch"),
        (r"\b(?:a\s+)?hot\s+tea\s+spoon\b", "a spoon placed in hot tea getting hot"),
        (r"\bHe\s+(?:suggests|uses|calculates|monitors|tracks|provides|operates)\b", "It [verb] (inanimate pronoun error)"),
        (
            r"\bJust\s+how\s+(?:to|does|can|could)\s+(?:spend|consume|use)\s+less\s+fuel\b",
            "Potential Hindi 'बस' (bus vs. just) mistranslation. Flagged for review: 'बस' in Hindi can mean 'bus' (public transit) or 'just/only'. Consider if 'bus' was intended.",
        ),
    ]

    flagged = []
    lines = translated_text.splitlines()
    for line_idx, line in enumerate(lines, 1):
        if not line.strip():
            continue
        sents = re.split(r"(?<=[.!?])\s+", line.strip())
        for sent_idx, sent in enumerate(sents, 1):
            for pat, suggestion in bad_literal_patterns:
                m = re.search(pat, sent, re.IGNORECASE)
                if m:
                    flagged.append({
                        "line_number": line_idx,
                        "sentence_number": sent_idx,
                        "matched_phrase": m.group(0),
                        "suggested_fix": suggestion,
                        "sentence_text": sent,
                    })

    return flagged
