"""
translation/unified_glossary.py
-----------------------------
Phase 20: Single Source of Truth for Unified Glossary Resolution,
True Unicode Boundary Matching, Protected-Span Shielding, and
Deterministic Post-Translation / Pre-PDF-Export Enforcement.

Fixes two systemic defects across KLINGUA AI:
  1. Python `re` treats Indic combining marks (matras, virama/halant, nukta,
     anusvara, candrabindu, Arabic/Urdu diacritics, ZWJ/ZWNJ) as non-word
     characters (`\\W`), causing `\\b` and `(?<!\\w)...(?!\\w)` to miss
     matra-ending terms and falsely match prefixes inside longer words
     (e.g. `देश` inside `देशों`, `कर` inside `करी`, `योग` inside `उपयोग`),
     and causing dotted abbreviations (`Ph.M.`, `Dr.`) to fail `\\b`.
  2. Consolidates all 4 glossary layers into one deterministic precedence chain:
       Layer 1 (lowest):  Static `GlossaryManager` JSON (`glossaries/` + opt-in
                          domain glossary strictly gated by `(src, tgt, domain)`).
       Layer 2:           Pass-0 Track-2 Book Bible proper-entity locks.
       Layer 3:           Tenant-isolated SQLite `TerminologyStore` approved rows.
       Layer 4 (highest): Explicit caller/user overrides (`extra_glossary`).

100% pure-Python stdlib — zero `PySide6`, zero `ui/`, zero `streamlit` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import unicodedata

from translation.domain_profiles import (
    DEFAULT_DOMAIN_PROFILE,
    HOSPITALITY_DOMAIN_PROFILE,
    normalize_domain_profile,
)
from translation.indictrans2_mapping import normalize_language_code


# Unicode combining marks (Mn/Mc), vowel signs (matras), virama/halant, nukta,
# anusvara, candrabindu, Arabic/Urdu diacritics, and ZWJ/ZWNJ joiners.
_INDIC_AND_COMBINING_MARKS = (
    "\u0300-\u036f"                                  # Combining Diacritical Marks
    "\u0900-\u0903\u093a-\u094f\u0951-\u0957\u0962-\u0963"  # Devanagari
    "\u0981-\u0983\u09bc\u09be-\u09cd\u09d7\u09e2-\u09e3"   # Bengali / Assamese
    "\u0a01-\u0a03\u0a3c\u0a3e-\u0a4d\u0a51\u0a70-\u0a71"   # Gurmukhi
    "\u0a81-\u0a83\u0abc\u0abe-\u0acd\u0ae2-\u0ae3"         # Gujarati
    "\u0b01-\u0b03\u0b3c\u0b3e-\u0b4d\u0b55-\u0b57\u0b62-\u0b63"  # Oriya
    "\u0b82\u0bbe-\u0bcd\u0bd7"                             # Tamil
    "\u0c00-\u0c04\u0c3c\u0c3e-\u0c4d\u0c55-\u0c56\u0c62-\u0c63"  # Telugu
    "\u0c81-\u0c83\u0cbc\u0cbe-\u0ccd\u0cd5-\u0cd6\u0ce2-\u0ce3"  # Kannada
    "\u0d00-\u0d03\u0d3b-\u0d3c\u0d3e-\u0d4d\u0d57\u0d62-\u0d63"  # Malayalam
    "\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed"         # Arabic / Urdu
    "\u200c\u200d"                                          # ZWNJ / ZWJ
)

_UNICODE_WORD_CLASS = f"[\\w{_INDIC_AND_COMBINING_MARKS}]"

_HINDI_POSTPOSITIONS_RE = re.compile(
    r"^\s*[\"'\)\]]?\s*(?:से|में|को|के|का|की|पर|ने|तक|पे|लिए|लिये)(?=$|[^\w"
    + _INDIC_AND_COMBINING_MARKS
    + r"])"
)

_HOSPITALITY_ACRONYM_MAP: Dict[str, str] = {
    "PMS": "PMS (प्रॉपर्टी मैनेजमेंट सिस्टम)",
    "POS": "POS (प्वाइंट ऑफ सेल)",
    "GDS": "GDS (ग्लोबल डिस्ट्रीब्यूशन सिस्टम)",
    "CRS": "CRS (सेंट्रल रिजर्वेशन सिस्टम)",
    "OTA": "OTA (ऑनलाइन ट्रैवल एजेंट)",
    "FIT": "FIT (फ्री इंडिपेंडेंट ट्रैवलर)",
    "EDP": "EDP",
    "CIP": "CIP",
    "VIP": "VIP",
}

# Strictly pair-scoped fallback literal-mistranslation tables.
_PAIR_LITERAL_ALIASES: Dict[Tuple[str, str], Dict[str, List[str]]] = {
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

_HOSPITALITY_EN_HI_ALIASES: Dict[str, List[str]] = {
    "front office": ["सामने का कार्यालय", "सामने के कार्यालय", "अग्रिम कार्यालय"],
    "front desk": ["सामने की मेज", "आगे की मेज"],
    "housekeeping": ["घर की देखभाल", "घर की रखवाली"],
    "night audit": ["रात की लेखापरीक्षा", "रात के लेखापरीक्षा"],
    "room service": ["कक्ष सेवा", "कमरा सेवा"],
    "check-in": ["जांच में"],
    "check-out": ["जांच बाहर"],
}

# Protected spans shielded during glossary masking / deterministic replacement so
# URLs, emails, math/LaTeX expressions, and existing placeholders are NEVER mutated.
_PROTECTED_SPAN_RE = re.compile(
    r"\$\$[\s\S]+?\$\$"
    r"|\\\[[\s\S]+?\\\]"
    r"|\\\([\s\S]+?\\\)"
    r"|(?<!\\)\$[^$\n]{1,120}\$"
    r"|⟦#[^⟧]+#⟧"
    r"|⟪[^⟫]+⟫"
    r"|\[[TE]\d+\]"
    r"|__TERM_\d+__"
    r"|(?:https?://|www\.)[^\s,;<>()]+"
    r"|[A-Za-z0-9_.+-]+@[A-Za-z0-9-]+\.[A-Za-z0-9-.]+"
)

_DEV_DIGIT_MAP = {
    "0": "०", "1": "१", "2": "२", "3": "३", "4": "४",
    "5": "५", "6": "६", "7": "७", "8": "८", "9": "९",
}
_TAG_RESTORE_RE = re.compile(
    r"⟦#\s*(\d{3,4})\s*#⟧"
    r"|[\[\［【〔〚\(（]\s*(?:[Tt]|टी|ट|थ)?\s*(\d{3,4}|[\u0966-\u096F]{3,4})\s*[\]\］】〕〛\)）]?"
    r"|(?:_\s*){1,2}TERM\s*_\s*(\d+)(?:\s*_){1,2}"
    r"|\[\s*TERM\s*_\s*(\d+)\s*\]"
    r"|\[\s*T\s*(\d+)\s*\]"
)


def is_unicode_word_char(ch: str) -> bool:
    """True for letters, digits, combining marks (Mn/Mc), underscore, and Indic ZWJ/ZWNJ."""
    if not ch:
        return False
    if ch in ("_", "\u200c", "\u200d"):
        return True
    cat = unicodedata.category(ch)
    return cat[0] in ("L", "N") or cat in ("Mn", "Mc")


def normalize_unicode_text(text: str) -> str:
    """NFC-normalizes text so precomposed and decomposed Indic/nukta sequences match identically."""
    if not text:
        return ""
    return unicodedata.normalize("NFC", text)


def normalize_lookup_key(term: str) -> str:
    """Canonical lowercase NFC lookup key folding curly quotes/apostrophes, NBSP, and whitespace."""
    s = normalize_unicode_text(term)
    if not s:
        return ""
    s = s.replace("\u2019", "'").replace("\u2018", "'")
    s = s.replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("\u00a0", " ")
    return " ".join(s.split()).strip().lower()


def _build_flexible_escaped_body(term_nfc: str) -> str:
    """Escapes `term_nfc` while allowing whitespace runs and straight/curly apostrophe parity."""
    parts: List[str] = []
    i = 0
    n = len(term_nfc)
    while i < n:
        ch = term_nfc[i]
        if ch.isspace() or ch == "\u00a0":
            while i < n and (term_nfc[i].isspace() or term_nfc[i] == "\u00a0"):
                i += 1
            parts.append(r"\s+")
            continue
        if ch in ("'", "\u2019", "\u2018"):
            parts.append(r"['\u2019\u2018]")
            i += 1
            continue
        parts.append(re.escape(ch))
        i += 1
    return "".join(parts)


@lru_cache(maxsize=4096)
def compile_unicode_term_pattern(term: str, *, case_sensitive: bool = False) -> re.Pattern[str]:
    """
    Compiles a Unicode-aware boundary regex for `term`:
      - NFC-normalizes `term` and trims outer whitespace.
      - Prepends `(?<!{_UNICODE_WORD_CLASS})` when `term[0]` is a Unicode word/mark char.
      - Always appends `(?!{_UNICODE_WORD_CLASS})` so dotted terms (`Ph.M.`, `Dr.`),
        symbols (`C++`), and Indic matra/virama/nukta endings match cleanly while
        never matching prefixes inside longer words (`देश` ∉ `देशों`, `कर` ∉ `करी`,
        `योग` ∉ `उपयोग`/`योगी`, `rat` ∉ `strategy`).
    """
    clean = normalize_unicode_text(term).strip()
    if not clean:
        return re.compile(r"(?!x)x")
    body = _build_flexible_escaped_body(clean)
    prefix = f"(?<!{_UNICODE_WORD_CLASS})" if is_unicode_word_char(clean[0]) else ""
    suffix = f"(?!{_UNICODE_WORD_CLASS})"
    flags = 0 if case_sensitive else re.IGNORECASE
    return re.compile(f"{prefix}{body}{suffix}", flags)


def _shield_protected_spans(text: str) -> Tuple[str, Dict[str, str]]:
    """Replaces URLs, emails, LaTeX/math formulas, and placeholder tokens with sentinels."""
    vault: Dict[str, str] = {}
    if not text:
        return "", vault

    def _stash(m: re.Match[str]) -> str:
        tok = f"\x00UGSHIELD{len(vault):04d}\x00"
        vault[tok] = m.group(0)
        return tok

    return _PROTECTED_SPAN_RE.sub(_stash, text), vault


def _unshield_protected_spans(text: str, vault: Dict[str, str]) -> str:
    """Restores all sentinel tokens created by `_shield_protected_spans`."""
    if not text or not vault:
        return text
    out = text
    for tok, orig in vault.items():
        if tok in out:
            out = out.replace(tok, orig)
    return out


def _dev_digits_to_ascii(s: str) -> str:
    rev = {v: k for k, v in _DEV_DIGIT_MAP.items()}
    return "".join(rev.get(ch, ch) for ch in s)


@dataclass
class UnifiedGlossary:
    """
    Merged, language- and domain-isolated glossary with true Unicode matching
    and deterministic enforcement across masking, Pass-2 LLM polish, retries,
    diagram labels, offline enhancer, RAG rebuild, and PDF export.
    """

    source_lang: str
    target_lang: str
    domain_profile: str = DEFAULT_DOMAIN_PROFILE
    terms: Dict[str, str] = field(default_factory=dict)
    oblique_terms: Dict[str, str] = field(default_factory=dict)
    case_sensitive_terms: Set[str] = field(default_factory=set)
    entity_locks: Dict[str, str] = field(default_factory=dict)
    target_aliases: Dict[str, List[str]] = field(default_factory=dict)
    source_layers: Dict[str, int] = field(default_factory=dict)
    _sorted_cache: Optional[List[str]] = field(default=None, init=False, repr=False)
    _norm_to_canon: Dict[str, str] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self.source_lang = normalize_language_code(self.source_lang) or "eng"
        self.target_lang = normalize_language_code(self.target_lang) or "hin"
        self.domain_profile = normalize_domain_profile(self.domain_profile, default=DEFAULT_DOMAIN_PROFILE)
        self._rebuild_caches()

    def _rebuild_caches(self) -> None:
        # NFC-normalize stored keys and values while preserving original casing.
        norm_terms: Dict[str, str] = {}
        norm_keys: Dict[str, str] = {}
        for k, v in self.terms.items():
            ck = normalize_unicode_text(str(k or "")).strip()
            cv = normalize_unicode_text(str(v or "")).strip()
            if not ck or not cv:
                continue
            norm_terms[ck] = cv
            norm_keys[normalize_lookup_key(ck)] = cv
        self.terms = norm_terms
        self._norm_to_canon = norm_keys
        self._sorted_cache = sorted(self.terms.keys(), key=len, reverse=True)

        clean_obl: Dict[str, str] = {}
        for k, v in self.oblique_terms.items():
            ck = normalize_unicode_text(str(k or "")).strip()
            cv = normalize_unicode_text(str(v or "")).strip()
            if ck and cv:
                clean_obl[ck] = cv
        self.oblique_terms = clean_obl

        clean_ent: Dict[str, str] = {}
        for k, v in self.entity_locks.items():
            ck = normalize_unicode_text(str(k or "")).strip()
            cv = normalize_unicode_text(str(v or "")).strip()
            if ck and cv:
                clean_ent[ck] = cv
        self.entity_locks = clean_ent

        clean_aliases: Dict[str, List[str]] = {}
        for k, vals in self.target_aliases.items():
            nk = normalize_lookup_key(str(k or ""))
            if not nk:
                continue
            cleaned_vals = [
                normalize_unicode_text(str(x or "")).strip()
                for x in (vals or [])
                if str(x or "").strip()
            ]
            if cleaned_vals:
                clean_aliases[nk] = cleaned_vals
        self.target_aliases = clean_aliases

    @property
    def has_terms(self) -> bool:
        return bool(self.terms)

    @property
    def sorted_terms(self) -> List[str]:
        if self._sorted_cache is None:
            self._sorted_cache = sorted(self.terms.keys(), key=len, reverse=True)
        return self._sorted_cache

    def _get_oblique_for_term(self, src_term: str) -> Optional[str]:
        if self.target_lang != "hin":
            return None
        val = self.oblique_terms.get(src_term)
        if val:
            return val
        lk = normalize_lookup_key(src_term)
        for ok, ov in self.oblique_terms.items():
            if normalize_lookup_key(ok) == lk:
                return ov
        return None

    def _choose_form_for_context(self, src_term: str, canon_tgt: str, text_after: str) -> str:
        obl = self._get_oblique_for_term(src_term)
        if obl and _HINDI_POSTPOSITIONS_RE.match(text_after):
            return obl
        return canon_tgt

    def merge_updates(
        self,
        updates: Dict[str, str],
        *,
        layer: int = 4,
        as_entity_lock: bool = False,
    ) -> None:
        """Merges higher-precedence terms (replacing same normalized key when `layer >= existing`)."""
        if not updates:
            return
        changed = False
        # Build quick map from normalized key -> existing raw key
        nk_to_raw: Dict[str, str] = {normalize_lookup_key(k): k for k in list(self.terms.keys())}
        for raw_k, raw_v in updates.items():
            ck = normalize_unicode_text(str(raw_k or "")).strip()
            cv = normalize_unicode_text(str(raw_v or "")).strip()
            if not ck or not cv:
                continue
            nk = normalize_lookup_key(ck)
            prev_layer = int(self.source_layers.get(nk, 0))
            if nk in nk_to_raw and layer < prev_layer:
                continue
            if nk in nk_to_raw and nk_to_raw[nk] != ck:
                self.terms.pop(nk_to_raw[nk], None)
            self.terms[ck] = cv
            self.source_layers[nk] = layer
            nk_to_raw[nk] = ck
            if as_entity_lock:
                self.entity_locks[ck] = cv
            changed = True
        if changed:
            self._rebuild_caches()

    def find_matching_terms(
        self,
        source_text: str,
        *,
        max_terms: Optional[int] = None,
    ) -> Dict[str, str]:
        """Returns ordered `(src_term -> canon_tgt)` matching `source_text` (longest-first)."""
        src_nfc = normalize_unicode_text(source_text)
        if not src_nfc.strip() or not self.terms:
            return {}
        shielded_src, _ = _shield_protected_spans(src_nfc)
        matched: Dict[str, str] = {}
        seen_nk: Set[str] = set()
        for term in self.sorted_terms:
            nk = normalize_lookup_key(term)
            if nk in seen_nk:
                continue
            case_sens = term in self.case_sensitive_terms
            pat = compile_unicode_term_pattern(term, case_sensitive=case_sens)
            if pat.search(shielded_src):
                matched[term] = self.terms[term]
                seen_nk.add(nk)
                if max_terms is not None and len(matched) >= int(max_terms):
                    break
        return matched

    def mask_for_translation(
        self,
        text: str,
        *,
        start_index: int = 800,
        max_tags: int = 40,
    ) -> Tuple[str, Dict[int, Tuple[str, str]]]:
        """
        Shields protected spans, NFC-normalizes, and replaces matched glossary terms
        longest-first with `⟦#{idx:03d}#⟧` placeholders.
        Returns `(masked_text, {offset: (orig_matched, canonical_target)})`.
        """
        if not text or not self.terms:
            return text, {}
        nfc_txt = normalize_unicode_text(text)
        shielded, vault = _shield_protected_spans(nfc_txt)
        tag_map: Dict[int, Tuple[str, str]] = {}
        tag_src_term: Dict[int, str] = {}
        # Store placeholder->value in local vault so later shorter terms never match inside tags!
        tag_vault: Dict[str, str] = {}
        counter = 0
        work = shielded

        for term in self.sorted_terms:
            if counter >= max_tags:
                break
            case_sens = term in self.case_sensitive_terms
            pat = compile_unicode_term_pattern(term, case_sensitive=case_sens)
            if not pat.search(work):
                continue
            matches = list(pat.finditer(work))
            if not matches:
                continue
            canon_tgt = self.terms[term]
            for m in reversed(matches):
                if counter >= max_tags:
                    break
                orig_matched = m.group(0)
                idx = counter
                tag = f"⟦#{start_index + idx:03d}#⟧"
                sent = f"\x00UGTAG{idx:04d}\x00"
                tag_vault[sent] = tag
                tag_map[idx] = (orig_matched, canon_tgt)
                tag_src_term[idx] = term
                s_i, e_i = m.span()
                work = work[:s_i] + sent + work[e_i:]
                counter += 1

        # Save source-term hints on tag_map lookup only when needed? Keep signature clean
        # by storing src_term alongside via private oblique lookup during restore using orig_matched.
        for sent, tag in tag_vault.items():
            work = work.replace(sent, tag)
        work = _unshield_protected_spans(work, vault)
        return work, tag_map

    def restore_from_translation(
        self,
        translated_text: str,
        tag_map: Dict[int, Tuple[str, str]],
        *,
        start_index: int = 800,
    ) -> Tuple[str, bool]:
        """
        Restores `⟦#...#⟧` (and common model-warped bracket/Devanagari-digit variants)
        selecting Hindi oblique form before Hindi postpositions when available.
        Returns `(restored_text, all_restored)`.
        """
        if not translated_text or not tag_map:
            return translated_text, True
        restored_indices: Set[int] = set()
        work = normalize_unicode_text(translated_text)

        def _repl(m: re.Match[str]) -> str:
            raw_num = m.group(1) or m.group(2) or m.group(3) or m.group(4) or m.group(5)
            if raw_num is None:
                return m.group(0)
            ascii_num = _dev_digits_to_ascii(raw_num.strip())
            try:
                num_val = int(ascii_num)
            except ValueError:
                return m.group(0)
            if m.group(1) is not None or m.group(2) is not None:
                idx = num_val - start_index if num_val >= start_index else -1
            else:
                idx = num_val
            if idx not in tag_map:
                return m.group(0)
            orig_matched, canon_tgt = tag_map[idx]
            restored_indices.add(idx)
            after_txt = work[m.end() :]
            return self._choose_form_for_context(orig_matched, canon_tgt, after_txt)

        out = _TAG_RESTORE_RE.sub(_repl, work)
        all_restored = len(restored_indices) == len(tag_map)
        return out, all_restored

    def _heal_entity_variants(
        self,
        en_ent: str,
        canon_tgt: str,
        tgt_text: str,
    ) -> Tuple[str, int]:
        """Heals partial Latin leaks and close target-script transliteration drift for locked entities."""
        result = tgt_text
        replaced = 0
        en_parts = en_ent.split()
        tgt_parts = canon_tgt.split()

        # Partial Latin token leaks (e.g. `श्याम सुंदर Acharya` -> `श्याम सुंदर आचार्य`)
        if len(en_parts) == len(tgt_parts) and len(en_parts) >= 2:
            for ep, tp in zip(en_parts, tgt_parts):
                if len(ep) >= 4:
                    pat_ep = compile_unicode_term_pattern(ep, case_sensitive=False)
                    if pat_ep.search(result):
                        result, n_sub = pat_ep.subn(lambda _m, r=tp: r, result)
                        replaced += n_sub

        # Multi-word transliteration drift sharing canonical surname or leading tokens
        if len(tgt_parts) >= 2:
            canon_last = tgt_parts[-1]
            canon_given = " ".join(tgt_parts[:-1])
            n_given = len(tgt_parts) - 1
            wb = _UNICODE_WORD_CLASS
            span_pat = re.compile(
                rf"(?<!{wb})((?:[^\s,.;:!?।॥()\[\]\"']+\s+){{{n_given}}})"
                + re.escape(canon_last)
                + rf"(?!{wb})"
            )

            def _heal_given(m: re.Match[str]) -> str:
                nonlocal replaced
                cand_given = m.group(1).strip()
                if cand_given == canon_given or cand_given in ("डॉ.", "प्रो.", "श्री", "श्रीमती"):
                    return m.group(0)
                sim = SequenceMatcher(None, canon_given, cand_given).ratio()
                if sim >= 0.56 and (canon_given[0] == cand_given[0] or sim >= 0.68):
                    replaced += 1
                    return canon_tgt
                return m.group(0)

            result = span_pat.sub(_heal_given, result)

            canon_first = " ".join(tgt_parts[:-1])
            canon_tail = tgt_parts[-1]
            if len(canon_tail) >= 3:
                lead_pat = re.compile(
                    rf"(?<!{wb})"
                    + re.escape(canon_first)
                    + r"\s+([^\s,.;:!?।॥()\[\]\"']{2,})(?!"
                    + wb
                    + r")"
                )

                def _heal_tail(m: re.Match[str]) -> str:
                    nonlocal replaced
                    cand_tail = m.group(1).strip()
                    if cand_tail == canon_tail:
                        return m.group(0)
                    sim_t = SequenceMatcher(None, canon_tail, cand_tail).ratio()
                    if sim_t >= 0.60 and (canon_tail[0] == cand_tail[0] or sim_t >= 0.72):
                        replaced += 1
                        return canon_tgt
                    return m.group(0)

                result = lead_pat.sub(_heal_tail, result)

        return result, replaced

    def enforce_deterministic(
        self,
        source_text: str,
        translated_text: str,
        *,
        is_human_locked: bool = False,
        allow_source_free_leak_fix: bool = False,
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Deterministically enforces locked glossary terms on `translated_text` using
        Unicode-aware boundaries and protected-span shielding (URLs, emails, LaTeX/math,
        placeholders).

        Guarantees:
          - If `is_human_locked=True`, returns `translated_text` untouched.
          - Replaces untranslated source-term leaks with the locked canonical target term
            (selecting oblique form before Hindi postpositions when `target_lang == "hin"`).
          - Repairs known target aliases / literal-mistranslation variants.
          - Heals Pass-0 Track-2 entity-lock phonetic variants across all non-English targets.
          - Never touches URLs, emails, math formulas, or placeholders.
        """
        stats: Dict[str, Any] = {
            "applied_count": 0,
            "skipped_human_locked": bool(is_human_locked),
            "matched_source_terms": [],
            "replaced_terms": [],
            "missing_terms": [],
        }
        if is_human_locked or not translated_text or not self.terms:
            return translated_text, stats

        src_nfc = normalize_unicode_text(source_text)
        tgt_nfc = normalize_unicode_text(translated_text)
        work, vault = _shield_protected_spans(tgt_nfc)

        if src_nfc.strip():
            matched = self.find_matching_terms(src_nfc)
        elif allow_source_free_leak_fix:
            matched = {}
            seen_nk: Set[str] = set()
            for k in self.sorted_terms:
                nk = normalize_lookup_key(k)
                v = self.terms[k]
                if nk in seen_nk or nk == normalize_lookup_key(v):
                    continue
                pat_k = compile_unicode_term_pattern(k, case_sensitive=(k in self.case_sensitive_terms))
                if pat_k.search(work):
                    matched[k] = v
                    seen_nk.add(nk)
        else:
            return translated_text, stats

        if not matched:
            return translated_text, stats

        stats["matched_source_terms"] = list(matched.keys())
        replaced_set: List[str] = []
        missing_list: List[str] = []
        total_applied = 0

        for src_term, canon_tgt in matched.items():
            nk = normalize_lookup_key(src_term)
            canon_nk = normalize_lookup_key(canon_tgt)
            case_sens = src_term in self.case_sensitive_terms
            term_changed = False

            # 1. Untranslated source-term leak replacement (longest-first).
            if nk != canon_nk:
                pat_src = compile_unicode_term_pattern(src_term, case_sensitive=case_sens)
                if pat_src.search(work):
                    def _sub_src(m: re.Match[str], _st: str = src_term, _ct: str = canon_tgt) -> str:
                        after_txt = m.string[m.end() :]
                        return self._choose_form_for_context(_st, _ct, after_txt)

                    work, n_sub = pat_src.subn(_sub_src, work)
                    if n_sub > 0:
                        total_applied += n_sub
                        term_changed = True

            # 2. Known target aliases / literal-mistranslation repair.
            for alias in self.target_aliases.get(nk, []):
                if normalize_lookup_key(alias) == canon_nk:
                    continue
                pat_al = compile_unicode_term_pattern(alias, case_sensitive=False)
                if pat_al.search(work):
                    def _sub_al(m: re.Match[str], _st: str = src_term, _ct: str = canon_tgt) -> str:
                        after_txt = m.string[m.end() :]
                        return self._choose_form_for_context(_st, _ct, after_txt)

                    work, n_al = pat_al.subn(_sub_al, work)
                    if n_al > 0:
                        total_applied += n_al
                        term_changed = True

            # 3. Entity-lock phonetic transliteration drift healing.
            if src_term in self.entity_locks and self.target_lang not in ("eng", "en"):
                work, n_ent = self._heal_entity_variants(src_term, canon_tgt, work)
                if n_ent > 0:
                    total_applied += n_ent
                    term_changed = True

            if term_changed:
                replaced_set.append(src_term)

            # 4. Track whether canonical target term (or its oblique form) is present.
            present = bool(compile_unicode_term_pattern(canon_tgt, case_sensitive=False).search(work))
            if not present:
                obl = self._get_oblique_for_term(src_term)
                if obl:
                    present = bool(compile_unicode_term_pattern(obl, case_sensitive=False).search(work))
            if not present:
                missing_list.append(src_term)

        stats["applied_count"] = total_applied
        stats["replaced_terms"] = replaced_set
        stats["missing_terms"] = missing_list
        final_out = _unshield_protected_spans(work, vault)
        return final_out, stats


def resolve_unified_glossary(
    *,
    source_lang: str,
    target_lang: str,
    domain_profile: str = DEFAULT_DOMAIN_PROFILE,
    glossary_manager: Optional[Any] = None,
    tenant_id: Optional[str] = None,
    book_context: str = "",
    terminology_db_path: Optional[Path] = None,
    entity_locks: Optional[Dict[str, str]] = None,
    extra_glossary: Optional[Dict[str, str]] = None,
    target_aliases: Optional[Dict[str, List[str]]] = None,
) -> UnifiedGlossary:
    """
    Builds a single language- & domain-isolated `UnifiedGlossary` merging:
      1. Static `GlossaryManager` JSON (`glossaries/` + opt-in domain file).
      2. Pass-0 Track-2 `entity_locks`.
      3. Approved SQLite `TerminologyStore` rows (when `tenant_id` is supplied).
      4. Explicit caller/user `extra_glossary` overrides (highest precedence).
    """
    norm_src = normalize_language_code(source_lang) or "eng"
    norm_tgt = normalize_language_code(target_lang) or "hin"
    norm_dom = normalize_domain_profile(domain_profile, default=DEFAULT_DOMAIN_PROFILE)

    ug = UnifiedGlossary(
        source_lang=norm_src,
        target_lang=norm_tgt,
        domain_profile=norm_dom,
    )

    if norm_src == norm_tgt:
        # Same-language pair skips static/DB translation glossaries, while still
        # honoring explicit caller house-style overrides (`extra_glossary`).
        if extra_glossary:
            ug.merge_updates(extra_glossary, layer=4)
            ug._rebuild_caches()
        return ug

    # Layer 1: Static GlossaryManager JSON + opt-in hospitality acronyms (strictly gated).
    try:
        if glossary_manager is None:
            from translation.indic_text_processor import GlossaryManager
            gm = GlossaryManager(domain_profile=norm_dom)
        else:
            gm = glossary_manager
        base_terms = dict(gm.get_glossary(norm_src, norm_tgt, domain_profile=norm_dom) or {})
        base_obl = dict(gm.get_oblique_glossary(norm_src, norm_tgt, domain_profile=norm_dom) or {})
        if norm_tgt == "hin" and norm_dom == HOSPITALITY_DOMAIN_PROFILE:
            for acr, rep in _HOSPITALITY_ACRONYM_MAP.items():
                base_terms.setdefault(acr, rep)
        ug.oblique_terms.update(base_obl)
        ug.merge_updates(base_terms, layer=1)
    except Exception as _gm_exc:
        from services.runtime_incident_store import record_runtime_incident as _rec_inc
        _rec_inc("translation.unified_glossary", "resolve_static_layer", _gm_exc, severity="debug")

    # Seed pair-scoped literal-mistranslation aliases (never leaking across languages/domains).
    aliases_merged: Dict[str, List[str]] = {}
    for k, vals in _PAIR_LITERAL_ALIASES.get((norm_src, norm_tgt), {}).items():
        aliases_merged[normalize_lookup_key(k)] = list(vals)
    if norm_src == "eng" and norm_tgt == "hin" and norm_dom == HOSPITALITY_DOMAIN_PROFILE:
        for k, vals in _HOSPITALITY_EN_HI_ALIASES.items():
            aliases_merged.setdefault(normalize_lookup_key(k), []).extend(vals)
    for k, vals in (target_aliases or {}).items():
        nk = normalize_lookup_key(k)
        bucket = aliases_merged.setdefault(nk, [])
        for v in vals or []:
            if v and v not in bucket:
                bucket.append(v)
    ug.target_aliases = aliases_merged

    # Layer 2: Pass-0 Track-2 Book Bible proper-entity locks.
    if entity_locks:
        ug.merge_updates(entity_locks, layer=2, as_entity_lock=True)

    # Layer 3: Tenant-isolated SQLite TerminologyStore approved rows.
    clean_tenant = str(tenant_id or "").strip()
    if clean_tenant:
        try:
            from services.terminology_store import TerminologyStore, get_terminology_store
            t_store = (
                TerminologyStore(terminology_db_path)
                if terminology_db_path is not None
                else get_terminology_store()
            )
            db_terms = t_store.export_approved_glossary(
                tenant_id=clean_tenant,
                book_context=str(book_context or "default").strip() or "default",
                source_lang=norm_src,
                target_lang=norm_tgt,
            )
            if db_terms:
                ug.merge_updates(db_terms, layer=3)
        except Exception as _ts_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("translation.unified_glossary", "resolve_terminology_store", _ts_exc, severity="debug")

    # Layer 4: Explicit caller/user overrides (highest precedence).
    if extra_glossary:
        ug.merge_updates(extra_glossary, layer=4)

    ug._rebuild_caches()
    return ug
