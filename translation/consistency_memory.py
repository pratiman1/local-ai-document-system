"""
translation/consistency_memory.py
---------------------------------
Language- and domain-aware document-level terminology consistency tracker.

- Pre-seeds strictly from the active `(source_lang, target_lang, domain_profile)` glossary
  (preventing cross-language or hospitality-to-general leakage).
- Applies hospitality Hindi literal-replacement fixes ONLY when `target_lang == "hin"`
  and `domain_profile == "hospitality"`.
- Bounds maximum stored terms (`max_terms`) to prevent unbounded RAM growth on
  300+ page documents.
"""

from collections import Counter
from difflib import SequenceMatcher
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import re

from translation.domain_profiles import (
    DEFAULT_DOMAIN_PROFILE,
    HOSPITALITY_DOMAIN_PROFILE,
    normalize_domain_profile,
)
from translation.indictrans2_mapping import normalize_language_code


_HONORIFIC_PREFIX_RE = re.compile(
    r"^(?:Dr\.?|Prof\.?|Mr\.?|Mrs\.?|Ms\.?|Shri|Smt\.?|Hon'ble|Justice|Gen\.?|Col\.?|Sir)\s+",
    re.IGNORECASE,
)

# Multi-word capitalized proper-noun spans (2 to 4 capitalized words, optionally preceded by honorific).
# Explicitly excludes single words and lowercase common nouns so Indic oblique inflections (`देशों`, `नीतियों`)
# are NEVER stiffened by rigid noun freezing!
_PROPER_NAME_SPAN_RE = re.compile(
    r"\b(?:(?:Dr\.?|Prof\.?|Mr\.?|Mrs\.?|Ms\.?|Shri|Smt\.?|Justice)\s+)?"
    r"[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,}){1,3}\b"
)

_STOP_PROPER_WORDS = frozenset({
    "The", "This", "That", "These", "Those", "There", "Here", "When", "Where", "What", "Which",
    "While", "After", "Before", "Under", "Above", "Below", "Between", "Through", "During",
    "Chapter", "Section", "Table", "Figure", "Part", "Book", "Page", "Volume", "Edition",
    "Introduction", "Conclusion", "Preface", "Acknowledgements", "References", "Bibliography",
    "Appendix", "Contents", "Index", "Summary", "Overview", "Abstract", "Notes",
    "First", "Second", "Third", "However", "Therefore", "Moreover", "Furthermore", "Although",
    "Central", "Asia", "Asian", "Post", "Soviet", "Union", "Republic", "India", "Indian",
    "Regional", "Security", "Bilateral", "Strategic", "Interests", "Countries", "Policies",
    "Printed", "Thomson", "Press", "Writers", "Choice", "Published", "New", "Delhi",
})


def build_two_track_book_glossary_lock(
    pages: Sequence[Dict[str, Any]],
    *,
    source_lang: str = "eng",
    target_lang: str = "hin",
    translate_terms_fn: Optional[Callable[[List[str]], List[str]]] = None,
    user_overrides: Optional[Dict[str, str]] = None,
    persist_path: Optional[Path] = None,
    min_occurrences: int = 2,
    max_entities: int = 40,
) -> Dict[str, Any]:
    """
    Pass-0 Two-Track Whole-Book Glossary Lock:
      - Track 1 (`track1_literals`): Unique immutable literals (URLs, emails, ISBN/ISSN, LCC/DDC, acronyms)
        detected across `pages` (masked verbatim by `token_masker.py`).
      - Track 2 (`track2_entities`): High-confidence recurring proper names (2-4 capitalized words,
        strictly capped at `max_entities` and excluding common inflecting nouns) locked to ONE single
        canonical target-script rendering across the entire book.
    """
    if persist_path is not None and Path(persist_path).is_file():
        try:
            cached = json.loads(Path(persist_path).read_text(encoding="utf-8"))
            if (
                isinstance(cached, dict)
                and cached.get("target_lang") == (normalize_language_code(target_lang) or target_lang)
                and isinstance(cached.get("track2_entities"), dict)
            ):
                if user_overrides:
                    cached["track2_entities"].update(
                        {k.strip(): v.strip() for k, v in user_overrides.items() if k.strip() and v.strip()}
                    )
                return cached
        except Exception as _load_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("translation.consistency_memory", "load_glossary_lock", _load_exc, severity="debug")

    from translation.token_masker import mask_non_translatable_tokens

    literals_seen: List[str] = []
    literals_set = set()
    entity_counts: Counter[str] = Counter()

    for pg in pages or []:
        txt = str(pg.get("text") or pg.get("original_text") or pg.get("source_text") or "")
        if not txt.strip():
            continue
        _, tmap = mask_non_translatable_tokens(txt)
        for lit in tmap.values():
            if lit and lit not in literals_set and len(literals_seen) < 200:
                literals_set.add(lit)
                literals_seen.append(lit)

        for m in _PROPER_NAME_SPAN_RE.finditer(txt):
            raw_span = m.group(0).strip().rstrip(".,;:!?")
            core_name = _HONORIFIC_PREFIX_RE.sub("", raw_span).strip()
            words = core_name.split()
            if len(words) < 2 or len(words) > 4:
                continue
            # Reject spans composed purely of generic heading/geopolitical/common words
            if all(w in _STOP_PROPER_WORDS for w in words):
                continue
            if words[0] in ("The", "This", "That", "These", "Those", "Both", "Each", "Every", "Edited", "Preface", "Copyright", "Contributors"):
                core_name = " ".join(words[1:]).strip()
                words = core_name.split()
                if len(words) < 2 or all(w in _STOP_PROPER_WORDS for w in words):
                    continue
            # Every word in a Track-2 proper name must start uppercase and have >= 2 lowercase chars
            if not all(len(w) >= 3 and w[0].isupper() and w[1:].islower() for w in words):
                continue
            entity_counts[core_name] += 1

    cap = max(1, min(60, int(max_entities)))
    min_occ = max(1, int(min_occurrences))
    selected_entities = [
        ent for ent, cnt in entity_counts.most_common(cap * 2) if cnt >= min_occ
    ][:cap]

    track2_map: Dict[str, str] = {}
    overrides = {k.strip(): v.strip() for k, v in (user_overrides or {}).items() if k.strip() and v.strip()}
    to_translate = [e for e in selected_entities if e not in overrides]

    if to_translate and callable(translate_terms_fn):
        try:
            rendered_list = translate_terms_fn(to_translate)
            for en_ent, tgt_ent in zip(to_translate, rendered_list):
                clean_tgt = re.sub(r"[।.]+$", "", str(tgt_ent or "").strip()).strip()
                # Only lock if target rendering is non-empty and not a verbatim Latin echo (for non-Latin targets)
                norm_t = normalize_language_code(target_lang) or target_lang
                if clean_tgt and (norm_t in ("eng", "en") or not re.fullmatch(r"[A-Za-z.\-\s]+", clean_tgt)):
                    track2_map[en_ent] = clean_tgt
        except Exception as _tr_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("translation.consistency_memory", "translate_track2_entities", _tr_exc, severity="warning")

    track2_map.update(overrides)

    payload = {
        "source_lang": normalize_language_code(source_lang) or source_lang,
        "target_lang": normalize_language_code(target_lang) or target_lang,
        "track1_literals": literals_seen,
        "track2_entities": track2_map,
    }
    if persist_path is not None:
        try:
            p_out = Path(persist_path)
            p_out.parent.mkdir(parents=True, exist_ok=True)
            tmp_p = p_out.with_suffix(p_out.suffix + ".tmp")
            tmp_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp_p.replace(p_out)
        except Exception as _save_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("translation.consistency_memory", "save_glossary_lock", _save_exc, severity="warning")
    return payload


class ConsistencyMemory:
    """
    In-memory document-level terminology tracker.
    Pre-seeded with approved glossary terms for the active language pair and domain
    profile, with bounded memory footprint for long documents.
    """

    def __init__(
        self,
        glossary_manager=None,
        source_lang: str = "eng",
        target_lang: str = "hin",
        domain_profile: str = DEFAULT_DOMAIN_PROFILE,
        max_terms: int = 2000,
        entity_locks: Optional[Dict[str, str]] = None,
    ):
        self.glossary_manager = glossary_manager
        self.source_lang = normalize_language_code(source_lang) or "eng"
        self.target_lang = normalize_language_code(target_lang) or "hin"
        self.domain_profile = normalize_domain_profile(domain_profile, default=DEFAULT_DOMAIN_PROFILE)
        self.max_terms = max(100, int(max_terms))

        # Mapping from lowercase source term -> canonical target term
        self._term_map: Dict[str, str] = {}
        # Original-case proper-entity locks (`"Jajneswar Sethi" -> "जज्ञेश्वर सेठी"`)
        self._entity_locks: Dict[str, str] = {}
        # Usage count per term
        self._term_counts: Dict[str, int] = {}
        # Page where term first occurred
        self._first_seen_page: Dict[str, int] = {}

        self._seed_from_glossary()
        if entity_locks:
            self.update_entity_locks(entity_locks)

    def update_entity_locks(self, entity_locks: Dict[str, str]) -> None:
        """Registers Pass-0 Track-2 canonical proper-entity renderings for all domains & scripts."""
        for en_ent, tgt_ent in (entity_locks or {}).items():
            ek = (en_ent or "").strip()
            tv = (tgt_ent or "").strip()
            if ek and tv and len(self._entity_locks) < self.max_terms:
                self._entity_locks[ek] = tv
                self.register_term(ek, tv, page_number=1)

    def _seed_from_glossary(self):
        """Pre-seeds memory strictly from the active (source_lang, target_lang, domain_profile) glossary."""
        if self.glossary_manager:
            try:
                gloss = self.glossary_manager.get_glossary(
                    self.source_lang,
                    self.target_lang,
                    domain_profile=self.domain_profile,
                )
                for term, val in gloss.items():
                    target_val = val.get("hindi") if isinstance(val, dict) else str(val)
                    if target_val:
                        self.register_term(term, target_val, page_number=1)
            except Exception as _sup_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                _rec_inc("translation.consistency_memory", "line_68", _sup_exc, severity="debug")

    def register_term(self, src_term: str, tgt_term: str, page_number: int = 1):
        """Registers a canonical source -> target term mapping within bounded memory."""
        key = (src_term or "").strip().lower()
        val = (tgt_term or "").strip()
        if not key or not val:
            return
        if key in self._term_map:
            self._term_counts[key] += 1
            return
        if len(self._term_map) >= self.max_terms:
            return
        self._term_map[key] = val
        self._term_counts[key] = 1
        self._first_seen_page[key] = page_number

    def get_target_term(self, src_term: str) -> Optional[str]:
        """Returns the canonical target term for a source term, if known."""
        return self._term_map.get((src_term or "").strip().lower())

    def get_hindi(self, en_term: str) -> Optional[str]:
        """Backward-compatible alias returning the canonical mapped term."""
        return self.get_target_term(en_term)

    def get_all_terms(self) -> Dict[str, str]:
        """Returns all currently registered terms."""
        return dict(self._term_map)

    def enforce_consistency(self, en_text: str, hi_text: str, page_number: int = 1) -> str:
        """
        Step C Deterministic Post-Translation Consistency Audit & Repair:
          1. Across ALL domains and ALL target scripts, enforces Pass-0 Track-2 canonical proper-name
             locks (`self._entity_locks`) whenever the entity appeared in `en_text`—healing both
             untranslated Latin leaks (`डॉ. Jajneswar Sethi`, `श्याम सुंदर Acharya`) and phonetic
             transliteration variants (`जगनेश्वर सेठी`, `ज्ञानेश्वर सेठी` -> `जज्ञेश्वर सेठी`).
          2. Hospitality Hindi literal-mistranslation replacements run ONLY when
             `target_lang == "hin"` AND `domain_profile == "hospitality"`.
        """
        if not en_text or not hi_text:
            return hi_text

        from translation.unified_glossary import (
            _UNICODE_WORD_CLASS,
            compile_unicode_term_pattern,
            normalize_unicode_text,
        )

        en_norm = normalize_unicode_text(en_text)
        result_txt = normalize_unicode_text(hi_text)

        # 1. Universal Track-2 Canonical Proper-Entity Enforcement (all domains, all target languages)
        if self._entity_locks and self.target_lang not in ("eng", "en"):
            for en_ent in sorted(self._entity_locks.keys(), key=len, reverse=True):
                canon_tgt = normalize_unicode_text(self._entity_locks[en_ent])
                ent_pat = compile_unicode_term_pattern(en_ent, case_sensitive=False)
                if not ent_pat.search(en_norm):
                    continue
                # 1a. Replace full Latin leak of `en_ent` directly with `canon_tgt`
                result_txt = ent_pat.sub(lambda _m, rep=canon_tgt: rep, result_txt)

                en_parts = en_ent.split()
                tgt_parts = canon_tgt.split()
                # 1b. Replace partial Latin token leaks when word counts match (e.g. `श्याम सुंदर Acharya` -> `श्याम सुंदर आचार्य`)
                if len(en_parts) == len(tgt_parts) and len(en_parts) >= 2:
                    for ep, tp in zip(en_parts, tgt_parts):
                        if len(ep) >= 4:
                            ep_pat = compile_unicode_term_pattern(ep, case_sensitive=True)
                            if ep_pat.search(result_txt):
                                result_txt = ep_pat.sub(lambda _m, rep=tp: rep, result_txt)

                # 1c. Heal close target-script transliteration variants sharing EITHER the canonical
                # surname/final token OR the canonical first/leading tokens (fixes intra-page drift like
                # `सीज़र चावेज़` vs `सीज़र शावेज़` and `लॉस एंजिल्स` vs `लॉस एंजेल्स` even when both appear on one page!).
                if len(tgt_parts) >= 2:
                    canon_last = tgt_parts[-1]
                    canon_given = " ".join(tgt_parts[:-1])
                    n_given = len(tgt_parts) - 1
                    span_pat = re.compile(
                        rf"(?<!{_UNICODE_WORD_CLASS})((?:[^\s,.;:!?।॥()\[\]\"']+\s+){{{n_given}}})"
                        + re.escape(canon_last)
                        + rf"(?!{_UNICODE_WORD_CLASS})"
                    )

                    def _heal_variant(m: re.Match[str], _cg: str = canon_given, _ct: str = canon_tgt) -> str:
                        cand_given = m.group(1).strip()
                        if cand_given == _cg or cand_given in ("डॉ.", "प्रो.", "श्री", "श्रीमती"):
                            return m.group(0)
                        sim = SequenceMatcher(None, _cg, cand_given).ratio()
                        if sim >= 0.56 and (_cg[0] == cand_given[0] or sim >= 0.68):
                            return _ct
                        return m.group(0)

                    result_txt = span_pat.sub(_heal_variant, result_txt)

                    # Symmetric second-word / surname drift healing anchored on canonical given name(s)
                    tail_pat = re.compile(
                        r"(?<![^\s,.;:!?।॥()\[\]\"'])"
                        + re.escape(canon_given)
                        + r"\s+([^\s,.;:!?।॥()\[\]\"']+)"
                        + r"(?=$|[\s,.;:!?।॥()\[\]\"'])"
                    )

                    def _heal_tail_variant(m: re.Match[str], _cl: str = canon_last, _ct: str = canon_tgt) -> str:
                        cand_last = m.group(1).strip()
                        if cand_last == _cl or len(cand_last) < 3 or len(_cl) < 3:
                            return m.group(0)
                        if abs(len(cand_last) - len(_cl)) > max(2, int(len(_cl) * 0.4)):
                            return m.group(0)
                        sim = SequenceMatcher(None, _cl, cand_last).ratio()
                        if sim >= 0.65:
                            return _ct
                        return m.group(0)

                    result_txt = tail_pat.sub(_heal_tail_variant, result_txt)

        if self.target_lang != "hin" or self.domain_profile != HOSPITALITY_DOMAIN_PROFILE:
            return result_txt

        result_hi = result_txt
        # Sort terms by length descending to match longest phrases first
        for en_key in sorted(self._term_map.keys(), key=len, reverse=True):
            if len(en_key) < 3:
                continue
            if compile_unicode_term_pattern(en_key, case_sensitive=False).search(en_norm):
                canon_hi = self._term_map[en_key]
                if en_key in ("front desk", "front desk receptionist", "front desk agent") and "सामने की मेज" in result_hi:
                    result_hi = result_hi.replace("सामने की मेज", canon_hi)
                elif en_key in ("front office", "front office department"):
                    result_hi = re.sub(r"(?:सामने\s*क[ाेी]\s*कार्यालय|अग्रिम\s*कार्यालय)", canon_hi, result_hi)
                elif en_key in ("city ledger", "city ledgers"):
                    result_hi = re.sub(r"(?:नगर\s*पालिका\s*खाता\s*बही|नगरपालिका\s*खाताबही|शहर\s*(?:का\s*)?बहीखाता)", canon_hi, result_hi)
                elif en_key in ("pigeon hole", "pigeonhole", "pigeon holes") and "कबूतर" in result_hi:
                    result_hi = re.sub(r"कबूतर(?: का छेद| के खाने)?", canon_hi, result_hi)
                elif en_key in ("doorknob", "door knob") and "दरवाजे की नोक" in result_hi:
                    result_hi = result_hi.replace("दरवाजे की नोक", canon_hi)
                elif en_key in ("in-house guest", "in house guests", "in-house guests") and "घर में रहने वाले" in result_hi:
                    result_hi = re.sub(r"घर में रहने वाले (?:अतिथि|मेहमान)?", canon_hi, result_hi)
                elif en_key in ("house telephone", "house phone") and "घर का टेलीफोन" in result_hi:
                    result_hi = result_hi.replace("घर का टेलीफोन", canon_hi)

        return result_hi
