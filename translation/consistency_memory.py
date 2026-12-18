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

from typing import Dict, Optional
import re

from translation.domain_profiles import (
    DEFAULT_DOMAIN_PROFILE,
    HOSPITALITY_DOMAIN_PROFILE,
    normalize_domain_profile,
)
from translation.indictrans2_mapping import normalize_language_code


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
    ):
        self.glossary_manager = glossary_manager
        self.source_lang = normalize_language_code(source_lang) or "eng"
        self.target_lang = normalize_language_code(target_lang) or "hin"
        self.domain_profile = normalize_domain_profile(domain_profile, default=DEFAULT_DOMAIN_PROFILE)
        self.max_terms = max(100, int(max_terms))

        # Mapping from lowercase source term -> canonical target term
        self._term_map: Dict[str, str] = {}
        # Usage count per term
        self._term_counts: Dict[str, int] = {}
        # Page where term first occurred
        self._first_seen_page: Dict[str, int] = {}

        self._seed_from_glossary()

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
        Scans source text for known mapped terms and enforces canonical terminology.
        Hospitality Hindi literal-mistranslation replacements run ONLY when
        `target_lang == "hin"` AND `domain_profile == "hospitality"`.
        """
        if not en_text or not hi_text:
            return hi_text

        if self.target_lang != "hin" or self.domain_profile != HOSPITALITY_DOMAIN_PROFILE:
            return hi_text

        result_hi = hi_text
        # Sort terms by length descending to match longest phrases first
        for en_key in sorted(self._term_map.keys(), key=len, reverse=True):
            if len(en_key) < 3:
                continue
            pattern = r"\b" + re.escape(en_key) + r"\b"
            if re.search(pattern, en_text, re.IGNORECASE):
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
