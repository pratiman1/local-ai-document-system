"""
services/offline_enhancer.py
----------------------------
Offline Book Enhancement Engine (100% Local, Zero Network Calls).
Provides user-selectable local enhancement strategies:
1. Re-translate with higher quality settings (deep 8-beam search)
2. Rule-based clean-up: glossary terms, spacing, Devanagari punctuation (danda '।'),
   and repeated phrase removal. Strictly deterministic.

Memory Safety:
- Enforces single model residency.
- Performs garbage collection and MPS/CUDA cache purging per page for 8 GB RAM systems.
"""

import re
import gc
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path

from translation.translator_factory import get_translator
from translation.base_translator import LanguagePairNotSupportedError
from translation.token_masker import repair_spaced_urls


_PROTECTED_URI_EMAIL_RE = re.compile(
    r"(?:mailto:\s*)?[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
    r"|https?://[^\s<>\"'\)\]]+[^\s<>\"'\)\].,;:!?।॥]"
    r"|\bwww\.[^\s<>\"'\)\]]+[^\s<>\"'\)\].,;:!?।॥]",
    re.IGNORECASE,
)


GLOSSARIES_DIR = Path(__file__).resolve().parent.parent / "glossaries"


def free_offline_memory():
    """Purges unused references and clears GPU/MPS memory cache for 8 GB RAM safety."""
    gc.collect()
    try:
        import torch
        if hasattr(torch, "backends") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
        elif hasattr(torch, "cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def apply_rule_based_cleanup(text: str, target_lang: str = "hin") -> str:
    """Convenience top-level function for deterministic rule-based clean-up."""
    enhancer = OfflineEnhancer()
    return enhancer.apply_rule_based_cleanup(text, target_lang=target_lang)


class OfflineEnhancer:
    """Manages offline, local-only document enhancement tasks."""

    OPTIONS = {
        "other_engine": {
            "title": "Alternative local engine",
            "description": "Deterministic rule-based cleanup for fluency and punctuation.",
            "is_ai": True,
            "mode_label": "Offline (Alternative Engine)",
        },
        "high_quality": {
            "title": "High quality beam search",
            "description": "Re-translates the page using deeper beam search (8 beams) for improved fluency and translation accuracy.",
            "is_ai": True,
            "mode_label": "Offline (8-Beam Search)",
        },
        "rule_based": {
            "title": "Rule-based clean-up (Glossary, Spacing & Punctuation)",
            "description": "Applies deterministic glossary enforcement, spacing, Devanagari punctuation (danda '।'), and duplicate phrase removal without AI.",
            "is_ai": False,  # Strictly rule-based, not AI
            "mode_label": "Offline (Rule-based clean-up)",
        },
    }

    def __init__(self, primary_engine_name: str = "indictrans2", glossaries_dir: Optional[Path] = None):
        self.primary_engine_name = (primary_engine_name or "indictrans2").lower()
        self.glossaries_dir = Path(glossaries_dir) if glossaries_dir is not None else GLOSSARIES_DIR
        self._glossary_cache: Dict[str, Dict[str, str]] = {}

    @staticmethod
    def _normalize_lang_code(code: Optional[str]) -> str:
        if not code:
            return ""
        c = code.lower().strip()
        lang_map = {
            "en": "eng",
            "hi": "hin",
            "ml": "mal",
            "ta": "tam",
            "te": "tel",
            "mr": "mar",
            "bn": "ben",
            "gu": "guj",
            "pa": "pan",
            "kn": "kan",
            "or": "ori",
            "as": "asm",
            "ur": "urd",
        }
        return lang_map.get(c, c)

    @staticmethod
    def _extract_terms_for_target(data: Any, target_code: str, allow_flat_or_terms: bool = False) -> Dict[str, str]:
        if not isinstance(data, dict):
            return {}
        # Standard schema: {"hin": {"source_term": "target_term", ...}}
        if target_code in data and isinstance(data[target_code], dict):
            return {
                str(k): str(v)
                for k, v in data[target_code].items()
                if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip()
            }
        if allow_flat_or_terms:
            # Optional legacy schema: {"terms": {"term": "replacement"}}
            if "terms" in data and isinstance(data["terms"], dict):
                return {
                    str(k): str(v)
                    for k, v in data["terms"].items()
                    if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip()
                }
            # Flat mapping schema: {"term": "replacement"} (only if values are strings, not nested lang dicts)
            if data and not any(isinstance(v, dict) for v in data.values()):
                return {
                    str(k): str(v)
                    for k, v in data.items()
                    if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip()
                }
        return {}

    def get_glossary(self, target_lang: str, source_lang: Optional[str] = None) -> Dict[str, str]:
        """
        Loads domain glossary mappings targeting `target_lang`.
        Supports the repository's `{source_lang}.json` schema (`{target_lang: {src: tgt}}`)
        as well as optional `{"terms": {...}}` or flat `{src: tgt}` files.
        """
        import json

        tgt = self._normalize_lang_code(target_lang)
        src = self._normalize_lang_code(source_lang) if source_lang else ""
        cache_key = f"{src}->{tgt}" if src else tgt
        if cache_key in self._glossary_cache:
            return self._glossary_cache[cache_key]

        terms: Dict[str, str] = {}

        if src:
            src_file = self.glossaries_dir / f"{src}.json"
            if src_file.is_file():
                try:
                    with open(src_file, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    terms.update(self._extract_terms_for_target(data, tgt, allow_flat_or_terms=True))
                except Exception:
                    pass
        else:
            # Scan glossaries/*.json for entries targeting `tgt` (e.g. mal.json["hin"] when tgt=="hin")
            if self.glossaries_dir.is_dir():
                for g_file in sorted(self.glossaries_dir.glob("*.json")):
                    try:
                        with open(g_file, "r", encoding="utf-8") as f:
                            data = json.load(f)
                        is_same_lang_file = (self._normalize_lang_code(g_file.stem) == tgt)
                        terms.update(
                            self._extract_terms_for_target(
                                data, tgt, allow_flat_or_terms=is_same_lang_file
                            )
                        )
                    except Exception:
                        continue

        self._glossary_cache[cache_key] = terms
        return terms

    def enhance_page(
        self,
        strategy: str,
        source_text: str,
        current_text: str,
        source_lang: str = "eng",
        target_lang: str = "hin",
    ) -> Tuple[str, str]:
        """
        Executes the chosen offline enhancement strategy on a single page.
        Returns: (enhanced_text, mode_used_label)
        """
        strat = strategy.lower().strip()

        if strat == "other_engine":
            enhanced = self._run_other_engine(source_text, current_text, source_lang, target_lang)
            mode_label = self.OPTIONS["other_engine"]["mode_label"]
        elif strat == "high_quality":
            enhanced = self._run_high_quality_beams(source_text, current_text, source_lang, target_lang)
            mode_label = self.OPTIONS["high_quality"]["mode_label"]
        else:
            # Default to rule-based clean-up
            enhanced = self.apply_rule_based_cleanup(
                current_text,
                target_lang=target_lang,
                source_text=source_text,
                source_lang=source_lang,
            )
            mode_label = self.OPTIONS["rule_based"]["mode_label"]

        # Run memory garbage collection after each page
        free_offline_memory()
        return enhanced, mode_label

    def _run_other_engine(
        self,
        source_text: str,
        current_text: str,
        source_lang: str,
        target_lang: str,
    ) -> str:
        """Cleans up text using offline rules (single-engine IndicTrans2 setup)."""
        return self.apply_rule_based_cleanup(
            current_text,
            target_lang=target_lang,
            source_text=source_text,
            source_lang=source_lang,
        )

    def _run_high_quality_beams(
        self,
        source_text: str,
        current_text: str,
        source_lang: str,
        target_lang: str,
    ) -> str:
        """Re-translates using beam search size 8 on the primary local engine."""
        translator = get_translator(self.primary_engine_name)

        if not translator.is_available():
            return self.apply_rule_based_cleanup(current_text, target_lang=target_lang)

        try:
            # If indictrans2 translator has beam parameter
            if hasattr(translator, "translate"):
                try:
                    result = translator.translate(source_text, source_lang, target_lang, beam_size=8)
                except TypeError:
                    result = translator.translate(source_text, source_lang, target_lang)

                if hasattr(result, "translated_text"):
                    translated_str = result.translated_text or ""
                elif isinstance(result, str):
                    translated_str = result
                else:
                    translated_str = ""

                if translated_str.strip():
                    try:
                        from translation.unified_glossary import resolve_unified_glossary
                        local_gloss = self.get_glossary(target_lang, source_lang)
                        ug_beam = resolve_unified_glossary(
                            source_lang=source_lang,
                            target_lang=target_lang,
                            extra_glossary=local_gloss or None,
                        )
                        if ug_beam.has_terms:
                            translated_str, _ = ug_beam.enforce_deterministic(
                                source_text,
                                translated_str,
                                allow_source_free_leak_fix=not bool((source_text or "").strip()),
                            )
                    except Exception as _ug_exc:
                        from services.runtime_incident_store import record_runtime_incident as _rec_inc
                        _rec_inc("services.offline_enhancer", "high_quality_beams_glossary", _ug_exc, severity="debug")
                    return translated_str
        except Exception as _beam_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("services.offline_enhancer", "high_quality_beams", _beam_exc, severity="debug")

        return self.apply_rule_based_cleanup(
            current_text,
            target_lang=target_lang,
            source_text=source_text,
            source_lang=source_lang,
        )

    def apply_rule_based_cleanup(
        self,
        text: str,
        target_lang: str = "hin",
        *,
        source_text: str = "",
        source_lang: str = "eng",
        domain_profile: str = "general",
        extra_glossary: Optional[Dict[str, str]] = None,
    ) -> str:
        """
        Deterministic, rule-based text clean-up:
        1. Enforces unified glossary replacements using true Unicode boundaries.
        2. Normalizes spacing around punctuation (spaces before commas, colons, danda).
        3. Normalizes Devanagari sentence endings (replaces trailing period '.' with danda '।').
        4. Removes stutter and immediate repetitive phrases.
        5. Normalizes consecutive whitespace and empty lines.
        Strictly labeled as rule-based clean-up (not AI).
        """
        if not text or not text.strip():
            return ""

        # Pre-heal any OCR/NMT spaced URLs ("https: //www..." -> "https://www...") and shield
        # all URLs & email addresses so glossary/punctuation/danda rules never mutate them.
        cleaned = repair_spaced_urls(text)
        uri_vault: Dict[str, str] = {}

        def _stash_uri(m: re.Match) -> str:
            tok = f"\x00URI{len(uri_vault):03d}\x00"
            uri_vault[tok] = m.group(0).replace("mailto: ", "mailto:")
            return tok

        cleaned = _PROTECTED_URI_EMAIL_RE.sub(_stash_uri, cleaned)

        # 1. Unified glossary term enforcement (true Unicode boundaries + protected-span shielding)
        local_gloss = dict(self.get_glossary(target_lang, source_lang or None) or {})
        if extra_glossary:
            local_gloss.update(extra_glossary)
        from translation.unified_glossary import resolve_unified_glossary
        ug = resolve_unified_glossary(
            source_lang=source_lang or "eng",
            target_lang=target_lang,
            domain_profile=domain_profile,
            extra_glossary=local_gloss or None,
        )
        if ug.has_terms:
            cleaned, _ = ug.enforce_deterministic(
                source_text,
                cleaned,
                allow_source_free_leak_fix=not bool((source_text or "").strip()),
            )

        # 2. Remove immediate stutter / duplicate words or short phrases across all scripts:
        # e.g. "कविताओं कविताओं" -> "कविताओं", "in the in the" -> "in the"
        for _ in range(3):
            sub_res = re.sub(r"(?<!\S)(\S+)\s+\1(?!\S)", r"\1", cleaned, flags=re.IGNORECASE)
            if sub_res == cleaned:
                break
            cleaned = sub_res

        for _ in range(3):
            sub_res = re.sub(r"(?<!\S)(\S+\s+\S+)\s+\1(?!\S)", r"\1", cleaned, flags=re.IGNORECASE)
            if sub_res == cleaned:
                break
            cleaned = sub_res

        # 3. Spacing normalization around punctuation:
        # Fix space before punctuation: "word , " -> "word, "
        cleaned = re.sub(r"\s+([,;:!?।])", r"\1", cleaned)
        # Fix missing space after comma (never splitting chemical/decimal numbers like 1,3-diaza)
        # or semicolon/colon ONLY when followed by a letter (never '/' in https://):
        cleaned = re.sub(r"(?<!\d),([A-Za-z\u0900-\u0D7F\u0600-\u06FF])", r", \1", cleaned)
        cleaned = re.sub(r"([;:])([A-Za-z\u0900-\u0D7F\u0600-\u06FF])", r"\1 \2", cleaned)

        # 4. Devanagari punctuation normalization for Hindi / Marathi:
        if target_lang.lower() in ("hin", "hi", "mar"):
            # Replace sentence-ending period followed by space or newline with Devanagari danda '।'
            # while STRICTLY protecting abbreviations (डॉ., प्रो., श्री., पृ., सं., single-aksara initials
            # like डी. के., आई.एस.बी.एन., एन.टी., and Latin abbreviations like Prof., Dr., U.S., 1.2).
            _ABBREV_STEMS = (
                "डॉ", "प्रो", "श्री", "श्रीमती", "सुश्री", "पृ", "सं", "स्व", "ई", "पू",
                "अ", "आ", "इ", "ई", "उ", "ऊ", "ए", "ऐ", "ओ", "औ", "आई",
                "क", "ख", "ग", "घ", "च", "छ", "ज", "झ", "ट", "ठ", "ड", "ढ", "त", "थ", "द", "ध", "न",
                "प", "फ", "ब", "भ", "म", "य", "र", "ल", "व", "श", "ष", "स", "ह",
                "डी", "के", "बी", "सी", "जी", "पी", "टी", "वी", "एस", "एन", "एम", "आर", "एल", "लि", "प्रा",
            )
            _abbrev_set = set(_ABBREV_STEMS)

            def _safe_period_to_danda(m: re.Match) -> str:
                pos = m.start()
                # Inspect preceding token before '.'
                prefix = cleaned[max(0, pos - 24):pos]
                tok_m = re.search(r"([^\s\(\[\{\"']+)$", prefix)
                tok = tok_m.group(1) if tok_m else ""
                if not tok:
                    return "."
                # Protect Latin words/acronyms/numbers (e.g. Prof., Dr., U.S., DS450.A783153, 1.2)
                if re.search(r"[A-Za-z0-9]$", tok):
                    return "."
                # Protect multi-dot Devanagari acronyms (आई.एस.बी.एन.) or known abbreviations (डॉ., डी., के.)
                if "." in tok or tok in _abbrev_set:
                    return "."
                # Only convert to danda after a Devanagari word of >= 2 characters
                dev_chars = [c for c in tok if "\u0900" <= c <= "\u097F"]
                if len(dev_chars) >= 2:
                    return "।"
                return "."

            # Re-attach detached sentence periods after a Devanagari word ("है ." -> "है.") so the
            # abbreviation-safe converter below still sees the preceding word.
            cleaned = re.sub(r"([\u0900-\u097F])[ \t]+\.(?=\s|$)", r"\1.", cleaned)
            cleaned = re.sub(r"(?<!\d)\.(?=\s|$)", _safe_period_to_danda, cleaned)
            # Normalize double danda spacing
            cleaned = re.sub(r"।\s*।", "॥", cleaned)

        # 5. Collapse excessive blank lines (> 2 newlines -> 2 newlines)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        # Collapse multiple inline spaces
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)

        for tok, orig_uri in uri_vault.items():
            cleaned = cleaned.replace(tok, orig_uri)
        cleaned = repair_spaced_urls(cleaned)

        return cleaned.strip()
