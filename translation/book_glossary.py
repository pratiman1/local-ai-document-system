"""
Consistent terminology for one book.

File format (UTF-8 JSON): {"variants": {"hin": {"भगवान": "ईश्वर"}}}
Each listed word is replaced by the preferred one after translation, whole words only. The model
translates the sentence normally: hiding terms from it beforehand broke the grammar around them.
Inflected forms are listed one by one.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Dict

from services.runtime_incident_store import record_runtime_incident

# A match must not sit inside a longer word. Python does not count the vowel signs of the Indian scripts
# (without the danda punctuation), Arabic vowel marks and joiners as letters, so they are listed.
_WORD_CHARS = "\\w\u0900-\u0963\u0966-\u0dff\u0610-\u061a\u064b-\u065f\u0670\u200c\u200d"


def load_term_variants(path: Path) -> Dict[str, Dict[str, str]]:
    """Returns `{target_lang: {variant: preferred}}`; empty when there is no usable file."""
    if not Path(path).is_file():
        return {}
    try:
        by_lang = json.loads(Path(path).read_text(encoding="utf-8-sig")).get("variants") or {}
        loaded: Dict[str, Dict[str, str]] = {}
        for lang, variants in by_lang.items():
            clean = {
                unicodedata.normalize("NFC", str(k).strip()): unicodedata.normalize("NFC", str(v).strip())
                for k, v in variants.items()
                if str(k).strip() and str(v).strip()
            }
            if clean:
                loaded[str(lang)] = clean
        return loaded
    except Exception as exc:
        record_runtime_incident("translation.book_glossary", "load", exc, context=str(path), severity="warning")
        return {}


def unify_terms(text: str, variants: Dict[str, str]) -> str:
    """Replaces every listed variant with its preferred word, in one pass."""
    if not text or not variants:
        return text
    alternation = "|".join(map(re.escape, sorted(variants, key=len, reverse=True)))
    pattern = f"(?<![{_WORD_CHARS}])(?:{alternation})(?![{_WORD_CHARS}])"
    return re.sub(pattern, lambda m: variants[m.group(0)], unicodedata.normalize("NFC", text))
