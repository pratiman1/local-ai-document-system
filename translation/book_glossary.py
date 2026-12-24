"""
Approved terminology for one book.

File format (UTF-8 JSON): {"terms": {"tam": {"Allah": "...", "Holy Quran": "..."}}}
Terms are swapped for placeholders before translation and restored to the approved
rendering afterwards, so the model cannot vary them.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, Dict, List

from services.runtime_incident_store import record_runtime_incident


def load_book_glossary(path: Path) -> Dict[str, Dict[str, str]]:
    """Returns `{target_lang: {term: rendering}}`; empty when there is no usable file."""
    if not Path(path).is_file():
        return {}
    try:
        by_lang = json.loads(Path(path).read_text(encoding="utf-8-sig"))["terms"]
        loaded: Dict[str, Dict[str, str]] = {}
        for lang, terms in by_lang.items():
            clean = {
                str(k).strip(): str(v).strip()
                for k, v in terms.items()
                if str(k).strip() and str(v).strip()
            }
            if clean:
                loaded[str(lang)] = clean
        return loaded
    except Exception as exc:
        record_runtime_incident("translation.book_glossary", "load", exc, context=str(path), severity="warning")
        return {}


def with_possessives(terms: Dict[str, str]) -> Dict[str, str]:
    """Adds the English possessive of each term, so no stray "'s" is left beside a placeholder."""
    out = dict(terms)
    for term, rendering in terms.items():
        out.setdefault(f"{term}'s", rendering)
        out.setdefault(f"{term}\u2019s", rendering)
    return out


def glossary_locked_translate(
    translate_fn: Callable[[List[str]], List[str]],
    terms: Dict[str, str],
) -> Callable[[List[str]], List[str]]:
    """Wraps a batch translate function for callers outside `run_translation_job`."""
    if not terms:
        return translate_fn

    from translation.translation_pipeline import _mask_terms_with_sorted_glossary

    glossary = with_possessives(terms)
    ordered = sorted(glossary, key=len, reverse=True)

    def _translate(texts: List[str]) -> List[str]:
        masked = [_mask_terms_with_sorted_glossary(t, glossary, ordered) for t in texts]
        outputs = list(translate_fn([m[0] for m in masked]))
        lost: List[int] = []
        for i, (_text, tags) in enumerate(masked):
            for idx, (_source, rendering) in tags.items():
                outputs[i], found = re.subn(rf"⟦#\s*{800 + idx}\s*#⟧", lambda _m: rendering, outputs[i])
                if not found:
                    lost.append(i)
                    break
        # A dropped placeholder would delete the term, so translate that text unmasked instead.
        if lost:
            for i, plain in zip(lost, translate_fn([texts[i] for i in lost])):
                outputs[i] = plain
        return outputs

    return _translate
