"""
services/correction_terms.py
----------------------------
Finds the term behind an editor's correction. When an editor replaces a word in one paragraph, the book often
uses the same wrong word elsewhere. The source term is found by where both words occur across the book, and the
editor confirms the pair before it becomes a glossary term.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Set, Tuple

from translation.book_glossary import unify_terms

MACHINE_TARGET = "machine_target"
DISMISSED = "dismissed_terms"
_MAX_WORDS = 3
# Below this share of kept words the paragraph was rewritten, and its new words do not replace the old ones.
_MIN_KEPT = 0.4
_EDGES = " \t\n\"'“”‘’«»()[]{}.,;:!?।॥۔،؛…—–-*_"
_SMALL_WORDS = frozenset(
    "a an and are as at be been but by for from had has have he her his i in into is it its no not of on or our she so "
    "than that the their them then there these they this those to was we were which who will with would you your "
    "when where while after before during over under all any each some such one two also only very more most".split()
)


@dataclass(frozen=True)
class TermSuggestion:
    segment_id: str
    old: str
    new: str
    # Source terms that may stand behind the correction, the most likely first.
    sources: Tuple[str, ...]
    # Other paragraphs that still use the old wording.
    elsewhere: Tuple[str, ...]


def _words(text: str) -> List[str]:
    return [w for w in (raw.strip(_EDGES) for raw in (text or "").split()) if w]


def _has(text: str, phrase: str) -> bool:
    """Whole words only. Vowel signs count as letters, so a short word is not found inside a longer one."""
    return phrase in text and unify_terms(text, {phrase: "\0"}).find("\0") >= 0


def changed_phrases(before: str, after: str) -> List[Tuple[str, str]]:
    """The wordings that were replaced by others, as (old, new)."""
    old, new = _words(before), _words(after)
    matcher = difflib.SequenceMatcher(a=old, b=new, autojunk=False)
    if not old or not new or sum(m.size for m in matcher.get_matching_blocks()) < _MIN_KEPT * len(old):
        return []
    found = []
    for kind, a0, a1, b0, b1 in matcher.get_opcodes():
        if kind != "replace" or a1 - a0 > _MAX_WORDS or b1 - b0 > _MAX_WORDS:
            continue
        pair = (" ".join(old[a0:a1]), " ".join(new[b0:b1]))
        if all(any(c.isalpha() for c in side) for side in pair) and pair not in found:
            found.append(pair)
    return found


def _phrases(text: str) -> Set[str]:
    words = _words(text)
    found = set()
    for size in range(1, _MAX_WORDS + 1):
        for i in range(len(words) - size + 1):
            part = words[i : i + size]
            if part[0].lower() in _SMALL_WORDS or part[-1].lower() in _SMALL_WORDS:
                continue
            if all(any(c.isalpha() for c in w) for w in part):
                found.add(" ".join(part))
    return found


def _names(text: str) -> List[str]:
    """Words with a capital inside a sentence."""
    return [
        m.group(0)
        for m in re.finditer(r"(?<=[a-z,;] )[A-Z][\w'-]+(?: [A-Z][\w'-]+){0,2}", text or "")
        if m.group(0).lower() not in _SMALL_WORDS
    ]


def _source_terms(
    old: str, segment: Dict[str, Any], segments: Sequence[Dict[str, Any]], source_words: Sequence[str]
) -> List[str]:
    source = str(segment.get("source") or "")
    with_old = [s for s in segments if _has(str(s.get(MACHINE_TARGET) or s.get("target") or ""), old)]
    ranked: List[Tuple[float, int, int, str]] = []
    if len(with_old) >= 2:
        old_ids = {id(s) for s in with_old}
        for phrase in _phrases(source):
            words = f" {phrase.lower()} "
            having = {id(s) for s, text in zip(segments, source_words) if words in text}
            score = 2.0 * len(having & old_ids) / max(1, len(having) + len(old_ids))
            if score >= 0.6:
                same_length = -abs(len(phrase.split()) - len(old.split()))
                ranked.append((score, same_length, len(phrase), phrase))
    names = [n for n in _names(source) if all(n != phrase for *_, phrase in ranked)]
    return [phrase for *_, phrase in sorted(ranked, reverse=True)[:5]] + list(dict.fromkeys(names))[:5]


def suggest_terms(
    segments: Sequence[Dict[str, Any]], glossary: Dict[str, str], *, only: str = "", limit: int = 10
) -> List[TermSuggestion]:
    """The corrections of an editor that may be terms, without those already decided. `only` is a segment id."""
    known = {" ".join(k.lower().split()): v for k, v in glossary.items()}
    source_words = [f" {' '.join(_words(str(s.get('source') or ''))).lower()} " for s in segments]
    found: Dict[Tuple[str, str], TermSuggestion] = {}
    for segment in segments:
        if len(found) >= limit:
            break
        before = str(segment.get(MACHINE_TARGET) or "")
        if not before or (only and segment.get("id") != only):
            continue
        dismissed = [tuple(pair) for pair in segment.get(DISMISSED) or []]
        for old, new in changed_phrases(before, str(segment.get("target") or "")):
            if (old, new) in dismissed or (old, new) in found:
                continue
            sources = _source_terms(old, segment, segments, source_words)
            if not sources or any(known.get(s.lower()) == new for s in sources):
                continue
            elsewhere = tuple(str(s["id"]) for s in segments if s is not segment and _has(str(s.get("target") or ""), old))
            found[(old, new)] = TermSuggestion(str(segment["id"]), old, new, tuple(sources), elsewhere)
    return list(found.values())


def dismiss(segments: Sequence[Dict[str, Any]], suggestion: TermSuggestion) -> None:
    for segment in segments:
        if segment.get(MACHINE_TARGET):
            pairs = segment.setdefault(DISMISSED, [])
            if [suggestion.old, suggestion.new] not in pairs:
                pairs.append([suggestion.old, suggestion.new])


def replace_elsewhere(segments: Sequence[Dict[str, Any]], source_term: str, old: str, new: str) -> List[str]:
    """
    Puts the new wording into every paragraph whose source has the term. Paragraphs an editor has approved stay
    as they are. Returns the ids of the changed paragraphs, which need a look before they are approved.
    """
    pattern = re.compile(rf"(?<!\w){re.escape(source_term)}(?!\w)", re.IGNORECASE)
    changed = []
    for segment in segments:
        target = str(segment.get("target") or "")
        if segment.get("status") == "approved" or not pattern.search(" ".join(str(segment.get("source") or "").split())):
            continue
        text = unify_terms(target, {old: new}) if _has(target, old) else target
        if text != target:
            segment.update(target=text, status="edited", edited=True)
            changed.append(str(segment["id"]))
    return changed
