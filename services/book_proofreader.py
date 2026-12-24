"""
services/book_proofreader.py
----------------------------
Grammar proofreading after the literary rewrite, by a second and cheaper model.

The proofreader does not rewrite the page. It returns a short list of corrections ("find" -> "replace"),
which keeps the cost low and means that text it did not name cannot change. Every correction is checked
here before it is applied. It also reports source sentences that the translation left out, which no
correction can repair, so those pages go to a person.

100% pure-Python: zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import contextvars
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from config.language_profiles import get_language_profile
from services.enhance_safety_checker import EnhanceSafetyChecker

# Returns (reply or None, reason for a failure).
AskFn = Callable[[str, str], Tuple[Optional[str], str]]

PROVIDER_FAILURE_LIMIT = 5
_MAX_FIND_CHARS = 300


@dataclass
class ProofreadResult:
    text: str
    done: bool
    corrections: List[Dict[str, str]] = field(default_factory=list)
    missing_text: List[str] = field(default_factory=list)
    reason: str = ""


def build_proofreader_prompt(target_lang: str, glossary: Optional[Dict[str, str]] = None) -> str:
    profile = get_language_profile(target_lang)
    prompt = (
        f"You are the final {profile.name} proofreader at a publishing house. <source_text> is the original and "
        f"<translation> is the {profile.name} text about to be printed. Find only real errors in <translation>: "
        "spelling, wrong gender, number, case or verb agreement, wrong postpositions or suffixes, punctuation, "
        "repeated words, untranslated words, and words whose meaning contradicts <source_text>. "
        f"{profile.grammar_checklist} "
        "Do NOT change style, correct wording, names, numbers or dates. If the page is correct, return empty lists. "
        'Return ONLY this JSON: {"corrections": [{"find": "...", "replace": "..."}], "missing": ["..."]}. '
        '"find" is copied exactly from <translation>, with enough words around the error to occur only once. '
        '"missing" lists sentences of <source_text> that <translation> leaves out completely.'
    )
    terms = [f"{s} => {t}" for s, t in list((glossary or {}).items())[:40] if s and t]
    if terms:
        prompt += " Approved terms, never change them: " + "; ".join(terms) + "."
    return prompt


def _parse_reply(reply: str) -> Optional[Dict[str, list]]:
    start, end = reply.find("{"), reply.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        data = json.loads(reply[start : end + 1])
    except ValueError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("corrections"), list):
        return None
    missing = data.get("missing")
    return {"corrections": data["corrections"], "missing": missing if isinstance(missing, list) else []}


def _is_small_and_exact(find: str, replace: str, text: str, locked_terms: Sequence[str]) -> bool:
    if not find.strip() or not replace.strip() or find == replace or len(find) > _MAX_FIND_CHARS:
        return False
    if not 0.4 * len(find) - 5 <= len(replace) <= 2 * len(find) + 20:
        return False
    if any(find.count(term) > replace.count(term) for term in locked_terms):
        return False
    return text.count(find) == 1


def proofread_text(
    source: str,
    translation: str,
    *,
    target_lang: str,
    ask: AskFn,
    glossary: Optional[Dict[str, str]] = None,
) -> ProofreadResult:
    """Proofreads one page. When anything is wrong with the reply, the text comes back unchanged."""
    reply, reason = ask(
        build_proofreader_prompt(target_lang, glossary),
        f"<source_text>\n{source}\n</source_text>\n\n<translation>\n{translation}\n</translation>",
    )
    if not reply:
        return ProofreadResult(translation, False, reason=reason or "no answer")
    parsed = _parse_reply(reply)
    if parsed is None:
        return ProofreadResult(translation, False, reason="unreadable proofreader reply")

    locked_terms = [t for t in (glossary or {}).values() if t]
    text = translation
    applied: List[Dict[str, str]] = []
    for item in parsed["corrections"]:
        if not isinstance(item, dict):
            continue
        find, replace = str(item.get("find") or ""), str(item.get("replace") or "")
        if not _is_small_and_exact(find, replace, text, locked_terms):
            continue
        candidate = text.replace(find, replace)
        check = EnhanceSafetyChecker.check_safety(
            source_text=source, current_text=text, enhanced_text=candidate, target_lang=target_lang
        )
        if check["is_valid"] and not any("umber" in flag for flag in check["flags"]):
            text = candidate
            applied.append({"find": find, "replace": replace})
    missing = [str(m).strip() for m in parsed["missing"] if str(m).strip()]
    return ProofreadResult(text, True, applied, missing)


def proofread_pages(
    items: Dict[int, Tuple[str, str]],
    *,
    target_lang: str,
    ask: AskFn,
    glossary: Optional[Dict[str, str]] = None,
    max_workers: int = 10,
) -> Dict[int, ProofreadResult]:
    """Proofreads `{page index: (source, translation)}`. Stops calling a provider that never answers."""
    lock = threading.Lock()
    state = {"answered": False, "failures": 0, "reason": ""}

    def guarded_ask(system_prompt: str, user_prompt: str) -> Tuple[Optional[str], str]:
        with lock:
            if not state["answered"] and state["failures"] >= PROVIDER_FAILURE_LIMIT:
                return None, str(state["reason"])
        reply, reason = ask(system_prompt, user_prompt)
        with lock:
            if reply:
                state["answered"] = True
            else:
                state["failures"] += 1
                state["reason"] = reason
        return reply, reason

    def work(item: Tuple[str, str]) -> ProofreadResult:
        return proofread_text(item[0], item[1], target_lang=target_lang, ask=guarded_ask, glossary=glossary)

    if not items:
        return {}
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(items))), thread_name_prefix="proofread") as pool:
        futures = {i: pool.submit(contextvars.copy_context().run, work, item) for i, item in items.items()}
        return {i: future.result() for i, future in futures.items()}
