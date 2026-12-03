"""
services/proofreading_suggester.py
----------------------------------
Phase 6 Pure-Python Editing Suggestions & Better Word Choice Engine.

- Generates structured per-page suggestions (`suggestion_id`, `page_number`,
  `original_phrase`, `suggested_phrase`, `reason`, `source`, `status`) from:
  1. Offline rule/spelling/punctuation/style checks (always available, zero network).
  2. Optional connected AI model (Claude / ChatGPT / Gemini / DeepSeek) strictly
     inside `request_credentials_scope()` and `tenant_job_scope()`.
- Provides deterministic `apply_suggestion_action()` to Accept or Reject suggestions
  in-place on a processed language bundle.
- 100% free of PySide6 and `ui/` imports.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any, Dict, List, Optional, Tuple

from services.ai_provider import get_ai_provider
from services.audit_logger import log_ai_request
from services.keychain_manager import request_credentials_scope
from services.redaction_manager import redact_sensitive_data, restore_sensitive_data
from services.storage_manager import StorageManager
from services.tenant_context import TenantJobContext, tenant_job_scope

# Curated formal book-prose word/spelling refinements for Hindi
_HINDI_BETTER_WORDS: Tuple[Tuple[str, str, str], ...] = (
    ("आवाज", "आवाज़", "Standard Hindi nukta spelling"),
    ("जरूरी", "ज़रूरी", "Standard Hindi nukta spelling"),
    ("सिर्फ", "सिर्फ़", "Standard Hindi nukta spelling"),
    ("कागज", "काग़ज़", "Standard Hindi nukta spelling"),
    ("बाजार", "बाज़ार", "Standard Hindi nukta spelling"),
    ("ज्यादा", "ज़्यादा", "Standard Hindi nukta spelling"),
    ("मजबूत", "मज़बूत", "Standard Hindi nukta spelling"),
    ("फैसला", "फ़ैसला", "Standard Hindi nukta spelling"),
    ("इस्तेमाल", "उपयोग", "More formal Hindi word choice for book prose"),
)


def _make_suggestion(
    *,
    page_number: int,
    original_phrase: str,
    suggested_phrase: str,
    reason: str,
    source: str = "offline_rule",
) -> Dict[str, Any]:
    return {
        "suggestion_id": f"sug_p{page_number}_{uuid.uuid4().hex[:8]}",
        "page_number": int(page_number),
        "original_phrase": original_phrase,
        "suggested_phrase": suggested_phrase,
        "reason": reason,
        "source": source,
        "status": "pending",
    }


def generate_offline_suggestions(
    page_number: int,
    original_text: str,
    translated_text: str,
    *,
    target_lang: str = "hin",
) -> List[Dict[str, Any]]:
    """
    Generates deterministic, offline proofreading and better-word suggestions for a page.
    Zero network calls, zero model loads.
    """
    txt = translated_text or ""
    if not txt.strip():
        return []

    suggestions: List[Dict[str, Any]] = []
    seen_pairs = set()

    def _add(orig: str, repl: str, reason: str) -> None:
        if not orig or orig == repl or orig not in txt:
            return
        key = (orig, repl)
        if key in seen_pairs:
            return
        seen_pairs.add(key)
        suggestions.append(
            _make_suggestion(
                page_number=page_number,
                original_phrase=orig,
                suggested_phrase=repl,
                reason=reason,
                source="offline_rule",
            )
        )

    # 1. Extra whitespace before Hindi danda or punctuation
    if " ।" in txt:
        _add(" ।", "।", "Remove extra space before Devanagari danda (।)")
    for punct in (",", ".", ";", "?", "!"):
        if f" {punct}" in txt:
            _add(f" {punct}", punct, f"Remove extra space before '{punct}'")

    # 2. Double spaces
    if "  " in txt:
        _add("  ", " ", "Collapse repeated whitespace")

    # 3. Consecutive duplicated words (works for Unicode scripts + Latin)
    for m in re.finditer(r"(\S+)\s+\1(?=\s|$|[।.,;!?])", txt):
        dup = m.group(0)
        word = m.group(1)
        if len(word) >= 2:
            _add(dup, word, "Remove accidentally repeated word")

    # 4. Hindi formal word / nukta suggestions
    if (target_lang or "").lower().strip() == "hin":
        for orig_w, better_w, reason in _HINDI_BETTER_WORDS:
            if orig_w in txt and better_w not in orig_w:
                _add(orig_w, better_w, reason)

        # Devanagari sentence ending with ASCII period instead of danda
        for m in re.finditer(r"([\u0900-\u097F]{2,})\.(?=\s|$)", txt):
            _add(m.group(0), f"{m.group(1)}।", "Use Devanagari danda (।) instead of ASCII period")

    return suggestions


def generate_ai_suggestions(
    *,
    page_number: int,
    original_text: str,
    translated_text: str,
    source_lang: str,
    target_lang: str,
    provider_name: str,
    model_name: str,
    api_key: str,
    redaction_enabled: bool = True,
    ctx: TenantJobContext,
    storage_manager: StorageManager,
    custom_provider: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """
    Requests concise better-word / phrasing suggestions from a connected AI provider
    (Claude / ChatGPT / Gemini / DeepSeek) inside `request_credentials_scope()` and
    `tenant_job_scope()`. Never writes or logs API keys.
    """
    if not (translated_text or "").strip():
        return []
    clean_provider = (provider_name or "anthropic").strip().lower()
    if custom_provider is None and not (api_key or "").strip():
        raise ValueError("API key is required to generate AI proofreading suggestions.")

    text_to_send = translated_text
    placeholder_map: Dict[str, str] = {}
    if redaction_enabled:
        text_to_send, placeholder_map = redact_sensitive_data(translated_text)

    instructions = (
        "Return ONLY a JSON array of up to 5 concrete editing/better-word suggestions for the text. "
        'Each item must have keys: "original_phrase", "suggested_phrase", "reason". '
        "Keep every original_phrase an exact substring of the input text."
    )

    creds = {clean_provider: api_key.strip()} if (api_key or "").strip() else {}
    with tenant_job_scope(ctx):
        with request_credentials_scope(creds):
            provider_obj = custom_provider or get_ai_provider(
                clean_provider,
                api_key=api_key.strip(),
                model_name=model_name,
            )
            raw_resp = provider_obj.enhance(
                text=text_to_send,
                task="grammar",
                source_lang=source_lang,
                target_lang=target_lang,
                user_instructions=instructions,
            )
            prov_label = provider_obj.name() if callable(getattr(provider_obj, "name", None)) else clean_provider
            log_ai_request(
                provider=prov_label,
                model=getattr(provider_obj, "model_name", model_name),
                char_count=len(text_to_send),
                page_number=page_number,
                is_local=getattr(provider_obj, "is_local", False),
                context=ctx,
                storage_manager=storage_manager,
            )

    if redaction_enabled and placeholder_map:
        raw_resp = restore_sensitive_data(raw_resp, placeholder_map)

    # Parse JSON array from model response (gracefully handling fenced code blocks)
    cleaned = (raw_resp or "").strip()
    m_json = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
    if not m_json:
        return []

    try:
        items = json.loads(m_json.group(0))
    except Exception:
        return []

    out: List[Dict[str, Any]] = []
    if isinstance(items, list):
        for item in items[:8]:
            if not isinstance(item, dict):
                continue
            orig = str(item.get("original_phrase", "")).strip()
            sugg = str(item.get("suggested_phrase", "")).strip()
            reason = str(item.get("reason", "AI phrasing improvement")).strip()
            if orig and sugg and orig != sugg and orig in translated_text:
                out.append(
                    _make_suggestion(
                        page_number=page_number,
                        original_phrase=orig,
                        suggested_phrase=sugg,
                        reason=reason,
                        source="ai_model",
                    )
                )
    return out


def apply_suggestion_action(
    lang_bundle: Dict[str, Any],
    suggestion_id: str,
    action: str,
) -> Dict[str, Any]:
    """
    Applies `"accept"` or `"reject"` to a suggestion in `lang_bundle["suggestions"]`.
    On `"accept"`, replaces the first occurrence of `original_phrase` with `suggested_phrase`
    in both `lang_bundle["pages"]` and `lang_bundle["export_pages_dict"]`.
    """
    norm_action = (action or "").strip().lower()
    if norm_action not in ("accept", "reject"):
        raise ValueError("Action must be 'accept' or 'reject'.")

    suggestions: List[Dict[str, Any]] = lang_bundle.get("suggestions", [])
    target = next((s for s in suggestions if s.get("suggestion_id") == suggestion_id), None)
    if target is None:
        raise ValueError(f"Suggestion '{suggestion_id}' not found.")

    if norm_action == "reject":
        target["status"] = "rejected"
        return target

    # Accept: apply replacement in-place on the corresponding page
    p_num = int(target["page_number"])
    orig = target["original_phrase"]
    repl = target["suggested_phrase"]
    for p in lang_bundle.get("pages", []):
        if int(p.get("page_number", 0)) == p_num:
            cur_txt = p.get("translated_text", "")
            if orig in cur_txt:
                new_txt = cur_txt.replace(orig, repl, 1)
                p["translated_text"] = new_txt
                p["edited"] = True
                exp_dict = lang_bundle.setdefault("export_pages_dict", {})
                exp_entry = exp_dict.setdefault(str(p_num), {"page_number": p_num, "translated_text": new_txt})
                exp_entry["translated_text"] = new_txt
            break

    target["status"] = "accepted"
    return target
