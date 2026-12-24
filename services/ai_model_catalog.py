"""
services/ai_model_catalog.py
----------------------------
Which cloud models the publishing pipeline uses, and what each model accepts in a request.

Chosen in December 2026 from the lingo.dev translation benchmark (22 models, scored out of 100):
in Hindi, Bengali, Tamil, Telugu, Marathi and Gujarati GPT-6.2 Sol scores 95.9 to 97.7 and GPT-6.1 Terra,
the default, 94.6 to 96.6 for less than half the cost, so a book's cost limit pays for about twice as many
pages. That benchmark translates product text with AI judges, not books, and does not list the other Indian
languages.

100% pure-Python: zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Tuple

LITERARY_MODEL_LABELS: Dict[str, str] = {
    "openai-gpt-6.1-terra": "GPT-6.1 Terra (Recommended · Improves the most pages within the cost limit)",
    "openai-gpt-6.2-sol": "GPT-6.2 Sol (Highest scores, about half as many pages for the same money)",
    "anthropic-claude-opus-5.5": "Claude Opus 5.5 (Literary prose, weaker in Tamil)",
    "qwen3.8-max": "Qwen3.8 Max (Previous default)",
    "anthropic-claude-4.6-sonnet": "Claude Sonnet 4.6",
    "deepseek-v4-pro-0813": "DeepSeek V4 Pro (Budget)",
    "llama3.3-70b-instruct": "Llama 3.3 70B (Legacy fallback)",
}
FRONTIER_LITERARY_MODELS: Tuple[str, ...] = tuple(LITERARY_MODEL_LABELS)
DEFAULT_FRONTIER_LITERARY_MODEL = FRONTIER_LITERARY_MODELS[0]
# Translates and proofreads whole books within the cost limit: a tenth of the price of the default
# above, 86 to 92 in the same benchmark (weakest in Telugu and Marathi).
BUDGET_TRANSLATION_MODEL = "openai-gpt-6-luna"

# Without a limit in the request DigitalOcean cuts replies at about 2048 tokens, thinking included,
# which is less than one page in most Indian scripts. Only tokens actually written are billed.
_THINKING_REPLY_TOKENS = 32000
_LONG_REPLY_TOKENS = 16000
_REPLY_TOKENS = 8192

_OPENAI_THINKING_RE = re.compile(r"gpt-[5-9]")
_CLAUDE_THINKING_RE = re.compile(r"claude-(?:(?:opus|sonnet|haiku|fable)-)?[5-9]")


def chat_request_options(model: str, temperature: float) -> Dict[str, Any]:
    """Reply limit and sampling settings for one chat request to a cloud model."""
    low = (model or "").lower()
    if _OPENAI_THINKING_RE.search(low):
        # Thinking is billed as output and did not improve translations in the benchmark. Terra only
        # translates, so it does without. Sol cannot switch it off, and Luna also proofreads.
        effort = "none" if "gpt-6.1-terra" in low else "low"
        return {"max_completion_tokens": _THINKING_REPLY_TOKENS, "reasoning_effort": effort}
    if _CLAUDE_THINKING_RE.search(low):
        return {"max_completion_tokens": _THINKING_REPLY_TOKENS}
    limit = _LONG_REPLY_TOKENS if ("qwen3.8" in low or "deepseek-v4" in low) else _REPLY_TOKENS
    return {"temperature": float(temperature), "max_completion_tokens": limit}


def native_model_name(preferred: str, provider: str, default: str) -> str:
    """
    The name `provider` ("openai" or "gemini") knows `preferred` by, or `default` when the preferred
    model belongs to someone else. DigitalOcean calls OpenAI's gpt-6.2-sol "openai-gpt-6.2-sol".
    """
    name = (preferred or "").strip()
    if provider == "openai":
        name = name.removeprefix("openai-")
        return name if name.startswith("gpt-") and "oss" not in name else default
    return name if name.startswith(f"{provider}-") else default
