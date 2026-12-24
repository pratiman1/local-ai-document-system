"""
services/book_cost_budget.py
----------------------------
A hard limit on what cloud AI may cost for one book in one language.

The limit is Rs 50 per 400 pages. Before each request the most it could cost is set aside, and the
reply length is capped to match, so requests running at the same time cannot pass the limit together.
`RuntimeSecretsService.call_active_ai_polisher` applies the budget of the current `book_budget_scope`.

100% pure-Python: zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, Optional, Tuple

from services.ai_usage_ledger import USD_TO_INR_APPROX, compute_cost_usd

MAX_INR_PER_400_PAGES = 50.0
# Below about 8 pages the proportional share is less than a single request may need.
_MIN_LIMIT_INR = 1.0
_MAX_REPLY_TOKENS = 12000

BUDGET_REACHED = "cost limit for this book reached"


def limit_inr_for_pages(pages: int) -> float:
    return max(_MIN_LIMIT_INR, MAX_INR_PER_400_PAGES * max(0, int(pages)) / 400.0)


def _most_tokens(text: str) -> int:
    """An upper estimate: Indian scripts can need one token per character, English one per three."""
    ascii_chars = sum(1 for ch in text if ch.isascii())
    return ascii_chars // 3 + (len(text) - ascii_chars) + 1


class BookBudget:
    """Money left for one book. Safe to use from several threads."""

    def __init__(self, limit_usd: float) -> None:
        self.limit_usd = max(0.0, float(limit_usd))
        self.spent_usd = 0.0
        self.refused = False
        self._held_usd = 0.0
        self._changed = threading.Condition()

    @classmethod
    def for_pages(cls, pages: int, already_spent_usd: float = 0.0) -> "BookBudget":
        return cls(limit_inr_for_pages(pages) / USD_TO_INR_APPROX - max(0.0, already_spent_usd))

    @classmethod
    def for_inr(cls, inr: float) -> "BookBudget":
        return cls(inr / USD_TO_INR_APPROX)

    @property
    def spent_inr(self) -> float:
        return round(self.spent_usd * USD_TO_INR_APPROX, 2)

    @property
    def limit_inr(self) -> float:
        return round(self.limit_usd * USD_TO_INR_APPROX, 2)

    def reserve(self, model: str, system_prompt: str, user_prompt: str, reply_limit: int) -> Optional[Tuple[int, float]]:
        """
        `(reply token cap, amount set aside)`, or None when the request does not fit. Waits for running
        requests first, because they usually cost much less than was set aside for them.
        """
        user_tokens = _most_tokens(user_prompt)
        reply_cap = min(int(reply_limit), _MAX_REPLY_TOKENS, 2500 + 3 * user_tokens)
        amount, _, _ = compute_cost_usd(
            model=model,
            provider="do_inference",
            input_tokens=_most_tokens(system_prompt) + user_tokens,
            output_tokens=reply_cap,
        )
        with self._changed:
            while self.spent_usd + self._held_usd + amount > self.limit_usd:
                if self._held_usd <= 1e-12 or self.spent_usd + amount > self.limit_usd:
                    self.refused = True
                    return None
                self._changed.wait()
            self._held_usd += amount
        return reply_cap, amount

    def settle(self, reserved_usd: float, spent_usd: float) -> None:
        """Replaces the amount set aside by what the request really cost."""
        with self._changed:
            self._held_usd = max(0.0, self._held_usd - reserved_usd)
            self.spent_usd += max(0.0, spent_usd)
            self._changed.notify_all()


_CURRENT: ContextVar[Optional[BookBudget]] = ContextVar("localai_book_budget", default=None)


def get_current_book_budget() -> Optional[BookBudget]:
    return _CURRENT.get()


@contextmanager
def book_budget_scope(budget: BookBudget) -> Iterator[BookBudget]:
    """Every cloud request made inside the block, or in threads that copy its context, uses `budget`."""
    token = _CURRENT.set(budget)
    try:
        yield budget
    finally:
        _CURRENT.reset(token)
