"""What became of the last AI run of the page editor, shown beside the buttons that start it."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

_STATE_KEY = "studio_ai_outcome"


def remember_outcome(state: Any, *, book: str, level: str, text: str) -> None:
    """Keeps the message until the next run, because every click redraws the page."""
    state[_STATE_KEY] = {"book": book, "level": level, "text": text}


def forget_outcome(state: Any) -> None:
    state.pop(_STATE_KEY, None)


def show_outcome(st: Any, *, book: str) -> None:
    outcome = st.session_state.get(_STATE_KEY)
    if outcome and outcome["book"] == book:
        getattr(st, outcome["level"])(outcome["text"])


def show_progress(st: Any, get_job: Callable[[], Optional[Dict[str, Any]]]) -> None:
    """A run in progress, refreshed on its own. Pause and Stop are at the top of the page."""

    @st.fragment(run_every="2s")
    def _progress() -> None:
        job = get_job()
        if job is None:
            return
        fraction = max(0.0, min(1.0, float(job.get("fraction") or 0.0)))
        st.progress(fraction, text=f"{job.get('message') or 'Starting...'} ({fraction * 100:.0f}%)")
        st.caption("The buttons are locked while this runs. Pause and Stop are at the top of the page.")

    _progress()


def page_result_text(result: Dict[str, Any], *, changed: bool, page_number: int, done: str) -> str:
    """The result of a one-page button. A page the AI never read is not called clean."""
    if not result.get("used_fallback"):
        return f"{done} on Page {page_number}." if changed else f"The AI found nothing to change on Page {page_number}."
    own_rules = "Only spacing and punctuation were corrected by rules" if changed else "The page was not changed"
    return f"The AI made no change to Page {page_number}. {own_rules}. Reason: {result.get('fallback_reason') or 'unknown'}"
