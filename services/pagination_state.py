"""
services/pagination_state.py
----------------------------
Single-source-of-truth pagination state helpers for Streamlit viewers & editors.

Eliminates the classic Streamlit widget-key fight where `Prev`/`Next` buttons mutate
a logical page key while a sibling `st.number_input` / `st.selectbox` still holds the
stale page value in `st.session_state` and overwrites it back to Page 1 on rerun.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

from typing import Any, MutableMapping, Sequence


def sync_pagination_widget_before_render(
    session_state: MutableMapping[str, Any],
    *,
    logical_key: str,
    widget_key: str,
    valid_pages: Sequence[int],
) -> int:
    """
    Clamps `logical_key` to `valid_pages` and ensures `widget_key` matches it BEFORE
    the Streamlit `number_input` or `selectbox` widget is instantiated.
    """
    pages = [int(p) for p in valid_pages] if valid_pages else [1]
    cur = session_state.get(logical_key)
    if cur not in pages:
        cur = pages[0]
    cur_int = int(cur)
    session_state[logical_key] = cur_int
    session_state[widget_key] = cur_int
    return cur_int


def step_pagination_state(
    session_state: MutableMapping[str, Any],
    *,
    logical_key: str,
    widget_key: str,
    valid_pages: Sequence[int],
    delta: int,
) -> int:
    """
    Callback for `◀ Prev` (`delta=-1`) and `Next ▶` (`delta=+1`) buttons.
    Atomically updates BOTH `logical_key` and `widget_key` so the sibling widget
    never reverts the page on rerun.
    """
    pages = [int(p) for p in valid_pages] if valid_pages else [1]
    cur = session_state.get(logical_key)
    idx = pages.index(int(cur)) if (cur is not None and int(cur) in pages) else 0
    new_idx = max(0, min(len(pages) - 1, idx + int(delta)))
    new_page = pages[new_idx]
    session_state[logical_key] = new_page
    session_state[widget_key] = new_page
    return new_page


def apply_widget_page_change(
    session_state: MutableMapping[str, Any],
    *,
    logical_key: str,
    widget_key: str,
    valid_pages: Sequence[int],
) -> int:
    """
    `on_change` callback for `st.number_input` / `st.selectbox`.
    Copies the user's chosen page from `widget_key` into `logical_key` cleanly.
    """
    pages = [int(p) for p in valid_pages] if valid_pages else [1]
    raw = session_state.get(widget_key)
    try:
        chosen = int(raw)
    except Exception:
        chosen = pages[0]
    if chosen not in pages:
        chosen = max(pages[0], min(pages[-1], chosen))
        if chosen not in pages:
            chosen = pages[0]
    session_state[logical_key] = chosen
    session_state[widget_key] = chosen
    return chosen
