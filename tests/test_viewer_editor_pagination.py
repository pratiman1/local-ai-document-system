"""
tests/test_viewer_editor_pagination.py
--------------------------------------
Verifies that Next ▶, ◀ Prev, and Page Selector stay 100% in sync with zero
snap-back to Page 1 in both:
  1. Book Library Document Viewer (`_render_predownload_viewer_and_hitl`)
  2. Page Editing Studio / Editor View (`word` tab)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from services.pagination_state import (
    apply_widget_page_change,
    step_pagination_state,
    sync_pagination_widget_before_render,
)


def test_book_library_viewer_next_prev_never_snaps_back_to_page1() -> None:
    ss: Dict[str, Any] = {}
    pages = [1, 2, 3, 4, 5]
    lkey = "lib_pv_page"
    wkey = "lib_pv_pg_num"

    # Initial render -> Page 1
    cur = sync_pagination_widget_before_render(ss, logical_key=lkey, widget_key=wkey, valid_pages=pages)
    assert cur == 1 and ss[lkey] == 1 and ss[wkey] == 1

    # Click Next -> Page 2 (both logical and widget keys updated atomically!)
    step_pagination_state(ss, logical_key=lkey, widget_key=wkey, valid_pages=pages, delta=1)
    assert ss[lkey] == 2 and ss[wkey] == 2

    # Next rerun renders -> stays on Page 2 (zero snap-back!)
    cur2 = sync_pagination_widget_before_render(ss, logical_key=lkey, widget_key=wkey, valid_pages=pages)
    assert cur2 == 2 and ss[lkey] == 2 and ss[wkey] == 2

    # Click Next again -> Page 3
    step_pagination_state(ss, logical_key=lkey, widget_key=wkey, valid_pages=pages, delta=1)
    assert ss[lkey] == 3 and ss[wkey] == 3

    # Click Prev -> Page 2
    step_pagination_state(ss, logical_key=lkey, widget_key=wkey, valid_pages=pages, delta=-1)
    assert ss[lkey] == 2 and ss[wkey] == 2

    # User types Page 5 into number_input -> on_change syncs logical key
    ss[wkey] = 5
    apply_widget_page_change(ss, logical_key=lkey, widget_key=wkey, valid_pages=pages)
    assert ss[lkey] == 5 and ss[wkey] == 5

    # Clamping at upper bound
    step_pagination_state(ss, logical_key=lkey, widget_key=wkey, valid_pages=pages, delta=1)
    assert ss[lkey] == 5 and ss[wkey] == 5


def test_editor_view_next_prev_and_selectbox_sync() -> None:
    ss: Dict[str, Any] = {}
    pages = [1, 2, 3, 4]
    lkey = "word_active_page"
    wkey = "word_page_select_hin"

    assert sync_pagination_widget_before_render(ss, logical_key=lkey, widget_key=wkey, valid_pages=pages) == 1

    # Click Next -> Page 2
    step_pagination_state(ss, logical_key=lkey, widget_key=wkey, valid_pages=pages, delta=1)
    assert ss[lkey] == 2 and ss[wkey] == 2

    # User selects Page 4 from dropdown
    ss[wkey] = 4
    apply_widget_page_change(ss, logical_key=lkey, widget_key=wkey, valid_pages=pages)
    assert ss[lkey] == 4 and ss[wkey] == 4

    # Click Prev -> Page 3
    step_pagination_state(ss, logical_key=lkey, widget_key=wkey, valid_pages=pages, delta=-1)
    assert ss[lkey] == 3 and ss[wkey] == 3

    # Switch to a shorter 2-page book -> safely clamps to Page 1 without ValueError
    assert sync_pagination_widget_before_render(ss, logical_key=lkey, widget_key=wkey, valid_pages=[1, 2]) == 1
    assert ss[lkey] == 1 and ss[wkey] == 1


def test_web_app_has_no_stale_widget_overwrite_blocks() -> None:
    src = Path("/Users/apple/.gemini/antigravity/scratch/Local_AI_Document_System/web_app.py").read_text(encoding="utf-8")
    assert "if int(chosen_pg) != cur_pg:" not in src
    assert "if chosen_p != cur_p_num:" not in src
    assert "step_pagination_state" in src
    assert "apply_widget_page_change" in src
