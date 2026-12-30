"""
services/translation_choice_ui.py
---------------------------------
Lets the person who translates choose between cloud AI and an H100 batch, with the estimated cost, time
and quality of both, and shows the report of the last H100 batch.

100% pure-Python: zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Sequence

import streamlit as st

from services.batch_book_run import h100_choice
from services.book_cost_budget import MAX_INR_PER_400_PAGES
from services.gpu_ephemeral_orchestrator import GPU_SERVERS

CLOUD = "cloud"
H100 = "h100"
SERVER_KEY = "gpu_server"  # the server picked for the next batch, read when the batch is started
_LABELS = {CLOUD: "☁️ Cloud AI (recommended)", H100: "🖥️ H100 batch"}


def render_translation_choice(
    *, key: str, book_pages: Sequence[int], languages: Sequence[str], all_pdf: bool, default: str = CLOUD
) -> str:
    """Shows the choice and returns `CLOUD` or `H100`. The H100 can be chosen for any PDF when it is set up."""
    h100 = h100_choice(book_pages, languages, all_pdf=all_pdf)
    if h100.blocked:
        st.session_state[key] = CLOUD
    else:
        st.session_state.setdefault(key, default)
    captions = [
        f"Cost: up to ₹{h100.limit_inr:,.0f} (₹{MAX_INR_PER_400_PAGES:.0f} per 400 pages in each language). "
        "Quality: expected to be higher. A low-cost model translates and proofreads every page, and a stronger model "
        "redoes as many pages as the limit pays for.",
        h100.blocked
        or f"Cost: about {h100.cost}, "
        + (f"MORE than the ₹{h100.limit_inr:,.0f} limit, at most ₹{h100.max_inr:,.0f}. " if h100.over_limit
           else "capped at the same limit. ")
        + f"Time: about {h100.hours} hours on the server, after up to 45 minutes to start it. "
        f"Quality: lower. {h100.quality} Pages that fail a check go to cloud AI. "
        "Cost and time are estimates that no real run has confirmed yet.",
    ]
    chosen = st.radio(
        "How should this be translated?",
        options=[CLOUD, H100],
        format_func=_LABELS.__getitem__,
        captions=captions,
        disabled=bool(h100.blocked),
        key=key,
    )
    if chosen == H100 and h100.over_limit:
        st.warning(f"This book is small for an H100. You may pay up to ₹{h100.max_inr:,.0f} for the server.")
    if chosen == H100:
        names = list(GPU_SERVERS)
        st.session_state.setdefault(f"{key}_server", st.session_state.get(SERVER_KEY, names[0]))
        st.session_state[SERVER_KEY] = st.radio(
            "Server",
            options=names,
            format_func=lambda name: f"{name} (${GPU_SERVERS[name][1]:.2f} an hour)",
            horizontal=True,
            key=f"{key}_server",
            help="H200 is on trial: it has more memory, and no book has been run on it yet. "
            "The cost and time above are worked out for H100.",
        )
    st.caption(
        "Glossary: from 8 pages up, one fixed form for each recurring name and term is collected automatically "
        "and used on every page. Terms you have approved always win."
    )
    return chosen


def render_last_batch_report(batches_root: Path) -> None:
    """The report of the newest batch in `batches_root`: one line for each book and language."""
    reports = sorted(Path(batches_root).glob("*/output/report.csv"), key=lambda p: p.stat().st_mtime)
    if not reports:
        return
    content = reports[-1].read_bytes()
    rows = list(csv.DictReader(io.StringIO(content.decode("utf-8-sig"))))
    ready = sum(row["status"] == "ready" for row in rows)
    with st.expander(f"📋 Last H100 batch: {ready} of {len(rows)} translated books ready"):
        st.caption("Ready means that every page passed every check. The finished books are in the Book Library.")
        st.dataframe(rows, hide_index=True, width="stretch")
        st.download_button(
            "Download report", content, file_name="batch_report.csv", mime="text/csv", key="h100_batch_report_btn"
        )
        defects = reports[-1].with_name("defect_map.csv")
        if defects.is_file():
            st.download_button(
                "Download defect map", defects.read_bytes(), file_name="defect_map.csv", mime="text/csv",
                key="h100_batch_defects_btn",
            )
