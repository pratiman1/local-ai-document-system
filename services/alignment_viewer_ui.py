"""
services/alignment_viewer_ui.py
-------------------------------
Full-Width `@st.dialog` Side-by-Side Input vs. Output Alignment Viewer Pop-Up
with Explicit AI Input-Alignment Correction for KLINGUA AI.

Replaces cramped inline previews with a spacious, book-sheet comparison where users can:
  1. Visually inspect Input Page vs. Translated Output Page side-by-side (with ¶ paragraph
     markers, headings, lists, and proper RTL/LTR alignment).
  2. See the exact Alignment Parity Score (0–100%) and structural mismatches vs. Input.
  3. Click `🤖 AI Match Input Alignment` using an explicit AI Alignment Model (DigitalOcean AI
     or Local Ollama `qwen2.5:3b-instruct` + deterministic mirror fallback) to re-align the
     Output Page to mirror the Input Page 1-to-1, with live Before → After parity jump.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import html as html_lib
import re
from typing import Any, Callable, Dict, List, Optional

import streamlit as st

from services.ai_alignment_engine import (
    ai_align_page_to_input,
    get_suggested_grammar_and_alignment_models,
    score_alignment_parity,
)


def _render_paper_sheet_html(
    text: str,
    *,
    alignment: str = "justify",
    direction: str = "ltr",
    accent_color: str = "#334155",
) -> str:
    paras = [p.strip() for p in re.split(r"\n\s*\n+", (text or "").strip()) if p.strip()]
    if not paras:
        body = "<em style='color:#94a3b8;'>(Empty page)</em>"
    else:
        chunks: List[str] = []
        for idx, p in enumerate(paras, start=1):
            escaped = html_lib.escape(p).replace("\n", "<br/>")
            chunks.append(
                f"<div style='margin-bottom:14px;padding-left:8px;border-left:2.5px solid {accent_color};'>"
                f"<span style='font-size:10px;font-weight:700;color:{accent_color};"
                f"background:#f1f5f9;padding:1px 5px;border-radius:4px;margin-right:6px;'>¶{idx}</span>"
                f"{escaped}</div>"
            )
        body = "".join(chunks)

    return (
        f"<div style='background:#ffffff;color:#111827;padding:22px 26px;"
        f"border:1.5px solid #cbd5e1;border-radius:10px;box-shadow:0 2px 6px rgba(0,0,0,0.06);"
        f"min-height:420px;max-height:540px;overflow-y:auto;text-align:{alignment};"
        f"direction:{direction};line-height:1.78;font-size:15px;font-family:Noto Serif,Georgia,serif;'>"
        f"{body}</div>"
    )


@st.dialog("📐 Full-Page Side-by-Side Alignment Viewer & AI Aligner", width="large")
def show_side_by_side_alignment_dialog(
    *,
    job_id: str,
    filename: str,
    target_lang: str,
    page_numbers: List[int],
    initial_page: int,
    load_page_fn: Callable[[int], Optional[Dict[str, Any]]],
    save_page_fn: Optional[Callable[[int, str, str], None]] = None,
) -> None:
    """Full-width modal pop-up for side-by-side Input vs Output visual alignment inspection & AI fixing."""
    sorted_pns = sorted(set(int(p) for p in page_numbers)) or [int(initial_page)]
    pg_state_key = f"align_dlg_pg_{job_id}"
    if pg_state_key not in st.session_state or st.session_state[pg_state_key] not in sorted_pns:
        st.session_state[pg_state_key] = initial_page if initial_page in sorted_pns else sorted_pns[0]

    cur_pn = int(st.session_state[pg_state_key])
    cur_idx = sorted_pns.index(cur_pn)
    pg_data = load_page_fn(cur_pn) or {}

    orig_txt = str(pg_data.get("original_text") or "")
    trans_txt = str(pg_data.get("translated_text") or "")
    cur_align = str(pg_data.get("alignment") or ("right" if target_lang in ("urd", "ara") else "justify"))

    parity = score_alignment_parity(
        orig_txt, trans_txt, target_lang=target_lang, current_alignment=cur_align
    )
    bp = parity["input_blueprint"]

    # ---- Top Navigation & Alignment Parity Scorecard ----
    n1, n2, n3, n4 = st.columns([1.0, 1.5, 1.0, 1.8])
    with n1:
        if st.button("◀ Prev Page", disabled=(cur_idx <= 0), use_container_width=True, key=f"adlg_prev_{job_id}"):
            st.session_state[pg_state_key] = sorted_pns[cur_idx - 1]
            st.rerun()
    with n2:
        st.markdown(
            f"<div style='text-align:center;padding-top:6px;font-weight:700;'>"
            f"Page {cur_pn} of {sorted_pns[-1]} (`{filename}`)</div>",
            unsafe_allow_html=True,
        )
    with n3:
        if st.button("Next Page ▶", disabled=(cur_idx >= len(sorted_pns) - 1), use_container_width=True, key=f"adlg_next_{job_id}"):
            st.session_state[pg_state_key] = sorted_pns[cur_idx + 1]
            st.rerun()
    with n4:
        p_sc = parity["parity_score"]
        p_badge = "🟢" if p_sc >= 88 else ("🟡" if p_sc >= 70 else "🔴")
        st.metric("Alignment Parity vs Input", f"{p_badge} {p_sc}%")

    # Structural parity strip
    s1, s2, s3, s4 = st.columns(4)
    s1.caption(f"**Paragraphs:** Input `{bp['paragraph_count']}` vs Output `{parity['output_paragraphs']}`")
    s2.caption(f"**Headings:** Input `{bp['heading_count']}` vs Output `{parity['output_headings']}`")
    s3.caption(f"**Lists/Bullets:** Input `{bp['bullet_lines']}` vs Output `{parity['output_bullets']}`")
    s4.caption(f"**Alignment:** `{cur_align.upper()}` (Recommended: `{parity['recommended_alignment'].upper()}`)")

    if parity["mismatches"]:
        st.warning("**Alignment Differences Detected:** " + " · ".join(parity["mismatches"]))
    else:
        st.success("✅ Output page structure and alignment match the Input Page closely!")

    # ---- Explicit AI Alignment Model Action Bar ----
    model_opts = get_suggested_grammar_and_alignment_models(probe_ollama=True)
    m_ids = [m[0] for m in model_opts]
    m_lbls = {m[0]: m[1] for m in model_opts}

    with st.container(border=True):
        a1, a2, a3 = st.columns([2.0, 1.5, 1.3])
        with a1:
            chosen_align_model = st.selectbox(
                "Explicit AI Alignment Model (compares Input → restructures Output)",
                options=m_ids,
                format_func=lambda k: m_lbls.get(k, k),
                key=f"adlg_model_{job_id}",
            )
        with a2:
            st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
            if st.button(
                "🤖 AI Match Input Alignment",
                type="primary",
                use_container_width=True,
                key=f"adlg_ai_align_{job_id}_{cur_pn}",
                help="Uses the selected AI Alignment model to mirror Input Page paragraphs, headings, lists & alignment 1-to-1.",
            ):
                with st.spinner(f"Aligning Page {cur_pn} to match Input using `{chosen_align_model}`..."):
                    ares = ai_align_page_to_input(
                        orig_txt,
                        trans_txt,
                        target_lang=target_lang,
                        current_alignment=cur_align,
                        model_name=chosen_align_model,
                    )
                if save_page_fn is not None:
                    save_page_fn(cur_pn, ares["aligned_text"], ares["recommended_alignment"])
                st.session_state[f"adlg_last_res_{job_id}_{cur_pn}"] = ares
                st.rerun()
        with a3:
            st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
            man_align = st.selectbox(
                "Quick Manual Align",
                options=["justify", "left", "right"],
                index=["justify", "left", "right"].index(cur_align) if cur_align in ("justify", "left", "right") else 0,
                label_visibility="collapsed",
                key=f"adlg_man_align_{job_id}_{cur_pn}",
            )
            if man_align != cur_align and save_page_fn is not None:
                save_page_fn(cur_pn, trans_txt, man_align)
                st.rerun()

        last_ares = st.session_state.get(f"adlg_last_res_{job_id}_{cur_pn}")
        if isinstance(last_ares, dict):
            st.success(
                f"✅ **AI Alignment Applied (`{last_ares['engine_used']}` · `{last_ares['elapsed_seconds']}s`):** "
                f"Parity Score **{last_ares['before_parity_score']}% → {last_ares['after_parity_score']}%** "
                f"(Alignment set to `{last_ares['recommended_alignment'].upper()}`)"
            )

    # ---- Full-Width 2-Column Visual Paper-Sheet Comparison ----
    c_in, c_out = st.columns(2)
    with c_in:
        st.markdown(f"**📄 Input Page {cur_pn} — Original Structure (`{bp['paragraph_count']}` ¶)**")
        in_dir = "rtl" if re.search(r"[\u0600-\u06FF]", orig_txt[:400]) else "ltr"
        st.markdown(
            _render_paper_sheet_html(orig_txt, alignment="right" if in_dir == "rtl" else "justify", direction=in_dir, accent_color="#475569"),
            unsafe_allow_html=True,
        )
    with c_out:
        st.markdown(f"**🌐 Output Page {cur_pn} — Translated Alignment (`{target_lang.upper()}` · `{cur_align.upper()}` · `{parity['output_paragraphs']}` ¶)**")
        st.markdown(
            _render_paper_sheet_html(trans_txt, alignment=cur_align, direction=parity["direction"], accent_color="#2563eb"),
            unsafe_allow_html=True,
        )

    st.divider()
    if st.button("✖️ Close Alignment Viewer", use_container_width=True, key=f"adlg_close_{job_id}"):
        st.session_state.pop("_open_alignment_dialog_req", None)
        st.rerun()
