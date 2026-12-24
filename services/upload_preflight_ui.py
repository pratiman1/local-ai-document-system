"""
services/upload_preflight_ui.py
-------------------------------
Native Streamlit `@st.dialog` Upload Preflight, Interactive Pipeline Settings,
Live Effect Demonstrator & Server Capacity Advisor Pop-Up for KLINGUA AI.

Displays automatically when a user uploads one or more books (or picks Source Book(s)
from Book Library) so they can:
  1. Configure Pipeline Settings directly inside the pop-up (Multi-Language selection,
     Multi-Book batch overview, Quality/Tone, Output Format, Parallel Workers, Core Indic Refinement).
  2. See the LIVE Effect of those settings (Books × Languages = Deliverables, Est. Runtime,
     Peak RAM, Sequential Queue strategy) compared against real Server Capacity & Optimum Load.
  3. Apply 1-click Optimum Recommended Settings tuned to the server's hardware.
  4. Review auto-configured Primary & Fallback models + live subsystem Start/Stop/Free-RAM controls.
  5. Accept & Move Ahead to launch the hardened pipeline flawlessly.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import streamlit as st

from services.ai_usage_ledger import format_usd
from services.upload_preflight import (
    auto_configure_preflight_environment,
    compute_system_capacity_recommendation,
    execute_preflight_subsystem_action,
)
from services.translation_choice_ui import CLOUD, render_translation_choice

_QUALITY_OPTIONS = {
    "balanced_1b": "Balanced Human-Like (Recommended)",
    "max_literary": "Maximum Literary Quality (Slower · Deep SOV)",
    "fast_draft": "Fast Draft (Low CPU / Large 100+ Page Books)",
}
_TONE_OPTIONS = [
    "Natural Book / Literary",
    "Formal / Academic",
    "Legal / Court Official",
    "Simple / Conversational",
]
_OUTPUT_FMT_OPTIONS = {
    "same_as_input": "Same Format as Input (100% Exact Fidelity)",
    "pdf": "Precision PDF (HarfBuzz + Noto Fonts)",
    "docx": "Word Document (.docx)",
    "html": "Interactive HTML5 Book (.html)",
    "xlsx": "Bilingual Excel Sheet (.xlsx)",
}


@st.dialog("🚀 Translation Preflight, Pipeline Settings & Capacity Plan", width="large")
def show_upload_preflight_dialog(
    *,
    plan: Dict[str, Any],
    upload_sig: str,
    current_user: Optional[Any] = None,
    code_to_label: Optional[Dict[str, str]] = None,
    model_mgr: Optional[Any] = None,
    batch_books: Optional[Sequence[Dict[str, Any]]] = None,
    available_lang_codes: Optional[Sequence[str]] = None,
    pdf_bytes: Optional[bytes] = None,
    choose_engine: bool = False,
) -> None:
    """Interactive modal pop-up for Pipeline Settings, Capacity Advisor, Model Chain & Launch."""
    lbl = lambda c: (code_to_label or {}).get(c, str(c).upper())
    src_lang = str(plan.get("source_lang") or "eng")
    src_lbl = lbl(src_lang)

    books_list = list(batch_books or [{"filename": plan["filename"], "pages": plan["total_pages"], "format": plan["format"]}])
    num_books = max(1, len(books_list))
    total_batch_pages = sum(max(1, int(b.get("pages") or 1)) for b in books_list)

    # Apply 1-click Optimum Recommended Settings if queued
    opt_apply = st.session_state.pop("_pf_apply_optimum_preset", None)
    if isinstance(opt_apply, dict):
        st.session_state["pf_dlg_quality_mode"] = opt_apply["quality_mode"]
        st.session_state["pf_dlg_workers"] = opt_apply["workers"]
        st.session_state["pf_dialog_core_indic_chk"] = True

    # ---- Section 1: Interactive Pipeline Settings (Live Effect) ----
    with st.container(border=True):
        st.markdown("##### ⚙️ 1. Pipeline Settings (Change Any Setting to See Live Load & Output Effect)")

        lang_pool = [c for c in (available_lang_codes or list((code_to_label or {}).keys()) or ["hin", "mar", "ben", "tam", "tel", "guj", "kan", "mal", "pan", "urd", "eng"]) if c != src_lang]
        default_tgts = [t for t in (plan.get("target_langs") or ["hin"]) if t in lang_pool] or (lang_pool[:1] if lang_pool else ["hin"])

        ps1, ps2 = st.columns([2.2, 1.8])
        with ps1:
            chosen_target_langs = st.multiselect(
                f"Target Languages (Source: {src_lbl} — select 1 or more)",
                options=lang_pool,
                default=default_tgts,
                format_func=lbl,
                key="pf_dlg_target_langs",
            )
        with ps2:
            chosen_output_fmt = st.selectbox(
                "Final Deliverable Format",
                options=list(_OUTPUT_FMT_OPTIONS.keys()),
                format_func=lambda k: _OUTPUT_FMT_OPTIONS[k],
                key="pf_dlg_output_fmt",
            )

        ps3, ps4, ps5 = st.columns([1.6, 1.5, 1.1])
        with ps3:
            chosen_quality = st.selectbox(
                "Human-Quality Mode",
                options=list(_QUALITY_OPTIONS.keys()),
                format_func=lambda k: _QUALITY_OPTIONS[k],
                key="pf_dlg_quality_mode",
            )
        with ps4:
            chosen_tone = st.selectbox(
                "Tone / Register",
                options=_TONE_OPTIONS,
                key="pf_dlg_tone",
            )
        with ps5:
            chosen_workers = st.slider(
                "Parallel Workers",
                min_value=1,
                max_value=4,
                value=int(st.session_state.get("pf_dlg_workers", 2)),
                key="pf_dlg_workers",
                help="Parallelizes OCR & Grammar while keeping PyTorch ML serialized (1 slot) for VPS safety.",
            )

        _enable_core_ref = st.checkbox(
            "🇮🇳 Run Full Offline Indian-Language Core Pipeline Automatically (Translation → 100% Indic Grammar → Input Alignment → Human-Like SOV Polish → Benchmark)",
            value=bool(st.session_state.get("_preflight_enable_core_indic_refinement", True)),
            key="pf_dialog_core_indic_chk",
        )
        st.session_state["_preflight_enable_core_indic_refinement"] = _enable_core_ref

        # Smart PDF Split-and-Process Selector + Blank-PDF Preflight Guard (inside modal!)
        _pf_split_mode = "full"
        _pf_split_pages: List[int] = []
        _pf_split_save_rem = True
        _pf_split_err = ""
        _pf_blank_info: Dict[str, Any] = {}
        _is_single_pdf_pf = bool(
            num_books == 1
            and str(plan.get("format") or "").strip().lower().lstrip(".") == "pdf"
            and pdf_bytes
        )
        if _is_single_pdf_pf:
            from services.pdf_splitter import (
                PdfSplitError as _PfSplitErr,
                auto_select_sample_pages as _pf_auto_sel,
                detect_blank_pdf as _pf_detect_blank,
                parse_page_selection as _pf_parse_sel,
            )
            if st.session_state.get("_pf_blank_sig") != upload_sig:
                _s1_cached_blk = st.session_state.get("_step1_blank_info")
                if (
                    isinstance(_s1_cached_blk, dict)
                    and st.session_state.get("_step1_scan_key") == (plan.get("filename"), len(pdf_bytes))
                ):
                    _pf_blank_info = dict(_s1_cached_blk)
                else:
                    try:
                        _pf_blank_info = _pf_detect_blank(pdf_bytes)
                    except Exception:
                        _pf_blank_info = {"is_blank": False}
                st.session_state["_pf_blank_sig"] = upload_sig
                st.session_state["_pf_blank_info"] = _pf_blank_info
            else:
                _pf_blank_info = dict(st.session_state.get("_pf_blank_info") or {})

            if _pf_blank_info.get("is_blank"):
                st.error(
                    f"🚫 **Blank / Visually Empty PDF Detected (`{_pf_blank_info.get('max_ink_pct', 0.0)}%` visible ink across "
                    f"`{_pf_blank_info.get('sampled_pages', 0)}` sampled pages)** — This file renders blank pages "
                    "(even if hidden/invisible text exists). Launch is blocked; please upload the original non-blank PDF."
                )

            if total_batch_pages > 2 and not _pf_blank_info.get("is_blank"):
                st.markdown(f"**✂️ Smart PDF Split-and-Process** (`{total_batch_pages}` pages — untouched original is always preserved)")
                _pf_split_mode = st.radio(
                    "Pages to Process (Modal)",
                    options=["full", "manual_slice", "auto_sample"],
                    format_func=lambda m: {
                        "full": f"📚 Full Book (all {total_batch_pages} pages)",
                        "manual_slice": "✂️ Specific Pages (e.g. 45-46 or 12, 87)",
                        "auto_sample": "✨ Auto-Pick 2 Best Sample Pages (Fast ~20s Check)",
                    }[m],
                    horizontal=True,
                    key="pf_dlg_split_mode",
                    label_visibility="collapsed",
                )
                if _pf_split_mode == "manual_slice":
                    _sp_c1, _sp_c2 = st.columns([2.0, 2.0])
                    with _sp_c1:
                        _pf_spec = st.text_input(
                            "Page Numbers / Range",
                            value=str(st.session_state.get("pf_dlg_page_spec", "1-2")),
                            placeholder="e.g. 45-46 or 12, 87",
                            key="pf_dlg_page_spec",
                        )
                    with _sp_c2:
                        _pf_split_save_rem = st.checkbox(
                            "Also save remaining pages as separate PDF part",
                            value=True,
                            key="pf_dlg_split_save_rem_m",
                        )
                    try:
                        _pf_split_pages = _pf_parse_sel(_pf_spec, total_pages=total_batch_pages)
                        st.caption(f"✅ Extracting **{len(_pf_split_pages)} page(s)**: `{', '.join(str(p) for p in _pf_split_pages[:10])}`")
                    except _PfSplitErr as _pe:
                        _pf_split_err = str(_pe)
                        st.error(f"⚠️ {_pf_split_err}")
                elif _pf_split_mode == "auto_sample":
                    if st.session_state.get("_pf_auto_sig") != upload_sig:
                        try:
                            _pf_ap = _pf_auto_sel(pdf_bytes, target_count=2)
                        except Exception as _ape:
                            _pf_ap = {"selected_pages": [1, 2], "picks": [], "error": str(_ape)}
                        st.session_state["_pf_auto_sig"] = upload_sig
                        st.session_state["_pf_auto_res"] = _pf_ap
                    _pf_ap = dict(st.session_state.get("_pf_auto_res") or {})
                    _pf_split_pages = list(_pf_ap.get("selected_pages") or [])
                    _pf_split_save_rem = st.checkbox(
                        "Also save remaining pages as separate PDF part",
                        value=True,
                        key="pf_dlg_split_save_rem_a",
                    )
                    if _pf_ap.get("picks"):
                        _pick_txt = " · ".join(f"**Page {pk['page']}** ({pk.get('reason', '')})" for pk in _pf_ap["picks"])
                        st.caption(f"✨ Auto-Selected: {_pick_txt}")

        if num_books > 1:
            st.markdown(f"**📚 Multi-Book Batch Loaded ({num_books} Books · {total_batch_pages} Total Pages):**")
            st.dataframe(
                [{"#": i, "Book File": b["filename"], "Format": str(b.get("format", "PDF")).upper(), "Pages": b.get("pages", 1)} for i, b in enumerate(books_list, start=1)],
                width="stretch",
                hide_index=True,
            )

    # ---- Section 2: Live Effect Demonstration & Server Capacity Recommendation ----
    effective_batch_pages = (
        len(_pf_split_pages)
        if (_pf_split_mode in ("manual_slice", "auto_sample") and _pf_split_pages)
        else total_batch_pages
    )
    chosen_engine = ""
    if choose_engine and chosen_target_langs:
        with st.container(border=True):
            chosen_engine = render_translation_choice(
                key="pf_dlg_engine",
                book_pages=[max(1, int(b.get("pages") or 1)) for b in books_list]
                if effective_batch_pages == total_batch_pages
                else [effective_batch_pages],
                languages=chosen_target_langs,
                all_pdf=all(str(b["filename"]).lower().endswith(".pdf") for b in books_list),
                default=str(st.session_state.get("translation_engine") or CLOUD),
            )
    live_cap = compute_system_capacity_recommendation(
        num_books=num_books,
        total_pages=effective_batch_pages,
        num_languages=max(1, len(chosen_target_langs)),
        quality_mode=chosen_quality,
        max_workers=chosen_workers,
        enable_core_refinement=_enable_core_ref,
        output_format=_OUTPUT_FMT_OPTIONS.get(chosen_output_fmt, chosen_output_fmt),
        host_capacity=(plan.get("capacity_report") or {}).get("host_capacity"),
    )
    eff = live_cap["effects"]
    hcap = live_cap["host_capacity"]

    with st.container(border=True):
        cap_h1, cap_h2 = st.columns([2.3, 1.5])
        with cap_h1:
            st.markdown(f"##### 📊 2. Live Effect of Settings & Server Capacity Advisor — {live_cap['load_badge']}")
        with cap_h2:
            if st.button("⚡ Apply Optimum Recommended Settings", width="stretch", key="pf_dlg_apply_opt_btn"):
                st.session_state["_pf_apply_optimum_preset"] = {
                    "quality_mode": live_cap["recommended_quality_mode"],
                    "workers": live_cap["optimum_workers"],
                }
                st.rerun()

        cm1, cm2, cm3, cm4 = st.columns(4)
        cm1.metric("Workload Matrix", f"{num_books} × {len(chosen_target_langs)}", f"{live_cap['conversion_units']} output(s)")
        cm2.metric("Total Page-Passes", str(live_cap["total_page_passes"]), f"Optimum <= {live_cap['optimum_pages_per_batch']}")
        cm3.metric("Est. Runtime", eff["estimated_runtime_label"], f"Peak RAM ~{eff['estimated_peak_ram_gb']} GB")
        cm4.metric("Server Capacity", f"{hcap['total_ram_gb']:.1f} GB RAM", f"{hcap['cpu_cores']} vCPU · {hcap['swap_gb']:.1f}G Swap")

        st.progress(min(1.0, float(live_cap["load_pct"]) / 100.0))
        st.caption(
            f"**🎯 Live Effect Preview:** {eff['workload_formula']} · **Strategy:** {eff['execution_strategy']}  \n"
            f"**📦 Output Effect:** {eff['output_effect']}"
        )
        for rec_line in live_cap["recommendations"]:
            st.markdown(f"- {rec_line}")

    # ---- Section 3: Exact Steps & Metadata-Driven Indian-Language Core Engine ----
    _icp = plan.get("indic_core_plan") or {}
    with st.expander("📋 3. Exact 6-Step Pipeline Blueprint & Document Metadata Intelligence", expanded=False):
        if _icp.get("is_indian_language_job"):
            ic1, ic2, ic3, ic4 = st.columns(4)
            ic1.metric("Domain", str(_icp.get("content_domain", "general")).replace("_", " ").title())
            ic2.metric("Source Script", str(_icp.get("indic_script_profile", "Latin")))
            ic3.metric("Input Alignment", str(_icp.get("dominant_alignment", "justify")).title())
            ic4.metric("Grammar Model", str(_icp.get("grammar_model_name", "qwen2.5:3b-instruct")))
            st.caption(f"🧠 **2-Phase RAM Handoff:** {_icp.get('memory_handoff_plan', '')}")
        for stp in plan.get("pipeline_steps") or []:
            st.markdown(f"**Step {stp['step']} — {stp['title']}:** {stp['detail']}")

    # ---- Section 4: Auto-Configured Models & Fallback Chain ----
    with st.container(border=True):
        st.markdown("##### 🤖 4. Auto-Configured Models & Automatic Fallback Chain")
        ready_models: List[Dict[str, Any]] = list(plan.get("ready_models") or [])
        prim_m = plan.get("primary_model")
        fall_m = plan.get("fallback_model")

        m1, m2, m3 = st.columns(3)
        with m1:
            if ready_models:
                ready_ids = [m["model_id"] for m in ready_models]
                id_to_lbl = {m["model_id"]: f"{m['label']}" for m in ready_models}
                _plan_prim_id = prim_m["model_id"] if (prim_m and prim_m["model_id"] in ready_ids) else ready_ids[0]
                if (
                    st.session_state.get("_pf_last_synced_sidebar_mid") != _plan_prim_id
                    or st.session_state.get("pf_dialog_primary_model") not in ready_ids
                ):
                    st.session_state["pf_dialog_primary_model"] = _plan_prim_id
                    st.session_state["_pf_last_synced_sidebar_mid"] = _plan_prim_id
                chosen_primary = st.selectbox(
                    "Primary Translation Model",
                    options=ready_ids,
                    format_func=lambda mid: id_to_lbl.get(mid, mid),
                    key="pf_dialog_primary_model",
                )
            else:
                chosen_primary = prim_m["model_id"] if prim_m else ""
                st.error("No downloaded translation model ready.")
        with m2:
            st.markdown("**Automatic Fallback Model**")
            alt_ready = [m for m in ready_models if m["model_id"] != chosen_primary]
            chosen_fallback = alt_ready[0]["model_id"] if alt_ready else (fall_m["model_id"] if fall_m else "")
            if alt_ready:
                st.success(f"🛡️ {alt_ready[0]['label']}")
            else:
                st.caption("Single downloaded model active.")
        with m3:
            st.markdown("**Grammar & Human Polish**")
            st.info(plan.get("polish_engine_label", "Offline Indic Rules"))

        if plan.get("do_configured"):
            bchk = plan.get("budget_check") or {}
            cest = plan.get("cost_estimate") or {}
            if bchk.get("allowed"):
                st.caption(
                    f"💰 **DigitalOcean AI Cost:** Est. polish `{format_usd(cest.get('estimated_cost_usd', 0.0))}` "
                    f"(≈ ₹{float(cest.get('estimated_cost_inr', 0.0)):.2f}) · "
                    f"Remaining monthly budget: **{format_usd(bchk.get('remaining_usd', 0.0))}**"
                )
            else:
                st.warning(f"🔒 **Admin Budget/RBAC:** {bchk.get('reason')} — Runs 100% locally with zero cloud cost.")

    # ---- Section 5: Live Subsystem Health — What Is Running / What to Start or Stop ----
    with st.container(border=True):
        sc_hdr1, sc_hdr2 = st.columns([2.4, 1.4])
        with sc_hdr1:
            st.markdown("##### 🩺 5. Live System & Model Status (What Is Running / What to Start or Stop)")
        with sc_hdr2:
            if st.button("🔧 Auto-Configure Required Systems", width="stretch", key="pf_dialog_auto_cfg_btn"):
                res_cfg = auto_configure_preflight_environment(plan, actor=current_user, model_mgr=model_mgr)
                st.session_state["_pf_dialog_notice"] = ("success", " · ".join(res_cfg["actions"]))
                st.rerun()

        notice = st.session_state.pop("_pf_dialog_notice", None)
        if notice:
            lvl, msg = notice
            getattr(st, lvl if lvl in ("success", "warning", "error", "info") else "info")(msg)

        is_admin = bool(plan.get("is_admin"))
        for sub in plan.get("subsystems") or []:
            r1, r2, r3 = st.columns([1.8, 2.3, 1.1])
            with r1:
                st.markdown(f"**{sub['name']}**  \n{sub['badge']}")
            with r2:
                st.caption(f"{sub['detail']}  \n👉 _{sub['advice']}_")
            with r3:
                act = sub.get("action", "none")
                admin_only = bool(sub.get("admin_only_action"))
                if act == "unload_ram":
                    if st.button("🧹 Free RAM", key=f"pf_act_{sub['id']}", width="stretch"):
                        r = execute_preflight_subsystem_action("unload_ram", actor=current_user, model_mgr=model_mgr)
                        st.session_state["_pf_dialog_notice"] = ("success" if r["ok"] else "warning", r["message"])
                        st.rerun()
                elif act == "start_ollama" and is_admin:
                    if st.button("▶️ Start Ollama", key=f"pf_act_{sub['id']}", width="stretch"):
                        r = execute_preflight_subsystem_action("start_ollama", actor=current_user)
                        st.session_state["_pf_dialog_notice"] = ("success" if r["ok"] else "error", r["message"])
                        st.rerun()
                elif act == "stop_ollama" and is_admin:
                    if st.button("⏹️ Stop Ollama", key=f"pf_act_{sub['id']}", width="stretch"):
                        r = execute_preflight_subsystem_action("stop_ollama", actor=current_user)
                        st.session_state["_pf_dialog_notice"] = ("success" if r["ok"] else "error", r["message"])
                        st.rerun()
                elif act != "none" and admin_only and not is_admin:
                    st.caption("🔒 Admin only")

    # ---- Blocking Issues ----
    blocking = list(plan.get("blocking_issues") or [])
    if _pf_blank_info.get("is_blank"):
        blocking = [
            f"Blank / Empty PDF detected (`0` readable words and `{_pf_blank_info.get('max_ink_pct', 0.0)}%` ink across {_pf_blank_info.get('sampled_pages', 0)} sampled pages). Please upload a valid non-blank book PDF."
        ] + blocking
    if _pf_split_err:
        blocking = [f"Invalid page selection: {_pf_split_err}"] + blocking
    if not chosen_target_langs:
        blocking = ["Select at least 1 target language above."] + blocking
    if blocking:
        st.error("⚠️ **Action Required Before Starting Pipeline:**\n" + "\n".join(f"- {b}" for b in blocking))

    # ---- Section 6: Accept Plan & Move Ahead ----
    st.divider()
    accept_plan = st.checkbox(
        f"I reviewed the pipeline settings ({num_books} book(s) × {len(chosen_target_langs)} language(s)), capacity advisor, and models — proceed.",
        value=True if not blocking else False,
        key="pf_dialog_accept_chk",
    )

    f1, f2 = st.columns([2.2, 1.2])
    with f1:
        if st.button(
            f"🚀 Accept & Launch Pipeline ({num_books} Book(s) × {len(chosen_target_langs)} Lang(s))",
            type="primary",
            width="stretch",
            disabled=(bool(blocking) or not accept_plan),
            key="pf_dialog_launch_btn",
        ):
            st.session_state["_preflight_approved_sig"] = upload_sig
            st.session_state["_preflight_target_langs"] = list(chosen_target_langs)
            st.session_state["_preflight_engine"] = chosen_engine
            st.session_state["_preflight_selected_primary_model"] = chosen_primary
            if chosen_primary:
                st.session_state["_pending_selected_translation_model_id"] = chosen_primary
                if prim_m and chosen_primary != prim_m.get("model_id"):
                    st.session_state["sidebar_auto_select_model"] = False
            st.session_state["_preflight_selected_fallback_model"] = chosen_fallback
            st.session_state["_preflight_quality_mode"] = chosen_quality
            st.session_state["_preflight_tone_profile"] = chosen_tone
            st.session_state["_preflight_max_workers"] = int(chosen_workers)
            st.session_state["_preflight_output_format"] = chosen_output_fmt
            st.session_state["_preflight_grammar_model_name"] = str(_icp.get("grammar_model_name") or "qwen2.5:3b-instruct")
            st.session_state["_preflight_dominant_alignment"] = str(_icp.get("dominant_alignment") or "justify")
            st.session_state["_preflight_split_mode"] = _pf_split_mode
            st.session_state["_preflight_split_pages"] = list(_pf_split_pages)
            st.session_state["_preflight_split_save_remainder"] = bool(_pf_split_save_rem)
            st.session_state["_preflight_modal_open"] = False
            st.session_state["_preflight_trigger_launch"] = True
            st.rerun()
    with f2:
        if st.button("✖️ Close / Adjust Settings", width="stretch", key="pf_dialog_cancel_btn"):
            st.session_state["_preflight_dismissed_sig"] = upload_sig
            st.session_state["_preflight_modal_open"] = False
            st.rerun()
