"""
services/upload_preflight_ui.py
-------------------------------
Native Streamlit `@st.dialog` Upload Preflight & Pipeline Approval Pop-Up for KLINGUA AI.

Displays automatically when a user uploads a document (or picks a Source Book from
Book Library) so they see:
  1. Exact tailored steps the system will execute.
  2. Auto-configured Primary Translation Model, Automatic Fallback Model, and AI Polish Engine.
  3. Live subsystem running/stopped status with clear Start/Stop/Free-RAM advice & RBAC controls.
  4. Explicit user acceptance gate ("Accept Plan & Move Ahead with Pipeline") that immediately
     launches the durable background conversion job.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import streamlit as st

from services.ai_usage_ledger import format_usd
from services.upload_preflight import (
    auto_configure_preflight_environment,
    execute_preflight_subsystem_action,
)


@st.dialog("🚀 Translation Preflight & Pipeline Plan", width="large")
def show_upload_preflight_dialog(
    *,
    plan: Dict[str, Any],
    upload_sig: str,
    current_user: Optional[Any] = None,
    code_to_label: Optional[Dict[str, str]] = None,
    model_mgr: Optional[Any] = None,
) -> None:
    """Modal pop-up presenting the full preflight blueprint, model chain, subsystem status & accept gate."""
    lbl = lambda c: (code_to_label or {}).get(c, str(c).upper())
    src_lbl = lbl(plan["source_lang"])
    tgt_lbl = ", ".join(lbl(t) for t in (plan.get("target_langs") or [])) or "Select Target Language"

    # ---- Header Summary ----
    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Document", plan["format"], f"{plan['total_pages']} page(s)")
    h2.metric("Extraction Mode", "Hybrid OCR" if plan["needs_ocr"] else "Native Digital", f"{plan['scanned_pages']} scanned")
    h3.metric("Language Route", f"{src_lbl} →", tgt_lbl)
    h4.metric("Est. Duration", f"~{max(1, int(round(plan['estimated_seconds'])))}s", f"{plan.get('disk_models_count', 0)} model(s) on disk")

    st.caption(f"📄 File: `{plan['filename']}`")

    # ---- Section 1: Exact Pipeline Steps ----
    with st.container(border=True):
        st.markdown("##### 📋 1. Exact Steps the System Will Execute")
        for stp in plan.get("pipeline_steps") or []:
            st.markdown(f"**Step {stp['step']} — {stp['title']}:** {stp['detail']}")

    # ---- Section 1B: Metadata-Driven Offline Indian-Language Core Engine ----
    _icp = plan.get("indic_core_plan") or {}
    if _icp.get("is_indian_language_job"):
        with st.container(border=True):
            st.markdown("##### 🇮🇳 Offline Indian-Language Core Engine (Auto-Configured from Metadata)")
            ic1, ic2, ic3, ic4 = st.columns(4)
            ic1.metric("Content Domain", str(_icp.get("content_domain", "general")).replace("_", " ").title())
            ic2.metric("Source Script", str(_icp.get("indic_script_profile", "Latin")))
            ic3.metric("Input Alignment", str(_icp.get("dominant_alignment", "justify")).title())
            ic4.metric("VPS RAM Profile", "Full Literary" if _icp.get("recommended_ram_tier") == "full_literary" else "VPS Light")
            st.caption(
                f"🧠 **2-Phase Sequential RAM Handoff:** {_icp.get('memory_handoff_plan', '')}  \n"
                f"✍️ **Offline Grammar & Human-Prose Model:** {_icp.get('grammar_engine_label', '')}"
            )
            _enable_core_ref = st.checkbox(
                "Run Full Core Indian-Language Pipeline Automatically (Translation → 100% Indic Grammar → Input Alignment → Human-Like SOV Polish → Benchmark)",
                value=bool(st.session_state.get("_preflight_enable_core_indic_refinement", True)),
                key="pf_dialog_core_indic_chk",
            )
            st.session_state["_preflight_enable_core_indic_refinement"] = _enable_core_ref
            st.session_state["_preflight_grammar_model_name"] = str(_icp.get("grammar_model_name") or "qwen2.5:3b-instruct")
            st.session_state["_preflight_dominant_alignment"] = str(_icp.get("dominant_alignment") or "justify")

    # ---- Section 2: Auto-Configured Models & Fallback Chain ----
    with st.container(border=True):
        st.markdown("##### 🤖 2. Auto-Configured Models & Automatic Fallback Chain")
        ready_models: List[Dict[str, Any]] = list(plan.get("ready_models") or [])
        prim_m = plan.get("primary_model")
        fall_m = plan.get("fallback_model")

        m1, m2, m3 = st.columns(3)
        with m1:
            if ready_models:
                ready_ids = [m["model_id"] for m in ready_models]
                id_to_lbl = {m["model_id"]: f"{m['label']}" for m in ready_models}
                def_idx = ready_ids.index(prim_m["model_id"]) if (prim_m and prim_m["model_id"] in ready_ids) else 0
                chosen_primary = st.selectbox(
                    "Primary Translation Model",
                    options=ready_ids,
                    index=def_idx,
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
                st.caption("Single downloaded model active (no secondary fallback needed).")
        with m3:
            st.markdown("**AI Literary Polish & Benchmark**")
            st.info(plan.get("polish_engine_label", "Offline Rules"))

        # Show DigitalOcean AI cost awareness if DO AI is configured
        if plan.get("do_configured"):
            bchk = plan.get("budget_check") or {}
            cest = plan.get("cost_estimate") or {}
            if bchk.get("allowed"):
                st.caption(
                    f"💰 **DigitalOcean AI Cost Transparency:** Est. post-translation polish `{format_usd(cest.get('estimated_cost_usd', 0.0))}` "
                    f"(≈ ₹{float(cest.get('estimated_cost_inr', 0.0)):.2f}) · "
                    f"Your remaining monthly budget: **{format_usd(bchk.get('remaining_usd', 0.0))}** / **{format_usd(bchk.get('user_monthly_budget_usd', 0.0))}**"
                )
            else:
                st.warning(f"🔒 **Admin Budget/RBAC Notice:** {bchk.get('reason')} — Translation will run 100% locally with zero cloud charges.")

    # ---- Section 3: Live Subsystem Health — What Is Running / What to Start or Stop ----
    with st.container(border=True):
        sc_hdr1, sc_hdr2 = st.columns([2.4, 1.4])
        with sc_hdr1:
            st.markdown("##### 🩺 3. Live System & Model Status (What Is Running / What to Start or Stop)")
        with sc_hdr2:
            if st.button("🔧 Auto-Configure Required Systems", use_container_width=True, key="pf_dialog_auto_cfg_btn"):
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
                    if st.button("🧹 Free RAM", key=f"pf_act_{sub['id']}", use_container_width=True):
                        r = execute_preflight_subsystem_action("unload_ram", actor=current_user, model_mgr=model_mgr)
                        st.session_state["_pf_dialog_notice"] = ("success" if r["ok"] else "warning", r["message"])
                        st.rerun()
                elif act == "start_ollama" and is_admin:
                    if st.button("▶️ Start Ollama", key=f"pf_act_{sub['id']}", use_container_width=True):
                        r = execute_preflight_subsystem_action("start_ollama", actor=current_user)
                        st.session_state["_pf_dialog_notice"] = ("success" if r["ok"] else "error", r["message"])
                        st.rerun()
                elif act == "stop_ollama" and is_admin:
                    if st.button("⏹️ Stop Ollama", key=f"pf_act_{sub['id']}", use_container_width=True):
                        r = execute_preflight_subsystem_action("stop_ollama", actor=current_user)
                        st.session_state["_pf_dialog_notice"] = ("success" if r["ok"] else "error", r["message"])
                        st.rerun()
                elif act != "none" and admin_only and not is_admin:
                    st.caption("🔒 Admin only")

    # ---- Blocking Issues (if any) ----
    blocking = list(plan.get("blocking_issues") or [])
    if blocking:
        st.error("⚠️ **Action Required Before Starting Pipeline:**\n" + "\n".join(f"- {b}" for b in blocking))

    # ---- Section 4: Explicit Acceptance & Move Ahead Gate ----
    st.divider()
    accept_plan = st.checkbox(
        "I have reviewed the pipeline steps, configured models/fallback, and live system status — proceed with conversion.",
        value=True if not blocking else False,
        key="pf_dialog_accept_chk",
    )

    f1, f2 = st.columns([2.2, 1.2])
    with f1:
        if st.button(
            "🚀 Accept Plan & Move Ahead with Pipeline",
            type="primary",
            use_container_width=True,
            disabled=(bool(blocking) or not accept_plan),
            key="pf_dialog_launch_btn",
        ):
            st.session_state["_preflight_approved_sig"] = upload_sig
            st.session_state["_preflight_selected_primary_model"] = chosen_primary
            st.session_state["_preflight_selected_fallback_model"] = chosen_fallback
            st.session_state["_preflight_modal_open"] = False
            st.session_state["_preflight_trigger_launch"] = True
            st.rerun()
    with f2:
        if st.button("✖️ Close / Adjust Settings", use_container_width=True, key="pf_dialog_cancel_btn"):
            st.session_state["_preflight_dismissed_sig"] = upload_sig
            st.session_state["_preflight_modal_open"] = False
            st.rerun()
