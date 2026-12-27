"""
nyayaflow/ui.py
---------------
Polished, Persona-Aware Streamlit Workspace for NyayaFlow AI — Indian Judiciary
Legal Case Handling, Local IPC/BNS Library, Hybrid Case-History RAG (SQLite + pgvector),
Explainable Judgment Predictor, Evidence Master & Continuous Court Escalation Loop.

Mounted cleanly as a single top-level tab in `web_app.py`.
100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

from nyayaflow.bridge import ingest_conversion_bundle
from nyayaflow.case_rag import CaseHistoryRAG
from nyayaflow.db import NyayaFlowDB
from nyayaflow.drafter import LEGAL_DRAFT_TEMPLATES, generate_court_draft
from nyayaflow.evidence_master import audit_matter_evidence, collect_firm_reminders
from nyayaflow.exporter import export_draft_to_court_docx, export_draft_to_court_pdf
from nyayaflow.intelligence import (
    analyze_hearing_order,
    answer_case_history_query,
    run_case_intelligence_analysis,
)
from nyayaflow.legal_library import (
    cross_map_criminal_section,
    get_library_stats,
    search_statutes,
)
from nyayaflow.models import (
    CASE_CATEGORIES,
    COURT_FORUMS_BY_TIER,
    COURT_TIER_LABELS,
    LIFECYCLE_STAGE_LABELS,
    LIFECYCLE_STAGE_ORDER,
    ApprovalStatus,
    CourtTier,
)
from nyayaflow.predictor import predict_case_outcome
from nyayaflow.rbac import (
    LEGAL_ROLE_LABELS,
    PERSONA_DEFAULT_FOCUS,
    LegalRole,
    get_allowed_ui_sections,
    get_role_matrix_rows,
    has_permission,
    normalize_legal_role,
)
from nyayaflow.seed_demo import seed_indian_demo_matters
from nyayaflow.state_machine import CaseStateMachine, build_visual_workflow_html
from nyayaflow.statutes import compute_limitation_audit


def get_tenant_nyayaflow_services(storage_root: Path, tenant_id: str) -> tuple[NyayaFlowDB, CaseHistoryRAG]:
    """Returns tenant-isolated `NyayaFlowDB` and `CaseHistoryRAG` instances."""
    base = Path(storage_root) / "tenants" / tenant_id / "nyayaflow"
    db = NyayaFlowDB(base / "nyayaflow.db")
    rag = CaseHistoryRAG(base / "nyayaflow_rag.db")
    return db, rag


def render_send_to_nyayaflow_widget(
    *,
    multi_bundle: Dict[str, Any],
    storage_root: Path,
    tenant_id: str,
    user_id: str,
    active_lang: str,
) -> None:
    """1-Click Document Conversion -> NyayaFlow AI Handoff bar rendered in Step 3/4."""
    from services.nyayaflow_fleet_controller import (
        is_remote_nyayaflow_bridge_active,
        list_remote_nyayaflow_matters,
        push_bundle_to_remote_nyayaflow,
    )

    with st.container(border=True):
        st.markdown("##### ⚖️ Send Converted Document Directly to NyayaFlow AI Case")
        remote_mode = is_remote_nyayaflow_bridge_active()
        if remote_mode:
            rem_list = list_remote_nyayaflow_matters(
                tenant_id=tenant_id,
                storage_root=storage_root,
                timeout_seconds=4.0,
            )
            if rem_list.get("offline"):
                st.warning(rem_list.get("error") or "Dedicated NyayaFlow Server is currently powered off.")
                return
            matters = list(rem_list.get("matters") or [])
            db = None
            rag = None
        else:
            db, rag = get_tenant_nyayaflow_services(storage_root, tenant_id)
            matters = db.list_matters(tenant_id)

        c1, c2, c3 = st.columns([2.2, 1.5, 1.3])
        with c1:
            if matters:
                m_opts = [m["matter_id"] for m in matters]
                m_labels = {m["matter_id"]: f"{m['title']} ({(m.get('active_proceeding') or {}).get('court_forum', '')})" for m in matters}
                chosen_mid = st.selectbox(
                    "Target Legal Matter",
                    options=m_opts,
                    format_func=lambda x: m_labels[x],
                    key="nf_handoff_matter_sel",
                )
            else:
                chosen_mid = ""
                st.info("No NyayaFlow case yet — click Send to auto-create a new matter from this document!")
        with c2:
            doc_role = st.selectbox(
                "Document Role",
                options=["Evidence / Annexure", "Impugned Order / Zimni", "FIR / Charge Sheet", "Legal Notice", "Opposing Pleading"],
                key="nf_handoff_doc_role",
            )
        with c3:
            st.write("")
            if st.button("⚖️ Send to NyayaFlow AI", type="primary", key="nf_handoff_send_btn", width="stretch"):
                if remote_mode:
                    doc_nm = str(multi_bundle.get("original_filename") or "Converted Legal Document")
                    rem_res = push_bundle_to_remote_nyayaflow(
                        multi_bundle=multi_bundle,
                        tenant_id=tenant_id,
                        user_id=user_id,
                        target_lang=active_lang,
                        storage_root=storage_root,
                        matter_id=chosen_mid,
                        new_matter_title=f"Matter — {Path(doc_nm).stem}",
                        doc_role=doc_role,
                    )
                    if not rem_res.get("ok"):
                        st.warning(rem_res.get("error") or "Dedicated NyayaFlow Server is currently unreachable.")
                    else:
                        st.session_state["nf_active_matter_id"] = rem_res.get("matter_id", "")
                        url_note = f" Open Dedicated Legal Server: {rem_res['studio_url']}" if rem_res.get("studio_url") else ""
                        st.success(
                            f"✅ Sent `{rem_res.get('title')}` to Dedicated NyayaFlow Server! "
                            f"Indexed **{rem_res.get('rag_chunks_indexed', 0)}** RAG chunk(s).{url_note}"
                        )
                else:
                    assert db is not None and rag is not None
                    target_mid = chosen_mid
                    if not target_mid:
                        doc_nm = str(multi_bundle.get("original_filename") or "Converted Legal Document")
                        created = db.create_matter(
                            tenant_id=tenant_id,
                            title=f"Matter — {Path(doc_nm).stem}",
                            case_category="Civil / Commercial Recovery Suit",
                            client_name="Client (Update in Stage 0)",
                            opposite_party="Opposite Party (Update in Stage 0)",
                            owner_user_id=user_id,
                        )
                        target_mid = created["matter_id"]
                    res = ingest_conversion_bundle(
                        db,
                        rag,
                        tenant_id=tenant_id,
                        matter_id=target_mid,
                        bundle=multi_bundle,
                        target_lang=active_lang,
                        doc_role=doc_role,
                        actor_user_id=user_id,
                    )
                    st.session_state["nf_active_matter_id"] = target_mid
                    st.success(
                        f"✅ Sent `{res['title']}` to NyayaFlow AI! Indexed **{res['rag_chunks_indexed']}** RAG chunk(s) "
                        f"& extracted **{res['chronology_events_added']}** chronology event(s). Open the **⚖️ NyayaFlow AI** tab!"
                    )


def render_nyayaflow_workspace(
    *,
    current_user: Any,
    storage_root: Path,
    converted_bundle: Optional[Dict[str, Any]] = None,
    auth_db: Any = None,
) -> None:
    """Renders the complete, persona-aware NyayaFlow AI Indian Judiciary platform."""
    tenant_id = str(getattr(current_user, "tenant_id", "default"))
    user_id = str(getattr(current_user, "user_id", "user"))
    username = str(getattr(current_user, "username", "Advocate"))
    app_role = str(getattr(current_user, "role", "member"))

    # Enforce Admin ON/OFF module feature-flag guard (zero data loss when OFF)
    if auth_db is not None:
        from nyayaflow.module_guard import (
            ModuleDisabledError,
            render_module_disabled_fallback,
            require_nyayaflow_enabled,
        )
        try:
            require_nyayaflow_enabled(auth_db, tenant_id=tenant_id)
        except ModuleDisabledError:
            render_module_disabled_fallback(st)
            return

    db, rag = get_tenant_nyayaflow_services(storage_root, tenant_id)
    sm = CaseStateMachine(db)

    # Resolve user's Indian Legal Persona (with Partner/Admin preview switcher)
    stored_role = db.get_user_legal_role(tenant_id, user_id)
    base_legal_role = normalize_legal_role(stored_role, fallback_app_role=app_role)
    if stored_role is None:
        db.set_user_legal_role(tenant_id, user_id, base_legal_role, display_name=username)

    hdr1, hdr2, hdr3 = st.columns([2.6, 1.5, 1.3])
    with hdr1:
        st.markdown("### ⚖️ NyayaFlow AI — Indian Judiciary Case Master & Intelligence Platform")
        rag_st = rag.get_backend_status()
        lib_st = get_library_stats()
        st.caption(
            f"Continuous Input→Intelligence→Output→Escalation Loop · "
            f"Local Statutory Library: `{lib_st['total_sections']} sections` (BNS/IPC/BNSS/CrPC/BSA/IEA/CPC) · "
            f"RAG: {rag_st['badge']}"
        )
    with hdr2:
        if has_permission(base_legal_role, "manage_legal_roles") or app_role == "admin":
            active_role = st.selectbox(
                "Active Legal Persona View",
                options=[r.value for r in LegalRole],
                index=[r.value for r in LegalRole].index(base_legal_role),
                format_func=lambda r: LEGAL_ROLE_LABELS[r],
                key="nf_persona_preview_sel",
                help="Partners/Admins can preview tailored interfaces for any of the 7 Indian legal personas.",
            )
        else:
            active_role = base_legal_role
            st.info(f"**Persona:** {LEGAL_ROLE_LABELS[active_role]}")
    with hdr3:
        st.write("")
        if st.button("🌱 Load 2 Demo Indian Cases", key="nf_seed_demo_btn", width="stretch"):
            seeded = seed_indian_demo_matters(db, rag, tenant_id=tenant_id, actor_user_id=user_id)
            if seeded:
                st.session_state["nf_active_matter_id"] = seeded[0]
                st.success(f"Loaded {len(seeded)} realistic Indian demo matter(s)!")
                st.rerun()
            else:
                st.info("Both Indian demo matters are already loaded in your workspace.")

    st.caption(f"🎯 **Persona Focus ({LEGAL_ROLE_LABELS[active_role]}):** {PERSONA_DEFAULT_FOCUS.get(active_role, '')}")

    # Zero-Overwhelm Guided Navigation Mode (Case Library -> Guided 7-Stage Case -> Daily-Driver -> Full Suite)
    nav_modes = ["case_library", "guided_case", "daily_driver", "full_suite"]
    cur_nav = st.session_state.get("nf_workspace_mode", "case_library")
    if cur_nav not in nav_modes:
        cur_nav = "case_library"
    chosen_nav = st.radio(
        "NyayaFlow Mode",
        options=nav_modes,
        index=nav_modes.index(cur_nav),
        horizontal=True,
        format_func=lambda m: {
            "case_library": "📚 Case Library (Audit & Quick-Fix)",
            "guided_case": "🧭 Guided 7-Stage Case",
            "daily_driver": "🏛️ Solo Advocate Daily-Driver",
            "full_suite": "⚙️ Full Legal Suite & RAG",
        }[m],
        label_visibility="collapsed",
        key="nf_workspace_mode_radio",
    )
    st.session_state["nf_workspace_mode"] = chosen_nav
    # The other views list every matter; only the full suite narrows them to the client's own.
    if active_role == LegalRole.CLIENT.value:
        chosen_nav = "full_suite"

    if chosen_nav == "case_library":
        from nyayaflow.guided_ui import render_interactive_case_library

        def _open_from_lib(mid: str, stage_idx: int) -> None:
            st.session_state["nf_active_matter_id"] = mid
            st.session_state["nf_guided_stage_idx"] = int(stage_idx)
            st.session_state["nf_workspace_mode"] = "guided_case"

        render_interactive_case_library(
            st,
            db=db,
            rag=rag,
            auth_db=auth_db,
            tenant_id=tenant_id,
            user_id=user_id,
            active_role=active_role,
            converted_bundle=converted_bundle,
            on_open_case=_open_from_lib,
        )
        return

    if chosen_nav == "guided_case":
        from nyayaflow.guided_ui import render_guided_case_workspace

        all_m = db.list_matters(tenant_id)
        active_mid = st.session_state.get("nf_active_matter_id") or (all_m[0]["matter_id"] if all_m else "")
        if not active_mid:
            st.info("No matters yet — switch to **📚 Case Library** or click **🌱 Load 2 Demo Indian Cases** above.")
            return

        def _back_to_lib() -> None:
            st.session_state["nf_workspace_mode"] = "case_library"

        render_guided_case_workspace(
            st,
            db=db,
            rag=rag,
            auth_db=auth_db,
            tenant_id=tenant_id,
            user_id=user_id,
            active_role=active_role,
            matter_id=active_mid,
            converted_bundle=converted_bundle,
            on_back_to_library=_back_to_lib,
        )
        return

    if chosen_nav == "daily_driver":
        from nyayaflow.advocate_ui import render_solo_advocate_daily_driver
        render_solo_advocate_daily_driver(
            current_user=current_user,
            storage_root=Path(storage_root),
            active_role_override=active_role,
        )
        return

    # Load matters scoped to persona (Full Legal Suite)
    matters = (
        db.list_matters(tenant_id, client_user_id=user_id)
        if active_role == LegalRole.CLIENT.value
        else db.list_matters(tenant_id)
    )

    # Active Matter Selector Bar
    active_matter: Optional[Dict[str, Any]] = None
    if matters:
        m_ids = [m["matter_id"] for m in matters]
        default_mid = st.session_state.get("nf_active_matter_id")
        def_idx = m_ids.index(default_mid) if default_mid in m_ids else 0
        sel_mid = st.selectbox(
            "📁 Active Case Matter (Multi-Case Switcher)",
            options=m_ids,
            index=def_idx,
            format_func=lambda mid: next(
                f"{m['title']} — {(m.get('active_proceeding') or {}).get('court_forum', '')} [{(m.get('active_proceeding') or {}).get('case_number') or 'Unnumbered'}]"
                for m in matters if m["matter_id"] == mid
            ),
            key="nf_global_matter_selector",
        )
        st.session_state["nf_active_matter_id"] = sel_mid
        active_matter = db.get_matter(tenant_id, sel_mid)

    # Render Live Visual Workflow Map right at the top when a matter is active
    ev_docs = db.list_evidence_documents(tenant_id, active_matter["matter_id"]) if active_matter else []
    ev_audit = audit_matter_evidence(active_matter, ev_docs) if active_matter else None
    if active_matter and active_matter.get("active_proceeding"):
        ap = active_matter["active_proceeding"]
        st.markdown(
            build_visual_workflow_html(
                current_stage=ap["current_stage"],
                court_tier=ap["court_tier"],
                court_forum=ap["court_forum"],
                proceedings_count=len(active_matter.get("proceedings") or []),
                missing_evidence_count=int((ev_audit or {}).get("missing_count", 0)),
                next_hearing_date=str(ap.get("next_hearing_date") or ""),
            ),
            unsafe_allow_html=True,
        )

    allowed_secs = list(get_allowed_ui_sections(active_role))
    if "solo_advocate" not in allowed_secs and active_role != LegalRole.CLIENT.value:
        allowed_secs.insert(1, "solo_advocate")
    sec_labels = {
        "command_center": "🏛️ Command Center & Reminders",
        "solo_advocate": "⚖️ Solo Advocate Daily-Driver",
        "legal_library": "📚 Local IPC/BNS Library",
        "counsel_stage0": "👤 Stage 0: Counsel & Intake",
        "fact_vault": "📂 Stage 1: Fact Vault & Evidence",
        "intelligence_predictor": "🔮 Stage 2-3: AI Strategy & Predictor",
        "drafting_studio": "✍️ Stage 4: Drafting Studio",
        "hearing_loop": "🔁 Stage 5: Hearing Loop & Escalation",
        "case_rag": "💬 Case-History RAG",
        "team_rbac": "👥 Legal Team & RBAC",
    }
    sub_tabs = st.tabs([sec_labels[s] for s in allowed_secs])
    tab_map = dict(zip(allowed_secs, sub_tabs))

    # ==================== 1. COMMAND CENTER & MULTI-CASE REMINDERS ====================
    if "solo_advocate" in tab_map:
        with tab_map["solo_advocate"]:
            try:
                from nyayaflow.advocate_ui import render_solo_advocate_daily_driver
                render_solo_advocate_daily_driver(
                    current_user=current_user,
                    storage_root=Path(storage_root),
                    active_role_override=active_role,
                )
            except Exception as _adv_exc:
                from services.thread_manager import sanitize_error_message
                st.error(f"Solo Advocate module error: {sanitize_error_message(_adv_exc)}")

    if "command_center" in tab_map:
        with tab_map["command_center"]:
            reminders = collect_firm_reminders(db, tenant_id, matters=matters)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Active Matters", len(matters))
            m2.metric("High-Priority Alerts", sum(1 for r in reminders if r["severity"] == "HIGH"))
            m3.metric("RAG Indexed Chunks", rag.get_chunk_count(tenant_id))
            m4.metric("Statutory Library", f"{get_library_stats()['total_sections']} Secs")

            if reminders and active_role != LegalRole.CLIENT.value:
                st.markdown("##### 🚨 Multi-Case Master Reminder Center (Evidence, NDOH, Limitation & Approvals)")
                st.dataframe(
                    [
                        {
                            "Alert": r["badge"],
                            "Matter": r["matter_title"],
                            "Category": r["category"],
                            "Action Required": r["message"],
                        }
                        for r in reminders
                    ],
                    width="stretch",
                    hide_index=True,
                )

            if matters:
                st.markdown("##### 📋 Multi-Case Portfolio & Court Hierarchy")
                st.dataframe(
                    [
                        {
                            "Matter Title": m["title"],
                            "Category": m["case_category"],
                            "Court Tier": COURT_TIER_LABELS.get((m.get("active_proceeding") or {}).get("court_tier", ""), ""),
                            "Active Forum": (m.get("active_proceeding") or {}).get("court_forum", ""),
                            "Case No.": (m.get("active_proceeding") or {}).get("case_number", "—"),
                            "Stage": LIFECYCLE_STAGE_LABELS.get((m.get("active_proceeding") or {}).get("current_stage", ""), ""),
                            "NDOH": (m.get("active_proceeding") or {}).get("next_hearing_date") or "—",
                        }
                        for m in matters
                    ],
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info("No legal matters yet. Click **🌱 Load 2 Demo Indian Cases** above or create a new matter in **Stage 0**.")

    # ==================== 2. LOCAL INDIAN LEGAL LIBRARY (IPC <-> BNS) ====================
    if "legal_library" in tab_map:
        with tab_map["legal_library"]:
            st.markdown("##### 📚 100% Local Offline Indian Statutory Library (BNS↔IPC · BNSS↔CrPC · BSA↔IEA · CPC · Constitution)")
            lc1, lc2, lc3 = st.columns([2.2, 1.2, 1.2])
            with lc1:
                lib_q = st.text_input("Search by Section (e.g. `420`, `318`, `482`, `528`, `65B`, `12A`) or Keyword", key="nf_lib_search_q")
            with lc2:
                lib_code = st.selectbox(
                    "Filter Code",
                    options=["ALL", "BNS", "IPC", "BNSS", "CrPC", "BSA", "IEA", "CPC", "Constitution", "Commercial Courts Act", "Limitation Act", "NI Act", "Arbitration Act"],
                    key="nf_lib_code_filter",
                )
            with lc3:
                fir_ref = st.date_input("FIR / Incident Date (for BNS vs IPC)", value=date(2024, 9, 1), key="nf_lib_fir_date")

            if lib_q.strip():
                cm = cross_map_criminal_section(lib_q.strip(), incident_or_fir_date=fir_ref)
                if cm["found"]:
                    st.success(
                        f"**Governing Regime:** `{cm['governing_regime']}` · "
                        f"**Primary:** `{cm['primary_citation']}`"
                        + (f" · **Cross-Mapped Equivalent:** `{cm['cross_citation']}`" if cm["cross_citation"] else "")
                    )
                    if cm.get("also"):
                        st.warning(
                            "This number also appears in: " + "; ".join(cm["also"][:8])
                            + ". Check which Act you mean."
                        )

            lib_hits = search_statutes(lib_q, code_filter=lib_code, limit=40)
            st.dataframe(
                [
                    {
                        "Code": s["code"],
                        "Section": s["section"],
                        "Legacy Equivalent": f"{s['legacy_code']} {s['legacy_section']}".strip() or "—",
                        "Title": s["title"],
                        "Cognizable / Bailable": f"{s['cognizable']} / {s['bailable']}",
                        "Punishment / Scope": s["punishment"] or s["summary"][:90],
                    }
                    for s in lib_hits
                ],
                width="stretch",
                hide_index=True,
            )

            if active_matter and lib_hits and has_permission(active_role, "edit_intake_and_evidence"):
                top_cite = f"{lib_hits[0]['code']} {lib_hits[0]['section']}"
                if st.button(f"➕ Attach `{top_cite}` to Active Matter", key="nf_attach_statute_btn"):
                    cur_s = list(active_matter.get("applicable_statutes") or [])
                    cur_s.append(top_cite)
                    db.update_matter_statutes(tenant_id, active_matter["matter_id"], cur_s)
                    st.success(f"Attached `{top_cite}` to `{active_matter['title']}`.")
                    st.rerun()

    # ==================== 3. STAGE 0: COUNSEL APPOINTMENT & CONFLICT CHECK ====================
    if "counsel_stage0" in tab_map:
        with tab_map["counsel_stage0"]:
            st.markdown("##### 👤 Stage 0 — Client Onboarding, Conflict-of-Interest Check & New Matter Intake")
            with st.form("nf_new_matter_form"):
                fc1, fc2 = st.columns(2)
                with fc1:
                    m_title = st.text_input("Case Title", placeholder="e.g., ABC Exports Pvt. Ltd. vs. XYZ Logistics Ltd.")
                    m_client = st.text_input("Client / Petitioner Name")
                    m_cat = st.selectbox("Case Category", options=list(CASE_CATEGORIES))
                    m_state = st.text_input("State", value="Delhi")
                    m_val = st.number_input("Suit Valuation (₹ INR)", min_value=0.0, step=100000.0, value=0.0)
                with fc2:
                    m_opp = st.text_input("Opposite Party / Respondent Name")
                    m_tier = st.selectbox("Initial Court Tier", options=[t.value for t in CourtTier], format_func=lambda t: COURT_TIER_LABELS[t])
                    m_forum = st.selectbox("Court / Tribunal Forum", options=list(COURT_FORUMS_BY_TIER[m_tier]))
                    m_city = st.text_input("City / District", value="New Delhi")
                    m_coa = st.text_input("Cause of Action / FIR Date (YYYY-MM-DD)", value=date.today().isoformat())
                m_facts = st.text_area("Brief Client Facts & Dispute Summary", height=90)
                m_adv = st.text_input("Lead Advocate / AoR Name", value=f"Adv. {username}")
                m_submit = st.form_submit_button("🔍 Run Conflict Check & Create Matter", type="primary")

            if m_submit:
                if not m_title.strip() or not m_client.strip() or not m_opp.strip():
                    st.error("Case Title, Client Name, and Opposite Party are required.")
                else:
                    conf = db.check_conflict_of_interest(tenant_id, m_client, m_opp)
                    if conf["has_conflict"] and not has_permission(active_role, "override_conflict"):
                        st.error(f"🛑 Conflict-of-Interest Blocked Creation: {conf['conflicts'][0]['reason']}")
                    else:
                        if conf["has_conflict"]:
                            st.warning(f"⚠️ Conflict Override by {LEGAL_ROLE_LABELS[active_role]}: {conf['conflicts'][0]['reason']}")
                        created = db.create_matter(
                            tenant_id=tenant_id,
                            title=m_title,
                            case_category=m_cat,
                            client_name=m_client,
                            opposite_party=m_opp,
                            state=m_state,
                            city_district=m_city,
                            suit_value_inr=m_val,
                            cause_of_action_date=m_coa,
                            fir_date=m_coa if "Criminal" in m_cat else "",
                            fact_summary=m_facts,
                            court_tier=m_tier,
                            court_forum=m_forum,
                            owner_user_id=user_id,
                        )
                        db.add_counsel(tenant_id, created["matter_id"], advocate_name=m_adv, legal_role=active_role)
                        st.session_state["nf_active_matter_id"] = created["matter_id"]
                        st.success(f"✅ Matter `{m_title}` created ({conf['status_label']}).")
                        st.rerun()

    # ==================== 4. STAGE 1: FACT VAULT, EVIDENCE MASTER & CHRONOLOGY ====================
    if "fact_vault" in tab_map:
        with tab_map["fact_vault"]:
            if not active_matter:
                st.info("Select or create a matter first.")
            else:
                mid = active_matter["matter_id"]
                st.markdown(f"##### 📂 Stage 1 — Fact Vault, Proactive Evidence Master & Chronology (`{active_matter['title']}`)")

                # Show Proactive Evidence Master Checklist
                if ev_audit:
                    st.progress(
                        float(ev_audit["completeness_pct"]) / 100.0,
                        text=f"Evidence Readiness: {ev_audit['submitted_count']}/{ev_audit['total_required']} required items ({ev_audit['completeness_pct']}%)",
                    )
                    st.dataframe(
                        [
                            {
                                "Status": it["badge"],
                                "Required Evidence Item": it["label"],
                                "Linked Fact Vault Document": it["linked_doc_title"] or "Not yet uploaded",
                            }
                            for it in ev_audit["items"]
                        ],
                        width="stretch",
                        hide_index=True,
                    )

                # Quick 1-click ingest if a converted bundle is already in session
                if converted_bundle and has_permission(active_role, "upload_client_documents"):
                    if st.button("📥 Pull Active Converted Document from Translate & Convert into Fact Vault", type="primary", key="nf_pull_conv_btn"):
                        res_in = ingest_conversion_bundle(
                            db, rag, tenant_id=tenant_id, matter_id=mid, bundle=converted_bundle, actor_user_id=user_id
                        )
                        st.success(f"Ingested `{res_in['title']}` ({res_in['rag_chunks_indexed']} RAG chunks, {res_in['chronology_events_added']} dates).")
                        st.rerun()

                # Manual evidence text / pleading upload
                if has_permission(active_role, "upload_client_documents"):
                    with st.expander("➕ Add Evidence / Document / Witness Note to Fact Vault", expanded=False):
                        ev_t = st.text_input("Document Title", key="nf_add_ev_title")
                        ev_role = st.selectbox("Role", ["Evidence / Annexure", "FIR / Charge Sheet", "Contract / Invoice", "Legal Notice", "Sec. 63 BSA Certificate"], key="nf_add_ev_role")
                        ev_txt = st.text_area("Extracted / Translated Text", height=110, key="nf_add_ev_txt")
                        if st.button("💾 Save to Fact Vault & Index in RAG", key="nf_save_ev_btn"):
                            if ev_t.strip() and ev_txt.strip():
                                did = db.add_evidence_document(
                                    tenant_id, mid, title=ev_t.strip(), doc_role=ev_role,
                                    extracted_text=ev_txt.strip(), pages=[{"page_number": 1, "translated_text": ev_txt.strip()}],
                                )
                                rag.index_document_pages(
                                    tenant_id=tenant_id, matter_id=mid, doc_id=did,
                                    doc_title=ev_t.strip(), pages=[{"page_number": 1, "translated_text": ev_txt.strip()}],
                                )
                                st.success(f"Saved & indexed `{ev_t.strip()}`.")
                                st.rerun()

                # List of Dates & Events (Synopsis)
                chron = db.list_chronology_events(tenant_id, mid)
                st.markdown("##### 📅 Automated List of Dates & Events (Synopsis)")
                if chron:
                    st.dataframe(
                        [{"Date": e["event_date"] or "—", "Event": e["title"], "Page": f"p.{e['source_page']}", "Type": e["event_type"]} for e in chron],
                        width="stretch",
                        hide_index=True,
                    )
                else:
                    st.caption("Chronology events are auto-extracted when documents arrive from Translate & Convert.")

    # ==================== 5. STAGE 2 & 3: AI INTELLIGENCE & JUDGMENT PREDICTOR ====================
    if "intelligence_predictor" in tab_map:
        with tab_map["intelligence_predictor"]:
            if not active_matter:
                st.info("Select or create a matter first.")
            else:
                mid = active_matter["matter_id"]
                chron = db.list_chronology_events(tenant_id, mid)
                drafts = db.list_drafts(tenant_id, mid)
                hearings = db.list_hearings(tenant_id, mid)
                intel = run_case_intelligence_analysis(active_matter, evidence_audit=ev_audit)
                pred = predict_case_outcome(
                    matter=active_matter,
                    evidence_audit=ev_audit or {"completeness_pct": 0.0, "missing_critical": []},
                    chronology_events=chron,
                    drafts=drafts,
                    hearings=hearings,
                    limitation_audit=intel["limitation"],
                )

                st.markdown(f"##### 🔮 Explainable Judgment & Relief Outcome Predictor — {pred['strength_band']}")
                st.warning(f"⚖️ {pred['disclaimer']}")
                p1, p2, p3 = st.columns([1.2, 2.0, 2.0])
                p1.metric("Predicted Relief Probability", f"{pred['overall_probability_pct']}%", pred["strength_band"])
                with p2:
                    st.markdown("**5-Pillar Strength Breakdown:**")
                    for pil in pred["pillars"]:
                        st.progress(min(1.0, pil["pct"] / 100.0), text=f"{pil['name']}: {pil['score']}/{pil['max']} ({pil['pct']}%)")
                with p3:
                    st.markdown("**Actionable Levers to Increase Win Probability:**")
                    if pred["actionable_levers"]:
                        for lv in pred["actionable_levers"]:
                            st.markdown(f"- **`{lv['gain_pct']}`** ({lv['pillar']}): {lv['action']}")
                    else:
                        st.success("All core litigation pillars are fortified!")

                sc1, sc2, sc3 = st.columns(3)
                sc1.info(f"**Best-Case:** {pred['scenarios']['best_case']}")
                sc2.success(f"**Most-Likely:** {pred['scenarios']['most_likely']}")
                sc3.error(f"**Adverse Risk:** {pred['scenarios']['adverse_risk']}")

                st.divider()
                st.markdown("##### 🧠 Stage 2 & 3 — Jurisdiction, Limitation & Citation Verification")
                jur = intel["jurisdiction"]
                st.markdown(
                    f"- **Recommended Forum:** `{jur['recommended_forum']}`\n"
                    f"- **Territorial:** {jur['territorial_jurisdiction']}\n"
                    f"- **Pecuniary:** {jur['pecuniary_jurisdiction']}\n"
                    f"- **Criminal Regime:** `{jur['criminal_regime']}`\n"
                    f"- **Limitation Audit:** {intel['limitation']['status_label']}"
                )
                if jur["mandatory_pre_litigation_steps"]:
                    for step in jur["mandatory_pre_litigation_steps"]:
                        st.warning(f"Mandatory Pre-Litigation Gate: {step}")

                st.markdown("**Precedent & Citation Verification Checklist (Never Use Unverified Citations in Court):**")
                st.dataframe(
                    [
                        {
                            "Case Principle": p["case_name"],
                            "Legal Principle": p["principle"],
                            "Verification Badge": p["verification_status"],
                        }
                        for p in intel["precedents"]
                    ],
                    width="stretch",
                    hide_index=True,
                )

    # ==================== 6. STAGE 4: SPLIT-SCREEN LEGAL DRAFTING STUDIO ====================
    if "drafting_studio" in tab_map:
        with tab_map["drafting_studio"]:
            if not active_matter:
                st.info("Select or create a matter first.")
            else:
                mid = active_matter["matter_id"]
                st.markdown("##### ✍️ Stage 4 — Court-Ready Legal Drafting Studio (Indian Court Standards + Advocate Approval Gate)")
                dc1, dc2 = st.columns([2.2, 1.3])
                with dc1:
                    tmpl = st.selectbox("Select Indian Court Template (14 Templates)", options=list(LEGAL_DRAFT_TEMPLATES), key="nf_draft_tmpl_sel")
                with dc2:
                    st.write("")
                    if st.button("⚡ Generate Grounded Draft", type="primary", key="nf_gen_draft_btn", disabled=not has_permission(active_role, "draft_pleadings"), width="stretch"):
                        intel_d = run_case_intelligence_analysis(active_matter, evidence_audit=ev_audit)
                        rag_ctx = rag.search_case_history(tenant_id=tenant_id, matter_id=mid, query=f"{tmpl} {active_matter['fact_summary'][:200]}", top_k=4)["hits"]
                        gen = generate_court_draft(
                            template_name=tmpl,
                            matter=active_matter,
                            chronology_events=db.list_chronology_events(tenant_id, mid),
                            evidence_docs=ev_docs,
                            intelligence=intel_d,
                            rag_context_hits=rag_ctx,
                            counsel_name=f"Adv. {username}",
                        )
                        db.save_draft(
                            tenant_id, mid, template_name=gen["template_name"], title=gen["title"],
                            content_markdown=gen["content_markdown"], citations=gen["citations"],
                            proceeding_id=(active_matter.get("active_proceeding") or {}).get("proceeding_id", ""),
                            created_by=user_id,
                        )
                        st.success(f"Generated `{gen['title']}` (Status: Draft — Needs Advocate Verification).")
                        st.rerun()

                drafts = db.list_drafts(tenant_id, mid)
                if drafts:
                    sel_did = st.selectbox(
                        "Active Draft Version",
                        options=[d["draft_id"] for d in drafts],
                        format_func=lambda x: next(
                            f"v{d['version']} · {d['template_name']} [{d['approval_status']}]"
                            for d in drafts if d["draft_id"] == x
                        ),
                        key="nf_active_draft_sel",
                    )
                    cur_draft = next(d for d in drafts if d["draft_id"] == sel_did)
                    is_approved = cur_draft["approval_status"] == ApprovalStatus.APPROVED_BY_COUNSEL.value
                    if is_approved:
                        st.success(f"✅ Approved by Counsel: `{cur_draft['approved_by']}` at `{cur_draft['approved_at'][:19]} UTC`")
                    else:
                        st.warning("⚠️ `DRAFT_NEEDS_ADVOCATE_VERIFICATION` — Senior Advocate / AoR approval required before final court filing.")

                    ed_c1, ed_c2 = st.columns(2)
                    with ed_c1:
                        edited_md = st.text_area("Edit Pleading / Petition Markdown", value=cur_draft["content_markdown"], height=340, key=f"nf_ed_{sel_did}")
                    with ed_c2:
                        st.markdown("**Live Court Preview:**")
                        st.markdown(edited_md)

                    ab1, ab2, ab3, ab4 = st.columns(4)
                    with ab1:
                        if st.button("💾 Save Revision", key=f"nf_save_drf_{sel_did}", disabled=not has_permission(active_role, "draft_pleadings"), width="stretch"):
                            db.update_draft_content(tenant_id, sel_did, edited_md)
                            st.success("Saved draft revision.")
                            st.rerun()
                    with ab2:
                        if st.button(
                            "✅ Approve Draft (Counsel Gate)",
                            type="primary",
                            key=f"nf_app_drf_{sel_did}",
                            disabled=(is_approved or not has_permission(active_role, "approve_drafts")),
                            width="stretch",
                        ):
                            db.approve_draft(tenant_id, sel_did, approved_by=f"{username} ({LEGAL_ROLE_LABELS[active_role]})")
                            db.log_audit(tenant_id, "approve_draft", matter_id=mid, actor_user_id=user_id, actor_role=active_role, details=sel_did)
                            st.success("Draft approved for court filing!")
                            st.rerun()
                    with ab3:
                        pdf_bytes = export_draft_to_court_pdf({**cur_draft, "content_markdown": edited_md})
                        st.download_button(
                            "📄 Export Court PDF",
                            data=pdf_bytes,
                            file_name=f"{sel_did}_court_ready.pdf",
                            mime="application/pdf",
                            width="stretch",
                        )
                    with ab4:
                        docx_bytes = export_draft_to_court_docx({**cur_draft, "content_markdown": edited_md})
                        st.download_button(
                            "📝 Export Court DOCX",
                            data=docx_bytes,
                            file_name=f"{sel_did}_court_ready.docx",
                            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                            width="stretch",
                        )

    # ==================== 7. STAGE 5: HEARING LOOP & 1-CLICK HIGHER-COURT ESCALATION ====================
    if "hearing_loop" in tab_map:
        with tab_map["hearing_loop"]:
            if not active_matter or not active_matter.get("active_proceeding"):
                st.info("Select or create a matter first.")
            else:
                mid = active_matter["matter_id"]
                ap = active_matter["active_proceeding"]
                pid = ap["proceeding_id"]
                st.markdown(f"##### 🔁 Stage 5 — Hearing Input-Output Loop & Appellate Escalation (`{ap['court_forum']}`)")

                with st.form("nf_hearing_loop_form"):
                    hc1, hc2 = st.columns(2)
                    with hc1:
                        h_date = st.text_input("Hearing Date (YYYY-MM-DD)", value=date.today().isoformat())
                        new_stage = st.selectbox(
                            "Advance Lifecycle Stage",
                            options=list(LIFECYCLE_STAGE_ORDER[:12]),
                            index=min(11, LIFECYCLE_STAGE_ORDER.index(ap["current_stage"]) if ap["current_stage"] in LIFECYCLE_STAGE_ORDER else 0),
                            format_func=lambda s: LIFECYCLE_STAGE_LABELS[s],
                        )
                    with hc2:
                        h_notes = st.text_input("Advocate Quick Notes", placeholder="e.g., Opposite counsel sought 2 weeks for Written Statement")
                    h_order = st.text_area("Paste Daily / Interim Order (Zimni Order) or Opposing Filing Text", height=110)
                    h_sub = st.form_submit_button("🔄 Run Hearing Intelligence Loop", type="primary")

                if h_sub and has_permission(active_role, "upload_daily_orders"):
                    delta = analyze_hearing_order(matter=active_matter, proceeding=ap, order_text=h_order, advocate_notes=h_notes)
                    hid = db.add_hearing(
                        tenant_id, mid, pid,
                        hearing_date=h_date,
                        order_summary=delta["order_summary"],
                        order_full_text=h_order,
                        advocate_notes=h_notes,
                        next_hearing_date=delta["next_hearing_date"],
                        compliance_deadlines=delta["compliance_deadlines"],
                        recommended_next_action=delta["recommended_next_action"],
                    )
                    if h_order.strip():
                        rag.index_document_pages(
                            tenant_id=tenant_id, matter_id=mid, doc_id=hid,
                            doc_title=f"Court Order ({h_date})",
                            pages=[{"page_number": 1, "translated_text": h_order.strip()}],
                            source_type="court_order",
                        )
                    if has_permission(active_role, "update_court_lifecycle"):
                        sm.transition_stage(
                            tenant_id=tenant_id, matter_id=mid, proceeding_id=pid,
                            target_stage=new_stage, actor_user_id=user_id, actor_role=active_role,
                            note=delta["order_summary"], next_hearing_date=delta["next_hearing_date"] or None,
                        )
                    st.success(f"✅ Loop updated! Recommended Next Action: **{delta['recommended_next_action']}**")
                    st.rerun()

                # 1-Click Higher-Court Escalation
                if ap["court_tier"] != CourtTier.TIER_3_SUPREME_COURT.value and has_permission(active_role, "escalate_court_tier"):
                    with st.expander("⬆️ 1-Click Escalate to Higher Court (Lower Court → High Court → Supreme Court SLP)", expanded=False):
                        impugned = st.text_input("Impugned Judgment / Order Summary", key="nf_esc_impugned")
                        grounds = st.text_area("Key Grounds of Challenge (one per line)", value="Misappreciation of documentary evidence\nError apparent on face of record", key="nf_esc_grounds")
                        if st.button("⬆️ Escalate & Carry Over Lower-Court Record", type="primary", key="nf_esc_btn"):
                            esc_res = sm.escalate_to_higher_court(
                                tenant_id=tenant_id, matter_id=mid, source_proceeding_id=pid,
                                actor_user_id=user_id, actor_role=active_role,
                                impugned_order_summary=impugned or "Adverse order challenged in appellate jurisdiction",
                                grounds_of_challenge=[g.strip() for g in grounds.splitlines() if g.strip()],
                            )
                            st.success(f"✅ Escalated to **{esc_res['target_forum']}** (`{esc_res['new_proceeding_id']}`) with full lower-court record preserved!")
                            st.rerun()

                loops = db.list_loop_iterations(tenant_id, mid)
                if loops:
                    st.markdown("##### 📜 Continuous Input-Output Loop History")
                    st.dataframe(
                        [{"Iter": f"#{l['iteration_num']}", "Input": l["input_summary"], "Intelligence": l["intelligence_summary"], "Output": l["output_summary"]} for l in loops],
                        width="stretch",
                        hide_index=True,
                    )

    # ==================== 8. HYBRID CASE-HISTORY RAG ASSISTANT ====================
    if "case_rag" in tab_map:
        with tab_map["case_rag"]:
            st.markdown("##### 💬 Hybrid Case-History RAG Assistant (SQLite WAL + FTS5 + Vector / PostgreSQL pgvector)")
            rag_info = rag.get_backend_status()
            st.caption(f"Active Engine: {rag_info['badge']} · Embedding Dim: `{rag_info['embedding_dim']}`")
            scope_opts = ["Active Matter Only"] + (["All Firm Matters (Cross-Case)"] if has_permission(active_role, "query_firm_wide_rag") else [])
            rc1, rc2 = st.columns([2.4, 1.4])
            with rc1:
                rag_q = st.text_input("Ask across converted documents, pleadings, orders & evidence", placeholder="e.g., What did the contract say about ₹85 Lakhs or Section 35 BNSS?", key="nf_rag_query_inp")
            with rc2:
                rag_scope = st.selectbox("Search Scope", options=scope_opts, key="nf_rag_scope_sel")
            if st.button("🔍 Search Case History (Hybrid RRF)", type="primary", key="nf_rag_search_btn") and rag_q.strip():
                q_mid = (active_matter["matter_id"] if (active_matter and rag_scope == "Active Matter Only") else None)
                ans = answer_case_history_query(rag, tenant_id=tenant_id, query=rag_q.strip(), matter_id=q_mid, top_k=5)
                st.markdown(ans["answer"])
                st.caption(
                    f"Trace: backend=`{ans['backend']}` · latency=`{ans['latency_ms']} ms` · "
                    f"lexical_hits=`{ans['lexical_hits']}` · vector_hits=`{ans['vector_hits']}`"
                )

    # ==================== 9. LEGAL TEAM & 7-PERSONA RBAC MANAGER ====================
    if "team_rbac" in tab_map:
        with tab_map["team_rbac"]:
            st.markdown("##### 👥 Indian Legal Team Personas & RBAC Matrix")
            st.dataframe(get_role_matrix_rows(), width="stretch", hide_index=True)
            with st.form("nf_assign_role_form"):
                rc_a, rc_b, rc_c = st.columns(3)
                with rc_a:
                    u_id_in = st.text_input("User ID / Email")
                with rc_b:
                    u_nm_in = st.text_input("Advocate / Staff Name")
                with rc_c:
                    u_role_in = st.selectbox("Legal Persona", options=[r.value for r in LegalRole], format_func=lambda r: LEGAL_ROLE_LABELS[r])
                if st.form_submit_button("💾 Assign Legal Persona"):
                    if u_id_in.strip():
                        db.set_user_legal_role(tenant_id, u_id_in.strip(), u_role_in, display_name=u_nm_in.strip())
                        st.success(f"Assigned `{LEGAL_ROLE_LABELS[u_role_in]}` to `{u_id_in.strip()}`.")
                        st.rerun()
            assigned_roles = db.list_user_legal_roles(tenant_id)
            if assigned_roles:
                st.dataframe(assigned_roles, width="stretch", hide_index=True)
