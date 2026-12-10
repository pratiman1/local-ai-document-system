"""
nyayaflow/guided_ui.py
----------------------
Zero-Overwhelm Guided UI for Local Court & High Court Counsel:
  1. Interactive Case Library (Visual Case Cards / Chamber Ledger Table, Search & Filter
     Chips, Case Completeness Meter, Audit & Quick-Fix Drawer, Inline Record Updater,
     Direct Gap Upload & Translator Ingestion)
  2. Guided 7-Stage Case Workspace (Persistent Advocate Command Bar, "Next Best Action"
     Banner with 1 primary CTA, Interactive 7-Stage Progress Rail with status dots,
     explicit [Manual Upload Required] / [Import from Translator] / [AI Draft] badges,
     and Progressive Disclosure drawers)

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from nyayaflow.case_library import build_case_library_entries, upload_manual_slot_document
from nyayaflow.case_rag import CaseHistoryRAG
from nyayaflow.db import NyayaFlowDB
from nyayaflow.ingestion_contract import (
    build_contract_from_bundle,
    ingest_translator_contract,
    suggest_target_stage_and_slot,
)
from nyayaflow.stage_blueprint import STAGE_BLUEPRINTS, compute_case_completeness
from services.thread_manager import sanitize_error_message


def render_interactive_case_library(
    st: Any,
    *,
    db: NyayaFlowDB,
    rag: Optional[CaseHistoryRAG],
    auth_db: Any,
    tenant_id: str,
    user_id: str,
    active_role: str,
    converted_bundle: Optional[Dict[str, Any]] = None,
    on_open_case: Optional[Callable[[str, int], None]] = None,
) -> None:
    """Renders the flagship Interactive Case Library (Browse -> Audit -> Update -> Ingest)."""
    st.markdown("### 📚 Interactive Case Library")
    st.caption("Pick any matter to inspect missing documents, update case details inline, or open the Guided 7-Stage Workspace.")

    top1, top2, top3 = st.columns([2.2, 1.3, 1.0])
    with top1:
        search_q = st.text_input(
            "Search Case Library",
            placeholder="Search by Party Name, CNR, Case No., Court, or Section/Act...",
            label_visibility="collapsed",
            key="nf_lib_search",
        )
    with top2:
        view_mode = st.radio(
            "View",
            options=["cards", "table"],
            horizontal=True,
            format_func=lambda m: "🃏 Visual Cards" if m == "cards" else "📋 Chamber Ledger",
            label_visibility="collapsed",
            key="nf_lib_view_mode",
        )
    with top3:
        if st.button("➕ Quick New Case", type="primary", use_container_width=True, key="nf_lib_new_btn"):
            st.session_state["nf_lib_show_new_form"] = not st.session_state.get("nf_lib_show_new_form", False)

    if st.session_state.get("nf_lib_show_new_form"):
        with st.container(border=True):
            st.markdown("##### ➕ Create New Matter in Case Library")
            nc1, nc2, nc3 = st.columns(3)
            with nc1:
                n_title = st.text_input("Case Title", placeholder="Ramesh Sharma vs. State of NCT Delhi", key="nf_new_t")
                n_client = st.text_input("Client / Petitioner", key="nf_new_cl")
            with nc2:
                n_opp = st.text_input("Opposite Party / Respondent", key="nf_new_op")
                n_cno = st.text_input("Case Number (or Filing No.)", placeholder="CS(COMM) 142/2026", key="nf_new_cno")
            with nc3:
                n_court = st.text_input("Court / Forum", placeholder="District Court Tis Hazari / Delhi HC", key="nf_new_crt")
                n_cat = st.selectbox(
                    "Case Category",
                    options=[
                        "Civil / Commercial Recovery Suit",
                        "Criminal Complaint / FIR & Bail",
                        "Quashing Petition (Sec. 528 BNSS / 482 CrPC)",
                        "Writ Petition (Art. 226 / 32)",
                        "Cheque Dishonour (Sec. 138 NI Act)",
                        "Supreme Court SLP (Art. 136)",
                    ],
                    key="nf_new_cat",
                )
            if st.button("💾 Save & Open in Guided Workspace", type="primary", key="nf_new_save"):
                if not n_title.strip():
                    st.error("Case Title is required.")
                else:
                    created = db.create_matter(
                        tenant_id=tenant_id,
                        title=n_title.strip(),
                        client_name=n_client.strip() or "Client",
                        opposite_party=n_opp.strip() or "Respondent",
                        case_category=n_cat,
                        court_forum=n_court.strip() or "District Court",
                        case_number=n_cno.strip(),
                        owner_user_id=user_id,
                    )
                    st.session_state["nf_lib_show_new_form"] = False
                    if on_open_case:
                        on_open_case(created["matter_id"], 0)
                    st.rerun()

    filter_chip = st.radio(
        "Filter Cases",
        options=["all", "missing_docs", "action_today", "lower_court", "high_court", "supreme_court", "disposed"],
        horizontal=True,
        format_func=lambda f: {
            "all": "All Cases",
            "missing_docs": "🟠 Missing Documents",
            "action_today": "⚡ Action Needed Today",
            "lower_court": "🏛️ Lower Court",
            "high_court": "⚖️ High Court",
            "supreme_court": "🏛️ Supreme Court",
            "disposed": "✅ Disposed",
        }[f],
        label_visibility="collapsed",
        key="nf_lib_filter_chip",
    )

    entries = build_case_library_entries(
        db,
        tenant_id=tenant_id,
        search_query=search_q,
        filter_chip=filter_chip,
    )

    if not entries:
        st.info("No matters match this filter. Click **➕ Quick New Case** above or switch filter to **All Cases**.")
        return

    if view_mode == "table":
        st.dataframe(
            [
                {
                    "Case Title": e["title"],
                    "Case No / CNR": e["case_number"] or e["cnr_number"] or "—",
                    "Court": e["court_forum"],
                    "Current Stage": e["active_stage_label"],
                    "NDOH": e["next_hearing_date"] or "Date Awaited",
                    "Readiness": f"{e['completeness_pct']}% ({e['missing_mandatory_count']} missing)",
                }
                for e in entries
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        for e in entries:
            mid = e["matter_id"]
            with st.container(border=True):
                c1, c2, c3 = st.columns([2.6, 1.4, 1.3])
                with c1:
                    cnr_pill = f" · CNR `{e['cnr_number']}`" if e["cnr_number"] else ""
                    st.markdown(f"#### {e['title']}")
                    st.caption(
                        f"**{e['case_number'] or 'Unnumbered'}**{cnr_pill} · "
                        f"`{e['court_tier']}` ({e['court_forum'] or 'Forum TBD'}) · "
                        f"NDOH: **{e['next_hearing_date'] or 'Date Awaited'}**"
                    )
                    st.caption(f"Next Action: *{e['next_best_action']['instruction']}*")
                with c2:
                    st.progress(
                        e["completeness_pct"] / 100.0,
                        text=f"{e['completeness_pct']}% Ready · {e['missing_mandatory_count']} Missing Upload(s)",
                    )
                    st.caption(f"Stage: **{e['active_stage_label']}** · Vault Docs: `{e['evidence_count']}`")
                with c3:
                    if st.button("🧭 Open Guided Case", type="primary", use_container_width=True, key=f"nf_open_{mid}"):
                        if on_open_case:
                            on_open_case(mid, e["active_stage_index"])
                        st.rerun()
                    if st.button("🔍 Audit & Quick-Fix", use_container_width=True, key=f"nf_audit_{mid}"):
                        cur_aud = st.session_state.get("nf_audit_drawer_mid")
                        st.session_state["nf_audit_drawer_mid"] = None if cur_aud == mid else mid
                        st.rerun()

                # Inline Case Audit & Quick-Fix Drawer
                if st.session_state.get("nf_audit_drawer_mid") == mid:
                    st.divider()
                    st.markdown("##### 🔍 Case Audit & Quick-Fix Drawer (Inline Update + Direct Gap Ingestion)")
                    aud1, aud2 = st.columns([1.4, 1.2])
                    with aud1:
                        missing = e["completeness"]["missing_items"]
                        if not missing:
                            st.success("✅ All mandatory uploads & stages are satisfied for this matter!")
                        else:
                            st.markdown(f"**Missing Mandatory Items ({len(missing)}):**")
                            for item in missing[:6]:
                                sk = item["slot_key"]
                                sidx = item["stage_index"]
                                st.markdown(f"- **{item['stage_short']}** · {item['label']} `{item['badge']}`")
                                uc1, uc2 = st.columns([1.4, 1.1])
                                with uc1:
                                    up_f = st.file_uploader(
                                        f"Upload {item['label']}",
                                        type=["pdf", "png", "jpg", "jpeg", "txt", "docx"],
                                        label_visibility="collapsed",
                                        key=f"nf_gap_up_{mid}_{sk}",
                                    )
                                    if up_f is not None:
                                        if st.button("⬆️ Attach File", key=f"nf_gap_save_{mid}_{sk}"):
                                            upload_manual_slot_document(
                                                db, rag,
                                                tenant_id=tenant_id, matter_id=mid,
                                                stage_index=sidx, slot_key=sk,
                                                filename=up_f.name, file_bytes=up_f.getvalue(),
                                                doc_role=item["label"], actor_user_id=user_id,
                                            )
                                            st.success(f"Attached `{up_f.name}`! Completeness updated.")
                                            st.rerun()
                                with uc2:
                                    if converted_bundle is not None:
                                        if st.button("📥 Pull Translator Doc", key=f"nf_gap_tr_{mid}_{sk}", use_container_width=True):
                                            try:
                                                contract = build_contract_from_bundle(converted_bundle, tenant_id=tenant_id)
                                                ingest_translator_contract(
                                                    db, rag, auth_db=auth_db, contract=contract,
                                                    matter_id=mid, stage_index=sidx, slot_key=sk,
                                                    actor_user_id=user_id,
                                                )
                                                st.success("Ingested translated document into gap slot!")
                                                st.rerun()
                                            except Exception as exc:
                                                st.error(sanitize_error_message(exc))

                    with aud2:
                        st.markdown("**✏️ Inline Record Updater (Auto-Audited)**")
                        m_obj = e["matter"]
                        ap = m_obj.get("active_proceeding") or {}
                        u_ndoh = st.text_input("Next Hearing Date (YYYY-MM-DD)", value=str(ap.get("next_hearing_date") or ""), key=f"nf_u_ndoh_{mid}")
                        u_court = st.text_input("Courtroom / Forum", value=str(ap.get("court_forum") or ""), key=f"nf_u_crt_{mid}")
                        u_cnr = st.text_input("CNR Number", value=str(m_obj.get("cnr_number") or ""), key=f"nf_u_cnr_{mid}")
                        u_opp_c = st.text_input("Opposing Counsel", value=str(m_obj.get("opposing_counsel") or ""), key=f"nf_u_oc_{mid}")
                        u_notes = st.text_area("Case Summary / Notes", value=str(m_obj.get("fact_summary") or ""), height=70, key=f"nf_u_nt_{mid}")
                        if st.button("💾 Save Inline Updates", type="primary", key=f"nf_u_save_{mid}"):
                            db.update_matter_inline(
                                tenant_id, mid,
                                {
                                    "next_hearing_date": u_ndoh,
                                    "court_forum": u_court,
                                    "cnr_number": u_cnr,
                                    "opposing_counsel": u_opp_c,
                                    "fact_summary": u_notes,
                                },
                                actor_user_id=user_id, actor_role=active_role,
                            )
                            st.success("Record updated & logged in audit trail!")
                            st.rerun()


def render_guided_case_workspace(
    st: Any,
    *,
    db: NyayaFlowDB,
    rag: Optional[CaseHistoryRAG],
    auth_db: Any,
    tenant_id: str,
    user_id: str,
    active_role: str,
    matter_id: str,
    converted_bundle: Optional[Dict[str, Any]] = None,
    on_back_to_library: Optional[Callable[[], None]] = None,
) -> None:
    """
    Renders the Zero-Overwhelm Guided 7-Stage Case Workspace:
      - Persistent Advocate Command Bar
      - High-contrast 'Next Best Action' Guided Banner
      - Interactive 7-Stage Progress Rail (🟢 🔵 🟠 ⚪)
      - Explicit [Manual Upload Required] / [Import from Translator] / [AI Draft] slots
    """
    matter = db.get_matter(tenant_id, matter_id)
    if not matter:
        st.warning("Matter not found. Returning to Case Library.")
        if on_back_to_library:
            on_back_to_library()
        return

    docs = db.list_evidence_documents(tenant_id, matter_id)
    drafts = db.list_drafts(tenant_id, matter_id)
    hearings = db.list_hearings(tenant_id, matter_id)
    chron = db.list_chronology_events(tenant_id, matter_id)
    j_audit = db.get_latest_jurisdiction_analysis(tenant_id, matter_id)
    comp = compute_case_completeness(
        matter,
        evidence_docs=docs,
        drafts=drafts,
        hearings=hearings,
        has_jurisdiction_analysis=(j_audit is not None),
        has_chronology=(len(chron) > 0),
    )

    ap = matter.get("active_proceeding") or {}
    # 1. Persistent Advocate Command Bar
    with st.container(border=True):
        cb1, cb2, cb3 = st.columns([3.0, 1.5, 1.0])
        with cb1:
            cnr_s = f" · CNR `{matter.get('cnr_number')}`" if matter.get("cnr_number") else ""
            st.markdown(f"#### ⚖️ {matter['title']}")
            st.caption(
                f"**{ap.get('case_number') or 'Draft Filing'}**{cnr_s} · "
                f"`{ap.get('court_tier') or 'District Court'}` · "
                f"NDOH: **{ap.get('next_hearing_date') or 'Date Awaited'}**"
            )
        with cb2:
            st.progress(
                comp["completeness_pct"] / 100.0,
                text=f"{comp['completeness_pct']}% Ready · {comp['missing_mandatory_count']} Gap(s)",
            )
        with cb3:
            if st.button("← Case Library", use_container_width=True, key="nf_guided_back"):
                if on_back_to_library:
                    on_back_to_library()
                st.rerun()

    # 2. "Next Best Action" Guided Banner
    nba = comp["next_best_action"]
    with st.container(border=True):
        nb1, nb2 = st.columns([3.4, 1.5])
        with nb1:
            st.markdown(f"**🧭 Next Best Action — {nba['headline']}**")
            st.write(nba["instruction"])
        with nb2:
            if st.button(nba["cta_label"], type="primary", use_container_width=True, key="nf_guided_nba_cta"):
                st.session_state["nf_guided_stage_idx"] = int(nba["stage_index"])
                st.rerun()

    # 3. Interactive 7-Stage Progress Rail (never locks counsel out)
    cur_stage_idx = int(st.session_state.get("nf_guided_stage_idx", comp["active_stage_index"]))
    cur_stage_idx = max(0, min(6, cur_stage_idx))
    rail_cols = st.columns(7)
    for idx, st_info in enumerate(comp["stages"]):
        with rail_cols[idx]:
            is_sel = (idx == cur_stage_idx)
            if st.button(
                f"{st_info['dot']} {st_info['short_label']}",
                type="primary" if is_sel else "secondary",
                use_container_width=True,
                key=f"nf_rail_{matter_id}_{idx}",
            ):
                st.session_state["nf_guided_stage_idx"] = idx
                st.rerun()

    # 4. Active Stage Workspace with Explicit Manual Upload vs. Translator Import Badges
    active_st = comp["stages"][cur_stage_idx]
    st.markdown(f"### {active_st['dot']} {active_st['title']}")
    st.caption(active_st["purpose"])

    for slot in active_st["slots"]:
        sk = slot["slot_key"]
        status_icon = "✅" if slot["satisfied"] else ("🔴" if slot["mandatory"] else "⚪")
        with st.container(border=True):
            sc1, sc2 = st.columns([2.6, 1.8])
            with sc1:
                req_lbl = "**Mandatory**" if slot["mandatory"] else "Optional"
                st.markdown(f"{status_icon} **{slot['label']}** &nbsp; `{slot['badge']}` · {req_lbl}")
                if slot["satisfied"]:
                    st.caption(f"Linked: `{slot['matched_label']}`")
            with sc2:
                if slot["source_type"] == "manual_required":
                    up = st.file_uploader(
                        "Upload file",
                        type=["pdf", "png", "jpg", "jpeg", "docx", "txt"],
                        label_visibility="collapsed",
                        key=f"nf_st_up_{matter_id}_{cur_stage_idx}_{sk}",
                    )
                    if up is not None and st.button("⬆️ Upload to Stage", type="primary", key=f"nf_st_save_{matter_id}_{cur_stage_idx}_{sk}"):
                        upload_manual_slot_document(
                            db, rag,
                            tenant_id=tenant_id, matter_id=matter_id,
                            stage_index=cur_stage_idx, slot_key=sk,
                            filename=up.name, file_bytes=up.getvalue(),
                            doc_role=slot["label"], actor_user_id=user_id,
                        )
                        st.success(f"Uploaded `{up.name}` to {active_st['short_label']}!")
                        st.rerun()
                elif slot["source_type"] == "translator_import":
                    if converted_bundle is not None:
                        if st.button("📥 Pull from Document Translator", type="primary", use_container_width=True, key=f"nf_st_pull_{matter_id}_{cur_stage_idx}_{sk}"):
                            try:
                                contract = build_contract_from_bundle(converted_bundle, tenant_id=tenant_id)
                                res = ingest_translator_contract(
                                    db, rag, auth_db=auth_db, contract=contract,
                                    matter_id=matter_id, stage_index=cur_stage_idx, slot_key=sk,
                                    actor_user_id=user_id,
                                )
                                st.success(res["prompt_review_message"])
                                st.rerun()
                            except Exception as exc:
                                st.error(sanitize_error_message(exc))
                    else:
                        st.caption("Translate a vernacular document in **📖 Translate & Convert** first, then pull it here in 1 click.")
                else:
                    st.caption("Use the **⚙️ Advanced Legal Suite** drawer below to generate/approve AI drafts & statutory audits.")

    # 5. Side-by-Side Vernacular + True Translated Copy Vault Preview (Progressive Disclosure)
    stage_docs = [d for d in docs if int(d.get("stage_index", 1)) == cur_stage_idx or str(d.get("slot_key") or "") in {s["slot_key"] for s in active_st["slots"]}]
    if stage_docs:
        with st.expander(f"📂 Documents Attached in {active_st['short_label']} ({len(stage_docs)})", expanded=False):
            for d in stage_docs:
                st.markdown(f"**{d.get('annexure_label', 'Doc')}** — {d['title']} (`{d.get('source_lang', 'eng')} → {d.get('target_lang', 'eng')}`)")
                if d.get("original_text") and d.get("extracted_text"):
                    vc1, vc2 = st.columns(2)
                    with vc1:
                        st.caption("Original Vernacular Copy")
                        st.text(str(d["original_text"])[:500])
                    with vc2:
                        st.caption("True Translated Copy")
                        st.text(str(d["extracted_text"])[:500])
