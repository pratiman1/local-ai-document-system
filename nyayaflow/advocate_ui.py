"""
nyayaflow/advocate_ui.py
------------------------
Streamlit UI mount for Module 8: Solo Advocate Daily-Driver Suite (Lower Court to High Court).
Mounted cleanly inside `nyayaflow/ui.py` with strict RBAC (Clerk/Munshi restrictions) and
zero edits to `main.py` or `ui/*`.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

from nyayaflow.advocate_db import NyayaFlowDB
from nyayaflow.courtroom_center import (
    STATE_CODE_MAP,
    add_registry_defect,
    check_court_holiday,
    generate_daily_board_pdf,
    get_daily_courtroom_queues,
    import_case_by_cnr,
    mark_defect_cured,
    upsert_case,
)
from nyayaflow.efiling_preflight import (
    COURT_SIZE_LIMITS_MB,
    add_efiling_tracker,
    assemble_efiling_bundle,
    estimate_court_fee,
    list_efiling_trackers,
    run_efiling_preflight_check,
    sanitize_efiling_filename,
    split_pdf_to_size_limit,
)
from nyayaflow.legal_billing import (
    compute_indian_legal_invoice,
    create_legal_invoice,
    generate_invoice_pdf,
    list_invoices,
)
from nyayaflow.mobile_clerk import (
    OUTCOME_PRESETS,
    build_one_page_hearing_brief_html,
    build_one_page_hearing_brief_pdf,
    get_role_permissions,
    log_post_hearing_quick,
)
from nyayaflow.notices_portal_playbook import (
    add_legal_notice,
    build_chamber_style_prompt_block,
    build_whatsapp_hearing_update,
    convert_notice_to_case,
    create_client_portal_token,
    get_client_portal_status,
    list_judge_notes,
    list_legal_notices,
    lock_case_with_pin,
    log_dpdp_consent,
    save_judge_note,
    save_style_playbook,
    verify_case_pin,
)
from nyayaflow.statutory_watchdogs import (
    STATUTE_WATCHDOG_SPECS,
    add_watchdog,
    compute_ni_138_cascade,
    list_active_watchdogs,
)
from nyayaflow.vernacular_annexure import (
    extract_vernacular_text_from_pdf_or_image,
    generate_true_translated_copy_pdf,
)
from services.thread_manager import sanitize_error_message


def render_solo_advocate_daily_driver(
    *,
    current_user: Any,
    storage_root: Path,
    active_role_override: Optional[str] = None,
) -> None:
    """Renders all 7 Solo Advocate Daily-Driver Modules inside NyayaFlow AI."""
    import streamlit as st

    tenant_id = str(getattr(current_user, "tenant_id", "default"))
    user_role = str(active_role_override or getattr(current_user, "role", "member")).strip().lower()
    advocate_name = str(getattr(current_user, "full_name", "") or getattr(current_user, "username", "Advocate Chambers"))
    perms = get_role_permissions(user_role)

    adv_db = NyayaFlowDB(db_path=Path(storage_root) / "nyayaflow_advocate.db")

    st.markdown("### ⚖️ Solo Advocate Daily-Driver Suite (Lower Court to High Court)")
    if perms["role"] == "clerk":
        st.info(
            "👤 **Clerk / Munshi Role Active** — Access enabled for Daily Board, Defect Curing, "
            "Talwana/Nakal Receipts, eFiling 3.0 Preflight & Order Uploads. "
            "Fees, Legal Strategy, Judge Notes & PIN-Locked Matters are strictly hidden."
        )

    sub_labels = [
        "🏛️ Daily Courtroom",
        "📑 eFiling 3.0 Preflight",
        "📱 Mobile Brief & Quick Log",
        "🇮🇳 Vernacular True Copy",
        "⏰ Statutory Watchdogs",
    ]
    if perms["can_view_fees_billing"]:
        sub_labels.append("🧾 Billing, GST (RCM) & TDS")
    sub_labels.append("📬 Notices, Portal & Playbook")

    tabs = st.tabs(sub_labels)
    t_idx = 0
    tab_court = tabs[t_idx]; t_idx += 1
    tab_efile = tabs[t_idx]; t_idx += 1
    tab_mobile = tabs[t_idx]; t_idx += 1
    tab_vern = tabs[t_idx]; t_idx += 1
    tab_watch = tabs[t_idx]; t_idx += 1
    tab_bill = tabs[t_idx] if perms["can_view_fees_billing"] else None
    if perms["can_view_fees_billing"]:
        t_idx += 1
    tab_portal = tabs[t_idx]

    queues = get_daily_courtroom_queues(
        adv_db,
        tenant_id=tenant_id,
        redact_strategy=(not perms["can_view_legal_strategy"]),
    )
    active_cases = queues["all_active_cases"]
    case_options = {c["case_id"]: f"{c['case_number']} ({c.get('party_petitioner', '')} v. {c.get('party_respondent', '')})" for c in active_cases}

    # -------------------- 1. DAILY COURTROOM COMMAND CENTER --------------------
    with tab_court:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("📅 Today's Cases", len(queues["today_cases"]))
        m2.metric("🗓️ Tomorrow's Cases", len(queues["tomorrow_cases"]))
        m3.metric("⏳ Date Awaited", len(queues["date_awaited"]))
        m4.metric("🚨 Registry Defects", len(queues["registry_defects_pending"]))

        c_q1, c_q2 = st.columns([2.2, 1.3])
        with c_q1:
            q_choice = st.radio(
                "Courtroom Queue",
                options=["today_cases", "tomorrow_cases", "date_awaited", "registry_defects_pending"],
                horizontal=True,
                format_func=lambda k: {
                    "today_cases": "Today's Cases",
                    "tomorrow_cases": "Tomorrow's Cases",
                    "date_awaited": "Date Awaited",
                    "registry_defects_pending": "Registry Defects",
                }[k],
                key="nf_adv_queue_radio",
            )
        with c_q2:
            board_cases = queues["today_cases"] if q_choice == "today_cases" else (
                queues["tomorrow_cases"] if q_choice == "tomorrow_cases" else active_cases
            )
            board_pdf = generate_daily_board_pdf(
                board_cases,
                board_date=queues["reference_date"] if q_choice != "tomorrow_cases" else queues["tomorrow_date"],
                advocate_name=advocate_name,
                include_strategy=perms["can_view_legal_strategy"],
            )
            st.download_button(
                "🖨️ Download Printable Daily Board PDF",
                data=board_pdf,
                file_name=f"Daily_Board_{queues['reference_date']}.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True,
                key="nf_adv_daily_board_dl",
            )

        if q_choice == "registry_defects_pending":
            defects = queues["registry_defects_pending"]
            if not defects:
                st.success("No pending registry defects.")
            for d in defects:
                dc1, dc2 = st.columns([3.5, 1.1])
                with dc1:
                    st.write(f"**{d.get('case_number', d['case_id'])}** — {d['defect_text']} (Due: `{d.get('due_date') or 'ASAP'}`)")
                with dc2:
                    if st.button("✅ Mark Cured", key=f"nf_cure_{d['defect_id']}", use_container_width=True):
                        mark_defect_cured(adv_db, tenant_id=tenant_id, defect_id=d["defect_id"])
                        st.rerun()
        else:
            q_list = queues[q_choice]
            if not q_list:
                st.info("No matters in this queue yet. Add a case or import via CNR below.")
            else:
                st.dataframe(
                    [
                        {
                            "Case No": c["case_number"],
                            "CNR": c["cnr_number"],
                            "Parties": f"{c['party_petitioner']} v. {c['party_respondent']}",
                            "Court": c["court_name"],
                            "Stage": c["stage"],
                            "Next Date": c["next_date"] or "Date Awaited",
                            "VC Link": c["vc_link"] or "—",
                        }
                        for c in q_list
                    ],
                    use_container_width=True,
                    hide_index=True,
                )

        with st.expander("➕ Add Case / CNR Import / Holiday Calendar Check", expanded=False):
            ac1, ac2 = st.columns(2)
            with ac1:
                st.markdown("**Import by 16-Char eCourts CNR**")
                cnr_in = st.text_input("CNR Number", placeholder="e.g. DLCT010012342025", key="nf_cnr_in")
                if st.button("🔄 Import CNR", key="nf_cnr_btn"):
                    try:
                        imp = import_case_by_cnr(adv_db, tenant_id=tenant_id, cnr_number=cnr_in)
                        st.success(f"Imported `{imp['case_number']}` ({imp['court_name']})")
                        st.rerun()
                    except Exception as exc:
                        st.error(sanitize_error_message(exc))

                st.markdown("**State Court Holiday Checker**")
                hol_st = st.selectbox("State", options=list(STATE_CODE_MAP.keys()), format_func=lambda k: f"{k} — {STATE_CODE_MAP[k]}", key="nf_hol_st")
                hol_dt = st.date_input("Check Date", value=date.today(), key="nf_hol_dt")
                hol_res = check_court_holiday(hol_dt, state_code=hol_st)
                if hol_res["is_holiday"]:
                    st.warning(f"🚫 **Court Closed:** {hol_res['reason']} ({hol_res['date']})")
                else:
                    st.success(f"✅ **Working Day** ({hol_res['date']})")

            with ac2:
                st.markdown("**Add / Update Matter**")
                f_cno = st.text_input("Case Number", placeholder="CS(COMM) 124/2026", key="nf_f_cno")
                f_pet = st.text_input("Petitioner / Plaintiff", key="nf_f_pet")
                f_res = st.text_input("Respondent / Defendant", key="nf_f_res")
                f_crt = st.text_input("Court / Bench", placeholder="Tis Hazari District Court", key="nf_f_crt")
                f_dt = st.date_input("Next Hearing Date", value=date.today(), key="nf_f_dt")
                f_vc = st.text_input("VC / Hybrid Link (optional)", placeholder="https://...", key="nf_f_vc")
                f_strat = st.text_area("Confidential Strategy (Advocate only)", height=68, key="nf_f_strat") if perms["can_view_legal_strategy"] else ""
                if st.button("💾 Save Matter", type="primary", key="nf_save_case_btn"):
                    try:
                        upsert_case(
                            adv_db,
                            tenant_id=tenant_id,
                            case_number=f_cno,
                            court_name=f_crt,
                            party_petitioner=f_pet,
                            party_respondent=f_res,
                            next_date=f_dt.isoformat(),
                            vc_link=f_vc,
                            strategy_notes=f_strat,
                        )
                        st.success("Matter saved to Daily Courtroom Command Center.")
                        st.rerun()
                    except Exception as exc:
                        st.error(sanitize_error_message(exc))

            if case_options:
                st.markdown("**Log Registry Defect (for Munshi / Clerk Curing)**")
                df_c1, df_c2, df_c3 = st.columns([1.8, 2.2, 1.0])
                with df_c1:
                    df_cid = st.selectbox("Case", options=list(case_options.keys()), format_func=lambda k: case_options[k], key="nf_df_cid")
                with df_c2:
                    df_txt = st.text_input("Defect Description", placeholder="Missing notarised affidavit / court fee stamp", key="nf_df_txt")
                with df_c3:
                    st.write("")
                    if st.button("➕ Log Defect", key="nf_df_btn"):
                        if df_txt.strip():
                            add_registry_defect(adv_db, tenant_id=tenant_id, case_id=df_cid, defect_text=df_txt)
                            st.rerun()

    # -------------------- 2. eFILING 3.0 PDF PREFLIGHT & COMPLIANCE --------------------
    with tab_efile:
        st.markdown("##### 📑 eFiling 3.0 Automated PDF Preflight, Master Index & Size Splitter")
        ef_prof = st.selectbox(
            "Court Size Limit Profile",
            options=list(COURT_SIZE_LIMITS_MB.keys()),
            format_func=lambda k: f"{k.replace('_', ' ').title()} ({COURT_SIZE_LIMITS_MB[k]} MB)",
            key="nf_ef_prof",
        )
        ef_files = st.file_uploader(
            "Upload one or more PDFs (for Preflight Check, Master Index Assembly, or Size Splitting)",
            type=["pdf"],
            accept_multiple_files=True,
            key="nf_ef_upload",
        )
        if ef_files:
            first_f = ef_files[0]
            first_bytes = first_f.getvalue()
            chk = run_efiling_preflight_check(first_bytes, first_f.name, court_profile=ef_prof)
            if chk["compliant"]:
                st.success(f"✅ `{first_f.name}` PASSED eFiling 3.0 Preflight ({chk['page_count']} pages, {chk['size_mb']} MB)")
            else:
                st.warning(f"⚠️ Preflight flagged {len(chk['issues'])} issue(s) — Sanitized name: `{chk['sanitized_filename']}`")
                for iss in chk["issues"]:
                    st.error(f"• {iss}")
            for w in chk["warnings"]:
                st.info(f"• {w}")

            ec1, ec2 = st.columns(2)
            with ec1:
                if st.button("📚 Assemble Master Index & Continuous Page Numbers", type="primary", key="nf_ef_asm"):
                    secs = [(Path(f.name).stem.replace("_", " "), f.getvalue()) for f in ef_files]
                    asm = assemble_efiling_bundle(secs, output_filename=sanitize_efiling_filename(first_f.name))
                    st.session_state["nf_ef_assembled"] = asm
            with ec2:
                if st.button("✂️ Split to Court Size Limit", key="nf_ef_split"):
                    cap_b = COURT_SIZE_LIMITS_MB[ef_prof] * 1024 * 1024
                    parts = split_pdf_to_size_limit(first_bytes, base_filename=first_f.name, max_part_bytes=cap_b)
                    st.session_state["nf_ef_parts"] = parts

            if st.session_state.get("nf_ef_assembled"):
                asm = st.session_state["nf_ef_assembled"]
                st.download_button(
                    f"⬇️ Download Indexed eFiling PDF ({asm['filename']} · {asm['page_count']} pages)",
                    data=asm["bytes"],
                    file_name=asm["filename"],
                    mime="application/pdf",
                    key="nf_ef_asm_dl",
                )
            if st.session_state.get("nf_ef_parts"):
                for p in st.session_state["nf_ef_parts"]:
                    st.download_button(
                        f"⬇️ {p['filename']} (Pages {p['start_page']}–{p['end_page']})",
                        data=p["bytes"],
                        file_name=p["filename"],
                        mime="application/pdf",
                        key=f"nf_ef_part_{p['filename']}",
                    )

        st.divider()
        cf1, cf2 = st.columns(2)
        with cf1:
            st.markdown("##### 💰 State-Wise Court Fee / Stamp Duty Estimator")
            cf_st = st.selectbox("State", options=list(STATE_CODE_MAP.keys()), key="nf_cf_st")
            cf_kind = st.selectbox("Filing Type", options=["civil_money_suit", "writ_petition", "bail_application", "ni_138_complaint"], key="nf_cf_kind")
            cf_val = st.number_input("Suit / Claim Valuation (INR)", min_value=0.0, value=500000.0, step=10000.0, key="nf_cf_val")
            est = estimate_court_fee(state_code=cf_st, suit_type=cf_kind, claim_value_inr=cf_val)
            st.info(
                f"**Estimated Court Fee:** ₹{est['estimated_court_fee_inr']:,.2f} + "
                f"**Vakalatnama Stamp:** ₹{est['vakalatnama_welfare_stamp_inr']:,.2f} = "
                f"**Total ₹{est['total_estimated_inr']:,.2f}** ({est['basis']})"
            )
        with cf2:
            st.markdown("##### 🧾 Talwana (Process Fee) & Nakal (Certified Copy) Tracker")
            if case_options:
                tk_cid = st.selectbox("Case", options=list(case_options.keys()), format_func=lambda k: case_options[k], key="nf_tk_cid")
                tk_kind = st.radio("Type", options=["talwana", "nakal"], horizontal=True, key="nf_tk_kind")
                tk_fee = st.number_input("Fee Paid (INR)", min_value=0.0, value=100.0, key="nf_tk_fee")
                tk_note = st.text_input("Receipt / Folio Note", key="nf_tk_note")
                if st.button("➕ Log Tracker", key="nf_tk_add"):
                    add_efiling_tracker(adv_db, tenant_id=tenant_id, case_id=tk_cid, kind=tk_kind, applied_date=date.today().isoformat(), fee_amount=tk_fee, notes=tk_note)
                    st.rerun()
            trackers = list_efiling_trackers(adv_db, tenant_id=tenant_id)
            if trackers:
                st.dataframe(
                    [{"Kind": t["kind"].upper(), "Applied": t["applied_date"], "Wait Days": t["wait_days"], "Fee": f"₹{t['fee_amount']:.0f}", "Status": t["status"]} for t in trackers],
                    use_container_width=True,
                    hide_index=True,
                )

    # -------------------- 3. MOBILE COURTROOM MODE & 30s QUICK LOG --------------------
    with tab_mobile:
        if not case_options:
            st.info("Add a case in Daily Courtroom first to generate a One-Page Hearing Brief or log hearings.")
        else:
            sel_cid = st.selectbox("Select Matter", options=list(case_options.keys()), format_func=lambda k: case_options[k], key="nf_mob_cid")
            sel_case = next((c for c in active_cases if c["case_id"] == sel_cid), active_cases[0])
            mc1, mc2 = st.columns(2)
            with mc1:
                st.markdown("##### 📄 One-Page Mobile Hearing Brief")
                hearings = adv_db.fetch_all("SELECT * FROM nf_hearing_logs WHERE tenant_id=? AND case_id=? ORDER BY hearing_date DESC LIMIT 5", (tenant_id, sel_cid))
                wds = [w for w in list_active_watchdogs(adv_db, tenant_id=tenant_id) if w.get("case_id") == sel_cid]
                brief_html = build_one_page_hearing_brief_html(sel_case, recent_hearings=hearings, watchdogs=wds, role=user_role)
                brief_pdf = build_one_page_hearing_brief_pdf(brief_html)
                st.download_button("⬇️ Download Offline 1-Page Brief PDF", data=brief_pdf, file_name=f"Brief_{sel_case['case_number'].replace('/', '_')}.pdf", mime="application/pdf", type="primary", key="nf_brief_dl")
                st.markdown(brief_html, unsafe_allow_html=True)
            with mc2:
                st.markdown("##### ⚡ 30-Second Post-Hearing Quick Log (Triggers AI I/O Loop)")
                ql_out = st.selectbox("Hearing Outcome", options=list(OUTCOME_PRESETS), key="nf_ql_out")
                ql_nxt = st.date_input("Next Hearing Date", value=date.today() + timedelta(days=14), key="nf_ql_nxt")
                ql_notes = st.text_area("Quick Dictation / Order Notes", height=80, key="nf_ql_notes")
                if st.button("🚀 Log Hearing & Run AI I/O Loop", type="primary", key="nf_ql_btn"):
                    logged = log_post_hearing_quick(
                        adv_db,
                        tenant_id=tenant_id,
                        case_id=sel_cid,
                        outcome=ql_out,
                        next_date=ql_nxt.isoformat(),
                        notes=ql_notes,
                        logged_by=user_role,
                    )
                    st.success("Hearing logged & Case Diary updated!")
                    st.markdown("**🤖 AI I/O Loop Next-Action Checklist:**\n" + logged.get("ai_action_summary", ""))

    # -------------------- 4. VERNACULAR TRUE TRANSLATED COPY --------------------
    with tab_vern:
        st.markdown("##### 🇮🇳 Vernacular-to-English OCR & High Court 'True Translated Copy' Annexure")
        vc1, vc2 = st.columns(2)
        with vc1:
            v_lang = st.selectbox("Source Vernacular Language", options=["hin", "mar", "tam", "tel", "ben", "guj", "kan", "mal", "pan", "urd"], key="nf_v_lang")
            v_annex = st.text_input("Annexure Label", value="ANNEXURE P-1", key="nf_v_annex")
            v_title = st.text_input("Document Title", value="FIRST INFORMATION REPORT (FIR) / LOWER COURT ORDER", key="nf_v_title")
            v_ref = st.text_input("Original FIR / Order Ref No.", placeholder="FIR No. 142/2025, PS Karol Bagh", key="nf_v_ref")
        with vc2:
            v_up = st.file_uploader("Upload Vernacular PDF / Scan (optional OCR extract)", type=["pdf", "png", "jpg", "jpeg"], key="nf_v_up")
            default_eng = ""
            if v_up is not None:
                try:
                    ext_pgs = extract_vernacular_text_from_pdf_or_image(v_up.getvalue(), v_up.name, source_lang=v_lang)
                    default_eng = "\n\n".join(p["source_text"] for p in ext_pgs if p["source_text"])
                except Exception as exc:
                    st.error(sanitize_error_message(exc))
            v_eng_txt = st.text_area("Translated English Text (for True Translated Copy Certification)", value=default_eng, height=160, key="nf_v_eng")

        if st.button("📜 Generate Certified 'True Translated Copy' PDF", type="primary", key="nf_v_gen"):
            res_pdf = generate_true_translated_copy_pdf(
                english_pages=[v_eng_txt or "Enter translated English text above."],
                annexure_label=v_annex,
                document_title=v_title,
                source_lang=v_lang,
                original_ref_no=v_ref,
                advocate_name=advocate_name,
            )
            st.download_button(
                f"⬇️ Download {res_pdf['filename']}",
                data=res_pdf["bytes"],
                file_name=res_pdf["filename"],
                mime="application/pdf",
                key="nf_v_dl",
            )

    # -------------------- 5. STATUTORY DEADLINE WATCHDOGS --------------------
    with tab_watch:
        st.markdown("##### ⏰ Statutory Deadline Watchdogs (BNSS 187 · NI 138 · CPC/Commercial WS · 148A Caveat)")
        w_list = list_active_watchdogs(adv_db, tenant_id=tenant_id)
        if w_list:
            st.dataframe(
                [
                    {
                        "Urgency": w["urgency"],
                        "Watchdog": w["label"],
                        "Case": w.get("case_number") or w["case_id"],
                        "Trigger Date": w["trigger_date"],
                        "Due Date": w["due_date"],
                        "Days Left": w["days_remaining"],
                    }
                    for w in w_list
                ],
                use_container_width=True,
                hide_index=True,
            )
        wc1, wc2 = st.columns(2)
        with wc1:
            st.markdown("**Add Statutory Watchdog**")
            wd_cid = st.selectbox("Case", options=list(case_options.keys()) or ["general"], format_func=lambda k: case_options.get(k, "General / Pre-Filing"), key="nf_wd_cid")
            wd_stat = st.selectbox("Statute", options=list(STATUTE_WATCHDOG_SPECS.keys()), format_func=lambda k: STATUTE_WATCHDOG_SPECS[k]["title"], key="nf_wd_stat")
            wd_trig = st.date_input("Trigger Date (Remand / Summons / Cheque Return / Caveat)", value=date.today(), key="nf_wd_trig")
            if st.button("➕ Activate Watchdog", type="primary", key="nf_wd_add"):
                add_watchdog(adv_db, tenant_id=tenant_id, case_id=wd_cid, statute_type=wd_stat, trigger_date_iso=wd_trig.isoformat())
                st.rerun()
        with wc2:
            st.markdown("**NI Act Section 138 Quick Cascade Calculator**")
            ni_ret = st.date_input("Cheque Return Memo Date", value=date.today() - timedelta(days=10), key="nf_ni_ret")
            ni_rec = st.date_input("Demand Notice Receipt Date", value=date.today(), key="nf_ni_rec")
            ni_res = compute_ni_138_cascade(ni_ret, notice_receipt_date=ni_rec)
            st.info(
                f"• **30d Demand Notice Due:** `{ni_res['notice_deadline']}` ({ni_res['notice_days_left']}d)\n\n"
                f"• **15d Payment Grace Ends:** `{ni_res['grace_period_ends']}`\n\n"
                f"• **30d Complaint Filing Deadline:** `{ni_res['complaint_deadline']}` ({ni_res['complaint_days_left']}d)"
            )

    # -------------------- 6. INDIAN LEGAL BILLING, GST (RCM) & TDS --------------------
    if tab_bill is not None:
        with tab_bill:
            st.markdown("##### 🧾 Indian Legal Billing, SAC 998212, GST (RCM 18%) & TDS (10% — IT Act 2025 s.393(1))")
            bc1, bc2 = st.columns(2)
            with bc1:
                b_client = st.text_input("Client Name", placeholder="Sharma Enterprises Pvt. Ltd.", key="nf_b_client")
                b_ctype = st.selectbox(
                    "Client GST Category",
                    options=["individual", "business_rcm", "small_business_exempt"],
                    format_func=lambda x: {
                        "individual": "Individual / Non-Business (Exempt — Notif. 12/2017)",
                        "business_rcm": "Business Entity (18% GST under RCM + 10% TDS s.393(1))",
                        "small_business_exempt": "Small Business Below Threshold (Exempt)",
                    }[x],
                    key="nf_b_ctype",
                )
                b_mode = st.selectbox("Billing Mode", options=["appearance", "stage", "retainer"], key="nf_b_mode")
            with bc2:
                b_fee = st.number_input("Professional Fee (INR — SAC 998212)", min_value=0.0, value=25000.0, step=1000.0, key="nf_b_fee")
                b_disb = st.number_input("Recoverable Disbursements (Non-GST: Court Fee / Stamp / Clerkage)", min_value=0.0, value=1500.0, step=100.0, key="nf_b_disb")
                preview_calc = compute_indian_legal_invoice(
                    professional_fee_items=[{"description": f"{b_mode.title()} Fee", "amount": b_fee}],
                    disbursement_items=[{"description": "Court Fee & Stamp Disbursements", "amount": b_disb}] if b_disb > 0 else [],
                    client_type=b_ctype,
                )
                st.caption(
                    f"RCM 18% (Client Pays): **₹{preview_calc['gst_rcm_amount']:,.2f}** · "
                    f"TDS 10% (on Fee before GST): **₹{preview_calc['tds_amount']:,.2f}** · "
                    f"**Net Payable: ₹{preview_calc['net_payable_to_advocate']:,.2f}**"
                )
            if st.button("🧾 Issue Compliant Invoice & Generate PDF", type="primary", key="nf_b_issue"):
                if not b_client.strip():
                    st.error("Client Name is required.")
                else:
                    inv = create_legal_invoice(
                        adv_db,
                        tenant_id=tenant_id,
                        actor_role=user_role,
                        client_name=b_client,
                        client_type=b_ctype,
                        billing_mode=b_mode,
                        professional_fee_items=[{"description": f"Professional Legal Services ({b_mode.title()})", "amount": b_fee}],
                        disbursement_items=[{"description": "Court Fees / e-Stamps / Clerkage", "amount": b_disb}] if b_disb > 0 else [],
                    )
                    st.session_state["nf_last_inv_pdf"] = (inv["invoice_number"], generate_invoice_pdf(inv, advocate_name=advocate_name))
                    st.success(f"Issued `{inv['invoice_number']}` — Net Payable ₹{inv['net_payable']:,.2f}")

            if st.session_state.get("nf_last_inv_pdf"):
                ino, ipdf = st.session_state["nf_last_inv_pdf"]
                st.download_button(f"⬇️ Download Invoice PDF ({ino})", data=ipdf, file_name=f"{ino.replace('/', '_')}.pdf", mime="application/pdf", key="nf_inv_dl")

            invs = list_invoices(adv_db, tenant_id=tenant_id, actor_role=user_role)
            if invs:
                st.dataframe(
                    [{"Invoice #": i["invoice_number"], "Client": i["client_name"], "Fee": f"₹{i['professional_fee']:,.0f}", "Disb": f"₹{i['disbursements_total']:,.0f}", "TDS": f"₹{i['tds_amount']:,.0f}", "Net": f"₹{i['net_payable']:,.0f}"} for i in invs],
                    use_container_width=True,
                    hide_index=True,
                )

    # -------------------- 7. NOTICES, CLIENT PORTAL, WHATSAPP, DPDP & PLAYBOOK --------------------
    with tab_portal:
        np1, np2 = st.columns(2)
        with np1:
            st.markdown("##### 📬 Pre-Litigation Legal Notice Ledger")
            n_rec = st.text_input("Recipient Name", key="nf_n_rec")
            n_sub = st.text_input("Subject", placeholder="Section 138 NI Act Demand Notice", key="nf_n_sub")
            n_trk = st.text_input("India Post Speed Post Tracking #", placeholder="ED123456789IN", key="nf_n_trk")
            n_days = st.number_input("Reply Window (Days)", min_value=1, max_value=90, value=15, key="nf_n_days")
            if st.button("📨 Log Dispatched Notice", key="nf_n_add"):
                if n_rec.strip() and n_sub.strip():
                    add_legal_notice(adv_db, tenant_id=tenant_id, recipient_name=n_rec, subject=n_sub, dispatch_date=date.today().isoformat(), speed_post_tracking=n_trk, reply_window_days=int(n_days))
                    st.rerun()

            notices = list_legal_notices(adv_db, tenant_id=tenant_id)
            for n in notices:
                st.write(f"• **{n['recipient_name']}** — {n['subject']} (Reply due: `{n['reply_deadline']}`, `{n['days_to_reply']}d`, Status: `{n['status']}`)")
                if n["status"] != "converted":
                    if st.button("⚖️ Convert to Case", key=f"nf_conv_{n['notice_id']}"):
                        convert_notice_to_case(adv_db, tenant_id=tenant_id, notice_id=n["notice_id"], case_number=f"CASE/{date.today().year}/{n['notice_id'][-4:].upper()}")
                        st.rerun()

            st.divider()
            st.markdown("##### 💬 1-Tap WhatsApp Hearing Update")
            wa_lang = st.radio("Message Language", options=["eng", "hin"], horizontal=True, format_func=lambda l: "English" if l == "eng" else "हिन्दी", key="nf_wa_lang")
            wa = build_whatsapp_hearing_update(
                client_name="Client",
                case_number=active_cases[0]["case_number"] if active_cases else "CS 101/2026",
                court_name=active_cases[0]["court_name"] if active_cases else "District Court",
                outcome="Matter listed and heard",
                next_date=active_cases[0]["next_date"] if active_cases else "",
                language=wa_lang,
            )
            st.code(wa["message"], language="text")
            st.markdown(f"[📲 Open in WhatsApp]({wa['whatsapp_url']})")

        with np2:
            if perms["can_manage_dpdp_and_portal"]:
                st.markdown("##### 🔐 Read-Only Client Status Portal & DPDP Consent")
                if case_options:
                    pt_cid = st.selectbox("Generate Read-Only Portal Token for Case", options=list(case_options.keys()), format_func=lambda k: case_options[k], key="nf_pt_cid")
                    if st.button("🔗 Create Read-Only Client Token", key="nf_pt_btn"):
                        tok = create_client_portal_token(adv_db, tenant_id=tenant_id, actor_role=user_role, case_id=pt_cid)
                        st.session_state["nf_last_portal_tok"] = tok
                if st.session_state.get("nf_last_portal_tok"):
                    st.code(st.session_state["nf_last_portal_tok"], language="text")
                    st.json(get_client_portal_status(adv_db, st.session_state["nf_last_portal_tok"]))

                dp_cl = st.text_input("DPDP Client Name", key="nf_dp_cl")
                dp_purp = st.text_input("Consent Purpose", value="Legal Representation & Court Filing", key="nf_dp_purp")
                if st.button("✅ Log DPDP Consent", key="nf_dp_btn"):
                    if dp_cl.strip():
                        log_dpdp_consent(adv_db, tenant_id=tenant_id, actor_role=user_role, client_name=dp_cl, purpose=dp_purp)
                        st.success("DPDP consent logged.")

                st.divider()
                st.markdown("##### 🔒 PIN-Lock Sensitive Matter · Judge Notes · Chamber Style Playbook")
                if case_options:
                    pin_cid = st.selectbox("Matter to PIN-Lock", options=list(case_options.keys()), format_func=lambda k: case_options[k], key="nf_pin_cid")
                    pin_val = st.text_input("4+ Digit PIN", type="password", key="nf_pin_val")
                    pc1, pc2 = st.columns(2)
                    with pc1:
                        if st.button("🔒 Set PIN Lock", key="nf_pin_set"):
                            try:
                                lock_case_with_pin(adv_db, tenant_id=tenant_id, actor_role=user_role, case_id=pin_cid, pin=pin_val)
                                st.success("Matter PIN-locked (PBKDF2-HMAC-SHA256).")
                            except Exception as exc:
                                st.error(sanitize_error_message(exc))
                    with pc2:
                        if st.button("🔓 Verify PIN", key="nf_pin_ver"):
                            ok = verify_case_pin(adv_db, tenant_id=tenant_id, actor_role=user_role, case_id=pin_cid, pin=pin_val)
                            st.success("PIN Verified!") if ok else st.error("Invalid PIN.")

                jn_j = st.text_input("Judge / Bench Name (Private — Hidden from Munshi)", key="nf_jn_j")
                jn_t = st.text_input("Private Bench Preference Note", key="nf_jn_t")
                if st.button("💾 Save Private Judge Note", key="nf_jn_btn"):
                    if jn_j.strip() and jn_t.strip():
                        save_judge_note(adv_db, tenant_id=tenant_id, actor_role=user_role, judge_name=jn_j, court_name="", note_text=jn_t)
                        st.rerun()
                for jn in list_judge_notes(adv_db, tenant_id=tenant_id, actor_role=user_role)[:3]:
                    st.caption(f"• **{jn['judge_name']}**: {jn['note_text']}")

                pb_t = st.text_input("Chamber Style Playbook Title", placeholder="High Court Writ Petition Style", key="nf_pb_t")
                pb_s = st.text_area("Paste Sample Drafting Excerpt / Style Rules", height=70, key="nf_pb_s")
                if st.button("📘 Save Chamber Playbook", key="nf_pb_btn"):
                    if pb_t.strip() and pb_s.strip():
                        save_style_playbook(adv_db, tenant_id=tenant_id, actor_role=user_role, title=pb_t, sample_text=pb_s, style_rules=pb_s[:220])
                        st.success("Playbook saved for AI drafting style matching!")
                style_blk = build_chamber_style_prompt_block(adv_db, tenant_id=tenant_id, actor_role=user_role)
                if style_blk:
                    st.caption(f"Active AI Style Grounding: {style_blk[:180]}")
            else:
                st.info("Client Portal, DPDP Vault, PIN-Locked Matters, Judge Notes & Playbook are restricted to Advocates.")
