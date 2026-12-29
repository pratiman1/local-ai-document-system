"""
services/qa_review_ui.py
------------------------
Universal All-Languages 9-Category Translation QA Dashboard, Paragraph Review Panel,
and Book Terminology Manager rendered inside `Page Editing Studio` (`web_app.py`).
"""

from __future__ import annotations

import html as _html
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from config.language_profiles import get_language_profile
from services.humanizer_engine import _build_xss_safe_word_diff
from services.terminology_store import TERM_CATEGORIES, get_terminology_store
from services.translation_qa_engine import (
    QA_AUTHORSHIP_DISCLAIMER,
    QA_ERROR_CATEGORIES,
    apply_qa_issue_decision,
    auto_fix_safe_qa_issues,
    run_translation_qa_audit,
)

_SEVERITY_BADGE = {
    "critical": "🔴 CRITICAL",
    "high": "🟠 HIGH",
    "medium": "🟡 MEDIUM",
    "low": "🔵 LOW",
}


def render_studio_qa_and_terminology_panel(
    st: Any,
    *,
    active_bundle: Dict[str, Any],
    current_user: Any,
    sync_bundle_fn: Callable[[], None],
    storage_base_dir: Optional[Path] = None,
    key_suffix: str = "hin",
) -> None:
    """Renders the 9-category QA dashboard, paragraph review cards, and glossary manager."""
    pages = active_bundle.get("pages") or []
    if not pages:
        return

    src_lang = str(active_bundle.get("source_lang") or "eng").strip().lower()
    tgt_lang = str(active_bundle.get("target_lang") or "hin").strip().lower()
    book_ctx = str(active_bundle.get("book_context") or active_bundle.get("original_filename") or "default").strip()
    tenant_id = str(getattr(current_user, "tenant_id", "") or "local_tenant")
    user_id = str(getattr(current_user, "user_id", "") or "editor")
    tgt_profile = get_language_profile(tgt_lang)
    src_profile = get_language_profile(src_lang)

    db_file = (Path(storage_base_dir) / "book_terminology.db") if storage_base_dir else Path("storage/book_terminology.db")
    t_store = get_terminology_store(db_file)
    report_state_key = f"qa_report_{book_ctx}_{tgt_lang}"
    qa_report: Optional[Dict[str, Any]] = st.session_state.get(report_state_key)

    with st.expander(
        f"🧪 Translation QA Review Dashboard & Terminology Manager ({src_profile.name} → {tgt_profile.name})",
        expanded=False,
    ):
        tab_qa, tab_gloss = st.tabs([
            "📊 QA Dashboard & Paragraph Review",
            f"📖 Book Terminology ({src_profile.code.upper()} → {tgt_profile.code.upper()})",
        ])

        # ---- Tab 1: 9-Category QA Dashboard & Paragraph Review ----
        with tab_qa:
            st.caption(f"ℹ️ {QA_AUTHORSHIP_DISCLAIMER}")
            approved_gloss = t_store.export_approved_glossary(
                tenant_id=tenant_id,
                book_context=book_ctx,
                source_lang=src_lang,
                target_lang=tgt_lang,
            )

            c_chk1, c_chk2, c_chk3, c_chk4 = st.columns([1.2, 1.2, 1.15, 0.95])
            use_llm_audit = st.checkbox(
                "Enable Deep Bilingual LLM Semantic Audit (checks Mistranslation & Grammar via active AI)",
                value=False,
                key=f"qa_deep_llm_{key_suffix}",
            )
            cur_pg_num = int(st.session_state.get("word_active_page") or (pages[0].get("page_number") or 1))
            with c_chk1:
                if st.button("🔍 Check Current Page", key=f"qa_run_cur_{key_suffix}", width="stretch"):
                    with st.spinner(f"Auditing page {cur_pg_num} ({src_profile.name} → {tgt_profile.name})..."):
                        qa_report = run_translation_qa_audit(
                            pages,
                            source_lang=src_lang,
                            target_lang=tgt_lang,
                            glossary=approved_gloss,
                            use_llm=bool(use_llm_audit),
                            page_numbers=[cur_pg_num],
                        )
                    st.session_state[report_state_key] = qa_report
                    st.rerun()
            with c_chk2:
                if st.button("🔎 Run Quality Check (All Pages)", type="primary", key=f"qa_run_all_{key_suffix}", width="stretch"):
                    with st.spinner(f"Auditing {len(pages)} pages ({src_profile.name} → {tgt_profile.name})..."):
                        qa_report = run_translation_qa_audit(
                            pages,
                            source_lang=src_lang,
                            target_lang=tgt_lang,
                            glossary=approved_gloss,
                            use_llm=bool(use_llm_audit),
                        )
                    st.session_state[report_state_key] = qa_report
                    st.rerun()
            with c_chk3:
                if st.button(
                    "✨ Fix Detected Issues",
                    key=f"qa_autofix_{key_suffix}",
                    disabled=(qa_report is None),
                    width="stretch",
                    help="Applies high-confidence safe fixes on unlocked pages only (never overwrites human-locked edits).",
                ):
                    if qa_report is not None:
                        fx = auto_fix_safe_qa_issues(active_bundle, qa_report)
                        sync_bundle_fn()
                        st.session_state[report_state_key] = qa_report
                        st.toast(
                            f"Applied {fx['applied']} fix(es); skipped {fx['skipped_locked']} locked, {fx['skipped_unsafe']} unsafe."
                        )
                        st.rerun()
            with c_chk4:
                if qa_report is not None:
                    st.download_button(
                        "⬇️ QA JSON",
                        data=json.dumps(qa_report, ensure_ascii=False, indent=2).encode("utf-8"),
                        file_name=f"{book_ctx}_{tgt_lang}_qa_report.json",
                        mime="application/json",
                        key=f"qa_dl_json_{key_suffix}",
                        width="stretch",
                    )

            if not qa_report:
                st.info("Click **Run Quality Check (All Pages)** or **Check Current Page** to inspect paragraph-level fidelity, grammar, terminology, and formatting.")
            else:
                summ = qa_report.get("summary") or {}
                k1, k2, k3, k4, k5 = st.columns(5)
                k1.metric("Pages Translated", summ.get("total_pages_translated", 0))
                k2.metric("Paragraphs Checked", summ.get("total_paragraphs_checked", 0))
                k3.metric("Issues Detected", summ.get("issues_detected", 0))
                k4.metric("Critical Mistranslations", summ.get("critical_mistranslations", 0))
                k5.metric("Grammar Errors", summ.get("grammar_errors", 0))

                k6, k7, k8, k9 = st.columns(4)
                k6.metric("Missing Content", summ.get("missing_content", 0))
                k7.metric("Terminology / Names", summ.get("terminology_inconsistencies", 0))
                k8.metric("Corrected Paragraphs", summ.get("corrected_paragraphs", 0))
                k9.metric("Pending Human Reviews", summ.get("pending_human_reviews", 0))

                issues: List[Dict[str, Any]] = qa_report.get("issues") or []
                if not issues:
                    st.success("Zero deterministic issues detected on the checked pages.")
                else:
                    f1, f2, f3 = st.columns([1.2, 1.2, 1.0])
                    page_opts = ["All"] + [str(p) for p in sorted({int(it["page_number"]) for it in issues})]
                    cat_opts = ["All"] + list(QA_ERROR_CATEGORIES)
                    sel_pg = f1.selectbox("Filter Page", page_opts, key=f"qa_f_pg_{key_suffix}")
                    sel_cat = f2.selectbox("Filter Category", cat_opts, key=f"qa_f_cat_{key_suffix}")
                    sel_st = f3.selectbox("Filter Status", ["pending", "All", "approved", "rejected"], key=f"qa_f_st_{key_suffix}")

                    shown = [
                        it for it in issues
                        if (sel_pg == "All" or str(it["page_number"]) == sel_pg)
                        and (sel_cat == "All" or it["error_category"] == sel_cat)
                        and (sel_st == "All" or it.get("status", "pending") == sel_st)
                    ]
                    st.caption(f"Showing {min(len(shown), 25)} of {len(shown)} matching issue(s).")
                    rtl_style = "direction:rtl;text-align:right;" if tgt_profile.is_rtl else ""
                    for it in shown[:25]:
                        iid = str(it["issue_id"])
                        sev_lbl = _SEVERITY_BADGE.get(str(it.get("severity") or "medium"), "🟡 MEDIUM")
                        conf_pct = int(round(float(it.get("confidence_score") or 0.0) * 100))
                        with st.container(border=True):
                            st.markdown(
                                f"**Pg {it['page_number']} · ¶{it['paragraph_number']}** · "
                                f"`{it['error_category']}` · {sev_lbl} · Conf: `{conf_pct}%` · "
                                f"Status: `{it.get('status', 'pending')}`"
                            )
                            lp, rp = st.columns(2)
                            with lp:
                                st.caption(f"Original ({src_profile.name})")
                                st.text_area(
                                    "src",
                                    value=str(it.get("original_text") or ""),
                                    height=110,
                                    disabled=True,
                                    label_visibility="collapsed",
                                    key=f"qa_src_{iid}",
                                )
                            with rp:
                                st.caption(f"Current ({tgt_profile.name})")
                                if rtl_style:
                                    st.markdown(
                                        f'<div style="padding:8px;border:1px solid #ddd;border-radius:6px;{rtl_style}">{_html.escape(str(it.get("existing_translation") or ""))}</div>',
                                        unsafe_allow_html=True,
                                    )
                                else:
                                    st.text_area(
                                        "tgt",
                                        value=str(it.get("existing_translation") or ""),
                                        height=110,
                                        disabled=True,
                                        label_visibility="collapsed",
                                        key=f"qa_tgt_{iid}",
                                    )
                            st.warning(f"**Problem:** {it.get('problem_description', '')}")
                            sug = str(it.get("suggested_correction") or "").strip()
                            if sug:
                                diff_html = _build_xss_safe_word_diff(str(it.get("existing_translation") or ""), sug)
                                st.markdown(
                                    f'<div style="padding:8px;background:#f8fafc;border-radius:6px;{rtl_style}"><b>Suggested Diff:</b> {diff_html}</div>',
                                    unsafe_allow_html=True,
                                )
                            edit_key = f"qa_manual_{iid}"
                            manual_val = st.text_area(
                                "Edit manually before approving (locks page as human-approved)",
                                value=sug or str(it.get("existing_translation") or ""),
                                height=85,
                                key=edit_key,
                            )
                            b1, b2, b3 = st.columns(3)
                            with b1:
                                if st.button("✅ Approve Suggestion", key=f"qa_app_{iid}", disabled=not bool(sug), width="stretch"):
                                    res = apply_qa_issue_decision(active_bundle, qa_report, iid, "approve")
                                    if res.get("ok"):
                                        sync_bundle_fn()
                                        st.session_state[report_state_key] = qa_report
                                        st.rerun()
                                    else:
                                        st.error(res.get("error", "Could not approve."))
                            with b2:
                                if st.button("✏️ Save Manual Edit & Lock", key=f"qa_man_{iid}", width="stretch"):
                                    res = apply_qa_issue_decision(active_bundle, qa_report, iid, "manual_edit", manual_text=manual_val)
                                    if res.get("ok"):
                                        sync_bundle_fn()
                                        st.session_state[report_state_key] = qa_report
                                        st.rerun()
                                    else:
                                        st.error(res.get("error", "Could not save edit."))
                            with b3:
                                if st.button("❌ Reject", key=f"qa_rej_{iid}", width="stretch"):
                                    apply_qa_issue_decision(active_bundle, qa_report, iid, "reject")
                                    st.session_state[report_state_key] = qa_report
                                    st.rerun()

        # ---- Tab 2: Book Terminology & Glossary Manager ----
        with tab_gloss:
            st.caption(
                f"Locked glossary for **{book_ctx}** (`{src_profile.name} → {tgt_profile.name}`). "
                "Approved terms feed Pass 1, Pass 2 bilingual editing, and QA checks."
            )
            g_btn1, g_btn2, g_btn3 = st.columns(3)
            with g_btn1:
                if st.button("🌱 Seed Starter Academic Terms", key=f"term_seed_{key_suffix}", width="stretch"):
                    n_added = t_store.seed_default_terms(
                        tenant_id=tenant_id,
                        book_context=book_ctx,
                        source_lang=src_lang,
                        target_lang=tgt_lang,
                        updated_by=user_id,
                        pack="academic",
                    )
                    st.toast(f"Added {n_added} starter academic term(s) (existing edits preserved).")
                    st.rerun()
            with g_btn2:
                if st.button("🧪 Seed STEM Terms", key=f"term_seed_stem_{key_suffix}", width="stretch"):
                    n_stem = t_store.seed_default_terms(
                        tenant_id=tenant_id,
                        book_context=book_ctx,
                        source_lang=src_lang,
                        target_lang=tgt_lang,
                        updated_by=user_id,
                        pack="stem",
                    )
                    st.toast(f"Added {n_stem} STEM/Science term(s) (existing edits preserved).")
                    st.rerun()
            with g_btn3:
                if st.button("♻️ Reuse From My Books", key=f"term_import_tenant_{key_suffix}", width="stretch"):
                    n_imp = t_store.import_tenant_language_terms(
                        tenant_id=tenant_id,
                        book_context=book_ctx,
                        source_lang=src_lang,
                        target_lang=tgt_lang,
                        updated_by=user_id,
                    )
                    st.toast(f"Imported {n_imp} approved term(s) from your other {tgt_profile.name} books.")
                    st.rerun()

            # The boxes are emptied by giving the form a new key after a save, so that a refused
            # entry keeps what was typed.
            saved_key = f"term_saved_{key_suffix}"
            form_no = st.session_state.get(saved_key, 0)
            with st.form(key=f"term_add_form_{key_suffix}_{form_no}", clear_on_submit=False):
                tc1, tc2, tc3 = st.columns(3)
                in_src = tc1.text_input(f"{src_profile.name} Term", placeholder="e.g. Social Worker", key=f"term_src_{key_suffix}_{form_no}")
                in_tgt = tc2.text_input(f"Approved {tgt_profile.name}", placeholder="e.g. सामाजिक कार्यकर्ता", key=f"term_tgt_{key_suffix}_{form_no}")
                in_cat = tc3.selectbox("Category", list(TERM_CATEGORIES), key=f"term_cat_{key_suffix}_{form_no}")
                tc4, tc5, tc6 = st.columns([1.4, 1.6, 0.8])
                in_tr = tc4.text_input("Transliteration (optional)", key=f"term_tr_{key_suffix}_{form_no}")
                in_ctx = tc5.text_input("Usage Context (optional)", key=f"term_ctx_{key_suffix}_{form_no}")
                in_app = tc6.checkbox("Approved", value=True, key=f"term_app_{key_suffix}_{form_no}")
                if st.form_submit_button("💾 Save Glossary Term", type="primary"):
                    if in_src.strip() and in_tgt.strip():
                        t_store.upsert_term(
                            tenant_id=tenant_id,
                            book_context=book_ctx,
                            source_lang=src_lang,
                            target_lang=tgt_lang,
                            source_term=in_src.strip(),
                            approved_translation=in_tgt.strip(),
                            transliteration=in_tr.strip(),
                            term_category=in_cat,
                            usage_context=in_ctx.strip(),
                            is_approved=bool(in_app),
                            updated_by=user_id,
                        )
                        st.toast(f"Saved term: {in_src.strip()} → {in_tgt.strip()}")
                        st.session_state[saved_key] = form_no + 1
                        st.rerun()
                    else:
                        st.error("Both source term and approved translation are required.")

            rows = t_store.list_terms(
                tenant_id=tenant_id,
                book_context=book_ctx,
                source_lang=src_lang,
                target_lang=tgt_lang,
            )
            if not rows:
                st.info("No glossary terms saved for this book/language yet.")
            else:
                for row in rows:
                    rid = int(row["id"])
                    rc1, rc2, rc3, rc4, rc5 = st.columns([1.5, 1.6, 1.0, 0.9, 0.7])
                    rc1.markdown(f"**{row['source_term']}**")
                    rc2.markdown(f"{row['approved_translation']}")
                    rc3.caption(f"{row['term_category']}" + (f" · {row['usage_context']}" if row.get("usage_context") else ""))
                    is_ap = bool(row.get("is_approved"))
                    with rc4:
                        if st.button(
                            "✅ Approved" if is_ap else "Approve",
                            key=f"term_ap_{key_suffix}_{rid}",
                            width="stretch",
                        ):
                            t_store.approve_term(tenant_id=tenant_id, term_id=rid, is_approved=not is_ap, updated_by=user_id)
                            st.rerun()
                    with rc5:
                        if st.button("🗑️", key=f"term_del_{key_suffix}_{rid}", width="stretch"):
                            t_store.delete_term(tenant_id=tenant_id, term_id=rid)
                            st.rerun()
