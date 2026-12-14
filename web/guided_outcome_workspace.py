"""
web/guided_outcome_workspace.py
-------------------------------
Guided 5-Step Outcome Journey, Failure Recovery ("Where to Pick Up") Card,
Step 3 Review Sign-Off, Step 4 Final Outcome & Delivery Hub, Step 5 Closed Receipt,
and Top-Bar Recovery Pills for Klingua AI.

100% pure-Python + Streamlit — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import html as html_lib
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from services.durable_job_store import DurableJobStore
from services.job_recovery_engine import build_recovery_options, execute_recovery_action
from services.workflow_navigator import compute_5step_journey_state, request_tab_navigation


def build_5step_journey_bar_html(journey: Dict[str, Any]) -> str:
    """Renders a clean, responsive 5-Step Visual Journey Bar."""
    pills: List[str] = []
    for s in journey.get("steps", []):
        st = s.get("state", "pending")
        if st == "done":
            bg, border, fg = "#ecfdf5", "#10b981", "#065f46"
        elif st == "error":
            bg, border, fg = "#fef2f2", "#ef4444", "#991b1b"
        elif st == "current":
            bg, border, fg = "#eff6ff", "#2563eb", "#1e3a8a"
        else:
            bg, border, fg = "#f8fafc", "#cbd5e1", "#64748b"
        lbl = html_lib.escape(f"{s.get('badge', '⚪')} {s.get('label', '')}")
        pills.append(
            f"<div style='flex:1;min-width:135px;padding:8px 10px;border-radius:10px;"
            f"background:{bg};border:1.5px solid {border};color:{fg};"
            f"font-size:12.5px;font-weight:600;text-align:center;'>{lbl}</div>"
        )
    return (
        "<div style='display:flex;gap:8px;flex-wrap:wrap;align-items:center;"
        "margin:6px 0 12px 0;'>"
        + "".join(pills)
        + "</div>"
    )


def render_top_recovery_and_ready_pills(
    st: Any,
    *,
    durable_store: Optional[DurableJobStore],
    user_id: str,
    tenant_id: str,
    on_select_job: Optional[Callable[[str], None]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Renders persistent top-bar pills whenever the user has interrupted/failed jobs
    needing recovery OR completed jobs ready for Step 3 Review / Step 4 Final Outcome.
    """
    empty: Dict[str, List[Dict[str, Any]]] = {"needs_recovery": [], "needs_review": [], "outcome_ready": []}
    if durable_store is None or not user_id or not tenant_id:
        return empty
    summary = durable_store.get_recovery_and_ready_summary(user_id=user_id, tenant_id=tenant_id)
    rec_jobs = summary.get("needs_recovery") or []
    rev_jobs = summary.get("needs_review") or []
    out_jobs = summary.get("outcome_ready") or []
    if not (rec_jobs or rev_jobs or out_jobs):
        return summary

    cols = st.columns([1.4, 1.4, 1.4])
    with cols[0]:
        if rec_jobs:
            top_r = rec_jobs[0]
            if st.button(
                f"⚠️ Resume Interrupted / Failed Job ({len(rec_jobs)})",
                type="primary",
                width="stretch",
                key=f"top_pill_recover_{top_r['id']}",
            ):
                st.session_state["active_journey_job_id"] = top_r["id"]
                request_tab_navigation(
                    st.session_state,
                    "translate",
                    notice=f"Resuming recovery view for `{top_r.get('original_filename', top_r['id'])}`.",
                    notice_level="warning",
                )
                if callable(on_select_job):
                    on_select_job(top_r["id"])
                st.rerun()
    with cols[1]:
        if rev_jobs:
            top_v = rev_jobs[0]
            if st.button(
                f"📝 Review & Sign-Off Ready ({len(rev_jobs)})",
                width="stretch",
                key=f"top_pill_review_{top_v['id']}",
            ):
                st.session_state["active_journey_job_id"] = top_v["id"]
                request_tab_navigation(
                    st.session_state,
                    "translate",
                    notice=f"Opened Step 3 Review & Sign-Off for `{top_v.get('original_filename', top_v['id'])}`.",
                    notice_level="info",
                )
                if callable(on_select_job):
                    on_select_job(top_v["id"])
                st.rerun()
    with cols[2]:
        if out_jobs:
            top_o = out_jobs[0]
            if st.button(
                f"📦 Final Outcome Ready ({len(out_jobs)})",
                width="stretch",
                key=f"top_pill_outcome_{top_o['id']}",
            ):
                st.session_state["active_journey_job_id"] = top_o["id"]
                request_tab_navigation(
                    st.session_state,
                    "translate",
                    notice=f"Opened Step 4 Final Outcome Hub for `{top_o.get('original_filename', top_o['id'])}`.",
                    notice_level="success",
                )
                if callable(on_select_job):
                    on_select_job(top_o["id"])
                st.rerun()
    return summary


def render_failure_recovery_card(
    st: Any,
    *,
    job_record: Dict[str, Any],
    durable_store: DurableJobStore,
    user_id: str,
    tenant_id: str,
    on_resume_worker: Optional[Callable[[Dict[str, Any]], None]] = None,
    key_prefix: str = "rec",
) -> None:
    """
    Renders the dedicated "Where to Pick Up" Recovery & Resume Card directly inside Step 2
    when a job is in `ACTION_REQUIRED`, `FAILED`, or `INTERRUPTED`.
    """
    plan = build_recovery_options(job_record)
    diag = plan["diagnostics"]
    jid = str(job_record["id"])

    with st.container(border=True):
        st.error(f"### ⚠️ {plan['headline']}")
        m1, m2 = st.columns(2)
        with m1:
            st.success(f"**What Already Succeeded:** {diag.get('succeeded_summary', '')}")
        with m2:
            st.info(f"**Recommended Fix:** {diag.get('recommended_fix', '')}")
        st.markdown(f"**Why It Stopped:** {diag.get('plain_reason', '')}")

        with st.expander("🔍 Technical Details (Sanitized)", expanded=False):
            st.code(str(diag.get("technical_detail") or "No additional technical details."), language="text")

        st.markdown("#### Choose How to Pick Up")
        c1, c2, c3, c4 = st.columns(4)
        cols = [c1, c2, c3, c4]
        for col, act in zip(cols, plan["actions"]):
            with col:
                btn_type = "primary" if act.get("primary") else "secondary"
                if st.button(
                    act["label"],
                    type=btn_type,
                    width="stretch",
                    help=act["description"],
                    key=f"{key_prefix}_{act['action_id']}_{jid}",
                ):
                    res = execute_recovery_action(
                        durable_store,
                        jid,
                        user_id=user_id,
                        tenant_id=tenant_id,
                        action=act["action_id"],
                        fallback_mode=str(diag.get("suggested_fallback") or "human_only"),
                    )
                    if res.get("ok"):
                        if act["action_id"] in ("retry_from_point", "retry_with_fallback", "skip_and_continue") and callable(on_resume_worker):
                            on_resume_worker(res)
                        st.rerun()
                    else:
                        st.error(res.get("error") or "Recovery action failed.")


def render_guided_outcome_workspace(
    st: Any,
    *,
    job_record: Dict[str, Any],
    durable_store: DurableJobStore,
    user_id: str,
    tenant_id: str,
    nyayaflow_enabled: bool = False,
    pdf_bytes: Optional[bytes] = None,
    docx_bytes: Optional[bytes] = None,
    quality_report_md: str = "",
    on_generate_final_artifacts: Optional[Callable[[Dict[str, Any], bool], Dict[str, Any]]] = None,
    on_resume_worker: Optional[Callable[[Dict[str, Any]], None]] = None,
    on_send_to_nyayaflow: Optional[Callable[[Dict[str, Any]], None]] = None,
    on_start_new_translation: Optional[Callable[[], None]] = None,
    key_prefix: str = "journey",
) -> None:
    """
    Renders the unified 5-Step Guided Outcome Workspace for `job_record`:
      - Always-visible 5-Step Visual Journey Bar + "What To Do Next" Action Banner
      - Step 2 Recovery Card (if `ACTION_REQUIRED` / `FAILED` / `INTERRUPTED`)
      - Step 3 Review, Polish & Explicit Sign-Off (`COMPLETED` / `NEEDS_REVIEW`)
      - Step 4 Final Outcome & Delivery Hub (`OUTCOME_READY`)
      - Step 5 Closed & Archived Receipt (`CLOSED`)
    """
    jid = str(job_record["id"])
    fname = str(job_record.get("original_filename") or "document")
    journey = compute_5step_journey_state(job_record, nyayaflow_enabled=nyayaflow_enabled)
    st_code = journey["status"]
    banner = journey["next_banner"]

    with st.container(border=True):
        st.markdown(f"#### 🧭 Guided Outcome Journey — `{fname}` (`{st_code}`)")
        st.markdown(build_5step_journey_bar_html(journey), unsafe_allow_html=True)

        # Persistent "What To Do Next" Action Banner (never disappears on rerun)
        lvl = banner.get("level", "info")
        msg_md = f"**What To Do Next — {banner['title']}:** {banner['message']}"
        if lvl == "error":
            st.error(msg_md)
        elif lvl == "warning":
            st.warning(msg_md)
        elif lvl == "success":
            st.success(msg_md)
        else:
            st.info(msg_md)

        # Step 2: Action Required Recovery Card
        if journey["action_required"]:
            render_failure_recovery_card(
                st,
                job_record=job_record,
                durable_store=durable_store,
                user_id=user_id,
                tenant_id=tenant_id,
                on_resume_worker=on_resume_worker,
                key_prefix=f"{key_prefix}_rec",
            )
            return

        # Step 3: Review, Polish & Human Sign-Off
        if st_code in ("COMPLETED", "NEEDS_REVIEW"):
            ckpt = job_record.get("checkpoint_data") or {}
            needs_fix = ckpt.get("needs_human_fix_pages") or {}
            is_partial = bool(ckpt.get("partial_outcome"))
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Completed Units", int(job_record.get("completed_units") or 0))
            c2.metric("Total Units", int(job_record.get("total_units") or 0))
            c3.metric("Flagged (NEEDS_HUMAN_FIX)", len(needs_fix))
            c4.metric("Outcome Mode", "Partial" if is_partial else "Full Book")

            skip_polish = st.checkbox(
                "Skip AI Polish & Accept Raw Translation (works 100% offline)",
                value=bool(st.session_state.get(f"{key_prefix}_skip_polish_{jid}", False)),
                key=f"{key_prefix}_skip_polish_{jid}",
            )
            a1, a2 = st.columns([2.2, 1.4])
            with a1:
                if st.button(
                    "✅ Approve & Close Review → Generate Final Outcome",
                    type="primary",
                    width="stretch",
                    key=f"{key_prefix}_approve_{jid}",
                ):
                    artifacts_meta: Dict[str, Any] = {"partial_outcome": is_partial}
                    if callable(on_generate_final_artifacts):
                        try:
                            gen = on_generate_final_artifacts(job_record, skip_polish) or {}
                            artifacts_meta.update(gen)
                        except Exception:
                            pass
                    durable_store.approve_review_and_set_outcome(
                        jid,
                        approved_by=user_id,
                        skipped_ai_polish=skip_polish,
                        outcome_artifacts=artifacts_meta,
                    )
                    st.rerun()
            with a2:
                if st.button(
                    "📝 Open Full Page Editing Studio",
                    width="stretch",
                    key=f"{key_prefix}_open_studio_{jid}",
                ):
                    request_tab_navigation(
                        st.session_state,
                        "word",
                        notice=f"Opened Page Editing Studio for `{fname}`. Return here when ready to approve.",
                        notice_level="info",
                    )
                    st.rerun()
            return

        # Step 4: Final Outcome & Delivery Hub
        if st_code == "OUTCOME_READY":
            signoff = job_record.get("review_signoff") or {}
            arts = job_record.get("outcome_artifacts") or {}
            stem = Path(fname).stem or "translated_document"

            if pdf_bytes:
                try:
                    import pymupdf
                    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdoc:
                        total_p = len(pdoc)
                        if total_p > 0:
                            sel_p = st.slider(
                                "Visual Final Outcome Preview — Page",
                                min_value=1,
                                max_value=total_p,
                                value=1,
                                key=f"{key_prefix}_prev_pg_{jid}",
                            )
                            png_prev = pdoc[sel_p - 1].get_pixmap(dpi=130).tobytes("png")
                            st.image(png_prev, caption=f"Final Layout-Identical Page {sel_p} of {total_p}", width="stretch")
                except Exception:
                    pass

            st.markdown("#### 📦 Primary Final Deliverables")
            d1, d2, d3 = st.columns(3)
            with d1:
                if pdf_bytes:
                    st.download_button(
                        "⬇️ Download Final PDF",
                        data=pdf_bytes,
                        file_name=f"{stem}_FINAL.pdf",
                        mime="application/pdf",
                        type="primary",
                        width="stretch",
                        key=f"{key_prefix}_dl_pdf_{jid}",
                    )
                else:
                    st.caption("Final PDF will be ready once generated in Step 3.")
            with d2:
                if docx_bytes:
                    st.download_button(
                        "⬇️ Download Final DOCX",
                        data=docx_bytes,
                        file_name=f"{stem}_FINAL.docx",
                        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        width="stretch",
                        key=f"{key_prefix}_dl_docx_{jid}",
                    )
                else:
                    st.caption("DOCX available for Word / exact-copy exports.")
            with d3:
                rep_text = quality_report_md or json.dumps(
                    {"job_id": jid, "filename": fname, "review_signoff": signoff, "artifacts": arts},
                    indent=2,
                    ensure_ascii=False,
                )
                st.download_button(
                    "⬇️ Download Quality & Provenance Report",
                    data=rep_text.encode("utf-8"),
                    file_name=f"{stem}_QUALITY_REPORT.md",
                    mime="text/markdown",
                    width="stretch",
                    key=f"{key_prefix}_dl_rep_{jid}",
                )

            # Explicit Closure + Optional NyayaFlow Handoff (hidden when disabled by Admin)
            if nyayaflow_enabled:
                b1, b2, b3 = st.columns([1.8, 1.5, 1.1])
            else:
                b1, b3 = st.columns([2.4, 1.2])
                b2 = None

            with b1:
                if st.button(
                    "🏁 Mark Job Complete & Close",
                    type="primary",
                    width="stretch",
                    key=f"{key_prefix}_close_{jid}",
                ):
                    durable_store.close_job(jid, closed_by=user_id)
                    st.rerun()
            if b2 is not None:
                with b2:
                    if st.button(
                        "⚖️ Send Final Document to NyayaFlow Case",
                        width="stretch",
                        key=f"{key_prefix}_send_nf_{jid}",
                    ):
                        if callable(on_send_to_nyayaflow):
                            on_send_to_nyayaflow(job_record)
                        request_tab_navigation(
                            st.session_state,
                            "nyayaflow",
                            notice=f"Sent `{fname}` to NyayaFlow AI Case Intake.",
                            notice_level="success",
                        )
                        st.rerun()
            with b3:
                if st.button(
                    "✏️ Back to Step 3 Edits",
                    width="stretch",
                    key=f"{key_prefix}_back_rev_{jid}",
                ):
                    durable_store.reopen_job_for_edits(jid, reopened_by=user_id)
                    st.rerun()
            return

        # Step 5: Closed & Archived Receipt
        if st_code == "CLOSED":
            st.caption(
                f"Closed at `{job_record.get('closed_at') or job_record.get('updated_at', '')}` • "
                f"Downloads remain available anytime from Book Library / History."
            )
            r1, r2, r3 = st.columns([1.5, 1.5, 1.5])
            with r1:
                if pdf_bytes:
                    st.download_button(
                        "⬇️ Download Final PDF",
                        data=pdf_bytes,
                        file_name=f"{Path(fname).stem}_FINAL.pdf",
                        mime="application/pdf",
                        width="stretch",
                        key=f"{key_prefix}_closed_dl_pdf_{jid}",
                    )
            with r2:
                if st.button(
                    "✏️ Reopen for Edits",
                    width="stretch",
                    key=f"{key_prefix}_reopen_{jid}",
                ):
                    durable_store.reopen_job_for_edits(jid, reopened_by=user_id)
                    st.rerun()
            with r3:
                if st.button(
                    "➕ Start New Translation",
                    type="primary",
                    width="stretch",
                    key=f"{key_prefix}_new_{jid}",
                ):
                    st.session_state.pop("active_journey_job_id", None)
                    if callable(on_start_new_translation):
                        on_start_new_translation()
                    st.rerun()
