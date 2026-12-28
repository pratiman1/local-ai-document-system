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

from services.durable_job_store import DurableJobStore, PublishGateBlockedError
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


def _build_dock_status_badge_html(status: str, filename: str, stage_label: str, pct: float, done_u: int, total_u: int) -> str:
    """Compact high-contrast HTML visual status banner for the Cross-Tab Job Dock."""
    st_u = str(status or "").upper()
    if st_u in ("RUNNING", "RESUMING", "QUEUED"):
        bg, border, fg, icon = "#eff6ff", "#2563eb", "#1e3a8a", "🔄" if st_u == "RESUMING" else "🟢"
    elif st_u in ("ACTION_REQUIRED", "FAILED", "INTERRUPTED"):
        bg, border, fg, icon = "#fef2f2", "#ef4444", "#991b1b", "⚠️"
    elif st_u in ("PAUSED", "PAUSING", "STOPPED", "STOPPING"):
        bg, border, fg, icon = "#fffbeb", "#f59e0b", "#92400e", "⏸️"
    elif st_u in ("COMPLETED", "NEEDS_REVIEW", "OUTCOME_READY"):
        bg, border, fg, icon = "#ecfdf5", "#10b981", "#065f46", "✅"
    else:
        bg, border, fg, icon = "#f8fafc", "#cbd5e1", "#334155", "ℹ️"

    safe_name = html_lib.escape(filename or "document")
    safe_stage = html_lib.escape(stage_label or st_u)
    units_txt = f"Page {done_u}/{total_u} • {pct:.0f}%" if total_u > 0 else f"{pct:.0f}%"
    return (
        f"<div style='padding:8px 12px;border-radius:10px;background:{bg};"
        f"border:1.5px solid {border};color:{fg};display:flex;justify-content:space-between;"
        f"align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:6px;'>"
        f"<div style='font-size:13px;font-weight:700;'>{icon} {st_u} — <code>{safe_name}</code></div>"
        f"<div style='font-size:12.5px;'>{safe_stage} &nbsp;|&nbsp; <strong>{units_txt}</strong></div>"
        f"</div>"
    )


def render_cross_tab_job_dock(
    st: Any,
    *,
    durable_store: Optional[DurableJobStore],
    user_id: str,
    tenant_id: str,
    active_tab_key: str = "translate",
    on_resume_worker: Optional[Callable[[Dict[str, Any]], None]] = None,
    on_pause_job: Optional[Callable[[str], None]] = None,
    on_stop_job: Optional[Callable[[str], None]] = None,
    on_resume_paused_job: Optional[Callable[[str], None]] = None,
    live_job_ids: Optional[List[str]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Always-on Cross-Tab Visual Job & Recovery Dock rendered consistently above EVERY tab.
    Guarantees:
      - `⚠️ Resume Interrupted / Failed Job` NEVER vanishes when switching tabs or clicking Retry.
      - Live visual progress bar + stage explanation shows what the system is doing right now.
      - Inline 4-Action Recovery Drawer works directly on ANY tab (no forced context loss).
    """
    empty: Dict[str, List[Dict[str, Any]]] = {
        "active_running": [],
        "needs_recovery": [],
        "needs_review": [],
        "outcome_ready": [],
    }
    if durable_store is None or not user_id or not tenant_id:
        return empty

    summary = durable_store.get_recovery_and_ready_summary(user_id=user_id, tenant_id=tenant_id)
    active_jobs = summary.get("active_running") or []
    rec_jobs = summary.get("needs_recovery") or []
    rev_jobs = summary.get("needs_review") or []
    out_jobs = summary.get("outcome_ready") or []

    all_attention = active_jobs + rec_jobs + rev_jobs + out_jobs
    if not all_attention:
        return summary

    # Preserve selected job across tab switches; default to highest-priority (active -> recovery -> review -> outcome)
    selected_jid = str(st.session_state.get("active_journey_job_id") or "").strip()
    focus_job = next((j for j in all_attention if str(j.get("id")) == selected_jid), None)
    # If a live worker is actively running and focus_job is missing or points to a STOPPED/superseded job,
    # automatically lock onto the live running job so all tabs stay 100% synchronized.
    _live_set = {str(x) for x in (live_job_ids or [])}
    _live_active = [j for j in active_jobs if (not _live_set) or str(j.get("id")) in _live_set]
    if focus_job is None or (
        _live_active
        and str(focus_job.get("status") or "").upper() == "STOPPED"
    ):
        focus_job = _live_active[0] if _live_active else all_attention[0]
        st.session_state["active_journey_job_id"] = focus_job["id"]

    jid = str(focus_job["id"])
    st_code = str(focus_job.get("status") or "QUEUED").upper()
    fname = str(focus_job.get("original_filename") or "document")
    stage_lbl = str(focus_job.get("current_stage_label") or st_code)
    pct = max(0.0, min(100.0, float(focus_job.get("progress_percent") or 0.0)))
    done_u = int(focus_job.get("completed_units") or 0)
    total_u = int(focus_job.get("total_units") or 0)
    drawer_key = f"cross_tab_recovery_drawer_open_{jid}"
    _dock_stalled = bool(
        live_job_ids is not None
        and st_code in ("RUNNING", "RESUMING", "QUEUED")
        and jid not in {str(x) for x in live_job_ids}
    )
    if _dock_stalled:
        stage_lbl = "⚠️ No live worker attached — click Stop Job or Re-Launch from Translate tab"

    with st.container(border=True):
        # 1. Visual status strip showing exact live state & what the system is doing
        st.markdown(
            _build_dock_status_badge_html(st_code, fname, stage_lbl, pct, done_u, total_u),
            unsafe_allow_html=True,
        )
        if st_code in ("QUEUED", "RUNNING", "RESUMING", "PAUSING", "PAUSED", "ACTION_REQUIRED", "FAILED", "INTERRUPTED"):
            if hasattr(st, "progress"):
                st.progress(max(0.0, min(1.0, pct / 100.0)))

        # 2. Consistent cross-tab action row (same buttons & visibility on EVERY tab)
        c1, c2, c3, c4 = st.columns([1.8, 1.5, 1.3, 1.4])
        with c1:
            if rec_jobs:
                top_r = rec_jobs[0]
                is_open = bool(st.session_state.get(drawer_key, False))
                btn_lbl = (
                    f"🔽 Hide Recovery Actions ({len(rec_jobs)})"
                    if (is_open and top_r["id"] == jid)
                    else f"⚠️ Resume Interrupted / Failed Job ({len(rec_jobs)})"
                )
                if st.button(
                    btn_lbl,
                    type="primary",
                    width="stretch",
                    key=f"dock_recover_btn_{active_tab_key}_{top_r['id']}",
                ):
                    st.session_state["active_journey_job_id"] = top_r["id"]
                    st.session_state[f"cross_tab_recovery_drawer_open_{top_r['id']}"] = not (is_open and top_r["id"] == jid)
                    st.rerun()
            elif st_code in ("RUNNING", "RESUMING", "QUEUED"):
                if st.button(
                    "⏸️ Pause Job",
                    width="stretch",
                    key=f"dock_pause_btn_{active_tab_key}_{jid}",
                ):
                    if callable(on_pause_job):
                        on_pause_job(jid)
                    st.rerun()
            elif rev_jobs:
                top_v = rev_jobs[0]
                if st.button(
                    f"📝 Review & Approve ({len(rev_jobs)})",
                    type="primary",
                    width="stretch",
                    key=f"dock_review_btn_{active_tab_key}_{top_v['id']}",
                ):
                    st.session_state["active_journey_job_id"] = top_v["id"]
                    request_tab_navigation(st.session_state, "translate", notice=f"Opened Step 3 Review for `{top_v.get('original_filename', '')}`.", notice_level="info")
                    st.rerun()
            elif out_jobs:
                top_o = out_jobs[0]
                if st.button(
                    f"📦 Open Final Outcome ({len(out_jobs)})",
                    type="primary",
                    width="stretch",
                    key=f"dock_outcome_btn_{active_tab_key}_{top_o['id']}",
                ):
                    st.session_state["active_journey_job_id"] = top_o["id"]
                    request_tab_navigation(st.session_state, "translate", notice=f"Opened Step 4 Final Outcome Hub for `{top_o.get('original_filename', '')}`.", notice_level="success")
                    st.rerun()

        with c2:
            if st_code == "PAUSED" and callable(on_resume_paused_job):
                if st.button(
                    "▶️ Resume Paused Job",
                    type="primary",
                    width="stretch",
                    key=f"dock_resume_paused_{active_tab_key}_{jid}",
                ):
                    on_resume_paused_job(jid)
                    st.rerun()
            elif st_code in ("RUNNING", "RESUMING", "QUEUED"):
                if st.button(
                    "⏹️ Stop Job",
                    width="stretch",
                    key=f"dock_stop_btn_{active_tab_key}_{jid}",
                ):
                    if callable(on_stop_job):
                        on_stop_job(jid)
                    durable_store.force_stop_job(jid, user_id=user_id, tenant_id=tenant_id, reason="Stopped by user")
                    st.session_state.pop("active_journey_job_id", None)
                    st.rerun()
            elif st_code in ("STOPPED", "FAILED", "INTERRUPTED", "ACTION_REQUIRED"):
                if st.button(
                    "🗑️ Dismiss / Delete Job",
                    width="stretch",
                    key=f"dock_dismiss_btn_{active_tab_key}_{jid}",
                ):
                    durable_store.delete_job(jid, user_id=user_id, tenant_id=tenant_id)
                    st.session_state.pop("active_journey_job_id", None)
                    st.session_state.pop(drawer_key, None)
                    st.rerun()
            elif rev_jobs and rec_jobs:
                top_v = rev_jobs[0]
                if st.button(
                    f"📝 Review Ready ({len(rev_jobs)})",
                    width="stretch",
                    key=f"dock_rev_alt_{active_tab_key}_{top_v['id']}",
                ):
                    st.session_state["active_journey_job_id"] = top_v["id"]
                    request_tab_navigation(st.session_state, "translate")
                    st.rerun()
            elif out_jobs and (rec_jobs or rev_jobs):
                top_o = out_jobs[0]
                if st.button(
                    f"📦 Final Outcome ({len(out_jobs)})",
                    width="stretch",
                    key=f"dock_out_alt_{active_tab_key}_{top_o['id']}",
                ):
                    st.session_state["active_journey_job_id"] = top_o["id"]
                    request_tab_navigation(st.session_state, "translate")
                    st.rerun()

        with c3:
            if active_tab_key != "translate":
                if st.button(
                    "📖 Open Job Workspace",
                    width="stretch",
                    key=f"dock_jump_ws_{active_tab_key}_{jid}",
                ):
                    st.session_state["active_journey_job_id"] = jid
                    request_tab_navigation(st.session_state, "translate")
                    st.rerun()
            else:
                st.caption(f"Job ID: `{jid[:12]}`")

        with c4:
            if len(all_attention) > 1 and hasattr(st, "selectbox"):
                ids = [str(j["id"]) for j in all_attention]
                label_map = {
                    str(j["id"]): f"{j.get('status')} • {str(j.get('original_filename') or j['id'])[:22]}"
                    for j in all_attention
                }
                picked = st.selectbox(
                    "Active Job",
                    options=ids,
                    index=ids.index(jid) if jid in ids else 0,
                    format_func=lambda x: label_map.get(x, x),
                    label_visibility="collapsed",
                    key=f"dock_job_sel_{active_tab_key}",
                )
                if picked and picked != jid:
                    st.session_state["active_journey_job_id"] = picked
                    st.rerun()
            else:
                st.caption(f"Active Jobs: {len(active_jobs)} • Recovery: {len(rec_jobs)}")

        # 3. Inline 4-Action Recovery Drawer (works directly on ANY tab without losing user's place!)
        if st.session_state.get(drawer_key, False) and st_code in ("ACTION_REQUIRED", "FAILED", "INTERRUPTED", "PAUSED", "STOPPED"):
            render_failure_recovery_card(
                st,
                job_record=focus_job,
                durable_store=durable_store,
                user_id=user_id,
                tenant_id=tenant_id,
                on_resume_worker=on_resume_worker,
                key_prefix=f"dock_inline_rec_{active_tab_key}",
            )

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


def _render_blocked_publish_gates(st: Any, verdict: Dict[str, Any], *, error_text: str = "") -> None:
    """Shows the strict G1–G10 failure banner, actionable Required CTA card, and gate table."""
    st.error(error_text or str(verdict.get("banner_message") or "🚫 Export Blocked: publishing gates G1–G10 failed."))
    g_rows = verdict.get("gate_summaries") or []
    cta = verdict.get("recommended_cta")
    if not isinstance(cta, dict) and g_rows:
        failing_ids = list(verdict.get("failing_gates") or [r.get("id") for r in g_rows if r.get("status") != "PASS"])
        try:
            from services.publish_gate_enforcer import _build_recommended_cta

            cta = _build_recommended_cta(g_rows, failing_ids)
        except Exception:
            cta = None
    if isinstance(cta, dict) and (cta.get("title") or cta.get("steps")):
        steps = [str(s) for s in (cta.get("steps") or []) if str(s).strip()]
        cta_body = f"**{cta.get('title') or 'Required Next Action (CTA)'}**"
        if cta.get("message"):
            cta_body += f"\n\n{cta['message']}"
        if steps:
            cta_body += "\n\n" + "\n".join(f"- {step}" for step in steps)
        if cta.get("role") in ("admin", "wait"):
            st.warning(cta_body)
        else:
            st.info(cta_body)
    if g_rows and hasattr(st, "dataframe"):
        st.dataframe(g_rows, width="stretch")


def _show_running_gate_check(st: Any, state_key: str, check_path: str) -> None:
    """Look again every few seconds while the publishing checks run, and redraw the page once they have finished."""
    from services.gate_jobs import check_status

    def look() -> None:
        verdict = check_status(check_path)
        if verdict.get("pending"):
            if verdict.get("queue_phase") == "queued" and hasattr(st, "warning"):
                st.warning(str(verdict.get("banner_message")))
            else:
                st.info(str(verdict.get("banner_message")))
            return
        prev = st.session_state.get(state_key)
        if isinstance(prev, dict) and not prev.get("pending") and prev == verdict:
            return
        st.session_state[state_key] = verdict
        try:
            st.rerun(scope="app")
        except TypeError:
            st.rerun()

    if hasattr(st, "fragment"):
        st.fragment(run_every=10)(look)()
    else:
        look()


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
    exact_bytes: Optional[bytes] = None,
    exact_filename: str = "",
    exact_ext: str = "",
    exact_mime: str = "",
    original_image_bytes: Optional[bytes] = None,
    quality_report_md: str = "",
    on_generate_final_artifacts: Optional[Callable[[Dict[str, Any], bool], Dict[str, Any]]] = None,
    on_resume_worker: Optional[Callable[[Dict[str, Any]], None]] = None,
    on_resume_paused_job: Optional[Callable[[str], None]] = None,
    on_pause_job: Optional[Callable[[str], None]] = None,
    on_stop_job: Optional[Callable[[str], None]] = None,
    on_send_to_nyayaflow: Optional[Callable[[Dict[str, Any]], bool]] = None,
    on_start_new_translation: Optional[Callable[[], None]] = None,
    on_open_in_studio: Optional[Callable[[Dict[str, Any]], None]] = None,
    attention_jobs: Optional[List[Dict[str, Any]]] = None,
    worker_is_live: Optional[bool] = None,
    key_prefix: str = "journey",
) -> None:
    """
    Renders the unified 5-Step Guided Outcome Workspace for `job_record`:
      - Always-visible 5-Step Visual Journey Bar + "What To Do Next" Action Banner
      - Step 2 Recovery Card (if `ACTION_REQUIRED` / `FAILED` / `INTERRUPTED`)
      - Step 2 Paused / Stopped / Running Action Controls (NEVER a dead-end "click Resume" with no button!)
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
        # Compact header with optional job switcher (if multiple jobs need attention) & Hide Card button
        _hdr_c1, _hdr_c2, _hdr_c3 = st.columns([2.6, 1.5, 0.7])
        with _hdr_c1:
            st.markdown(f"#### 🧭 Guided Outcome Journey — `{fname}` (`{st_code}`)")
        with _hdr_c2:
            _att_list = list(attention_jobs or [])
            if len(_att_list) > 1 and hasattr(st, "selectbox"):
                _att_ids = [str(j["id"]) for j in _att_list]
                _att_labels = {
                    str(j["id"]): f"{j.get('status')} • {str(j.get('original_filename') or j['id'])[:24]}"
                    for j in _att_list
                }
                _picked_j = st.selectbox(
                    "Switch Active Job",
                    options=_att_ids,
                    index=_att_ids.index(jid) if jid in _att_ids else 0,
                    format_func=lambda x: _att_labels.get(x, x),
                    label_visibility="collapsed",
                    key=f"{key_prefix}_switch_job_sel",
                )
                if _picked_j and _picked_j != jid:
                    st.session_state["active_journey_job_id"] = _picked_j
                    st.rerun()
        with _hdr_c3:
            if st.button("✖ Hide", key=f"{key_prefix}_hide_card_{jid}", width="stretch", help="Hide this journey card to focus on Step 1 Upload"):
                st.session_state["_hide_journey_card_jid"] = jid
                st.rerun()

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

        # Step 2: PAUSED / STOPPED — Real Actionable Buttons (Zero Dead-End!)
        if st_code in ("PAUSED", "STOPPED"):
            _done_u = int(job_record.get("completed_units") or 0)
            p1, p2, p3 = st.columns([1.6, 1.5, 1.3])
            with p1:
                if st.button(
                    "▶️ Resume From Checkpoint",
                    type="primary",
                    width="stretch",
                    key=f"{key_prefix}_resume_paused_{jid}",
                    help="Resumes processing from the last saved checkpoint without redoing completed pages.",
                ):
                    if callable(on_resume_paused_job):
                        on_resume_paused_job(jid)
                    else:
                        res = execute_recovery_action(
                            durable_store,
                            jid,
                            user_id=user_id,
                            tenant_id=tenant_id,
                            action="retry_from_point",
                        )
                        if res.get("ok") and callable(on_resume_worker):
                            on_resume_worker(res)
                    st.rerun()
            with p2:
                if _done_u > 0:
                    if st.button(
                        f"📦 Use {_done_u} Preserved Page(s) → Step 3",
                        width="stretch",
                        key=f"{key_prefix}_partial_paused_{jid}",
                        help="Freeze preserved pages and jump straight to Step 3 Review & Download.",
                    ):
                        execute_recovery_action(
                            durable_store,
                            jid,
                            user_id=user_id,
                            tenant_id=tenant_id,
                            action="close_partial",
                        )
                        st.rerun()
                else:
                    if st.button(
                        "➕ Start Fresh Translation",
                        width="stretch",
                        key=f"{key_prefix}_fresh_paused_{jid}",
                    ):
                        durable_store.close_job(jid, closed_by=user_id, expected_user_id=user_id, expected_tenant_id=tenant_id)
                        st.session_state.pop("active_journey_job_id", None)
                        st.rerun()
            with p3:
                if st.button(
                    "✖ Dismiss / Clear Job",
                    width="stretch",
                    key=f"{key_prefix}_dismiss_paused_{jid}",
                    help="Archives this paused job so it no longer appears at the top of your workspace.",
                ):
                    durable_store.close_job(jid, closed_by=user_id, expected_user_id=user_id, expected_tenant_id=tenant_id)
                    st.session_state.pop("active_journey_job_id", None)
                    st.rerun()
            return

        # Step 2: RUNNING / QUEUED / RESUMING — Compact Live or Stalled Controls
        if st_code in ("RUNNING", "RESUMING", "QUEUED", "PAUSING", "STOPPING"):
            _pct_val = max(0.0, min(100.0, float(job_record.get("progress_percent") or 0.0)))
            if worker_is_live is False:
                st.warning(
                    "⚠️ **No Live Worker Running — Job is Stalled (Orphaned).** "
                    "Nothing is translating right now (likely interrupted by a server restart). "
                    "Click **Re-Launch Worker Now** to spawn a real worker from saved input, or **Stop & Clear Stalled Job**."
                )
                s1, s2, s3 = st.columns([1.6, 1.6, 1.6])
                with s1:
                    if callable(on_resume_paused_job):
                        if st.button(
                            "🔄 Re-Launch Worker Now",
                            type="primary",
                            width="stretch",
                            key=f"{key_prefix}_stalled_relaunch_{jid}",
                        ):
                            on_resume_paused_job(jid)
                            st.rerun()
                with s2:
                    if callable(on_stop_job):
                        if st.button(
                            "⏹️ Stop & Clear Stalled Job",
                            width="stretch",
                            key=f"{key_prefix}_stalled_stop_{jid}",
                        ):
                            on_stop_job(jid)
                            st.rerun()
                with s3:
                    st.caption(f"Job `{jid[:12]}` · `{_pct_val:.0f}%` · ⚠️ 0 live threads")
                return

            if hasattr(st, "progress"):
                st.progress(max(0.0, min(1.0, _pct_val / 100.0)))
            r1, r2, r3, r4 = st.columns([1.1, 1.3, 1.4, 1.4])
            with r1:
                if st_code in ("RUNNING", "RESUMING") and callable(on_pause_job):
                    if st.button("⏸️ Pause", width="stretch", key=f"{key_prefix}_live_pause_{jid}"):
                        on_pause_job(jid)
                        st.rerun()
            with r2:
                if callable(on_stop_job):
                    _stop_lbl = "⚡ Force Clear & Release" if st_code == "STOPPING" else "⏹️ Stop & Keep Pages"
                    if st.button(_stop_lbl, width="stretch", key=f"{key_prefix}_live_stop_{jid}"):
                        on_stop_job(jid)
                        st.rerun()
            with r3:
                if st.button(
                    "📺 Live Page Pipeline",
                    width="stretch",
                    key=f"{key_prefix}_live_jump_step2_{jid}",
                    help="Jump directly to Step 2 Multi-Lang Pipeline to watch page-by-page translation progress.",
                ):
                    st.session_state["active_bg_job_id"] = jid
                    st.session_state["pipeline_step"] = 2
                    st.rerun()
            with r4:
                _live_tag = "🟢 Live Worker Active" if worker_is_live is True else "🔄 Active"
                st.caption(f"{_live_tag} · `{jid[:12]}` · `{_pct_val:.0f}%`")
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
            _blocked_gate_key = f"{key_prefix}_publish_gate_blocked_{jid}"
            _prev_blocked_v = st.session_state.get(_blocked_gate_key)
            if isinstance(_prev_blocked_v, dict) and _prev_blocked_v.get("pending"):
                _show_running_gate_check(st, _blocked_gate_key, str(_prev_blocked_v.get("check") or ""))
            elif isinstance(_prev_blocked_v, dict) and _prev_blocked_v.get("can_publish"):
                st.success("The publishing checks passed. Press Approve to finish.")
            elif isinstance(_prev_blocked_v, dict) and not bool(_prev_blocked_v.get("can_publish", True)):
                _render_blocked_publish_gates(st, _prev_blocked_v)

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
                            if hasattr(st, "spinner"):
                                with st.spinner("Finalizing outcome and verifying G1–G10 publishing gates..."):
                                    gen = on_generate_final_artifacts(job_record, skip_polish) or {}
                            else:
                                gen = on_generate_final_artifacts(job_record, skip_polish) or {}
                            artifacts_meta.update(gen)
                        except Exception as _gen_exc:
                            if hasattr(st, "warning"):
                                st.warning(f"Finalizing used saved output ({type(_gen_exc).__name__}).")
                    try:
                        durable_store.approve_review_and_set_outcome(
                            jid,
                            approved_by=user_id,
                            skipped_ai_polish=skip_polish,
                            outcome_artifacts=artifacts_meta,
                            expected_user_id=user_id,
                            expected_tenant_id=tenant_id,
                        )
                        st.session_state.pop(_blocked_gate_key, None)
                        st.rerun()
                    except PublishGateBlockedError as _pg_err:
                        st.session_state[_blocked_gate_key] = _pg_err.verdict
                        if _pg_err.verdict.get("pending"):
                            st.rerun()
                        _render_blocked_publish_gates(st, _pg_err.verdict, error_text=str(_pg_err))
            with a2:
                if st.button(
                    "📝 Open Full Page Editing Studio",
                    width="stretch",
                    key=f"{key_prefix}_open_studio_{jid}",
                ):
                    if callable(on_open_in_studio):
                        try:
                            on_open_in_studio(job_record)
                        except Exception:
                            pass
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
            _ck_out = job_record.get("checkpoint_data") if isinstance(job_record.get("checkpoint_data"), dict) else {}
            _out_langs = [str(x).strip().lower() for x in (_ck_out.get("target_langs") or []) if str(x).strip()]
            for _rl_k in ((_ck_out.get("released_languages") or {}).keys() if isinstance(_ck_out.get("released_languages"), dict) else []):
                _rl_s = str(_rl_k).strip().lower()
                if _rl_s and _rl_s not in _out_langs:
                    _out_langs.append(_rl_s)
            _sel_out_lg = _out_langs[0] if _out_langs else ""
            if len(_out_langs) > 1 and hasattr(st, "selectbox"):
                from config.languages import SUPPORTED_LANGUAGES as _SUP_OUT_LGS
                _sel_out_lg = st.selectbox(
                    "🌐 Select Converted Language Edition to Preview & Download",
                    options=_out_langs,
                    format_func=lambda c: f"{_SUP_OUT_LGS[c].name} ({c.upper()})" if c in _SUP_OUT_LGS else c.upper(),
                    key=f"{key_prefix}_outcome_lang_{jid}",
                )
            _lang_suf = f"_{_sel_out_lg.upper()}" if len(_out_langs) > 1 and _sel_out_lg else ""
            _is_photo_job = bool(
                exact_bytes and str(exact_ext or "").lower() in (".jpg", ".jpeg", ".png")
            )

            if _is_photo_job and exact_bytes:
                st.markdown("#### 🖼️ Visual Photo Outcome — Original vs. Translated")
                if original_image_bytes:
                    pv1, pv2 = st.columns(2)
                    with pv1:
                        st.image(original_image_bytes, caption=f"Original Input ({fname})", width="stretch")
                    with pv2:
                        st.image(exact_bytes, caption=f"Translated Output ({exact_filename or stem + exact_ext})", width="stretch")
                else:
                    st.image(exact_bytes, caption=f"Translated Photo ({exact_filename or stem + exact_ext})", width="stretch")
            elif pdf_bytes:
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
                if _is_photo_job and exact_bytes:
                    st.download_button(
                        f"⬇️ Download Translated Photo ({exact_ext.upper().lstrip('.')})",
                        data=exact_bytes,
                        file_name=exact_filename or f"{stem}_TRANSLATED{exact_ext}",
                        mime=exact_mime or "image/jpeg",
                        type="primary",
                        width="stretch",
                        key=f"{key_prefix}_dl_photo_{jid}",
                    )
                elif exact_bytes and exact_ext and exact_ext not in (".pdf", ".docx"):
                    st.download_button(
                        f"⬇️ Download Final {exact_ext.upper().lstrip('.')}",
                        data=exact_bytes,
                        file_name=exact_filename or f"{stem}_FINAL{exact_ext}",
                        mime=exact_mime or "application/octet-stream",
                        type="primary",
                        width="stretch",
                        key=f"{key_prefix}_dl_exact_{jid}",
                    )
                elif pdf_bytes:
                    st.download_button(
                        f"⬇️ Download Final PDF ({_sel_out_lg.upper()})" if _lang_suf else "⬇️ Download Final PDF",
                        data=pdf_bytes,
                        file_name=exact_filename if (exact_ext == ".pdf" and exact_filename) else f"{stem}{_lang_suf}_FINAL.pdf",
                        mime="application/pdf",
                        type="primary",
                        width="stretch",
                        key=f"{key_prefix}_dl_pdf_{jid}{_lang_suf}",
                    )
                else:
                    st.caption("Final file will be ready once generated in Step 3.")
            with d2:
                if _is_photo_job and pdf_bytes:
                    st.download_button(
                        "⬇️ Download Photo-Embedded PDF",
                        data=pdf_bytes,
                        file_name=f"{stem}_PHOTO_FINAL.pdf",
                        mime="application/pdf",
                        width="stretch",
                        key=f"{key_prefix}_dl_photo_pdf_{jid}",
                    )
                elif docx_bytes:
                    st.download_button(
                        f"⬇️ Download Final DOCX ({_sel_out_lg.upper()})" if _lang_suf else "⬇️ Download Final DOCX",
                        data=docx_bytes,
                        file_name=f"{stem}{_lang_suf}_FINAL.docx",
                        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        width="stretch",
                        key=f"{key_prefix}_dl_docx_{jid}{_lang_suf}",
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
                    durable_store.close_job(jid, closed_by=user_id, expected_user_id=user_id, expected_tenant_id=tenant_id)
                    st.rerun()
            if b2 is not None:
                with b2:
                    if st.button(
                        "⚖️ Send Final Document to NyayaFlow Case",
                        width="stretch",
                        key=f"{key_prefix}_send_nf_{jid}",
                    ):
                        if callable(on_send_to_nyayaflow) and on_send_to_nyayaflow(job_record):
                            request_tab_navigation(
                                st.session_state,
                                "nyayaflow",
                                notice=f"Choose the case for `{fname}` below.",
                            )
                            st.rerun()
            with b3:
                if st.button(
                    "✏️ Back to Step 3 Edits",
                    width="stretch",
                    key=f"{key_prefix}_back_rev_{jid}",
                ):
                    durable_store.reopen_job_for_edits(jid, reopened_by=user_id, expected_user_id=user_id, expected_tenant_id=tenant_id)
                    st.rerun()
            return

        # Step 5: Closed & Archived Receipt
        if st_code == "CLOSED":
            _is_photo_closed = bool(
                exact_bytes and str(exact_ext or "").lower() in (".jpg", ".jpeg", ".png")
            )
            st.caption(
                f"Closed at `{job_record.get('closed_at') or job_record.get('updated_at', '')}` • "
                f"Downloads remain available anytime from Book Library / History."
            )
            if _is_photo_closed and exact_bytes:
                if original_image_bytes:
                    cp1, cp2 = st.columns(2)
                    with cp1:
                        st.image(original_image_bytes, caption=f"Original ({fname})", width="stretch")
                    with cp2:
                        st.image(exact_bytes, caption=f"Translated ({exact_filename or Path(fname).stem + exact_ext})", width="stretch")
                else:
                    st.image(exact_bytes, caption=f"Translated Photo ({exact_filename or Path(fname).stem + exact_ext})", width="stretch")
            r1, r2, r3 = st.columns([1.5, 1.5, 1.5])
            with r1:
                if _is_photo_closed and exact_bytes:
                    st.download_button(
                        f"⬇️ Download Translated Photo ({exact_ext.upper().lstrip('.')})",
                        data=exact_bytes,
                        file_name=exact_filename or f"{Path(fname).stem}_TRANSLATED{exact_ext}",
                        mime=exact_mime or "image/jpeg",
                        type="primary",
                        width="stretch",
                        key=f"{key_prefix}_closed_dl_photo_{jid}",
                    )
                elif pdf_bytes:
                    st.download_button(
                        "⬇️ Download Final PDF",
                        data=pdf_bytes,
                        file_name=f"{Path(fname).stem}_FINAL.pdf",
                        mime="application/pdf",
                        width="stretch",
                        key=f"{key_prefix}_closed_dl_pdf_{jid}",
                    )
                elif callable(on_generate_final_artifacts):
                    if st.button(
                        "⚡ Generate & Save to Book Library",
                        type="primary",
                        width="stretch",
                        key=f"{key_prefix}_closed_gen_pdf_{jid}",
                        help="Builds the final PDF from this job's saved pages and publishes it directly to Book Library for download.",
                    ):
                        try:
                            if hasattr(st, "spinner"):
                                with st.spinner("Preparing final document..."):
                                    _gen_res = on_generate_final_artifacts(job_record, True) or {}
                            else:
                                _gen_res = on_generate_final_artifacts(job_record, True) or {}
                            if isinstance(_gen_res, dict) and _gen_res.get("final_output_path"):
                                durable_store.update_job_progress(
                                    jid,
                                    checkpoint_data={"final_output_path": str(_gen_res["final_output_path"])},
                                    event_type="artifact",
                                    event_message=f"Linked final output: {_gen_res.get('filename') or Path(str(_gen_res['final_output_path'])).name}",
                                    expected_user_id=user_id,
                                    expected_tenant_id=tenant_id,
                                )
                        except Exception as _regen_exc:
                            if hasattr(st, "warning"):
                                st.warning(f"Could not regenerate artifact ({type(_regen_exc).__name__}).")
                        st.rerun()
                else:
                    if st.button(
                        "📚 Open Book Library →",
                        width="stretch",
                        key=f"{key_prefix}_closed_open_lib_{jid}",
                    ):
                        request_tab_navigation(st.session_state, "books")
                        st.rerun()
            with r2:
                if st.button(
                    "✏️ Reopen for Edits",
                    width="stretch",
                    key=f"{key_prefix}_reopen_{jid}",
                ):
                    durable_store.reopen_job_for_edits(jid, reopened_by=user_id, expected_user_id=user_id, expected_tenant_id=tenant_id)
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
