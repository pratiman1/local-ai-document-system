"""
nyayaflow/mobile_clerk.py
-------------------------
Module 3: Mobile Courtroom Mode & Restricted Clerk (Munshi) Role.
  - Strict server-side RBAC for `clerk` (Munshi): allowed physical filing errands,
    defect curing, Talwana/Nakal receipt uploads & order photos; strictly forbidden
    from client fees/billing, legal strategy, judge notes, and PIN-locked matters.
  - Responsive, offline-capable One-Page Hearing Brief (HTML & PDF).
  - 30-Second Post-Hearing Quick Log (outcome, next date, notes, order photo) that
    triggers the AI I/O Loop (Local Ollama or deterministic offline action extractor).

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import html as html_lib
from datetime import date
from typing import Any, Callable, Dict, List, Optional, Tuple

import pymupdf

from nyayaflow.advocate_db import NyayaFlowDB, _iso_now

OUTCOME_PRESETS: Tuple[str, ...] = (
    "Adjourned — Next Date Given",
    "Arguments Heard — Part-Heard",
    "Order / Judgment Reserved",
    "Notice Issued to Opposite Party",
    "Interim Relief / Stay Granted",
    "Bail Granted",
    "Registry Defect Noted",
    "Matter Disposed",
)


def get_role_permissions(role: str) -> Dict[str, bool]:
    """
    Returns strict RBAC capability matrix for NyayaFlow AI.
    `clerk` (Munshi) is strictly blocked from fees, legal strategy, judge notes, and PIN vaults.
    """
    r = (role or "member").strip().lower()
    is_clerk = r in ("clerk", "munshi", "court_clerk")
    if r == "client":
        # A client only reads their own matters; every capability here belongs to the office.
        return {"role": r, **{name: False for name in get_role_permissions("member") if name != "role"}}
    return {
        "role": "clerk" if is_clerk else r,
        "can_view_daily_board": True,
        "can_cure_defects": True,
        "can_upload_receipts": True,
        "can_run_efiling_preflight": True,
        "can_log_hearing_quick": True,
        "can_view_fees_billing": not is_clerk,
        "can_view_legal_strategy": not is_clerk,
        "can_view_judge_notes": not is_clerk,
        "can_access_pin_locked": not is_clerk,
        "can_manage_dpdp_and_portal": not is_clerk,
        "can_manage_style_playbook": not is_clerk,
    }


def require_advocate_permission(role: str, capability: str) -> None:
    """Fail-closed server-side RBAC guard for sensitive advocate-only operations."""
    perms = get_role_permissions(role)
    if not perms.get(capability, False):
        raise PermissionError(
            f"Access denied: role '{perms['role']}' (Clerk/Munshi) is not permitted to access '{capability}'."
        )


def build_one_page_hearing_brief_html(
    case: Dict[str, Any],
    *,
    recent_hearings: Optional[List[Dict[str, Any]]] = None,
    watchdogs: Optional[List[Dict[str, Any]]] = None,
    role: str = "member",
) -> str:
    """
    Generates a responsive, offline-capable One-Page Hearing Brief HTML card for mobile
    courtroom use. Automatically redacts strategy notes for `clerk` (Munshi) users.
    """
    perms = get_role_permissions(role)
    parties = f"{case.get('party_petitioner', '')} vs. {case.get('party_respondent', '')}".strip(" vs.")
    vc = str(case.get("vc_link") or "").strip()
    vc_html = f"<p><b>VC Link:</b> <a href='{html_lib.escape(vc)}'>{html_lib.escape(vc)}</a></p>" if vc else ""

    strat_html = ""
    if perms["can_view_legal_strategy"] and not int(case.get("is_sensitive_pin_locked") or 0):
        strat_txt = str(case.get("strategy_notes") or "").strip()
        if strat_txt:
            strat_html = (
                f"<div style='background:#fefce8;border-left:4px solid #ca8a04;padding:8px 10px;margin:8px 0;'>"
                f"<b>Confidential Legal Strategy:</b><br/>{html_lib.escape(strat_txt)}</div>"
            )

    wd_items = ""
    for w in (watchdogs or [])[:5]:
        wd_items += (
            f"<li><b>{html_lib.escape(str(w.get('label') or w.get('statute_type')))}</b> — "
            f"Due: {html_lib.escape(str(w.get('due_date', '')))} ({html_lib.escape(str(w.get('urgency', '')))})</li>"
        )
    wd_block = f"<h4>Statutory Watchdogs</h4><ul>{wd_items}</ul>" if wd_items else ""

    hr_items = ""
    for h in (recent_hearings or [])[:3]:
        hr_items += (
            f"<li><b>{html_lib.escape(str(h.get('hearing_date', '')))}</b>: "
            f"{html_lib.escape(str(h.get('outcome', '')))} "
            f"(Next: {html_lib.escape(str(h.get('next_date', 'TBD')))})</li>"
        )
    hr_block = f"<h4>Recent Hearings</h4><ul>{hr_items}</ul>" if hr_items else ""

    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'/>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'/>"
        "<style>body{font-family:system-ui,-apple-system,sans-serif;max-width:680px;margin:12px auto;"
        "padding:14px;color:#0f172a;background:#ffffff;line-height:1.45;}"
        ".hdr{background:#1e3a5f;color:#fff;padding:12px 14px;border-radius:8px;}"
        ".meta{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:10px 0;font-size:13.5px;}"
        ".box{border:1px solid #cbd5e1;border-radius:6px;padding:8px;background:#f8fafc;}</style></head><body>"
        f"<div class='hdr'><h2 style='margin:0;'>{html_lib.escape(str(case.get('case_number', '')))}</h2>"
        f"<div style='font-size:13px;opacity:0.9;'>{html_lib.escape(parties)}</div></div>"
        f"<div class='meta'>"
        f"<div class='box'><b>Court / Bench</b><br/>{html_lib.escape(str(case.get('court_name', '')))}<br/>"
        f"<small>{html_lib.escape(str(case.get('bench_judge', '')))}</small></div>"
        f"<div class='box'><b>Next Date & Stage</b><br/>{html_lib.escape(str(case.get('next_date') or 'Date Awaited'))}<br/>"
        f"<small>{html_lib.escape(str(case.get('stage', '')))}</small></div></div>"
        f"{vc_html}{strat_html}{wd_block}{hr_block}"
        "</body></html>"
    )


def build_one_page_hearing_brief_pdf(brief_html: str) -> bytes:
    """Renders the One-Page Hearing Brief HTML into a compact 1-page offline PDF."""
    doc = pymupdf.open()
    try:
        page = doc.new_page(width=595.0, height=842.0)
        page.insert_htmlbox(pymupdf.Rect(28, 28, 567, 814), brief_html, scale_low=0.55)
        return doc.tobytes(deflate=True)
    finally:
        doc.close()


def _build_deterministic_ai_io_summary(outcome: str, next_date: str, notes: str) -> str:
    """Fast offline AI I/O Loop action-checklist generator (always works even if Ollama is offline)."""
    steps: List[str] = [f"Recorded Outcome: {outcome}"]
    if next_date:
        steps.append(f"Diary Updated: Next hearing locked for {next_date}.")
    else:
        steps.append("Diary Alert: Mark case as 'Date Awaited' and check eCourts daily cause-list.")
    low = f"{outcome} {notes}".lower()
    if "notice" in low:
        steps.append("Action: File Process Fee (Talwana) + Registered/Speed Post cover within 3 working days.")
    if "defect" in low:
        steps.append("Action: Assign Registry Defect curing to Clerk/Munshi immediately.")
    if "reserved" in low or "disposed" in low or "bail" in low:
        steps.append("Action: Apply for Certified Copy (Nakal) and log Nakal wait-day tracker.")
    if "written statement" in low or "reply" in low:
        steps.append("Action: Verify CPC / Commercial Court statutory Written Statement deadline watchdog.")
    steps.append("Client Comms: Send 1-tap WhatsApp hearing update to client.")
    return "\n".join(f"- {s}" for s in steps)


def log_post_hearing_quick(
    db: NyayaFlowDB,
    *,
    tenant_id: str,
    case_id: str,
    outcome: str,
    next_date: str = "",
    notes: str = "",
    order_photo_path: str = "",
    logged_by: str = "advocate",
    hearing_date: Optional[str] = None,
    ai_summary_fn: Optional[Callable[[str, str, str], str]] = None,
) -> Dict[str, Any]:
    """
    30-Second Post-Hearing Quick Log:
      1. Saves hearing record + optional order photo path.
      2. Triggers AI I/O Loop to generate structured next-action checklist.
      3. Automatically updates `nf_cases.next_date`, `date_awaited`, and `updated_at`.
    """
    case = db.fetch_one("SELECT * FROM nf_cases WHERE case_id=? AND tenant_id=?", (case_id, tenant_id))
    if not case:
        raise ValueError("Case not found for this workspace.")

    h_date = (hearing_date or date.today().isoformat()).strip()
    clean_outcome = (outcome or "Adjourned — Next Date Given").strip()
    clean_next = (next_date or "").strip()
    clean_notes = (notes or "").strip()

    if ai_summary_fn is not None:
        try:
            ai_summary = str(ai_summary_fn(clean_outcome, clean_next, clean_notes) or "").strip()
        except Exception:
            ai_summary = _build_deterministic_ai_io_summary(clean_outcome, clean_next, clean_notes)
    else:
        ai_summary = _build_deterministic_ai_io_summary(clean_outcome, clean_next, clean_notes)

    lid = db.new_id("hlog")
    now = _iso_now()
    db.execute_write(
        """
        INSERT INTO nf_hearing_logs (
            log_id, tenant_id, case_id, hearing_date, outcome, next_date, notes,
            order_photo_path, ai_action_summary, logged_by, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            lid, tenant_id, case_id, h_date, clean_outcome, clean_next, clean_notes,
            order_photo_path.strip(), ai_summary, logged_by.strip(), now,
        ),
    )

    # Update parent case diary automatically
    db.execute_write(
        """
        UPDATE nf_cases
        SET next_date=?, date_awaited=?, updated_at=?
        WHERE case_id=? AND tenant_id=?
        """,
        (clean_next, 0 if clean_next else 1, now, case_id, tenant_id),
    )

    return db.fetch_one("SELECT * FROM nf_hearing_logs WHERE log_id=? AND tenant_id=?", (lid, tenant_id)) or {}
