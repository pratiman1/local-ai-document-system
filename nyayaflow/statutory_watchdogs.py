"""
nyayaflow/statutory_watchdogs.py
--------------------------------
Module 5: Indian Statutory Deadline Watchdogs.
  - BNSS Section 187 Default Bail (60 days / 90 days from first remand/custody)
  - NI Act Section 138 Cascade (30d demand notice -> 15d payment grace -> 30d complaint filing)
  - CPC / Commercial Courts Act Written Statement limits (30d / 90d / 120d mandatory forfeiture)
  - CPC Section 148A Caveat Expiry (90 days from lodging date)

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Dict, List, Optional

from nyayaflow.advocate_db import NyayaFlowDB, _iso_now

STATUTE_WATCHDOG_SPECS: Dict[str, Dict[str, Any]] = {
    "bnss_187_60": {
        "title": "BNSS s.187 Default Bail (60 Days)",
        "days": 60,
        "description": "Default bail right accrues if chargesheet is not filed within 60 days of custody.",
    },
    "bnss_187_90": {
        "title": "BNSS s.187 Default Bail (90 Days)",
        "days": 90,
        "description": "Default bail right accrues if chargesheet is not filed within 90 days (offences >=10 yrs/life/death).",
    },
    "ni_138_notice": {
        "title": "NI Act s.138(b) Demand Notice (30 Days)",
        "days": 30,
        "description": "Statutory demand notice must be issued within 30 days of cheque return memo.",
    },
    "ni_138_grace": {
        "title": "NI Act s.138(c) Drawer Payment Grace (15 Days)",
        "days": 15,
        "description": "Cause of action arises only after expiry of 15 days from notice receipt by drawer.",
    },
    "ni_138_complaint": {
        "title": "NI Act s.142(b) Complaint Filing Window (30 Days)",
        "days": 30,
        "description": "Criminal complaint must be filed within 30 days after the 15-day grace period expires.",
    },
    "cpc_ws_30": {
        "title": "CPC Order VIII Rule 1 Written Statement (30 Days)",
        "days": 30,
        "description": "Initial statutory window for filing Written Statement from summons service.",
    },
    "cpc_ws_90": {
        "title": "CPC Order VIII Rule 1 Extended WS (90 Days)",
        "days": 90,
        "description": "Maximum extended period for civil Written Statement with court leave.",
    },
    "comm_ws_120": {
        "title": "Commercial Courts Act WS Forfeiture (120 Days)",
        "days": 120,
        "description": "Mandatory outer limit (SCG Contracts): right to file Written Statement is forfeited after 120 days.",
    },
    "cpc_148a_caveat": {
        "title": "CPC s.148A Caveat Expiry (90 Days)",
        "days": 90,
        "description": "Caveat remains in force for 90 days from lodging date; renew before expiry.",
    },
}


def compute_statutory_deadline(
    statute_type: str,
    trigger_date: date,
    *,
    reference_date: Optional[date] = None,
) -> Dict[str, Any]:
    """Deterministically computes statutory due date, days remaining, and urgency badge."""
    spec = STATUTE_WATCHDOG_SPECS.get(statute_type)
    if not spec:
        raise ValueError(f"Unknown statute_type '{statute_type}'. Choose from {sorted(STATUTE_WATCHDOG_SPECS.keys())}.")
    ref = reference_date or date.today()
    days_span = int(spec["days"])
    due_d = trigger_date + timedelta(days=days_span)
    days_left = (due_d - ref).days

    if days_left < 0:
        urgency = "EXPIRED"
    elif days_left <= 5:
        urgency = "CRITICAL"
    elif days_left <= 15:
        urgency = "WARNING"
    else:
        urgency = "SAFE"

    return {
        "statute_type": statute_type,
        "title": spec["title"],
        "description": spec["description"],
        "trigger_date": trigger_date.isoformat(),
        "due_date": due_d.isoformat(),
        "statutory_days": days_span,
        "days_remaining": days_left,
        "urgency": urgency,
    }


def compute_ni_138_cascade(
    cheque_return_date: date,
    *,
    notice_receipt_date: Optional[date] = None,
    reference_date: Optional[date] = None,
) -> Dict[str, Any]:
    """Computes the full 3-stage NI Act Section 138 statutory timeline."""
    ref = reference_date or date.today()
    notice_due = cheque_return_date + timedelta(days=30)
    res: Dict[str, Any] = {
        "cheque_return_date": cheque_return_date.isoformat(),
        "notice_deadline": notice_due.isoformat(),
        "notice_days_left": (notice_due - ref).days,
    }
    if notice_receipt_date is not None:
        grace_end = notice_receipt_date + timedelta(days=15)
        complaint_due = grace_end + timedelta(days=30)
        res["notice_receipt_date"] = notice_receipt_date.isoformat()
        res["grace_period_ends"] = grace_end.isoformat()
        res["complaint_deadline"] = complaint_due.isoformat()
        res["complaint_days_left"] = (complaint_due - ref).days
    return res


def add_watchdog(
    db: NyayaFlowDB,
    *,
    tenant_id: str,
    case_id: str,
    statute_type: str,
    trigger_date_iso: str,
    label: str = "",
) -> Dict[str, Any]:
    trig = date.fromisoformat(trigger_date_iso.strip())
    calc = compute_statutory_deadline(statute_type, trig)
    wid = db.new_id("wd")
    now = _iso_now()
    db.execute_write(
        """
        INSERT INTO nf_watchdogs (
            watchdog_id, tenant_id, case_id, statute_type, trigger_date, due_date, label, status, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?)
        """,
        (
            wid, tenant_id, case_id, statute_type, calc["trigger_date"],
            calc["due_date"], label.strip() or calc["title"], now,
        ),
    )
    row = db.fetch_one("SELECT * FROM nf_watchdogs WHERE watchdog_id=? AND tenant_id=?", (wid, tenant_id)) or {}
    row.update({"days_remaining": calc["days_remaining"], "urgency": calc["urgency"]})
    return row


def list_active_watchdogs(
    db: NyayaFlowDB,
    *,
    tenant_id: str,
    reference_date: Optional[date] = None,
) -> List[Dict[str, Any]]:
    """Lists all active statutory watchdogs sorted by soonest deadline first."""
    ref = reference_date or date.today()
    rows = db.fetch_all(
        """
        SELECT w.*, c.case_number, c.court_name
        FROM nf_watchdogs w
        LEFT JOIN nf_cases c ON c.case_id = w.case_id AND c.tenant_id = w.tenant_id
        WHERE w.tenant_id = ? AND w.status = 'active'
        ORDER BY w.due_date ASC
        """,
        (tenant_id,),
    )
    for r in rows:
        try:
            due_d = date.fromisoformat(str(r.get("due_date") or ""))
            days_left = (due_d - ref).days
        except ValueError:
            days_left = 0
        r["days_remaining"] = days_left
        if days_left < 0:
            r["urgency"] = "EXPIRED"
        elif days_left <= 5:
            r["urgency"] = "CRITICAL"
        elif days_left <= 15:
            r["urgency"] = "WARNING"
        else:
            r["urgency"] = "SAFE"
    return rows
