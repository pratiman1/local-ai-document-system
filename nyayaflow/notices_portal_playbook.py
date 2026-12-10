"""
nyayaflow/notices_portal_playbook.py
------------------------------------
Module 7: Pre-Litigation Notice Tracker, Client Status Portal, WhatsApp Templates,
DPDP Consent Audit Log, PIN-Locked Sensitive Matters, Private Judge/Bench Notes,
and Chamber Style Playbook.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import date, timedelta
from typing import Any, Dict, List, Optional
from urllib.parse import quote

from nyayaflow.courtroom_center import upsert_case
from nyayaflow.advocate_db import NyayaFlowDB, _iso_now
from nyayaflow.mobile_clerk import require_advocate_permission


# ------------------------------------------------------------------
# 1. Pre-Litigation Legal Notice Ledger + 1-Click Convert to Case
# ------------------------------------------------------------------

def add_legal_notice(
    db: NyayaFlowDB,
    *,
    tenant_id: str,
    recipient_name: str,
    subject: str,
    dispatch_date: str,
    speed_post_tracking: str = "",
    reply_window_days: int = 15,
    notes: str = "",
) -> Dict[str, Any]:
    disp = date.fromisoformat(dispatch_date.strip())
    deadline = (disp + timedelta(days=max(1, int(reply_window_days)))).isoformat()
    nid = db.new_id("ntc")
    now = _iso_now()
    db.execute_write(
        """
        INSERT INTO nf_legal_notices (
            notice_id, tenant_id, recipient_name, subject, dispatch_date,
            speed_post_tracking, reply_deadline, status, notes, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, 'dispatched', ?, ?)
        """,
        (
            nid, tenant_id, recipient_name.strip(), subject.strip(),
            disp.isoformat(), speed_post_tracking.strip(), deadline, notes.strip(), now,
        ),
    )
    return db.fetch_one("SELECT * FROM nf_legal_notices WHERE notice_id=? AND tenant_id=?", (nid, tenant_id)) or {}


def convert_notice_to_case(
    db: NyayaFlowDB,
    *,
    tenant_id: str,
    notice_id: str,
    case_number: str,
    court_name: str = "",
    state_code: str = "DL",
    petitioner_name: str = "Client",
) -> Dict[str, Any]:
    """One-click converts a pre-litigation Legal Notice into a tracked Court Case."""
    notice = db.fetch_one(
        "SELECT * FROM nf_legal_notices WHERE notice_id=? AND tenant_id=?",
        (notice_id, tenant_id),
    )
    if not notice:
        raise ValueError("Legal notice not found.")
    case = upsert_case(
        db,
        tenant_id=tenant_id,
        case_number=case_number,
        court_name=court_name,
        state_code=state_code,
        party_petitioner=petitioner_name,
        party_respondent=str(notice.get("recipient_name") or "Opposite Party"),
        stage=f"Fresh Filing (from Notice: {notice.get('subject', '')[:40]})",
        date_awaited=True,
    )
    db.execute_write(
        "UPDATE nf_legal_notices SET status='converted', converted_case_id=? WHERE notice_id=? AND tenant_id=?",
        (case["case_id"], notice_id, tenant_id),
    )
    return case


def list_legal_notices(
    db: NyayaFlowDB,
    *,
    tenant_id: str,
    reference_date: Optional[date] = None,
) -> List[Dict[str, Any]]:
    ref = reference_date or date.today()
    rows = db.fetch_all(
        "SELECT * FROM nf_legal_notices WHERE tenant_id=? ORDER BY reply_deadline ASC",
        (tenant_id,),
    )
    for r in rows:
        try:
            dl = date.fromisoformat(str(r.get("reply_deadline") or ""))
            r["days_to_reply"] = (dl - ref).days
        except ValueError:
            r["days_to_reply"] = 0
    return rows


# ------------------------------------------------------------------
# 2. Read-Only Client Status Portal & One-Tap WhatsApp Templates
# ------------------------------------------------------------------

def create_client_portal_token(
    db: NyayaFlowDB,
    *,
    tenant_id: str,
    actor_role: str,
    case_id: str,
    client_name: str = "",
) -> str:
    require_advocate_permission(actor_role, "can_manage_dpdp_and_portal")
    case = db.fetch_one("SELECT case_id FROM nf_cases WHERE case_id=? AND tenant_id=?", (case_id, tenant_id))
    if not case:
        raise ValueError("Case not found for this workspace.")
    tok = secrets.token_urlsafe(24)
    db.execute_write(
        """
        INSERT INTO nf_client_portal_tokens (token, tenant_id, case_id, client_name, created_at, is_active)
        VALUES (?, ?, ?, ?, ?, 1)
        """,
        (tok, tenant_id, case_id, client_name.strip(), _iso_now()),
    )
    return tok


def get_client_portal_status(db: NyayaFlowDB, token: str) -> Optional[Dict[str, Any]]:
    """
    Read-only Client Status Portal lookup: returns ONLY public case progress fields.
    Strictly redacts legal strategy, judge notes, PIN-locked secrets, and fee details.
    """
    rec = db.fetch_one(
        "SELECT * FROM nf_client_portal_tokens WHERE token=? AND is_active=1",
        (str(token or "").strip(),),
    )
    if not rec:
        return None
    case = db.fetch_one(
        "SELECT case_number, cnr_number, court_name, stage, next_date, date_awaited, status "
        "FROM nf_cases WHERE case_id=? AND tenant_id=?",
        (rec["case_id"], rec["tenant_id"]),
    )
    if not case:
        return None
    hearings = db.fetch_all(
        "SELECT hearing_date, outcome, next_date FROM nf_hearing_logs "
        "WHERE case_id=? AND tenant_id=? ORDER BY hearing_date DESC LIMIT 5",
        (rec["case_id"], rec["tenant_id"]),
    )
    return {
        "client_name": rec.get("client_name") or "Valued Client",
        "case_number": case["case_number"],
        "cnr_number": case["cnr_number"],
        "court_name": case["court_name"],
        "stage": case["stage"],
        "next_date": case["next_date"] or "Date Awaited",
        "status": case["status"],
        "recent_updates": hearings,
    }


def build_whatsapp_hearing_update(
    *,
    client_name: str,
    case_number: str,
    court_name: str,
    outcome: str,
    next_date: str,
    language: str = "eng",
    phone_e164: str = "",
) -> Dict[str, str]:
    """Generates 1-tap WhatsApp hearing update text + `https://wa.me/` deep link."""
    nxt = next_date.strip() or "Date Awaited (will inform once updated on eCourts)"
    if (language or "eng").strip().lower() == "hin":
        msg = (
            f"नमस्ते {client_name} जी,\n"
            f"आपके प्रकरण ({case_number}, {court_name}) की आज की सुनवाई का विवरण:\n"
            f"• स्थिति: {outcome}\n"
            f"• अगली तारीख: {nxt}\n"
            f"धन्यवाद — अधिवक्ता कार्यालय।"
        )
    else:
        msg = (
            f"Dear {client_name},\n"
            f"Hearing Update for {case_number} ({court_name}):\n"
            f"• Today's Proceeding: {outcome}\n"
            f"• Next Date: {nxt}\n"
            f"Regards — Advocate Chambers."
        )
    clean_phone = "".join(ch for ch in (phone_e164 or "") if ch.isdigit())
    wa_url = f"https://wa.me/{clean_phone}?text={quote(msg)}" if clean_phone else f"https://wa.me/?text={quote(msg)}"
    return {"message": msg, "whatsapp_url": wa_url}


# ------------------------------------------------------------------
# 3. DPDP Consent Log, PBKDF2 PIN-Locked Matters & Private Judge Notes
# ------------------------------------------------------------------

def log_dpdp_consent(
    db: NyayaFlowDB,
    *,
    tenant_id: str,
    actor_role: str,
    client_name: str,
    purpose: str,
    consent_method: str = "written_vakalatnama",
) -> Dict[str, Any]:
    require_advocate_permission(actor_role, "can_manage_dpdp_and_portal")
    cid = db.new_id("dpdp")
    db.execute_write(
        """
        INSERT INTO nf_dpdp_consents (consent_id, tenant_id, client_name, purpose, consent_method, granted_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (cid, tenant_id, client_name.strip(), purpose.strip(), consent_method.strip(), _iso_now()),
    )
    return db.fetch_one("SELECT * FROM nf_dpdp_consents WHERE consent_id=? AND tenant_id=?", (cid, tenant_id)) or {}


def lock_case_with_pin(
    db: NyayaFlowDB,
    *,
    tenant_id: str,
    actor_role: str,
    case_id: str,
    pin: str,
) -> None:
    """Locks a sensitive matter using salted PBKDF2-HMAC-SHA256 (never stores plaintext PIN)."""
    require_advocate_permission(actor_role, "can_access_pin_locked")
    clean_pin = str(pin or "").strip()
    if len(clean_pin) < 4:
        raise ValueError("PIN must be at least 4 characters.")
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", clean_pin.encode("utf-8"), salt.encode("utf-8"), 120000).hex()
    db.execute_write(
        """
        UPDATE nf_cases
        SET is_sensitive_pin_locked=1, pin_hash=?, pin_salt=?, updated_at=?
        WHERE case_id=? AND tenant_id=?
        """,
        (dk, salt, _iso_now(), case_id, tenant_id),
    )


def verify_case_pin(
    db: NyayaFlowDB,
    *,
    tenant_id: str,
    actor_role: str,
    case_id: str,
    pin: str,
) -> bool:
    require_advocate_permission(actor_role, "can_access_pin_locked")
    row = db.fetch_one(
        "SELECT is_sensitive_pin_locked, pin_hash, pin_salt FROM nf_cases WHERE case_id=? AND tenant_id=?",
        (case_id, tenant_id),
    )
    if not row or not int(row.get("is_sensitive_pin_locked") or 0):
        return True
    salt = str(row.get("pin_salt") or "")
    expected = str(row.get("pin_hash") or "")
    if not salt or not expected:
        return False
    cand = hashlib.pbkdf2_hmac("sha256", str(pin or "").strip().encode("utf-8"), salt.encode("utf-8"), 120000).hex()
    return hmac.compare_digest(cand, expected)


def save_judge_note(
    db: NyayaFlowDB,
    *,
    tenant_id: str,
    actor_role: str,
    judge_name: str,
    court_name: str,
    note_text: str,
) -> Dict[str, Any]:
    require_advocate_permission(actor_role, "can_view_judge_notes")
    nid = db.new_id("jn")
    db.execute_write(
        """
        INSERT INTO nf_judge_notes (note_id, tenant_id, judge_name, court_name, note_text, updated_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (nid, tenant_id, judge_name.strip(), court_name.strip(), note_text.strip(), _iso_now()),
    )
    return db.fetch_one("SELECT * FROM nf_judge_notes WHERE note_id=? AND tenant_id=?", (nid, tenant_id)) or {}


def list_judge_notes(db: NyayaFlowDB, *, tenant_id: str, actor_role: str) -> List[Dict[str, Any]]:
    require_advocate_permission(actor_role, "can_view_judge_notes")
    return db.fetch_all(
        "SELECT * FROM nf_judge_notes WHERE tenant_id=? ORDER BY updated_at DESC",
        (tenant_id,),
    )


# ------------------------------------------------------------------
# 4. Chamber Style Playbook (Personal Writing Style Grounding)
# ------------------------------------------------------------------

def save_style_playbook(
    db: NyayaFlowDB,
    *,
    tenant_id: str,
    actor_role: str,
    title: str,
    sample_text: str,
    style_rules: str = "",
) -> Dict[str, Any]:
    require_advocate_permission(actor_role, "can_manage_style_playbook")
    pid = db.new_id("pb")
    excerpt = str(sample_text or "").strip()[:4000]
    db.execute_write(
        """
        INSERT INTO nf_style_playbooks (playbook_id, tenant_id, title, sample_excerpt, style_rules, updated_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (pid, tenant_id, title.strip(), excerpt, style_rules.strip(), _iso_now()),
    )
    return db.fetch_one("SELECT * FROM nf_style_playbooks WHERE playbook_id=? AND tenant_id=?", (pid, tenant_id)) or {}


def build_chamber_style_prompt_block(
    db: NyayaFlowDB,
    *,
    tenant_id: str,
    actor_role: str,
    max_chars: int = 900,
) -> str:
    """Formats the advocate's uploaded Chamber Style Playbook into a compact LLM grounding prompt."""
    require_advocate_permission(actor_role, "can_manage_style_playbook")
    rows = db.fetch_all(
        "SELECT title, style_rules, sample_excerpt FROM nf_style_playbooks WHERE tenant_id=? ORDER BY updated_at DESC LIMIT 3",
        (tenant_id,),
    )
    if not rows:
        return ""
    parts = ["Match the Advocate's Personal Chamber Drafting Style:"]
    for r in rows:
        parts.append(f"- Playbook '{r['title']}': {r['style_rules'] or r['sample_excerpt'][:220]}")
    block = "\n".join(parts)
    return block[: max_chars - 3].rstrip() + "..." if len(block) > max_chars else block
