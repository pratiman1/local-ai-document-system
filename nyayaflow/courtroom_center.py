"""
nyayaflow/courtroom_center.py
-----------------------------
Module 1: Daily Courtroom Command Center (Lower Court to High Court).
  - Live queues: Today's Cases, Tomorrow's Cases, Date Awaited, Registry Defects Pending
  - CNR-based 16-char eCourts parser & pluggable import/sync adapter
  - State-specific High Court & District Court holiday calendars
  - VC / Hybrid hearing link validation & storage
  - One-click printable Daily Board PDF export (HarfBuzz PyMuPDF)

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import html as html_lib
import re
from datetime import date, timedelta
from typing import Any, Callable, Dict, List, Optional, Sequence
from urllib.parse import urlparse

import pymupdf

from nyayaflow.advocate_db import NyayaFlowDB, _iso_now

_CNR_RE = re.compile(r"^([A-Z]{2})([A-Z]{2})([0-9A-Z]{2})(\d{6})(\d{4})$")

STATE_CODE_MAP: Dict[str, str] = {
    "DL": "Delhi",
    "MH": "Maharashtra (Bombay HC)",
    "UP": "Uttar Pradesh (Allahabad HC)",
    "KA": "Karnataka",
    "TN": "Tamil Nadu (Madras HC)",
    "WB": "West Bengal (Calcutta HC)",
    "GJ": "Gujarat",
    "RJ": "Rajasthan",
    "PB": "Punjab & Haryana",
    "KL": "Kerala",
    "MP": "Madhya Pradesh",
    "BR": "Bihar (Patna HC)",
    "TS": "Telangana",
    "AP": "Andhra Pradesh",
}

# Fixed national + representative state HC/District court holidays (MM-DD -> Holiday Name)
_NATIONAL_COURT_HOLIDAYS: Dict[str, str] = {
    "01-26": "Republic Day",
    "08-15": "Independence Day",
    "10-02": "Mahatma Gandhi Jayanti",
    "12-25": "Christmas Day",
}

_STATE_SPECIFIC_HOLIDAYS: Dict[str, Dict[str, str]] = {
    "DL": {"03-14": "Holi", "10-20": "Diwali (Delhi Courts)", "11-05": "Guru Nanak Jayanti"},
    "MH": {"05-01": "Maharashtra Day", "08-27": "Ganesh Chaturthi", "10-20": "Diwali (Bombay HC)"},
    "UP": {"03-14": "Holi", "04-06": "Ram Navami", "10-20": "Diwali (Allahabad HC)"},
    "KA": {"11-01": "Kannada Rajyotsava", "10-01": "Mahanavami / Ayudha Puja"},
    "TN": {"01-14": "Pongal", "04-14": "Tamil New Year"},
    "WB": {"04-15": "Bengali New Year", "10-01": "Durga Puja Vacation"},
    "GJ": {"01-14": "Makar Sankranti / Uttarayan", "10-20": "Diwali"},
    "RJ": {"03-30": "Rajasthan Day", "10-20": "Diwali"},
}


def parse_cnr_number(cnr: str) -> Dict[str, Any]:
    """
    Parses a standard 16-character Indian eCourts CNR (e.g. `DLCT010012342025` or
    hyphenated `DL-CT-01-001234-2025`) into structured state/district/court/year fields.
    """
    cleaned = re.sub(r"[\s\-/]+", "", (cnr or "").strip().upper())
    m = _CNR_RE.match(cleaned)
    if not m:
        return {"valid": False, "cnr": cleaned, "error": "CNR must be 16 alphanumeric characters (e.g. DLCT010012342025)."}
    st_code, dist_code, court_code, serial_no, filing_year = m.groups()
    return {
        "valid": True,
        "cnr": cleaned,
        "state_code": st_code,
        "state_name": STATE_CODE_MAP.get(st_code, st_code),
        "district_code": dist_code,
        "court_complex_code": court_code,
        "serial_number": serial_no,
        "filing_year": int(filing_year),
        "court_level": "high_court" if dist_code == "HC" else "district",
    }


def validate_vc_link(url: str) -> str:
    """Validates VC/Hybrid hearing links (must be http/https URL or empty)."""
    raw = (url or "").strip()
    if not raw:
        return ""
    parsed = urlparse(raw)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError("VC/Hybrid hearing link must be a valid https:// or http:// URL.")
    return raw


def check_court_holiday(
    target_date: date,
    *,
    state_code: str = "DL",
    court_level: str = "district",
    custom_holidays: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Checks whether `target_date` is a Sunday, 2nd Saturday (District), or Court Holiday."""
    st_key = (state_code or "DL").strip().upper()
    mm_dd = target_date.strftime("%m-%d")
    iso = target_date.isoformat()

    if custom_holidays and iso in custom_holidays:
        return {"is_holiday": True, "reason": custom_holidays[iso], "date": iso}
    if target_date.weekday() == 6:
        return {"is_holiday": True, "reason": "Sunday (Court Closed)", "date": iso}
    if target_date.weekday() == 5 and court_level == "district" and 8 <= target_date.day <= 14:
        return {"is_holiday": True, "reason": "Second Saturday (District Court Closed)", "date": iso}
    if mm_dd in _NATIONAL_COURT_HOLIDAYS:
        return {"is_holiday": True, "reason": _NATIONAL_COURT_HOLIDAYS[mm_dd], "date": iso}
    state_map = _STATE_SPECIFIC_HOLIDAYS.get(st_key, {})
    if mm_dd in state_map:
        return {"is_holiday": True, "reason": state_map[mm_dd], "date": iso}
    return {"is_holiday": False, "reason": "Court Working Day", "date": iso}


def upsert_case(
    db: NyayaFlowDB,
    *,
    tenant_id: str,
    case_number: str,
    cnr_number: str = "",
    court_level: str = "district",
    state_code: str = "DL",
    court_name: str = "",
    bench_judge: str = "",
    party_petitioner: str = "",
    party_respondent: str = "",
    stage: str = "Notice / Appearance",
    next_date: str = "",
    date_awaited: bool = False,
    vc_link: str = "",
    strategy_notes: str = "",
    case_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Creates or updates a case strictly scoped to `tenant_id`."""
    clean_num = (case_number or "").strip()
    if not clean_num:
        raise ValueError("Case Number is required.")
    clean_vc = validate_vc_link(vc_link)
    clean_cnr = ""
    if cnr_number.strip():
        parsed = parse_cnr_number(cnr_number)
        if not parsed["valid"]:
            raise ValueError(parsed["error"])
        clean_cnr = parsed["cnr"]
        if not state_code:
            state_code = parsed["state_code"]

    now = _iso_now()
    cid = case_id or db.new_id("case")
    existing = db.fetch_one(
        "SELECT case_id FROM nf_cases WHERE case_id = ? AND tenant_id = ?",
        (cid, tenant_id),
    )
    if existing:
        db.execute_write(
            """
            UPDATE nf_cases
            SET cnr_number=?, case_number=?, court_level=?, state_code=?, court_name=?,
                bench_judge=?, party_petitioner=?, party_respondent=?, stage=?, next_date=?,
                date_awaited=?, vc_link=?, strategy_notes=?, updated_at=?
            WHERE case_id=? AND tenant_id=?
            """,
            (
                clean_cnr, clean_num, court_level, state_code.upper(), court_name.strip(),
                bench_judge.strip(), party_petitioner.strip(), party_respondent.strip(),
                stage.strip(), next_date.strip(), 1 if date_awaited else 0, clean_vc,
                strategy_notes.strip(), now, cid, tenant_id,
            ),
        )
    else:
        db.execute_write(
            """
            INSERT INTO nf_cases (
                case_id, tenant_id, cnr_number, case_number, court_level, state_code,
                court_name, bench_judge, party_petitioner, party_respondent, stage,
                next_date, date_awaited, vc_link, strategy_notes, status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)
            """,
            (
                cid, tenant_id, clean_cnr, clean_num, court_level, state_code.upper(),
                court_name.strip(), bench_judge.strip(), party_petitioner.strip(),
                party_respondent.strip(), stage.strip(), next_date.strip(),
                1 if date_awaited else 0, clean_vc, strategy_notes.strip(), now, now,
            ),
        )
    row = db.fetch_one("SELECT * FROM nf_cases WHERE case_id = ? AND tenant_id = ?", (cid, tenant_id))
    return row or {"case_id": cid}


def import_case_by_cnr(
    db: NyayaFlowDB,
    *,
    tenant_id: str,
    cnr_number: str,
    sync_adapter_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    CNR-based import/sync adapter: validates 16-char CNR, optionally fetches metadata from
    a pluggable eCourts sync adapter (offline-safe by default), and upserts into `nf_cases`.
    """
    parsed = parse_cnr_number(cnr_number)
    if not parsed["valid"]:
        raise ValueError(parsed["error"])

    remote = sync_adapter_fn(parsed["cnr"]) if sync_adapter_fn is not None else {}
    return upsert_case(
        db,
        tenant_id=tenant_id,
        cnr_number=parsed["cnr"],
        case_number=str(remote.get("case_number") or f"CNR-{parsed['serial_number']}/{parsed['filing_year']}"),
        court_level=str(remote.get("court_level") or parsed["court_level"]),
        state_code=str(remote.get("state_code") or parsed["state_code"]),
        court_name=str(remote.get("court_name") or f"{parsed['state_name']} Court ({parsed['district_code']}-{parsed['court_complex_code']})"),
        bench_judge=str(remote.get("bench_judge") or ""),
        party_petitioner=str(remote.get("party_petitioner") or "Petitioner"),
        party_respondent=str(remote.get("party_respondent") or "Respondent"),
        stage=str(remote.get("stage") or "Notice / Appearance"),
        next_date=str(remote.get("next_date") or ""),
        date_awaited=bool(remote.get("date_awaited", not bool(remote.get("next_date")))),
        vc_link=str(remote.get("vc_link") or ""),
    )


def add_registry_defect(
    db: NyayaFlowDB,
    *,
    tenant_id: str,
    case_id: str,
    defect_text: str,
    due_date: str = "",
    assigned_to: str = "clerk",
) -> Dict[str, Any]:
    did = db.new_id("def")
    now = _iso_now()
    db.execute_write(
        """
        INSERT INTO nf_registry_defects (
            defect_id, tenant_id, case_id, defect_text, status, due_date, assigned_to, updated_at
        ) VALUES (?, ?, ?, ?, 'pending', ?, ?, ?)
        """,
        (did, tenant_id, case_id, defect_text.strip(), due_date.strip(), assigned_to.strip(), now),
    )
    return db.fetch_one("SELECT * FROM nf_registry_defects WHERE defect_id=? AND tenant_id=?", (did, tenant_id)) or {}


def mark_defect_cured(
    db: NyayaFlowDB,
    *,
    tenant_id: str,
    defect_id: str,
    receipt_path: str = "",
) -> None:
    db.execute_write(
        "UPDATE nf_registry_defects SET status='cured', receipt_path=?, updated_at=? WHERE defect_id=? AND tenant_id=?",
        (receipt_path.strip(), _iso_now(), defect_id, tenant_id),
    )


def get_daily_courtroom_queues(
    db: NyayaFlowDB,
    *,
    tenant_id: str,
    reference_date: Optional[date] = None,
    redact_strategy: bool = False,
) -> Dict[str, Any]:
    """
    Returns the 4 Daily Courtroom Command Center queues:
      - `today_cases`
      - `tomorrow_cases`
      - `date_awaited`
      - `registry_defects_pending`
    """
    ref = reference_date or date.today()
    today_iso = ref.isoformat()
    tomorrow_iso = (ref + timedelta(days=1)).isoformat()

    all_cases = db.fetch_all(
        "SELECT * FROM nf_cases WHERE tenant_id = ? AND status = 'active' ORDER BY next_date ASC, case_number ASC",
        (tenant_id,),
    )
    for c in all_cases:
        if redact_strategy:
            c["strategy_notes"] = "[Restricted — Advocate Only]"
        elif int(c.get("is_sensitive_pin_locked") or 0):
            c["strategy_notes"] = "[PIN locked — unlock the matter to read]"

    today_cases = [c for c in all_cases if c.get("next_date") == today_iso]
    tomorrow_cases = [c for c in all_cases if c.get("next_date") == tomorrow_iso]
    date_awaited = [
        c for c in all_cases
        if int(c.get("date_awaited") or 0) == 1 or not str(c.get("next_date") or "").strip()
    ]
    defects = db.fetch_all(
        """
        SELECT d.*, c.case_number, c.court_name
        FROM nf_registry_defects d
        LEFT JOIN nf_cases c ON c.case_id = d.case_id AND c.tenant_id = d.tenant_id
        WHERE d.tenant_id = ? AND d.status = 'pending'
        ORDER BY d.due_date ASC, d.updated_at DESC
        """,
        (tenant_id,),
    )
    return {
        "reference_date": today_iso,
        "tomorrow_date": tomorrow_iso,
        "today_cases": today_cases,
        "tomorrow_cases": tomorrow_cases,
        "date_awaited": date_awaited,
        "registry_defects_pending": defects,
        "all_active_cases": all_cases,
    }


def generate_daily_board_pdf(
    cases: Sequence[Dict[str, Any]],
    *,
    board_date: str,
    advocate_name: str = "Advocate Chambers",
    include_strategy: bool = False,
) -> bytes:
    """Generates a 1-click printable courtroom Daily Board PDF via PyMuPDF."""
    rows_html: List[str] = []
    for idx, c in enumerate(cases, start=1):
        parties = f"{c.get('party_petitioner', '')} vs. {c.get('party_respondent', '')}".strip(" vs.")
        vc = str(c.get("vc_link") or "").strip()
        vc_cell = f"<br/><small>VC: {html_lib.escape(vc[:48])}</small>" if vc else ""
        strat_cell = (
            f"<br/><small><i>Note: {html_lib.escape(str(c.get('strategy_notes') or '')[:90])}</i></small>"
            if (include_strategy and c.get("strategy_notes"))
            else ""
        )
        rows_html.append(
            f"<tr>"
            f"<td>{idx}</td>"
            f"<td><b>{html_lib.escape(str(c.get('case_number', '')))}</b><br/>"
            f"<small>{html_lib.escape(str(c.get('cnr_number', '')))}</small></td>"
            f"<td>{html_lib.escape(parties)}{strat_cell}</td>"
            f"<td>{html_lib.escape(str(c.get('court_name', '')))}<br/>"
            f"<small>{html_lib.escape(str(c.get('bench_judge', '')))}</small></td>"
            f"<td>{html_lib.escape(str(c.get('stage', '')))}{vc_cell}</td>"
            f"</tr>"
        )

    if not rows_html:
        rows_html.append("<tr><td colspan='5' style='text-align:center;'>No matters listed on this Daily Board.</td></tr>")

    markup = (
        f"<div>"
        f"<h2 style='margin:0 0 4pt 0;color:#1e3a5f;'>DAILY COURTROOM BOARD — {html_lib.escape(board_date)}</h2>"
        f"<p style='margin:0 0 10pt 0;font-size:9pt;color:#475569;'>"
        f"Chambers: {html_lib.escape(advocate_name)} · Total Matters Listed: {len(cases)}</p>"
        f"<table style='width:100%;border-collapse:collapse;font-size:8.5pt;'>"
        f"<thead><tr style='background:#1e3a5f;color:#ffffff;'>"
        f"<th style='padding:4pt;border:1px solid #cbd5e1;'>#</th>"
        f"<th style='padding:4pt;border:1px solid #cbd5e1;'>Case No / CNR</th>"
        f"<th style='padding:4pt;border:1px solid #cbd5e1;'>Parties</th>"
        f"<th style='padding:4pt;border:1px solid #cbd5e1;'>Court / Bench</th>"
        f"<th style='padding:4pt;border:1px solid #cbd5e1;'>Stage / VC</th>"
        f"</tr></thead><tbody>{''.join(rows_html)}</tbody></table></div>"
    )
    css = (
        "body,div,table,td,th{font-family:sans-serif;color:#111827;}"
        "td{padding:4pt;border:1px solid #cbd5e1;vertical-align:top;}"
    )

    doc = pymupdf.open()
    try:
        page = doc.new_page(width=595.0, height=842.0)
        page.insert_htmlbox(pymupdf.Rect(32, 32, 563, 810), markup, css=css, scale_low=0.5)
        return doc.tobytes(deflate=True)
    finally:
        doc.close()
