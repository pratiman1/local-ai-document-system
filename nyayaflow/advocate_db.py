"""
nyayaflow/db.py
---------------
Tenant-isolated SQLite WAL persistence layer for NyayaFlow AI Solo Advocate modules.
Every table and query is strictly scoped by `tenant_id`.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class NyayaFlowDB:
    """Tenant-isolated SQLite WAL store for Solo Advocate Daily-Driver practice management."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        if db_path is None:
            db_path = Path(__file__).resolve().parents[1] / "storage" / "nyayaflow_advocate.db"
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=10000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS nf_cases (
                    case_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    cnr_number TEXT NOT NULL DEFAULT '',
                    case_number TEXT NOT NULL,
                    court_level TEXT NOT NULL DEFAULT 'district',
                    state_code TEXT NOT NULL DEFAULT 'DL',
                    court_name TEXT NOT NULL DEFAULT '',
                    bench_judge TEXT NOT NULL DEFAULT '',
                    party_petitioner TEXT NOT NULL DEFAULT '',
                    party_respondent TEXT NOT NULL DEFAULT '',
                    stage TEXT NOT NULL DEFAULT 'Notice / Appearance',
                    next_date TEXT NOT NULL DEFAULT '',
                    date_awaited INTEGER NOT NULL DEFAULT 0,
                    vc_link TEXT NOT NULL DEFAULT '',
                    strategy_notes TEXT NOT NULL DEFAULT '',
                    is_sensitive_pin_locked INTEGER NOT NULL DEFAULT 0,
                    pin_hash TEXT NOT NULL DEFAULT '',
                    pin_salt TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_nf_cases_tenant_date
                    ON nf_cases (tenant_id, next_date, status);

                CREATE TABLE IF NOT EXISTS nf_hearing_logs (
                    log_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    case_id TEXT NOT NULL,
                    hearing_date TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    next_date TEXT NOT NULL DEFAULT '',
                    notes TEXT NOT NULL DEFAULT '',
                    order_photo_path TEXT NOT NULL DEFAULT '',
                    ai_action_summary TEXT NOT NULL DEFAULT '',
                    logged_by TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_nf_hearings_tenant_case
                    ON nf_hearing_logs (tenant_id, case_id, hearing_date);

                CREATE TABLE IF NOT EXISTS nf_registry_defects (
                    defect_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    case_id TEXT NOT NULL,
                    defect_text TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    due_date TEXT NOT NULL DEFAULT '',
                    receipt_path TEXT NOT NULL DEFAULT '',
                    assigned_to TEXT NOT NULL DEFAULT 'clerk',
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_nf_defects_tenant_status
                    ON nf_registry_defects (tenant_id, status);

                CREATE TABLE IF NOT EXISTS nf_efiling_trackers (
                    tracker_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    case_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    applied_date TEXT NOT NULL,
                    expected_date TEXT NOT NULL DEFAULT '',
                    fee_amount REAL NOT NULL DEFAULT 0.0,
                    status TEXT NOT NULL DEFAULT 'pending',
                    receipt_path TEXT NOT NULL DEFAULT '',
                    notes TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_nf_efiling_tenant
                    ON nf_efiling_trackers (tenant_id, kind, status);

                CREATE TABLE IF NOT EXISTS nf_watchdogs (
                    watchdog_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    case_id TEXT NOT NULL,
                    statute_type TEXT NOT NULL,
                    trigger_date TEXT NOT NULL,
                    due_date TEXT NOT NULL,
                    label TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_nf_watchdogs_tenant_due
                    ON nf_watchdogs (tenant_id, status, due_date);

                CREATE TABLE IF NOT EXISTS nf_invoices (
                    invoice_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    invoice_number TEXT NOT NULL,
                    case_id TEXT NOT NULL DEFAULT '',
                    client_name TEXT NOT NULL,
                    client_type TEXT NOT NULL DEFAULT 'individual',
                    billing_mode TEXT NOT NULL DEFAULT 'appearance',
                    sac_code TEXT NOT NULL DEFAULT '998212',
                    professional_fee REAL NOT NULL DEFAULT 0.0,
                    disbursements_total REAL NOT NULL DEFAULT 0.0,
                    gst_treatment TEXT NOT NULL DEFAULT 'exempt_individual',
                    gst_rcm_rate REAL NOT NULL DEFAULT 0.0,
                    gst_rcm_amount REAL NOT NULL DEFAULT 0.0,
                    tds_rate REAL NOT NULL DEFAULT 0.0,
                    tds_amount REAL NOT NULL DEFAULT 0.0,
                    net_payable REAL NOT NULL DEFAULT 0.0,
                    line_items_json TEXT NOT NULL DEFAULT '[]',
                    disbursements_json TEXT NOT NULL DEFAULT '[]',
                    status TEXT NOT NULL DEFAULT 'issued',
                    issued_date TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_nf_invoices_tenant
                    ON nf_invoices (tenant_id, issued_date);

                CREATE TABLE IF NOT EXISTS nf_legal_notices (
                    notice_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    recipient_name TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    dispatch_date TEXT NOT NULL,
                    speed_post_tracking TEXT NOT NULL DEFAULT '',
                    reply_deadline TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'dispatched',
                    converted_case_id TEXT NOT NULL DEFAULT '',
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_nf_notices_tenant
                    ON nf_legal_notices (tenant_id, status, reply_deadline);

                CREATE TABLE IF NOT EXISTS nf_dpdp_consents (
                    consent_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    client_name TEXT NOT NULL,
                    purpose TEXT NOT NULL,
                    consent_method TEXT NOT NULL DEFAULT 'written_vakalatnama',
                    granted_at TEXT NOT NULL,
                    revoked_at TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS nf_judge_notes (
                    note_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    judge_name TEXT NOT NULL,
                    court_name TEXT NOT NULL DEFAULT '',
                    note_text TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS nf_style_playbooks (
                    playbook_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    sample_excerpt TEXT NOT NULL,
                    style_rules TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS nf_client_portal_tokens (
                    token TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    case_id TEXT NOT NULL,
                    client_name TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1
                );
                """
            )

    @staticmethod
    def new_id(prefix: str) -> str:
        return f"{prefix}_{uuid.uuid4().hex[:12]}"

    def execute_write(self, sql: str, params: tuple = ()) -> None:
        with self._connect() as conn:
            conn.execute(sql, params)

    def fetch_all(self, sql: str, params: tuple = ()) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def fetch_one(self, sql: str, params: tuple = ()) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(sql, params).fetchone()
            return dict(row) if row is not None else None
