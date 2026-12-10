"""
nyayaflow/db.py
---------------
Tenant-Isolated SQLite WAL + FTS5 Relational Repository for NyayaFlow AI.
Uses clean ANSI-parameterized SQL inside repository methods so scaling to
PostgreSQL 16 + pgvector (`schema_postgres.sql`) via `NYAYAFLOW_DATABASE_URL`
requires zero changes to business logic or UI.

Tables:
- nf_matters, nf_court_proceedings, nf_parties, nf_counsels, nf_user_roles,
  nf_evidence_documents (+ FTS5), nf_chronology_events, nf_jurisdiction_analyses,
  nf_draft_documents, nf_hearings, nf_loop_iterations, nf_audit_logs.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from nyayaflow.models import ApprovalStatus, CourtTier, LifecycleStage


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _uid(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


class NyayaFlowDB:
    """Thread-safe, tenant-scoped SQLite WAL repository for NyayaFlow AI."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._fts5_enabled = False
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=20.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS nf_matters (
                    matter_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    case_category TEXT NOT NULL,
                    client_name TEXT NOT NULL,
                    opposite_party TEXT NOT NULL,
                    state TEXT DEFAULT 'Delhi',
                    city_district TEXT DEFAULT '',
                    suit_value_inr REAL DEFAULT 0.0,
                    cause_of_action_date TEXT DEFAULT '',
                    fir_date TEXT DEFAULT '',
                    against_government INTEGER DEFAULT 0,
                    urgent_interim_relief INTEGER DEFAULT 0,
                    fact_summary TEXT DEFAULT '',
                    applicable_statutes_json TEXT DEFAULT '[]',
                    status TEXT DEFAULT 'ACTIVE',
                    owner_user_id TEXT DEFAULT '',
                    client_user_id TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS nf_court_proceedings (
                    proceeding_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    matter_id TEXT NOT NULL,
                    parent_proceeding_id TEXT DEFAULT '',
                    court_tier TEXT NOT NULL,
                    court_forum TEXT NOT NULL,
                    case_number TEXT DEFAULT '',
                    diary_number TEXT DEFAULT '',
                    current_stage TEXT NOT NULL,
                    next_hearing_date TEXT DEFAULT '',
                    judge_bench TEXT DEFAULT '',
                    impugned_order_summary TEXT DEFAULT '',
                    status TEXT DEFAULT 'ACTIVE',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (matter_id) REFERENCES nf_matters(matter_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS nf_parties (
                    party_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    matter_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    role TEXT NOT NULL,
                    party_type TEXT DEFAULT 'Individual',
                    contact_info TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (matter_id) REFERENCES nf_matters(matter_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS nf_counsels (
                    counsel_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    matter_id TEXT NOT NULL,
                    advocate_name TEXT NOT NULL,
                    legal_role TEXT NOT NULL,
                    enrollment_no TEXT DEFAULT '',
                    fee_terms TEXT DEFAULT '',
                    vakalatnama_status TEXT DEFAULT 'Pending Execution',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (matter_id) REFERENCES nf_matters(matter_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS nf_user_roles (
                    tenant_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    display_name TEXT DEFAULT '',
                    legal_role TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (tenant_id, user_id)
                );

                CREATE TABLE IF NOT EXISTS nf_evidence_documents (
                    doc_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    matter_id TEXT NOT NULL,
                    proceeding_id TEXT DEFAULT '',
                    title TEXT NOT NULL,
                    doc_role TEXT DEFAULT 'Evidence',
                    annexure_label TEXT DEFAULT '',
                    source_filename TEXT DEFAULT '',
                    source_lang TEXT DEFAULT 'eng',
                    target_lang TEXT DEFAULT 'eng',
                    page_count INTEGER DEFAULT 1,
                    extracted_text TEXT DEFAULT '',
                    original_text TEXT DEFAULT '',
                    pages_json TEXT DEFAULT '[]',
                    file_path TEXT DEFAULT '',
                    from_conversion_pipeline INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (matter_id) REFERENCES nf_matters(matter_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS nf_chronology_events (
                    event_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    matter_id TEXT NOT NULL,
                    event_date TEXT DEFAULT '',
                    title TEXT NOT NULL,
                    description TEXT DEFAULT '',
                    source_doc_id TEXT DEFAULT '',
                    source_page INTEGER DEFAULT 1,
                    event_type TEXT DEFAULT 'Fact',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (matter_id) REFERENCES nf_matters(matter_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS nf_jurisdiction_analyses (
                    analysis_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    matter_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    approval_status TEXT DEFAULT 'DRAFT_NEEDS_ADVOCATE_VERIFICATION',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (matter_id) REFERENCES nf_matters(matter_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS nf_draft_documents (
                    draft_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    matter_id TEXT NOT NULL,
                    proceeding_id TEXT DEFAULT '',
                    template_name TEXT NOT NULL,
                    title TEXT NOT NULL,
                    version INTEGER DEFAULT 1,
                    content_markdown TEXT NOT NULL,
                    citations_json TEXT DEFAULT '[]',
                    approval_status TEXT DEFAULT 'DRAFT_NEEDS_ADVOCATE_VERIFICATION',
                    approved_by TEXT DEFAULT '',
                    approved_at TEXT DEFAULT '',
                    created_by TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (matter_id) REFERENCES nf_matters(matter_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS nf_hearings (
                    hearing_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    matter_id TEXT NOT NULL,
                    proceeding_id TEXT NOT NULL,
                    hearing_date TEXT NOT NULL,
                    order_summary TEXT DEFAULT '',
                    order_full_text TEXT DEFAULT '',
                    advocate_notes TEXT DEFAULT '',
                    next_hearing_date TEXT DEFAULT '',
                    compliance_deadlines_json TEXT DEFAULT '[]',
                    recommended_next_action TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (matter_id) REFERENCES nf_matters(matter_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS nf_loop_iterations (
                    loop_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    matter_id TEXT NOT NULL,
                    proceeding_id TEXT DEFAULT '',
                    iteration_num INTEGER DEFAULT 1,
                    input_summary TEXT NOT NULL,
                    intelligence_summary TEXT DEFAULT '',
                    output_summary TEXT DEFAULT '',
                    next_stage TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (matter_id) REFERENCES nf_matters(matter_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS nf_audit_logs (
                    audit_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    matter_id TEXT DEFAULT '',
                    actor_user_id TEXT DEFAULT '',
                    actor_role TEXT DEFAULT '',
                    action TEXT NOT NULL,
                    details TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );
                """
            )
            # Safe additive column migrations for Guided 7-Stage Vault & Case Library inline editing
            for alter_sql in (
                "ALTER TABLE nf_evidence_documents ADD COLUMN stage_index INTEGER DEFAULT 1",
                "ALTER TABLE nf_evidence_documents ADD COLUMN slot_key TEXT DEFAULT ''",
                "ALTER TABLE nf_evidence_documents ADD COLUMN translated_file_path TEXT DEFAULT ''",
                "ALTER TABLE nf_evidence_documents ADD COLUMN ocr_confidence REAL DEFAULT 0.0",
                "ALTER TABLE nf_matters ADD COLUMN cnr_number TEXT DEFAULT ''",
                "ALTER TABLE nf_matters ADD COLUMN opposing_counsel TEXT DEFAULT ''",
            ):
                try:
                    conn.execute(alter_sql)
                except sqlite3.OperationalError:
                    pass
            try:
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS nf_evidence_fts USING fts5(
                        doc_id UNINDEXED,
                        tenant_id UNINDEXED,
                        matter_id UNINDEXED,
                        title,
                        extracted_text
                    );
                    """
                )
                self._fts5_enabled = True
            except sqlite3.Error:
                self._fts5_enabled = False

    # ---- Audit & Legal Roles ----

    def log_audit(
        self,
        tenant_id: str,
        action: str,
        *,
        matter_id: str = "",
        actor_user_id: str = "",
        actor_role: str = "",
        details: str = "",
    ) -> str:
        aid = _uid("aud")
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO nf_audit_logs (audit_id, tenant_id, matter_id, actor_user_id, actor_role, action, details, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (aid, tenant_id, matter_id, actor_user_id, actor_role, action, details[:600], _utc_now()),
            )
        return aid

    def list_audit_logs(self, tenant_id: str, *, matter_id: str = "", limit: int = 40) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if matter_id:
                rows = conn.execute(
                    "SELECT * FROM nf_audit_logs WHERE tenant_id = ? AND matter_id = ? ORDER BY created_at DESC LIMIT ?",
                    (tenant_id, matter_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM nf_audit_logs WHERE tenant_id = ? ORDER BY created_at DESC LIMIT ?",
                    (tenant_id, limit),
                ).fetchall()
        return [dict(r) for r in rows]

    def set_user_legal_role(self, tenant_id: str, user_id: str, legal_role: str, display_name: str = "") -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO nf_user_roles (tenant_id, user_id, display_name, legal_role, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(tenant_id, user_id) DO UPDATE SET
                    legal_role = excluded.legal_role,
                    display_name = CASE WHEN excluded.display_name != '' THEN excluded.display_name ELSE nf_user_roles.display_name END,
                    updated_at = excluded.updated_at
                """,
                (tenant_id, user_id, display_name, legal_role, _utc_now()),
            )

    def get_user_legal_role(self, tenant_id: str, user_id: str) -> Optional[str]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT legal_role FROM nf_user_roles WHERE tenant_id = ? AND user_id = ?",
                (tenant_id, user_id),
            ).fetchone()
        return str(row["legal_role"]) if row else None

    def list_user_legal_roles(self, tenant_id: str) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM nf_user_roles WHERE tenant_id = ? ORDER BY updated_at DESC",
                (tenant_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ---- Matters & Conflict Check ----

    def check_conflict_of_interest(self, tenant_id: str, client_name: str, opposite_party: str) -> Dict[str, Any]:
        c_low = (client_name or "").strip().lower()
        o_low = (opposite_party or "").strip().lower()
        conflicts: List[Dict[str, str]] = []
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT matter_id, title, client_name, opposite_party, status FROM nf_matters WHERE tenant_id = ?",
                (tenant_id,),
            ).fetchall()
        for r in rows:
            ex_c = (r["client_name"] or "").strip().lower()
            ex_o = (r["opposite_party"] or "").strip().lower()
            if c_low and ex_o and (c_low in ex_o or ex_o in c_low):
                conflicts.append({
                    "matter_id": r["matter_id"],
                    "title": r["title"],
                    "reason": f"Proposed client '{client_name}' is an opposite party in existing matter '{r['title']}' ({r['status']}).",
                })
            if o_low and ex_c and (o_low in ex_c or ex_c in o_low):
                conflicts.append({
                    "matter_id": r["matter_id"],
                    "title": r["title"],
                    "reason": f"Opposite party '{opposite_party}' is an existing client in matter '{r['title']}' ({r['status']}).",
                })
        return {
            "has_conflict": len(conflicts) > 0,
            "conflicts": conflicts,
            "status_label": "🔴 Potential Conflict Detected" if conflicts else "🟢 Clear — No Conflict Found",
        }

    def create_matter(
        self,
        *,
        tenant_id: str,
        title: str,
        case_category: str,
        client_name: str,
        opposite_party: str,
        state: str = "Delhi",
        city_district: str = "",
        suit_value_inr: float = 0.0,
        cause_of_action_date: str = "",
        fir_date: str = "",
        against_government: bool = False,
        urgent_interim_relief: bool = False,
        fact_summary: str = "",
        applicable_statutes: Optional[List[str]] = None,
        court_tier: str = CourtTier.TIER_1_SUBORDINATE.value,
        court_forum: str = "District Commercial Court",
        case_number: str = "",
        owner_user_id: str = "",
        client_user_id: str = "",
    ) -> Dict[str, Any]:
        now = _utc_now()
        mid = _uid("mat")
        pid = _uid("proc")
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO nf_matters (
                    matter_id, tenant_id, title, case_category, client_name, opposite_party,
                    state, city_district, suit_value_inr, cause_of_action_date, fir_date,
                    against_government, urgent_interim_relief, fact_summary, applicable_statutes_json,
                    status, owner_user_id, client_user_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?, ?, ?, ?)
                """,
                (
                    mid, tenant_id, title.strip(), case_category, client_name.strip(), opposite_party.strip(),
                    state, city_district, float(suit_value_inr or 0.0), cause_of_action_date, fir_date,
                    1 if against_government else 0, 1 if urgent_interim_relief else 0,
                    fact_summary, json.dumps(applicable_statutes or []),
                    owner_user_id, client_user_id, now, now,
                ),
            )
            conn.execute(
                """
                INSERT INTO nf_court_proceedings (
                    proceeding_id, tenant_id, matter_id, parent_proceeding_id,
                    court_tier, court_forum, case_number, current_stage, status, created_at, updated_at
                ) VALUES (?, ?, ?, '', ?, ?, ?, ?, 'ACTIVE', ?, ?)
                """,
                (pid, tenant_id, mid, court_tier, court_forum, case_number, LifecycleStage.COUNSEL_APPOINTED.value, now, now),
            )
            conn.execute(
                "INSERT INTO nf_parties (party_id, tenant_id, matter_id, name, role, created_at) VALUES (?, ?, ?, ?, 'Client / Petitioner', ?)",
                (_uid("pty"), tenant_id, mid, client_name.strip(), now),
            )
            conn.execute(
                "INSERT INTO nf_parties (party_id, tenant_id, matter_id, name, role, created_at) VALUES (?, ?, ?, ?, 'Opposite Party / Respondent', ?)",
                (_uid("pty"), tenant_id, mid, opposite_party.strip(), now),
            )
        self.log_audit(tenant_id, "create_matter", matter_id=mid, actor_user_id=owner_user_id, details=f"Created '{title}' in {court_forum}")
        return self.get_matter(tenant_id, mid) or {"matter_id": mid, "active_proceeding_id": pid}

    def update_matter_inline(
        self,
        tenant_id: str,
        matter_id: str,
        updates: Dict[str, Any],
        *,
        actor_user_id: str = "",
        actor_role: str = "",
    ) -> Optional[Dict[str, Any]]:
        """
        Inline Case Library record updater with automatic version audit logging.
        Updates matter fields (`title`, `client_name`, `opposite_party`, `fact_summary`,
        `cnr_number`, `opposing_counsel`, `state`, `city_district`) and active proceeding
        fields (`court_forum`, `case_number`, `next_hearing_date`, `current_stage`, `status`).
        """
        existing = self.get_matter(tenant_id, matter_id)
        if not existing:
            return None
        now = _utc_now()
        matter_cols = (
            "title", "client_name", "opposite_party", "fact_summary",
            "cnr_number", "opposing_counsel", "state", "city_district",
        )
        m_sets: List[str] = []
        m_vals: List[Any] = []
        changed_fields: List[str] = []
        for col in matter_cols:
            if col in updates and updates[col] is not None:
                m_sets.append(f"{col} = ?")
                m_vals.append(str(updates[col]).strip())
                changed_fields.append(col)

        proc_cols = ("court_forum", "case_number", "next_hearing_date", "current_stage", "status")
        p_sets: List[str] = []
        p_vals: List[Any] = []
        for col in proc_cols:
            if col in updates and updates[col] is not None:
                p_sets.append(f"{col} = ?")
                p_vals.append(str(updates[col]).strip())
                changed_fields.append(col)

        with self._lock, self._connect() as conn:
            if m_sets:
                m_sets.append("updated_at = ?")
                m_vals.extend([now, tenant_id, matter_id])
                conn.execute(
                    f"UPDATE nf_matters SET {', '.join(m_sets)} WHERE tenant_id = ? AND matter_id = ?",
                    tuple(m_vals),
                )
            active_proc = existing.get("active_proceeding")
            if p_sets and active_proc:
                p_sets.append("updated_at = ?")
                p_vals.extend([now, tenant_id, active_proc["proceeding_id"]])
                conn.execute(
                    f"UPDATE nf_court_proceedings SET {', '.join(p_sets)} WHERE tenant_id = ? AND proceeding_id = ?",
                    tuple(p_vals),
                )
                conn.execute(
                    "UPDATE nf_matters SET updated_at = ? WHERE tenant_id = ? AND matter_id = ?",
                    (now, tenant_id, matter_id),
                )

        if changed_fields:
            self.log_audit(
                tenant_id,
                "inline_update_matter",
                matter_id=matter_id,
                actor_user_id=actor_user_id,
                actor_role=actor_role,
                details=f"Updated fields: {', '.join(sorted(set(changed_fields)))}",
            )
        return self.get_matter(tenant_id, matter_id)

    def list_matters(self, tenant_id: str, *, client_user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if client_user_id:
                rows = conn.execute(
                    "SELECT * FROM nf_matters WHERE tenant_id = ? AND client_user_id = ? ORDER BY updated_at DESC",
                    (tenant_id, client_user_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM nf_matters WHERE tenant_id = ? ORDER BY updated_at DESC",
                    (tenant_id,),
                ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["applicable_statutes"] = json.loads(d.pop("applicable_statutes_json", "[]") or "[]")
                procs = conn.execute(
                    "SELECT * FROM nf_court_proceedings WHERE tenant_id = ? AND matter_id = ? ORDER BY created_at ASC",
                    (tenant_id, d["matter_id"]),
                ).fetchall()
                d["proceedings"] = [dict(p) for p in procs]
                d["active_proceeding"] = d["proceedings"][-1] if d["proceedings"] else None
                out.append(d)
        return out

    def get_matter(self, tenant_id: str, matter_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            r = conn.execute(
                "SELECT * FROM nf_matters WHERE tenant_id = ? AND matter_id = ?",
                (tenant_id, matter_id),
            ).fetchone()
            if not r:
                return None
            d = dict(r)
            d["applicable_statutes"] = json.loads(d.pop("applicable_statutes_json", "[]") or "[]")
            procs = conn.execute(
                "SELECT * FROM nf_court_proceedings WHERE tenant_id = ? AND matter_id = ? ORDER BY created_at ASC",
                (tenant_id, matter_id),
            ).fetchall()
            d["proceedings"] = [dict(p) for p in procs]
            d["active_proceeding"] = d["proceedings"][-1] if d["proceedings"] else None
        return d

    def update_matter_statutes(self, tenant_id: str, matter_id: str, statutes: List[str]) -> None:
        clean = list(dict.fromkeys([s.strip() for s in statutes if (s or "").strip()]))
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE nf_matters SET applicable_statutes_json = ?, updated_at = ? WHERE tenant_id = ? AND matter_id = ?",
                (json.dumps(clean), _utc_now(), tenant_id, matter_id),
            )

    # ---- Counsels ----

    def add_counsel(
        self,
        tenant_id: str,
        matter_id: str,
        *,
        advocate_name: str,
        legal_role: str,
        enrollment_no: str = "",
        fee_terms: str = "",
        vakalatnama_status: str = "Executed",
    ) -> str:
        cid = _uid("cns")
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO nf_counsels (counsel_id, tenant_id, matter_id, advocate_name, legal_role, enrollment_no, fee_terms, vakalatnama_status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (cid, tenant_id, matter_id, advocate_name.strip(), legal_role, enrollment_no, fee_terms, vakalatnama_status, _utc_now()),
            )
        return cid

    def list_counsels(self, tenant_id: str, matter_id: str) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM nf_counsels WHERE tenant_id = ? AND matter_id = ? ORDER BY created_at ASC",
                (tenant_id, matter_id),
            ).fetchall()
        return [dict(r) for r in rows]

    # ---- Evidence & Chronology ----

    def add_evidence_document(
        self,
        tenant_id: str,
        matter_id: str,
        *,
        title: str,
        doc_role: str = "Evidence",
        annexure_label: str = "",
        source_filename: str = "",
        source_lang: str = "eng",
        target_lang: str = "eng",
        page_count: int = 1,
        extracted_text: str = "",
        original_text: str = "",
        pages: Optional[List[Dict[str, Any]]] = None,
        file_path: str = "",
        proceeding_id: str = "",
        from_conversion_pipeline: bool = False,
        stage_index: int = 1,
        slot_key: str = "",
        translated_file_path: str = "",
        ocr_confidence: float = 0.0,
    ) -> str:
        did = _uid("doc")
        now = _utc_now()
        with self._lock, self._connect() as conn:
            if not annexure_label:
                cnt = conn.execute(
                    "SELECT COUNT(*) FROM nf_evidence_documents WHERE tenant_id = ? AND matter_id = ?",
                    (tenant_id, matter_id),
                ).fetchone()[0]
                annexure_label = f"Annexure P-{cnt + 1}"
            conn.execute(
                """
                INSERT INTO nf_evidence_documents (
                    doc_id, tenant_id, matter_id, proceeding_id, title, doc_role, annexure_label,
                    source_filename, source_lang, target_lang, page_count, extracted_text,
                    original_text, pages_json, file_path, from_conversion_pipeline, created_at,
                    stage_index, slot_key, translated_file_path, ocr_confidence
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    did, tenant_id, matter_id, proceeding_id, title.strip(), doc_role, annexure_label,
                    source_filename, source_lang, target_lang, max(1, int(page_count)),
                    extracted_text, original_text, json.dumps(pages or []), file_path,
                    1 if from_conversion_pipeline else 0, now,
                    int(stage_index), str(slot_key or "").strip(),
                    str(translated_file_path or "").strip(), float(ocr_confidence or 0.0),
                ),
            )
            if self._fts5_enabled:
                conn.execute(
                    "INSERT INTO nf_evidence_fts (doc_id, tenant_id, matter_id, title, extracted_text) VALUES (?, ?, ?, ?, ?)",
                    (did, tenant_id, matter_id, title.strip(), extracted_text),
                )
            conn.execute("UPDATE nf_matters SET updated_at = ? WHERE tenant_id = ? AND matter_id = ?", (now, tenant_id, matter_id))
        return did

    def list_evidence_documents(self, tenant_id: str, matter_id: str) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM nf_evidence_documents WHERE tenant_id = ? AND matter_id = ? ORDER BY created_at ASC",
                (tenant_id, matter_id),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["pages"] = json.loads(d.pop("pages_json", "[]") or "[]")
            out.append(d)
        return out

    def add_chronology_event(
        self,
        tenant_id: str,
        matter_id: str,
        *,
        event_date: str,
        title: str,
        description: str = "",
        source_doc_id: str = "",
        source_page: int = 1,
        event_type: str = "Fact",
    ) -> str:
        eid = _uid("evt")
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO nf_chronology_events (
                    event_id, tenant_id, matter_id, event_date, title, description,
                    source_doc_id, source_page, event_type, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (eid, tenant_id, matter_id, event_date, title.strip(), description, source_doc_id, max(1, int(source_page)), event_type, _utc_now()),
            )
        return eid

    def list_chronology_events(self, tenant_id: str, matter_id: str) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM nf_chronology_events WHERE tenant_id = ? AND matter_id = ? ORDER BY event_date ASC, created_at ASC",
                (tenant_id, matter_id),
            ).fetchall()
        return [dict(r) for r in rows]

    # ---- Jurisdiction Analyses & Drafts ----

    def save_jurisdiction_analysis(self, tenant_id: str, matter_id: str, payload: Dict[str, Any]) -> str:
        aid = _uid("jur")
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO nf_jurisdiction_analyses (analysis_id, tenant_id, matter_id, payload_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (aid, tenant_id, matter_id, json.dumps(payload, ensure_ascii=False), _utc_now()),
            )
        return aid

    def get_latest_jurisdiction_analysis(self, tenant_id: str, matter_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            r = conn.execute(
                "SELECT * FROM nf_jurisdiction_analyses WHERE tenant_id = ? AND matter_id = ? ORDER BY created_at DESC LIMIT 1",
                (tenant_id, matter_id),
            ).fetchone()
        if not r:
            return None
        d = dict(r)
        d["payload"] = json.loads(d.pop("payload_json", "{}") or "{}")
        return d

    def save_draft(
        self,
        tenant_id: str,
        matter_id: str,
        *,
        template_name: str,
        title: str,
        content_markdown: str,
        citations: Optional[List[Dict[str, Any]]] = None,
        proceeding_id: str = "",
        created_by: str = "",
    ) -> str:
        did = _uid("drf")
        now = _utc_now()
        with self._lock, self._connect() as conn:
            prev = conn.execute(
                "SELECT MAX(version) FROM nf_draft_documents WHERE tenant_id = ? AND matter_id = ? AND template_name = ?",
                (tenant_id, matter_id, template_name),
            ).fetchone()[0]
            ver = int(prev or 0) + 1
            conn.execute(
                """
                INSERT INTO nf_draft_documents (
                    draft_id, tenant_id, matter_id, proceeding_id, template_name, title, version,
                    content_markdown, citations_json, approval_status, created_by, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    did, tenant_id, matter_id, proceeding_id, template_name, title.strip(), ver,
                    content_markdown, json.dumps(citations or [], ensure_ascii=False),
                    ApprovalStatus.DRAFT_NEEDS_ADVOCATE_VERIFICATION.value, created_by, now, now,
                ),
            )
        return did

    def list_drafts(self, tenant_id: str, matter_id: str) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM nf_draft_documents WHERE tenant_id = ? AND matter_id = ? ORDER BY updated_at DESC",
                (tenant_id, matter_id),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["citations"] = json.loads(d.pop("citations_json", "[]") or "[]")
            out.append(d)
        return out

    def approve_draft(self, tenant_id: str, draft_id: str, *, approved_by: str) -> bool:
        now = _utc_now()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE nf_draft_documents
                SET approval_status = ?, approved_by = ?, approved_at = ?, updated_at = ?
                WHERE tenant_id = ? AND draft_id = ?
                """,
                (ApprovalStatus.APPROVED_BY_COUNSEL.value, approved_by, now, now, tenant_id, draft_id),
            )
            return cur.rowcount > 0

    def update_draft_content(self, tenant_id: str, draft_id: str, content_markdown: str) -> bool:
        now = _utc_now()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE nf_draft_documents
                SET content_markdown = ?, approval_status = ?, updated_at = ?
                WHERE tenant_id = ? AND draft_id = ?
                """,
                (content_markdown, ApprovalStatus.DRAFT_NEEDS_ADVOCATE_VERIFICATION.value, now, tenant_id, draft_id),
            )
            return cur.rowcount > 0

    # ---- Hearings & Loop Iterations ----

    def add_hearing(
        self,
        tenant_id: str,
        matter_id: str,
        proceeding_id: str,
        *,
        hearing_date: str,
        order_summary: str,
        order_full_text: str = "",
        advocate_notes: str = "",
        next_hearing_date: str = "",
        compliance_deadlines: Optional[List[str]] = None,
        recommended_next_action: str = "",
    ) -> str:
        hid = _uid("hrg")
        now = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO nf_hearings (
                    hearing_id, tenant_id, matter_id, proceeding_id, hearing_date,
                    order_summary, order_full_text, advocate_notes, next_hearing_date,
                    compliance_deadlines_json, recommended_next_action, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    hid, tenant_id, matter_id, proceeding_id, hearing_date,
                    order_summary, order_full_text, advocate_notes, next_hearing_date,
                    json.dumps(compliance_deadlines or [], ensure_ascii=False),
                    recommended_next_action, now,
                ),
            )
            if next_hearing_date:
                conn.execute(
                    "UPDATE nf_court_proceedings SET next_hearing_date = ?, updated_at = ? WHERE tenant_id = ? AND proceeding_id = ?",
                    (next_hearing_date, now, tenant_id, proceeding_id),
                )
        return hid

    def list_hearings(self, tenant_id: str, matter_id: str) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM nf_hearings WHERE tenant_id = ? AND matter_id = ? ORDER BY hearing_date DESC, created_at DESC",
                (tenant_id, matter_id),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["compliance_deadlines"] = json.loads(d.pop("compliance_deadlines_json", "[]") or "[]")
            out.append(d)
        return out

    def add_loop_iteration(
        self,
        tenant_id: str,
        matter_id: str,
        *,
        proceeding_id: str = "",
        input_summary: str,
        intelligence_summary: str = "",
        output_summary: str = "",
        next_stage: str = "",
    ) -> str:
        lid = _uid("loop")
        with self._lock, self._connect() as conn:
            cnt = conn.execute(
                "SELECT COUNT(*) FROM nf_loop_iterations WHERE tenant_id = ? AND matter_id = ?",
                (tenant_id, matter_id),
            ).fetchone()[0]
            conn.execute(
                """
                INSERT INTO nf_loop_iterations (
                    loop_id, tenant_id, matter_id, proceeding_id, iteration_num,
                    input_summary, intelligence_summary, output_summary, next_stage, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (lid, tenant_id, matter_id, proceeding_id, int(cnt) + 1, input_summary, intelligence_summary, output_summary, next_stage, _utc_now()),
            )
        return lid

    def list_loop_iterations(self, tenant_id: str, matter_id: str) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM nf_loop_iterations WHERE tenant_id = ? AND matter_id = ? ORDER BY iteration_num DESC",
                (tenant_id, matter_id),
            ).fetchall()
        return [dict(r) for r in rows]

    def update_proceeding_stage(
        self,
        tenant_id: str,
        proceeding_id: str,
        new_stage: str,
        *,
        case_number: Optional[str] = None,
        diary_number: Optional[str] = None,
        next_hearing_date: Optional[str] = None,
    ) -> bool:
        now = _utc_now()
        with self._lock, self._connect() as conn:
            sets = ["current_stage = ?", "updated_at = ?"]
            vals: List[Any] = [new_stage, now]
            if case_number is not None:
                sets.append("case_number = ?")
                vals.append(case_number)
            if diary_number is not None:
                sets.append("diary_number = ?")
                vals.append(diary_number)
            if next_hearing_date is not None:
                sets.append("next_hearing_date = ?")
                vals.append(next_hearing_date)
            vals.extend([tenant_id, proceeding_id])
            cur = conn.execute(
                f"UPDATE nf_court_proceedings SET {', '.join(sets)} WHERE tenant_id = ? AND proceeding_id = ?",
                tuple(vals),
            )
            return cur.rowcount > 0

    def create_escalated_proceeding(
        self,
        tenant_id: str,
        matter_id: str,
        parent_proceeding_id: str,
        *,
        target_tier: str,
        target_forum: str,
        impugned_order_summary: str,
        case_number: str = "",
    ) -> str:
        now = _utc_now()
        pid = _uid("proc")
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE nf_court_proceedings SET current_stage = ?, status = 'ESCALATED', updated_at = ? WHERE tenant_id = ? AND proceeding_id = ?",
                (LifecycleStage.ESCALATED.value, now, tenant_id, parent_proceeding_id),
            )
            conn.execute(
                """
                INSERT INTO nf_court_proceedings (
                    proceeding_id, tenant_id, matter_id, parent_proceeding_id,
                    court_tier, court_forum, case_number, current_stage,
                    impugned_order_summary, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?, ?)
                """,
                (
                    pid, tenant_id, matter_id, parent_proceeding_id,
                    target_tier, target_forum, case_number,
                    LifecycleStage.FILING_DIARY.value, impugned_order_summary, now, now,
                ),
            )
            conn.execute("UPDATE nf_matters SET updated_at = ? WHERE tenant_id = ? AND matter_id = ?", (now, tenant_id, matter_id))
        return pid
