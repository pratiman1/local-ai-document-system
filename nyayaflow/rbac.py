"""
nyayaflow/rbac.py
-----------------
7-Persona Indian Legal Role-Based Access Control (RBAC) & Persona-Tailored Interface Rules.

Personas:
1. managing_partner   — Full firm portfolio, conflict override, approvals, user/role management.
2. senior_advocate    — Final Advocate Approval Gate, strategy lock, escalation authorization.
3. advocate_on_record — Filing clearance, Vakalatnama/SLP/Writ sign-off, defect curing.
4. junior_associate   — Intake, chronology, evidence vault, drafting (`Draft` only), RAG research.
5. court_clerk        — Diary/filing numbers, scrutiny defects, daily zimni orders & NDOH calendar.
6. client             — Read-only portal for own matters (timeline, NDOH, own doc upload; hidden risk memos).
7. system_admin       — Tenant ops, role assignments, audit trails.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, FrozenSet, List, Tuple


class LegalRole(str, Enum):
    MANAGING_PARTNER = "managing_partner"
    SENIOR_ADVOCATE = "senior_advocate"
    ADVOCATE_ON_RECORD = "advocate_on_record"
    JUNIOR_ASSOCIATE = "junior_associate"
    COURT_CLERK = "court_clerk"
    CLIENT = "client"
    SYSTEM_ADMIN = "system_admin"


LEGAL_ROLE_LABELS: Dict[str, str] = {
    LegalRole.MANAGING_PARTNER.value: "🏛️ Managing Partner / Firm Admin",
    LegalRole.SENIOR_ADVOCATE.value: "⚖️ Senior Advocate / Lead Counsel",
    LegalRole.ADVOCATE_ON_RECORD.value: "📜 Advocate-on-Record (AoR / Filing Counsel)",
    LegalRole.JUNIOR_ASSOCIATE.value: "✍️ Junior Associate / Drafting Counsel",
    LegalRole.COURT_CLERK.value: "🗂️ Court Clerk / Munshi / Paralegal",
    LegalRole.CLIENT.value: "👤 Client (Read-Only Portal)",
    LegalRole.SYSTEM_ADMIN.value: "🛠️ System Administrator",
}

ALL_PERMISSIONS: FrozenSet[str] = frozenset({
    "view_all_firm_matters",
    "create_matter",
    "override_conflict",
    "edit_intake_and_evidence",
    "upload_client_documents",
    "run_ai_intelligence",
    "view_outcome_predictor",
    "draft_pleadings",
    "approve_drafts",          # Advocate Approval Gate
    "upload_daily_orders",
    "update_court_lifecycle",
    "escalate_court_tier",
    "query_case_rag",
    "query_firm_wide_rag",
    "manage_legal_roles",
    "view_audit_log",
})

ROLE_PERMISSIONS: Dict[str, FrozenSet[str]] = {
    LegalRole.MANAGING_PARTNER.value: ALL_PERMISSIONS,
    LegalRole.SENIOR_ADVOCATE.value: frozenset({
        "view_all_firm_matters",
        "create_matter",
        "edit_intake_and_evidence",
        "upload_client_documents",
        "run_ai_intelligence",
        "view_outcome_predictor",
        "draft_pleadings",
        "approve_drafts",
        "upload_daily_orders",
        "update_court_lifecycle",
        "escalate_court_tier",
        "query_case_rag",
        "query_firm_wide_rag",
        "view_audit_log",
    }),
    LegalRole.ADVOCATE_ON_RECORD.value: frozenset({
        "create_matter",
        "edit_intake_and_evidence",
        "upload_client_documents",
        "run_ai_intelligence",
        "view_outcome_predictor",
        "draft_pleadings",
        "approve_drafts",
        "upload_daily_orders",
        "update_court_lifecycle",
        "escalate_court_tier",
        "query_case_rag",
        "view_audit_log",
    }),
    LegalRole.JUNIOR_ASSOCIATE.value: frozenset({
        "create_matter",
        "edit_intake_and_evidence",
        "upload_client_documents",
        "run_ai_intelligence",
        "view_outcome_predictor",
        "draft_pleadings",
        "upload_daily_orders",
        "query_case_rag",
    }),
    LegalRole.COURT_CLERK.value: frozenset({
        "upload_daily_orders",
        "update_court_lifecycle",
        "upload_client_documents",
        "query_case_rag",
    }),
    LegalRole.CLIENT.value: frozenset({
        "upload_client_documents",
    }),
    LegalRole.SYSTEM_ADMIN.value: frozenset({
        "view_all_firm_matters",
        "manage_legal_roles",
        "view_audit_log",
    }),
}

PERSONA_DEFAULT_FOCUS: Dict[str, str] = {
    LegalRole.MANAGING_PARTNER.value: "Firm-wide portfolio, conflict checks, approvals, outcome analytics & RBAC.",
    LegalRole.SENIOR_ADVOCATE.value: "Pending draft approvals, legal strategy, judgment predictor & appellate escalation.",
    LegalRole.ADVOCATE_ON_RECORD.value: "Filing packet verification, Vakalatnama/Index sign-off, defect curing & SLP clearance.",
    LegalRole.JUNIOR_ASSOCIATE.value: "Fact vault, IPC/BNS statutory research, chronology & pleading drafting.",
    LegalRole.COURT_CLERK.value: "Hearing NDOH calendar, diary/filing numbers, scrutiny defects & daily zimni order uploads.",
    LegalRole.CLIENT.value: "Sanitized case status, upcoming hearing dates & requested document uploads.",
    LegalRole.SYSTEM_ADMIN.value: "Legal team persona provisioning, database health & audit logs.",
}


def normalize_legal_role(role: str | LegalRole | None, *, fallback_app_role: str = "member") -> str:
    if isinstance(role, LegalRole):
        return role.value
    raw = (role or "").strip().lower()
    if raw in ROLE_PERMISSIONS:
        return raw
    if (fallback_app_role or "").strip().lower() == "admin":
        return LegalRole.MANAGING_PARTNER.value
    app_role = (fallback_app_role or "").strip().lower()
    if app_role in ("clerk", "munshi", "court_clerk"):
        return LegalRole.COURT_CLERK.value
    if app_role == "client":
        return LegalRole.CLIENT.value
    return LegalRole.SENIOR_ADVOCATE.value


def has_permission(role: str | LegalRole, permission: str) -> bool:
    norm = normalize_legal_role(role)
    return permission in ROLE_PERMISSIONS.get(norm, frozenset())


def require_permission(role: str | LegalRole, permission: str, action_label: str = "") -> None:
    """Raises `PermissionError` if `role` does not possess `permission`."""
    norm = normalize_legal_role(role)
    if not has_permission(norm, permission):
        lbl = action_label or permission.replace("_", " ")
        raise PermissionError(
            f"Access Denied for persona '{LEGAL_ROLE_LABELS.get(norm, norm)}': "
            f"permission '{permission}' is required to {lbl}."
        )


def get_allowed_ui_sections(role: str | LegalRole) -> List[str]:
    """Returns ordered workspace sections visible to the given Indian legal persona."""
    norm = normalize_legal_role(role)
    if norm == LegalRole.CLIENT.value:
        return ["command_center", "fact_vault"]
    if norm == LegalRole.COURT_CLERK.value:
        return ["command_center", "fact_vault", "hearing_loop", "case_rag", "legal_library"]
    if norm == LegalRole.SYSTEM_ADMIN.value:
        return ["command_center", "legal_library", "team_rbac"]
    sections = [
        "command_center",
        "legal_library",
        "counsel_stage0",
        "fact_vault",
        "intelligence_predictor",
        "drafting_studio",
        "hearing_loop",
        "case_rag",
    ]
    if has_permission(norm, "manage_legal_roles"):
        sections.append("team_rbac")
    return sections


def get_role_matrix_rows() -> List[Dict[str, str]]:
    """Returns a display-ready RBAC matrix for Admin / Partner UI inspection."""
    cols: Tuple[Tuple[str, str], ...] = (
        ("view_all_firm_matters", "Firm Portfolio"),
        ("edit_intake_and_evidence", "Intake/Evidence"),
        ("draft_pleadings", "Draft"),
        ("approve_drafts", "Approve Gate"),
        ("upload_daily_orders", "Orders/NDOH"),
        ("escalate_court_tier", "Escalate Tier"),
        ("view_outcome_predictor", "Predictor"),
        ("manage_legal_roles", "Manage RBAC"),
    )
    rows: List[Dict[str, str]] = []
    for r in LegalRole:
        row: Dict[str, str] = {"Persona": LEGAL_ROLE_LABELS[r.value]}
        for perm, label in cols:
            row[label] = "✅" if has_permission(r.value, perm) else "—"
        rows.append(row)
    return rows
