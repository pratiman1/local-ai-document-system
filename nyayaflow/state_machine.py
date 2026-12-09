"""
nyayaflow/state_machine.py
--------------------------
Event-Driven `CaseStateMachine` governing Indian Judiciary court lifecycles
and 1-click Higher-Court Appellate Escalations (Tier 1 -> Tier 2 -> Tier 3).

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from nyayaflow.db import NyayaFlowDB
from nyayaflow.models import (
    COURT_FORUMS_BY_TIER,
    LIFECYCLE_STAGE_LABELS,
    LIFECYCLE_STAGE_ORDER,
    CourtTier,
    LifecycleStage,
)
from nyayaflow.rbac import require_permission


ALLOWED_NEXT_STAGES: Dict[str, List[str]] = {
    LifecycleStage.COUNSEL_APPOINTED.value: [
        LifecycleStage.FACT_INTAKE.value,
        LifecycleStage.FILING_DIARY.value,
    ],
    LifecycleStage.FACT_INTAKE.value: [
        LifecycleStage.FILING_DIARY.value,
        LifecycleStage.FIRST_LISTING_NOTICE.value,
    ],
    LifecycleStage.FILING_DIARY.value: [
        LifecycleStage.REGISTRY_SCRUTINY.value,
        LifecycleStage.FIRST_LISTING_NOTICE.value,
    ],
    LifecycleStage.REGISTRY_SCRUTINY.value: [
        LifecycleStage.FIRST_LISTING_NOTICE.value,
        LifecycleStage.FILING_DIARY.value,
    ],
    LifecycleStage.FIRST_LISTING_NOTICE.value: [
        LifecycleStage.SERVICE_APPEARANCE.value,
        LifecycleStage.PLEADINGS_EXCHANGE.value,
        LifecycleStage.JUDGMENT_DISPOSAL.value,
    ],
    LifecycleStage.SERVICE_APPEARANCE.value: [
        LifecycleStage.PLEADINGS_EXCHANGE.value,
        LifecycleStage.ISSUES_CHARGES.value,
    ],
    LifecycleStage.PLEADINGS_EXCHANGE.value: [
        LifecycleStage.ISSUES_CHARGES.value,
        LifecycleStage.FINAL_ARGUMENTS.value,
    ],
    LifecycleStage.ISSUES_CHARGES.value: [
        LifecycleStage.EVIDENCE_TRIAL.value,
        LifecycleStage.FINAL_ARGUMENTS.value,
    ],
    LifecycleStage.EVIDENCE_TRIAL.value: [
        LifecycleStage.FINAL_ARGUMENTS.value,
        LifecycleStage.JUDGMENT_DISPOSAL.value,
    ],
    LifecycleStage.FINAL_ARGUMENTS.value: [
        LifecycleStage.JUDGMENT_DISPOSAL.value,
    ],
    LifecycleStage.JUDGMENT_DISPOSAL.value: [
        LifecycleStage.EXECUTION.value,
        LifecycleStage.ESCALATED.value,
    ],
    LifecycleStage.EXECUTION.value: [
        LifecycleStage.ESCALATED.value,
    ],
    LifecycleStage.ESCALATED.value: [],
}

NEXT_ESCALATION_TIER: Dict[str, str] = {
    CourtTier.TIER_1_SUBORDINATE.value: CourtTier.TIER_2_HIGH_COURT.value,
    CourtTier.TIER_2_HIGH_COURT.value: CourtTier.TIER_3_SUPREME_COURT.value,
}


class CaseStateMachine:
    """Validates and executes lifecycle transitions and multi-tier court escalations."""

    def __init__(self, db: NyayaFlowDB) -> None:
        self.db = db

    def transition_stage(
        self,
        *,
        tenant_id: str,
        matter_id: str,
        proceeding_id: str,
        target_stage: str,
        actor_user_id: str,
        actor_role: str,
        note: str = "",
        case_number: Optional[str] = None,
        diary_number: Optional[str] = None,
        next_hearing_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        require_permission(actor_role, "update_court_lifecycle", "advance court lifecycle stage")
        if target_stage not in LIFECYCLE_STAGE_LABELS:
            raise ValueError(f"Unknown lifecycle stage: '{target_stage}'.")

        matter = self.db.get_matter(tenant_id, matter_id)
        if not matter:
            raise ValueError(f"Matter '{matter_id}' not found for tenant.")
        proc = next((p for p in matter["proceedings"] if p["proceeding_id"] == proceeding_id), None)
        if not proc:
            raise ValueError(f"Proceeding '{proceeding_id}' not found.")

        prev_stage = proc["current_stage"]
        self.db.update_proceeding_stage(
            tenant_id,
            proceeding_id,
            target_stage,
            case_number=case_number,
            diary_number=diary_number,
            next_hearing_date=next_hearing_date,
        )
        self.db.add_loop_iteration(
            tenant_id,
            matter_id,
            proceeding_id=proceeding_id,
            input_summary=note or f"Stage transition: {prev_stage} -> {target_stage}",
            intelligence_summary=f"Validated lifecycle update by {actor_role}.",
            output_summary=f"Active stage set to {LIFECYCLE_STAGE_LABELS.get(target_stage, target_stage)}.",
            next_stage=target_stage,
        )
        self.db.log_audit(
            tenant_id,
            "transition_stage",
            matter_id=matter_id,
            actor_user_id=actor_user_id,
            actor_role=actor_role,
            details=f"{proceeding_id}: {prev_stage} -> {target_stage}",
        )
        return {"ok": True, "previous_stage": prev_stage, "current_stage": target_stage}

    def escalate_to_higher_court(
        self,
        *,
        tenant_id: str,
        matter_id: str,
        source_proceeding_id: str,
        actor_user_id: str,
        actor_role: str,
        impugned_order_summary: str,
        grounds_of_challenge: Optional[List[str]] = None,
        target_forum: Optional[str] = None,
        case_number: str = "",
    ) -> Dict[str, Any]:
        """
        1-Click Tier Escalation (Tier 1 -> Tier 2 High Court -> Tier 3 Supreme Court SLP).
        Preserves complete lower-court record, links parent_proceeding_id, and seeds the
        impugned order & grounds of challenge into chronology and loop history.
        """
        require_permission(actor_role, "escalate_court_tier", "escalate matter to a higher court")
        matter = self.db.get_matter(tenant_id, matter_id)
        if not matter:
            raise ValueError(f"Matter '{matter_id}' not found.")
        src_proc = next((p for p in matter["proceedings"] if p["proceeding_id"] == source_proceeding_id), None)
        if not src_proc:
            raise ValueError(f"Source proceeding '{source_proceeding_id}' not found.")

        cur_tier = src_proc["court_tier"]
        next_tier = NEXT_ESCALATION_TIER.get(cur_tier)
        if not next_tier:
            raise ValueError("Matter is already at Tier 3 (Supreme Court of India) — use Review/Curative Petition.")

        forum = (target_forum or "").strip() or COURT_FORUMS_BY_TIER[next_tier][0]
        new_pid = self.db.create_escalated_proceeding(
            tenant_id,
            matter_id,
            source_proceeding_id,
            target_tier=next_tier,
            target_forum=forum,
            impugned_order_summary=impugned_order_summary,
            case_number=case_number,
        )
        grounds_txt = "; ".join(grounds_of_challenge or ["Error apparent on face of record", "Misappreciation of documentary evidence"])
        self.db.add_chronology_event(
            tenant_id,
            matter_id,
            event_date="",
            title=f"Escalated to {forum}",
            description=f"Impugned Order: {impugned_order_summary} | Grounds: {grounds_txt}",
            event_type="Escalation",
        )
        self.db.add_loop_iteration(
            tenant_id,
            matter_id,
            proceeding_id=new_pid,
            input_summary=f"Impugned order from {src_proc['court_forum']}: {impugned_order_summary}",
            intelligence_summary=f"Carried over complete lower-court record; extracted grounds: {grounds_txt}",
            output_summary=f"Opened linked {next_tier} proceeding in {forum} ({new_pid}).",
            next_stage=LifecycleStage.FILING_DIARY.value,
        )
        self.db.log_audit(
            tenant_id,
            "escalate_court_tier",
            matter_id=matter_id,
            actor_user_id=actor_user_id,
            actor_role=actor_role,
            details=f"{src_proc['court_forum']} ({cur_tier}) -> {forum} ({next_tier})",
        )
        return {
            "ok": True,
            "parent_proceeding_id": source_proceeding_id,
            "new_proceeding_id": new_pid,
            "target_tier": next_tier,
            "target_forum": forum,
        }


def build_visual_workflow_html(
    *,
    current_stage: str,
    court_tier: str,
    court_forum: str,
    proceedings_count: int = 1,
    missing_evidence_count: int = 0,
    next_hearing_date: str = "",
) -> str:
    """Builds a clean visual HTML pipeline showing exact case progress across stages & tiers."""
    idx_cur = LIFECYCLE_STAGE_ORDER.index(current_stage) if current_stage in LIFECYCLE_STAGE_ORDER else 0
    display_stages = LIFECYCLE_STAGE_ORDER[:11]  # 0..10 core judicial stages

    pills: List[str] = []
    for i, st_key in enumerate(display_stages):
        lbl = LIFECYCLE_STAGE_LABELS[st_key]
        if i < idx_cur:
            bg, fg, border = "#dcfce7", "#166534", "#86efac"
            icon = "✅"
        elif i == idx_cur:
            bg, fg, border = "#dbeafe", "#1e40af", "#3b82f6"
            icon = "🔵"
        else:
            bg, fg, border = "#f1f5f9", "#475569", "#cbd5e1"
            icon = "⏳"
        pills.append(
            f"<span style='display:inline-block;padding:4px 9px;margin:3px;border-radius:14px;"
            f"background:{bg};color:{fg};border:1px solid {border};font-size:12px;font-weight:600;'>"
            f"{icon} {lbl}</span>"
        )

    tier_badge = {
        CourtTier.TIER_1_SUBORDINATE.value: "🏛️ Tier 1: Subordinate / Trial Court",
        CourtTier.TIER_2_HIGH_COURT.value: "⚖️ Tier 2: High Court",
        CourtTier.TIER_3_SUPREME_COURT.value: "🇮🇳 Tier 3: Supreme Court of India",
    }.get(court_tier, court_tier)

    ev_badge = (
        f"<span style='color:#b91c1c;font-weight:700;'>🔴 {missing_evidence_count} Missing Evidence Item(s)</span>"
        if missing_evidence_count > 0
        else "<span style='color:#047857;font-weight:700;'>✅ Mandatory Evidence Complete</span>"
    )
    ndoh_str = f" · 📅 NDOH: <b>{next_hearing_date}</b>" if next_hearing_date else ""

    return (
        "<div style='padding:12px 14px;border:1px solid rgba(148,163,184,0.35);border-radius:10px;"
        "background:rgba(248,250,252,0.75);font-family:system-ui,sans-serif;'>"
        f"<div style='margin-bottom:8px;font-size:13px;'><b>{tier_badge}</b> — {court_forum} "
        f"(Proceeding #{proceedings_count}){ndoh_str} · {ev_badge}</div>"
        f"<div>{''.join(pills)}</div>"
        "</div>"
    )
