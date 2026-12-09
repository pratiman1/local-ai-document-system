"""
nyayaflow/predictor.py
----------------------
Explainable Indian Judiciary Judgment & Relief Outcome Predictor.

Evaluates a matter transparently across 5 weighted pillars:
1. Fact & Chronology Coherence (20%)
2. Evidence Completeness (30%)
3. Statutory & Maintainability Fit (20%)
4. Drafting & Prayer Quality (15%)
5. Procedural & Opposing-Risk Posture (15%)

Produces:
- Overall Relief / Win Probability (0-100%)
- 5-pillar score breakdown
- 3 Scenarios (Best-Case, Most-Likely, Adverse Risk)
- Actionable Win-Probability Levers showing exact steps to improve the score
- Mandatory Ethical Guardrail Disclaimer

100% pure-Python — zero network calls, zero PySide6, zero `ui/` imports.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from nyayaflow.models import ApprovalStatus


ETHICAL_PREDICTOR_DISCLAIMER = (
    "Advisory Decision-Support Only — Judicial outcomes depend on judicial discretion, "
    "oral arguments, witness demeanor, and evolving Supreme Court/High Court precedents. "
    "Requires Advocate verification before advising clients."
)


def predict_case_outcome(
    *,
    matter: Dict[str, Any],
    evidence_audit: Dict[str, Any],
    chronology_events: List[Dict[str, Any]],
    drafts: List[Dict[str, Any]],
    hearings: List[Dict[str, Any]],
    limitation_audit: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Computes an explainable 5-pillar outcome prediction and actionable win levers."""
    levers: List[Dict[str, Any]] = []

    # 1. Fact & Chronology Coherence (0..20)
    fact_len = len((matter.get("fact_summary") or "").strip())
    ev_cnt = len(chronology_events)
    p_fact = 6.0 + min(6.0, (fact_len / 180.0) * 6.0) + min(8.0, ev_cnt * 2.0)
    p_fact = round(min(20.0, p_fact), 1)
    if ev_cnt < 3:
        levers.append({
            "gain_pct": "+6%",
            "action": "Build a complete dated Synopsis & List of Dates (3+ anchored events linked to source pages).",
            "pillar": "Fact & Chronology",
        })

    # 2. Evidence Completeness (0..30)
    comp_pct = float(evidence_audit.get("completeness_pct", 0.0))
    p_ev = round(30.0 * (comp_pct / 100.0), 1)
    for miss in (evidence_audit.get("missing_critical") or [])[:3]:
        levers.append({
            "gain_pct": "+10%",
            "action": f"Submit missing critical evidence: {miss['label']}.",
            "pillar": "Evidence Completeness",
        })

    # 3. Statutory & Maintainability Fit (0..20)
    statutes_cnt = len(matter.get("applicable_statutes") or [])
    p_stat = 10.0 + min(6.0, statutes_cnt * 2.0)
    if limitation_audit and limitation_audit.get("is_time_barred"):
        p_stat -= 9.0
        levers.append({
            "gain_pct": "+9%",
            "action": "File a reasoned Section 5 Condonation of Delay IA / plead Sec. 14/18 Limitation exclusion.",
            "pillar": "Statutory & Maintainability",
        })
    else:
        p_stat += 4.0
    p_stat = round(max(2.0, min(20.0, p_stat)), 1)
    if statutes_cnt == 0:
        levers.append({
            "gain_pct": "+5%",
            "action": "Attach governing BNS/IPC or CPC/Commercial statutes from the Local Legal Library.",
            "pillar": "Statutory & Maintainability",
        })

    # 4. Drafting & Prayer Quality (0..15)
    approved_drafts = [d for d in drafts if d.get("approval_status") == ApprovalStatus.APPROVED_BY_COUNSEL.value]
    if approved_drafts:
        p_draft = 15.0
    elif drafts:
        p_draft = 9.0
        levers.append({
            "gain_pct": "+6%",
            "action": "Complete Senior Advocate / AoR review and clear the Advocate Approval Gate on active drafts.",
            "pillar": "Drafting & Prayer",
        })
    else:
        p_draft = 4.0
        levers.append({
            "gain_pct": "+11%",
            "action": "Generate court-compliant Plaint / Petition / Bail Application in Drafting Studio.",
            "pillar": "Drafting & Prayer",
        })

    # 5. Procedural & Hearing Momentum (0..15)
    p_proc = 10.0
    adverse_hits = sum(
        1
        for h in hearings
        if any(w in (h.get("order_summary") or "").lower() for w in ("dismiss", "reject", "adverse", "cost imposed", "defect"))
    )
    favorable_hits = sum(
        1
        for h in hearings
        if any(w in (h.get("order_summary") or "").lower() for w in ("notice issued", "stay", "injunction", "interim", "allowed", "bail granted"))
    )
    p_proc = round(max(3.0, min(15.0, p_proc + favorable_hits * 2.5 - adverse_hits * 3.0)), 1)

    overall_pct = round(max(5.0, min(96.0, p_fact + p_ev + p_stat + p_draft + p_proc)), 1)

    if overall_pct >= 72.0:
        band = "🟢 Strong Position"
        most_likely = "High likelihood of securing primary/interim relief subject to oral arguments and proof of annexures."
    elif overall_pct >= 50.0:
        band = "🟡 Moderate / Contested"
        most_likely = "Notice & contested hearing likely; closing the evidence/drafting gaps below will materially strengthen relief prospects."
    else:
        band = "🔴 Vulnerable / Needs Fortification"
        most_likely = "High risk of preliminary objection, registry defect, or denial of interim relief until missing evidence & pleadings are fortified."

    cat = str(matter.get("case_category") or "Matter")
    scenarios = {
        "best_case": f"Court grants primary & interim relief in '{cat}' with favourable cost/direction order.",
        "most_likely": most_likely,
        "adverse_risk": (
            "Opposing counsel may press Order VII Rule 11 maintainability, Sec. 63 BSA admissibility objections, "
            "or limitation delay unless addressed proactively."
        ),
    }

    pillars = [
        {"name": "Fact & Chronology", "score": p_fact, "max": 20.0, "pct": round(p_fact / 20.0 * 100.0, 1)},
        {"name": "Evidence Completeness", "score": p_ev, "max": 30.0, "pct": round(p_ev / 30.0 * 100.0, 1)},
        {"name": "Statutory & Maintainability", "score": p_stat, "max": 20.0, "pct": round(p_stat / 20.0 * 100.0, 1)},
        {"name": "Drafting & Prayer Quality", "score": p_draft, "max": 15.0, "pct": round(p_draft / 15.0 * 100.0, 1)},
        {"name": "Procedural Posture", "score": p_proc, "max": 15.0, "pct": round(p_proc / 15.0 * 100.0, 1)},
    ]

    return {
        "overall_probability_pct": overall_pct,
        "strength_band": band,
        "pillars": pillars,
        "scenarios": scenarios,
        "actionable_levers": levers,
        "disclaimer": ETHICAL_PREDICTOR_DISCLAIMER,
    }
