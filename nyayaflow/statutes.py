"""
nyayaflow/statutes.py
---------------------
Deterministic Indian Legal Classification, Territorial/Pecuniary Jurisdiction Engine,
Limitation Act (1963) Calculator, and Mandatory Pre-Litigation Compliance Auditor.

100% pure-Python — zero network calls, zero PySide6, zero `ui/` imports.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional

from nyayaflow.legal_library import BNS_EFFECTIVE_DATE, cross_map_criminal_section
from nyayaflow.models import CourtTier

# Prescribed limitation periods (Limitation Act, 1963 & statutory rules) in days
LIMITATION_RULES_DAYS: Dict[str, Dict[str, Any]] = {
    "Civil / Commercial Recovery Suit": {"days": 365 * 3, "article": "Art. 19 / Art. 55 Limitation Act, 1963 (3 Years)"},
    "Summary Suit (Order XXXVII CPC)": {"days": 365 * 3, "article": "Art. 19 / Art. 31 Limitation Act, 1963 (3 Years)"},
    "Property / Specific Relief / Injunction": {"days": 365 * 3, "article": "Art. 54 / Art. 58 Limitation Act, 1963 (3 Years)"},
    "Consumer Dispute (DCDRC/SCDRC/NCDRC)": {"days": 365 * 2, "article": "Sec. 69 Consumer Protection Act, 2019 (2 Years)"},
    "Arbitration Petition (Sec. 9 / 11 / 34)": {"days": 90, "article": "Sec. 34(3) Arbitration Act, 1996 (3 Months + 30d max)"},
    "Cheque Dishonour (Sec. 138 NI Act)": {"days": 30, "article": "Sec. 142(1)(b) NI Act, 1881 (30 Days from expiry of 15d notice)"},
    "Supreme Court SLP (Art. 136)": {"days": 90, "article": "Art. 133 Limitation Act, 1963 (90 Days from HC Judgment)"},
    "High Court Civil Appeal": {"days": 90, "article": "Art. 116(a) Limitation Act, 1963 (90 Days)"},
    "District Court Appeal": {"days": 30, "article": "Art. 116(b) Limitation Act, 1963 (30 Days)"},
    "Writ Petition (Art. 226 / 32)": {"days": 365, "article": "No strict bar — Doctrine of Laches (explain delay > 1 Year)"},
    "Criminal Complaint / FIR & Bail": {"days": 365 * 3, "article": "Sec. 514 BNSS / Sec. 468 CrPC (No bar for offences > 3 yrs)"},
    "Quashing Petition (Sec. 528 BNSS / 482 CrPC)": {"days": 365 * 3, "article": "Inherent jurisdiction — file promptly without laches"},
    "Matrimonial / Family & Maintenance": {"days": 365 * 3, "article": "Continuing cause of action (Family Courts Act / Sec. 144 BNSS)"},
}


def parse_iso_date(val: Optional[str]) -> Optional[date]:
    raw = (val or "").strip()
    if not raw:
        return None
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%d.%m.%Y"):
        try:
            return datetime.strptime(raw[:10], fmt).date()
        except ValueError:
            continue
    return None


def compute_limitation_audit(
    case_category: str,
    cause_of_action_date: Optional[str],
    *,
    reference_date: Optional[date] = None,
) -> Dict[str, Any]:
    """Computes Limitation Act deadline, remaining days, and Sec. 5 condonation need."""
    rule = LIMITATION_RULES_DAYS.get(
        case_category,
        {"days": 365 * 3, "article": "Art. 113 Limitation Act, 1963 (3 Years Residuary)"},
    )
    ref = reference_date or date.today()
    coa = parse_iso_date(cause_of_action_date)
    if coa is None:
        return {
            "article": rule["article"],
            "cause_of_action_date": "",
            "deadline_date": "",
            "days_remaining": None,
            "is_time_barred": False,
            "needs_condonation_sec5": False,
            "status_label": "⚠️ Cause of Action date not provided — verify limitation manually.",
        }

    deadline = coa + timedelta(days=int(rule["days"]))
    remaining = (deadline - ref).days
    is_barred = remaining < 0
    needs_sec5 = is_barred and ("Appeal" in case_category or "SLP" in case_category or "Writ" in case_category or "Arbitration" in case_category)

    if is_barred:
        lbl = (
            f"🔴 EXPIRED {abs(remaining)} day(s) ago ({deadline.isoformat()}) — "
            + ("File Section 5 Condonation of Delay IA." if needs_sec5 else "Suit may face Order VII Rule 11(d) limitation bar unless exclusion u/s 14/18/19 applies.")
        )
    elif remaining <= 30:
        lbl = f"🟠 URGENT: Only {remaining} day(s) left (Deadline: {deadline.isoformat()})."
    else:
        lbl = f"🟢 Within Limitation ({remaining} day(s) remaining; Deadline: {deadline.isoformat()})."

    return {
        "article": rule["article"],
        "cause_of_action_date": coa.isoformat(),
        "deadline_date": deadline.isoformat(),
        "days_remaining": remaining,
        "is_time_barred": is_barred,
        "needs_condonation_sec5": needs_sec5,
        "status_label": lbl,
    }


def determine_jurisdiction(
    *,
    case_category: str,
    suit_value_inr: float = 0.0,
    state: str = "Delhi",
    city_district: str = "",
    against_government: bool = False,
    urgent_interim_relief: bool = False,
    fir_date: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Determines Territorial, Pecuniary, and Subject-Matter Jurisdiction + Mandatory
    Pre-Litigation Steps under Indian law.
    """
    st = (state or "Delhi").strip()
    val = max(0.0, float(suit_value_inr or 0.0))
    cat = (case_category or "Civil / Commercial Recovery Suit").strip()
    pre_lit_steps: List[str] = []

    # 1. Subject-Matter & Pecuniary Forum Selection
    if "SLP" in cat:
        tier = CourtTier.TIER_3_SUPREME_COURT.value
        forum = "Supreme Court — Special Leave Petition (Art. 136)"
        pecuniary_note = "Constitutional discretionary appellate jurisdiction (no pecuniary bar)."
    elif "Writ" in cat:
        tier = CourtTier.TIER_2_HIGH_COURT.value
        forum = f"High Court of {st} — Writ Jurisdiction (Art. 226 / 227)"
        pecuniary_note = "Extraordinary constitutional jurisdiction (no pecuniary limit)."
    elif "Quashing" in cat:
        tier = CourtTier.TIER_2_HIGH_COURT.value
        forum = f"High Court of {st} — Bail & Quashing (Sec. 528 BNSS / 482 CrPC)"
        pecuniary_note = "Inherent criminal jurisdiction vested exclusively in the High Court."
    elif "Criminal" in cat:
        tier = CourtTier.TIER_1_SUBORDINATE.value
        forum = f"Sessions Court / CJM / JMFC ({city_district or st})"
        pecuniary_note = "Criminal jurisdiction governed by offence triability & police station limits (Sec. 197–209 BNSS / 177–189 CrPC)."
    elif "Consumer" in cat:
        tier = CourtTier.TIER_1_SUBORDINATE.value
        if val <= 50_00_000:
            forum = f"District Consumer Commission (DCDRC — {city_district or st})"
            pecuniary_note = "Consideration paid <= ₹50 Lakhs (Consumer Protection Act, 2019)."
        elif val <= 2_00_00_000:
            forum = f"State Consumer Commission (SCDRC — {st})"
            pecuniary_note = "Consideration paid > ₹50 Lakhs up to ₹2 Crore."
        else:
            forum = "National Consumer Commission (NCDRC — New Delhi)"
            pecuniary_note = "Consideration paid > ₹2 Crore."
    elif "Cheque" in cat or "138" in cat:
        tier = CourtTier.TIER_1_SUBORDINATE.value
        forum = f"Judicial Magistrate First Class (JMFC — Payee Bank Branch Jurisdiction, {city_district or st})"
        pecuniary_note = "Sec. 142(2) NI Act: Court having local jurisdiction over payee's bank branch."
        pre_lit_steps.append("Mandatory 15-day Statutory Demand Notice u/s 138(b) NI Act within 30 days of bank return memo.")
    elif "Matrimonial" in cat or "Family" in cat:
        tier = CourtTier.TIER_1_SUBORDINATE.value
        forum = f"Family Court ({city_district or st})"
        pecuniary_note = "Exclusive jurisdiction under Sec. 7 Family Courts Act, 1984."
    elif "Arbitration" in cat:
        tier = CourtTier.TIER_2_HIGH_COURT.value if (st.lower() == "delhi" and val > 2_00_00_000) else CourtTier.TIER_1_SUBORDINATE.value
        forum = (
            f"High Court of {st} — Commercial / Original Side (Arbitration)"
            if tier == CourtTier.TIER_2_HIGH_COURT.value
            else f"District Commercial Court ({city_district or st})"
        )
        pecuniary_note = "Seat of Arbitration determines supervisory court (Sec. 2(1)(e) Arbitration Act)."
        pre_lit_steps.append("Serve Section 21 Arbitration Invocation Notice before filing Sec. 11 appointment petition.")
    else:
        # Civil / Commercial / Summary / Specific Relief
        if st.lower() == "delhi" and val > 2_00_00_000:
            tier = CourtTier.TIER_2_HIGH_COURT.value
            forum = "High Court of Delhi — Original Civil / Commercial Side"
            pecuniary_note = f"Suit valuation ₹{val:,.0f} exceeds ₹2 Crore Delhi High Court Original Side threshold."
        elif val >= 3_00_000 and ("Commercial" in cat or "Recovery" in cat or "Summary" in cat):
            tier = CourtTier.TIER_1_SUBORDINATE.value
            forum = f"District Commercial Court ({city_district or st})"
            pecuniary_note = f"Commercial dispute >= ₹3,00,000 specified value (Commercial Courts Act, 2015)."
            if not urgent_interim_relief:
                pre_lit_steps.append(
                    "Mandatory Section 12A Commercial Courts Act Pre-Institution Mediation (obtain Non-Starter Report before filing)."
                )
            else:
                pre_lit_steps.append(
                    "Section 12A Mediation exemption claimed due to Urgent Interim Relief — plead urgency specifically in Plaint & Order XXXIX IA."
                )
        elif val <= 3_00_000:
            tier = CourtTier.TIER_1_SUBORDINATE.value
            forum = f"Civil Judge (Junior Division) ({city_district or st})"
            pecuniary_note = f"Suit valuation ₹{val:,.0f} within Civil Judge (Jr. Div.) pecuniary jurisdiction."
        else:
            tier = CourtTier.TIER_1_SUBORDINATE.value
            forum = f"District Judge / Civil Judge (Senior Division) ({city_district or st})"
            pecuniary_note = f"Suit valuation ₹{val:,.0f} within District / Civil Judge (Sr. Div.) jurisdiction."

    if against_government:
        pre_lit_steps.append(
            "Mandatory Section 80 CPC 60-day prior written notice to Government / Public Officer (or seek leave u/s 80(2) CPC for urgent relief)."
        )

    # Criminal regime check if FIR date is supplied
    fir_d = parse_iso_date(fir_date)
    criminal_regime = (
        "BNS / BNSS / BSA (2023)"
        if (fir_d is None or fir_d >= BNS_EFFECTIVE_DATE)
        else "Legacy IPC / CrPC / IEA (Pre-July 1, 2024 FIR)"
    )

    territorial_basis = (
        f"Territorial jurisdiction lies at {city_district or st} under Section 20 CPC "
        "(place where cause of action arose or defendant resides/carries on business) "
        if tier != CourtTier.TIER_3_SUPREME_COURT.value and "Criminal" not in cat
        else (
            f"Pan-India appellate jurisdiction at New Delhi (Article 136 Constitution)."
            if tier == CourtTier.TIER_3_SUPREME_COURT.value
            else f"Police station / place of occurrence limits at {city_district or st} (Sec. 197 BNSS / 177 CrPC)."
        )
    )

    return {
        "recommended_tier": tier,
        "recommended_forum": forum,
        "territorial_jurisdiction": territorial_basis,
        "pecuniary_jurisdiction": pecuniary_note,
        "criminal_regime": criminal_regime,
        "mandatory_pre_litigation_steps": pre_lit_steps,
    }


def map_statute_list(sections: List[str], *, fir_date: Optional[str] = None) -> List[Dict[str, Any]]:
    fir_d = parse_iso_date(fir_date)
    return [cross_map_criminal_section(s, incident_or_fir_date=fir_d) for s in sections if (s or "").strip()]
