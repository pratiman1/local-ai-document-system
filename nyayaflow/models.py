"""
nyayaflow/models.py
-------------------
Strongly typed Indian Judiciary domain enums, court hierarchy definitions,
lifecycle stages, and approval/verification statuses.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Tuple


class CourtTier(str, Enum):
    TIER_1_SUBORDINATE = "TIER_1_SUBORDINATE"
    TIER_2_HIGH_COURT = "TIER_2_HIGH_COURT"
    TIER_3_SUPREME_COURT = "TIER_3_SUPREME_COURT"


COURT_TIER_LABELS: Dict[str, str] = {
    CourtTier.TIER_1_SUBORDINATE.value: "Tier 1 — Subordinate / Trial Court & Tribunals",
    CourtTier.TIER_2_HIGH_COURT.value: "Tier 2 — High Court",
    CourtTier.TIER_3_SUPREME_COURT.value: "Tier 3 — Supreme Court of India",
}

COURT_FORUMS_BY_TIER: Dict[str, Tuple[str, ...]] = {
    CourtTier.TIER_1_SUBORDINATE.value: (
        "Civil Judge (Junior Division)",
        "Civil Judge (Senior Division)",
        "District Judge / District Court",
        "District Commercial Court",
        "Family Court",
        "Judicial Magistrate First Class (JMFC)",
        "Chief Judicial Magistrate (CJM)",
        "Sessions Court",
        "District Consumer Commission (DCDRC)",
        "State Consumer Commission (SCDRC)",
        "NCLT (Company Law Tribunal)",
        "DRT (Debt Recovery Tribunal)",
        "RERA Adjudicating Authority",
        "CAT (Central Administrative Tribunal)",
        "Labour Court / Industrial Tribunal",
    ),
    CourtTier.TIER_2_HIGH_COURT.value: (
        "High Court — Original Civil Side",
        "High Court — Commercial Appellate Division",
        "High Court — Civil Appellate Jurisdiction",
        "High Court — Criminal Appellate Jurisdiction",
        "High Court — Revisional Jurisdiction",
        "High Court — Writ Jurisdiction (Art. 226 / 227)",
        "High Court — Bail & Quashing (Sec. 528 BNSS / 482 CrPC)",
    ),
    CourtTier.TIER_3_SUPREME_COURT.value: (
        "Supreme Court — Special Leave Petition (Art. 136)",
        "Supreme Court — Constitutional Writ (Art. 32)",
        "Supreme Court — Statutory Civil Appeal",
        "Supreme Court — Statutory Criminal Appeal",
        "Supreme Court — Transfer Petition",
        "Supreme Court — Review / Curative Petition",
    ),
}


class LifecycleStage(str, Enum):
    COUNSEL_APPOINTED = "COUNSEL_APPOINTED"
    FACT_INTAKE = "FACT_INTAKE"
    FILING_DIARY = "FILING_DIARY"
    REGISTRY_SCRUTINY = "REGISTRY_SCRUTINY"
    FIRST_LISTING_NOTICE = "FIRST_LISTING_NOTICE"
    SERVICE_APPEARANCE = "SERVICE_APPEARANCE"
    PLEADINGS_EXCHANGE = "PLEADINGS_EXCHANGE"
    ISSUES_CHARGES = "ISSUES_CHARGES"
    EVIDENCE_TRIAL = "EVIDENCE_TRIAL"
    FINAL_ARGUMENTS = "FINAL_ARGUMENTS"
    JUDGMENT_DISPOSAL = "JUDGMENT_DISPOSAL"
    EXECUTION = "EXECUTION"
    ESCALATED = "ESCALATED"


LIFECYCLE_STAGE_ORDER: Tuple[str, ...] = (
    LifecycleStage.COUNSEL_APPOINTED.value,
    LifecycleStage.FACT_INTAKE.value,
    LifecycleStage.FILING_DIARY.value,
    LifecycleStage.REGISTRY_SCRUTINY.value,
    LifecycleStage.FIRST_LISTING_NOTICE.value,
    LifecycleStage.SERVICE_APPEARANCE.value,
    LifecycleStage.PLEADINGS_EXCHANGE.value,
    LifecycleStage.ISSUES_CHARGES.value,
    LifecycleStage.EVIDENCE_TRIAL.value,
    LifecycleStage.FINAL_ARGUMENTS.value,
    LifecycleStage.JUDGMENT_DISPOSAL.value,
    LifecycleStage.EXECUTION.value,
    LifecycleStage.ESCALATED.value,
)

LIFECYCLE_STAGE_LABELS: Dict[str, str] = {
    LifecycleStage.COUNSEL_APPOINTED.value: "0. Counsel Appointed",
    LifecycleStage.FACT_INTAKE.value: "1. Fact & Evidence Intake",
    LifecycleStage.FILING_DIARY.value: "2. Filing & Diary No.",
    LifecycleStage.REGISTRY_SCRUTINY.value: "3. Registry Scrutiny & Defects",
    LifecycleStage.FIRST_LISTING_NOTICE.value: "4. First Listing / Notice",
    LifecycleStage.SERVICE_APPEARANCE.value: "5. Service & Appearance",
    LifecycleStage.PLEADINGS_EXCHANGE.value: "6. Pleadings Exchange",
    LifecycleStage.ISSUES_CHARGES.value: "7. Issues / Charges Framed",
    LifecycleStage.EVIDENCE_TRIAL.value: "8. Evidence & Cross-Exam",
    LifecycleStage.FINAL_ARGUMENTS.value: "9. Final Arguments",
    LifecycleStage.JUDGMENT_DISPOSAL.value: "10. Judgment / Decree",
    LifecycleStage.EXECUTION.value: "11. Execution / Compliance",
    LifecycleStage.ESCALATED.value: "⬆️ Escalated to Higher Court",
}


class ApprovalStatus(str, Enum):
    DRAFT_NEEDS_ADVOCATE_VERIFICATION = "DRAFT_NEEDS_ADVOCATE_VERIFICATION"
    APPROVED_BY_COUNSEL = "APPROVED_BY_COUNSEL"
    FILED_IN_COURT = "FILED_IN_COURT"


class CitationVerificationStatus(str, Enum):
    VERIFIED = "Verified"
    UNVERIFIED = "Unverified — Confirm on SCC/Manupatra/IndianKanoon"


CASE_CATEGORIES: Tuple[str, ...] = (
    "Civil / Commercial Recovery Suit",
    "Summary Suit (Order XXXVII CPC)",
    "Criminal Complaint / FIR & Bail",
    "Quashing Petition (Sec. 528 BNSS / 482 CrPC)",
    "Writ Petition (Art. 226 / 32)",
    "Arbitration Petition (Sec. 9 / 11 / 34)",
    "Matrimonial / Family & Maintenance",
    "Consumer Dispute (DCDRC/SCDRC/NCDRC)",
    "Cheque Dishonour (Sec. 138 NI Act)",
    "Property / Specific Relief / Injunction",
    "Supreme Court SLP (Art. 136)",
)


@dataclass
class StatuteEntry:
    code: str
    section: str
    title: str
    chapter: str
    summary: str
    legacy_code: str = ""
    legacy_section: str = ""
    punishment: str = ""
    cognizable: str = "N/A"
    bailable: str = "N/A"
    triable_by: str = ""
    keywords: List[str] = field(default_factory=list)
