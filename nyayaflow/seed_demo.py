"""
nyayaflow/seed_demo.py
----------------------
Seeds 2 realistic, end-to-end Indian Judiciary demo matters demonstrating the full
Continuous Input-Output Loop, Multi-Tier Appellate Escalation, Case-History RAG,
and Evidence Master checklists:
- Matter A (Civil/Commercial): Apex Precision Components Pvt. Ltd. vs. Zenith Infrastructure Ltd.
  (District Commercial Court Gurugram/Delhi -> Delhi High Court Commercial Appellate Division).
- Matter B (Criminal/Constitutional): Rajeshwar Verma vs. State of NCT of Delhi
  (Sessions Court Bail -> High Court Art. 226 / Sec. 528 BNSS -> Supreme Court SLP Art. 136).

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from nyayaflow.case_rag import CaseHistoryRAG
from nyayaflow.db import NyayaFlowDB
from nyayaflow.drafter import generate_court_draft
from nyayaflow.intelligence import run_case_intelligence_analysis
from nyayaflow.models import CourtTier, LifecycleStage
from nyayaflow.rbac import LegalRole
from nyayaflow.state_machine import CaseStateMachine


def seed_indian_demo_matters(
    db: NyayaFlowDB,
    rag: Optional[CaseHistoryRAG],
    *,
    tenant_id: str,
    actor_user_id: str = "demo_partner",
) -> List[str]:
    """Idempotently seeds 2 realistic Indian legal matters for `tenant_id`."""
    existing_titles = {m["title"] for m in db.list_matters(tenant_id)}
    created_ids: List[str] = []
    sm = CaseStateMachine(db)

    # ---- Matter A: Civil / Commercial Recovery Suit (Tier 1 -> Tier 2 HC Appeal) ----
    title_a = "Apex Precision Components Pvt. Ltd. vs. Zenith Infrastructure Ltd."
    if title_a not in existing_titles:
        m_a = db.create_matter(
            tenant_id=tenant_id,
            title=title_a,
            case_category="Civil / Commercial Recovery Suit",
            client_name="Apex Precision Components Pvt. Ltd.",
            opposite_party="Zenith Infrastructure Ltd.",
            state="Delhi",
            city_district="Gurugram / New Delhi",
            suit_value_inr=85_00_000.0,
            cause_of_action_date="2025-03-15",
            urgent_interim_relief=True,
            fact_summary=(
                "Plaintiff supplied precision hydraulic valves worth ₹85,00,000 under Supply Contract dated 10.01.2025. "
                "Defendant accepted delivery without demur under GST Invoices #INV-401 to #INV-406, issued balance confirmation, "
                "but defaulted on payment despite statutory legal demand notice dated 20.04.2025."
            ),
            applicable_statutes=["CPC 20", "CPC Order XXXIX Rules 1 & 2", "Commercial Courts Act 12A", "Contract Act 73", "BSA 63"],
            court_tier=CourtTier.TIER_1_SUBORDINATE.value,
            court_forum="District Commercial Court",
            case_number="CS (COMM) 412/2025",
            owner_user_id=actor_user_id,
        )
        mid_a = m_a["matter_id"]
        pid_a = m_a["active_proceeding"]["proceeding_id"]
        db.add_counsel(tenant_id, mid_a, advocate_name="Sr. Adv. Vikramaditya Rao", legal_role=LegalRole.SENIOR_ADVOCATE.value, enrollment_no="D/1124/2004", vakalatnama_status="Executed & Filed")
        db.add_counsel(tenant_id, mid_a, advocate_name="Adv. Meera Nair", legal_role=LegalRole.JUNIOR_ASSOCIATE.value, enrollment_no="D/4418/2019", vakalatnama_status="Memo of Appearance")

        doc_a1 = db.add_evidence_document(
            tenant_id, mid_a,
            title="Supply Contract & GST Invoices #INV-401-406 (Converted PDF)",
            doc_role="Primary Contract & Invoices",
            annexure_label="Annexure P-1",
            page_count=3,
            extracted_text=(
                "Supply Contract dated 10.01.2025 between Apex Precision Components Pvt. Ltd. and Zenith Infrastructure Ltd. "
                "Total contract value ₹85,00,000. GST Invoices #INV-401 to #INV-406 delivered on 15.03.2025 with signed delivery challans."
            ),
            pages=[
                {"page_number": 1, "translated_text": "Supply Contract dated 10.01.2025 for ₹85,00,000 precision valves."},
                {"page_number": 2, "translated_text": "GST Tax Invoices #INV-401 to #INV-406 and delivery challans dated 15.03.2025."},
                {"page_number": 3, "translated_text": "Legal Demand Notice dated 20.04.2025 and DLSA Section 12A Mediation Non-Starter Report."},
            ],
            from_conversion_pipeline=True,
        )
        if rag is not None:
            rag.index_document_pages(
                tenant_id=tenant_id, matter_id=mid_a, doc_id=doc_a1,
                doc_title="Supply Contract & GST Invoices (Annexure P-1)",
                pages=[
                    {"page_number": 1, "translated_text": "Supply Contract dated 10.01.2025 for ₹85,00,000 precision valves between Apex and Zenith."},
                    {"page_number": 2, "translated_text": "GST Tax Invoices #INV-401 to #INV-406 and signed delivery challans dated 15.03.2025."},
                    {"page_number": 3, "translated_text": "Legal Demand Notice dated 20.04.2025 and Section 12A Mediation Non-Starter Report."},
                ],
            )
        db.add_chronology_event(tenant_id, mid_a, event_date="2025-01-10", title="Execution of Supply Contract (₹85 Lakhs)", source_doc_id=doc_a1, source_page=1)
        db.add_chronology_event(tenant_id, mid_a, event_date="2025-03-15", title="Delivery of Valves & GST Invoices #INV-401-406", source_doc_id=doc_a1, source_page=2)
        db.add_chronology_event(tenant_id, mid_a, event_date="2025-04-20", title="Statutory Legal Demand Notice Served", source_doc_id=doc_a1, source_page=3)

        intel_a = run_case_intelligence_analysis(m_a)
        db.save_jurisdiction_analysis(tenant_id, mid_a, intel_a)
        drf_a = generate_court_draft(template_name="Plaint (Civil / Commercial Suit)", matter=m_a, intelligence=intel_a)
        drf_id_a = db.save_draft(tenant_id, mid_a, template_name=drf_a["template_name"], title=drf_a["title"], content_markdown=drf_a["content_markdown"], citations=drf_a["citations"], proceeding_id=pid_a, created_by=actor_user_id)
        db.approve_draft(tenant_id, drf_id_a, approved_by="Sr. Adv. Vikramaditya Rao")

        db.add_hearing(
            tenant_id, mid_a, pid_a,
            hearing_date="2025-07-18",
            order_summary="Interim injunction vacated on technical ground of Sec. 12A urgency; Written Statement taken on record.",
            next_hearing_date="2026-12-20",
            compliance_deadlines=["File Commercial Appeal FAO(COMM) before Delhi High Court within 60 days"],
            recommended_next_action="Escalate to High Court Commercial Appellate Division",
        )
        sm.escalate_to_higher_court(
            tenant_id=tenant_id, matter_id=mid_a, source_proceeding_id=pid_a,
            actor_user_id=actor_user_id, actor_role=LegalRole.MANAGING_PARTNER.value,
            impugned_order_summary="Order dated 18.07.2025 vacating Order XXXIX interim injunction.",
            grounds_of_challenge=["Signed delivery challans & balance confirmation ignored", "Urgent dissipation of assets established"],
            target_forum="High Court — Commercial Appellate Division",
            case_number="FAO (COMM) 188/2025",
        )
        created_ids.append(mid_a)

    # ---- Matter B: Criminal / Constitutional (Tier 1 Sessions -> Tier 2 HC -> Tier 3 SC SLP) ----
    title_b = "Rajeshwar Verma vs. State of NCT of Delhi"
    if title_b not in existing_titles:
        m_b = db.create_matter(
            tenant_id=tenant_id,
            title=title_b,
            case_category="Criminal Complaint / FIR & Bail",
            client_name="Rajeshwar Verma",
            opposite_party="State of NCT of Delhi & Anr.",
            state="Delhi",
            city_district="New Delhi",
            cause_of_action_date="2024-09-12",
            fir_date="2024-09-12",
            against_government=True,
            urgent_interim_relief=True,
            fact_summary=(
                "Post-July 2024 FIR No. 294/2024 registered at PS Connaught Place u/s 318(4) BNS (corresponding to 420 IPC) "
                "and 316(2) BNS (406 IPC) arising out of a purely civil commercial dealership dispute. No Sec. 35 BNSS notice served."
            ),
            applicable_statutes=["BNS 318(4)", "BNS 316(2)", "BNSS 35", "BNSS 482", "BNSS 528", "Constitution Article 136"],
            court_tier=CourtTier.TIER_1_SUBORDINATE.value,
            court_forum="Sessions Court",
            case_number="BAIL APPLN. 908/2024",
            owner_user_id=actor_user_id,
        )
        mid_b = m_b["matter_id"]
        pid_b1 = m_b["active_proceeding"]["proceeding_id"]
        db.add_counsel(tenant_id, mid_b, advocate_name="AoR Siddharth Kulkarni", legal_role=LegalRole.ADVOCATE_ON_RECORD.value, enrollment_no="AOR/2194", vakalatnama_status="Executed & Filed")

        doc_b1 = db.add_evidence_document(
            tenant_id, mid_b,
            title="FIR No. 294/2024 (Hindi -> English Converted Copy)",
            doc_role="Impugned FIR & Remand Order",
            annexure_label="Annexure P-1",
            source_lang="hin",
            target_lang="eng",
            page_count=2,
            extracted_text=(
                "FIR No. 294/2024 dated 12.09.2024 PS Connaught Place under Section 318(4) BNS (420 IPC) & 316(2) BNS (406 IPC). "
                "Dealership accounting dispute; accused has clean antecedents and joined investigation."
            ),
            pages=[
                {"page_number": 1, "translated_text": "FIR No. 294/2024 dated 12.09.2024 u/s 318(4) BNS (420 IPC) — commercial dealership dispute."},
                {"page_number": 2, "translated_text": "Sessions Court bail rejection order dated 05.10.2024; clean antecedents affidavit & surety annexed."},
            ],
            from_conversion_pipeline=True,
        )
        if rag is not None:
            rag.index_document_pages(
                tenant_id=tenant_id, matter_id=mid_b, doc_id=doc_b1,
                doc_title="FIR No. 294/2024 & Sessions Order (Annexure P-1)",
                pages=[
                    {"page_number": 1, "translated_text": "FIR No. 294/2024 dated 12.09.2024 u/s 318(4) BNS (420 IPC) — purely civil dealership dispute."},
                    {"page_number": 2, "translated_text": "Sessions Court rejected anticipatory bail on 05.10.2024 without considering Sec. 35 BNSS (41A CrPC) notice."},
                ],
            )
        db.add_chronology_event(tenant_id, mid_b, event_date="2024-09-12", title="Registration of FIR No. 294/2024 u/s 318(4) BNS", source_doc_id=doc_b1, source_page=1)
        db.add_chronology_event(tenant_id, mid_b, event_date="2024-10-05", title="Sessions Court Rejected Bail Application", source_doc_id=doc_b1, source_page=2)

        esc_hc = sm.escalate_to_higher_court(
            tenant_id=tenant_id, matter_id=mid_b, source_proceeding_id=pid_b1,
            actor_user_id=actor_user_id, actor_role=LegalRole.MANAGING_PARTNER.value,
            impugned_order_summary="Sessions Court Order dated 05.10.2024 declining bail u/s 482 BNSS.",
            grounds_of_challenge=["Non-compliance with Sec. 35 BNSS (Arnesh Kumar)", "Purely civil commercial dispute cloaked as criminal FIR"],
            target_forum="High Court — Bail & Quashing (Sec. 528 BNSS / 482 CrPC)",
            case_number="CRL.M.C. 5120/2024",
        )
        sm.escalate_to_higher_court(
            tenant_id=tenant_id, matter_id=mid_b, source_proceeding_id=esc_hc["new_proceeding_id"],
            actor_user_id=actor_user_id, actor_role=LegalRole.MANAGING_PARTNER.value,
            impugned_order_summary="High Court order declining interim stay in CRL.M.C. 5120/2024.",
            grounds_of_challenge=["Substantial question of law under Sec. 35 BNSS & Bhajan Lal quashing parameters"],
            target_forum="Supreme Court — Special Leave Petition (Art. 136)",
            case_number="SLP (CRL.) DIARY NO. 44812/2025",
        )
        created_ids.append(mid_b)

    return created_ids
