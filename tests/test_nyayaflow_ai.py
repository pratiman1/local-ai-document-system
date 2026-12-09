"""
tests/test_nyayaflow_ai.py
--------------------------
100% offline end-to-end verification for NyayaFlow AI:
1. Local Indian Legal Library (BNS<->IPC, BNSS<->CrPC, BSA<->IEA, CPC, Constitution) +
   pre/post July 1, 2024 criminal regime switching & Limitation/Jurisdiction engine.
2. Document Conversion -> NyayaFlow Bridge (`ingest_conversion_bundle`), automated
   chronology extraction with source page numbers, and Hybrid Case-History RAG
   (SQLite WAL + FTS5 + NumPy Vector + automatic pgvector fallback).
3. Proactive Evidence Master checklists, Multi-Case Reminder aggregator, and
   Explainable 5-Pillar Judgment Outcome Predictor (score rises as evidence/drafts complete).
4. 7-Persona Indian Legal RBAC enforcement (Clerk/Junior blocked from Approval Gate &
   Escalation; Senior Advocate/AoR allowed; Client strictly scoped).
5. Full Continuous Input-Output Loop: Stage 0 Conflict Check -> Stage 1-3 -> Stage 4
   Drafting + Approval Gate + Court PDF & DOCX Export -> Stage 5 Daily Order Delta ->
   1-Click Escalation (Tier 1 Subordinate -> Tier 2 High Court -> Tier 3 Supreme Court SLP).
6. Seeded realistic Indian demo matters, strict tenant isolation, and zero PySide6/ui imports.
"""

from __future__ import annotations

import sys
import zipfile
import io
from datetime import date
from pathlib import Path
from typing import Any, Dict

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from nyayaflow.bridge import ingest_conversion_bundle
from nyayaflow.case_rag import CaseHistoryRAG
from nyayaflow.db import NyayaFlowDB
from nyayaflow.drafter import generate_court_draft
from nyayaflow.evidence_master import audit_matter_evidence, collect_firm_reminders
from nyayaflow.exporter import export_draft_to_court_docx, export_draft_to_court_pdf
from nyayaflow.intelligence import (
    analyze_hearing_order,
    answer_case_history_query,
    run_case_intelligence_analysis,
)
from nyayaflow.legal_library import cross_map_criminal_section, get_library_stats, search_statutes
from nyayaflow.models import ApprovalStatus, CourtTier, LifecycleStage
from nyayaflow.predictor import predict_case_outcome
from nyayaflow.rbac import LegalRole, get_allowed_ui_sections, has_permission, require_permission
from nyayaflow.seed_demo import seed_indian_demo_matters
from nyayaflow.state_machine import CaseStateMachine, build_visual_workflow_html
from nyayaflow.statutes import compute_limitation_audit, determine_jurisdiction


# ---------------------------------------------------------------------------
# 1. Local Indian Statutory Library (IPC<->BNS) & Jurisdiction / Limitation
# ---------------------------------------------------------------------------

def test_01_local_indian_statutory_library_and_bns_ipc_cross_mapping() -> None:
    stats = get_library_stats()
    assert stats["total_sections"] >= 60
    assert stats["by_code"]["BNS"] >= 30
    assert stats["by_code"]["BNSS"] >= 10
    assert stats["by_code"]["BSA"] >= 4

    # Search by legacy IPC 420 -> finds BNS 318(4)
    hits_420 = search_statutes("420", code_filter="IPC")
    assert hits_420 and hits_420[0]["section"] == "318(4)"

    # Pre-July 2024 FIR selects IPC 420; Post-July 2024 FIR selects BNS 318(4)
    pre = cross_map_criminal_section("420", incident_or_fir_date=date(2023, 5, 10))
    post = cross_map_criminal_section("420", incident_or_fir_date=date(2024, 9, 10))
    assert "420 IPC" in pre["primary_citation"]
    assert "318(4) BNS" in post["primary_citation"]

    # Jurisdiction & Limitation checks
    jur = determine_jurisdiction(
        case_category="Civil / Commercial Recovery Suit",
        suit_value_inr=85_00_000.0,
        state="Delhi",
        city_district="New Delhi",
        against_government=True,
        urgent_interim_relief=False,
    )
    assert jur["recommended_tier"] == CourtTier.TIER_1_SUBORDINATE.value
    assert "Commercial Court" in jur["recommended_forum"]
    assert any("12A" in s for s in jur["mandatory_pre_litigation_steps"])
    assert any("80 CPC" in s for s in jur["mandatory_pre_litigation_steps"])

    lim_expired = compute_limitation_audit("Supreme Court SLP (Art. 136)", "2024-01-01", reference_date=date(2025, 1, 1))
    assert lim_expired["is_time_barred"] is True
    assert lim_expired["needs_condonation_sec5"] is True


# ---------------------------------------------------------------------------
# 2. Document Conversion Bridge & Hybrid Case-History RAG (SQLite + pgvector fallback)
# ---------------------------------------------------------------------------

def test_02_conversion_bridge_case_history_rag_and_pgvector_fallback(tmp_path: Path) -> None:
    db = NyayaFlowDB(tmp_path / "nf.db")
    # Simulate unreachable PostgreSQL pgvector URL -> must auto-fallback cleanly to SQLite WAL+FTS5+Vector
    rag = CaseHistoryRAG(
        tmp_path / "nf_rag.db",
        pgvector_url="postgresql://127.0.0.1:5432/nyayaflow",
        pg_connector=lambda url: (_ for _ in ()).throw(ConnectionRefusedError("postgres offline")),
    )
    st = rag.get_backend_status()
    assert st["pgvector_active"] is False
    assert "sqlite" in st["active_backend"]

    matter = db.create_matter(
        tenant_id="t1",
        title="Sharma Builders vs. Metro Infra",
        case_category="Civil / Commercial Recovery Suit",
        client_name="Sharma Builders",
        opposite_party="Metro Infra",
        suit_value_inr=45_00_000.0,
        cause_of_action_date="2025-02-01",
    )
    fake_bundle: Dict[str, Any] = {
        "original_filename": "hindi_contract_notice.pdf",
        "source_lang": "hin",
        "target_lang": "eng",
        "pages": [
            {
                "page_number": 1,
                "original_text": "अनुबंध दिनांक 15.01.2025 राशि ₹45,00,000।",
                "translated_text": "Signed Supply Contract executed on 15.01.2025 for ₹45,00,000 with GST Tax Invoices #INV-88.",
            },
            {
                "page_number": 2,
                "original_text": "कानूनी नोटिस दिनांक 10.03.2025।",
                "translated_text": "Legal Demand Notice served on 10.03.2025 along with Section 63 BSA electronic certificate.",
            },
        ],
    }

    res = ingest_conversion_bundle(db, rag, tenant_id="t1", matter_id=matter["matter_id"], bundle=fake_bundle)
    assert res["page_count"] == 2
    assert res["rag_chunks_indexed"] >= 2
    assert res["chronology_events_added"] >= 2

    # Hybrid RRF Case-History RAG retrieval returns exact page citation
    ans = answer_case_history_query(rag, tenant_id="t1", matter_id=matter["matter_id"], query="GST Tax Invoices 45,00,000")
    assert len(ans["hits"]) >= 1
    assert ans["hits"][0]["page_number"] == 1
    assert "Page 1" in ans["answer"]


# ---------------------------------------------------------------------------
# 3. Evidence Master, Multi-Case Reminders & Explainable Judgment Predictor
# ---------------------------------------------------------------------------

def test_03_evidence_master_reminders_and_explainable_judgment_predictor(tmp_path: Path) -> None:
    db = NyayaFlowDB(tmp_path / "nf.db")
    matter = db.create_matter(
        tenant_id="t1",
        title="Alpha vs. Beta",
        case_category="Civil / Commercial Recovery Suit",
        client_name="Alpha Corp",
        opposite_party="Beta Ltd",
        suit_value_inr=50_00_000.0,
        cause_of_action_date="2025-01-10",
        applicable_statutes=["CPC 20", "Contract Act 73"],
    )
    mid = matter["matter_id"]

    # Before evidence & draft: missing critical reminders fire & score is lower
    ev_before = audit_matter_evidence(matter, db.list_evidence_documents("t1", mid))
    assert ev_before["completeness_pct"] == 0.0
    assert len(ev_before["missing_critical"]) >= 3
    reminders = collect_firm_reminders(db, "t1")
    assert any(r["category"] == "Evidence Submission" for r in reminders)

    pred_before = predict_case_outcome(
        matter=matter, evidence_audit=ev_before, chronology_events=[], drafts=[], hearings=[]
    )

    # Submit complete evidence + approved draft -> win probability rises measurably
    db.add_evidence_document(
        "t1", mid, title="Complete Commercial Evidence Bundle",
        extracted_text="Signed contract, GST invoices, delivery challan, legal demand notice, Section 12A mediation non-starter report, Sec. 63 BSA certificate.",
    )
    db.add_chronology_event("t1", mid, event_date="2025-01-10", title="Contract signed")
    db.add_chronology_event("t1", mid, event_date="2025-02-10", title="Invoices raised")
    db.add_chronology_event("t1", mid, event_date="2025-03-10", title="Demand notice served")
    did = db.save_draft("t1", mid, template_name="Plaint", title="Commercial Plaint", content_markdown="# Plaint")
    db.approve_draft("t1", did, approved_by="Sr. Adv. Test")

    ev_after = audit_matter_evidence(matter, db.list_evidence_documents("t1", mid))
    assert ev_after["completeness_pct"] == 100.0
    pred_after = predict_case_outcome(
        matter=matter,
        evidence_audit=ev_after,
        chronology_events=db.list_chronology_events("t1", mid),
        drafts=db.list_drafts("t1", mid),
        hearings=[],
    )
    assert pred_after["overall_probability_pct"] > pred_before["overall_probability_pct"] + 20.0
    assert len(pred_after["pillars"]) == 5
    assert "Advisory" in pred_after["disclaimer"]


# ---------------------------------------------------------------------------
# 4. 7-Persona Indian Legal RBAC Enforcement
# ---------------------------------------------------------------------------

def test_04_seven_persona_indian_legal_rbac_enforcement() -> None:
    assert has_permission(LegalRole.SENIOR_ADVOCATE, "approve_drafts") is True
    assert has_permission(LegalRole.ADVOCATE_ON_RECORD, "approve_drafts") is True
    assert has_permission(LegalRole.JUNIOR_ASSOCIATE, "approve_drafts") is False
    assert has_permission(LegalRole.COURT_CLERK, "escalate_court_tier") is False
    assert has_permission(LegalRole.CLIENT, "view_outcome_predictor") is False

    with pytest.raises(PermissionError, match="Access Denied"):
        require_permission(LegalRole.JUNIOR_ASSOCIATE, "approve_drafts", "approve draft")
    with pytest.raises(PermissionError, match="Access Denied"):
        require_permission(LegalRole.COURT_CLERK, "escalate_court_tier", "escalate to High Court")

    client_secs = get_allowed_ui_sections(LegalRole.CLIENT)
    assert "intelligence_predictor" not in client_secs
    assert "drafting_studio" not in client_secs


# ---------------------------------------------------------------------------
# 5. Full Continuous Loop, Court Drafting/Export & 3-Tier Escalation
# ---------------------------------------------------------------------------

def test_05_full_continuous_loop_drafting_export_and_3tier_escalation(tmp_path: Path) -> None:
    db = NyayaFlowDB(tmp_path / "nf.db")
    sm = CaseStateMachine(db)

    m = db.create_matter(
        tenant_id="t1",
        title="State vs. Accused Demo",
        case_category="Criminal Complaint / FIR & Bail",
        client_name="Rohan Mehta",
        opposite_party="State of NCT of Delhi",
        fir_date="2024-08-15",
        applicable_statutes=["BNS 318(4)", "BNSS 482"],
        court_tier=CourtTier.TIER_1_SUBORDINATE.value,
        court_forum="Sessions Court",
    )
    mid = m["matter_id"]
    p1 = m["active_proceeding"]["proceeding_id"]

    # Conflict check catches opposite party reuse
    conf = db.check_conflict_of_interest("t1", "State of NCT of Delhi", "Rohan Mehta")
    assert conf["has_conflict"] is True

    # Generate Indian court draft + export PDF & DOCX
    intel = run_case_intelligence_analysis(m)
    assert all("Unverified" in p["verification_status"] for p in intel["precedents"])
    draft = generate_court_draft(template_name="Bail Application (Sec. 482 / 483 BNSS <-> Sec. 438 / 439 CrPC)", matter=m, intelligence=intel)
    pdf_bytes = export_draft_to_court_pdf(draft)
    docx_bytes = export_draft_to_court_docx(draft)
    assert pdf_bytes.startswith(b"%PDF")
    with zipfile.ZipFile(io.BytesIO(docx_bytes)) as zf:
        assert "word/document.xml" in zf.namelist()

    # Daily Order delta analysis
    delta = analyze_hearing_order(
        matter=m,
        proceeding=m["active_proceeding"],
        order_text="Bail application dismissed by Sessions Judge. Next date: 25-12-2026.",
    )
    assert delta["recommend_escalation"] is True
    assert delta["next_hearing_date"] == "25-12-2026"

    # Tier 1 -> Tier 2 High Court -> Tier 3 Supreme Court SLP
    esc_hc = sm.escalate_to_higher_court(
        tenant_id="t1", matter_id=mid, source_proceeding_id=p1,
        actor_user_id="sr1", actor_role=LegalRole.SENIOR_ADVOCATE.value,
        impugned_order_summary="Sessions order rejecting bail",
    )
    assert esc_hc["target_tier"] == CourtTier.TIER_2_HIGH_COURT.value
    esc_sc = sm.escalate_to_higher_court(
        tenant_id="t1", matter_id=mid, source_proceeding_id=esc_hc["new_proceeding_id"],
        actor_user_id="aor1", actor_role=LegalRole.ADVOCATE_ON_RECORD.value,
        impugned_order_summary="High Court order rejecting quashing",
    )
    assert esc_sc["target_tier"] == CourtTier.TIER_3_SUPREME_COURT.value
    full_m = db.get_matter("t1", mid)
    assert full_m is not None and len(full_m["proceedings"]) == 3
    html_wf = build_visual_workflow_html(
        current_stage=LifecycleStage.FILING_DIARY.value,
        court_tier=CourtTier.TIER_3_SUPREME_COURT.value,
        court_forum="Supreme Court — SLP (Art. 136)",
        proceedings_count=3,
    )
    assert "Supreme Court" in html_wf


# ---------------------------------------------------------------------------
# 6. Seed Demo Matters, Tenant Isolation & Headless Import Guard
# ---------------------------------------------------------------------------

def test_06_seed_demo_matters_tenant_isolation_and_headless_guard(tmp_path: Path) -> None:
    db = NyayaFlowDB(tmp_path / "nf.db")
    rag = CaseHistoryRAG(tmp_path / "nf_rag.db")
    seeded = seed_indian_demo_matters(db, rag, tenant_id="tenant_alpha")
    assert len(seeded) == 2
    assert len(db.list_matters("tenant_alpha")) == 2
    # Strict tenant isolation: tenant_beta sees 0 matters from tenant_alpha
    assert len(db.list_matters("tenant_beta")) == 0
    assert rag.get_chunk_count("tenant_alpha") >= 4
    assert rag.get_chunk_count("tenant_beta") == 0

    # Zero PySide6 / ui.* imports across entire nyayaflow package
    for py_file in sorted((_REPO_ROOT / "nyayaflow").rglob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        assert "import PySide6" not in src and "from PySide6" not in src
        assert "from ui." not in src and "import ui." not in src
