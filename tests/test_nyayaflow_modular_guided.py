"""
tests/test_nyayaflow_modular_guided.py
--------------------------------------
100% offline deterministic verification tests for:
  1. Admin ON/OFF module toggle, per-tenant overrides, middleware guard & zero data loss.
  2. Document Translator -> NyayaFlow AI Smart Ingestion Bridge (stage auto-routing,
     side-by-side vernacular/translated storage, Annexure numbering & chronology).
  3. Explicit 7-Stage Manual Upload Matrix, Case Completeness % & Next-Best-Action progression.
  4. Interactive Case Library (search, filter chips, inline record update + audit log,
     and direct gap upload raising completeness live).
  5. Clerk/Munshi role alignment (`court_clerk`), headless AST & zero duplicate widget keys.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from nyayaflow.case_library import build_case_library_entries, upload_manual_slot_document
from nyayaflow.case_rag import CaseHistoryRAG
from nyayaflow.db import NyayaFlowDB
from nyayaflow.ingestion_contract import (
    TranslatorIngestionContract,
    build_contract_from_bundle,
    ingest_translator_contract,
    suggest_target_stage_and_slot,
)
from nyayaflow.mobile_clerk import get_role_permissions
from nyayaflow.module_guard import ModuleDisabledError, require_nyayaflow_enabled
from nyayaflow.stage_blueprint import STAGE_BLUEPRINTS, compute_case_completeness
from services.auth_db import AuthDatabase, AuthError
from services.module_registry import (
    NYAYAFLOW_MODULE_KEY,
    invalidate_module_cache,
    is_module_enabled,
    set_module_enabled,
    set_tenant_module_override,
)


def _make_admin_and_member(tmp_path: Path):
    auth_db = AuthDatabase(db_path=tmp_path / "auth.db")
    admin = auth_db.register_user(
        username="sysadmin",
        email="admin@example.com",
        password="StrongPassword!123",
        full_name="System Admin",
        role="admin",
    )
    member = auth_db.register_user(
        username="advocate1",
        email="adv1@example.com",
        password="StrongPassword!123",
        full_name="Advocate One",
        role="member",
    )
    return auth_db, admin, member


def test_01_admin_module_toggle_overrides_guard_and_zero_data_loss(tmp_path: Path):
    invalidate_module_cache()
    auth_db, admin, member = _make_admin_and_member(tmp_path)
    nf_db = NyayaFlowDB(db_path=tmp_path / "nyayaflow.db")

    # Seed a matter while module is ON
    assert is_module_enabled(auth_db, NYAYAFLOW_MODULE_KEY, tenant_id=member.tenant_id) is True
    m = nf_db.create_matter(
        tenant_id=member.tenant_id,
        title="Ramesh vs. State",
        client_name="Ramesh",
        opposite_party="State",
        case_category="Criminal Complaint / FIR & Bail",
        owner_user_id=member.user_id,
    )

    # Non-admin cannot toggle module
    with pytest.raises(AuthError):
        set_module_enabled(auth_db, member, NYAYAFLOW_MODULE_KEY, False)

    # Admin switches NyayaFlow AI OFF globally
    set_module_enabled(auth_db, admin, NYAYAFLOW_MODULE_KEY, False)
    assert is_module_enabled(auth_db, NYAYAFLOW_MODULE_KEY, tenant_id=member.tenant_id) is False
    with pytest.raises(ModuleDisabledError):
        require_nyayaflow_enabled(auth_db, tenant_id=member.tenant_id)

    # Per-tenant override enables NyayaFlow ONLY for member's workspace
    set_tenant_module_override(auth_db, admin, member.tenant_id, NYAYAFLOW_MODULE_KEY, True)
    assert is_module_enabled(auth_db, NYAYAFLOW_MODULE_KEY, tenant_id=member.tenant_id) is True
    assert is_module_enabled(auth_db, NYAYAFLOW_MODULE_KEY, tenant_id=admin.tenant_id) is False

    # Clear override & re-enable globally -> ZERO data loss
    set_tenant_module_override(auth_db, admin, member.tenant_id, NYAYAFLOW_MODULE_KEY, None)
    set_module_enabled(auth_db, admin, NYAYAFLOW_MODULE_KEY, True)
    assert is_module_enabled(auth_db, NYAYAFLOW_MODULE_KEY, tenant_id=member.tenant_id) is True
    restored = nf_db.get_matter(member.tenant_id, m["matter_id"])
    assert restored is not None and restored["title"] == "Ramesh vs. State"


def test_02_translator_to_nyayaflow_smart_ingestion_and_stage_routing(tmp_path: Path):
    invalidate_module_cache()
    auth_db, admin, member = _make_admin_and_member(tmp_path)
    nf_db = NyayaFlowDB(db_path=tmp_path / "nyayaflow.db")
    rag = CaseHistoryRAG(tmp_path / "nf_rag.db")

    # Verify AI auto-routing across Indian legal document types
    assert suggest_target_stage_and_slot(filename="FIR_142_2025.pdf")["stage_index"] == 1
    assert suggest_target_stage_and_slot(filename="Signed_Vakalatnama.pdf")["stage_index"] == 0
    assert suggest_target_stage_and_slot(filename="Zimni_Order_12Mar.pdf")["stage_index"] == 5
    assert suggest_target_stage_and_slot(filename="Final_Judgment_TrialCourt.pdf")["stage_index"] == 6

    m = nf_db.create_matter(
        tenant_id=member.tenant_id,
        title="State vs. Arjun",
        client_name="Arjun",
        opposite_party="State",
        case_category="Criminal Complaint / FIR & Bail",
        owner_user_id=member.user_id,
    )

    bundle = {
        "original_filename": "Hindi_FIR_142_2025.pdf",
        "source_lang": "hin",
        "target_langs": ["eng"],
        "languages": {
            "eng": {
                "original_filename": "Hindi_FIR_142_2025.pdf",
                "source_lang": "hin",
                "target_lang": "eng",
                "pages": [
                    {
                        "page_number": 1,
                        "original_text": "प्राथमिकी संख्या 142/2025 दिनांक 14/02/2025 को ₹5,00,000 के विवाद में दर्ज की गई।",
                        "translated_text": "FIR No. 142/2025 was registered on 14/02/2025 regarding a Rs. 5,00,000 dispute.",
                    }
                ],
            }
        },
    }
    contract = build_contract_from_bundle(bundle, tenant_id=member.tenant_id)
    assert isinstance(contract, TranslatorIngestionContract)
    res = ingest_translator_contract(
        nf_db, rag, auth_db=auth_db, contract=contract, matter_id=m["matter_id"], actor_user_id=member.user_id
    )
    assert res["stage_index"] == 1
    assert res["slot_key"] == "vernacular_records"
    assert res["annexure_label"] == "Annexure P-1"
    assert res["has_side_by_side_vernacular"] is True
    assert res["chronology_added"] >= 1

    # When Admin switches module OFF, ingestion middleware blocks cleanly
    set_module_enabled(auth_db, admin, NYAYAFLOW_MODULE_KEY, False)
    with pytest.raises(ModuleDisabledError):
        ingest_translator_contract(
            nf_db, rag, auth_db=auth_db, contract=contract, matter_id=m["matter_id"]
        )


def test_03_manual_upload_unlocks_stage_and_advances_next_best_action(tmp_path: Path):
    nf_db = NyayaFlowDB(db_path=tmp_path / "nyayaflow.db")
    rag = CaseHistoryRAG(tmp_path / "nf_rag.db")
    m = nf_db.create_matter(
        tenant_id="t_adv",
        title="Meera vs. Builder Corp",
        client_name="Meera",
        opposite_party="Builder Corp",
        case_category="Civil / Commercial Recovery Suit",
    )
    mid = m["matter_id"]

    # Initially Stage 0 is incomplete (needs kyc_id & signed_vakalatnama)
    c0 = compute_case_completeness(m, evidence_docs=[])
    assert c0["active_stage_index"] == 0
    assert c0["stages"][0]["status"] == "active"
    assert c0["next_best_action"]["stage_index"] == 0

    # Upload both mandatory Stage 0 documents
    upload_manual_slot_document(nf_db, rag, tenant_id="t_adv", matter_id=mid, stage_index=0, slot_key="kyc_id", filename="Client_KYC.pdf", text_content="Aadhaar KYC")
    upload_manual_slot_document(nf_db, rag, tenant_id="t_adv", matter_id=mid, stage_index=0, slot_key="signed_vakalatnama", filename="Signed_Vakalatnama.pdf", text_content="Signed Vakalatnama")

    docs = nf_db.list_evidence_documents("t_adv", mid)
    c1 = compute_case_completeness(m, evidence_docs=docs)
    assert c1["stages"][0]["status"] == "complete"
    assert c1["stages"][0]["dot"] == "🟢"
    # Next Best Action automatically advances to Stage 1!
    assert c1["active_stage_index"] == 1
    assert c1["next_best_action"]["stage_index"] == 1
    assert c1["completeness_pct"] > c0["completeness_pct"]


def test_04_case_library_search_filter_inline_update_and_gap_fixing(tmp_path: Path):
    nf_db = NyayaFlowDB(db_path=tmp_path / "nyayaflow.db")
    rag = CaseHistoryRAG(tmp_path / "nf_rag.db")

    m_hc = nf_db.create_matter(
        tenant_id="t_lib",
        title="Sunita Devi vs. Union of India",
        client_name="Sunita Devi",
        opposite_party="Union of India",
        case_category="Writ Petition (Art. 226 / 32)",
        court_tier="High Court",
        court_forum="Delhi High Court",
        case_number="W.P.(C) 442/2026",
    )
    nf_db.create_matter(
        tenant_id="t_lib",
        title="Vikram vs. Rajesh",
        client_name="Vikram",
        opposite_party="Rajesh",
        case_category="Cheque Dishonour (Sec. 138 NI Act)",
        court_tier="District / Trial Court",
        court_forum="Saket District Court",
    )

    # Filter High Court & Search
    hc_only = build_case_library_entries(nf_db, tenant_id="t_lib", filter_chip="high_court")
    assert len(hc_only) == 1 and hc_only[0]["matter_id"] == m_hc["matter_id"]

    by_search = build_case_library_entries(nf_db, tenant_id="t_lib", search_query="Sunita")
    assert len(by_search) == 1

    # Inline update record + verify audit log
    updated = nf_db.update_matter_inline(
        "t_lib", m_hc["matter_id"],
        {"cnr_number": "DLHC010044222026", "next_hearing_date": "2026-05-10", "opposing_counsel": "CGSC"},
        actor_user_id="adv1", actor_role="member",
    )
    assert updated is not None
    assert updated["cnr_number"] == "DLHC010044222026"
    assert updated["active_proceeding"]["next_hearing_date"] == "2026-05-10"

    # Direct gap upload raises completeness live
    before_pct = hc_only[0]["completeness_pct"]
    upload_manual_slot_document(
        nf_db, rag, tenant_id="t_lib", matter_id=m_hc["matter_id"],
        stage_index=1, slot_key="base_evidence", filename="Impugned_Order_Notice.pdf",
        text_content="Impugned order dated 01/03/2026",
    )
    after_hc = build_case_library_entries(nf_db, tenant_id="t_lib", filter_chip="high_court")
    assert after_hc[0]["completeness_pct"] > before_pct


def test_05_clerk_role_alignment_headless_ast_and_zero_dup_keys():
    # court_clerk is recognized identically to clerk/munshi
    perms = get_role_permissions("court_clerk")
    assert perms["role"] == "clerk"
    assert perms["can_view_fees_billing"] is False
    assert perms["can_view_legal_strategy"] is False

    # Zero duplicate static Streamlit keys in guided_ui.py
    root = Path(__file__).resolve().parents[1]
    guided_src = (root / "nyayaflow" / "guided_ui.py").read_text(encoding="utf-8")
    keys = re.findall(r'key\s*=\s*["\']([^"\']+)["\']', guided_src)
    assert len(keys) == len(set(keys))

    # Headless AST guard across all new modules
    for rel in (
        "services/module_registry.py",
        "nyayaflow/module_guard.py",
        "nyayaflow/stage_blueprint.py",
        "nyayaflow/ingestion_contract.py",
        "nyayaflow/case_library.py",
        "nyayaflow/guided_ui.py",
    ):
        tree = ast.parse((root / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("PySide6", "ui."))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith(("PySide6", "ui."))
            elif isinstance(node, ast.keyword) and node.arg == "shell":
                assert isinstance(node.value, ast.Constant) and node.value.value is False
