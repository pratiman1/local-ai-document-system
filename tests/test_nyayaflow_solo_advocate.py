"""
tests/test_nyayaflow_solo_advocate.py
-------------------------------------
100% offline deterministic test suite for Module 8: Solo Advocate Daily-Driver Modules
(Lower Court to High Court) mounted cleanly on NyayaFlow AI.
"""

from __future__ import annotations

import ast
from datetime import date, timedelta
from pathlib import Path

import pymupdf
import pytest

from nyayaflow.advocate_db import NyayaFlowDB
from nyayaflow.courtroom_center import (
    add_registry_defect,
    check_court_holiday,
    generate_daily_board_pdf,
    get_daily_courtroom_queues,
    import_case_by_cnr,
    mark_defect_cured,
    parse_cnr_number,
    upsert_case,
)
from nyayaflow.efiling_preflight import (
    add_efiling_tracker,
    assemble_efiling_bundle,
    estimate_court_fee,
    list_efiling_trackers,
    run_efiling_preflight_check,
    sanitize_efiling_filename,
    split_pdf_to_size_limit,
)
from nyayaflow.legal_billing import (
    compute_indian_legal_invoice,
    create_legal_invoice,
    generate_invoice_pdf,
    list_invoices,
)
from nyayaflow.mobile_clerk import (
    build_one_page_hearing_brief_html,
    build_one_page_hearing_brief_pdf,
    get_role_permissions,
    log_post_hearing_quick,
)
from nyayaflow.notices_portal_playbook import (
    add_legal_notice,
    build_chamber_style_prompt_block,
    build_whatsapp_hearing_update,
    convert_notice_to_case,
    create_client_portal_token,
    get_client_portal_status,
    list_judge_notes,
    list_legal_notices,
    lock_case_with_pin,
    log_dpdp_consent,
    save_judge_note,
    save_style_playbook,
    verify_case_pin,
)
from nyayaflow.statutory_watchdogs import (
    add_watchdog,
    compute_ni_138_cascade,
    compute_statutory_deadline,
    list_active_watchdogs,
)
from nyayaflow.vernacular_annexure import translate_vernacular_to_annexure


def _make_pdf_bytes(texts: list[str]) -> bytes:
    doc = pymupdf.open()
    try:
        for t in texts:
            pg = doc.new_page(width=595, height=842)
            pg.insert_text((72, 100), t, fontsize=12)
        return doc.tobytes(deflate=True)
    finally:
        doc.close()


def test_01_daily_courtroom_center_queues_cnr_holidays_and_board_pdf(tmp_path: Path):
    db = NyayaFlowDB(db_path=tmp_path / "adv.db")
    today = date(2026, 3, 16)
    tomorrow = today + timedelta(days=1)

    # CNR parser & adapter
    parsed = parse_cnr_number("DL-CT-01-001234-2025")
    assert parsed["valid"] is True
    assert parsed["state_code"] == "DL"
    assert parsed["filing_year"] == 2025
    assert parse_cnr_number("BADCNR")["valid"] is False

    c1 = upsert_case(
        db, tenant_id="t1", case_number="CS 101/2026",
        party_petitioner="Ramesh", party_respondent="Suresh",
        court_name="Tis Hazari", next_date=today.isoformat(),
        vc_link="https://meet.ecourts.gov.in/room1", strategy_notes="Secret cross-exam plan",
    )
    upsert_case(db, tenant_id="t1", case_number="CRL 202/2026", next_date=tomorrow.isoformat())
    import_case_by_cnr(db, tenant_id="t1", cnr_number="MHHC010099992025")

    d1 = add_registry_defect(db, tenant_id="t1", case_id=c1["case_id"], defect_text="Missing court fee stamp")
    q = get_daily_courtroom_queues(db, tenant_id="t1", reference_date=today, redact_strategy=True)
    assert len(q["today_cases"]) == 1
    assert q["today_cases"][0]["strategy_notes"] == "[Restricted — Advocate Only]"
    assert len(q["tomorrow_cases"]) == 1
    assert len(q["date_awaited"]) == 1
    assert len(q["registry_defects_pending"]) == 1

    # Holiday calendar check
    assert check_court_holiday(date(2026, 1, 26), state_code="DL")["is_holiday"] is True
    assert check_court_holiday(date(2026, 5, 1), state_code="MH")["is_holiday"] is True

    # Mark defect cured
    mark_defect_cured(db, tenant_id="t1", defect_id=d1["defect_id"], receipt_path="rec_01.pdf")
    q2 = get_daily_courtroom_queues(db, tenant_id="t1", reference_date=today)
    assert len(q2["registry_defects_pending"]) == 0

    # Printable Daily Board PDF
    board_pdf = generate_daily_board_pdf(q2["today_cases"], board_date=today.isoformat())
    with pymupdf.open(stream=board_pdf, filetype="pdf") as doc:
        assert len(doc) == 1
        assert "CS 101/2026" in doc[0].get_text()


def test_02_efiling_preflight_toc_splitter_fees_and_trackers(tmp_path: Path):
    db = NyayaFlowDB(db_path=tmp_path / "adv.db")

    # Filename sanitizer <= 45 chars, no illegal symbols
    bad_name = "My Very Long Petition @#$% With Spaces And Symbols 2026 Final Draft Copy.pdf"
    clean_name = sanitize_efiling_filename(bad_name)
    assert len(clean_name) <= 45
    assert clean_name.endswith(".pdf")
    assert " " not in clean_name and "@" not in clean_name

    # Master Index TOC assembly & continuous page numbering
    p1 = _make_pdf_bytes(["Memo of Parties and Synopsis"])
    p2 = _make_pdf_bytes(["Annexure P-1 Copy of Contract", "Annexure P-1 Page 2"])
    asm = assemble_efiling_bundle(
        [("Synopsis & Petition", p1), ("Annexure P-1", p2)],
        output_filename="Writ_Petition_2026.pdf",
    )
    assert asm["page_count"] == 3
    assert len(asm["toc"]) == 2
    assert asm["toc"][1][2] == 2  # Annexure P-1 starts on page 2

    chk = run_efiling_preflight_check(asm["bytes"], asm["filename"], court_profile="district")
    assert chk["compliant"] is True
    assert chk["toc_bookmarks"] == 2

    # Splitter
    parts = split_pdf_to_size_limit(asm["bytes"], base_filename="Writ.pdf", max_part_bytes=20 * 1024 * 1024)
    assert len(parts) == 1 and parts[0]["end_page"] == 3

    # Court Fee estimator
    est = estimate_court_fee(state_code="DL", suit_type="civil_money_suit", claim_value_inr=500000)
    assert est["estimated_court_fee_inr"] == 5000.0
    assert est["total_estimated_inr"] == 5020.0

    # Talwana & Nakal wait-day trackers
    add_efiling_tracker(db, tenant_id="t1", case_id="c1", kind="nakal", applied_date="2026-03-01", fee_amount=50.0)
    trks = list_efiling_trackers(db, tenant_id="t1", kind="nakal", reference_date=date(2026, 3, 11))
    assert len(trks) == 1 and trks[0]["wait_days"] == 10


def test_03_mobile_brief_quick_log_and_clerk_munshi_rbac(tmp_path: Path):
    db = NyayaFlowDB(db_path=tmp_path / "adv.db")
    c = upsert_case(
        db, tenant_id="t1", case_number="WP(C) 88/2026",
        party_petitioner="Anita", party_respondent="State",
        strategy_notes="TOP SECRET STRATEGY",
    )

    # Clerk/Munshi RBAC matrix
    clerk_perms = get_role_permissions("clerk")
    assert clerk_perms["can_cure_defects"] is True
    assert clerk_perms["can_view_fees_billing"] is False
    assert clerk_perms["can_view_legal_strategy"] is False
    assert clerk_perms["can_view_judge_notes"] is False

    # Brief HTML redacts confidential strategy for Clerk/Munshi, shows for Advocate
    clerk_html = build_one_page_hearing_brief_html(c, role="clerk")
    assert "TOP SECRET STRATEGY" not in clerk_html
    adv_html = build_one_page_hearing_brief_html(c, role="member")
    assert "TOP SECRET STRATEGY" in adv_html
    brief_pdf = build_one_page_hearing_brief_pdf(adv_html)
    assert brief_pdf.startswith(b"%PDF-")

    # 30-second Quick Log updates next_date & runs AI I/O Loop
    log = log_post_hearing_quick(
        db, tenant_id="t1", case_id=c["case_id"],
        outcome="Notice Issued to Opposite Party", next_date="2026-04-20",
        notes="File process fee", logged_by="clerk",
    )
    assert "Talwana" in log["ai_action_summary"]
    refreshed = db.fetch_one("SELECT next_date FROM nf_cases WHERE case_id=?", (c["case_id"],))
    assert refreshed["next_date"] == "2026-04-20"


def test_04_vernacular_true_translated_copy_annexure():
    res = translate_vernacular_to_annexure(
        ["प्राथमिकी संख्या 142/2025 थाना करोल बाग।"],
        translate_texts_fn=lambda xs: ["First Information Report No. 142/2025, Police Station Karol Bagh."],
        annexure_label="ANNEXURE P-1",
        document_title="FIRST INFORMATION REPORT",
        source_lang="hin",
        original_ref_no="FIR 142/2025",
        advocate_name="Adv. R. K. Sharma",
    )
    assert res["page_count"] == 1
    with pymupdf.open(stream=res["bytes"], filetype="pdf") as doc:
        txt = doc[0].get_text()
        assert "TRUE TRANSLATED COPY" in txt
        assert "ANNEXURE P-1" in txt
        assert "Adv. R. K. Sharma" in txt


def test_05_statutory_watchdogs_exact_math(tmp_path: Path):
    db = NyayaFlowDB(db_path=tmp_path / "adv.db")
    ref = date(2026, 4, 1)

    # BNSS 187: 60 days & 90 days
    w60 = compute_statutory_deadline("bnss_187_60", date(2026, 2, 3), reference_date=ref)
    assert w60["due_date"] == "2026-04-04"
    assert w60["days_remaining"] == 3
    assert w60["urgency"] == "CRITICAL"

    w90 = compute_statutory_deadline("bnss_187_90", date(2026, 1, 1), reference_date=ref)
    assert w90["due_date"] == "2026-04-01"
    assert w90["days_remaining"] == 0

    # NI Act 138 cascade (30d notice -> 15d grace -> 30d complaint)
    ni = compute_ni_138_cascade(date(2026, 1, 1), notice_receipt_date=date(2026, 1, 15), reference_date=date(2026, 2, 1))
    assert ni["notice_deadline"] == "2026-01-31"
    assert ni["grace_period_ends"] == "2026-01-30"
    assert ni["complaint_deadline"] == "2026-03-01"

    # Commercial Court 120d WS & Section 148A Caveat 90d
    assert compute_statutory_deadline("comm_ws_120", date(2026, 1, 1), reference_date=ref)["due_date"] == "2026-05-01"
    assert compute_statutory_deadline("cpc_148a_caveat", date(2026, 1, 1), reference_date=ref)["due_date"] == "2026-04-01"

    add_watchdog(db, tenant_id="t1", case_id="c1", statute_type="bnss_187_60", trigger_date_iso="2026-02-03")
    active = list_active_watchdogs(db, tenant_id="t1", reference_date=ref)
    assert len(active) == 1 and active[0]["urgency"] == "CRITICAL"


def test_06_indian_legal_billing_sac_998212_rcm_tds_and_clerk_block(tmp_path: Path):
    db = NyayaFlowDB(db_path=tmp_path / "adv.db")

    # Business client: 18% GST under RCM (client pays, Rs. 0 charged by advocate) + 10% TDS ONLY on fees before GST (excludes disbursements!)
    calc = compute_indian_legal_invoice(
        professional_fee_items=[{"description": "High Court Appearance", "amount": 50000.0}],
        disbursement_items=[{"description": "Court Fee & Stamp", "amount": 4000.0}],
        client_type="business_rcm",
    )
    assert calc["sac_code"] == "998212"
    assert calc["gst_rcm_rate"] == 18.0
    assert calc["gst_rcm_amount"] == 9000.0
    assert calc["gst_collected_by_advocate"] == 0.0
    assert calc["tds_rate"] == 10.0
    assert calc["tds_amount"] == 5000.0  # 10% of 50,000 ONLY (not 54,000, not GST)
    assert calc["net_payable_to_advocate"] == 49000.0  # 50000 + 4000 - 5000
    assert "393(1)" in calc["tds_section"]
    assert "Reverse Charge Mechanism" in calc["gst_declaration"]

    # Individual client: Exempt GST & 0 TDS
    calc_ind = compute_indian_legal_invoice(
        professional_fee_items=[{"description": "Retainer", "amount": 20000.0}],
        client_type="individual",
    )
    assert calc_ind["gst_rcm_amount"] == 0.0
    assert calc_ind["tds_amount"] == 0.0
    assert calc_ind["net_payable_to_advocate"] == 20000.0

    # Clerk/Munshi is strictly blocked from creating or listing invoices
    with pytest.raises(PermissionError):
        create_legal_invoice(db, tenant_id="t1", actor_role="clerk", client_name="ACME Corp")
    with pytest.raises(PermissionError):
        list_invoices(db, tenant_id="t1", actor_role="clerk")

    # Advocate creates invoice & PDF
    inv = create_legal_invoice(
        db, tenant_id="t1", actor_role="member", client_name="ACME Pvt Ltd",
        client_type="business_rcm",
        professional_fee_items=[{"description": "Appearance", "amount": 50000.0}],
        disbursement_items=[{"description": "Court Fee", "amount": 4000.0}],
    )
    pdf_b = generate_invoice_pdf(inv, advocate_name="Adv. Meera Iyer")
    with pymupdf.open(stream=pdf_b, filetype="pdf") as doc:
        txt = " ".join(doc[0].get_text().split())
        assert "998212" in txt
        assert "Reverse Charge Mechanism" in txt
        assert "393(1)" in txt


def test_07_notices_portal_whatsapp_dpdp_pin_judge_notes_and_playbook(tmp_path: Path):
    db = NyayaFlowDB(db_path=tmp_path / "adv.db")

    # Legal notice -> 1-click convert to case
    ntc = add_legal_notice(
        db, tenant_id="t1", recipient_name="XYZ Traders",
        subject="Section 138 Demand Notice", dispatch_date="2026-03-01",
        speed_post_tracking="ED998877665IN", reply_window_days=15,
    )
    assert len(list_legal_notices(db, tenant_id="t1")) == 1
    case = convert_notice_to_case(db, tenant_id="t1", notice_id=ntc["notice_id"], case_number="CC 44/2026")
    assert case["case_number"] == "CC 44/2026"

    # Read-only Client Portal hides strategy & fees
    upsert_case(db, tenant_id="t1", case_id=case["case_id"], case_number="CC 44/2026", strategy_notes="PRIVATE STRATEGY")
    tok = create_client_portal_token(db, tenant_id="t1", actor_role="member", case_id=case["case_id"], client_name="Vikram")
    portal = get_client_portal_status(db, tok)
    assert portal is not None
    assert portal["case_number"] == "CC 44/2026"
    assert "strategy_notes" not in portal

    # WhatsApp 1-tap update (English & Hindi)
    wa_hi = build_whatsapp_hearing_update(
        client_name="विक्रम", case_number="CC 44/2026", court_name="Saket Court",
        outcome="Notice Issued", next_date="2026-04-15", language="hin",
    )
    assert "https://wa.me/" in wa_hi["whatsapp_url"]
    assert "CC 44/2026" in wa_hi["message"]

    # DPDP Consent, PBKDF2 PIN Lock, Private Judge Notes, Style Playbook
    dp = log_dpdp_consent(db, tenant_id="t1", actor_role="member", client_name="Vikram", purpose="Litigation")
    assert dp["client_name"] == "Vikram"

    lock_case_with_pin(db, tenant_id="t1", actor_role="member", case_id=case["case_id"], pin="9876")
    assert verify_case_pin(db, tenant_id="t1", actor_role="member", case_id=case["case_id"], pin="9876") is True
    assert verify_case_pin(db, tenant_id="t1", actor_role="member", case_id=case["case_id"], pin="0000") is False

    save_judge_note(db, tenant_id="t1", actor_role="member", judge_name="Hon'ble Justice Rao", court_name="HC", note_text="Prefers 2-page synopsis")
    assert len(list_judge_notes(db, tenant_id="t1", actor_role="member")) == 1
    with pytest.raises(PermissionError):
        list_judge_notes(db, tenant_id="t1", actor_role="clerk")

    save_style_playbook(db, tenant_id="t1", actor_role="member", title="HC Writ Style", sample_text="Most Respectfully Showeth...")
    blk = build_chamber_style_prompt_block(db, tenant_id="t1", actor_role="member")
    assert "HC Writ Style" in blk


def test_08_all_nyayaflow_modules_are_headless_and_safe():
    nf_dir = Path(__file__).resolve().parents[1] / "nyayaflow"
    for pyf in sorted(nf_dir.glob("*.py")):
        tree = ast.parse(pyf.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("PySide6", "ui."))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith(("PySide6", "ui."))
            elif isinstance(node, ast.keyword) and node.arg == "shell":
                assert isinstance(node.value, ast.Constant) and node.value.value is False
