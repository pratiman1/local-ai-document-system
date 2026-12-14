"""
tests/test_invoiceflow_ai_vim_e2e.py
------------------------------------
End-to-end offline verification of Klingua InvoiceFlow AI (OpenText VIM-inspired):
  1. Admin ON/OFF module isolation (`InvoiceFlowDisabledError` + zero data loss)
  2. Angled Hindi/English camera photo capture -> FFT enhancement + blur score + SHA-256
  3. Vernacular-to-English extraction (`description_original` + `description_normalized_english`)
  4. Deliberate GST/PO/Bank fraud mismatch -> `EXCEPTION_REQUIRED` -> resolved -> `READY_FOR_APPROVAL`
  5. Chart of Authority (COA) role enforcement -> `READY_FOR_ERP`
  6. SAP S/4HANA OData (`5105600123`), TallyPrime XML, Universal REST/Webhook Field Mapper + HMAC
  7. Duplicate invoice guard + Indian GSTIN mod-36 checksum + Headless AST guard (zero PySide6/ui imports)
"""

from __future__ import annotations

import ast
import io
from pathlib import Path
from typing import Any, Dict, List

import pytest
from PIL import Image, ImageDraw

from invoiceflow.capture_and_extract import (
    draw_field_bbox_highlight,
    enhance_camera_capture,
    extract_structured_invoice,
)
from invoiceflow.coa_engine import (
    approve_invoice_via_coa,
    ensure_default_coa_rules,
    reject_invoice_via_coa,
)
from invoiceflow.db import InvoiceFlowDB
from invoiceflow.erp_adapters import (
    ADAPTER_REGISTRY,
    apply_visual_field_mapping,
    dispatch_invoice_to_erp,
)
from invoiceflow.module_guard import InvoiceFlowDisabledError, require_invoiceflow_enabled
from invoiceflow.vim_rules import (
    compute_gstin_checksum_char,
    run_vim_validation,
    validate_indian_gstin,
)
from services.auth_db import AuthDatabase
from services.module_registry import INVOICEFLOW_MODULE_KEY, set_module_enabled


def _valid_gstin(prefix14: str) -> str:
    return prefix14 + compute_gstin_checksum_char(prefix14)


def _make_angled_invoice_photo() -> bytes:
    img = Image.new("RGB", (600, 800), (244, 242, 238))
    draw = ImageDraw.Draw(img)
    draw.rectangle([30, 30, 570, 760], outline=(40, 40, 40), width=2)
    draw.text((55, 60), "TAX INVOICE - SHARMA STEELS PVT LTD", fill=(15, 15, 15))
    draw.text((55, 110), "Invoice No: INV-2026-088  Date: 2026-12-10", fill=(20, 20, 20))
    draw.text((55, 160), "PO No: PO-9901  Grand Total: 118000.00", fill=(20, 20, 20))
    rotated = img.rotate(1.8, expand=False, fillcolor=(235, 233, 228))
    buf = io.BytesIO()
    rotated.save(buf, format="PNG")
    return buf.getvalue()


def test_admin_module_on_off_isolation_and_data_preservation(tmp_path: Path) -> None:
    auth_db = AuthDatabase(db_path=tmp_path / "auth.db")
    admin_actor = type("Admin", (), {"role": "admin", "user_id": "adm_1", "username": "admin", "tenant_id": "t1"})()

    # Default ON -> passes guard
    require_invoiceflow_enabled(auth_db, tenant_id="t1")

    # Store an invoice while ON
    inv_db = InvoiceFlowDB(db_path=tmp_path / "invoiceflow.db")
    created = inv_db.create_invoice(
        tenant_id="t1",
        created_by="adm_1",
        header={"invoice_number": "INV-001", "vendor_name": "Test Corp", "grand_total": 1000.0},
    )

    # Admin switches OFF -> guard raises InvoiceFlowDisabledError
    set_module_enabled(auth_db, admin_actor, INVOICEFLOW_MODULE_KEY, False)
    with pytest.raises(InvoiceFlowDisabledError):
        require_invoiceflow_enabled(auth_db, tenant_id="t1")

    # Admin switches ON -> guard passes and stored invoice is 100% preserved
    set_module_enabled(auth_db, admin_actor, INVOICEFLOW_MODULE_KEY, True)
    require_invoiceflow_enabled(auth_db, tenant_id="t1")
    assert inv_db.get_invoice(created["id"], tenant_id="t1") is not None


def test_full_vim_lifecycle_camera_to_sap_erp_dispatch(tmp_path: Path) -> None:
    db = InvoiceFlowDB(db_path=tmp_path / "inv_e2e.db")
    tid = "tenant_sap"
    v_gstin = _valid_gstin("27AABCS1234F1Z")
    b_gstin = _valid_gstin("27AABCB5678K1Z")
    assert validate_indian_gstin(v_gstin) is True
    assert validate_indian_gstin("27INVALID00000Z") is False

    # Seed Vendor Master & PO/GRN Mirror
    db.upsert_vendor(
        tenant_id=tid,
        vendor={
            "vendor_code": "V-100",
            "vendor_name": "Sharma Steels Pvt Ltd",
            "gstin": v_gstin,
            "bank_account": "998877665544",
            "ifsc": "HDFC0001234",
            "is_active": True,
        },
    )
    db.upsert_po_line(
        tenant_id=tid,
        po={
            "po_number": "PO-9901",
            "vendor_code": "V-100",
            "line_number": 1,
            "item_code": "MAT-PIPE-01",
            "hsn_sac_code": "7304",
            "ordered_qty": 10.0,
            "grn_received_qty": 10.0,
            "unit_price": 10000.0,
        },
    )

    # Stage 1: Camera photo capture + FFT enhancement + blur score + SHA-256
    photo = _make_angled_invoice_photo()
    enh = enhance_camera_capture(photo)
    assert len(enh["sha256_hash"]) == 64
    assert enh["blur_score"] > 0.0

    # Stage 2: Vernacular Hindi + English structured extraction with deliberate mismatches
    def _mock_vlm(_img_b: bytes) -> Dict[str, Any]:
        return {
            "header": {
                "invoice_number": "INV-2026-088",
                "invoice_date": "2026-12-10",
                "currency": "INR",
                "vendor_name": "Sharma Steels Pvt Ltd",
                "vendor_gstin": v_gstin,
                "buyer_gstin": b_gstin,
                "po_number": "PO-9901",
                "bank_account": "111122223333",  # Deliberate bank fraud mismatch!
                "subtotal": 100000.0,
                "cgst_amount": 9000.0,
                "sgst_amount": 9000.0,
                "igst_amount": 0.0,
                "grand_total": 125000.0,  # Deliberate math mismatch (should be 118000)!
            },
            "line_items": [
                {
                    "line_number": 1,
                    "item_code": "MAT-PIPE-01",
                    "description_original": "औद्योगिक स्टील पाइप",
                    "hsn_sac_code": "7304",
                    "quantity": 10.0,
                    "unit_of_measure": "EA",
                    "unit_price": 11500.0,  # Deliberate +15% PO price variance!
                    "line_total": 115000.0,
                }
            ],
            "field_confidence": {"invoice_number": 0.96, "vendor_gstin": 0.97, "grand_total": 0.95},
            "field_bboxes": {"grand_total": [0.1, 0.2, 0.8, 0.28]},
        }

    ext = extract_structured_invoice(
        enh["enhanced_bytes"],
        vlm_fn=_mock_vlm,
        translate_to_en_fn=lambda xs: ["Industrial Steel Pipe" for _ in xs],
    )
    assert ext["line_items"][0]["description_original"] == "औद्योगिक स्टील पाइप"
    assert ext["line_items"][0]["description_normalized_english"] == "Industrial Steel Pipe"

    # Bounding-box highlight overlay works cleanly
    hl_png = draw_field_bbox_highlight(enh["enhanced_bytes"], ext["field_bboxes"]["grand_total"], label="grand_total")
    assert hl_png[:4] == b"\x89PNG"

    inv = db.create_invoice(
        tenant_id=tid,
        created_by="ap_1",
        header=ext["header"],
        line_items=ext["line_items"],
        source_channel="camera",
        sha256_hash=enh["sha256_hash"],
        blur_score=enh["blur_score"],
        field_confidence=ext["field_confidence"],
        field_bboxes=ext["field_bboxes"],
    )

    # Stage 3: VIM Validation catches all 3 deliberate blockers
    v1 = run_vim_validation(db, inv["id"], tenant_id=tid, price_tolerance_pct=2.0)
    assert v1["status"] == "EXCEPTION_REQUIRED"
    codes = {e["reason_code"] for e in v1["exceptions"]}
    assert {"TAX_MATH_MISMATCH", "PO_PRICE_VARIANCE", "VENDOR_BANK_MISMATCH"}.issubset(codes)

    # Duplicate Guard test
    dup_inv = db.create_invoice(tenant_id=tid, created_by="ap_1", header=ext["header"], sha256_hash=enh["sha256_hash"])
    v_dup = run_vim_validation(db, dup_inv["id"], tenant_id=tid)
    assert any(e["reason_code"] == "DUPLICATE_INVOICE" for e in v_dup["exceptions"])
    reject_invoice_via_coa(db, dup_inv["id"], tenant_id=tid, actor_user_id="ap_1", reason="Duplicate capture")

    # Stage 4: Resolve exceptions in Workbench -> Re-Run VIM Rules -> READY_FOR_APPROVAL
    db.update_invoice_fields(
        inv["id"],
        tenant_id=tid,
        updates={"bank_account": "998877665544", "subtotal": 100000.0, "grand_total": 118000.0},
        line_items=[{**ext["line_items"][0], "unit_price": 10000.0, "line_total": 100000.0}],
    )
    v2 = run_vim_validation(db, inv["id"], tenant_id=tid)
    assert v2["status"] == "READY_FOR_APPROVAL"
    assert v2["blocker_count"] == 0

    # COA Approval: ₹1,18,000 requires finance_manager (ap_processor blocked, finance_manager succeeds)
    ensure_default_coa_rules(db, tenant_id=tid)
    app_fail = approve_invoice_via_coa(db, inv["id"], tenant_id=tid, actor_user_id="ap_1", actor_role="ap_processor")
    assert app_fail["ok"] is False
    app_ok = approve_invoice_via_coa(db, inv["id"], tenant_id=tid, actor_user_id="fm_1", actor_role="finance_manager")
    assert app_ok["ok"] is True
    assert app_ok["invoice"]["status"] == "READY_FOR_ERP"

    # Stage 5: Dispatch to Mock SAP S/4HANA OData Endpoint -> returns 5105600123 -> POSTED_TO_ERP
    sap_cid = db.upsert_erp_connector(
        tenant_id=tid,
        cfg={
            "profile_name": "SAP RISE Prod",
            "adapter_type": "sap_s4hana",
            "endpoint_url": "https://sap-rise.example.com/sap/opu/odata/sap/API_SUPPLIERINVOICE_PROCESS_SRV/A_SupplierInvoice",
            "auth_type": "basic",
            "is_default": True,
        },
    )
    sap_cfg = db.list_erp_connectors(tenant_id=tid)[0]
    assert sap_cfg["id"] == sap_cid

    sent_headers: Dict[str, str] = {}

    def _mock_sap_http(url: str, body: bytes, headers: Dict[str, str], timeout: float) -> Dict[str, Any]:
        sent_headers.update(headers)
        return {"status": 201, "body": {"d": {"SupplierInvoice": "5105600123"}}}

    dres = dispatch_invoice_to_erp(
        db,
        inv["id"],
        tenant_id=tid,
        connector_config=sap_cfg,
        secret_value="sapuser:sappass",
        http_send_fn=_mock_sap_http,
    )
    assert dres["ok"] is True
    assert dres["erp_document_number"] == "5105600123"
    assert sent_headers["Idempotency-Key"] == f"invoiceflow_{inv['id']}"
    assert sent_headers["Authorization"].startswith("Basic ")

    final_inv = db.get_invoice(inv["id"], tenant_id=tid)
    assert final_inv is not None
    assert final_inv["status"] == "POSTED_TO_ERP"
    assert final_inv["erp_document_number"] == "5105600123"

    # Also verify TallyPrime XML & Universal Webhook Field Mapper
    tally_xml = ADAPTER_REGISTRY["tallyprime"].build_payload(final_inv, {})
    assert '<VOUCHER VCHTYPE="Purchase" ACTION="Create">' in tally_xml
    assert "<LEDGERNAME>Input CGST</LEDGERNAME>" in tally_xml

    mapped = apply_visual_field_mapping(final_inv, {"doc.ref": "invoice_number", "totals.net": "grand_total"})
    assert mapped == {"doc": {"ref": "INV-2026-088"}, "totals": {"net": 118000.0}}


def test_invoiceflow_headless_ast_guard_zero_pyside6_imports() -> None:
    pkg_dir = Path("/Users/apple/.gemini/antigravity/scratch/Local_AI_Document_System/invoiceflow")
    for py_file in pkg_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("PySide6", "ui.")), f"Forbidden import in {py_file.name}: {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("PySide6", "ui")), f"Forbidden import in {py_file.name}: {node.module}"
