"""
invoiceflow/ui.py
-----------------
Klingua InvoiceFlow AI — OpenText VIM-Inspired 5-Subtab Workbench UI:
  1. 📷 Camera & Batch Capture (st.camera_input + multi-page capture + FFT deskew + blur score)
  2. 🔍 Exception & Verification Workbench (Split-screen bbox highlight + editable grid + Re-Run VIM Rules)
  3. ✅ COA Approvals (Amount/Dept/PO Chart of Authority role-gated approval queue)
  4. 🚀 Universal ERP Handoff (SAP S/4HANA OData, TallyPrime XML, REST/Webhook + Field Mapper, Batch Export)
  5. 📋 Master Data Mirror (Vendors & PO/GRN CSV/JSON import + live viewer)

100% pure-Python + Streamlit — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from invoiceflow.capture_and_extract import (
    draw_field_bbox_highlight,
    enhance_camera_capture,
    extract_structured_invoice,
)
from invoiceflow.coa_engine import (
    approve_invoice_via_coa,
    determine_required_approver,
    ensure_default_coa_rules,
    reject_invoice_via_coa,
)
from invoiceflow.db import InvoiceFlowDB
from invoiceflow.erp_adapters import ADAPTER_REGISTRY, dispatch_invoice_to_erp
from invoiceflow.module_guard import render_invoiceflow_disabled_fallback
from invoiceflow.vim_rules import run_vim_validation
from services.module_registry import INVOICEFLOW_MODULE_KEY, is_module_enabled


def _get_cached_invoiceflow_db(st: Any) -> InvoiceFlowDB:
    db = st.session_state.get("_invoiceflow_db_instance")
    if not isinstance(db, InvoiceFlowDB):
        db = InvoiceFlowDB()
        st.session_state["_invoiceflow_db_instance"] = db
    return db


def render_invoiceflow_tab(
    st: Any,
    *,
    current_user: Any,
    auth_db: Any,
    runtime_secrets: Optional[Any] = None,
) -> None:
    """Renders the complete decoupled Klingua InvoiceFlow AI module."""
    tenant_id = str(getattr(current_user, "tenant_id", "default") or "default")
    user_id = str(getattr(current_user, "user_id", "") or getattr(current_user, "username", "user"))
    user_role = str(getattr(current_user, "role", "user") or "user").lower()

    if not is_module_enabled(auth_db, INVOICEFLOW_MODULE_KEY, tenant_id=tenant_id):
        render_invoiceflow_disabled_fallback(st)
        return

    db = _get_cached_invoiceflow_db(st)
    ensure_default_coa_rules(db, tenant_id=tenant_id)

    st.subheader("🧾 Klingua InvoiceFlow AI — VIM Capture, Validation & Universal ERP Handoff")
    all_invs = db.list_invoices(tenant_id=tenant_id, limit=200)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Invoices", len(all_invs))
    k2.metric("Exceptions", sum(1 for i in all_invs if i["status"] == "EXCEPTION_REQUIRED"))
    k3.metric("Awaiting Approval", sum(1 for i in all_invs if i["status"] == "READY_FOR_APPROVAL"))
    k4.metric("Posted to ERP", sum(1 for i in all_invs if i["status"] == "POSTED_TO_ERP"))

    sub_tabs = st.tabs([
        "📷 Camera & Batch Capture",
        "🔍 Exception Workbench",
        "✅ COA Approvals",
        "🚀 ERP Handoff",
        "📋 Master Data Mirror",
    ])

    # ---- Sub-tab 1: Camera & Batch Capture ----
    with sub_tabs[0]:
        st.markdown("Capture an invoice directly with your **mobile/desktop camera** or upload scanned/digital PDFs & photos in **English or any Indian language**.")
        c_cam, c_up = st.columns(2)
        captured_bytes: Optional[bytes] = None
        src_channel = "upload"

        with c_cam:
            st.markdown("##### 📱 Live Camera Scanner")
            cam_file = st.camera_input("Scan Invoice with Camera", key="invflow_cam_input")
            if cam_file is not None:
                captured_bytes = cam_file.getvalue()
                src_channel = "camera"
        with c_up:
            st.markdown("##### 📂 Upload Invoice Image / PDF")
            up_file = st.file_uploader(
                "Upload Invoice (PNG, JPG, WEBP, PDF)",
                type=["png", "jpg", "jpeg", "webp", "pdf"],
                key="invflow_file_upload",
            )
            if up_file is not None:
                captured_bytes = up_file.getvalue()
                src_channel = "upload"

        if captured_bytes:
            # Convert PDF page 1 to PNG for enhancement/preview if PDF
            img_for_enh = captured_bytes
            if captured_bytes[:4] == b"%PDF":
                try:
                    import pymupdf
                    with pymupdf.open(stream=captured_bytes, filetype="pdf") as pdoc:
                        img_for_enh = pdoc[0].get_pixmap(dpi=180).tobytes("png")
                except Exception:
                    pass

            enh = enhance_camera_capture(img_for_enh)
            p1, p2 = st.columns([1.3, 1.0])
            with p1:
                st.image(enh["enhanced_bytes"], caption=f"Enhanced Capture (Blur Score: {enh['blur_score']}/100 · FFT Deskew: {enh['fft_applied']})", width="stretch")
            with p2:
                if enh["readable"]:
                    st.success(f"✅ Readability Score: **{enh['blur_score']}/100** (Sharp & Ready)")
                else:
                    st.warning(f"⚠️ Blur Score: **{enh['blur_score']}/100** — consider retaking in brighter light.")
                st.caption(f"SHA-256: `{enh['sha256_hash'][:16]}...`")

                if st.button("⚡ Extract & Run VIM Rules", type="primary", width="stretch", key="invflow_extract_btn"):
                    ev_dir = Path(__file__).resolve().parents[1] / "storage" / "invoiceflow_evidence" / tenant_id
                    ev_dir.mkdir(parents=True, exist_ok=True)
                    raw_p = ev_dir / f"{enh['sha256_hash'][:16]}_raw.png"
                    enh_p = ev_dir / f"{enh['sha256_hash'][:16]}_enh.png"
                    raw_p.write_bytes(img_for_enh)
                    enh_p.write_bytes(enh["enhanced_bytes"])

                    extracted = extract_structured_invoice(enh["enhanced_bytes"])
                    created_inv = db.create_invoice(
                        tenant_id=tenant_id,
                        created_by=user_id,
                        header=extracted.get("header") or {},
                        line_items=extracted.get("line_items") or [],
                        source_channel=src_channel,
                        sha256_hash=enh["sha256_hash"],
                        raw_image_path=str(raw_p),
                        enhanced_image_path=str(enh_p),
                        blur_score=enh["blur_score"],
                        field_confidence=extracted.get("field_confidence") or {},
                        field_bboxes=extracted.get("field_bboxes") or {},
                    )
                    vres = run_vim_validation(db, created_inv["id"], tenant_id=tenant_id)
                    st.session_state["invflow_selected_id"] = created_inv["id"]
                    st.success(f"Invoice `{created_inv['id']}` extracted & validated → Status: **`{vres['status']}`** ({vres['blocker_count']} blocker(s)).")
                    st.rerun()

    # ---- Sub-tab 2: Split-Screen Exception & Verification Workbench ----
    with sub_tabs[1]:
        if not all_invs:
            st.info("No invoices captured yet. Use **📷 Camera & Batch Capture** to scan or upload your first invoice.")
        else:
            inv_ids = [i["id"] for i in all_invs]
            cur_sel = st.session_state.get("invflow_selected_id")
            idx_sel = inv_ids.index(cur_sel) if cur_sel in inv_ids else 0
            picked_id = st.selectbox(
                "Select Invoice to Verify",
                options=inv_ids,
                index=idx_sel,
                format_func=lambda x: next(
                    (f"{i['status']} · {i['invoice_number'] or i['id']} · {i['vendor_name'] or 'Vendor'} (₹{i['grand_total']:,.2f})" for i in all_invs if i["id"] == x),
                    x,
                ),
                key="invflow_wb_select",
            )
            st.session_state["invflow_selected_id"] = picked_id
            inv = db.get_invoice(picked_id, tenant_id=tenant_id)
            if inv:
                left_c, right_c = st.columns([1.05, 1.25])
                with left_c:
                    st.markdown("##### 🖼️ Visual Evidence & Field Highlight")
                    bboxes = inv.get("field_bboxes") or {}
                    hl_field = st.selectbox(
                        "Highlight Field on Image",
                        options=["(None)"] + list(bboxes.keys()),
                        key=f"invflow_hl_{picked_id}",
                    )
                    img_path = Path(inv.get("enhanced_image_path") or inv.get("raw_image_path") or "")
                    if img_path.is_file():
                        img_b = img_path.read_bytes()
                        if hl_field != "(None)" and hl_field in bboxes:
                            img_b = draw_field_bbox_highlight(img_b, bboxes[hl_field], label=hl_field)
                        st.image(img_b, caption=f"Invoice {inv['invoice_number'] or inv['id']}", width="stretch")
                    else:
                        st.caption("No image evidence attached to this record.")

                with right_c:
                    st.markdown(f"##### 📝 Structured Header & VIM Audit (`{inv['status']}`)")
                    for ex in inv.get("exceptions") or []:
                        if ex["severity"] == "BLOCKER":
                            st.error(f"**{ex['reason_code']}** (`{ex['field_name']}`): {ex['message']}")
                        else:
                            st.warning(f"**{ex['reason_code']}** (`{ex['field_name']}`): {ex['message']}")

                    e1, e2 = st.columns(2)
                    with e1:
                        ed_inv_no = st.text_input("Invoice Number", value=str(inv.get("invoice_number") or ""), key=f"ed_ino_{picked_id}")
                        ed_vname = st.text_input("Vendor Name", value=str(inv.get("vendor_name") or ""), key=f"ed_vn_{picked_id}")
                        ed_vgstin = st.text_input("Vendor GSTIN", value=str(inv.get("vendor_gstin") or ""), key=f"ed_vg_{picked_id}")
                        ed_po = st.text_input("PO Number", value=str(inv.get("po_number") or ""), key=f"ed_po_{picked_id}")
                    with e2:
                        ed_date = st.text_input("Invoice Date", value=str(inv.get("invoice_date") or ""), key=f"ed_dt_{picked_id}")
                        ed_bgstin = st.text_input("Buyer GSTIN", value=str(inv.get("buyer_gstin") or ""), key=f"ed_bg_{picked_id}")
                        ed_sub = st.number_input("Subtotal", value=float(inv.get("subtotal") or 0.0), step=10.0, key=f"ed_sub_{picked_id}")
                        ed_grand = st.number_input("Grand Total", value=float(inv.get("grand_total") or 0.0), step=10.0, key=f"ed_gt_{picked_id}")

                    t1, t2, t3 = st.columns(3)
                    ed_cgst = t1.number_input("CGST", value=float(inv.get("cgst_amount") or 0.0), step=1.0, key=f"ed_cg_{picked_id}")
                    ed_sgst = t2.number_input("SGST", value=float(inv.get("sgst_amount") or 0.0), step=1.0, key=f"ed_sg_{picked_id}")
                    ed_igst = t3.number_input("IGST", value=float(inv.get("igst_amount") or 0.0), step=1.0, key=f"ed_ig_{picked_id}")

                    if st.button("🔄 Save & Re-Run Validation Rules", type="primary", width="stretch", key=f"invflow_revalidate_{picked_id}"):
                        db.update_invoice_fields(
                            picked_id,
                            tenant_id=tenant_id,
                            updates={
                                "invoice_number": ed_inv_no,
                                "invoice_date": ed_date,
                                "vendor_name": ed_vname,
                                "vendor_gstin": ed_vgstin.upper(),
                                "buyer_gstin": ed_bgstin.upper(),
                                "po_number": ed_po,
                                "subtotal": ed_sub,
                                "cgst_amount": ed_cgst,
                                "sgst_amount": ed_sgst,
                                "igst_amount": ed_igst,
                                "grand_total": ed_grand,
                            },
                        )
                        vres = run_vim_validation(db, picked_id, tenant_id=tenant_id)
                        st.success(f"Re-validated → Status: **`{vres['status']}`** ({vres['blocker_count']} blocker(s)).")
                        st.rerun()

    # ---- Sub-tab 3: COA Approvals ----
    with sub_tabs[2]:
        pending_app = [i for i in all_invs if i["status"] == "READY_FOR_APPROVAL"]
        if not pending_app:
            st.info("No invoices currently awaiting Chart of Authority (COA) approval.")
        for p_inv in pending_app:
            coa = determine_required_approver(db, p_inv, tenant_id=tenant_id)
            with st.container(border=True):
                st.markdown(
                    f"**{p_inv['invoice_number'] or p_inv['id']}** · `{p_inv['vendor_name']}` · "
                    f"**₹{float(p_inv['grand_total']):,.2f}** · Required Role: `{coa['approver_role']}` (`{coa['rule_name']}`)"
                )
                ac1, ac2, ac3 = st.columns([1.2, 2.0, 1.0])
                with ac1:
                    if st.button("✅ Approve for ERP", type="primary", width="stretch", key=f"coa_app_{p_inv['id']}"):
                        ares = approve_invoice_via_coa(
                            db, p_inv["id"], tenant_id=tenant_id, actor_user_id=user_id, actor_role=user_role
                        )
                        if ares["ok"]:
                            st.success("Approved and moved to **Ready for ERP**.")
                            st.rerun()
                        else:
                            st.error(ares["error"])
                with ac2:
                    rej_reason = st.text_input("Rejection Reason", placeholder="Mandatory if rejecting...", key=f"coa_rej_txt_{p_inv['id']}", label_visibility="collapsed")
                with ac3:
                    if st.button("❌ Reject", width="stretch", key=f"coa_rej_btn_{p_inv['id']}"):
                        rres = reject_invoice_via_coa(db, p_inv["id"], tenant_id=tenant_id, actor_user_id=user_id, reason=rej_reason)
                        if rres["ok"]:
                            st.warning("Invoice rejected.")
                            st.rerun()
                        else:
                            st.error(rres["error"])

    # ---- Sub-tab 4: Universal ERP Handoff ----
    with sub_tabs[3]:
        connectors = db.list_erp_connectors(tenant_id=tenant_id)
        if not connectors:
            # Seed a default Batch Export profile so users can export immediately
            db.upsert_erp_connector(
                tenant_id=tenant_id,
                cfg={"profile_name": "Universal Batch JSON/CSV Export", "adapter_type": "batch_export", "is_default": True},
            )
            connectors = db.list_erp_connectors(tenant_id=tenant_id)

        conn_map = {c["id"]: c for c in connectors}
        sel_conn_id = st.selectbox(
            "Target ERP Connector Profile",
            options=list(conn_map.keys()),
            format_func=lambda cid: f"{conn_map[cid]['profile_name']} ({conn_map[cid]['adapter_type']})",
            key="invflow_erp_conn_sel",
        )
        sel_conn = conn_map[sel_conn_id]
        ready_erp = [i for i in all_invs if i["status"] in ("READY_FOR_ERP", "POSTED_TO_ERP")]
        if not ready_erp:
            st.info("No invoices ready for ERP handoff yet. Approve an invoice in **✅ COA Approvals** first.")
        for e_inv in ready_erp:
            with st.container(border=True):
                ec1, ec2 = st.columns([3.0, 1.3])
                with ec1:
                    st.markdown(
                        f"**{e_inv['invoice_number'] or e_inv['id']}** · `{e_inv['vendor_name']}` · "
                        f"**₹{float(e_inv['grand_total']):,.2f}** · Status: `{e_inv['status']}`"
                        + (f" · ERP Doc: **`{e_inv['erp_document_number']}`**" if e_inv.get("erp_document_number") else "")
                    )
                with ec2:
                    if e_inv["status"] != "POSTED_TO_ERP":
                        if st.button("🚀 Send to ERP", type="primary", width="stretch", key=f"erp_send_{e_inv['id']}"):
                            sec_val = ""
                            vkey = str(sel_conn.get("vault_secret_key") or "")
                            if vkey and runtime_secrets is not None:
                                try:
                                    sec_val, _ = runtime_secrets.resolve(vkey, require_enabled=True)
                                except Exception:
                                    sec_val = ""
                            dres = dispatch_invoice_to_erp(
                                db,
                                e_inv["id"],
                                tenant_id=tenant_id,
                                connector_config=sel_conn,
                                secret_value=sec_val,
                            )
                            if dres["ok"]:
                                st.success(f"✅ Posted to ERP! Document #: `{dres['erp_document_number']}`")
                                st.rerun()
                            else:
                                st.error(f"ERP dispatch failed (retry scheduled): {dres['error']}")
                    else:
                        st.success(f"✅ `{e_inv['erp_document_number']}`")

    # ---- Sub-tab 5: Master Data Mirror ----
    with sub_tabs[4]:
        m1, m2 = st.columns(2)
        with m1:
            st.markdown("##### 🏢 Vendor Master Mirror")
            vendors = db.list_vendors(tenant_id=tenant_id)
            st.caption(f"{len(vendors)} vendor(s) synced.")
            v_csv = st.file_uploader("Import Vendors CSV (vendor_code,vendor_name,gstin,bank_account,ifsc)", type=["csv"], key="invflow_vnd_csv")
            if v_csv is not None and st.button("Import Vendors", key="invflow_vnd_imp_btn"):
                reader = csv.DictReader(io.StringIO(v_csv.getvalue().decode("utf-8", errors="replace")))
                cnt = 0
                for row in reader:
                    if row.get("vendor_code") and row.get("vendor_name"):
                        db.upsert_vendor(tenant_id=tenant_id, vendor=row)
                        cnt += 1
                st.success(f"Imported {cnt} vendor(s).")
                st.rerun()
        with m2:
            st.markdown("##### 📄 Purchase Order / GRN Mirror")
            pos = db.list_pos(tenant_id=tenant_id)
            st.caption(f"{len(pos)} PO line(s) synced.")
            p_csv = st.file_uploader("Import PO/GRN CSV (po_number,vendor_code,line_number,ordered_qty,grn_received_qty,unit_price)", type=["csv"], key="invflow_po_csv")
            if p_csv is not None and st.button("Import PO Lines", key="invflow_po_imp_btn"):
                reader = csv.DictReader(io.StringIO(p_csv.getvalue().decode("utf-8", errors="replace")))
                cnt = 0
                for row in reader:
                    if row.get("po_number"):
                        db.upsert_po_line(tenant_id=tenant_id, po=row)
                        cnt += 1
                st.success(f"Imported {cnt} PO line(s).")
                st.rerun()
