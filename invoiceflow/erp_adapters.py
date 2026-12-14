"""
invoiceflow/erp_adapters.py
---------------------------
Stage 5 Universal ERP Handoff Engine ("Send to Any ERP") for Klingua InvoiceFlow AI.

Built-in Pluggable Adapters (`ERPAdapterInterface`):
  1. `SAPS4HanaAdapter` (`sap_s4hana`) — SAP S/4HANA / SAP RISE OData `API_SUPPLIERINVOICE_PROCESS_SRV`
  2. `TallyPrimeAdapter` (`tallyprime`) — TallyPrime XML Purchase Voucher with GST ledgers
  3. `UniversalRestWebhookAdapter` (`rest_webhook`) — Zoho Books, NetSuite, Dynamics 365, Odoo,
     or any Custom REST/Webhook with Bearer/Basic/OAuth2/HMAC-SHA256 + Visual JSON Field Mapper
  4. `BatchFileExportAdapter` (`batch_export`) — Structured JSON / CSV / XML packet

Every dispatch uses an `Idempotency-Key` (`invoiceflow_<id>`), captures the target ERP Document
Number (e.g. SAP `5105600123`), logs attempts in `erp_dispatch_logs`, and locks the invoice as
`POSTED_TO_ERP` upon success.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import hmac
import io
import json
import urllib.request
from abc import ABC, abstractmethod
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional
from xml.sax.saxutils import escape as xml_escape

from invoiceflow.db import InvoiceFlowDB


def apply_visual_field_mapping(invoice: Dict[str, Any], field_mapping: Dict[str, str]) -> Dict[str, Any]:
    """
    Applies a Visual JSON Field Mapper (`{"target.nested.path": "source_field"}`)
    so Admin can map Klingua invoice fields to any custom ERP JSON payload without code.
    """
    if not field_mapping:
        return {
            "invoiceflow_id": invoice.get("id", ""),
            "invoiceNumber": invoice.get("invoice_number", ""),
            "invoiceDate": invoice.get("invoice_date", ""),
            "currency": invoice.get("currency", "INR"),
            "vendorName": invoice.get("vendor_name", ""),
            "vendorGstin": invoice.get("vendor_gstin", ""),
            "poNumber": invoice.get("po_number", ""),
            "subtotal": float(invoice.get("subtotal") or 0.0),
            "cgstAmount": float(invoice.get("cgst_amount") or 0.0),
            "sgstAmount": float(invoice.get("sgst_amount") or 0.0),
            "igstAmount": float(invoice.get("igst_amount") or 0.0),
            "grandTotal": float(invoice.get("grand_total") or 0.0),
            "lineItems": invoice.get("line_items") or [],
        }

    out: Dict[str, Any] = {}
    for target_path, src_key in field_mapping.items():
        val = invoice.get(src_key)
        parts = [p.strip() for p in str(target_path).split(".") if p.strip()]
        if not parts:
            continue
        cur = out
        for p in parts[:-1]:
            if p not in cur or not isinstance(cur[p], dict):
                cur[p] = {}
            cur = cur[p]
        cur[parts[-1]] = val
    return out


class ERPAdapterInterface(ABC):
    """Base contract for all InvoiceFlow AI ERP connectors."""

    adapter_type: str = "generic"

    @abstractmethod
    def build_payload(self, invoice: Dict[str, Any], config: Dict[str, Any]) -> Any:
        ...

    @abstractmethod
    def dispatch(
        self,
        invoice: Dict[str, Any],
        config: Dict[str, Any],
        *,
        secret_value: str = "",
        idempotency_key: str = "",
        http_send_fn: Optional[Callable[[str, bytes, Dict[str, str], float], Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        ...


def _default_http_post(url: str, body: bytes, headers: Dict[str, str], timeout: float = 20.0) -> Dict[str, Any]:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw) if raw.strip().startswith("{") else {"raw": raw}
        except Exception:
            parsed = {"raw": raw}
        return {"status": int(getattr(resp, "status", 200)), "body": parsed}


def _build_auth_headers(auth_type: str, secret_value: str, body: bytes) -> Dict[str, str]:
    at = (auth_type or "bearer").strip().lower()
    sec = (secret_value or "").strip()
    headers: Dict[str, str] = {}
    if not sec:
        return headers
    if at == "bearer" or at == "oauth2":
        headers["Authorization"] = f"Bearer {sec}"
    elif at == "basic":
        tok = base64.b64encode(sec.encode("utf-8")).decode("ascii")
        headers["Authorization"] = f"Basic {tok}"
    elif at == "hmac":
        sig = hmac.new(sec.encode("utf-8"), body, hashlib.sha256).hexdigest()
        headers["X-InvoiceFlow-Signature"] = f"sha256={sig}"
    return headers


class SAPS4HanaAdapter(ERPAdapterInterface):
    """Maps normalized invoice data to SAP S/4HANA / SAP RISE `API_SUPPLIERINVOICE_PROCESS_SRV` OData JSON."""

    adapter_type = "sap_s4hana"

    def build_payload(self, invoice: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
        inv_date = str(invoice.get("invoice_date") or datetime.now(timezone.utc).strftime("%Y-%m-%d"))
        po_no = str(invoice.get("po_number") or "")
        sap_lines = []
        for idx, li in enumerate(invoice.get("line_items") or [], start=1):
            sap_lines.append({
                "SupplierInvoiceItem": str(idx),
                "PurchaseOrder": po_no,
                "PurchaseOrderItem": f"{int(li.get('line_number') or idx) * 10:05d}",
                "DocumentCurrency": str(invoice.get("currency") or "INR"),
                "SupplierInvoiceItemAmount": f"{float(li.get('line_total') or 0.0):.2f}",
                "QuantityInPurchaseOrderUnit": str(float(li.get("quantity") or 1.0)),
                "PurchaseOrderQuantityUnit": str(li.get("unit_of_measure") or "EA"),
                "SupplierInvoiceItemText": str(li.get("description_normalized_english") or li.get("description_original") or "")[:50],
                "TaxCode": "I1" if float(invoice.get("igst_amount") or 0.0) > 0 else "C1",
            })
        return {
            "CompanyCode": str((config.get("field_mapping") or {}).get("CompanyCode") or "1000"),
            "DocumentDate": inv_date,
            "PostingDate": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "SupplierInvoiceIDByInvcgParty": str(invoice.get("invoice_number") or ""),
            "InvoicingParty": str(invoice.get("vendor_gstin") or invoice.get("vendor_name") or ""),
            "DocumentCurrency": str(invoice.get("currency") or "INR"),
            "InvoiceGrossAmount": f"{float(invoice.get('grand_total') or 0.0):.2f}",
            "TaxIsCalculatedAutomatically": True,
            "to_SuplrInvcItemPurOrdRef": {"results": sap_lines},
        }

    def dispatch(
        self,
        invoice: Dict[str, Any],
        config: Dict[str, Any],
        *,
        secret_value: str = "",
        idempotency_key: str = "",
        http_send_fn: Optional[Callable[[str, bytes, Dict[str, str], float], Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        payload = self.build_payload(invoice, config)
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Idempotency-Key": idempotency_key or f"invoiceflow_{invoice.get('id', '')}",
            **_build_auth_headers(str(config.get("auth_type") or "basic"), secret_value, body),
        }
        url = str(config.get("endpoint_url") or "").strip()
        if not url:
            return {"ok": False, "http_status": 0, "error": "SAP endpoint_url is not configured.", "payload": payload}
        sender = http_send_fn or _default_http_post
        try:
            resp = sender(url, body, headers, 25.0)
            st = int(resp.get("status", 200))
            rb = resp.get("body") if isinstance(resp.get("body"), dict) else {}
            doc_no = str(
                rb.get("SupplierInvoice")
                or (rb.get("d") or {}).get("SupplierInvoice")
                or rb.get("erp_document_number")
                or ""
            )
            ok = 200 <= st < 300
            return {"ok": ok, "http_status": st, "erp_document_number": doc_no, "payload": payload, "response": rb}
        except Exception as exc:
            return {"ok": False, "http_status": 0, "error": str(exc), "payload": payload}


class TallyPrimeAdapter(ERPAdapterInterface):
    """Generates TallyPrime-compliant XML Purchase Voucher with GST input ledgers."""

    adapter_type = "tallyprime"

    def build_payload(self, invoice: Dict[str, Any], config: Dict[str, Any]) -> str:
        inv_date = str(invoice.get("invoice_date") or datetime.now(timezone.utc).strftime("%Y%m%d")).replace("-", "")[:8]
        vendor = xml_escape(str(invoice.get("vendor_name") or "Sundry Creditor"))
        inv_no = xml_escape(str(invoice.get("invoice_number") or ""))
        grand = float(invoice.get("grand_total") or 0.0)
        sub = float(invoice.get("subtotal") or grand)
        cgst = float(invoice.get("cgst_amount") or 0.0)
        sgst = float(invoice.get("sgst_amount") or 0.0)
        igst = float(invoice.get("igst_amount") or 0.0)

        tax_ledgers = ""
        if cgst > 0:
            tax_ledgers += f"<ALLLEDGERENTRIES.LIST><LEDGERNAME>Input CGST</LEDGERNAME><ISDEEMEDPOSITIVE>Yes</ISDEEMEDPOSITIVE><AMOUNT>-{cgst:.2f}</AMOUNT></ALLLEDGERENTRIES.LIST>"
        if sgst > 0:
            tax_ledgers += f"<ALLLEDGERENTRIES.LIST><LEDGERNAME>Input SGST</LEDGERNAME><ISDEEMEDPOSITIVE>Yes</ISDEEMEDPOSITIVE><AMOUNT>-{sgst:.2f}</AMOUNT></ALLLEDGERENTRIES.LIST>"
        if igst > 0:
            tax_ledgers += f"<ALLLEDGERENTRIES.LIST><LEDGERNAME>Input IGST</LEDGERNAME><ISDEEMEDPOSITIVE>Yes</ISDEEMEDPOSITIVE><AMOUNT>-{igst:.2f}</AMOUNT></ALLLEDGERENTRIES.LIST>"

        return (
            '<?xml version="1.0" encoding="UTF-8"?>'
            "<ENVELOPE><HEADER><TALLYREQUEST>Import Data</TALLYREQUEST></HEADER>"
            "<BODY><IMPORTDATA><REQUESTDESC><REPORTNAME>Vouchers</REPORTNAME></REQUESTDESC>"
            "<REQUESTDATA><TALLYMESSAGE>"
            '<VOUCHER VCHTYPE="Purchase" ACTION="Create">'
            f"<DATE>{inv_date}</DATE>"
            f"<REFERENCE>{inv_no}</REFERENCE>"
            f"<PARTYLEDGERNAME>{vendor}</PARTYLEDGERNAME>"
            f"<ALLLEDGERENTRIES.LIST><LEDGERNAME>{vendor}</LEDGERNAME><ISDEEMEDPOSITIVE>No</ISDEEMEDPOSITIVE><AMOUNT>{grand:.2f}</AMOUNT></ALLLEDGERENTRIES.LIST>"
            f"<ALLLEDGERENTRIES.LIST><LEDGERNAME>Purchase Account</LEDGERNAME><ISDEEMEDPOSITIVE>Yes</ISDEEMEDPOSITIVE><AMOUNT>-{sub:.2f}</AMOUNT></ALLLEDGERENTRIES.LIST>"
            f"{tax_ledgers}"
            "</VOUCHER></TALLYMESSAGE></REQUESTDATA></IMPORTDATA></BODY></ENVELOPE>"
        )

    def dispatch(
        self,
        invoice: Dict[str, Any],
        config: Dict[str, Any],
        *,
        secret_value: str = "",
        idempotency_key: str = "",
        http_send_fn: Optional[Callable[[str, bytes, Dict[str, str], float], Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        xml_str = self.build_payload(invoice, config)
        url = str(config.get("endpoint_url") or "").strip()
        if not url:
            return {"ok": True, "http_status": 200, "erp_document_number": f"TALLY-XML-{invoice.get('invoice_number', '')}", "payload": {"xml": xml_str}}
        body = xml_str.encode("utf-8")
        headers = {
            "Content-Type": "application/xml",
            "Idempotency-Key": idempotency_key or f"invoiceflow_{invoice.get('id', '')}",
            **_build_auth_headers(str(config.get("auth_type") or "none"), secret_value, body),
        }
        sender = http_send_fn or _default_http_post
        try:
            resp = sender(url, body, headers, 20.0)
            st = int(resp.get("status", 200))
            return {"ok": 200 <= st < 300, "http_status": st, "erp_document_number": f"TALLY-{invoice.get('invoice_number', '')}", "payload": {"xml": xml_str}, "response": resp.get("body")}
        except Exception as exc:
            return {"ok": False, "http_status": 0, "error": str(exc), "payload": {"xml": xml_str}}


class UniversalRestWebhookAdapter(ERPAdapterInterface):
    """Universal REST/Webhook ERP adapter (Zoho Books, NetSuite, Dynamics 365, Odoo, Custom ERPs)."""

    adapter_type = "rest_webhook"

    def build_payload(self, invoice: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
        return apply_visual_field_mapping(invoice, config.get("field_mapping") or {})

    def dispatch(
        self,
        invoice: Dict[str, Any],
        config: Dict[str, Any],
        *,
        secret_value: str = "",
        idempotency_key: str = "",
        http_send_fn: Optional[Callable[[str, bytes, Dict[str, str], float], Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        payload = self.build_payload(invoice, config)
        body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Idempotency-Key": idempotency_key or f"invoiceflow_{invoice.get('id', '')}",
            **_build_auth_headers(str(config.get("auth_type") or "bearer"), secret_value, body),
        }
        url = str(config.get("endpoint_url") or "").strip()
        if not url:
            return {"ok": False, "http_status": 0, "error": "Webhook endpoint_url is not configured.", "payload": payload}
        sender = http_send_fn or _default_http_post
        try:
            resp = sender(url, body, headers, 20.0)
            st = int(resp.get("status", 200))
            rb = resp.get("body") if isinstance(resp.get("body"), dict) else {}
            doc_no = str(rb.get("erp_document_number") or rb.get("voucher_id") or rb.get("id") or "")
            return {"ok": 200 <= st < 300, "http_status": st, "erp_document_number": doc_no, "payload": payload, "response": rb}
        except Exception as exc:
            return {"ok": False, "http_status": 0, "error": str(exc), "payload": payload}


class BatchFileExportAdapter(ERPAdapterInterface):
    """Generates structured JSON & CSV batch export payloads for sFTP / air-gapped ERPs."""

    adapter_type = "batch_export"

    def build_payload(self, invoice: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["invoice_id", "invoice_number", "invoice_date", "vendor_name", "vendor_gstin", "po_number", "subtotal", "cgst", "sgst", "igst", "grand_total"])
        writer.writerow([
            invoice.get("id"), invoice.get("invoice_number"), invoice.get("invoice_date"),
            invoice.get("vendor_name"), invoice.get("vendor_gstin"), invoice.get("po_number"),
            invoice.get("subtotal"), invoice.get("cgst_amount"), invoice.get("sgst_amount"),
            invoice.get("igst_amount"), invoice.get("grand_total"),
        ])
        return {"json_payload": apply_visual_field_mapping(invoice, config.get("field_mapping") or {}), "csv_text": buf.getvalue()}

    def dispatch(
        self,
        invoice: Dict[str, Any],
        config: Dict[str, Any],
        *,
        secret_value: str = "",
        idempotency_key: str = "",
        http_send_fn: Optional[Callable[[str, bytes, Dict[str, str], float], Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        payload = self.build_payload(invoice, config)
        return {"ok": True, "http_status": 200, "erp_document_number": f"BATCH-{invoice.get('invoice_number') or invoice.get('id')}", "payload": payload}


ADAPTER_REGISTRY: Dict[str, ERPAdapterInterface] = {
    "sap_s4hana": SAPS4HanaAdapter(),
    "tallyprime": TallyPrimeAdapter(),
    "rest_webhook": UniversalRestWebhookAdapter(),
    "batch_export": BatchFileExportAdapter(),
}


def dispatch_invoice_to_erp(
    db: InvoiceFlowDB,
    invoice_id: str,
    *,
    tenant_id: str,
    connector_config: Dict[str, Any],
    secret_value: str = "",
    http_send_fn: Optional[Callable[[str, bytes, Dict[str, str], float], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Dispatches an approved/ready invoice to the selected ERP adapter with idempotency protection,
    logs every attempt in `erp_dispatch_logs`, schedules exponential-backoff retry on transient
    failure, and locks the invoice as `POSTED_TO_ERP` upon success.
    """
    inv = db.get_invoice(invoice_id, tenant_id=tenant_id)
    if inv is None:
        return {"ok": False, "error": "Invoice not found."}
    if inv["status"] == "POSTED_TO_ERP":
        return {"ok": True, "already_posted": True, "erp_document_number": inv.get("erp_document_number", "")}

    atype = str(connector_config.get("adapter_type") or "rest_webhook").strip().lower()
    adapter = ADAPTER_REGISTRY.get(atype) or ADAPTER_REGISTRY["rest_webhook"]
    idem_key = f"invoiceflow_{inv['id']}"
    attempt_num = len(inv.get("dispatch_logs") or []) + 1

    res = adapter.dispatch(
        inv,
        connector_config,
        secret_value=secret_value,
        idempotency_key=idem_key,
        http_send_fn=http_send_fn,
    )
    ok = bool(res.get("ok"))
    doc_no = str(res.get("erp_document_number") or "")
    retry_at = ""
    if not ok:
        backoff_min = min(60, 2 ** min(5, attempt_num))
        retry_at = (datetime.now(timezone.utc) + timedelta(minutes=backoff_min)).isoformat()

    db.record_dispatch_log(
        invoice_id=invoice_id,
        tenant_id=tenant_id,
        connector_id=str(connector_config.get("id") or ""),
        idempotency_key=idem_key,
        status="SUCCESS" if ok else "RETRY_SCHEDULED",
        http_status=int(res.get("http_status") or 0),
        erp_document_number=doc_no,
        payload_preview=res.get("payload") if isinstance(res.get("payload"), dict) else {"raw": str(res.get("payload"))[:500]},
        response_summary=str(res.get("error") or res.get("response") or "OK"),
        attempt_number=attempt_num,
        next_retry_at=retry_at,
    )
    return {
        "ok": ok,
        "erp_document_number": doc_no,
        "http_status": int(res.get("http_status") or 0),
        "idempotency_key": idem_key,
        "next_retry_at": retry_at,
        "payload": res.get("payload"),
        "error": res.get("error", ""),
    }
