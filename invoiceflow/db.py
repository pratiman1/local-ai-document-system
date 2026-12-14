"""
invoiceflow/db.py
-----------------
Dedicated SQLite WAL persistence layer for Klingua InvoiceFlow AI (`storage/invoiceflow.db`).

Tables (all strictly `tenant_id`-scoped):
  1. invoice_documents
  2. invoice_line_items
  3. invoice_exceptions
  4. approval_matrix_rules
  5. vendor_master_mirror
  6. purchase_order_mirror
  7. erp_connector_configs
  8. erp_dispatch_logs

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_invoice_number(raw: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (raw or "").strip().upper())


def derive_fiscal_year(invoice_date: str) -> str:
    """Derives Indian fiscal year (e.g. FY2026-27) from YYYY-MM-DD or DD-MM-YYYY."""
    s = (invoice_date or "").strip()
    m = re.search(r"(\d{4})-(\d{1,2})", s)
    if m:
        yr, mo = int(m.group(1)), int(m.group(2))
        return f"FY{yr}-{(yr + 1) % 100:02d}" if mo >= 4 else f"FY{yr - 1}-{yr % 100:02d}"
    m2 = re.search(r"(\d{1,2})[/-](\d{1,2})[/-](\d{4})", s)
    if m2:
        mo, yr = int(m2.group(2)), int(m2.group(3))
        return f"FY{yr}-{(yr + 1) % 100:02d}" if mo >= 4 else f"FY{yr - 1}-{yr % 100:02d}"
    now = datetime.now(timezone.utc)
    yr = now.year
    return f"FY{yr}-{(yr + 1) % 100:02d}" if now.month >= 4 else f"FY{yr - 1}-{yr % 100:02d}"


class InvoiceFlowDB:
    """Thread-safe, tenant-isolated SQLite WAL database for Klingua InvoiceFlow AI."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        base = Path(__file__).resolve().parents[1] / "storage"
        self.db_path = Path(db_path) if db_path is not None else (base / "invoiceflow.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=10000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS invoice_documents (
                    id                        TEXT PRIMARY KEY,
                    tenant_id                 TEXT NOT NULL,
                    created_by                TEXT NOT NULL DEFAULT '',
                    source_channel            TEXT NOT NULL DEFAULT 'upload',
                    sha256_hash               TEXT NOT NULL DEFAULT '',
                    raw_image_path            TEXT NOT NULL DEFAULT '',
                    enhanced_image_path       TEXT NOT NULL DEFAULT '',
                    blur_score                REAL NOT NULL DEFAULT 100.0,
                    status                    TEXT NOT NULL DEFAULT 'CAPTURED',
                    invoice_number            TEXT NOT NULL DEFAULT '',
                    normalized_invoice_number TEXT NOT NULL DEFAULT '',
                    fiscal_year               TEXT NOT NULL DEFAULT '',
                    invoice_date              TEXT NOT NULL DEFAULT '',
                    due_date                  TEXT NOT NULL DEFAULT '',
                    currency                  TEXT NOT NULL DEFAULT 'INR',
                    vendor_name               TEXT NOT NULL DEFAULT '',
                    vendor_gstin              TEXT NOT NULL DEFAULT '',
                    vendor_pan                TEXT NOT NULL DEFAULT '',
                    vendor_address            TEXT NOT NULL DEFAULT '',
                    buyer_gstin               TEXT NOT NULL DEFAULT '',
                    po_number                 TEXT NOT NULL DEFAULT '',
                    grn_number                TEXT NOT NULL DEFAULT '',
                    irn                       TEXT NOT NULL DEFAULT '',
                    ack_number                TEXT NOT NULL DEFAULT '',
                    place_of_supply           TEXT NOT NULL DEFAULT '',
                    payment_terms             TEXT NOT NULL DEFAULT '',
                    bank_account              TEXT NOT NULL DEFAULT '',
                    ifsc                      TEXT NOT NULL DEFAULT '',
                    department                TEXT NOT NULL DEFAULT 'General',
                    subtotal                  REAL NOT NULL DEFAULT 0.0,
                    cgst_amount               REAL NOT NULL DEFAULT 0.0,
                    sgst_amount               REAL NOT NULL DEFAULT 0.0,
                    igst_amount               REAL NOT NULL DEFAULT 0.0,
                    cess_amount               REAL NOT NULL DEFAULT 0.0,
                    round_off                 REAL NOT NULL DEFAULT 0.0,
                    grand_total               REAL NOT NULL DEFAULT 0.0,
                    field_confidence_json     TEXT NOT NULL DEFAULT '{}',
                    field_bboxes_json         TEXT NOT NULL DEFAULT '{}',
                    erp_document_number       TEXT NOT NULL DEFAULT '',
                    approval_step             INTEGER NOT NULL DEFAULT 0,
                    required_approver_role    TEXT NOT NULL DEFAULT 'ap_processor',
                    approved_by               TEXT NOT NULL DEFAULT '',
                    rejection_reason          TEXT NOT NULL DEFAULT '',
                    created_at                TEXT NOT NULL,
                    updated_at                TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_inv_tenant_status
                    ON invoice_documents (tenant_id, status, updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_inv_dup_guard
                    ON invoice_documents (tenant_id, vendor_gstin, normalized_invoice_number, fiscal_year);
                CREATE INDEX IF NOT EXISTS idx_inv_sha256
                    ON invoice_documents (tenant_id, sha256_hash);

                CREATE TABLE IF NOT EXISTS invoice_line_items (
                    id                             TEXT PRIMARY KEY,
                    invoice_id                     TEXT NOT NULL REFERENCES invoice_documents(id) ON DELETE CASCADE,
                    tenant_id                      TEXT NOT NULL,
                    line_number                    INTEGER NOT NULL DEFAULT 1,
                    item_code                      TEXT NOT NULL DEFAULT '',
                    description_original           TEXT NOT NULL DEFAULT '',
                    description_normalized_english TEXT NOT NULL DEFAULT '',
                    hsn_sac_code                   TEXT NOT NULL DEFAULT '',
                    quantity                       REAL NOT NULL DEFAULT 1.0,
                    unit_of_measure                TEXT NOT NULL DEFAULT 'EA',
                    unit_price                     REAL NOT NULL DEFAULT 0.0,
                    tax_rate                       REAL NOT NULL DEFAULT 0.0,
                    tax_amount                     REAL NOT NULL DEFAULT 0.0,
                    line_total                     REAL NOT NULL DEFAULT 0.0,
                    confidence                     REAL NOT NULL DEFAULT 1.0,
                    bbox_json                      TEXT NOT NULL DEFAULT '[]'
                );

                CREATE TABLE IF NOT EXISTS invoice_exceptions (
                    id           TEXT PRIMARY KEY,
                    invoice_id   TEXT NOT NULL REFERENCES invoice_documents(id) ON DELETE CASCADE,
                    tenant_id    TEXT NOT NULL,
                    reason_code  TEXT NOT NULL,
                    severity     TEXT NOT NULL DEFAULT 'BLOCKER',
                    field_name   TEXT NOT NULL DEFAULT '',
                    message      TEXT NOT NULL DEFAULT '',
                    resolved     INTEGER NOT NULL DEFAULT 0,
                    resolved_by  TEXT NOT NULL DEFAULT '',
                    resolved_at  TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS approval_matrix_rules (
                    id            TEXT PRIMARY KEY,
                    tenant_id     TEXT NOT NULL,
                    rule_name     TEXT NOT NULL,
                    min_amount    REAL NOT NULL DEFAULT 0.0,
                    max_amount    REAL NOT NULL DEFAULT 999999999.0,
                    department    TEXT NOT NULL DEFAULT 'ANY',
                    invoice_type  TEXT NOT NULL DEFAULT 'ANY',
                    approver_role TEXT NOT NULL DEFAULT 'ap_processor',
                    step_order    INTEGER NOT NULL DEFAULT 1,
                    is_active     INTEGER NOT NULL DEFAULT 1
                );

                CREATE TABLE IF NOT EXISTS vendor_master_mirror (
                    id           TEXT PRIMARY KEY,
                    tenant_id    TEXT NOT NULL,
                    vendor_code  TEXT NOT NULL,
                    vendor_name  TEXT NOT NULL,
                    gstin        TEXT NOT NULL DEFAULT '',
                    pan          TEXT NOT NULL DEFAULT '',
                    bank_account TEXT NOT NULL DEFAULT '',
                    ifsc         TEXT NOT NULL DEFAULT '',
                    is_active    INTEGER NOT NULL DEFAULT 1,
                    updated_at   TEXT NOT NULL,
                    UNIQUE (tenant_id, vendor_code)
                );

                CREATE TABLE IF NOT EXISTS purchase_order_mirror (
                    id               TEXT PRIMARY KEY,
                    tenant_id        TEXT NOT NULL,
                    po_number        TEXT NOT NULL,
                    vendor_code      TEXT NOT NULL DEFAULT '',
                    line_number      INTEGER NOT NULL DEFAULT 1,
                    item_code        TEXT NOT NULL DEFAULT '',
                    hsn_sac_code     TEXT NOT NULL DEFAULT '',
                    ordered_qty      REAL NOT NULL DEFAULT 0.0,
                    grn_received_qty REAL NOT NULL DEFAULT 0.0,
                    unit_price       REAL NOT NULL DEFAULT 0.0,
                    currency         TEXT NOT NULL DEFAULT 'INR',
                    status           TEXT NOT NULL DEFAULT 'OPEN',
                    updated_at       TEXT NOT NULL,
                    UNIQUE (tenant_id, po_number, line_number)
                );

                CREATE TABLE IF NOT EXISTS erp_connector_configs (
                    id                 TEXT PRIMARY KEY,
                    tenant_id          TEXT NOT NULL,
                    profile_name       TEXT NOT NULL,
                    adapter_type       TEXT NOT NULL DEFAULT 'rest_webhook',
                    endpoint_url       TEXT NOT NULL DEFAULT '',
                    auth_type          TEXT NOT NULL DEFAULT 'bearer',
                    vault_secret_key   TEXT NOT NULL DEFAULT '',
                    field_mapping_json TEXT NOT NULL DEFAULT '{}',
                    is_default         INTEGER NOT NULL DEFAULT 0,
                    is_enabled         INTEGER NOT NULL DEFAULT 1,
                    last_tested_at     TEXT NOT NULL DEFAULT '',
                    last_test_status   TEXT NOT NULL DEFAULT '',
                    UNIQUE (tenant_id, profile_name)
                );

                CREATE TABLE IF NOT EXISTS erp_dispatch_logs (
                    id                   TEXT PRIMARY KEY,
                    invoice_id           TEXT NOT NULL REFERENCES invoice_documents(id) ON DELETE CASCADE,
                    tenant_id            TEXT NOT NULL,
                    connector_id         TEXT NOT NULL DEFAULT '',
                    idempotency_key      TEXT NOT NULL,
                    attempt_number       INTEGER NOT NULL DEFAULT 1,
                    status               TEXT NOT NULL DEFAULT 'QUEUED',
                    http_status          INTEGER NOT NULL DEFAULT 0,
                    erp_document_number  TEXT NOT NULL DEFAULT '',
                    payload_preview_json TEXT NOT NULL DEFAULT '{}',
                    response_summary     TEXT NOT NULL DEFAULT '',
                    next_retry_at        TEXT NOT NULL DEFAULT '',
                    created_at           TEXT NOT NULL
                );
                """
            )

    @staticmethod
    def _hydrate_invoice(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        for col, out_k in (("field_confidence_json", "field_confidence"), ("field_bboxes_json", "field_bboxes")):
            try:
                d[out_k] = json.loads(d.get(col) or "{}")
            except Exception:
                d[out_k] = {}
        return d

    # ---- Invoices CRUD ----
    def create_invoice(
        self,
        *,
        tenant_id: str,
        created_by: str,
        header: Dict[str, Any],
        line_items: Sequence[Dict[str, Any]] = (),
        source_channel: str = "upload",
        sha256_hash: str = "",
        raw_image_path: str = "",
        enhanced_image_path: str = "",
        blur_score: float = 100.0,
        field_confidence: Optional[Dict[str, float]] = None,
        field_bboxes: Optional[Dict[str, List[float]]] = None,
    ) -> Dict[str, Any]:
        inv_id = f"inv_{uuid.uuid4().hex[:12]}"
        now = _iso_now()
        inv_no = str(header.get("invoice_number") or "").strip()
        inv_date = str(header.get("invoice_date") or "").strip()
        norm_no = normalize_invoice_number(inv_no)
        fy = str(header.get("fiscal_year") or derive_fiscal_year(inv_date))

        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO invoice_documents (
                    id, tenant_id, created_by, source_channel, sha256_hash,
                    raw_image_path, enhanced_image_path, blur_score, status,
                    invoice_number, normalized_invoice_number, fiscal_year,
                    invoice_date, due_date, currency, vendor_name, vendor_gstin,
                    vendor_pan, vendor_address, buyer_gstin, po_number, grn_number,
                    irn, ack_number, place_of_supply, payment_terms, bank_account,
                    ifsc, department, subtotal, cgst_amount, sgst_amount, igst_amount,
                    cess_amount, round_off, grand_total, field_confidence_json,
                    field_bboxes_json, created_at, updated_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, 'EXTRACTED',
                    ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    inv_id, str(tenant_id), str(created_by), str(source_channel), str(sha256_hash),
                    str(raw_image_path), str(enhanced_image_path), float(blur_score),
                    inv_no, norm_no, fy,
                    inv_date, str(header.get("due_date") or ""), str(header.get("currency") or "INR"),
                    str(header.get("vendor_name") or ""), str(header.get("vendor_gstin") or "").upper(),
                    str(header.get("vendor_pan") or "").upper(), str(header.get("vendor_address") or ""),
                    str(header.get("buyer_gstin") or "").upper(), str(header.get("po_number") or ""),
                    str(header.get("grn_number") or ""), str(header.get("irn") or ""),
                    str(header.get("ack_number") or ""), str(header.get("place_of_supply") or ""),
                    str(header.get("payment_terms") or ""), str(header.get("bank_account") or ""),
                    str(header.get("ifsc") or "").upper(), str(header.get("department") or "General"),
                    float(header.get("subtotal") or 0.0), float(header.get("cgst_amount") or 0.0),
                    float(header.get("sgst_amount") or 0.0), float(header.get("igst_amount") or 0.0),
                    float(header.get("cess_amount") or 0.0), float(header.get("round_off") or 0.0),
                    float(header.get("grand_total") or 0.0),
                    json.dumps(field_confidence or {}, ensure_ascii=False),
                    json.dumps(field_bboxes or {}, ensure_ascii=False),
                    now, now,
                ),
            )
            for idx, li in enumerate(line_items, start=1):
                conn.execute(
                    """
                    INSERT INTO invoice_line_items (
                        id, invoice_id, tenant_id, line_number, item_code,
                        description_original, description_normalized_english, hsn_sac_code,
                        quantity, unit_of_measure, unit_price, tax_rate, tax_amount,
                        line_total, confidence, bbox_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"li_{uuid.uuid4().hex[:12]}", inv_id, str(tenant_id),
                        int(li.get("line_number") or idx), str(li.get("item_code") or ""),
                        str(li.get("description_original") or li.get("description") or ""),
                        str(li.get("description_normalized_english") or li.get("description_original") or li.get("description") or ""),
                        str(li.get("hsn_sac_code") or ""),
                        float(li.get("quantity") or 1.0), str(li.get("unit_of_measure") or "EA"),
                        float(li.get("unit_price") or 0.0), float(li.get("tax_rate") or 0.0),
                        float(li.get("tax_amount") or 0.0), float(li.get("line_total") or 0.0),
                        float(li.get("confidence") or 1.0), json.dumps(li.get("bbox") or []),
                    ),
                )
        return self.get_invoice(inv_id, tenant_id=tenant_id)  # type: ignore[return-value]

    def get_invoice(self, invoice_id: str, *, tenant_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM invoice_documents WHERE id = ? AND tenant_id = ?",
                (str(invoice_id), str(tenant_id)),
            ).fetchone()
            if row is None:
                return None
            inv = self._hydrate_invoice(row)
            lines = conn.execute(
                "SELECT * FROM invoice_line_items WHERE invoice_id = ? AND tenant_id = ? ORDER BY line_number ASC",
                (str(invoice_id), str(tenant_id)),
            ).fetchall()
            inv["line_items"] = [dict(r) for r in lines]
            excs = conn.execute(
                "SELECT * FROM invoice_exceptions WHERE invoice_id = ? AND tenant_id = ? ORDER BY resolved ASC, severity ASC",
                (str(invoice_id), str(tenant_id)),
            ).fetchall()
            inv["exceptions"] = [dict(r) for r in excs]
            logs = conn.execute(
                "SELECT * FROM erp_dispatch_logs WHERE invoice_id = ? AND tenant_id = ? ORDER BY created_at DESC",
                (str(invoice_id), str(tenant_id)),
            ).fetchall()
            inv["dispatch_logs"] = [dict(r) for r in logs]
            return inv

    def list_invoices(self, *, tenant_id: str, status: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM invoice_documents WHERE tenant_id = ? AND status = ? ORDER BY updated_at DESC LIMIT ?",
                    (str(tenant_id), str(status).upper(), int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM invoice_documents WHERE tenant_id = ? ORDER BY updated_at DESC LIMIT ?",
                    (str(tenant_id), int(limit)),
                ).fetchall()
        return [self._hydrate_invoice(r) for r in rows]

    def update_invoice_fields(
        self,
        invoice_id: str,
        *,
        tenant_id: str,
        updates: Dict[str, Any],
        line_items: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Optional[Dict[str, Any]]:
        allowed = {
            "status", "invoice_number", "invoice_date", "due_date", "currency",
            "vendor_name", "vendor_gstin", "vendor_pan", "vendor_address", "buyer_gstin",
            "po_number", "grn_number", "irn", "ack_number", "place_of_supply",
            "payment_terms", "bank_account", "ifsc", "department",
            "subtotal", "cgst_amount", "sgst_amount", "igst_amount", "cess_amount",
            "round_off", "grand_total", "erp_document_number", "approval_step",
            "required_approver_role", "approved_by", "rejection_reason",
        }
        clean = {k: v for k, v in (updates or {}).items() if k in allowed}
        if "invoice_number" in clean:
            clean["normalized_invoice_number"] = normalize_invoice_number(str(clean["invoice_number"]))
        if "invoice_date" in clean:
            clean["fiscal_year"] = derive_fiscal_year(str(clean["invoice_date"]))
        clean["updated_at"] = _iso_now()

        with self._lock, self._connect() as conn:
            if clean:
                set_clause = ", ".join(f"{k} = ?" for k in clean)
                conn.execute(
                    f"UPDATE invoice_documents SET {set_clause} WHERE id = ? AND tenant_id = ?",
                    (*clean.values(), str(invoice_id), str(tenant_id)),
                )
            if line_items is not None:
                conn.execute(
                    "DELETE FROM invoice_line_items WHERE invoice_id = ? AND tenant_id = ?",
                    (str(invoice_id), str(tenant_id)),
                )
                for idx, li in enumerate(line_items, start=1):
                    conn.execute(
                        """
                        INSERT INTO invoice_line_items (
                            id, invoice_id, tenant_id, line_number, item_code,
                            description_original, description_normalized_english, hsn_sac_code,
                            quantity, unit_of_measure, unit_price, tax_rate, tax_amount,
                            line_total, confidence, bbox_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            f"li_{uuid.uuid4().hex[:12]}", str(invoice_id), str(tenant_id),
                            int(li.get("line_number") or idx), str(li.get("item_code") or ""),
                            str(li.get("description_original") or ""),
                            str(li.get("description_normalized_english") or li.get("description_original") or ""),
                            str(li.get("hsn_sac_code") or ""),
                            float(li.get("quantity") or 1.0), str(li.get("unit_of_measure") or "EA"),
                            float(li.get("unit_price") or 0.0), float(li.get("tax_rate") or 0.0),
                            float(li.get("tax_amount") or 0.0), float(li.get("line_total") or 0.0),
                            float(li.get("confidence") or 1.0), json.dumps(li.get("bbox") or []),
                        ),
                    )
        return self.get_invoice(invoice_id, tenant_id=tenant_id)

    def replace_exceptions(self, invoice_id: str, *, tenant_id: str, exceptions: Sequence[Dict[str, Any]]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "DELETE FROM invoice_exceptions WHERE invoice_id = ? AND tenant_id = ?",
                (str(invoice_id), str(tenant_id)),
            )
            for ex in exceptions:
                conn.execute(
                    """
                    INSERT INTO invoice_exceptions (
                        id, invoice_id, tenant_id, reason_code, severity, field_name, message, resolved
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 0)
                    """,
                    (
                        f"exc_{uuid.uuid4().hex[:10]}", str(invoice_id), str(tenant_id),
                        str(ex.get("reason_code") or "VALIDATION_ERROR"),
                        str(ex.get("severity") or "BLOCKER"),
                        str(ex.get("field_name") or ""),
                        str(ex.get("message") or ""),
                    ),
                )

    def find_duplicate_invoices(
        self,
        *,
        tenant_id: str,
        exclude_invoice_id: str,
        vendor_gstin: str,
        normalized_invoice_number: str,
        fiscal_year: str,
        sha256_hash: str = "",
    ) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, invoice_number, vendor_gstin, fiscal_year, status
                FROM invoice_documents
                WHERE tenant_id = ? AND id != ? AND status != 'REJECTED'
                  AND (
                    (vendor_gstin != '' AND vendor_gstin = ? AND normalized_invoice_number != '' AND normalized_invoice_number = ? AND fiscal_year = ?)
                    OR (? != '' AND sha256_hash = ?)
                  )
                """,
                (
                    str(tenant_id), str(exclude_invoice_id),
                    str(vendor_gstin).upper(), str(normalized_invoice_number), str(fiscal_year),
                    str(sha256_hash), str(sha256_hash),
                ),
            ).fetchall()
        return [dict(r) for r in rows]

    # ---- Vendor & PO Master Mirrors ----
    def upsert_vendor(self, *, tenant_id: str, vendor: Dict[str, Any]) -> None:
        now = _iso_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO vendor_master_mirror (
                    id, tenant_id, vendor_code, vendor_name, gstin, pan, bank_account, ifsc, is_active, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (tenant_id, vendor_code) DO UPDATE SET
                    vendor_name = excluded.vendor_name,
                    gstin = excluded.gstin,
                    pan = excluded.pan,
                    bank_account = excluded.bank_account,
                    ifsc = excluded.ifsc,
                    is_active = excluded.is_active,
                    updated_at = excluded.updated_at
                """,
                (
                    f"vnd_{uuid.uuid4().hex[:10]}", str(tenant_id),
                    str(vendor["vendor_code"]).strip(), str(vendor["vendor_name"]).strip(),
                    str(vendor.get("gstin") or "").upper(), str(vendor.get("pan") or "").upper(),
                    str(vendor.get("bank_account") or "").strip(), str(vendor.get("ifsc") or "").upper(),
                    1 if vendor.get("is_active", True) else 0, now,
                ),
            )

    def find_vendor(self, *, tenant_id: str, gstin: str = "", vendor_name: str = "") -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if gstin:
                row = conn.execute(
                    "SELECT * FROM vendor_master_mirror WHERE tenant_id = ? AND gstin = ?",
                    (str(tenant_id), str(gstin).upper()),
                ).fetchone()
                if row:
                    return dict(row)
            if vendor_name:
                row = conn.execute(
                    "SELECT * FROM vendor_master_mirror WHERE tenant_id = ? AND LOWER(vendor_name) = LOWER(?)",
                    (str(tenant_id), str(vendor_name).strip()),
                ).fetchone()
                if row:
                    return dict(row)
        return None

    def list_vendors(self, *, tenant_id: str) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM vendor_master_mirror WHERE tenant_id = ? ORDER BY vendor_name ASC",
                (str(tenant_id),),
            ).fetchall()
        return [dict(r) for r in rows]

    def upsert_po_line(self, *, tenant_id: str, po: Dict[str, Any]) -> None:
        now = _iso_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO purchase_order_mirror (
                    id, tenant_id, po_number, vendor_code, line_number, item_code,
                    hsn_sac_code, ordered_qty, grn_received_qty, unit_price, currency, status, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (tenant_id, po_number, line_number) DO UPDATE SET
                    vendor_code = excluded.vendor_code,
                    item_code = excluded.item_code,
                    hsn_sac_code = excluded.hsn_sac_code,
                    ordered_qty = excluded.ordered_qty,
                    grn_received_qty = excluded.grn_received_qty,
                    unit_price = excluded.unit_price,
                    currency = excluded.currency,
                    status = excluded.status,
                    updated_at = excluded.updated_at
                """,
                (
                    f"po_{uuid.uuid4().hex[:10]}", str(tenant_id),
                    str(po["po_number"]).strip(), str(po.get("vendor_code") or "").strip(),
                    int(po.get("line_number") or 1), str(po.get("item_code") or "").strip(),
                    str(po.get("hsn_sac_code") or "").strip(),
                    float(po.get("ordered_qty") or 0.0), float(po.get("grn_received_qty") or 0.0),
                    float(po.get("unit_price") or 0.0), str(po.get("currency") or "INR"),
                    str(po.get("status") or "OPEN"), now,
                ),
            )

    def get_po_lines(self, *, tenant_id: str, po_number: str) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM purchase_order_mirror WHERE tenant_id = ? AND po_number = ? ORDER BY line_number ASC",
                (str(tenant_id), str(po_number).strip()),
            ).fetchall()
        return [dict(r) for r in rows]

    def list_pos(self, *, tenant_id: str) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM purchase_order_mirror WHERE tenant_id = ? ORDER BY po_number ASC, line_number ASC",
                (str(tenant_id),),
            ).fetchall()
        return [dict(r) for r in rows]

    # ---- COA Approval Matrix Rules ----
    def upsert_coa_rule(self, *, tenant_id: str, rule: Dict[str, Any]) -> str:
        rid = str(rule.get("id") or f"coa_{uuid.uuid4().hex[:10]}")
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO approval_matrix_rules (
                    id, tenant_id, rule_name, min_amount, max_amount, department,
                    invoice_type, approver_role, step_order, is_active
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (id) DO UPDATE SET
                    rule_name = excluded.rule_name,
                    min_amount = excluded.min_amount,
                    max_amount = excluded.max_amount,
                    department = excluded.department,
                    invoice_type = excluded.invoice_type,
                    approver_role = excluded.approver_role,
                    step_order = excluded.step_order,
                    is_active = excluded.is_active
                """,
                (
                    rid, str(tenant_id), str(rule.get("rule_name") or "Default Tier"),
                    float(rule.get("min_amount") or 0.0), float(rule.get("max_amount") or 999999999.0),
                    str(rule.get("department") or "ANY"), str(rule.get("invoice_type") or "ANY").upper(),
                    str(rule.get("approver_role") or "ap_processor").lower(),
                    int(rule.get("step_order") or 1), 1 if rule.get("is_active", True) else 0,
                ),
            )
        return rid

    def list_coa_rules(self, *, tenant_id: str) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM approval_matrix_rules WHERE tenant_id = ? AND is_active = 1 ORDER BY min_amount ASC, step_order ASC",
                (str(tenant_id),),
            ).fetchall()
        return [dict(r) for r in rows]

    # ---- ERP Connectors & Dispatch Logs ----
    def upsert_erp_connector(self, *, tenant_id: str, cfg: Dict[str, Any]) -> str:
        cid = str(cfg.get("id") or f"erp_{uuid.uuid4().hex[:10]}")
        with self._lock, self._connect() as conn:
            if cfg.get("is_default"):
                conn.execute("UPDATE erp_connector_configs SET is_default = 0 WHERE tenant_id = ?", (str(tenant_id),))
            conn.execute(
                """
                INSERT INTO erp_connector_configs (
                    id, tenant_id, profile_name, adapter_type, endpoint_url,
                    auth_type, vault_secret_key, field_mapping_json, is_default,
                    is_enabled, last_tested_at, last_test_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (tenant_id, profile_name) DO UPDATE SET
                    adapter_type = excluded.adapter_type,
                    endpoint_url = excluded.endpoint_url,
                    auth_type = excluded.auth_type,
                    vault_secret_key = excluded.vault_secret_key,
                    field_mapping_json = excluded.field_mapping_json,
                    is_default = excluded.is_default,
                    is_enabled = excluded.is_enabled
                """,
                (
                    cid, str(tenant_id), str(cfg["profile_name"]).strip(),
                    str(cfg.get("adapter_type") or "rest_webhook"),
                    str(cfg.get("endpoint_url") or "").strip(),
                    str(cfg.get("auth_type") or "bearer"),
                    str(cfg.get("vault_secret_key") or ""),
                    json.dumps(cfg.get("field_mapping") or {}, ensure_ascii=False),
                    1 if cfg.get("is_default") else 0,
                    1 if cfg.get("is_enabled", True) else 0,
                    str(cfg.get("last_tested_at") or ""),
                    str(cfg.get("last_test_status") or ""),
                ),
            )
            row = conn.execute(
                "SELECT id FROM erp_connector_configs WHERE tenant_id = ? AND profile_name = ?",
                (str(tenant_id), str(cfg["profile_name"]).strip()),
            ).fetchone()
            return str(row["id"]) if row else cid

    def list_erp_connectors(self, *, tenant_id: str) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM erp_connector_configs WHERE tenant_id = ? ORDER BY is_default DESC, profile_name ASC",
                (str(tenant_id),),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["field_mapping"] = json.loads(d.get("field_mapping_json") or "{}")
            except Exception:
                d["field_mapping"] = {}
            out.append(d)
        return out

    def record_dispatch_log(
        self,
        *,
        invoice_id: str,
        tenant_id: str,
        connector_id: str,
        idempotency_key: str,
        status: str,
        http_status: int = 0,
        erp_document_number: str = "",
        payload_preview: Optional[Dict[str, Any]] = None,
        response_summary: str = "",
        attempt_number: int = 1,
        next_retry_at: str = "",
    ) -> str:
        lid = f"dsp_{uuid.uuid4().hex[:10]}"
        now = _iso_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO erp_dispatch_logs (
                    id, invoice_id, tenant_id, connector_id, idempotency_key,
                    attempt_number, status, http_status, erp_document_number,
                    payload_preview_json, response_summary, next_retry_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    lid, str(invoice_id), str(tenant_id), str(connector_id), str(idempotency_key),
                    int(attempt_number), str(status).upper(), int(http_status), str(erp_document_number),
                    json.dumps(payload_preview or {}, ensure_ascii=False, default=str)[:4000],
                    str(response_summary)[:1000], str(next_retry_at), now,
                ),
            )
            if str(status).upper() == "SUCCESS" and erp_document_number:
                conn.execute(
                    """
                    UPDATE invoice_documents
                    SET status = 'POSTED_TO_ERP', erp_document_number = ?, updated_at = ?
                    WHERE id = ? AND tenant_id = ?
                    """,
                    (str(erp_document_number), now, str(invoice_id), str(tenant_id)),
                )
        return lid
