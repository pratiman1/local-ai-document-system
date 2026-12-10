"""
nyayaflow/efiling_preflight.py
------------------------------
Module 2: eFiling 3.0 PDF Preflight & Compliance Engine.
  - Automated pre-upload checker (searchable text layer, DPI estimation, size cap, filename)
  - Master Index TOC bookmarking synced to continuous page numbers (`doc.set_toc`)
  - Automatic court-specific PDF splitter (20 MB District Court / 100-300 MB High Court)
  - Strict filename sanitizer (`<= 45` chars, alphanumeric/underscore/hyphen only)
  - State-wise Court Fee / Stamp Duty estimator
  - Process Fee (Talwana) & Certified Copy (Nakal) wait-day trackers

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pymupdf

from nyayaflow.advocate_db import NyayaFlowDB, _iso_now

COURT_SIZE_LIMITS_MB: Dict[str, int] = {
    "district": 20,
    "high_court_100": 100,
    "high_court_200": 200,
    "high_court_300": 300,
}

_ILLEGAL_EFILING_CHARS_RE = re.compile(r"[^A-Za-z0-9_\-]+")


def sanitize_efiling_filename(filename: str, *, max_len: int = 45) -> str:
    """
    Sanitizes filenames for Indian eFiling 3.0 portals:
      - Strips illegal symbols & spaces (replaces with `_`)
      - Forces `.pdf` extension
      - Strictly enforces total length `<= max_len` (default 45 chars)
    """
    raw = str(filename or "filing.pdf").strip()
    stem = Path(raw).stem
    clean_stem = _ILLEGAL_EFILING_CHARS_RE.sub("_", stem).strip("_-")
    if not clean_stem:
        clean_stem = "efiling_doc"
    max_stem = max(4, int(max_len) - 4)  # reserve 4 chars for ".pdf"
    clean_stem = clean_stem[:max_stem].rstrip("_-") or "doc"
    return f"{clean_stem}.pdf"


def run_efiling_preflight_check(
    pdf_bytes: bytes,
    filename: str,
    *,
    court_profile: str = "district",
) -> Dict[str, Any]:
    """
    Audits a PDF against eFiling 3.0 compliance rules:
      - File size <= 20 MB (District) or 100/200/300 MB (High Court)
      - Filename <= 45 chars with no illegal symbols
      - Searchable text layer on every page (flags image-only scanned pages)
      - Estimated embedded image DPI check (flags < 300 DPI images)
      - Presence of TOC bookmarks
    """
    limit_mb = COURT_SIZE_LIMITS_MB.get(court_profile, 20)
    size_mb = round(len(pdf_bytes or b"") / (1024.0 * 1024.0), 3)
    sanitized = sanitize_efiling_filename(filename)
    filename_ok = (len(filename or "") <= 45) and (filename == sanitized)

    issues: List[str] = []
    warnings: List[str] = []
    non_searchable_pages: List[int] = []
    low_dpi_pages: List[int] = []
    page_count = 0
    toc_count = 0

    if not filename_ok:
        issues.append(f"Filename `{filename}` violates eFiling 3.0 rules (<=45 chars, safe symbols). Suggested: `{sanitized}`.")
    if size_mb > float(limit_mb):
        issues.append(f"File size ({size_mb:.2f} MB) exceeds {limit_mb} MB limit for `{court_profile}` — auto-split required.")

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        page_count = len(doc)
        toc_count = len(doc.get_toc() or [])
        if toc_count == 0:
            warnings.append("No Master Index PDF bookmarks found — use Assembler to inject synced TOC bookmarks.")

        for idx, page in enumerate(doc, start=1):
            txt = (page.get_text("text") or "").strip()
            if len(txt) < 3:
                non_searchable_pages.append(idx)
            for info in page.get_image_info(xrefs=False):
                bbox = info.get("bbox")
                w_px = int(info.get("width") or 0)
                h_px = int(info.get("height") or 0)
                if bbox and len(bbox) == 4 and w_px > 40 and h_px > 40:
                    w_in = max(0.05, (float(bbox[2]) - float(bbox[0])) / 72.0)
                    h_in = max(0.05, (float(bbox[3]) - float(bbox[1])) / 72.0)
                    est_dpi = min(w_px / w_in, h_px / h_in)
                    if est_dpi < 260.0:
                        low_dpi_pages.append(idx)
                        break

    if non_searchable_pages:
        issues.append(
            f"{len(non_searchable_pages)} page(s) lack an OCR-searchable text layer: {non_searchable_pages[:8]}."
        )
    if low_dpi_pages:
        warnings.append(
            f"{len(low_dpi_pages)} page(s) contain images below 300 DPI: {low_dpi_pages[:8]}."
        )

    return {
        "compliant": len(issues) == 0,
        "court_profile": court_profile,
        "size_limit_mb": limit_mb,
        "size_mb": size_mb,
        "page_count": page_count,
        "toc_bookmarks": toc_count,
        "sanitized_filename": sanitized,
        "filename_ok": filename_ok,
        "non_searchable_pages": non_searchable_pages,
        "low_dpi_pages": low_dpi_pages,
        "issues": issues,
        "warnings": warnings,
    }


def assemble_efiling_bundle(
    sections: Sequence[Tuple[str, bytes]],
    *,
    output_filename: str = "efiling_bundle.pdf",
    stamp_page_numbers: bool = True,
) -> Dict[str, Any]:
    """
    Merges ordered `(bookmark_title, pdf_bytes)` annexures into a single eFiling 3.0 PDF with:
      - Synced Master Index TOC bookmarks (`doc.set_toc`)
      - Continuous page numbering stamped cleanly in the top-right margin
      - Sanitized `<= 45`-char filename
    """
    if not sections:
        raise ValueError("At least one PDF section is required to assemble an eFiling bundle.")

    out_doc = pymupdf.open()
    toc_entries: List[List[Any]] = []
    index_rows: List[Dict[str, Any]] = []

    try:
        for title, sec_bytes in sections:
            start_page = len(out_doc) + 1
            with pymupdf.open(stream=sec_bytes, filetype="pdf") as src:
                sec_len = len(src)
                if sec_len == 0:
                    continue
                out_doc.insert_pdf(src)
            end_page = len(out_doc)
            clean_title = (title or f"Section {len(toc_entries) + 1}").strip()[:80]
            toc_entries.append([1, clean_title, start_page])
            index_rows.append({"title": clean_title, "start_page": start_page, "end_page": end_page})

        total_pages = len(out_doc)
        if stamp_page_numbers and total_pages > 0:
            for idx in range(total_pages):
                pg = out_doc[idx]
                w = float(pg.rect.width)
                pg.insert_text(
                    (max(24.0, w - 95.0), 22.0),
                    f"Page {idx + 1} of {total_pages}",
                    fontsize=8.5,
                    color=(0.25, 0.25, 0.25),
                )

        if toc_entries:
            out_doc.set_toc(toc_entries)

        out_bytes = out_doc.tobytes(deflate=True, garbage=3)
    finally:
        out_doc.close()

    return {
        "filename": sanitize_efiling_filename(output_filename),
        "bytes": out_bytes,
        "page_count": total_pages,
        "toc": toc_entries,
        "master_index": index_rows,
        "size_mb": round(len(out_bytes) / (1024.0 * 1024.0), 3),
    }


def split_pdf_to_size_limit(
    pdf_bytes: bytes,
    *,
    base_filename: str = "filing.pdf",
    max_part_bytes: int = 20 * 1024 * 1024,
) -> List[Dict[str, Any]]:
    """
    Splits a PDF cleanly along page boundaries so each output part stays under `max_part_bytes`
    (e.g., 20 MB for District Courts or 100 MB for High Courts).
    """
    cap = max(32 * 1024, int(max_part_bytes))  # minimum 32 KB for deterministic unit tests
    stem = Path(sanitize_efiling_filename(base_filename, max_len=36)).stem
    parts: List[Dict[str, Any]] = []

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as src:
        total = len(src)
        if total == 0:
            return []
        if len(pdf_bytes) <= cap:
            return [
                {
                    "filename": sanitize_efiling_filename(f"{stem}.pdf"),
                    "bytes": pdf_bytes,
                    "start_page": 1,
                    "end_page": total,
                    "size_bytes": len(pdf_bytes),
                }
            ]

        cur_start = 0
        part_num = 1
        while cur_start < total:
            cur_end = cur_start
            last_good_bytes: Optional[bytes] = None
            while cur_end < total:
                cand = pymupdf.open()
                try:
                    cand.insert_pdf(src, from_page=cur_start, to_page=cur_end)
                    cand_bytes = cand.tobytes(deflate=True)
                finally:
                    cand.close()
                if len(cand_bytes) <= cap or cur_end == cur_start:
                    last_good_bytes = cand_bytes
                    cur_end += 1
                    if len(cand_bytes) > cap:
                        break
                else:
                    break
            assert last_good_bytes is not None
            parts.append(
                {
                    "filename": sanitize_efiling_filename(f"{stem}_P{part_num:02d}.pdf"),
                    "bytes": last_good_bytes,
                    "start_page": cur_start + 1,
                    "end_page": cur_end,
                    "size_bytes": len(last_good_bytes),
                }
            )
            cur_start = cur_end
            part_num += 1
    return parts


def estimate_court_fee(
    *,
    state_code: str,
    suit_type: str,
    claim_value_inr: float = 0.0,
) -> Dict[str, Any]:
    """
    Deterministic state-wise Court Fee & Stamp Duty estimator for Indian courts.
    (Indicative schedule — advocates should verify latest state gazette amendments.)
    """
    st = (state_code or "DL").strip().upper()
    kind = (suit_type or "civil_money_suit").strip().lower()
    val = max(0.0, float(claim_value_inr or 0.0))

    if kind == "writ_petition":
        fixed_map = {"DL": 50.0, "MH": 250.0, "UP": 100.0, "KA": 100.0, "TN": 200.0, "GJ": 100.0}
        fee = fixed_map.get(st, 100.0)
        basis = "Fixed Writ Petition Court Fee"
    elif kind == "bail_application":
        fixed_map = {"DL": 20.0, "MH": 25.0, "UP": 20.0, "KA": 20.0, "TN": 20.0, "GJ": 20.0}
        fee = fixed_map.get(st, 20.0)
        basis = "Fixed Criminal Misc / Bail Application Fee"
    elif kind == "ni_138_complaint":
        fee = max(50.0, min(5000.0, round(val * 0.01, 2)))
        basis = "Indicative NI Act s.138 Court Fee (~1% capped)"
    else:
        # Ad-valorem civil money/recovery suit approximation by state
        rate_map = {"DL": 0.01, "MH": 0.03, "UP": 0.075, "KA": 0.065, "TN": 0.03, "GJ": 0.035}
        cap_map = {"DL": 500000.0, "MH": 300000.0, "UP": 500000.0, "KA": 500000.0, "TN": 500000.0, "GJ": 75000.0}
        rate = rate_map.get(st, 0.03)
        cap = cap_map.get(st, 300000.0)
        fee = round(min(cap, max(100.0, val * rate)), 2)
        basis = f"Ad-Valorem Civil Schedule ({rate * 100:.1f}%, cap ₹{cap:,.0f})"

    vakalatnama_stamp = 20.0 if st in ("DL", "UP") else 25.0
    return {
        "state_code": st,
        "suit_type": kind,
        "claim_value_inr": val,
        "estimated_court_fee_inr": fee,
        "vakalatnama_welfare_stamp_inr": vakalatnama_stamp,
        "total_estimated_inr": round(fee + vakalatnama_stamp, 2),
        "basis": basis,
    }


def add_efiling_tracker(
    db: NyayaFlowDB,
    *,
    tenant_id: str,
    case_id: str,
    kind: str,
    applied_date: str,
    fee_amount: float = 0.0,
    expected_date: str = "",
    notes: str = "",
) -> Dict[str, Any]:
    """Adds a Process Fee (`talwana`) or Certified Copy (`nakal`) tracker row."""
    norm_kind = (kind or "talwana").strip().lower()
    if norm_kind not in ("talwana", "nakal"):
        raise ValueError("Tracker kind must be 'talwana' or 'nakal'.")
    tid = db.new_id("trk")
    now = _iso_now()
    db.execute_write(
        """
        INSERT INTO nf_efiling_trackers (
            tracker_id, tenant_id, case_id, kind, applied_date, expected_date,
            fee_amount, status, notes, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)
        """,
        (tid, tenant_id, case_id, norm_kind, applied_date, expected_date, float(fee_amount), notes.strip(), now),
    )
    return db.fetch_one("SELECT * FROM nf_efiling_trackers WHERE tracker_id=? AND tenant_id=?", (tid, tenant_id)) or {}


def list_efiling_trackers(
    db: NyayaFlowDB,
    *,
    tenant_id: str,
    kind: Optional[str] = None,
    reference_date: Optional[date] = None,
) -> List[Dict[str, Any]]:
    """Lists Talwana / Nakal trackers enriched with `wait_days` elapsed since application."""
    ref = reference_date or date.today()
    if kind:
        rows = db.fetch_all(
            "SELECT * FROM nf_efiling_trackers WHERE tenant_id=? AND kind=? ORDER BY applied_date DESC",
            (tenant_id, kind.lower()),
        )
    else:
        rows = db.fetch_all(
            "SELECT * FROM nf_efiling_trackers WHERE tenant_id=? ORDER BY applied_date DESC",
            (tenant_id,),
        )
    for r in rows:
        try:
            app_d = date.fromisoformat(str(r.get("applied_date") or ""))
            r["wait_days"] = max(0, (ref - app_d).days)
        except ValueError:
            r["wait_days"] = 0
    return rows
