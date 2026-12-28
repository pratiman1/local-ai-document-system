"""
services/publish_gate_enforcer.py
---------------------------------
WP2: Reader-Level Rendered-PDF Gate Evaluation & Export Blocking.

Evaluates `tools.publish_gate` (`G1–G10`) directly on the **text and geometry extracted
from the final rendered PDF**, aligned to the source PDF:
  - A book CANNOT be marked Final (`OUTCOME_READY`) or published (`CLOSED`) while any of
    `G1–G10` fails (or is `PENDING` without passing).
  - Surfaces exact failing gate IDs, measured values, thresholds, and a clear human-readable
    UI banner message so reviewers see every failing gate before export.

100% pure-Python — zero PySide6 and zero `ui/` or `streamlit` imports.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from tools.publish_gate.gates import run_all

REQUIRED_EXPORT_GATES: tuple[str, ...] = (
    "G1",
    "G2",
    "G3",
    "G4",
    "G5",
    "G6",
    "G7",
    "G8",
    "G9",
    "G10",
)


def _load_optional_book_bible(
    bible_path_or_dict: Optional[Any],
    *,
    source_pdf_path: str = "",
) -> Optional[Dict[str, Any]]:
    if isinstance(bible_path_or_dict, dict):
        return bible_path_or_dict
    if isinstance(bible_path_or_dict, (str, Path)) and str(bible_path_or_dict).strip():
        p = Path(str(bible_path_or_dict))
        if p.is_file():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError) as _b_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                _rec_inc("services.publish_gate_enforcer", "load_bible_path", _b_exc, severity="debug")
                return None
    if source_pdf_path:
        stem = Path(source_pdf_path).stem
        repo_bible_dir = Path(__file__).resolve().parents[1] / "bible"
        cand = repo_bible_dir / f"{stem}.json"
        if cand.is_file():
            try:
                return json.loads(cand.read_text(encoding="utf-8"))
            except (OSError, ValueError) as _b_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                _rec_inc("services.publish_gate_enforcer", "load_repo_bible", _b_exc, severity="debug")
                return None
    return None


def _summarize_gate_detail_and_cta(gid: str, status: str, details: Any) -> Tuple[str, str]:
    """Returns `(short_details, action_required)` for a single G1–G10 gate row."""
    det = details if isinstance(details, dict) else {}
    if status == "PASS":
        return "", "None — passed"

    if status == "PENDING":
        reason = str(det.get("reason") or "").strip()
        if gid == "G2":
            return (
                reason[:140] or "Offline LaBSE model unavailable",
                "Admin CTA: Restore/install offline LaBSE model (setu4993/LaBSE) on the server, then press Approve to re-check.",
            )
        if gid == "G6":
            return (
                reason[:140] or "pdftotext timed out or unavailable",
                "Retry CTA: Wait until the server is idle and press Approve to re-run text-layer verification.",
            )
        return (
            reason[:140] or "Check did not complete",
            "Retry CTA: Wait until the server is idle and press Approve to re-run this gate.",
        )

    if gid == "G1":
        exs = det.get("examples") or []
        names: List[str] = []
        for ex in exs:
            nm = str(ex.get("name") or ex.get("char") or "") if isinstance(ex, dict) else str(ex)
            if nm and nm not in names:
                names.append(nm)
            if len(names) >= 3:
                break
        summary = f"Found: {', '.join(names)}" if names else "Foreign-script characters detected"
        return summary, "Editor CTA: Open Page Editing Studio → remove/translate foreign-script characters and re-export PDF."

    if gid == "G2":
        unal = len(det.get("unaligned_source_examples") or [])
        outliers = det.get("length_band_outliers") or []
        parts = []
        if unal:
            parts.append(f"{unal}+ unaligned source sentences")
        if outliers:
            parts.append(f"length ratio {outliers[0].get('ratio')}")
        summary = "; ".join(parts) if parts else "Missing or truncated sentences vs source"
        return summary, "Editor CTA: Open Page Editing Studio → restore missing/truncated sentences and re-export PDF."

    if gid == "G3":
        pages = [str(p) for p in (det.get("visual_orphan_pages") or [])[:6]]
        summary = f"Pages: {', '.join(pages)}" if pages else "Incomplete paragraph endings detected"
        return summary, "Editor CTA: Open Page Editing Studio → complete truncated/dangling paragraphs on flagged pages and re-export PDF."

    if gid == "G4":
        min_pt = det.get("min_pt")
        share = det.get("share_below_floor")
        parts = []
        if min_pt is not None:
            parts.append(f"min {min_pt} pt")
        if share is not None:
            parts.append(f"{round(float(share) * 100, 1)}% below floor")
        summary = ", ".join(parts) if parts else "Body text below 10.0 pt floor"
        return summary, "Layout CTA: Open Page Editing Studio → rebuild PDF with publisher-grade body font (≥ 10 pt) on dense pages."

    if gid == "G5":
        parts = []
        if det.get("rule_strike_through"):
            parts.append(f"{det['rule_strike_through']} rule strikes")
        if det.get("text_overlap"):
            parts.append(f"{det['text_overlap']} overlaps")
        if det.get("body_in_header_footer"):
            parts.append(f"{det['body_in_header_footer']} margin intrusions")
        summary = ", ".join(parts) if parts else "Text/rule collisions detected"
        return summary, "Layout CTA: Open Page Editing Studio → inspect and resolve overlaps or margin intrusions on flagged pages."

    if gid == "G6":
        parts = []
        if det.get("cer_pdftotext_vs_pymupdf") is not None:
            parts.append(f"CER {det['cer_pdftotext_vs_pymupdf']}")
        if det.get("glued_line_wraps"):
            parts.append(f"{det['glued_line_wraps']} glued wraps")
        summary = ", ".join(parts) if parts else "Text-layer extraction mismatch"
        return summary, "Layout CTA: Re-export PDF so the text layer has clean word spacing and zero glued line wraps."

    if gid == "G7":
        return "Inconsistent glossary/bible terms", "Editor CTA: Open Page Editing Studio → align locked glossary terms and re-export PDF."

    if gid == "G8":
        missing = list((det.get("missing") or {}).keys())[:5]
        summary = f"Missing: {', '.join(missing)}" if missing else "Source numbers/dates missing"
        return summary, "Editor CTA: Open Page Editing Studio → restore missing numbers/dates from the source PDF."

    if gid == "G9":
        return "TOC completeness or page-number mismatch", "Editor CTA: Open Page Editing Studio → verify Table of Contents entries and page numbers."

    if gid == "G10":
        top = det.get("top") or []
        toks = [str(item[0]) for item in top[:5] if isinstance(item, (list, tuple)) and item]
        summary = f"Top: {', '.join(toks)}" if toks else "Leftover untranslated Latin tokens"
        return summary, "Editor CTA: Run AI Polish (verify Admin AI Budget is available) or translate leftover English words in Page Editing Studio."

    return "", "Editor CTA: Open Page Editing Studio to review and fix before re-exporting."


def _build_recommended_cta(summaries: List[Dict[str, Any]], failing_gates: List[str]) -> Dict[str, Any]:
    """Builds a concise, role-aware next-action CTA payload for Step 3 UI."""
    if not failing_gates:
        return {
            "role": "user",
            "kind": "ready_to_approve",
            "title": "Ready for Publisher-Grade Export",
            "message": "All G1–G10 checks passed. Click Approve to finalize.",
            "steps": [],
        }

    failing_rows = [s for s in summaries if s.get("id") in failing_gates]
    pending_admin = [s["id"] for s in failing_rows if s.get("status") == "PENDING" and s.get("id") == "G2"]
    pending_retry = [s["id"] for s in failing_rows if s.get("status") == "PENDING" and s.get("id") != "G2"]
    content_fails = [s["id"] for s in failing_rows if s.get("status") == "FAIL"]

    steps: List[str] = []
    if content_fails:
        steps.append(
            f"**Fix quality issues ({', '.join(content_fails)}):** Click **📝 Open Full Page Editing Studio**, resolve the flagged items listed in the table below, and re-export the PDF."
        )
    if "G10" in content_fails:
        steps.append(
            "**Check AI Polish availability:** If leftover English terms came from skipped/failed AI Polish, verify the monthly cap in **Admin Governance → AI Budget**."
        )
    if pending_admin:
        steps.append(
            f"**Admin action required ({', '.join(pending_admin)}):** Restore the offline `setu4993/LaBSE` model on the server so completeness verification can run."
        )
    if pending_retry:
        steps.append(
            f"**Retry when server is idle ({', '.join(pending_retry)}):** Wait for any running job/check to finish, then press **Approve** again to re-run."
        )

    if pending_admin and not content_fails and not pending_retry:
        role = "admin"
        kind = "admin_tooling_required"
        title = "Admin Action Required Before Export"
        message = "This PDF cannot be cleared until required server verification tooling is restored."
    elif content_fails:
        role = "user"
        kind = "fix_in_studio"
        title = "Required Action: Fix Flagged Quality Gates Before Final Export"
        message = (
            "Export is intentionally blocked to keep output publisher-grade. "
            "Follow the step(s) below and re-run Approve once fixed."
        )
    else:
        role = "wait"
        kind = "retry_when_idle"
        title = "Required Action: Retry Verification When Server Is Idle"
        message = "One or more quality checks did not finish yet — wait until the server is idle, then press Approve again."

    return {
        "role": role,
        "kind": kind,
        "title": title,
        "message": message,
        "steps": steps,
    }


def evaluate_publish_gates_for_export(
    *,
    source_pdf_path: str,
    output_pdf_path: str,
    target_lang: str = "hin",
    bible: Optional[Any] = None,
    extra_allow: Optional[set] = None,
    embed_fn: Optional[Callable[[List[str]], Any]] = None,
    run_g11: bool = False,
) -> Dict[str, Any]:
    """
    Runs `tools.publish_gate` (`G1–G10`) on the rendered `output_pdf_path` aligned to `source_pdf_path`.
    Returns a structured verdict dict:
      {
        "can_publish": bool,
        "failing_gates": List[str],
        "gate_summaries": List[Dict[str, Any]],
        "banner_message": str,
        "report": Dict[str, Any],
      }
    """
    src_p = Path(str(source_pdf_path or ""))
    out_p = Path(str(output_pdf_path or ""))
    if not src_p.is_file() or not out_p.is_file():
        missing = []
        if not src_p.is_file():
            missing.append(f"source PDF missing ({src_p})")
        if not out_p.is_file():
            missing.append(f"output PDF missing ({out_p})")
        msg = "🚫 Export Blocked — cannot verify publish gates: " + ", ".join(missing)
        return {
            "can_publish": False,
            "failing_gates": list(REQUIRED_EXPORT_GATES),
            "gate_summaries": [],
            "banner_message": msg,
            "report": {},
        }

    # Prefer offline cached LaBSE so sandbox/air-gapped workers never stall on network probes
    prev_offline = os.environ.get("HF_HUB_OFFLINE")
    if prev_offline is None:
        os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        loaded_bible = _load_optional_book_bible(bible, source_pdf_path=str(src_p))
        if loaded_bible is None:
            # Minimal valid empty bible when a book has no proposed/locked bible file yet,
            # ensuring G7 evaluates deterministically instead of staying PENDING.
            loaded_bible = {"status": "provisional_empty", "biographical_honorifics": False, "entries": []}
        report = run_all(
            str(src_p),
            str(out_p),
            extra_allow=extra_allow,
            embed_fn=embed_fn,
            bible=loaded_bible,
            run_g11=run_g11,
            target_lang=target_lang,
        )
    finally:
        if prev_offline is None:
            os.environ.pop("HF_HUB_OFFLINE", None)

    gates_map = report.get("gates") or {}
    failing_gates: List[str] = []
    summaries: List[Dict[str, Any]] = []
    for gid in REQUIRED_EXPORT_GATES:
        g = gates_map.get(gid) or {"id": gid, "name": gid, "status": "PENDING", "value": None, "threshold": None}
        st = str(g.get("status") or "PENDING").upper()
        det_summary, action_req = _summarize_gate_detail_and_cta(gid, st, g.get("details"))
        summaries.append({
            "id": gid,
            "name": str(g.get("name") or gid),
            "status": st,
            "value": g.get("value"),
            "threshold": g.get("threshold"),
            "details": det_summary,
            "action_required": action_req,
        })
        if st != "PASS":
            failing_gates.append(gid)

    can_publish = len(failing_gates) == 0
    recommended_cta = _build_recommended_cta(summaries, failing_gates)
    if can_publish:
        banner = "✅ All Publishing Gates Passed (G1–G10) on rendered PDF — cleared for Final / Publish."
    else:
        parts = []
        for s in summaries:
            if s["id"] in failing_gates:
                parts.append(f"{s['id']} {s['name']} ({s['status']}: {s['value']} vs {s['threshold']})")
        banner = (
            f"🚫 Export Blocked — {len(failing_gates)} publishing gate(s) failed on the rendered PDF: "
            + " · ".join(parts)
        )

    return {
        "can_publish": can_publish,
        "failing_gates": failing_gates,
        "gate_summaries": summaries,
        "banner_message": banner,
        "recommended_cta": recommended_cta,
        "target_lang": target_lang,
        "report": report,
    }
