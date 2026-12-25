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
from typing import Any, Callable, Dict, List, Optional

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
        summaries.append({
            "id": gid,
            "name": str(g.get("name") or gid),
            "status": st,
            "value": g.get("value"),
            "threshold": g.get("threshold"),
        })
        if st != "PASS":
            failing_gates.append(gid)

    can_publish = len(failing_gates) == 0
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
        "target_lang": target_lang,
        "report": report,
    }
