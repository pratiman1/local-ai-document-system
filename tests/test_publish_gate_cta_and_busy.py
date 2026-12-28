"""
tests/test_publish_gate_cta_and_busy.py
---------------------------------------
Pure-Python unit tests verifying:
  1. Every failing/pending G1-G10 gate produces actionable `action_required` + `details`
     and a role-aware `recommended_cta` without weakening publisher-grade blocking.
  2. `services.gate_jobs` reports distinct `"queued"` (server busy) vs `"running"` banners,
     exposes non-blocking `get_gate_queue_status()`, and preserves `recommended_cta` while
     staying 100% compatible with minimal 4-key test verdicts.
  3. `web.guided_outcome_workspace._render_blocked_publish_gates` renders error banner,
     CTA instructions, and gate summary dataframe cleanly.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services import gate_jobs
from services.publish_gate_enforcer import (
    REQUIRED_EXPORT_GATES,
    _build_recommended_cta,
    _summarize_gate_detail_and_cta,
)
from web.guided_outcome_workspace import _render_blocked_publish_gates


def test_every_failing_and_pending_gate_has_actionable_cta() -> None:
    sample_details = {
        "G1": {"examples": [{"name": "BENGALI LETTER PA"}]},
        "G2": {"unaligned_source_examples": ["Missing sentence."]},
        "G3": {"visual_orphan_pages": [2, 5, 9]},
        "G4": {"min_pt": 7.8, "share_below_floor": 0.92},
        "G5": {"rule_strike_through": 4, "text_overlap": 12, "body_in_header_footer": 2},
        "G6": {"cer_pdftotext_vs_pymupdf": 0.02, "glued_line_wraps": 5},
        "G7": {},
        "G8": {"missing": {"1999": 1}},
        "G9": {},
        "G10": {"top": [("Trigonal", 12), ("Lewis", 9)]},
    }
    for gid in REQUIRED_EXPORT_GATES:
        d_pass, a_pass = _summarize_gate_detail_and_cta(gid, "PASS", {})
        assert d_pass == "" and "passed" in a_pass.lower()

        d_fail, a_fail = _summarize_gate_detail_and_cta(gid, "FAIL", sample_details[gid])
        assert d_fail and "CTA:" in a_fail

        d_pend, a_pend = _summarize_gate_detail_and_cta(gid, "PENDING", {"reason": "unavailable"})
        assert d_pend and "CTA:" in a_pend

    # G2 PENDING alone -> admin role
    cta_adm = _build_recommended_cta(
        [{"id": "G2", "status": "PENDING"}],
        ["G2"],
    )
    assert cta_adm["role"] == "admin" and cta_adm["steps"]

    # G6 PENDING alone -> wait/retry role
    cta_wait = _build_recommended_cta(
        [{"id": "G6", "status": "PENDING"}],
        ["G6"],
    )
    assert cta_wait["role"] == "wait" and cta_wait["steps"]

    # Content fails (incl. G10) -> user role + Page Editing Studio + AI Budget hint
    cta_usr = _build_recommended_cta(
        [{"id": "G1", "status": "FAIL"}, {"id": "G10", "status": "FAIL"}],
        ["G1", "G10"],
    )
    assert cta_usr["role"] == "user"
    joined = " ".join(cta_usr["steps"])
    assert "Page Editing Studio" in joined and "AI Budget" in joined

    # All passed -> ready_to_approve
    cta_ok = _build_recommended_cta([], [])
    assert cta_ok["kind"] == "ready_to_approve" and cta_ok["steps"] == []


def test_gate_jobs_queued_vs_running_and_optional_cta_persistence(tmp_path: Path) -> None:
    p = tmp_path / "state.json"
    w_queued = gate_jobs._waiting(p, phase="queued")
    assert w_queued["pending"] is True and w_queued["queue_phase"] == "queued"
    assert "busy" in w_queued["banner_message"].lower() and "queued" in w_queued["banner_message"].lower()

    w_run = gate_jobs._waiting(p, phase="running")
    assert w_run["pending"] is True and w_run["queue_phase"] == "running"
    assert "running" in w_run["banner_message"].lower()

    # Non-blocking queue status reports not busy when unlocked
    assert gate_jobs.get_gate_queue_status()["busy"] is False

    # _run preserves optional recommended_cta when present
    state_file = tmp_path / "job.json"
    gate_jobs._write(
        state_file,
        {
            "state": "running",
            "phase": "queued",
            "token": "tok123",
            "source": str(tmp_path / "s.pdf"),
            "output": str(tmp_path / "o.pdf"),
            "lang": "hin",
        },
    )
    fake_verdict = {
        "can_publish": False,
        "failing_gates": ["G2"],
        "gate_summaries": [{"id": "G2", "status": "PENDING"}],
        "banner_message": "blocked",
        "recommended_cta": {"role": "admin", "kind": "admin_tooling_required", "title": "Admin CTA", "steps": ["Restore LaBSE"]},
    }
    with patch("services.publish_gate_enforcer.evaluate_publish_gates_for_export", return_value=fake_verdict):
        gate_jobs._run(state_file, "tok123")
    saved = gate_jobs.check_status(str(state_file))
    assert saved["recommended_cta"]["role"] == "admin"


def test_render_blocked_publish_gates_outputs_error_cta_and_table() -> None:
    calls: list[tuple[str, object]] = []
    fake_st = SimpleNamespace(
        error=lambda m: calls.append(("error", m)),
        info=lambda m: calls.append(("info", m)),
        warning=lambda m: calls.append(("warning", m)),
        dataframe=lambda rows, **_kw: calls.append(("dataframe", rows)),
    )
    verdict = {
        "can_publish": False,
        "failing_gates": ["G1", "G2"],
        "banner_message": "Export Blocked",
        "gate_summaries": [
            {"id": "G1", "name": "Script purity", "status": "FAIL", "value": 3, "threshold": 0, "details": "Bengali", "action_required": "Editor CTA"},
            {"id": "G2", "name": "Completeness", "status": "PENDING", "value": None, "threshold": 0, "details": "No LaBSE", "action_required": "Admin CTA"},
        ],
    }
    _render_blocked_publish_gates(fake_st, verdict)
    kinds = [k for k, _ in calls]
    assert "error" in kinds and "info" in kinds and "dataframe" in kinds


def test_pdftotext_pages_falls_back_to_chunks_on_timeout(tmp_path: Path) -> None:
    from tools.publish_gate import gates

    fake_pdf = tmp_path / "big.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4")

    class _FakeDoc:
        def __len__(self):
            return 2

        def close(self):
            return None

    def _fake_run(cmd, **_kw):
        if "-f" not in cmd:
            raise subprocess.TimeoutExpired(cmd, 120)
        return SimpleNamespace(returncode=0, stdout=b"Page 1\fPage 2\f", stderr=b"")

    fake_pymupdf = SimpleNamespace(open=lambda _p: _FakeDoc())
    with patch("subprocess.run", side_effect=_fake_run), patch.dict(sys.modules, {"pymupdf": fake_pymupdf}):
        pages = gates._pdftotext_pages(str(fake_pdf))
    assert pages == ["Page 1", "Page 2"]
