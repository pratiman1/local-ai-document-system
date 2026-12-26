"""
services/workflow_navigator.py
------------------------------
Phase 25: Guided Multi-Tab Workflow State Machine & Interlink Navigator.

Provides a deterministic, 100% pure-Python model for:
- Tracking the user's live progress across the 4 core document steps (+ optional NyayaFlow AI):
    Step 1: Translate & Convert (`translate`)
    Step 2: Page Editing Studio (`word`)
    Step 3: AI Correction & Editorial Studio (`ai_corr`)
    Step 4: Book Library & Export (`books`)
    Optional: NyayaFlow AI (`nyayaflow`)
- Computing the next recommended step and safe programmatic tab switches (`_pending_main_tab`)
  so cross-tab handoff buttons jump directly to the destination tab with zero StreamlitAPIException.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

from typing import Any, Dict, List, MutableMapping, Optional, Sequence, Tuple

GUIDED_STEPS: Tuple[Dict[str, str], ...] = (
    {
        "step": "1",
        "tab_key": "translate",
        "short_label": "1. Upload & Translate",
        "action_label": "📖 Go to Step 1: Translate & Convert",
        "hint": "Upload a document, choose target language(s) & Human-Quality mode, and start conversion.",
    },
    {
        "step": "2",
        "tab_key": "word",
        "short_label": "2. Proofread & Edit",
        "action_label": "📝 Go to Step 2: Page Editing Studio",
        "hint": "Review translated pages side-by-side, apply grammar fixes, and mark proofreading complete.",
    },
    {
        "step": "3",
        "tab_key": "ai_corr",
        "short_label": "3. AI Polish & Editorial",
        "action_label": "🤖 Go to Step 3: AI Correction & Editorial",
        "hint": "Run 5-stage Editorial Book Studio, glossary checks, or Offline Book RAG Q&A.",
    },
    {
        "step": "4",
        "tab_key": "books",
        "short_label": "4. Book Library & Export",
        "action_label": "📚 Go to Step 4: Book Library",
        "hint": "Preview, convert, and download your exact-format PDF, DOCX, HTML Flipbook, or EPUB.",
    },
)


def request_tab_navigation(
    session_state: MutableMapping[str, Any],
    target_tab_key: str,
    *,
    notice: str = "",
    notice_level: str = "success",
) -> None:
    """
    Queues a safe programmatic tab switch consumed BEFORE `st.radio(key='active_main_tab')`
    renders on the next rerun (prevents StreamlitAPIException).
    """
    clean_key = (target_tab_key or "translate").strip()
    session_state["_pending_main_tab"] = clean_key
    if notice:
        session_state["_pending_nav_notice"] = (notice_level, notice)


def consume_pending_tab_navigation(
    session_state: MutableMapping[str, Any],
    valid_tab_keys: Sequence[str],
    *,
    default_tab: str = "translate",
) -> Tuple[str, Optional[Tuple[str, str]]]:
    """
    Applies any queued `_pending_main_tab` to `session_state['active_main_tab']`
    before the tab selector widget is instantiated.
    Returns `(active_tab_key, optional_notice_tuple)`.
    """
    valid = list(valid_tab_keys)
    fallback = default_tab if default_tab in valid else (valid[0] if valid else "translate")

    pending = session_state.pop("_pending_main_tab", None)
    if isinstance(pending, str) and pending in valid:
        session_state["active_main_tab"] = pending
    elif isinstance(pending, str):
        # A button led to a tab this account does not have; say so instead of doing nothing.
        session_state["_pending_nav_notice"] = ("warning", "That module is not available for your account.")

    current = session_state.get("active_main_tab")
    if current not in valid:
        session_state["active_main_tab"] = fallback

    notice = session_state.pop("_pending_nav_notice", None)
    if not (isinstance(notice, tuple) and len(notice) == 2):
        notice = None
    return str(session_state["active_main_tab"]), notice


def compute_guided_workflow_state(
    session_state: MutableMapping[str, Any],
    *,
    active_tab_key: str = "translate",
    nyayaflow_enabled: bool = False,
) -> Dict[str, Any]:
    """
    Computes live completion state across all 4 guided steps and determines the
    single clearest next recommended action for the user.
    """
    multi_bundle = session_state.get("multi_bundle")
    proc_bundle = session_state.get("processed_bundle")

    has_translated = False
    proofread_done = False
    if isinstance(multi_bundle, dict) and isinstance(multi_bundle.get("languages"), dict) and multi_bundle["languages"]:
        has_translated = True
        proofread_done = any(
            isinstance(lb, dict) and bool(lb.get("proofreading_complete"))
            for lb in multi_bundle["languages"].values()
        )
    elif isinstance(proc_bundle, dict) and bool(proc_bundle.get("pages")):
        has_translated = True
        proofread_done = bool(proc_bundle.get("proofreading_complete"))

    editorial_done = bool(session_state.get("segments")) or bool(session_state.get("editorial_chapter_reviews"))
    published_done = bool(session_state.get("last_published_bundle") or session_state.get("published_files"))

    done_map = {
        "translate": has_translated,
        "word": proofread_done,
        "ai_corr": editorial_done,
        "books": published_done,
    }

    steps_out: List[Dict[str, Any]] = []
    next_step: Optional[Dict[str, Any]] = None
    for spec in GUIDED_STEPS:
        tk = spec["tab_key"]
        is_done = bool(done_map.get(tk, False))
        is_current = (active_tab_key == tk)
        status = "done" if is_done else ("current" if is_current else "pending")
        badge = "✅" if is_done else ("🔵" if is_current else "⚪")
        item = {
            **spec,
            "done": is_done,
            "current": is_current,
            "status": status,
            "badge": badge,
        }
        steps_out.append(item)
        if not is_done and next_step is None:
            next_step = item

    if next_step is None:
        next_step = steps_out[-1]

    completed_count = sum(1 for s in steps_out if s["done"])
    return {
        "steps": steps_out,
        "completed_count": completed_count,
        "total_steps": len(steps_out),
        "progress_fraction": round(completed_count / float(len(steps_out)), 2),
        "next_step": next_step,
        "has_translated": has_translated,
        "proofread_done": proofread_done,
        "nyayaflow_enabled": nyayaflow_enabled,
    }


JOURNEY_5_STEPS: Tuple[Dict[str, Any], ...] = (
    {"step": 1, "code": "INPUT_READY", "label": "1. Upload & Configure", "tab_key": "translate"},
    {"step": 2, "code": "TRANSLATING", "label": "2. Translate & Extract", "tab_key": "translate"},
    {"step": 3, "code": "NEEDS_REVIEW", "label": "3. Review & Sign-Off", "tab_key": "word"},
    {"step": 4, "code": "OUTCOME_READY", "label": "4. Final Outcome Hub", "tab_key": "books"},
    {"step": 5, "code": "CLOSED", "label": "5. Closed & Archived", "tab_key": "books"},
)


def compute_5step_journey_state(
    job_record: Optional[Dict[str, Any]] = None,
    *,
    nyayaflow_enabled: bool = False,
) -> Dict[str, Any]:
    """
    Computes the persistent 5-Step Guided Outcome Journey directly from a
    `DurableJobStore` job record (100% reload & logout proof).
    Returns step states, active step number (1-5), `action_required` flag,
    and the single clearest "What To Do Next" banner directive.
    """
    if not job_record:
        steps = [
            {**s, "state": "current" if s["step"] == 1 else "pending", "badge": "🔵" if s["step"] == 1 else "⚪"}
            for s in JOURNEY_5_STEPS
        ]
        return {
            "active_step": 1,
            "status": "INPUT_READY",
            "action_required": False,
            "steps": steps,
            "next_banner": {
                "level": "info",
                "title": "Step 1: Upload & Configure",
                "message": "Upload a PDF, DOCX, or image book, pick your target Indian language(s), and start conversion.",
                "cta_label": "Start Translation",
                "cta_action": "upload",
            },
            "nyayaflow_enabled": nyayaflow_enabled,
        }

    st = str(job_record.get("status") or "QUEUED").upper()
    fname = str(job_record.get("original_filename") or "document")
    fc = job_record.get("failure_checkpoint") or {}
    action_req = st in ("ACTION_REQUIRED", "FAILED", "INTERRUPTED")

    if st in ("INPUT_READY", "QUEUED"):
        active = 1
        banner = {
            "level": "info",
            "title": f"Queued: {fname}",
            "message": "Your job is queued on the server and will begin translating momentarily.",
            "cta_label": "View Live Progress",
            "cta_action": "view_progress",
        }
    elif action_req:
        active = 2
        fp = int(fc.get("failed_page") or (int(job_record.get("completed_units") or 0) + 1))
        tp = int(fc.get("total_pages") or job_record.get("total_units") or fp)
        banner = {
            "level": "error",
            "title": f"Action Required — Stopped at Page {fp} of {tp}",
            "message": str(fc.get("plain_reason") or job_record.get("error_details") or "Processing paused at an error. Choose a recovery action below."),
            "cta_label": f"🔄 Retry From Page {fp}",
            "cta_action": "retry_from_point",
        }
    elif st in ("RUNNING", "PAUSING", "PAUSED", "RESUMING", "STOPPING", "STOPPED"):
        active = 2
        pct = float(job_record.get("progress_percent") or 0.0)
        banner = {
            "level": "warning" if st in ("PAUSED", "STOPPED") else "info",
            "title": f"{'Paused' if st == 'PAUSED' else ('Stopped' if st == 'STOPPED' else 'Translating')}: {fname} ({pct:.0f}%)",
            "message": str(job_record.get("current_stage_label") or "Logout-safe background processing in progress."),
            "cta_label": "▶️ Resume Job" if st == "PAUSED" else "View Progress",
            "cta_action": "resume" if st == "PAUSED" else "view_progress",
        }
    elif st in ("COMPLETED", "NEEDS_REVIEW"):
        active = 3
        banner = {
            "level": "success",
            "title": f"Translation Complete — Ready for Step 3 Review ({fname})",
            "message": "Inspect flagged blocks & translated pictures, optionally run AI Polish (or skip it), then approve to generate your Final Outcome.",
            "cta_label": "✅ Approve & Close Review → Generate Final Outcome",
            "cta_action": "approve_review",
        }
    elif st == "OUTCOME_READY":
        active = 4
        banner = {
            "level": "success",
            "title": f"Final Outcome Ready ({fname})",
            "message": "Preview your layout-identical pages, download Final PDF / DOCX / Quality Report, or mark this job closed.",
            "cta_label": "🏁 Mark Job Complete & Close",
            "cta_action": "close_job",
        }
    else:  # CLOSED
        active = 5
        banner = {
            "level": "success",
            "title": f"Job Closed & Archived ({fname})",
            "message": "All final files remain available for download anytime. You can reopen for edits or start a new translation.",
            "cta_label": "➕ Start New Translation",
            "cta_action": "new_translation",
        }

    steps_out: List[Dict[str, Any]] = []
    for s in JOURNEY_5_STEPS:
        num = s["step"]
        if num < active or (st == "CLOSED" and num <= 5):
            state, badge = "done", "✅"
        elif num == active:
            if action_req:
                state, badge = "error", "⚠️"
            else:
                state, badge = "current", "🔵"
        else:
            state, badge = "pending", "⚪"
        steps_out.append({**s, "state": state, "badge": badge})

    return {
        "active_step": active,
        "status": st,
        "action_required": action_req,
        "steps": steps_out,
        "next_banner": banner,
        "nyayaflow_enabled": nyayaflow_enabled,
    }


_URL_NAV_KEYS = ("tab", "q", "status", "book")


def read_url_nav_filters(
    query_params: Any,
    valid_tab_keys: Sequence[str],
) -> Dict[str, str]:
    """
    Safely reads URL-persisted navigation and filter parameters (`tab`, `q`, `status`, `book`)
    without touching authentication (`sid`) or OAuth (`code`, `state`) parameters.
    """
    out: Dict[str, str] = {"tab": "", "q": "", "status": "", "book": ""}
    if query_params is None:
        return out
    valid_set = set(valid_tab_keys or ())
    for key in _URL_NAV_KEYS:
        try:
            raw = query_params.get(key)
        except Exception:
            raw = None
        if isinstance(raw, list):
            raw = raw[0] if raw else ""
        val = str(raw or "").strip()
        if key == "tab" and val and valid_set and val not in valid_set:
            val = ""
        out[key] = val
    return out


def write_url_nav_filters(
    query_params: Any,
    *,
    tab: Optional[str] = None,
    q: Optional[str] = None,
    status: Optional[str] = None,
    book: Optional[str] = None,
) -> None:
    """
    Persists active tab and filter state (`tab`, `q`, `status`, `book`) into
    `st.query_params` while strictly preserving `sid` and OAuth query parameters.
    Empty values remove only their own filter key.
    """
    if query_params is None:
        return
    updates = {"tab": tab, "q": q, "status": status, "book": book}
    for key, val in updates.items():
        if val is None:
            continue
        clean = str(val).strip()
        try:
            if clean and not (key == "status" and clean.lower() == "all"):
                if str(query_params.get(key) or "") != clean:
                    query_params[key] = clean
            else:
                if key in query_params:
                    del query_params[key]
        except Exception:
            pass
