"""
services/job_recovery_engine.py
-------------------------------
Guided Outcome Journey — Failure Classification & "Where to Pick Up" Recovery Engine.

Translates raw runtime errors into clear plain-language + technical diagnostics
and executes the 4 deterministic user-selected recovery actions:
  1. retry_from_point   — Resume from exact failed page/chunk (preserving prior pages)
  2. retry_with_fallback — Resume from failed point with backup provider / raw translation
  3. skip_and_continue  — Mark failed item NEEDS_HUMAN_FIX, continue remaining pages to Step 3
  4. close_partial      — Freeze succeeded pages & advance straight to Step 3 / Final Outcome

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from services.durable_job_store import DurableJobStore


def classify_failure_for_user(
    error_message: str,
    *,
    failed_page: int = 1,
    total_pages: int = 1,
    failed_stage: str = "Translation",
    succeeded_pages: Optional[Sequence[int]] = None,
    skipped_pages: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """
    Produces a structured, user-friendly failure checkpoint payload with:
      - Where it stopped (`failed_page`, `total_pages`, `failed_stage`)
      - What already succeeded (`succeeded_pages`, `succeeded_summary`)
      - Plain-language reason + actionable recommended fix + sanitized technical detail
    """
    raw = str(error_message or "Unexpected processing error").strip()
    low = raw.lower()
    ok_pages = sorted({int(p) for p in (succeeded_pages or []) if int(p) > 0})
    skip_pages = sorted({int(p) for p in (skipped_pages or []) if int(p) > 0})
    fp = max(1, int(failed_page or 1))
    tp = max(fp, int(total_pages or fp))

    if "gpu setup is incomplete" in low:
        plain_reason = "The GPU server settings are incomplete, so no GPU could be started."
        recommended_fix = "Ask your administrator to complete the GPU settings and restart the app, then retry."
        suggested_fallback = "human_only"
    elif any(k in low for k in ("402", "429", "quota", "insufficient", "balance", "rate limit", "billing")):
        plain_reason = "Cloud AI inference quota or balance limit was reached during this step."
        recommended_fix = "Top up / update the key in Admin Access Vault, or click 'Retry With Fallback Mode' to finish offline."
        suggested_fallback = "local_ollama_or_raw"
    elif any(k in low for k in ("ssh handshake", "ephemeral h100", "droplet")):
        # Checked before the timeout rule below: a GPU server that cannot be reached is not an AI polish problem.
        plain_reason = "The temporary GPU server (H100) could not be started or reached."
        recommended_fix = f"Click 'Retry From Failed Point (Page {fp})' to try again on a new GPU server. GPU time is paid."
        suggested_fallback = "human_only"
    elif any(k in low for k in ("ollama", "11434", "connection refused", "timed out", "timeout")):
        plain_reason = "The local Ollama AI Polisher timed out or is currently stopped."
        recommended_fix = "Click 'Retry With Fallback Mode' to skip AI polish and keep the exact IndicTrans2 translation."
        suggested_fallback = "skip_polish_raw"
    elif any(k in low for k in ("ocr", "tesseract", "unreadable", "scan", "deskew", "image", "inpaint")):
        plain_reason = f"Page {fp} scan or embedded picture could not be read cleanly."
        recommended_fix = f"Click 'Skip Failed Item & Continue' to finish the rest of the book, then fix Page {fp} manually in Step 3."
        suggested_fallback = "skip_image_text"
    elif any(k in low for k in ("memory", "oom", "killed", "cuda", "weights", "not downloaded")):
        plain_reason = "The selected translation model ran out of memory or its weights are missing on disk."
        recommended_fix = "Click 'Retry With Fallback Mode' to switch to IndicTrans2 CPU-safe mode, or close with partial pages."
        suggested_fallback = "indictrans2_cpu_safe"
    else:
        plain_reason = f"Processing paused unexpectedly at Page {fp} of {tp} during {failed_stage}."
        recommended_fix = f"Click 'Retry From Failed Point (Page {fp})' to pick up right where it stopped without redoing completed pages."
        suggested_fallback = "human_only"

    if ok_pages:
        if len(ok_pages) == 1:
            succeeded_summary = f"Page {ok_pages[0]} is safely saved on disk."
        elif ok_pages == list(range(ok_pages[0], ok_pages[-1] + 1)):
            succeeded_summary = f"Pages {ok_pages[0]}–{ok_pages[-1]} ({len(ok_pages)} pages) are safely saved on disk."
        else:
            succeeded_summary = f"{len(ok_pages)} completed page(s) are safely saved on disk."
    else:
        succeeded_summary = "No pages completed before this error; input file is safely preserved."

    return {
        "failed_page": fp,
        "total_pages": tp,
        "failed_stage": str(failed_stage or "Translation"),
        "succeeded_pages": ok_pages,
        "succeeded_count": len(ok_pages),
        "succeeded_summary": succeeded_summary,
        "skipped_pages": skip_pages,
        "plain_reason": plain_reason,
        "recommended_fix": recommended_fix,
        "suggested_fallback": suggested_fallback,
        "technical_detail": raw[:320],
    }


def build_recovery_options(job_record: Dict[str, Any]) -> Dict[str, Any]:
    """Builds structured diagnostics and the 4 recovery action buttons for an `ACTION_REQUIRED` job."""
    fc = job_record.get("failure_checkpoint") or {}
    if not fc:
        completed = int(job_record.get("completed_units") or 0)
        total = max(completed + 1, int(job_record.get("total_units") or (completed + 1)))
        fc = classify_failure_for_user(
            str(job_record.get("error_details") or "Processing interrupted"),
            failed_page=completed + 1,
            total_pages=total,
            failed_stage=str(job_record.get("current_stage_label") or "Translation"),
            succeeded_pages=list(range(1, completed + 1)),
        )
    fp = int(fc.get("failed_page") or 1)
    tp = int(fc.get("total_pages") or fp)
    ok_cnt = int(fc.get("succeeded_count") or len(fc.get("succeeded_pages") or []))
    return {
        "diagnostics": fc,
        "headline": f"Stopped at Page {fp} of {tp} • Step: {fc.get('failed_stage', 'Translation')}",
        "actions": [
            {
                "action_id": "retry_from_point",
                "label": f"🔄 Retry From Failed Point (Page {fp})",
                "description": f"Resumes cleanly from Page {fp} without redoing {ok_cnt} saved page(s).",
                "primary": True,
            },
            {
                "action_id": "retry_with_fallback",
                "label": "🛡️ Retry With Fallback Mode",
                "description": "Retries using offline/raw fallback so AI downtime or quota limits cannot block you.",
                "primary": False,
            },
            {
                "action_id": "skip_and_continue",
                "label": f"⏭️ Skip Page {fp} & Continue",
                "description": f"Marks Page {fp} as NEEDS_HUMAN_FIX, finishes the rest, and routes to Step 3.",
                "primary": False,
            },
            {
                "action_id": "close_partial",
                "label": f"📦 Close With Partial Outcome ({ok_cnt} pages)" if ok_cnt else "📦 Close With Partial Outcome",
                "description": "Finalize, preview, and export all completed pages immediately without losing work.",
                "primary": False,
            },
        ],
    }


def execute_recovery_action(
    store: DurableJobStore,
    job_id: str,
    *,
    user_id: str,
    tenant_id: str,
    action: str,
    fallback_mode: str = "human_only",
) -> Dict[str, Any]:
    """
    Atomically applies one of the 4 user recovery decisions to `DurableJobStore`:
      - `retry_from_point`: sets `resume_from_page = failed_page`, transitions to `RESUMING`
      - `retry_with_fallback`: sets `resume_from_page = failed_page` + `fallback_mode`, transitions to `RESUMING`
      - `skip_and_continue`: marks `failed_page` in `skipped_pages` (`NEEDS_HUMAN_FIX`), sets `resume_from_page = failed_page + 1`, transitions to `RESUMING` (or `NEEDS_REVIEW` if last page)
      - `close_partial`: freezes completed pages as `partial_outcome=True` and transitions to `NEEDS_REVIEW`
    """
    job = store.get_job(job_id=job_id, user_id=user_id, tenant_id=tenant_id)
    if job is None:
        return {"ok": False, "error": "Job not found or access denied."}

    fc = dict(job.get("failure_checkpoint") or {})
    ckpt = dict(job.get("checkpoint_data") or {})
    fp = int(fc.get("failed_page") or (int(job.get("completed_units") or 0) + 1))
    raw_total = int(fc.get("total_pages") or job.get("total_units") or 0)
    if raw_total <= 0:
        in_path = str(job.get("input_payload_path") or "").strip()
        if in_path and in_path.lower().endswith(".pdf"):
            try:
                from pathlib import Path as _P_rec
                if _P_rec(in_path).is_file():
                    import pymupdf
                    with pymupdf.open(in_path) as _pd_rec:
                        raw_total = len(_pd_rec)
            except Exception:
                raw_total = 0
    tp = max(fp, raw_total) if raw_total > 0 else 0
    page_span_txt = f"Page {fp} of {tp}" if tp > 0 else f"Page {fp}"
    skipped = list(dict.fromkeys([int(p) for p in (fc.get("skipped_pages") or ckpt.get("skipped_pages") or [])]))

    clean_action = (action or "").strip().lower()
    if clean_action == "retry_from_point":
        ckpt["resume_from_page"] = fp
        ckpt["recovery_action"] = "retry_from_point"
        updated = store.update_job_progress(
            job_id,
            status="RESUMING",
            current_stage_label=f"Resuming from {page_span_txt}",
            checkpoint_data=ckpt,
            error_details="",
            event_type="recovery",
            event_message=f"User chose Retry From Failed Point (Page {fp})",
            event_payload={"action": "retry_from_point", "resume_from_page": fp},
        )
        return {"ok": True, "action": clean_action, "resume_from_page": fp, "job": updated}

    if clean_action == "retry_with_fallback":
        ckpt["resume_from_page"] = fp
        ckpt["recovery_action"] = "retry_with_fallback"
        ckpt["fallback_mode"] = str(fallback_mode or fc.get("suggested_fallback") or "human_only")
        updated = store.update_job_progress(
            job_id,
            status="RESUMING",
            current_stage_label=f"Resuming from {page_span_txt} ({ckpt['fallback_mode']} fallback)",
            checkpoint_data=ckpt,
            error_details="",
            event_type="recovery",
            event_message=f"User chose Retry With Fallback ({ckpt['fallback_mode']}) from Page {fp}",
            event_payload={"action": "retry_with_fallback", "resume_from_page": fp, "fallback_mode": ckpt["fallback_mode"]},
        )
        return {"ok": True, "action": clean_action, "resume_from_page": fp, "fallback_mode": ckpt["fallback_mode"], "job": updated}

    if clean_action == "skip_and_continue":
        if fp not in skipped:
            skipped.append(fp)
        needs_fix = dict(ckpt.get("needs_human_fix_pages") or {})
        needs_fix[str(fp)] = fc.get("plain_reason") or "Skipped after error"
        ckpt["skipped_pages"] = skipped
        ckpt["needs_human_fix_pages"] = needs_fix
        ckpt["recovery_action"] = "skip_and_continue"
        next_page = fp + 1
        if tp > 0 and next_page > tp:
            updated = store.transition_to_needs_review(
                job_id,
                partial_outcome=False,
                checkpoint_data=ckpt,
                note=f"Skipped final Page {fp} (marked NEEDS_HUMAN_FIX) -> ready for Step 3 Review",
            )
            return {"ok": True, "action": clean_action, "skipped_page": fp, "next_step": 3, "job": updated}
        ckpt["resume_from_page"] = next_page
        next_span_txt = f"Page {next_page} of {tp}" if tp > 0 else f"Page {next_page}"
        updated = store.update_job_progress(
            job_id,
            status="RESUMING",
            current_stage_label=f"Skipped Page {fp} (NEEDS_HUMAN_FIX) • Resuming {next_span_txt}",
            checkpoint_data=ckpt,
            error_details="",
            event_type="recovery",
            event_message=f"User skipped Page {fp} (NEEDS_HUMAN_FIX) and resumed at Page {next_page}",
            event_payload={"action": "skip_and_continue", "skipped_page": fp, "resume_from_page": next_page},
        )
        return {"ok": True, "action": clean_action, "skipped_page": fp, "resume_from_page": next_page, "job": updated}

    if clean_action == "close_partial":
        ckpt["partial_outcome"] = True
        ckpt["recovery_action"] = "close_partial"
        updated = store.transition_to_needs_review(
            job_id,
            partial_outcome=True,
            checkpoint_data=ckpt,
            note=f"Closed early with partial outcome ({len(fc.get('succeeded_pages') or [])} completed pages)",
        )
        return {"ok": True, "action": clean_action, "partial_outcome": True, "next_step": 3, "job": updated}

    return {"ok": False, "error": f"Unknown recovery action: {action}"}
