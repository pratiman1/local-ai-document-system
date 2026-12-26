"""
services/studio_background_pipeline.py
--------------------------------------
Durable Background Worker Adapter for `📝 Page Editing Studio` AI Enhancement Actions.

Moves all 6 whole-book Studio AI buttons (`all4`, `translate`, `grammar`, `align`,
`humanize`, `suggestions`) off Streamlit's synchronous UI thread into
`BackgroundJobRunner` + `ThreadRegistry` + `DurableJobStore` so:
  - Switching to `🧵 Threads & System Monitor` (or any other tab / F5 refresh)
    NEVER aborts or loses progress.
  - Live worker threads, stage labels, and progress appear immediately in
    `🧵 Threads & System Monitor` and the Cross-Tab Job Dock.
  - Zero faded ghost cards during long 110-page runs.
  - Pause & Stop work cleanly mid-run.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import copy
import re
import time
from types import SimpleNamespace
from typing import Any, Callable, Dict, Optional

from services.book_quality_benchmark import run_book_deliverable_benchmark
from services.book_quality_state import holds_only_source_text, mark_not_translated, page_list
from services.budget_book_translator import draft_empty_pages, translate_empty_pages
from services.local_ai_formatter import (
    AiCallTally,
    auto_format_and_align_entire_book,
    correct_translation_entire_book,
    fix_grammar_entire_book,
    humanize_literary_entire_book,
    run_complete_book_ai_pipeline,
    suggest_word_improvements_entire_book,
    tally_ai_calls,
)
from services.pipeline_controller import JobCancelledByUser, JobExecutionController
from services.runtime_incident_store import record_runtime_incident
from services.studio_page_store import forget_loaded_state

_STUDIO_SMART_V1 = True

STUDIO_ACTION_LABELS: Dict[str, str] = {
    "all4": "🚀 Complete 4-Stage AI Enhancement + Deliverable Benchmark",
    "translate": "1. ✅ Correct Translation (Entire Book)",
    "grammar": "2. ✍️ 100% Grammar Check (Entire Book)",
    "align": "3. 📐 Input-Matched Alignment & Typography",
    "humanize": "4. 🏆 Human-Grade Literary Polish",
    "suggestions": "💡 Better Word Suggestions (Entire Book)",
    "draft_page": "🌐 Translate one page with the server's own model",
}


def _no_answer_message(failed: int, reason: str) -> str:
    """Why a run changed nothing, in words that say what to do about it."""
    budget = re.search(r"(?:Organization monthly AI budget cap|Monthly AI budget limit) [^\]]*? reached[^.\]]*\.\d\d\)", reason or "")
    if budget:
        return (
            f"Your text was not changed. {budget.group(0)}. An admin can raise it in "
            "AI Cost Analytics & RBAC Per-User Monthly Budgets; then run this step again."
        )
    return (
        f"The AI answered none of {failed} requests, so your text was not changed. "
        f"Reason: {reason or 'unknown'}"
    )


def launch_studio_ai_background_job(
    *,
    bg_runner: Any,
    thread_registry: Any,
    tenant_id: str,
    user_id: str,
    active_bundle: Dict[str, Any],
    action: str,
    model_name: str = "",
    book_title: str = "",
    target_lang: str = "hin",
    page_number: Optional[int] = None,
    transport_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
) -> str:
    """
    Launches one of the Page Editing Studio AI actions (`draft_page` needs `page_number`) in a durable
    background daemon thread registered in `BackgroundJobRunner` + `ThreadRegistry`.
    Returns `job_id` immediately (<50ms).
    """
    clean_action = (action or "all4").strip().lower()
    if clean_action not in STUDIO_ACTION_LABELS:
        raise ValueError(f"Unsupported Studio AI action: {action}")

    work_bundle = copy.deepcopy(active_bundle)
    forget_loaded_state(work_bundle)
    pages = work_bundle.get("pages") if isinstance(work_bundle.get("pages"), list) else []
    total_pages = len(pages)
    title = str(
        book_title
        or work_bundle.get("original_filename")
        or work_bundle.get("book_context")
        or "Current Book"
    )
    tlang = str(target_lang or work_bundle.get("target_lang") or "hin").strip().lower()
    src_lang = str(work_bundle.get("source_lang") or "eng").strip().lower()

    def _studio_runner(
        *,
        tally: AiCallTally,
        event_cb: Optional[Callable[[Any], None]] = None,
        controller: Optional[JobExecutionController] = None,
        **_: Any,
    ) -> Dict[str, Any]:
        t0 = time.monotonic()

        def _check_ctrl() -> None:
            if controller is not None:
                if not controller.wait_if_paused_or_cancelled():
                    raise JobCancelledByUser("Studio AI enhancement stopped by user.")

        def _emit(frac: float, msg: str, stage_num: int = 1, stage_tot: int = 4, completed: int = 0) -> None:
            _check_ctrl()
            if callable(event_cb):
                event_cb(
                    SimpleNamespace(
                        kind="progress",
                        fraction=max(0.0, min(0.99, float(frac))),
                        message=str(msg),
                        stage_num=int(stage_num),
                        stage_total=int(stage_tot),
                        completed=int(completed),
                        total=max(1, total_pages),
                    )
                )

        detail = ""
        suggestions_out = []

        smart_skip_clean = bool(transport_fn is None)

        added, drafted = [], []
        ai_is_down = False
        if clean_action in ("all4", "translate"):
            _emit(0.01, "Translating pages that have no translation yet...", 1, 1, 0)
            added = translate_empty_pages(
                pages, source_lang=src_lang, target_lang=tlang, check_cancelled=_check_ctrl, transport_fn=transport_fn
            )
            try:
                drafted = draft_empty_pages(
                    pages,
                    source_lang=src_lang,
                    target_lang=tlang,
                    job_id=f"studio-{clean_action}",
                    tenant_id=tenant_id,
                    cancelled=controller.is_cancelled_fn if controller is not None else None,
                )
            except Exception as exc:
                # The polish of the other pages must not depend on the server's own model.
                record_runtime_incident(
                    "services.studio_background_pipeline", "draft_empty_pages", exc, context=clean_action, severity="warning"
                )
            _check_ctrl()
            ai_is_down = bool(drafted and tally.failed and not tally.answered)

        if clean_action == "draft_page":
            _emit(0.05, f"Translating page {page_number} on this server. A full page can take several minutes...", 1, 1, 0)
            drafted = draft_empty_pages(
                pages,
                source_lang=src_lang,
                target_lang=tlang,
                job_id=f"studio-page-{page_number}",
                tenant_id=tenant_id,
                cancelled=controller.is_cancelled_fn if controller is not None else None,
                only_page=page_number,
            )
            _check_ctrl()
            if not drafted:
                raise RuntimeError(
                    f"The server's translation model gave no translation for page {page_number}. The page was not changed."
                )
        elif ai_is_down:
            detail = "The other pages were not changed, because the AI did not answer."
        elif clean_action == "all4":
            from services.studio_pipeline_orchestrator import run_strict_studio_rework_orchestrator

            _emit(0.02, f"Starting 7-Gate Smart Rework Orchestrator ({total_pages} pages — targeting <92/100 pages)...", 1, 7, 0)
            orch = run_strict_studio_rework_orchestrator(
                work_bundle,
                model_name=model_name,
                unified_single_pass=True,
                use_ai_critic=False,
                skip_clean_pages=smart_skip_clean,
                progress_cb=lambda f, m: _emit(
                    float(f),
                    m,
                    max(1, min(7, int(float(f) * 7) + 1)),
                    7,
                    int(float(f) * total_pages),
                ),
                transport_fn=transport_fn,
            )
            _check_ctrl()
            b_r = int(orch.get("before_readability") or 0)
            a_r = int(orch.get("after_readability") or 0)
            bb_cnt = len(orch.get("book_bible_terms") or [])
            pass_gates = sum(1 for g in (orch.get("checklist") or []) if g.get("status") == "PASS")
            tot_gates = len(orch.get("checklist") or [])
            detail = (
                f"7-Gate Orchestrator ({pass_gates}/{tot_gates} PASS · Book Bible: {bb_cnt} terms) · "
                f"Improved: {orch.get('improved_pages', 0)} pg · Auto-Healed: {orch.get('healed_pages', 0)} pg · "
                f"Readability: {b_r} → {a_r}/100 · "
                f"Score: {orch['overall_score']}/100 ({orch['overall_grade']})"
            )
        elif clean_action == "translate":
            _emit(0.02, f"Checking translation accuracy across {total_pages} page(s)...", 1, 1, 0)
            tres = correct_translation_entire_book(
                work_bundle,
                model_name=model_name,
                skip_clean_pages=smart_skip_clean,
                progress_cb=lambda c, t, m: _emit(c / max(1, t), m, 1, 1, c),
                transport_fn=transport_fn,
            )
            detail = f"Verified all {tres['total_pages']} page(s) against source · Refined {tres['improved_pages']} page(s) (AI: {tres['llm_pages']} pg)."
        elif clean_action == "grammar":
            _emit(0.02, f"Fixing grammar across {total_pages} page(s)...", 1, 1, 0)
            gres = fix_grammar_entire_book(
                work_bundle,
                model_name=model_name,
                skip_clean_pages=smart_skip_clean,
                progress_cb=lambda c, t, m: _emit(c / max(1, t), m, 1, 1, c),
                transport_fn=transport_fn,
            )
            work_bundle["step_grammar_checked"] = True
            detail = (
                f"Updated {gres['changed_pages']} of {gres['total_pages']} page(s) · "
                f"AI: {gres['llm_pages']} pg, Clean/Rules: {gres['fallback_pages']} pg."
            )
        elif clean_action == "align":
            _emit(0.02, f"Aligning & formatting {total_pages} page(s)...", 1, 1, 0)
            fres = auto_format_and_align_entire_book(
                work_bundle,
                model_name=model_name,
                use_llm=False,
                progress_cb=lambda c, t, m: _emit(c / max(1, t), m, 1, 1, c),
                transport_fn=transport_fn,
            )
            work_bundle["step_aligned_to_input"] = True
            for pg in work_bundle.get("pages", []):
                pg["approved"] = True
            detail = f"Aligned ({fres['alignment_applied']}), formatted & approved all {fres['total_pages']} page(s)."
        elif clean_action == "humanize":
            _emit(0.02, f"Human-grade literary polish across {total_pages} page(s)...", 1, 1, 0)
            hres = humanize_literary_entire_book(
                work_bundle,
                model_name=model_name,
                skip_clean_pages=smart_skip_clean,
                progress_cb=lambda c, t, m: _emit(c / max(1, t), m, 1, 1, c),
                transport_fn=transport_fn,
            )
            detail = (
                f"Polished {hres['polished_pages']} of {hres['total_pages']} page(s) "
                f"into natural human prose (AI: {hres['llm_pages']} pg)."
            )
        elif clean_action == "suggestions":
            _emit(0.02, f"Scanning word choices across {total_pages} page(s)...", 1, 1, 0)
            sres = suggest_word_improvements_entire_book(
                work_bundle,
                model_name=model_name,
                progress_cb=lambda c, t, m: _emit(c / max(1, t), m, 1, 1, c),
                transport_fn=transport_fn,
            )
            suggestions_out = list(sres.get("suggestions") or [])
            detail = f"Scanned {sres['total_pages']} page(s) · Found {len(suggestions_out)} word/phrasing suggestion(s)."

        if clean_action in ("all4", "translate"):
            for page in pages:
                if not page.get("review_approved") and holds_only_source_text(page, src_lang, tlang):
                    mark_not_translated(page)

        if added:
            detail = f"Translated for the first time: {page_list(added)}. {detail}"

        notice = ""
        if drafted:
            notice = (
                f"Drafts of the server's own translation model were added on {page_list(drafted)}. "
                "An editor must correct them."
            )
            if tally.failed and not tally.answered:
                notice += f" The AI answered no request. Reason: {tally.last_reason or 'unknown'}"
            detail = f"{notice} {detail}"

        work_bundle["studio_ai_job_result"] = {
            "notice": notice,
            "action": STUDIO_ACTION_LABELS[clean_action],
            "action_code": clean_action,
            "only_page": page_number if clean_action == "draft_page" else None,
            "book": title,
            "pages": total_pages,
            "detail": detail,
            "elapsed": round(time.monotonic() - t0, 2),
            "suggestions": suggestions_out,
        }
        return work_bundle

    def _studio_runner_with_ai(**kwargs: Any) -> Dict[str, Any]:
        """A run in which no AI call was answered fails, so that nobody takes the book for edited."""
        with tally_ai_calls() as tally:
            result = _studio_runner(tally=tally, **kwargs)
        # Drafts for empty pages are worth keeping. The notice of the job says that the AI did not answer.
        if tally.failed and not tally.answered and not result["studio_ai_job_result"]["notice"]:
            error = RuntimeError(_no_answer_message(tally.failed, tally.last_reason))
            record_runtime_incident(
                "services.studio_background_pipeline", clean_action, error, context="no AI answer", severity="error"
            )
            raise error
        return result

    return bg_runner.start_job(
        tenant_id=tenant_id,
        user_id=user_id,
        original_filename=title,
        source_lang=src_lang,
        target_langs=[tlang],
        runner_fn=_studio_runner_with_ai,
        runner_kwargs={},
        thread_registry=thread_registry,
        module="studio_proofread",
        job_type=f"studio_{clean_action}",
        total_units=max(1, total_pages),
        book_context=str(work_bundle.get("book_context") or title),
        enable_core_indic_refinement=False,
        queue_if_busy=True,
    )


def find_active_or_completed_studio_job(
    bg_runner: Any,
    *,
    tenant_id: str,
    user_id: str,
    tracked_job_id: str = "",
    book_title: str = "",
) -> Optional[Dict[str, Any]]:
    """
    Finds the active or recently completed Studio AI background job so returning from
    `🧵 Threads & System Monitor` or refreshing `F5` seamlessly re-attaches progress.
    """
    if bg_runner is None:
        return None
    if tracked_job_id:
        snap = bg_runner.get_job(tenant_id, tracked_job_id, user_id=user_id)
        if snap is not None:
            return snap
    jobs = bg_runner.list_jobs(tenant_id, active_only=False, include_page_bodies=False, user_id=user_id)
    title_low = (book_title or "").strip().lower()
    for j in jobs:
        if str(j.get("module") or "") != "studio_proofread" and not str(j.get("job_type") or "").startswith("studio_"):
            continue
        if title_low and str(j.get("original_filename") or "").strip().lower() != title_low:
            continue
        if str(j.get("status") or "").lower() in ("running", "queued", "pausing", "paused", "resuming"):
            return bg_runner.get_job(tenant_id, str(j["job_id"]), user_id=user_id)
    return None


def apply_completed_studio_job_to_bundle(
    active_bundle: Dict[str, Any],
    job_snapshot: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """
    Merges a completed Studio AI background job's refined pages, step flags, and
    benchmark back into `active_bundle` and returns the `studio_book_ai_result` summary.
    """
    res_b = job_snapshot.get("result_bundle")
    if not isinstance(res_b, dict):
        return None
    only_page = (res_b.get("studio_ai_job_result") or {}).get("only_page")
    if only_page is not None:
        # The rest of the book may have been edited while the page was translated.
        new = {int(p["page_number"]): p for p in res_b["pages"]}[only_page]
        active_bundle["pages"] = [new if int(p["page_number"]) == only_page else p for p in active_bundle["pages"]]
        return res_b["studio_ai_job_result"]
    if isinstance(res_b.get("pages"), list) and res_b["pages"]:
        active_bundle["pages"] = res_b["pages"]
        forget_loaded_state(active_bundle)
    for flag in (
        "step_translation_checked",
        "step_grammar_checked",
        "step_aligned_to_input",
        "step_human_polished",
        "deliverable_benchmark",
        "book_benchmark_report",
        "first_time_right_scorecard",
        "studio_rework_checklist",
        "dominant_alignment",
        "book_bible_terms",
    ):
        if flag in res_b:
            active_bundle[flag] = res_b[flag]
    return res_b.get("studio_ai_job_result")
