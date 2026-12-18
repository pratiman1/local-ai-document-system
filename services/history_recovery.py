"""
services/history_recovery.py
----------------------------
Failure Diagnostics, Source Book Metadata Enrichment, Checkpoint Tracking,
and Remediation Plan Engine for KLINGUA AI `🕘 My History`.

Joins `auth_db` job records with:
  - `BookLineageStore` (Source Book title, author, ISBN, doc type, pages, words, images, source file path)
  - `DurableJobStore` & `BackgroundJobRunner` (exact failed stage, preserved page count, resume page cursor)
  - `list_available_translation_models` (auto-detects the best genuinely ready model on disk)

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from services.translation_models import list_available_translation_models


def diagnose_job_failure_and_remediation(
    job: Dict[str, Any],
    *,
    durable_row: Optional[Dict[str, Any]] = None,
    source_book: Optional[Dict[str, Any]] = None,
    preserved_pages_count: int = 0,
    models_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Classifies a failed / interrupted / stopped job and returns a structured,
    human-readable root cause, numbered remediation plan, and recommended 1-click CTA.
    """
    status = str(job.get("status") or "").strip().lower()
    err = str(
        job.get("error_message")
        or (durable_row or {}).get("error_details")
        or ""
    ).strip()
    low_err = err.lower()
    src_lang = str(job.get("source_lang") or "eng").strip().lower()
    tgt_lang = str(job.get("target_lang") or "hin").strip().lower()
    total_pgs = max(
        int(job.get("page_count") or 0),
        int((durable_row or {}).get("total_units") or 0),
        int((source_book or {}).get("page_count") or 0),
    )
    done_pgs = max(
        int(preserved_pages_count or 0),
        int((durable_row or {}).get("completed_units") or 0),
    )
    resume_pg = min(total_pgs, done_pgs + 1) if total_pgs > 0 else (done_pgs + 1)
    failed_stage = str((durable_row or {}).get("current_stage_label") or "").strip()

    # Probe ready offline translation models on disk for auto-remediation
    m_root = models_root if models_root is not None else (Path(__file__).resolve().parents[1] / "models")
    ready_models: List[Dict[str, Any]] = []
    if src_lang != tgt_lang:
        try:
            ready_models = [
                m
                for m in list_available_translation_models(
                    src_lang,
                    tgt_lang,
                    allow_online_ai=False,
                    probe_ollama=False,
                    models_root=m_root,
                )
                if m.get("ready")
            ]
        except Exception:
            ready_models = []
    best_ready = ready_models[0] if ready_models else None

    if status in ("completed", "running", "queued"):
        return {
            "needs_recovery": False,
            "category": "healthy",
            "headline": "",
            "why_it_failed": "",
            "failed_stage": failed_stage,
            "preserved_pages_count": done_pgs,
            "resume_from_page": resume_pg,
            "remediation_steps": [],
            "recommended_model_id": best_ready["model_id"] if best_ready else "",
            "recommended_model_label": best_ready["label"] if best_ready else "",
            "primary_cta_label": "",
            "primary_cta_action": "none",
            "needs_admin_vault": False,
        }

    # 1. Missing / Uninstalled Translation Model
    if any(k in low_err for k in ("offline translation model is not installed", "not installed", "not downloaded", "no weights", "model not found")):
        if best_ready:
            steps = [
                f"Switch the translation model to **{best_ready['label']}** (already verified on disk).",
                f"Reload your source book (`{job.get('original_filename', 'book')}`) from Book Library and launch from the Preflight Pop-Up.",
                "KLINGUA AI will automatically apply 100% Indic Grammar, Alignment & Human Polish after translation.",
            ]
            cta_lbl = f"🔄 Switch to {best_ready['label']} & Retrieve →"
            cta_act = "retrieve_with_model"
        else:
            steps = [
                "Open **🛡️ Admin Governance → Translation Models Checklist** and download `indictrans2` or `sarvam_translate`.",
                "Return here and click **Retrieve & Resume** to restart the conversion cleanly.",
            ]
            cta_lbl = "📦 Open Admin Model Checklist →"
            cta_act = "open_admin"
        return {
            "needs_recovery": True,
            "category": "model_missing",
            "headline": "Translation Model Weights Missing on Disk",
            "why_it_failed": err or "The selected offline translation model did not have complete weights installed for this language pair.",
            "failed_stage": failed_stage or "Stage 2: Convert Language",
            "preserved_pages_count": done_pgs,
            "resume_from_page": resume_pg,
            "remediation_steps": steps,
            "recommended_model_id": best_ready["model_id"] if best_ready else "",
            "recommended_model_label": best_ready["label"] if best_ready else "",
            "primary_cta_label": cta_lbl,
            "primary_cta_action": cta_act,
            "needs_admin_vault": best_ready is None,
        }

    # 2. Cloud AI Key / Budget / 401 / 403 / 404 / Ollama error
    if any(k in low_err for k in ("budget", "401", "403", "do inference", "api key", "ollama", "unauthorized", "rate limit")):
        return {
            "needs_recovery": True,
            "category": "ai_budget_or_auth",
            "headline": "AI Provider Key, Model, or Monthly Budget Limit",
            "why_it_failed": err or "The configured cloud/local AI provider rejected the request or reached its RBAC monthly budget.",
            "failed_stage": failed_stage or "Stage 3: AI Enhancement / Polish",
            "preserved_pages_count": done_pgs,
            "resume_from_page": resume_pg,
            "remediation_steps": [
                "Verify your DigitalOcean Model Access Key, active model slug, or monthly RBAC budget in **🛡️ Admin Governance → Cloud & AI Access Keys**.",
                "Or click **Retrieve & Retry Offline** below to run 100% locally with zero cloud API cost.",
            ],
            "recommended_model_id": best_ready["model_id"] if best_ready else "",
            "recommended_model_label": best_ready["label"] if best_ready else "",
            "primary_cta_label": "🔄 Retrieve & Retry Offline →",
            "primary_cta_action": "retrieve_with_model",
            "needs_admin_vault": True,
        }

    # 3. Server Restart / Interrupted / OOM / Timeout
    if status == "interrupted" or any(k in low_err for k in ("interrupted", "restarted", "timeout", "timed out", "memory", "oom", "killed")):
        steps = [
            f"All **{done_pgs} completed page(s)** are safely preserved on disk (zero lost work)." if done_pgs > 0 else "Your original source book is safely preserved in Book Library.",
            f"Click **Resume from Page {resume_pg}** below — KLINGUA AI will reload the source book in VPS-safe sequential mode.",
            "For 60+ page books, select `Fast Draft` or `2 workers` in the Preflight Pop-Up for smooth completion.",
        ]
        return {
            "needs_recovery": True,
            "category": "memory_or_timeout",
            "headline": "Server Restart, Timeout, or Memory Pressure Mid-Job",
            "why_it_failed": err or "The server restarted or hit a timeout/memory limit before the final page completed.",
            "failed_stage": failed_stage or f"Interrupted around Page {resume_pg}",
            "preserved_pages_count": done_pgs,
            "resume_from_page": resume_pg,
            "remediation_steps": steps,
            "recommended_model_id": best_ready["model_id"] if best_ready else "",
            "recommended_model_label": best_ready["label"] if best_ready else "",
            "primary_cta_label": f"▶️ Retrieve & Resume from Page {resume_pg} →",
            "primary_cta_action": "retrieve_resume",
            "needs_admin_vault": False,
        }

    # 4. OCR / Scanned Page / Input Read Error
    if any(k in low_err for k in ("tesseract", "ocr", "corrupt", "empty", "cannot open", "file not found")):
        return {
            "needs_recovery": True,
            "category": "ocr_or_input",
            "headline": "Scanned Page OCR or Source Document Read Issue",
            "why_it_failed": err or "The source document could not be parsed or required OCR dependencies were missing.",
            "failed_stage": failed_stage or "Stage 1: Parse / OCR",
            "preserved_pages_count": done_pgs,
            "resume_from_page": 1,
            "remediation_steps": [
                "Verify `tesseract-ocr` is healthy in **🛡️ Admin Governance → Self-Healing** (for scanned PDFs/images).",
                "Reload the source book via **Retrieve & Retry** below to run 2D FFT spectral cleanup + Hybrid OCR.",
            ],
            "recommended_model_id": best_ready["model_id"] if best_ready else "",
            "recommended_model_label": best_ready["label"] if best_ready else "",
            "primary_cta_label": "🔄 Reload Source Book & Retry →",
            "primary_cta_action": "retrieve_resume",
            "needs_admin_vault": True,
        }

    # 5. Stopped / Cancelled Early by User
    if status in ("cancelled", "stopped"):
        return {
            "needs_recovery": True,
            "category": "cancelled_partial",
            "headline": "Stopped Early by User (Partial Work Preserved)",
            "why_it_failed": err or f"Conversion was stopped early after completing {done_pgs} page(s).",
            "failed_stage": failed_stage or f"Stopped at Page {done_pgs}",
            "preserved_pages_count": done_pgs,
            "resume_from_page": resume_pg,
            "remediation_steps": [
                f"Open your **{done_pgs} preserved page(s)** in **📝 Page Editing Studio** to proofread and publish them right now." if done_pgs > 0 else "Reload the source book whenever you are ready to restart.",
                f"Or click **Retrieve & Resume from Page {resume_pg}** to finish the remaining pages.",
            ],
            "recommended_model_id": best_ready["model_id"] if best_ready else "",
            "recommended_model_label": best_ready["label"] if best_ready else "",
            "primary_cta_label": f"▶️ Retrieve & Resume from Page {resume_pg} →",
            "primary_cta_action": "retrieve_resume",
            "needs_admin_vault": False,
        }

    # Generic fallback failure
    return {
        "needs_recovery": True,
        "category": "general_failure",
        "headline": "Conversion Interrupted by Runtime Error",
        "why_it_failed": err or "An unexpected error occurred during processing.",
        "failed_stage": failed_stage or f"Failed near Page {resume_pg}",
        "preserved_pages_count": done_pgs,
        "resume_from_page": resume_pg,
        "remediation_steps": [
            "Review the error summary above and click **Retrieve & Retry** to reload the source book with the auto-configured ready model.",
            f"If {done_pgs} page(s) already completed, you can open them directly in **📝 Page Editing Studio**." if done_pgs > 0 else "Check **🛡️ Admin Governance → System Logs** if the error persists.",
        ],
        "recommended_model_id": best_ready["model_id"] if best_ready else "",
        "recommended_model_label": best_ready["label"] if best_ready else "",
        "primary_cta_label": f"🔄 Retrieve & Retry from Page {resume_pg} →",
        "primary_cta_action": "retrieve_resume",
        "needs_admin_vault": False,
    }


def _strip_lang_suffix(job_id: str) -> str:
    from config.languages import SUPPORTED_LANGUAGES

    raw = str(job_id or "").strip()
    if "_" in raw:
        base, tail = raw.rsplit("_", 1)
        if base and tail.lower() in SUPPORTED_LANGUAGES:
            return base
    return raw


def _is_superseded_durable_row(dur: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(dur, dict):
        return False
    st = str(dur.get("status") or "").strip().upper()
    lbl = str(dur.get("current_stage_label") or dur.get("error_details") or "").strip().lower()
    return st == "STOPPED" and lbl.startswith("re-launched as live job")


def enrich_history_jobs(
    jobs: Sequence[Dict[str, Any]],
    *,
    source_books: Optional[Sequence[Dict[str, Any]]] = None,
    durable_jobs: Optional[Sequence[Dict[str, Any]]] = None,
    bg_jobs: Optional[Sequence[Dict[str, Any]]] = None,
    models_root: Optional[Path] = None,
    nyayaflow_enabled: bool = False,
) -> List[Dict[str, Any]]:
    """
    Enriches `auth_db` job history entries with Source Book metadata, Durable Job
    checkpoints (5-Step Outcome Journey states), preserved partial-page counts,
    structured Remediation Plans, and deterministic `available_actions`.
    """
    from services.library_history_orchestrator import compute_history_row_capabilities

    src_by_name: Dict[str, Dict[str, Any]] = {}
    for sb in (source_books or []):
        fn = str(sb.get("original_filename") or "").strip().lower()
        if fn and fn not in src_by_name:
            src_by_name[fn] = sb
        ttl = str(sb.get("title") or "").strip().lower()
        if ttl and ttl not in src_by_name:
            src_by_name[ttl] = sb

    dur_by_id = {str(d.get("id") or ""): d for d in (durable_jobs or []) if d.get("id")}
    bg_by_id = {str(b.get("job_id") or ""): b for b in (bg_jobs or []) if b.get("job_id")}

    # Track parent IDs already represented by per-language child rows (`job_<id>_hin`, `job_<id>_tel`)
    # so the parent `DurableJobStore` / `BackgroundJobRunner` entry is linked to its children rather
    # than appended as an extra duplicate card.
    merged_raw: List[Dict[str, Any]] = [dict(j) for j in (jobs or [])]
    seen_ids = {str(j.get("id") or "") for j in merged_raw}
    child_parent_ids = {
        _strip_lang_suffix(jid)
        for jid in seen_ids
        if jid and _strip_lang_suffix(jid) != jid
    }
    for dj in (durable_jobs or []):
        djid = str(dj.get("id") or "")
        if not djid or djid in seen_ids or djid in child_parent_ids:
            continue
        if _is_superseded_durable_row(dj):
            continue
        seen_ids.add(djid)
        ckpt_d = dj.get("checkpoint_data") if isinstance(dj.get("checkpoint_data"), dict) else {}
        d_langs = ckpt_d.get("target_langs") if isinstance(ckpt_d.get("target_langs"), list) else []
        d_tgt = str(dj.get("target_lang") or (d_langs[0] if d_langs else "hin") or "hin")
        merged_raw.append({
            "id": djid,
            "original_filename": dj.get("original_filename") or "document.pdf",
            "status": str(dj.get("status") or "queued").lower(),
            "source_lang": dj.get("source_lang") or "eng",
            "target_lang": d_tgt,
            "page_count": int(dj.get("total_units") or 0),
            "mode": dj.get("job_type") or "offline",
            "error_message": dj.get("error_details") or "",
            "created_at": dj.get("updated_at") or dj.get("created_at") or "",
        })
    for bj in (bg_jobs or []):
        bjid = str(bj.get("job_id") or "")
        if not bjid or bjid in seen_ids or bjid in child_parent_ids:
            continue
        if _is_superseded_durable_row(dur_by_id.get(bjid)):
            continue
        seen_ids.add(bjid)
        t_langs = bj.get("target_langs") or ["hin"]
        merged_raw.append({
            "id": bjid,
            "original_filename": bj.get("original_filename") or "document.pdf",
            "status": str(bj.get("status") or "running").lower(),
            "source_lang": bj.get("source_lang") or "eng",
            "target_lang": str(t_langs[0]) if isinstance(t_langs, (list, tuple)) and t_langs else "hin",
            "page_count": int(bj.get("total_pages") or bj.get("completed_pages_count") or 0),
            "mode": "background",
            "error_message": bj.get("error") or "",
            "created_at": bj.get("updated_at") or bj.get("started_at") or "",
        })
    merged_raw.sort(key=lambda r: str(r.get("created_at") or ""), reverse=True)

    enriched: List[Dict[str, Any]] = []
    for raw_job in merged_raw:
        jid = str(raw_job.get("id") or "")
        parent_jid = _strip_lang_suffix(jid)
        orig_fn = str(raw_job.get("original_filename") or "document.pdf")
        dur_exact = dur_by_id.get(jid)
        dur_parent = dur_exact if dur_exact is not None else dur_by_id.get(parent_jid)
        if _is_superseded_durable_row(dur_parent):
            continue
        raw_st_low = str(raw_job.get("status") or "").strip().lower()
        raw_lbl_low = str(raw_job.get("current_stage_label") or raw_job.get("error_message") or "").strip().lower()
        if raw_st_low == "stopped" and raw_lbl_low.startswith("re-launched as live job"):
            continue

        dur = dur_parent
        if dur is not None and dur_exact is None and raw_st_low == "completed":
            # Child language edition already finished while sibling language in parent durable job is still running
            p_st = str(dur.get("status") or "").strip().upper()
            if p_st not in ("OUTCOME_READY", "CLOSED"):
                dur = {**dur, "status": "COMPLETED"}

        bg = bg_by_id.get(jid) or bg_by_id.get(parent_jid)
        sb = src_by_name.get(orig_fn.strip().lower()) or src_by_name.get(Path(orig_fn).stem.strip().lower())

        preserved_cnt = max(
            int((bg or {}).get("completed_pages_count") or 0),
            len((bg or {}).get("completed_page_numbers") or []),
            int((dur or {}).get("completed_units") or 0),
        )
        src_path_str = str((sb or {}).get("stored_path") or (dur or {}).get("input_payload_path") or "")
        source_available = bool(src_path_str and Path(src_path_str).is_file())

        # Resolve output file path from durable job or linked translation
        out_path_str = str((dur or {}).get("final_output_path") or "")
        if not out_path_str and isinstance(sb, dict):
            tgt_l = str(raw_job.get("target_lang") or "").strip().lower()
            for tr in (sb.get("translations") or []):
                if not tgt_l or str(tr.get("target_lang") or "").strip().lower() == tgt_l:
                    cand = str(tr.get("stored_path") or "")
                    if cand and Path(cand).is_file():
                        out_path_str = cand
                        break
        book_slug = str((sb or {}).get("book_context") or Path(orig_fn).stem)

        diag = diagnose_job_failure_and_remediation(
            raw_job,
            durable_row=dur,
            source_book=sb,
            preserved_pages_count=preserved_cnt,
            models_root=models_root,
        )

        row_dict: Dict[str, Any] = {
            **dict(raw_job),
            "book_slug": book_slug,
            "source_book": sb,
            "source_file_path": src_path_str if source_available else "",
            "source_available": source_available,
            "output_file_path": out_path_str if (out_path_str and Path(out_path_str).is_file()) else "",
            "durable_row": dur,
            "bg_job": bg,
            "preserved_pages_count": diag["preserved_pages_count"],
            "diagnosis": diag,
        }
        caps = compute_history_row_capabilities(row_dict, nyayaflow_enabled=nyayaflow_enabled)
        row_dict["canonical_status"] = caps["canonical_status"]
        row_dict["available_actions"] = caps
        enriched.append(row_dict)

    return enriched
