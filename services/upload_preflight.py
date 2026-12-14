"""
services/upload_preflight.py
----------------------------
Upload Preflight & Auto-Configuration Engine for KLINGUA AI.

Whenever a user uploads a document (or picks a Source Book from the Book Library),
this module computes a complete, deterministic Preflight Plan:
  1. Tailored step-by-step pipeline blueprint for this exact file (digital vs scanned,
     OCR & diagram extraction, translation, exact-format rebuild, AI polish, benchmark, Library save).
  2. Auto-configured Primary Translation Model + Automatic Fallback Model + AI Literary Polish Engine
     based on what weights/providers are actually downloaded & healthy on the server.
  3. Live Subsystem Status & RAM-Safe Start/Stop Advisor:
     - Translation model weights on disk & `ModelMemoryManager` RAM slot
     - OCR & Diagram engine (Tesseract / PyMuPDF)
     - DigitalOcean Serverless Inference (live status + pre-run cost estimate + user monthly RBAC budget)
     - Local Ollama service (Running / Stopped — advises Start if needed, or Keep Stopped to save RAM)
     - Tier 2 IndicTrans2 Loopback Bridge (:8099 — advises Keep Stopped on 4 GB VPS unless Yanfu needed)
     - Background Job Queue (`JobCoordinator` slot availability)
  4. 1-Click `auto_configure_preflight_environment(...)` to unload stale RAM models, pick the best
     ready primary+fallback models, and (for Admins) start required local services.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from services.ai_usage_ledger import estimate_ai_call_cost, format_usd, get_ai_usage_ledger
from services.indictrans_openai_bridge import is_bridge_healthy
from services.ollama_manager import (
    get_ollama_status,
    normalize_ollama_host,
    start_ollama,
    stop_ollama,
)
from services.runtime_secrets import get_runtime_secrets_service
from services.translation_models import (
    get_model_disk_checklist,
    list_available_translation_models,
)


def detect_host_capacity() -> Dict[str, Any]:
    """
    100% stdlib host hardware capacity probe (CPU cores, RAM, Swap) for VPS-safe load sizing.
    Reads `/proc/meminfo` on Ubuntu/Linux and degrades cleanly on macOS/other OS.
    """
    cpu_cores = max(1, int(os.cpu_count() or 2))
    total_ram_gb = 4.0
    avail_ram_gb = 2.0
    swap_gb = 0.0

    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            kv: Dict[str, int] = {}
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split(":")
                if len(parts) == 2:
                    num = parts[1].strip().split()[0]
                    if num.isdigit():
                        kv[parts[0].strip()] = int(num)
            if "MemTotal" in kv:
                total_ram_gb = round(kv["MemTotal"] / (1024.0 * 1024.0), 2)
            if "MemAvailable" in kv:
                avail_ram_gb = round(kv["MemAvailable"] / (1024.0 * 1024.0), 2)
            elif "MemFree" in kv:
                avail_ram_gb = round(kv["MemFree"] / (1024.0 * 1024.0), 2)
            if "SwapTotal" in kv:
                swap_gb = round(kv["SwapTotal"] / (1024.0 * 1024.0), 2)
        except Exception:
            pass
    else:
        try:
            page_sz = os.sysconf("SC_PAGE_SIZE")
            phys_pg = os.sysconf("SC_PHYS_PAGES")
            if page_sz > 0 and phys_pg > 0:
                total_ram_gb = round((page_sz * phys_pg) / (1024.0 ** 3), 2)
                avail_ram_gb = round(total_ram_gb * 0.55, 2)
        except Exception:
            pass

    if total_ram_gb <= 6.5:
        tier_key = "vps_4gb"
        tier_label = f"CPU VPS ({total_ram_gb:.1f} GB RAM · {swap_gb:.1f} GB Swap · {cpu_cores} vCPU)"
    elif total_ram_gb <= 18.0:
        tier_key = "mid_16gb"
        tier_label = f"Balanced Server ({total_ram_gb:.1f} GB RAM · {cpu_cores} vCPU)"
    else:
        tier_key = "studio_32gb"
        tier_label = f"High-Capacity Studio ({total_ram_gb:.1f} GB RAM · {cpu_cores} vCPU)"

    return {
        "cpu_cores": cpu_cores,
        "total_ram_gb": total_ram_gb,
        "available_ram_gb": avail_ram_gb,
        "swap_gb": swap_gb,
        "tier_key": tier_key,
        "tier_label": tier_label,
    }


def compute_system_capacity_recommendation(
    *,
    num_books: int = 1,
    total_pages: int = 1,
    num_languages: int = 1,
    quality_mode: str = "balanced_1b",
    max_workers: int = 2,
    enable_core_refinement: bool = True,
    output_format: str = "same_as_input",
    host_capacity: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Evaluates the exact load (`num_books × num_languages`, total page passes, quality mode,
    parallel workers) against real server capacity and returns:
      - Maximum safe load vs Optimum recommended load
      - Live demonstration of the effect of current settings (RAM peak, runtime, outputs)
      - Actionable recommendations & 1-click optimum preset values.
    """
    cap = host_capacity if isinstance(host_capacity, dict) else detect_host_capacity()
    tier = cap["tier_key"]
    cores = int(cap["cpu_cores"])
    ram_gb = float(cap["total_ram_gb"])

    books_n = max(1, int(num_books))
    pages_n = max(1, int(total_pages))
    langs_n = max(1, int(num_languages))
    workers_n = max(1, min(4, int(max_workers)))

    if tier == "vps_4gb":
        opt_langs = 2
        opt_pages = 40
        max_safe_pages = 120
        opt_workers = min(2, cores)
        max_concurrent_books = 1
    elif tier == "mid_16gb":
        opt_langs = 4
        opt_pages = 120
        max_safe_pages = 300
        opt_workers = min(3, cores)
        max_concurrent_books = 1
    else:
        opt_langs = 6
        opt_pages = 300
        max_safe_pages = 800
        opt_workers = min(4, cores)
        max_concurrent_books = 2

    conversion_units = books_n * langs_n
    total_page_passes = pages_n * langs_n

    # Estimate runtime & peak RAM based on settings
    sec_per_page = 3.5 if quality_mode == "fast_draft" else (5.5 if quality_mode == "balanced_1b" else 8.0)
    if enable_core_refinement:
        sec_per_page += 2.0
    worker_speedup = 1.0 + 0.25 * max(0, workers_n - 1)
    est_sec = round((total_page_passes * sec_per_page) / worker_speedup, 1)
    if est_sec < 60:
        est_lbl = f"~{int(round(est_sec))} sec"
    else:
        est_lbl = f"~{est_sec / 60.0:.1f} min"

    # Sequential 2-phase RAM handoff caps peak RAM safely
    est_peak_ram_gb = round(min(ram_gb + float(cap.get("swap_gb", 0.0)), 2.2 + (0.25 * workers_n) + (0.4 if quality_mode == "max_literary" else 0.0)), 2)

    # Compute load % relative to optimum capacity
    page_load_pct = (total_page_passes / float(max(1, opt_pages))) * 100.0
    lang_load_pct = (langs_n / float(max(1, opt_langs))) * 100.0
    load_pct = int(round(max(page_load_pct * 0.7 + lang_load_pct * 0.3, (books_n / 3.0) * 55.0)))

    if total_page_passes <= opt_pages and langs_n <= opt_langs and books_n <= 2:
        load_level = "optimal"
        load_badge = f"🟢 Optimal Load ({min(100, load_pct)}% of sweet spot)"
    elif total_page_passes <= max_safe_pages:
        load_level = "heavy"
        load_badge = f"🟡 Heavy Load ({load_pct}% — Sequential Queue Keeps VPS Safe)"
    else:
        load_level = "overloaded"
        load_badge = f"🔴 Above Optimum Capacity ({load_pct}% — Recommend Reducing Batch)"

    rec_quality = "fast_draft" if (tier == "vps_4gb" and total_page_passes > 80) else "balanced_1b"
    recommendations: List[str] = [
        f"**Server Capacity ({cap['tier_label']}):** Optimum load is up to **{opt_pages} total page-passes** "
        f"({opt_langs} language(s) at a time, **{max_concurrent_books} book processed sequentially** at a time, **{opt_workers} worker threads**).",
    ]
    if books_n > 1:
        recommendations.append(
            f"**Multi-Book Batch ({books_n} books queued):** System will process books **1-by-1 sequentially** and unload RAM between books so peak memory stays ~{est_peak_ram_gb} GB."
        )
    if langs_n > opt_langs:
        recommendations.append(
            f"**Multi-Language Advisory:** You selected **{langs_n} languages** (optimum for this server is **1–{opt_langs}** per run). "
            f"All {langs_n} languages will still run safely in sequence, taking {est_lbl}."
        )
    if workers_n > opt_workers:
        recommendations.append(
            f"**Worker Tuning:** Lower parallel workers from `{workers_n}` → `{opt_workers}` to avoid CPU contention on {cores} vCPU."
        )
    if tier == "vps_4gb" and total_page_passes > max_safe_pages:
        recommendations.append(
            f"**Large Workload Tip:** `{total_page_passes}` page-passes exceeds single-batch sweet spot ({max_safe_pages}). "
            "Use **Optimum Preset** (`balanced_1b` / `2 workers`) or split into 2 smaller batches for fastest turnaround."
        )

    effects = {
        "workload_formula": f"{books_n} Book(s) × {langs_n} Language(s) = {conversion_units} Deliverable(s) ({total_page_passes} total page-passes)",
        "estimated_runtime_label": est_lbl,
        "estimated_runtime_seconds": est_sec,
        "estimated_peak_ram_gb": est_peak_ram_gb,
        "execution_strategy": "Sequential 1-Book-at-a-Time Queue + 2-Phase RAM Handoff" if books_n > 1 else "Single-Book 2-Phase RAM Handoff",
        "output_effect": (
            f"Generates {conversion_units} exact-fidelity `{output_format}` copy(s) + editable studio drafts"
            + (" + 100% Indic Grammar, Input Alignment & Human SOV Polish" if enable_core_refinement else "")
        ),
    }

    return {
        "host_capacity": cap,
        "num_books": books_n,
        "total_pages": pages_n,
        "num_languages": langs_n,
        "conversion_units": conversion_units,
        "total_page_passes": total_page_passes,
        "optimum_languages_per_run": opt_langs,
        "optimum_pages_per_batch": opt_pages,
        "max_safe_pages_per_batch": max_safe_pages,
        "optimum_workers": opt_workers,
        "max_concurrent_books": max_concurrent_books,
        "recommended_quality_mode": rec_quality,
        "load_level": load_level,
        "load_badge": load_badge,
        "load_pct": load_pct,
        "recommendations": recommendations,
        "effects": effects,
    }


def _select_primary_and_fallback(
    catalog: Sequence[Dict[str, Any]],
    preferred_model_id: str = "",
) -> Dict[str, Any]:
    """Picks the best ready Primary model and a distinct automatic Fallback model."""
    ready_models = [m for m in catalog if m.get("ready")]
    all_models = list(catalog)

    primary = None
    if preferred_model_id:
        primary = next((m for m in ready_models if m["model_id"] == preferred_model_id), None)
    if primary is None and ready_models:
        # Prefer high-accuracy commercial-safe local Indic models first
        rank = {"indictrans2": 0, "sarvam_translate": 1, "indictrans2_1b": 2, "indictrans2_1b_ct2": 3, "vak_translate": 4}
        ready_sorted = sorted(ready_models, key=lambda m: (rank.get(m["model_id"], 10), m["model_id"]))
        primary = ready_sorted[0]
    if primary is None and all_models:
        primary = all_models[0]

    fallback = None
    if primary is not None:
        others = [m for m in ready_models if m["model_id"] != primary["model_id"]]
        if others:
            fallback = others[0]

    return {
        "primary": primary,
        "fallback": fallback,
        "ready_models": ready_models,
        "all_models": all_models,
    }


def build_upload_preflight_plan(
    *,
    doc_profile: Dict[str, Any],
    filename: str,
    source_lang: str,
    target_langs: Sequence[str],
    mode_choice: str = "offline",
    preferred_model_id: str = "",
    allow_online_ai: bool = True,
    api_key: str = "",
    current_user: Optional[Any] = None,
    models_root: Optional[Path] = None,
    model_mgr: Optional[Any] = None,
    scanned_meta: Optional[Dict[str, Any]] = None,
    can_submit_job: bool = True,
    active_jobs_count: int = 0,
    num_books: int = 1,
    total_batch_pages: Optional[int] = None,
    quality_mode: str = "balanced_1b",
    max_workers: int = 2,
    output_format: str = "same_as_input",
    probe_ollama: bool = True,
    probe_bridge: bool = False,
) -> Dict[str, Any]:
    """
    Computes the complete Upload Preflight & Pipeline Approval Plan.
    Safe, fast, and 100% pure-Python (offline-testable via `probe_ollama=False`).
    """
    fmt = str(doc_profile.get("file_format") or Path(filename).suffix.lstrip(".") or "pdf").upper()
    total_pages = max(1, int(doc_profile.get("page_count") or 1))
    digital_pages = int(doc_profile.get("digital_pages") or 0)
    scanned_pages = int(doc_profile.get("scanned_pages") or 0)
    image_count = int(doc_profile.get("image_count") or 0)
    table_count = int(doc_profile.get("table_count") or 0)
    est_sec = float((doc_profile.get("estimated_time_per_language") or {}).get("expected_seconds", 8.0)) * max(1, len(target_langs or []))
    needs_ocr = scanned_pages > 0 or fmt in ("PNG", "JPG", "JPEG", "WEBP", "TIFF")

    tgt_list = [t for t in (target_langs or []) if t and t != source_lang]
    primary_tgt = tgt_list[0] if tgt_list else (target_langs[0] if target_langs else "hin")

    # 1. Discover available translation models for (source_lang -> primary_tgt)
    active_mid = getattr(model_mgr, "active_model_id", None) if model_mgr is not None else None
    m_root = models_root if models_root is not None else (Path(__file__).resolve().parents[1] / "models")
    catalog = list_available_translation_models(
        source_lang,
        primary_tgt,
        allow_online_ai=allow_online_ai,
        probe_ollama=probe_ollama,
        api_key=api_key,
        models_root=m_root,
        active_model_id=active_mid,
    )
    sel = _select_primary_and_fallback(catalog, preferred_model_id=preferred_model_id)
    primary_m = sel["primary"]
    fallback_m = sel["fallback"]

    # 2. Inspect AI Literary Polish & Benchmark Subsystem (DO Inference -> Ollama -> Offline)
    rts = get_runtime_secrets_service()
    rts_sum = rts.get_active_ai_subsystem_summary()
    do_cfg = rts.get_do_inference_config()
    ol_host, ol_src = rts.resolve("ollama_host_url", require_enabled=True)
    clean_ol_host = normalize_ollama_host(ol_host or "http://127.0.0.1:11434")
    if probe_ollama and ol_src != "disabled":
        ol_status = get_ollama_status(clean_ol_host, timeout=0.8)
    else:
        ol_status = {"running": False, "models": [], "host": clean_ol_host, "error": "not probed"}

    bridge_running = False
    if probe_bridge:
        try:
            bridge_running = bool(is_bridge_healthy(timeout=0.5))
        except Exception:
            bridge_running = False

    # 3. User RBAC Budget & Estimated DO AI Cost (for optional post-translation polish/benchmark)
    uname = str(getattr(current_user, "username", "") or "user").strip()
    urole = str(getattr(current_user, "role", "user") or "user").strip().lower()
    is_admin = urole == "admin"
    ledger = get_ai_usage_ledger()
    est_chars = max(1500, total_pages * 1800)
    do_model_id = do_cfg.get("polish_model") or "llama3.3-70b-instruct"
    cost_est = estimate_ai_call_cost(
        model=do_model_id,
        provider="do_inference" if do_cfg.get("configured") else "ollama",
        input_chars=est_chars,
    )
    budget_chk = ledger.check_user_budget_and_policy(
        username=uname,
        role=urole,
        estimated_cost_usd=cost_est["estimated_cost_usd"],
        provider="do_inference" if do_cfg.get("configured") else "ollama",
    )

    if do_cfg.get("configured") and budget_chk["allowed"]:
        polish_engine_label = f"DigitalOcean Serverless Inference (`{do_model_id}`)"
        polish_provider = "do_inference"
    elif ol_status.get("running"):
        ol_ms = ol_status.get("models") or []
        polish_engine_label = f"Local Ollama (`{ol_ms[0] if ol_ms else 'qwen2.5:1.5b-instruct'}`)"
        polish_provider = "ollama"
    else:
        polish_engine_label = "Deterministic Offline Rules (Zero Cloud Cost)"
        polish_provider = "offline_rules"

    # 4. Build Tailored Step-by-Step Pipeline Blueprint
    pipeline_steps: List[Dict[str, str]] = [
        {
            "step": "1",
            "title": "Document Scan & Book Library Lineage",
            "detail": f"Lock `{filename}` ({fmt}, {total_pages} page(s)) under your Library `source/` tree with SHA-256 duplicate protection.",
        },
        {
            "step": "2",
            "title": "OCR & Diagram Extraction" if needs_ocr else "Layout-Preserving Content Extraction",
            "detail": (
                f"Run 2D FFT spectral scan cleanup + Hybrid OCR on {scanned_pages} scanned page(s) and extract diagram/picture labels."
                if needs_ocr
                else f"Extract {digital_pages or total_pages} digital page(s) while locking {image_count} image(s), {table_count} table(s), banners & formulas."
            ),
        },
        {
            "step": "3",
            "title": "Neural Multilingual Translation",
            "detail": (
                f"Translate `{source_lang.upper()}` → `{', '.join(t.upper() for t in tgt_list) or primary_tgt.upper()}` using "
                f"**{primary_m['label'] if primary_m else 'No Model Ready'}**"
                + (f" (Auto-Fallback: **{fallback_m['label']}**)" if fallback_m else " (Single-model mode)")
                + "."
            ),
        },
        {
            "step": "4",
            "title": "Exact-Format Document Reconstruction",
            "detail": f"Rebuild exact `{fmt}` copy with HarfBuzz Indic/RTL shaping, Noto fonts, preserved images, and editable JSON draft.",
        },
        {
            "step": "5",
            "title": "Human-Grade Enhancement & Benchmark Verification",
            "detail": f"Ready for 4-step AI Enhancement & Input-vs-Output Benchmark (>= 85/100) via {polish_engine_label}.",
        },
        {
            "step": "6",
            "title": "Save & Guided Delivery in Book Library",
            "detail": "Register translated output under strict Source ↔ Translated lineage and unlock Final Viewer & Download once verified.",
        },
    ]

    # 5. Live Subsystem Checklist (What Is Running / What to Start / What to Keep Stopped)
    tesseract_ok = shutil.which("tesseract") is not None
    subsystems: List[Dict[str, Any]] = [
        {
            "id": "translation_model",
            "name": "Primary Translation Model",
            "status": "ready" if (primary_m and primary_m.get("ready")) else "error",
            "badge": "🟢 Ready on Disk (Lazy Load)" if (primary_m and primary_m.get("ready")) else "🔴 Not Ready",
            "detail": (
                f"`{primary_m['label']}` ready"
                + (f" · RAM loaded: `{active_mid}`" if active_mid else " · 0 MB RAM until start")
                if primary_m
                else "No downloaded translation model found for this language pair."
            ),
            "advice": (
                f"Unload `{active_mid}` to free RAM before loading `{primary_m['model_id']}`."
                if (primary_m and active_mid and active_mid != primary_m["model_id"])
                else "Ready — will lazy-load automatically on launch."
            ),
            "action": "unload_ram" if (primary_m and active_mid and active_mid != primary_m["model_id"]) else "none",
        },
        {
            "id": "ocr_engine",
            "name": "OCR & Scanned-Page Engine",
            "status": "ready" if (not needs_ocr or tesseract_ok) else "warn",
            "badge": (
                "⚪ Not Needed (Digital File)"
                if not needs_ocr
                else ("🟢 Running / Ready" if tesseract_ok else "🟡 Tesseract Not Found")
            ),
            "detail": (
                f"{scanned_pages} scanned page(s) detected" if needs_ocr else "Pure digital text — fast native extraction."
            ),
            "advice": "No action needed." if (not needs_ocr or tesseract_ok) else "Install tesseract-ocr in Admin Self-Healing for scanned pages.",
            "action": "none",
        },
        {
            "id": "do_inference",
            "name": "DigitalOcean Serverless AI",
            "status": "ready" if (do_cfg.get("configured") and budget_chk["allowed"]) else ("warn" if do_cfg.get("configured") else "idle"),
            "badge": (
                f"🟢 Active (`{do_model_id}`)"
                if (do_cfg.get("configured") and budget_chk["allowed"])
                else ("🔒 Budget/RBAC Restricted" if do_cfg.get("configured") else "⚪ Not Configured")
            ),
            "detail": (
                f"Est. polish cost: {format_usd(cost_est['estimated_cost_usd'])} · Remaining budget: {format_usd(budget_chk['remaining_usd'])}"
                if do_cfg.get("configured")
                else "Using local/offline enhancement unless configured in Admin Vault."
            ),
            "advice": (
                "Active for human-grade literary polish & benchmark critic."
                if (do_cfg.get("configured") and budget_chk["allowed"])
                else (budget_chk.get("reason") or "Optional — Local Ollama or Offline Rules will handle polish.")
            ),
            "action": "none",
        },
        {
            "id": "local_ollama",
            "name": "Local Ollama Service (:11434)",
            "status": "ready" if ol_status.get("running") else "idle",
            "badge": "🟢 Running" if ol_status.get("running") else "⚪ Stopped",
            "detail": (
                f"Models: {', '.join((ol_status.get('models') or [])[:3]) or 'none pulled'}"
                if ol_status.get("running")
                else "Not running (saves ~2 GB VPS RAM)."
            ),
            "advice": (
                "Optional: Stop Ollama to save VPS RAM while DigitalOcean AI is active."
                if (ol_status.get("running") and do_cfg.get("configured") and budget_chk["allowed"])
                else (
                    "Start Ollama if you want offline AI literary polish (DO AI is off)."
                    if (not ol_status.get("running") and not (do_cfg.get("configured") and budget_chk["allowed"]))
                    else "Optimal state."
                )
            ),
            "action": (
                "stop_ollama"
                if (ol_status.get("running") and do_cfg.get("configured") and budget_chk["allowed"])
                else ("start_ollama" if not ol_status.get("running") else "stop_ollama")
            ),
            "admin_only_action": True,
        },
        {
            "id": "yanfu_bridge",
            "name": "Tier 2 Loopback Bridge (:8099)",
            "status": "ready" if bridge_running else "idle",
            "badge": "🟢 Running" if bridge_running else "⚪ Stopped (Recommended)",
            "detail": "Only needed for experimental Yanfu Tier 2 PDF export.",
            "advice": "Keep stopped on 4 GB VPS to avoid duplicating IndicTrans2 RAM.",
            "action": "none",
        },
        {
            "id": "job_queue",
            "name": "Background Job Queue (VPS Slot)",
            "status": "ready" if can_submit_job else "error",
            "badge": "🟢 Slot Free" if can_submit_job else f"🔴 Busy ({active_jobs_count} active)",
            "detail": "Single-active-job VPS safety lock prevents CPU/RAM thrashing.",
            "advice": "Ready to start immediately." if can_submit_job else "Wait for active job to finish or clear stuck lock in Admin.",
            "action": "none",
        },
    ]

    # 6. Blocking issues check & Metadata-Driven Indian-Language Core Plan
    from services.indic_model_orchestrator import plan_indian_language_core_models

    indic_core_plan = plan_indian_language_core_models(
        scanned_meta,
        source_lang=source_lang,
        target_langs=tgt_list or [primary_tgt],
        models_root=m_root,
        probe_ollama=probe_ollama,
        active_model_id=active_mid,
    )

    blocking_issues: List[str] = []
    if not tgt_list:
        blocking_issues.append("Select at least one target language different from the source language.")
    if primary_m is None or not primary_m.get("ready"):
        blocking_issues.append(
            f"Primary translation model is not ready ({primary_m['reason'] if primary_m else 'none downloaded'}). "
            "Download a model in Admin → Translation Models Checklist or select a ready model."
        )
    if not can_submit_job:
        blocking_issues.append("A background conversion job is already running on this VPS slot.")

    capacity_report = compute_system_capacity_recommendation(
        num_books=num_books,
        total_pages=total_batch_pages if total_batch_pages is not None else total_pages,
        num_languages=max(1, len(tgt_list or [primary_tgt])),
        quality_mode=quality_mode,
        max_workers=max_workers,
        enable_core_refinement=True,
        output_format=output_format,
    )

    return {
        "filename": filename,
        "format": fmt,
        "total_pages": total_pages,
        "digital_pages": digital_pages,
        "scanned_pages": scanned_pages,
        "needs_ocr": needs_ocr,
        "source_lang": source_lang,
        "target_langs": tgt_list,
        "estimated_seconds": round(est_sec, 1),
        "pipeline_steps": pipeline_steps,
        "primary_model": primary_m,
        "fallback_model": fallback_m,
        "ready_models": sel["ready_models"],
        "polish_engine_label": polish_engine_label,
        "polish_provider": polish_provider,
        "do_configured": bool(do_cfg.get("configured")),
        "do_model_id": do_model_id,
        "cost_estimate": cost_est,
        "budget_check": budget_chk,
        "subsystems": subsystems,
        "is_admin": is_admin,
        "indic_core_plan": indic_core_plan,
        "capacity_report": capacity_report,
        "config_ready": len(blocking_issues) == 0,
        "blocking_issues": blocking_issues,
        "disk_models_count": sum(1 for r in get_model_disk_checklist(models_root=m_root, probe_ollama=False) if r.get("on_disk")),
    }


def auto_configure_preflight_environment(
    plan: Dict[str, Any],
    *,
    actor: Optional[Any] = None,
    model_mgr: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    1-Click Auto-Configure helper:
      - Frees RAM by unloading any stale ML model that does not match the chosen primary model.
      - If actor is Admin and Local Ollama is needed (DO AI off), starts Ollama cleanly.
      - Never allows non-admin users to start/stop host OS services.
    """
    actions: List[str] = []
    is_admin = str(getattr(actor, "role", "") or "").strip().lower() == "admin"
    primary = plan.get("primary_model") or {}
    prim_id = str(primary.get("model_id") or "")
    active_mid = getattr(model_mgr, "active_model_id", None) if model_mgr is not None else None

    if model_mgr is not None and active_mid and prim_id and active_mid != prim_id:
        old_id = active_mid
        model_mgr.unload_active_model()
        actions.append(f"Unloaded stale RAM model `{old_id}` to free memory for `{prim_id}`.")

    if is_admin and not plan.get("do_configured"):
        ol_sub = next((s for s in (plan.get("subsystems") or []) if s["id"] == "local_ollama"), None)
        if ol_sub and ol_sub.get("status") != "ready":
            res = start_ollama(actor)
            if res.get("ok"):
                actions.append("Started Local Ollama service for offline AI literary polish.")
            else:
                actions.append(f"Ollama start skipped: {res.get('message', 'unavailable')}")

    if not actions:
        actions.append("All required models and subsystems are already optimally configured.")

    return {"ok": True, "actions": actions}


def execute_preflight_subsystem_action(
    action: str,
    *,
    actor: Optional[Any] = None,
    model_mgr: Optional[Any] = None,
) -> Dict[str, Any]:
    """Executes an inline Start / Stop / Unload RAM action from the preflight dialog with strict RBAC."""
    is_admin = str(getattr(actor, "role", "") or "").strip().lower() == "admin"
    if action == "unload_ram":
        if model_mgr is not None:
            old = getattr(model_mgr, "active_model_id", None) or "none"
            model_mgr.unload_active_model()
            return {"ok": True, "message": f"Unloaded `{old}` and freed ML RAM."}
        return {"ok": True, "message": "No active ML model currently loaded in RAM."}

    if action in ("start_ollama", "stop_ollama"):
        if not is_admin:
            raise PermissionError("403 Forbidden: Only Admin users can start or stop server subsystems.")
        if action == "start_ollama":
            res = start_ollama(actor)
            return {"ok": bool(res.get("ok")), "message": str(res.get("message") or "Started Local Ollama.")}
        res = stop_ollama(actor)
        return {"ok": bool(res.get("ok")), "message": str(res.get("message") or "Stopped Local Ollama to free RAM.")}

    return {"ok": False, "message": f"Unknown action: {action}"}
