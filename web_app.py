"""
web_app.py
----------
Streamlit web interface for KLINGUA AI (Multilingual Book & Document Translation Platform).

Architecture & Isolation Guarantees:
- Calls the headless pipeline functions directly (`run_ocr_job`, `run_translation_job`,
  `run_book_enhancement_job`, `run_pdf_export_job`) without importing anything from `ui/`
  or `PySide6`.
- Preserves the existing PySide6 desktop app (`main.py`) and all pipeline code untouched.
- Isolates every browser session and job under its own canonical `TenantJobContext`
  (`services/tenant_context.py`) and `StorageManager` (`services/storage_manager.py`).
- Online mode API keys are entered via a password input, held strictly in
  `st.session_state`, passed only via `request_credentials_scope()`, and never written
  to disk or logs.
- Server configuration is read from environment variables.
"""

from __future__ import annotations

import hashlib
import inspect
import html as html_lib
import importlib.util
import io
import os
import queue
import re
import sys
import threading
import time
import uuid
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

# Ensure project root is importable regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Default to server mode for multi-tenant isolation unless explicitly overridden
os.environ.setdefault("APP_EXECUTION_MODE", "server")
# Anti-OOM CPU thread caps for PyTorch / BLAS / HuggingFace tokenizers on modest servers
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Enable faulthandler crash trace logging so native OOM/segfault signals are never silent
try:
    import faulthandler as _faulthandler
    _crash_log_dir = PROJECT_ROOT / "logs"
    _crash_log_dir.mkdir(parents=True, exist_ok=True)
    _crash_log_fh = open(_crash_log_dir / "crash.log", "a", encoding="utf-8")
    _faulthandler.enable(file=_crash_log_fh, all_threads=True)
except Exception:
    pass

import pymupdf
from PIL import Image
import streamlit as st

from config.languages import (
    DEFAULT_SOURCE_LANGUAGE,
    DEFAULT_TARGET_LANGUAGE,
    SUPPORTED_LANGUAGES,
    get_language_dropdown_items,
)
from config.settings import (
    OCR_DEFAULT_DPI,
    SUPPORTED_DOCUMENT_TYPES,
    SUPPORTED_IMAGE_TYPES,
    get_execution_mode,
)
from exporters.layout_math import reconstruct_pdf_deterministic
from exporters.layout_pdf_engine import (
    detect_external_layout_engines,
    export_precision_layout_pdf,
)
from exporters.pdf_reconstructor import run_pdf_export_job
from exporters.format_writers import SUPPORTED_OUTPUT_FORMATS, render_structured_document
from exporters.seamless_copy_exporter import (
    align_pages_to_source_geometry,
    build_seamless_converted_copy,
)
from exporters.universal_exact_exporter import build_universal_exact_copy
try:
    import importlib as _il_hot
    import services.indic_model_orchestrator as _imo_hot
    import services.local_ai_formatter as _laf_hot
    import services.studio_background_pipeline as _sbp_hot
    import services.studio_pipeline_orchestrator as _spo_hot
    if not getattr(_imo_hot, "_SKIP_PREBUILT_EXACT_V1", False):
        _il_hot.reload(_imo_hot)
    if not hasattr(_laf_hot, "_is_page_already_publication_clean"):
        _il_hot.reload(_laf_hot)
    if not getattr(_spo_hot, "_STUDIO_SMART_V1", False):
        _il_hot.reload(_spo_hot)
    if not getattr(_sbp_hot, "_STUDIO_SMART_V1", False):
        _il_hot.reload(_sbp_hot)
except Exception as _sil_exc:
    from services.runtime_incident_store import record_runtime_incident as _rec_inc
    _rec_inc("web_app", "module_init_L104", _sil_exc, severity="debug")
from exporters.themed_book_exporter import (
    build_animated_flipbook_html,
    build_themed_pdf,
    extract_book_theme,
)
from exporters.txt_exporter import export_to_txt
from extractors.universal_parser import (
    UNIVERSAL_UPLOAD_TYPES,
    analyze_uploaded_document,
    parse_document_to_pages,
    synthesize_reference_pdf_from_pages,
)
from ocr.hybrid_page_router import HybridPageRouter
from ocr.ocr_pipeline import OCRJobError, run_ocr_job
from services.access_control import MODULE_KEYS, md_escape
from services.account_ui import render_change_password_form, render_forced_password_change
from services.admin_users_ui import render_user_management
from services.auth_db import (
    AuthDatabase,
    AuthError,
    AuthenticatedUser,
    EmailNotVerifiedError,
    get_default_auth_db_path,
    require_admin,
)
from services.ai_model_catalog import (
    DEFAULT_FRONTIER_LITERARY_MODEL,
    FRONTIER_LITERARY_MODELS,
    LITERARY_MODEL_LABELS,
)
from services.background_job_runner import BackgroundJobRunner, get_default_background_job_runner
from services.batch_book_pipeline import Book, BookBatch, SayFn
from services.batch_book_run import H100_BATCH_JOB_TYPE, run_batch_from_screen
from services.book_cost_budget import MAX_INR_PER_400_PAGES, BookBudget
from services.budget_book_translator import (
    CLOUD_SUMMARY_KEYS,
    CloudTranslationUnavailable,
    cloud_translation_ready,
    local_draft_limit,
    restore_cloud_page_states,
    summarize_translated_pages,
    translate_book_within_budget,
)
from services.book_quality_state import (
    PAGE_STATE_KEYS,
    describe_open_pages,
    mark_not_polished,
    mark_ocr_problems,
    mark_pdf_problems,
    only_pdf_is_open,
    open_page_numbers,
    page_state,
    summarize_book_quality,
    why_open,
)
from services.page_defect_map import build_defect_map, defect_map_csv
from services.runtime_incident_store import record_runtime_incident
from services.studio_page_store import StudioPageStore
from services.book_enhance_worker import BookEnhancementJobError, run_book_enhancement_job
from services.translation_choice_ui import H100, render_last_batch_report, render_translation_choice
from services.cloud_advisor import recommend_cloud_infra
from services.email_service import EmailConfigError, build_email_sender, is_smtp_configured
from services.google_auth import (
    build_authorization_url,
    handle_oauth_callback,
    is_google_oauth_configured,
)
from services.input_validator import (
    InputValidationError,
    InputValidator,
    InsufficientDiskSpaceError,
)
from services.job_coordinator import (
    JobBusyError,
    JobCancelledError,
    JobCoordinator,
    get_default_job_coordinator,
    run_chunked_processing_stages,
)
from services.job_recovery import (
    list_trashed_book_files,
    reconcile_stale_jobs,
    restore_trashed_book_file,
    soft_delete_book_file,
)
from services.keychain_manager import request_credentials_scope
from services.language_grammar_checker import (
    check_and_fix_language_grammar,
    describe_grammar_rule,
    inspect_and_fix_page_grammar,
)
from services.pipeline_controller import (
    JobCancelledByUser,
    JobExecutionController,
    compute_safe_worker_count,
    run_parallel_page_stage,
)
from services.service_mesh import get_default_microservice_client
from services.humanizer_engine import (
    HUMANIZER_TONE_PROFILES,
    TRANSLATION_QUALITY_MODES,
    humanize_translation_page,
    polish_editorial_blocks_batch,
    run_human_quality_book_benchmark,
)
from services.workflow_navigator import (
    compute_5step_journey_state,
    compute_guided_workflow_state,
    consume_pending_tab_navigation,
    read_url_nav_filters,
    request_tab_navigation,
    write_url_nav_filters,
)
from services.library_history_orchestrator import (
    build_unified_book_shelf,
    delete_book_artifact_atomically,
    resolve_fresh_download_artifact,
    resolve_job_download_bytes,
    start_or_poll_prepared_export,
)
from web.guided_outcome_workspace import (
    render_cross_tab_job_dock,
    render_guided_outcome_workspace,
    render_top_recovery_and_ready_pills,
)
from web.session_persistence import (
    build_signoff_report_from_lang_bundle,
    issue_f5_resume_token,
    url_resume_token_enabled,
    verify_f5_resume_token,
)
from services.do_cloud_controller import (
    DEFAULT_ORCHESTRATOR_SCRIPT,
    DO_ALLOWED_ACTIONS,
    DO_ALLOWED_REGIONS,
    DO_DROPLET_PRESETS,
    evaluate_cloud_demand_triggers,
    execute_do_cloud_action,
)
from services.local_ai_formatter import (
    CORRECTION_MODES,
    SUGGESTED_LOCAL_MODELS,
    auto_format_and_align_entire_book,
    check_local_llm_health,
    compute_book_quality_scorecard,
    correct_translation_entire_book,
    fix_grammar_entire_book,
    fix_indic_punctuation_and_spacing,
    format_bullet_lists,
    get_local_llm_timeout,
    humanize_literary_entire_book,
    join_broken_lines,
    local_ai_answer_with_rag,
    local_ai_auto_format_page,
    local_ai_correct_text,
    local_ai_fix_grammar,
    local_ai_suggest_word_improvements,
    run_complete_book_ai_pipeline,
    suggest_word_improvements_entire_book,
)
from services.local_document_loader import (
    build_book_library_tree,
    convert_saved_book_file,
    deduplicate_book_library,
    detect_duplicate_books,
    list_tenant_editable_files,
    load_local_file_into_editor_bundle,
    save_editor_bundle_to_book_folder,
)
from services.offline_rag_engine import OfflineBookRAG, format_rag_prompt_block
from services.publishing_pipeline import (
    clean_ocr_and_deduplicate_pages,
    extract_book_bible_entities,
    format_book_bible_prompt_block,
    run_literary_copy_editor_pass,
)
from services.proofreading_suggester import (
    apply_suggestion_action,
    generate_ai_suggestions,
    generate_offline_suggestions,
)
from services.hardware_accelerator import detect_hardware_profile
from services.indictrans_openai_bridge import (
    get_bridge_runtime_status,
    start_bridge_background,
    stop_bridge_background,
)
from services.self_healer import (
    ALLOWLISTED_PIP_PACKAGES,
    SelfHealingManager,
    get_yanfu_auto_heal_state,
)
from services.storage_manager import StorageManager, atomic_write_bytes, resolve_within, sanitize_stem
from services.translation_models import (
    ALLOWLISTED_DOWNLOAD_MODEL_IDS,
    ModelMemoryManager,
    build_translator_for_selection,
    download_all_missing_models_background,
    download_model_to_disk,
    get_model_disk_checklist,
    list_available_translation_models,
    smoke_test_translator,
)
from services.hitl_refiner import (
    HitlRevisionHistory,
    apply_hitl_prompt_correction,
    rebuild_validated_output,
)
from services.module_registry import (
    AI_CORRECTION_STUDIO_MODULE_KEY,
    INVOICEFLOW_MODULE_KEY,
    NYAYAFLOW_MODULE_KEY,
    is_module_enabled,
    set_module_enabled,
    set_tenant_module_override,
)
from services.output_viewer import (
    extract_editable_pages_from_bytes,
    extract_structured_preview,
    render_pdf_page_preview_png,
)
from services.page_queue_store import (
    is_page_sequence_complete,
    paginate_page_numbers,
)
from services.reconnect_manager import (
    build_reconnect_watchdog_html,
    build_session_cookie_sync_html,
    extract_resumable_session_token,
    is_nyayaflow_dedicated_node,
    issue_nyayaflow_sso_token,
    render_html_iframe,
    verify_nyayaflow_sso_token,
)
from services.system_monitor import (
    check_runtime_dependencies,
    estimate_task_duration_seconds,
    format_duration,
    get_os_performance_metrics,
    install_missing_python_dependencies,
)
from services.tenant_context import (
    TenantIsolationError,
    TenantJobContext,
    create_verified_context_issuer,
    tenant_job_scope,
)
from services.thread_manager import (
    ThreadMonitorRegistry,
    get_default_thread_registry,
    indictrans2_inference_slot,
    sanitize_error_message,
    stop_thread,
)
from translation.batch_optimizer import (
    SPEED_MODE_CONFIGS,
    OptimizedBatchTranslator,
    TranslationMemoryCache,
    compute_tm_key,
    normalize_segment_text,
)
from translation.domain_profiles import DEFAULT_DOMAIN_PROFILE, VALID_DOMAIN_PROFILES
from translation.quality_checker import looks_truncated, without_added_ellipsis
from translation.translation_pipeline import TranslationJobError, run_translation_job
from translation.translator_factory import get_translator


def format_phase13_telemetry_summary(
    router_telemetry: Optional[Dict[str, Any]] = None,
    batch_telemetry: Optional[Dict[str, Any]] = None,
    layout_telemetry: Optional[Dict[str, Any]] = None,
    *,
    speed_mode: str = "balanced",
) -> Dict[str, Any]:
    """
    Formats Phase 13 speedup, caching, throughput, and deterministic zero-overlap
    metrics for UI display and unit tests.
    """
    rt = router_telemetry or {}
    bt = batch_telemetry or {}
    lt = layout_telemetry or {}
    cfg = SPEED_MODE_CONFIGS.get(speed_mode) or SPEED_MODE_CONFIGS.get("balanced") or {}

    digital_pages = int(rt.get("digital_pages", 0))
    ocr_pages = int(rt.get("ocr_pages", 0))
    routing_label = (
        f"{digital_pages} Digital · {ocr_pages} OCR"
        if (digital_pages or ocr_pages)
        else "Hybrid Fast Path"
    )

    hit_rate_pct = float(bt.get("hit_rate_pct", 0.0))
    cache_hits = int(bt.get("cache_hits", 0)) + int(bt.get("dedup_hits", 0))
    ms_per_page = round(float(lt.get("ms_per_page", rt.get("ms_per_page", 0.0))), 2)
    pages_per_min = round(float(lt.get("pages_per_min", 0.0)), 1)
    collision_count = int(lt.get("collision_count", 0))

    return {
        "speed_mode": speed_mode,
        "speed_mode_label": cfg.get("label", str(speed_mode).replace("_", " ").title()),
        "routing_label": routing_label,
        "digital_pages": digital_pages,
        "ocr_pages": ocr_pages,
        "hit_rate_pct": round(hit_rate_pct, 2),
        "cache_hits": cache_hits,
        "ms_per_page": ms_per_page,
        "pages_per_min": pages_per_min,
        "collision_count": collision_count,
    }

# Private session issuer for Streamlit web sessions (strictly scoped per browser session)
_WEB_CONTEXT_ISSUER = create_verified_context_issuer("streamlit_web")

# Server-approved cloud AI providers for optional online enhancement
_SERVER_ONLINE_PROVIDERS: Tuple[str, ...] = ("openai", "anthropic", "gemini", "deepseek")

_ALLOWED_EXTENSIONS = tuple(ext.lstrip(".") for ext in (SUPPORTED_DOCUMENT_TYPES + SUPPORTED_IMAGE_TYPES))


@dataclass(frozen=True)
class WebServerSettings:
    """Server configuration loaded strictly from environment variables."""

    execution_mode: str
    storage_root: Optional[Path]
    auth_db_path: Path
    allow_registration: bool
    max_upload_mb: int
    ocr_dpi: int
    ocr_max_workers: Optional[int]
    default_source_lang: str
    default_target_lang: str


def load_server_settings() -> WebServerSettings:
    """Reads web server settings from environment variables with safe defaults."""
    raw_storage = os.environ.get("LOCALAI_STORAGE_ROOT", "").strip()
    storage_root = Path(raw_storage).resolve() if raw_storage else None

    raw_db = os.environ.get("LOCALAI_AUTH_DB_PATH", "").strip()
    if raw_db:
        auth_db_path = Path(raw_db).resolve()
    elif storage_root is not None:
        auth_db_path = (storage_root / "localai_app.db").resolve()
    else:
        auth_db_path = get_default_auth_db_path()

    allow_reg_raw = os.environ.get("LOCALAI_ALLOW_REGISTRATION", "true").strip().lower()
    allow_registration = allow_reg_raw not in ("0", "false", "no", "off")

    try:
        max_upload_mb = max(1, min(200, int(os.environ.get("LOCALAI_MAX_UPLOAD_MB", "50"))))
    except ValueError:
        max_upload_mb = 50

    try:
        ocr_dpi = max(72, min(600, int(os.environ.get("LOCALAI_OCR_DPI", str(OCR_DEFAULT_DPI)))))
    except ValueError:
        ocr_dpi = OCR_DEFAULT_DPI

    raw_workers = os.environ.get("LOCALAI_OCR_MAX_WORKERS", "").strip()
    ocr_max_workers: Optional[int] = None
    if raw_workers:
        try:
            ocr_max_workers = max(1, min(20, int(raw_workers)))
        except ValueError:
            ocr_max_workers = None

    src_default = os.environ.get("LOCALAI_DEFAULT_SOURCE_LANG", DEFAULT_SOURCE_LANGUAGE).strip().lower()
    if src_default not in SUPPORTED_LANGUAGES:
        src_default = DEFAULT_SOURCE_LANGUAGE

    tgt_default = os.environ.get("LOCALAI_DEFAULT_TARGET_LANG", DEFAULT_TARGET_LANGUAGE).strip().lower()
    if tgt_default not in SUPPORTED_LANGUAGES:
        tgt_default = DEFAULT_TARGET_LANGUAGE

    return WebServerSettings(
        execution_mode=get_execution_mode(),
        storage_root=storage_root,
        auth_db_path=auth_db_path,
        allow_registration=allow_registration,
        max_upload_mb=max_upload_mb,
        ocr_dpi=ocr_dpi,
        ocr_max_workers=ocr_max_workers,
        default_source_lang=src_default,
        default_target_lang=tgt_default,
    )


def mint_job_context(tenant_id: str, user_id: str, job_id: Optional[str] = None) -> TenantJobContext:
    """Mints a verified TenantJobContext for a single isolated web processing job."""
    clean_job_id = job_id or f"job_{uuid.uuid4().hex[:16]}"
    return _WEB_CONTEXT_ISSUER.issue(
        tenant_id=tenant_id,
        user_id=user_id,
        job_id=clean_job_id,
    )


def prepare_uploaded_pdf(
    file_bytes: bytes,
    original_filename: str,
    *,
    ctx: TenantJobContext,
    storage_manager: StorageManager,
    max_upload_mb: int = 50,
) -> Path:
    """
    Validates an uploaded PDF or image (PNG/JPG/JPEG) and saves a ready-to-process
    PDF inside the tenant/job's isolated `uploads/` directory.
    """
    if not file_bytes:
        raise ValueError("Uploaded file is empty.")

    max_bytes = max_upload_mb * 1024 * 1024
    if len(file_bytes) > max_bytes:
        raise ValueError(f"Uploaded file exceeds the {max_upload_mb} MB limit.")

    ext = Path(original_filename or "document.pdf").suffix.lower()
    if ext not in SUPPORTED_DOCUMENT_TYPES and ext not in SUPPORTED_IMAGE_TYPES:
        raise ValueError(
            f"Unsupported file type '{ext}'. Allowed types: {', '.join(_ALLOWED_EXTENSIONS)}."
        )

    stem = sanitize_stem(Path(original_filename or "document").stem)

    if ext == ".pdf":
        if not file_bytes[:8].startswith(b"%PDF-"):
            raise ValueError("Invalid PDF file (missing %PDF- header).")
        # Verify PDF opens cleanly and is not encrypted/empty
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
        try:
            if doc.is_encrypted:
                raise ValueError("Encrypted PDFs are not supported. Please unlock the PDF first.")
            if len(doc) == 0:
                raise ValueError("The uploaded PDF contains 0 pages.")
        finally:
            doc.close()

        upload_path = storage_manager.allocate_upload_path(f"{stem}.pdf", context=ctx)
        atomic_write_bytes(upload_path, file_bytes)
        return upload_path

    # Image upload (PNG / JPG / JPEG) -> validate with Pillow and wrap into a single-page PDF
    try:
        img = Image.open(io.BytesIO(file_bytes))
        img.verify()
        img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    except Exception as exc:
        raise ValueError(f"Invalid image file: {exc}") from exc

    img_buf = io.BytesIO()
    img.save(img_buf, format="PNG")
    png_bytes = img_buf.getvalue()
    width_pt = max(144.0, float(img.width) * 72.0 / 150.0)
    height_pt = max(144.0, float(img.height) * 72.0 / 150.0)

    pdf_doc = pymupdf.open()
    try:
        page = pdf_doc.new_page(width=width_pt, height=height_pt)
        page.insert_image(page.rect, stream=png_bytes)
        pdf_bytes = pdf_doc.tobytes(deflate=True)
    finally:
        pdf_doc.close()

    upload_path = storage_manager.allocate_upload_path(f"{stem}.pdf", context=ctx)
    atomic_write_bytes(upload_path, pdf_bytes)
    return upload_path


@dataclass(frozen=True)
class PipelineProgressEvent:
    """Thread-safe progress payload passed from worker thread to Streamlit main thread."""

    kind: str  # "progress", "heartbeat", "done", "error"
    fraction: float = 0.0
    message: str = ""
    stage_num: int = 0
    stage_total: int = 4
    completed_pages: int = 0
    total_pages: int = 0
    eta_seconds: float = 0.0
    page_number: Optional[int] = None
    original_text: Optional[str] = None
    translated_text: Optional[str] = None
    original_text_full: Optional[str] = None
    translated_text_full: Optional[str] = None
    grammar_report: Optional[Dict[str, Any]] = None
    stage_elapsed_ms: Optional[float] = None
    worker_count: Optional[int] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[Exception] = None


def _truncate_preview(text: Optional[str], limit: int = 1200) -> str:
    cleaned = (text or "").strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit].rstrip() + " …"


def run_web_pipeline(
    *,
    file_bytes: bytes,
    original_filename: str,
    source_lang: str,
    target_lang: str,
    mode: str = "offline",
    domain_profile: str = DEFAULT_DOMAIN_PROFILE,
    provider_name: str = "openai",
    model_name: str = "",
    api_key: str = "",
    redaction_enabled: bool = True,
    ctx: TenantJobContext,
    storage_manager: StorageManager,
    settings: Optional[WebServerSettings] = None,
    auth_db: Optional[AuthDatabase] = None,
    translator: Optional[Any] = None,
    custom_provider: Optional[Any] = None,
    stage_cb: Optional[Callable[[float, str], None]] = None,
    event_cb: Optional[Callable[[PipelineProgressEvent], None]] = None,
    thread_registry: Optional[ThreadMonitorRegistry] = None,
    thread_record_id: Optional[str] = None,
    speed_mode: str = "balanced",
    tm_cache: Optional[TranslationMemoryCache] = None,
    controller: Optional[JobExecutionController] = None,
    max_workers: Optional[int] = None,
    preferred_output_format: str = "same_as_input",
    literary_polish_mode: str = "smart_flagged",
) -> Dict[str, Any]:
    """
    Executes the full headless pipeline (OCR -> Translation -> Enhancement -> PDF Export)
    strictly inside `tenant_job_scope(ctx)`.

    When `auth_db` is supplied, records document/job/audit metadata in SQLite strictly
    scoped to `ctx.tenant_id`. `api_key` is NEVER logged or written to disk/SQLite;
    when `mode == "online"`, it is bound exclusively via `request_credentials_scope()`.
    """
    cfg = settings or load_server_settings()
    norm_mode = (mode or "offline").strip().lower()
    if norm_mode not in ("offline", "online"):
        raise ValueError("Mode must be 'offline' or 'online'.")

    if norm_mode == "online" and custom_provider is None and not (api_key or "").strip():
        raise ValueError("An API key is required for Online mode.")

    def _emit(
        frac: float,
        msg: str,
        *,
        stage_num: int = 0,
        completed: int = 0,
        total: int = 0,
        eta: float = 0.0,
        page_number: Optional[int] = None,
        original_text: Optional[str] = None,
        translated_text: Optional[str] = None,
        original_text_full: Optional[str] = None,
        translated_text_full: Optional[str] = None,
    ) -> None:
        clamped = max(0.0, min(1.0, float(frac)))
        if stage_cb is not None:
            stage_cb(clamped, msg)
        if event_cb is not None:
            event_cb(
                PipelineProgressEvent(
                    kind="progress",
                    fraction=clamped,
                    message=msg,
                    stage_num=stage_num,
                    completed_pages=completed,
                    total_pages=total,
                    eta_seconds=eta,
                    page_number=page_number,
                    original_text=original_text,
                    translated_text=translated_text,
                    original_text_full=original_text_full,
                    translated_text_full=translated_text_full,
                )
            )

    job_recorded = False
    if auth_db is not None and ctx.job_id and ctx.user_id:
        auth_db.create_job(
            job_id=ctx.job_id,
            tenant_id=ctx.tenant_id,
            user_id=ctx.user_id,
            original_filename=original_filename or "document.pdf",
            source_lang=source_lang,
            target_lang=target_lang,
            mode=norm_mode,
            domain_profile=domain_profile,
        )
        job_recorded = True

    try:
        with tenant_job_scope(ctx):
            _emit(0.02, "Preparing uploaded document in isolated workspace...", stage_num=1)
            input_pdf_path = prepare_uploaded_pdf(
                file_bytes,
                original_filename,
                ctx=ctx,
                storage_manager=storage_manager,
                max_upload_mb=cfg.max_upload_mb,
            )
            doc_stem = sanitize_stem(Path(original_filename or "document").stem)

            # Stage 1: OCR / Digital Text Extraction (5% -> 25%)
            _emit(0.05, "Stage 1 of 4: Running OCR / text extraction...", stage_num=1)

            def _ocr_prog(page_dict: Dict[str, Any], completed: int, total: int, eta: float) -> None:
                pct = 0.05 + 0.20 * (completed / max(1, total))
                p_num = int(page_dict.get("page_number", completed))
                src_txt = page_dict.get("cleaned_text") or page_dict.get("text") or ""
                _emit(
                    pct,
                    f"Stage 1 of 4: OCR page {completed} of {total}",
                    stage_num=1,
                    completed=completed,
                    total=total,
                    eta=eta,
                    page_number=p_num,
                    original_text=_truncate_preview(src_txt),
                    original_text_full=src_txt,
                )

            ocr_res = run_ocr_job(
                pdf_path=str(input_pdf_path),
                target_lang=source_lang,
                dpi=cfg.ocr_dpi,
                max_workers=cfg.ocr_max_workers,
                tenant_context=ctx,
                storage_manager=storage_manager,
                progress_cb=_ocr_prog,
                cancel_check=(controller.is_cancelled_fn if controller is not None else None),
                pause_wait=(controller.wait_if_paused_or_cancelled if controller is not None else None),
            )
            if ocr_res.get("was_cancelled") or (controller is not None and controller.is_cancelled):
                raise JobCancelledByUser("Conversion stopped by user during Stage 1 OCR.")
            if not ocr_res.get("success") or not ocr_res.get("pages"):
                raise RuntimeError(ocr_res.get("error") or "OCR/extraction produced 0 pages.")

            total_pages_count = len(ocr_res["pages"])
            document_id: Optional[str] = None
            if auth_db is not None and ctx.user_id:
                document_id = auth_db.record_document(
                    tenant_id=ctx.tenant_id,
                    user_id=ctx.user_id,
                    original_filename=original_filename or "document.pdf",
                    sha256=hashlib.sha256(file_bytes).hexdigest(),
                    size_bytes=len(file_bytes),
                    page_count=total_pages_count,
                    storage_path=str(input_pdf_path),
                )

            # Stage 2: Offline IndicTrans2 Translation (25% -> 70%)
            _emit(
                0.25,
                f"Stage 2 of 4: Translating page 0 of {total_pages_count}",
                stage_num=2,
                completed=0,
                total=total_pages_count,
            )

            def _trans_prog(page_dict: Dict[str, Any], completed: int, total: int, eta: float) -> None:
                pct = 0.25 + 0.45 * (completed / max(1, total))
                p_num = int(page_dict.get("page_number", completed))
                _orig_s2 = page_dict.get("original_text", "")
                _tran_s2 = page_dict.get("translated_text", "")
                _emit(
                    pct,
                    f"Stage 2 of 4: Translating page {completed} of {total}",
                    stage_num=2,
                    completed=completed,
                    total=total,
                    eta=eta,
                    page_number=p_num,
                    original_text=_truncate_preview(_orig_s2),
                    translated_text=_truncate_preview(_tran_s2),
                    original_text_full=_orig_s2,
                    translated_text_full=_tran_s2,
                )

            with indictrans2_inference_slot(
                job_id=ctx.job_id or doc_stem,
                tenant_id=ctx.tenant_id,
                registry=thread_registry,
                record_id=thread_record_id,
                stage_label=f"Stage 2 of 4: Translating ({source_lang} -> {target_lang})",
            ):
                trans_res = run_translation_job(
                    pages=ocr_res["pages"],
                    source_lang=source_lang,
                    target_lang=target_lang,
                    translator=translator,
                    doc_id=ctx.job_id or doc_stem,
                    pdf_path=str(input_pdf_path),
                    domain_profile=domain_profile,
                    resume_from_recovery=False,
                    tenant_context=ctx,
                    storage_manager=storage_manager,
                    progress_cb=_trans_prog,
                )
            translated_pages: List[Dict[str, Any]] = trans_res.get("translated_pages", [])

            # Stage 3: Enhancement (Offline rule-based or Online AI with request-scoped key) (70% -> 85%)
            _emit(
                0.70,
                f"Stage 3 of 4: Enhancing page 0 of {len(translated_pages)} ({norm_mode} mode)",
                stage_num=3,
                completed=0,
                total=len(translated_pages),
            )
            enh_completed_ref = {"count": 0}

            def _enh_page_cb(page_res: Dict[str, Any]) -> None:
                enh_completed_ref["count"] += 1
                completed = enh_completed_ref["count"]
                total = max(1, len(translated_pages))
                pct = 0.70 + 0.15 * (completed / total)
                p_num = int(page_res.get("page_number", completed))
                best_txt = (
                    page_res.get("enhanced_translation")
                    if page_res.get("status") == "Done" and page_res.get("enhanced_translation")
                    else page_res.get("current_translation", "")
                )
                _src_s3 = page_res.get("source_text", "")
                _emit(
                    pct,
                    f"Stage 3 of 4: Enhancing page {completed} of {total}",
                    stage_num=3,
                    completed=completed,
                    total=total,
                    page_number=p_num,
                    original_text=_truncate_preview(_src_s3),
                    translated_text=_truncate_preview(best_txt),
                    original_text_full=_src_s3,
                    translated_text_full=best_txt,
                )

            if norm_mode == "online":
                clean_provider = (provider_name or "openai").strip().lower()
                creds = {clean_provider: api_key.strip()} if (api_key or "").strip() else {}
                with request_credentials_scope(creds):
                    enh_res = run_book_enhancement_job(
                        pages_data=translated_pages,
                        mode="online",
                        scope="all",
                        provider_name=clean_provider,
                        model_name=(model_name or "").strip(),
                        doc_stem=doc_stem,
                        source_lang=source_lang,
                        target_lang=target_lang,
                        redaction_enabled=bool(redaction_enabled),
                        allow_online_ai=True,
                        custom_provider=custom_provider,
                        tenant_context=ctx,
                        storage_manager=storage_manager,
                        page_completed_cb=_enh_page_cb,
                    )
            else:
                enh_res = run_book_enhancement_job(
                    pages_data=translated_pages,
                    mode="offline",
                    scope="all",
                    strategy="rule_based",
                    doc_stem=doc_stem,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    allow_online_ai=False,
                    tenant_context=ctx,
                    storage_manager=storage_manager,
                    page_completed_cb=_enh_page_cb,
                )

            # Build checkpoint dict for PDF export, preferring valid enhanced translations
            enhanced_by_page = enh_res.get("pages", {})
            export_pages_dict: Dict[str, Dict[str, Any]] = {}
            for idx, p in enumerate(translated_pages, start=1):
                p_num = int(p.get("page_number", idx))
                enh_p = enhanced_by_page.get(p_num) or {}
                final_text = (
                    enh_p.get("enhanced_translation")
                    if enh_p.get("status") == "Done" and enh_p.get("enhanced_translation")
                    else p.get("translated_text", "")
                )
                export_pages_dict[str(p_num)] = {
                    "page_number": p_num,
                    "translated_text": final_text,
                }

            # Stage 4: PDF Export (85% -> 100%)
            _emit(
                0.85,
                f"Stage 4 of 4: Exporting PDF page 0 of {len(translated_pages)}",
                stage_num=4,
                completed=0,
                total=len(translated_pages),
            )
            export_filename = f"{doc_stem}_{target_lang}.pdf"
            export_pdf_path = storage_manager.allocate_export_path(export_filename, context=ctx)

            def _exp_prog(completed: int, total: int, eta: float) -> None:
                pct = 0.85 + 0.15 * (completed / max(1, total))
                _emit(
                    pct,
                    f"Stage 4 of 4: Exporting PDF page {completed} of {total}",
                    stage_num=4,
                    completed=completed,
                    total=total,
                    eta=eta,
                )

            export_res = run_pdf_export_job(
                source_pdf_path=str(input_pdf_path),
                output_pdf_path=str(export_pdf_path),
                checkpoint_data={"pages": export_pages_dict},
                target_lang=target_lang,
                progress_cb=_exp_prog,
            )

            exported_bytes = export_pdf_path.read_bytes()
            if job_recorded and auth_db is not None and ctx.job_id:
                auth_db.complete_job(
                    job_id=ctx.job_id,
                    tenant_id=ctx.tenant_id,
                    document_id=document_id,
                    page_count=len(translated_pages),
                    ocr_pages=ocr_res.get("ocr_pages", 0),
                    direct_pages=ocr_res.get("direct_pages", 0),
                    export_filename=export_filename,
                    export_path=str(export_pdf_path),
                )

            _emit(
                1.0,
                f"Stage 4 of 4: Completed all {len(translated_pages)} page(s)!",
                stage_num=4,
                completed=len(translated_pages),
                total=len(translated_pages),
            )

            return {
                "job_id": ctx.job_id,
                "tenant_id": ctx.tenant_id,
                "document_id": document_id,
                "export_filename": export_filename,
                "export_path": str(export_pdf_path),
                "export_pdf_bytes": exported_bytes,
                "page_count": len(translated_pages),
                "ocr_pages": ocr_res.get("ocr_pages", 0),
                "direct_pages": ocr_res.get("direct_pages", 0),
                "mode": norm_mode,
                "source_lang": source_lang,
                "target_lang": target_lang,
                "export_summary": export_res,
            }
    except Exception as exc:
        if job_recorded and auth_db is not None and ctx.job_id:
            auth_db.fail_job(job_id=ctx.job_id, tenant_id=ctx.tenant_id, error_message=str(exc))
        raise


def stream_web_pipeline_events(
    *,
    poll_interval: float = 0.4,
    thread_registry: Optional[ThreadMonitorRegistry] = None,
    **pipeline_kwargs: Any,
) -> Iterator[PipelineProgressEvent]:
    """
    Runs `run_web_pipeline(**pipeline_kwargs)` on a background daemon thread and yields
    `PipelineProgressEvent` objects on the **caller's main thread** (the Streamlit script
    thread) via a thread-safe `queue.Queue`.

    - Streamlit UI elements are NEVER touched from the background worker thread.
    - Emits periodic `"heartbeat"` events every `poll_interval` seconds during long pages
      so the caller can refresh status text and keep the browser WebSocket alive.
    - Strictly registers/tracks lifecycle and errors in `ThreadMonitorRegistry`.
    - Never includes API keys in any event payload.
    """
    ev_queue: "queue.Queue[PipelineProgressEvent]" = queue.Queue()
    reg = thread_registry if thread_registry is not None else get_default_thread_registry()
    ctx_arg: Optional[TenantJobContext] = pipeline_kwargs.get("ctx")
    auth_db_arg = pipeline_kwargs.get("auth_db")
    rec_id = reg.register_thread(
        job_id=(ctx_arg.job_id if ctx_arg else "") or "web_pipeline",
        tenant_id=(ctx_arg.tenant_id if ctx_arg else ""),
        user_id=(ctx_arg.user_id if ctx_arg else ""),
        task_type="web_pipeline",
        stage="Queued",
        status="queued",
        thread_name="localai-web-pipeline",
    )

    def _event_sink(ev: PipelineProgressEvent) -> None:
        if ev.kind == "progress":
            reg.update_thread(rec_id, status="running", stage=ev.message)
        ev_queue.put(ev)

    def _worker() -> None:
        cur_t = threading.current_thread()
        reg.update_thread(rec_id, status="running", stage="Starting pipeline", thread_id=cur_t.ident, thread_name=cur_t.name)
        try:
            res = run_web_pipeline(
                event_cb=_event_sink,
                thread_registry=reg,
                thread_record_id=rec_id,
                **pipeline_kwargs,
            )
            reg.complete_thread(rec_id, stage="Completed", auth_db=auth_db_arg)
            ev_queue.put(PipelineProgressEvent(kind="done", fraction=1.0, message="Completed!", result=res))
        except Exception as exc:
            reg.fail_thread(rec_id, exc, auth_db=auth_db_arg)
            ev_queue.put(PipelineProgressEvent(kind="error", message=sanitize_error_message(exc), error=exc))

    thread = threading.Thread(target=_worker, name="localai-web-pipeline", daemon=True)
    thread.start()

    last_fraction = 0.0
    last_message = "Starting isolated job..."
    last_stage = 1
    try:
        while True:
            try:
                ev = ev_queue.get(timeout=max(0.05, float(poll_interval)))
            except queue.Empty:
                if not thread.is_alive() and ev_queue.empty():
                    break
                yield PipelineProgressEvent(
                    kind="heartbeat",
                    fraction=last_fraction,
                    message=last_message,
                    stage_num=last_stage,
                )
                continue

            if ev.kind == "progress":
                last_fraction = ev.fraction
                last_message = ev.message
                last_stage = ev.stage_num
            yield ev
            if ev.kind in ("done", "error"):
                break
    finally:
        thread.join(timeout=2.0)


@st.cache_resource(show_spinner=False)
def _get_model_memory_manager() -> ModelMemoryManager:
    """Process-wide lazy single-active-model manager (0 MB loaded at startup)."""
    return ModelMemoryManager(models_root=PROJECT_ROOT / "models")


def _resolve_selected_translator(
    model_id: str,
    *,
    api_key: str = "",
    provider: str = "openai",
    custom_model_name: str = "",
    speed_mode: str = "balanced",
    quality_mode: Optional[str] = None,
) -> Any:
    """Lazily loads ONLY the confirmed model into memory (unloading any previous heavy model first)."""
    mgr = _get_model_memory_manager()
    translator = mgr.load_model_into_memory(
        model_id,
        api_key=api_key,
        provider=provider,
        custom_model=custom_model_name,
    )
    if hasattr(translator, "configure_decoding"):
        sm_cfg = SPEED_MODE_CONFIGS.get(speed_mode) or SPEED_MODE_CONFIGS.get("balanced") or {}
        eff_q = quality_mode or str(st.session_state.get("translation_quality_mode", "balanced_1b"))
        qm_cfg = TRANSLATION_QUALITY_MODES.get(eff_q) or {}
        target_beams = max(int(sm_cfg.get("num_beams", 2)), int(qm_cfg.get("num_beams", 2)))
        target_bs = 2
        try:
            from services.elastic_resource_scheduler import apply_torch_thread_budget, compute_elastic_allocation
            alloc = compute_elastic_allocation(active_jobs_count=1, queued_jobs_count=0)
            target_bs = max(2, int(alloc.get("indictrans_batch_size", 2)))
            apply_torch_thread_budget(int(alloc.get("torch_threads", 2)))
        except Exception as _sil_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("web_app", "_resolve_selected_translator_L1087", _sil_exc, severity="debug")
        try:
            translator.configure_decoding(
                num_beams=target_beams,
                batch_size=target_bs,
            )
        except Exception as _sil_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("web_app", "_resolve_selected_translator_L1094", _sil_exc, severity="debug")
    return translator


def execute_with_error_boundary(
    fn: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    Phase 12 Global UI Error Boundary:
    Catches unexpected exceptions, logs a sanitized diagnostic server-side with a short
    unique reference ID (`ERR-XXXXXX`), and returns a calm user-friendly recovery payload
    without ever exposing raw Python tracebacks or secrets.
    """
    try:
        return {"ok": True, "result": fn(*args, **kwargs), "error_id": None, "user_message": ""}
    except Exception as exc:
        error_id = f"ERR-{uuid.uuid4().hex[:6].upper()}"
        safe_detail = sanitize_error_message(f"{type(exc).__name__}: {exc}")
        # Server-side structured log (never leaks secrets)
        sys.stderr.write(f"[UTTARLIPI {error_id}] {safe_detail}\n")
        return {
            "ok": False,
            "result": None,
            "error_id": error_id,
            "user_message": f"Something went wrong (Ref: {error_id}). Your saved files are safe.",
        }


def _render_with_error_boundary(section_key: str, render_fn: Callable[[], None]) -> None:
    out = execute_with_error_boundary(render_fn)
    if not out["ok"]:
        with st.container(border=True):
            st.error(out["user_message"])
            if st.button("🔄 Try Again", key=f"retry_boundary_{section_key}_{out['error_id']}"):
                st.rerun()


@st.cache_resource(show_spinner=False)
def _get_cached_auth_db(db_path_str: str) -> AuthDatabase:
    db = AuthDatabase(db_path=Path(db_path_str))
    try:
        db.seed_initial_admin_from_env()
    except Exception as _sil_exc:
        from services.runtime_incident_store import record_runtime_incident as _rec_inc
        _rec_inc("web_app", "_get_cached_auth_db_L1139", _sil_exc, severity="debug")
    try:
        reconcile_stale_jobs(db, coordinator=get_default_job_coordinator(), stale_after_seconds=60)
    except Exception as _sil_exc:
        from services.runtime_incident_store import record_runtime_incident as _rec_inc
        _rec_inc("web_app", "_get_cached_auth_db_L1143", _sil_exc, severity="debug")
    return db


@st.cache_resource(show_spinner=False)
def _get_cached_storage_manager(storage_root_str: str) -> StorageManager:
    return StorageManager(base_dir=Path(storage_root_str) if storage_root_str else None)


@st.cache_resource(show_spinner=False)
def _get_cached_thread_registry() -> ThreadMonitorRegistry:
    return get_default_thread_registry()


@st.cache_resource(show_spinner=False)
def _get_cached_background_job_runner() -> BackgroundJobRunner:
    runner = get_default_background_job_runner()
    try:
        cfg = load_server_settings()
        base = Path(cfg.storage_root) if cfg.storage_root else (PROJECT_ROOT / "storage")
        q_dir = base / "page_queue"
        q_dir.mkdir(parents=True, exist_ok=True)
        if getattr(runner, "_page_store", None) is not None and runner._page_store._base_dir != q_dir:
            from services.page_queue_store import PageQueueStore
            runner._page_store = PageQueueStore(base_dir=q_dir, max_cached_pages=8)
            runner._rehydrated_tenants.clear()
        if runner.durable_store is None:
            from services.durable_job_store import DurableJobStore
            d_store = DurableJobStore(db_path=base / "durable_jobs.db")
            runner.attach_durable_store(d_store, self_heal_on_boot=True)
    except Exception as _sil_exc:
        from services.runtime_incident_store import record_runtime_incident as _rec_inc
        _rec_inc("web_app", "_get_cached_background_job_runner_L1174", _sil_exc, severity="debug")
    runner.start_watchdog(model_mgr=_get_model_memory_manager())
    return runner


@st.cache_resource(show_spinner=False)
def _get_cached_job_coordinator() -> JobCoordinator:
    return get_default_job_coordinator()


def run_processing_stages(
    *,
    file_bytes: bytes,
    original_filename: str,
    source_lang: str,
    target_lang: str,
    mode: str = "offline",
    domain_profile: str = DEFAULT_DOMAIN_PROFILE,
    book_context: str = "",
    provider_name: str = "openai",
    model_name: str = "",
    api_key: str = "",
    redaction_enabled: bool = True,
    ctx: TenantJobContext,
    storage_manager: StorageManager,
    settings: Optional[WebServerSettings] = None,
    auth_db: Optional[AuthDatabase] = None,
    translator: Optional[Any] = None,
    custom_provider: Optional[Any] = None,
    event_cb: Optional[Callable[[PipelineProgressEvent], None]] = None,
    thread_registry: Optional[ThreadMonitorRegistry] = None,
    thread_record_id: Optional[str] = None,
    speed_mode: str = "balanced",
    tm_cache: Optional[TranslationMemoryCache] = None,
    controller: Optional[JobExecutionController] = None,
    max_workers: Optional[int] = None,
    preferred_output_format: str = "same_as_input",
    literary_polish_mode: str = "smart_flagged",
) -> Dict[str, Any]:
    """
    Runs the 4 sequential processing stages BEFORE export so the UI can pause and ask
    the user which export format and local book folder they want:
      1. Stage 1 of 4: OCR & Text Extraction (page-by-page)
      2. Stage 2 of 4: Language Conversion (page-by-page)
      3. Stage 3 of 4: Grammar Correction (page-by-page)
      4. Stage 4 of 4: Page Alignment (page-by-page layout/dimension verification)
    """
    cfg = settings or load_server_settings()
    norm_mode = (mode or "offline").strip().lower()
    if norm_mode not in ("offline", "online"):
        raise ValueError("Mode must be 'offline' or 'online'.")
    if norm_mode == "online" and custom_provider is None and not (api_key or "").strip():
        raise ValueError("An API key is required for Online mode.")

    def _emit(
        frac: float,
        msg: str,
        *,
        stage_num: int,
        completed: int = 0,
        total: int = 0,
        eta: float = 0.0,
        page_number: Optional[int] = None,
        original_text: Optional[str] = None,
        translated_text: Optional[str] = None,
        original_text_full: Optional[str] = None,
        translated_text_full: Optional[str] = None,
    ) -> None:
        if event_cb is not None:
            event_cb(
                PipelineProgressEvent(
                    kind="progress",
                    fraction=max(0.0, min(1.0, float(frac))),
                    message=msg,
                    stage_num=stage_num,
                    completed_pages=completed,
                    total_pages=total,
                    eta_seconds=eta,
                    page_number=page_number,
                    original_text=original_text,
                    translated_text=translated_text,
                    original_text_full=original_text_full,
                    translated_text_full=translated_text_full,
                )
            )

    job_recorded = False
    if auth_db is not None and ctx.job_id and ctx.user_id:
        auth_db.create_job(
            job_id=ctx.job_id,
            tenant_id=ctx.tenant_id,
            user_id=ctx.user_id,
            original_filename=original_filename or "document.pdf",
            source_lang=source_lang,
            target_lang=target_lang,
            mode=norm_mode,
            domain_profile=domain_profile,
        )
        job_recorded = True

    try:
        with tenant_job_scope(ctx):
            _emit(0.02, "Preparing uploaded document in isolated workspace...", stage_num=1)
            input_pdf_path = prepare_uploaded_pdf(
                file_bytes,
                original_filename,
                ctx=ctx,
                storage_manager=storage_manager,
                max_upload_mb=cfg.max_upload_mb,
            )
            doc_stem = sanitize_stem(Path(original_filename or "document").stem)
            clean_book_ctx = sanitize_stem(book_context or doc_stem)

            # Stage 1 of 4: OCR & Text Extraction (0.04 -> 0.25)
            _emit(0.04, "Stage 1 of 4: OCR & Text Extraction — starting...", stage_num=1)

            def _ocr_prog(page_dict: Dict[str, Any], completed: int, total: int, eta: float) -> None:
                pct = 0.04 + 0.21 * (completed / max(1, total))
                p_num = int(page_dict.get("page_number", completed))
                src_txt = page_dict.get("cleaned_text") or page_dict.get("text") or ""
                _emit(
                    pct,
                    f"Stage 1 of 4: OCR & Text Extraction — page {completed} of {total}",
                    stage_num=1,
                    completed=completed,
                    total=total,
                    eta=eta,
                    page_number=p_num,
                    original_text=_truncate_preview(src_txt),
                    original_text_full=src_txt,
                )

            ocr_res = run_ocr_job(
                pdf_path=str(input_pdf_path),
                target_lang=source_lang,
                dpi=cfg.ocr_dpi,
                max_workers=cfg.ocr_max_workers,
                tenant_context=ctx,
                storage_manager=storage_manager,
                progress_cb=_ocr_prog,
                cancel_check=(controller.is_cancelled_fn if controller is not None else None),
                pause_wait=(controller.wait_if_paused_or_cancelled if controller is not None else None),
            )
            if ocr_res.get("was_cancelled") or (controller is not None and controller.is_cancelled):
                raise JobCancelledByUser("Conversion stopped by user during Stage 1 OCR.")
            if not ocr_res.get("success") or not ocr_res.get("pages"):
                raise RuntimeError(ocr_res.get("error") or "OCR/extraction produced 0 pages.")

            total_pages = len(ocr_res["pages"])
            document_id: Optional[str] = None
            if auth_db is not None and ctx.user_id:
                document_id = auth_db.record_document(
                    tenant_id=ctx.tenant_id,
                    user_id=ctx.user_id,
                    original_filename=original_filename or "document.pdf",
                    sha256=hashlib.sha256(file_bytes).hexdigest(),
                    size_bytes=len(file_bytes),
                    page_count=total_pages,
                    storage_path=str(input_pdf_path),
                )

            # Stage 2 of 4: Language Conversion (0.25 -> 0.65)
            _emit(
                0.25,
                f"Stage 2 of 4: Language Conversion — page 0 of {total_pages}",
                stage_num=2,
                completed=0,
                total=total_pages,
            )

            def _trans_prog(page_dict: Dict[str, Any], completed: int, total: int, eta: float) -> None:
                pct = 0.25 + 0.40 * (completed / max(1, total))
                p_num = int(page_dict.get("page_number", completed))
                _orig_p2 = page_dict.get("original_text", "")
                _tran_p2 = page_dict.get("translated_text", "")
                _emit(
                    pct,
                    f"Stage 2 of 4: Language Conversion — page {completed} of {total}",
                    stage_num=2,
                    completed=completed,
                    total=total,
                    eta=eta,
                    page_number=p_num,
                    original_text=_truncate_preview(_orig_p2),
                    translated_text=_truncate_preview(_tran_p2),
                    original_text_full=_orig_p2,
                    translated_text_full=_tran_p2,
                )

            with indictrans2_inference_slot(
                job_id=ctx.job_id or doc_stem,
                tenant_id=ctx.tenant_id,
                registry=thread_registry,
                record_id=thread_record_id,
                stage_label=f"Stage 2 of 4: Translating ({source_lang} -> {target_lang})",
            ):
                trans_res = run_translation_job(
                    pages=ocr_res["pages"],
                    source_lang=source_lang,
                    target_lang=target_lang,
                    translator=translator,
                    doc_id=ctx.job_id or doc_stem,
                    pdf_path=str(input_pdf_path),
                    domain_profile=domain_profile,
                    resume_from_recovery=False,
                    tenant_context=ctx,
                    storage_manager=storage_manager,
                    progress_cb=_trans_prog,
                )
            translated_pages: List[Dict[str, Any]] = trans_res.get("translated_pages", [])

            # Stage 3 of 4: Grammar Correction (0.65 -> 0.85)
            _emit(
                0.65,
                f"Stage 3 of 4: Grammar Correction — page 0 of {len(translated_pages)}",
                stage_num=3,
                completed=0,
                total=len(translated_pages),
            )
            enh_counter = {"count": 0}

            def _enh_page_cb(page_res: Dict[str, Any]) -> None:
                enh_counter["count"] += 1
                completed = enh_counter["count"]
                total = max(1, len(translated_pages))
                pct = 0.65 + 0.20 * (completed / total)
                p_num = int(page_res.get("page_number", completed))
                best_txt = (
                    page_res.get("enhanced_translation")
                    if page_res.get("status") == "Done" and page_res.get("enhanced_translation")
                    else page_res.get("current_translation", "")
                )
                _src_p3 = page_res.get("source_text", "")
                _emit(
                    pct,
                    f"Stage 3 of 4: Grammar Correction — page {completed} of {total}",
                    stage_num=3,
                    completed=completed,
                    total=total,
                    page_number=p_num,
                    original_text=_truncate_preview(_src_p3),
                    translated_text=_truncate_preview(best_txt),
                    original_text_full=_src_p3,
                    translated_text_full=best_txt,
                )

            if norm_mode == "online":
                clean_provider = (provider_name or "openai").strip().lower()
                creds = {clean_provider: api_key.strip()} if (api_key or "").strip() else {}
                with request_credentials_scope(creds):
                    enh_res = run_book_enhancement_job(
                        pages_data=translated_pages,
                        mode="online",
                        scope="all",
                        provider_name=clean_provider,
                        model_name=(model_name or "").strip(),
                        doc_stem=doc_stem,
                        source_lang=source_lang,
                        target_lang=target_lang,
                        redaction_enabled=bool(redaction_enabled),
                        allow_online_ai=True,
                        custom_provider=custom_provider,
                        tenant_context=ctx,
                        storage_manager=storage_manager,
                        page_completed_cb=_enh_page_cb,
                    )
            else:
                enh_res = run_book_enhancement_job(
                    pages_data=translated_pages,
                    mode="offline",
                    scope="all",
                    strategy="rule_based",
                    doc_stem=doc_stem,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    allow_online_ai=False,
                    tenant_context=ctx,
                    storage_manager=storage_manager,
                    page_completed_cb=_enh_page_cb,
                )

            # Stage 4 of 4: Page Alignment & Layout Verification (0.85 -> 1.00)
            _emit(
                0.85,
                f"Stage 4 of 4: Page Alignment — page 0 of {len(translated_pages)}",
                stage_num=4,
                completed=0,
                total=len(translated_pages),
            )
            enhanced_by_page = enh_res.get("pages", {})
            export_pages_dict: Dict[str, Dict[str, Any]] = {}
            aligned_pages_summary: List[Dict[str, Any]] = []

            src_doc = pymupdf.open(str(input_pdf_path))
            try:
                src_page_count = len(src_doc)
                for idx, p in enumerate(translated_pages, start=1):
                    p_num = int(p.get("page_number", idx))
                    enh_p = enhanced_by_page.get(p_num) or {}
                    final_text = (
                        enh_p.get("enhanced_translation")
                        if enh_p.get("status") == "Done" and enh_p.get("enhanced_translation")
                        else p.get("translated_text", "")
                    )
                    orig_text = p.get("original_text") or enh_p.get("source_text") or ""
                    width_pt = 595.0
                    height_pt = 842.0
                    if 1 <= p_num <= src_page_count:
                        rect = src_doc[p_num - 1].rect
                        width_pt = round(float(rect.width), 1)
                        height_pt = round(float(rect.height), 1)

                    export_pages_dict[str(p_num)] = {
                        "page_number": p_num,
                        "translated_text": final_text,
                    }
                    aligned_pages_summary.append({
                        "page_number": p_num,
                        "original_text": orig_text,
                        "translated_text": final_text,
                        "width_pt": width_pt,
                        "height_pt": height_pt,
                        "aligned": True,
                    })
                    pct = 0.85 + 0.15 * (idx / max(1, len(translated_pages)))
                    _emit(
                        pct,
                        f"Stage 4 of 4: Page Alignment — page {idx} of {len(translated_pages)}",
                        stage_num=4,
                        completed=idx,
                        total=len(translated_pages),
                        page_number=p_num,
                        original_text=_truncate_preview(orig_text),
                        translated_text=_truncate_preview(final_text),
                        original_text_full=orig_text,
                        translated_text_full=final_text,
                    )
            finally:
                src_doc.close()

            return {
                "job_id": ctx.job_id,
                "tenant_id": ctx.tenant_id,
                "user_id": ctx.user_id,
                "document_id": document_id,
                "input_pdf_path": str(input_pdf_path),
                "original_filename": original_filename,
                "doc_stem": doc_stem,
                "book_context": clean_book_ctx,
                "source_lang": source_lang,
                "target_lang": target_lang,
                "mode": norm_mode,
                "page_count": len(translated_pages),
                "ocr_pages": ocr_res.get("ocr_pages", 0),
                "direct_pages": ocr_res.get("direct_pages", 0),
                "export_pages_dict": export_pages_dict,
                "pages": aligned_pages_summary,
            }
    except Exception as exc:
        if job_recorded and auth_db is not None and ctx.job_id:
            auth_db.fail_job(job_id=ctx.job_id, tenant_id=ctx.tenant_id, error_message=str(exc))
        raise


def stream_processing_events(
    *,
    poll_interval: float = 0.4,
    thread_registry: Optional[ThreadMonitorRegistry] = None,
    **kwargs: Any,
) -> Iterator[PipelineProgressEvent]:
    """Runs `run_processing_stages` in a monitored daemon thread and yields events on the main thread."""
    ev_queue: "queue.Queue[PipelineProgressEvent]" = queue.Queue()
    reg = thread_registry if thread_registry is not None else get_default_thread_registry()
    ctx_arg: Optional[TenantJobContext] = kwargs.get("ctx")
    auth_db_arg = kwargs.get("auth_db")
    rec_id = reg.register_thread(
        job_id=(ctx_arg.job_id if ctx_arg else "") or "processing_stages",
        tenant_id=(ctx_arg.tenant_id if ctx_arg else ""),
        user_id=(ctx_arg.user_id if ctx_arg else ""),
        task_type="processing_stages",
        stage="Queued",
        status="queued",
        thread_name="localai-web-stages",
    )

    def _event_sink(ev: PipelineProgressEvent) -> None:
        if ev.kind == "progress":
            reg.update_thread(rec_id, status="running", stage=ev.message)
        ev_queue.put(ev)

    def _worker() -> None:
        cur_t = threading.current_thread()
        reg.update_thread(rec_id, status="running", stage="Starting 4-stage pipeline", thread_id=cur_t.ident, thread_name=cur_t.name)
        try:
            bundle = run_processing_stages(
                event_cb=_event_sink,
                thread_registry=reg,
                thread_record_id=rec_id,
                **kwargs,
            )
            reg.complete_thread(rec_id, stage="Completed 4 stages", auth_db=auth_db_arg)
            ev_queue.put(
                PipelineProgressEvent(
                    kind="done",
                    fraction=1.0,
                    message="All 4 stages complete! Choose your export format below.",
                    stage_num=4,
                    result=bundle,
                )
            )
        except Exception as exc:
            reg.fail_thread(rec_id, exc, auth_db=auth_db_arg)
            ev_queue.put(PipelineProgressEvent(kind="error", message=sanitize_error_message(exc), error=exc))

    thread = threading.Thread(target=_worker, name="localai-web-stages", daemon=True)
    thread.start()

    last_fraction = 0.0
    last_message = "Starting isolated job..."
    last_stage = 1
    try:
        while True:
            try:
                ev = ev_queue.get(timeout=max(0.05, float(poll_interval)))
            except queue.Empty:
                if not thread.is_alive() and ev_queue.empty():
                    break
                yield PipelineProgressEvent(
                    kind="heartbeat",
                    fraction=last_fraction,
                    message=last_message,
                    stage_num=last_stage,
                )
                continue

            if ev.kind == "progress":
                last_fraction = ev.fraction
                last_message = ev.message
                last_stage = ev.stage_num
            yield ev
            if ev.kind in ("done", "error"):
                break
    finally:
        thread.join(timeout=2.0)


def export_processed_document(
    processed_bundle: Dict[str, Any],
    *,
    export_format: str = "pdf",
    save_to_book_folder: bool = False,
    book_context: str = "",
    ctx: TenantJobContext,
    storage_manager: StorageManager,
    auth_db: Optional[AuthDatabase] = None,
    progress_cb: Optional[Callable[[int, int, float], None]] = None,
) -> Dict[str, Any]:
    """
    Exports an already-processed document bundle to PDF, TXT, or Both — without
    re-running OCR, translation, or grammar correction — and optionally stores a copy
    inside the tenant's isolated local book folder (`tenants/<tenant_id>/books/<book_context>/`).
    """
    fmt = (export_format or "pdf").strip().lower()
    if fmt not in ("pdf", "txt", "both"):
        raise ValueError("Export format must be 'pdf', 'txt', or 'both'.")

    doc_stem = sanitize_stem(processed_bundle.get("doc_stem") or "document")
    target_lang = processed_bundle.get("target_lang") or "hin"
    clean_book_folder = sanitize_stem(book_context or processed_bundle.get("book_context") or doc_stem)
    export_pages_dict = processed_bundle["export_pages_dict"]
    input_pdf_path = processed_bundle["input_pdf_path"]

    artifacts: Dict[str, Dict[str, Any]] = {}
    saved_book_paths: List[str] = []

    with tenant_job_scope(ctx):
        books_root = resolve_within(storage_manager.get_tenant_root(ctx), "books", clean_book_folder)
        if save_to_book_folder:
            books_root.mkdir(parents=True, exist_ok=True)

        primary_export_filename = ""
        primary_export_path = ""

        if fmt in ("pdf", "both"):
            pdf_name = f"{doc_stem}_{target_lang}.pdf"
            pdf_path = storage_manager.allocate_export_path(pdf_name, context=ctx)
            run_pdf_export_job(
                source_pdf_path=str(input_pdf_path),
                output_pdf_path=str(pdf_path),
                checkpoint_data={"pages": export_pages_dict},
                target_lang=target_lang,
                progress_cb=progress_cb,
            )
            pdf_bytes = pdf_path.read_bytes()
            artifacts["pdf"] = {
                "filename": pdf_name,
                "path": str(pdf_path),
                "bytes": pdf_bytes,
                "mime": "application/pdf",
            }
            primary_export_filename = pdf_name
            primary_export_path = str(pdf_path)

            if save_to_book_folder:
                book_pdf_path = resolve_within(books_root, pdf_name)
                atomic_write_bytes(book_pdf_path, pdf_bytes)
                saved_book_paths.append(str(book_pdf_path))

        if fmt in ("txt", "both"):
            txt_name = f"{doc_stem}_{target_lang}.txt"
            txt_path = storage_manager.allocate_export_path(txt_name, context=ctx)
            ordered_nums = sorted(int(k) for k in export_pages_dict.keys())
            combined_txt = "\n\n".join(
                f"=== Page {n} ===\n{export_pages_dict[str(n)].get('translated_text', '')}"
                for n in ordered_nums
            )
            txt_res = export_to_txt(combined_txt, txt_path, overwrite=True)
            if not txt_res.get("success"):
                raise RuntimeError(txt_res.get("error") or "TXT export failed.")
            txt_bytes = txt_path.read_bytes()
            artifacts["txt"] = {
                "filename": txt_name,
                "path": str(txt_path),
                "bytes": txt_bytes,
                "mime": "text/plain; charset=utf-8",
            }
            if not primary_export_filename:
                primary_export_filename = txt_name
                primary_export_path = str(txt_path)

            if save_to_book_folder:
                book_txt_path = resolve_within(books_root, txt_name)
                atomic_write_bytes(book_txt_path, txt_bytes)
                saved_book_paths.append(str(book_txt_path))

        if auth_db is not None and ctx.job_id:
            auth_db.complete_job(
                job_id=ctx.job_id,
                tenant_id=ctx.tenant_id,
                document_id=processed_bundle.get("document_id"),
                page_count=processed_bundle.get("page_count", len(export_pages_dict)),
                ocr_pages=processed_bundle.get("ocr_pages", 0),
                direct_pages=processed_bundle.get("direct_pages", 0),
                export_filename=primary_export_filename,
                export_path=primary_export_path,
            )

        return {
            "job_id": ctx.job_id,
            "tenant_id": ctx.tenant_id,
            "export_format": fmt,
            "book_context": clean_book_folder,
            "artifacts": artifacts,
            "saved_book_paths": saved_book_paths,
            "page_count": processed_bundle.get("page_count", len(export_pages_dict)),
            "source_lang": processed_bundle.get("source_lang"),
            "target_lang": target_lang,
            "mode": processed_bundle.get("mode"),
        }


def list_saved_book_files(ctx: TenantJobContext, storage_manager: StorageManager) -> Dict[str, List[Path]]:
    """Lists saved files grouped by book context folder (including per-language subfolders) strictly inside tenant root."""
    books_base = resolve_within(storage_manager.get_tenant_root(ctx), "books")
    if not books_base.is_dir():
        return {}
    grouped: Dict[str, List[Path]] = {}
    for folder in sorted(books_base.iterdir()):
        if folder.is_dir():
            files = sorted(
                f for f in folder.rglob("*")
                if f.is_file() and not any(part.startswith(".") for part in f.relative_to(folder).parts)
            )
            if files:
                grouped[folder.name] = files
    return grouped


_TARGET_SCRIPT_RANGES: Dict[str, Tuple[int, int]] = {
    "hin": (0x0900, 0x097F),
    "mar": (0x0900, 0x097F),
    "san": (0x0900, 0x097F),
    "nep": (0x0900, 0x097F),
    "mai": (0x0900, 0x097F),
    "kok": (0x0900, 0x097F),
    "doi": (0x0900, 0x097F),
    "brx": (0x0900, 0x097F),
    "ben": (0x0980, 0x09FF),
    "asm": (0x0980, 0x09FF),
    "mni": (0x0980, 0x09FF),
    "pan": (0x0A00, 0x0A7F),
    "guj": (0x0A80, 0x0AFF),
    "ori": (0x0B00, 0x0B7F),
    "tam": (0x0B80, 0x0BFF),
    "tel": (0x0C00, 0x0C7F),
    "kan": (0x0C80, 0x0CFF),
    "mal": (0x0D00, 0x0D7F),
    "urd": (0x0600, 0x06FF),
    "kas": (0x0600, 0x06FF),
    "snd": (0x0600, 0x06FF),
}


def _text_matches_target_script(text: str, target_lang: str) -> bool:
    """
    Strict target-script purity guard against BOTH 100% wrong-language contamination
    (e.g. Hindi Devanagari stored under Tamil) AND mixed-language contamination
    (e.g. Hindi + Tamil mixed in the same page or region).
    """
    from translation.script_guard import is_target_script_clean

    return is_target_script_clean(text, target_lang, max_foreign_ratio=0.15)


def uses_cloud_translation(
    filename: str,
    *,
    mode: str = "offline",
    literary_polish_mode: Any = "",
    quality_mode: str = "",
    custom_provider: Optional[Any] = None,
    force_ephemeral_gpu: bool = False,
) -> bool:
    """
    True when the book is translated by cloud AI within its cost limit instead of on an H100, whose
    start-up alone uses most of that limit. Office and web formats still need the region translator.
    """
    wants_publisher = (
        str(literary_polish_mode or "").strip().lower() == "publisher_transcreation"
        or str(quality_mode or "").strip().lower() == "publisher_human"
    )
    return (
        wants_publisher
        and (mode or "offline").strip().lower() == "offline"
        and custom_provider is None
        and not force_ephemeral_gpu
        and Path(filename or "document.pdf").suffix.lower() in (".pdf", ".png", ".jpg", ".jpeg")
        and cloud_translation_ready()
    )


def normalize_hydrated_multi_bundle(
    *,
    original_filename: str,
    source_lang: str,
    languages: Dict[str, Dict[str, Any]],
    book_context: str = "",
    released_languages: Optional[Dict[str, Any]] = None,
    books_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Canonicalizes any hydrated/partial `multi_bundle` so Step 3 (`First-Time-Right Certification,
    Exact Download & Review`) and Step 4 (`Save & Publish`) always have `page_count`, `doc_stem`,
    `book_context`, `target_langs`, and on-disk `exact_copy_artifact` references.
    """
    clean_fn = str(original_filename or "document.pdf").strip() or "document.pdf"
    doc_stem = sanitize_stem(Path(clean_fn).stem or "document", default="document")
    first_lb = next(iter(languages.values()), {}) if languages else {}
    clean_bctx = sanitize_stem(
        str(book_context or first_lb.get("book_context") or doc_stem),
        default="my_book",
    )
    page_count = max(
        [int(lb.get("page_count") or len(lb.get("pages") or [])) for lb in languages.values()] + [0]
    )
    mime_by_ext = {
        ".pdf": "application/pdf",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".epub": "application/epub+zip",
        ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        ".html": "text/html",
    }
    norm_langs: Dict[str, Dict[str, Any]] = {}
    exact_artifacts: Dict[str, Dict[str, Any]] = {}
    rel_map = released_languages if isinstance(released_languages, dict) else {}

    for lg_raw, lb_in in (languages or {}).items():
        lg = str(lg_raw or "").strip().lower()
        if not lg or not isinstance(lb_in, dict):
            continue
        lb = dict(lb_in)
        lb.setdefault("original_filename", clean_fn)
        lb.setdefault("doc_stem", doc_stem)
        lb.setdefault("book_context", clean_bctx)
        lb.setdefault("source_lang", str(source_lang or "eng"))
        lb.setdefault("target_lang", lg)
        lb.setdefault("page_count", int(len(lb.get("pages") or []) or page_count))

        if not isinstance(lb.get("exact_copy_artifact"), dict):
            cand_path: Optional[Path] = None
            rel_entry = rel_map.get(lg)
            if isinstance(rel_entry, dict) and rel_entry.get("path"):
                rp = Path(str(rel_entry["path"]))
                if rp.is_file() and rp.stat().st_size > 0:
                    cand_path = rp
            if cand_path is None and books_root is not None:
                try:
                    lg_dir = resolve_within(Path(books_root), clean_bctx, lg)
                    if lg_dir.is_dir():
                        primary_files = sorted(
                            (
                                fp for fp in lg_dir.iterdir()
                                if fp.is_file()
                                and fp.suffix.lower() in mime_by_ext
                                and fp.stat().st_size > 0
                            ),
                            key=lambda p: (0 if p.suffix.lower() == ".pdf" else 1, -p.stat().st_mtime),
                        )
                        if primary_files:
                            cand_path = primary_files[0]
                except Exception:
                    cand_path = None
            if cand_path is not None:
                ext = cand_path.suffix.lower()
                lb["exact_copy_artifact"] = {
                    "path": str(cand_path),
                    "filename": cand_path.name,
                    "mime": mime_by_ext.get(ext, "application/octet-stream"),
                    "format_ext": ext,
                    "preserved_images": int(lb.get("preserved_images", 0)),
                    "collision_count": int(lb.get("collision_count", 0)),
                }

        if isinstance(lb.get("exact_copy_artifact"), dict):
            exact_artifacts[lg] = lb["exact_copy_artifact"]
            # Completed 5-stage Translate & Convert books already executed Translation, Grammar,
            # Exact Alignment, Literary Polish, and Book Library Save — reflect that in Studio!
            lb.setdefault("step_translation_checked", True)
            lb.setdefault("step_grammar_checked", True)
            lb.setdefault("step_aligned_to_input", True)
            lb.setdefault("step_human_polished", not open_page_numbers(lb.get("pages") or []))
            lb.setdefault("proofreading_complete", True)
            for _pg_h in (lb.get("pages") or []):
                if isinstance(_pg_h, dict) and str(_pg_h.get("translated_text") or "").strip():
                    _pg_h.setdefault("approved", True)
        norm_langs[lg] = lb

    return {
        "original_filename": clean_fn,
        "doc_stem": doc_stem,
        "book_context": clean_bctx,
        "source_lang": str(source_lang or "eng"),
        "target_langs": list(norm_langs.keys()),
        "page_count": page_count,
        "languages": norm_langs,
        "exact_artifacts": exact_artifacts,
    }


def _resolve_exact_artifact_bytes(eart: Optional[Dict[str, Any]]) -> Tuple[bytes, str]:
    """
    Returns verified downloadable bytes for an exact-copy artifact, falling back to
    the persisted disk path if in-memory bytes are empty/evicted.
    Returns `(bytes, error_reason)`.
    """
    if not isinstance(eart, dict):
        return b"", "Artifact metadata unavailable."
    raw = eart.get("bytes")
    ext = str(eart.get("format_ext") or Path(str(eart.get("filename") or "")).suffix or "").lower()
    if isinstance(raw, (bytes, bytearray)) and len(raw) > 0:
        b_out = bytes(raw)
        if ext != ".pdf" or b_out[:4] == b"%PDF":
            return b_out, ""
    disk_p = str(eart.get("path") or "").strip()
    if disk_p:
        try:
            p_obj = Path(disk_p)
            if p_obj.is_file() and p_obj.stat().st_size > 0:
                b_disk = p_obj.read_bytes()
                if ext != ".pdf" or b_disk[:4] == b"%PDF":
                    eart["bytes"] = b_disk
                    return b_disk, ""
        except Exception as _read_exc:
            return b"", f"Could not read output file from disk: {sanitize_error_message(_read_exc)}"
    return b"", "Output file bytes missing or unreadable on disk — open Book Library to rebuild."


def _has_do_fleet_token() -> bool:
    """True when the vault holds a DigitalOcean token usable for H100 bursts."""
    try:
        from services.runtime_secrets import get_runtime_secrets_service

        rec = get_runtime_secrets_service().vault.get_internal_record("do_personal_access_token") or {}
    except Exception as _tok_exc:
        from services.runtime_incident_store import record_runtime_incident

        record_runtime_incident("web_app", "has_do_fleet_token", _tok_exc, severity="debug")
        return False
    return str(rec.get("value") or "").strip().startswith("dop_v1_")


def run_multilang_processing_stages(
    *,
    file_bytes: bytes,
    original_filename: str,
    source_lang: str,
    target_langs: List[str],
    mode: str = "offline",
    domain_profile: str = DEFAULT_DOMAIN_PROFILE,
    book_context: str = "",
    provider_name: str = "openai",
    model_name: str = "",
    api_key: str = "",
    redaction_enabled: bool = True,
    ctx: TenantJobContext,
    storage_manager: StorageManager,
    settings: Optional[WebServerSettings] = None,
    auth_db: Optional[AuthDatabase] = None,
    translator: Optional[Any] = None,
    custom_provider: Optional[Any] = None,
    event_cb: Optional[Callable[[PipelineProgressEvent], None]] = None,
    thread_registry: Optional[ThreadMonitorRegistry] = None,
    thread_record_id: Optional[str] = None,
    speed_mode: str = "balanced",
    tm_cache: Optional[TranslationMemoryCache] = None,
    controller: Optional[JobExecutionController] = None,
    max_workers: Optional[int] = None,
    preferred_output_format: str = "same_as_input",
    literary_polish_mode: str = "smart_flagged",
    translate_images: bool = False,
    quality_mode: str = "balanced_1b",
    tone_profile: str = "natural_book",
    precompleted_pages_by_lang: Optional[Dict[str, Dict[int, str]]] = None,
    page_number_map: Optional[Dict[int, int]] = None,
    selected_model_id: str = "indictrans2_1b",
    force_ephemeral_gpu: bool = False,
    gpu_tuning_overrides: Optional[Dict[str, Any]] = None,
    existing_gpu_lease: Optional[Any] = None,
    frontier_literary_model: str = "",
    finished_book: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Phase 6 Multi-Format & Multi-Language Sequential 5-Stage Runner:
      Stage 1 of 5: Parse / OCR & Text Extraction (executed ONCE and reused across all target languages)
      Stage 2 of 5: Language Conversion (local IndicTrans2)
      Stage 3 of 5: Grammar Check (rule-based + optional AI)
      Stage 4 of 5: Formatting & Page Alignment
      Stage 5 of 5: Editing Suggestions & Better Word Choices

    `finished_book` (see `services.batch_book_run.finished_book`) holds the text and translations of a book
    that a batch already translated. It is then only checked, printed and saved.
    """
    cfg = settings or load_server_settings()
    norm_mode = (mode or "offline").strip().lower()
    if norm_mode not in ("offline", "online"):
        raise ValueError("Mode must be 'offline' or 'online'.")
    if norm_mode == "online" and custom_provider is None and not (api_key or "").strip():
        raise ValueError("An API key is required for Online mode.")

    clean_targets: List[str] = []
    for tl in target_langs or []:
        c = (tl or "").strip().lower()
        if c in SUPPORTED_LANGUAGES and c not in clean_targets:
            clean_targets.append(c)
    if not clean_targets:
        raise ValueError("Please select at least one valid target language.")

    if len(file_bytes) > cfg.max_upload_mb * 1024 * 1024:
        raise ValueError(f"Uploaded file exceeds the {cfg.max_upload_mb} MB limit.")

    total_langs = len(clean_targets)
    doc_stem = sanitize_stem(Path(original_filename or "document").stem)
    clean_book_ctx = sanitize_stem(book_context or doc_stem)
    ext = Path(original_filename or "document.pdf").suffix.lower()

    safe_parallel_workers = compute_safe_worker_count(max_workers, stage="grammar")

    def _check_ctrl() -> None:
        if controller is not None and not controller.wait_if_paused_or_cancelled():
            raise JobCancelledByUser("Conversion stopped by user.")

    def _style_guide_path(target: str) -> Path:
        """Next to the finished book, so that continuing or repeating it keeps the same names and tone."""
        folder = resolve_within(storage_manager.get_tenant_root(ctx), "books", clean_book_ctx, target)
        return folder / "style_guide.json"

    def _emit(
        frac: float,
        msg: str,
        *,
        stage_num: int,
        completed: int = 0,
        total: int = 0,
        eta: float = 0.0,
        page_number: Optional[int] = None,
        original_text: Optional[str] = None,
        translated_text: Optional[str] = None,
        original_text_full: Optional[str] = None,
        translated_text_full: Optional[str] = None,
        grammar_report: Optional[Dict[str, Any]] = None,
        stage_elapsed_ms: Optional[float] = None,
        worker_count: Optional[int] = None,
    ) -> None:
        if event_cb is not None:
            event_cb(
                PipelineProgressEvent(
                    kind="progress",
                    fraction=max(0.0, min(1.0, float(frac))),
                    message=msg,
                    stage_num=stage_num,
                    stage_total=5,
                    completed_pages=completed,
                    total_pages=total,
                    eta_seconds=eta,
                    page_number=page_number,
                    original_text=original_text,
                    translated_text=translated_text,
                    original_text_full=original_text_full,
                    translated_text_full=translated_text_full,
                    grammar_report=grammar_report,
                    stage_elapsed_ms=stage_elapsed_ms,
                    worker_count=worker_count if worker_count is not None else safe_parallel_workers,
                )
            )

    from services.gpu_ephemeral_orchestrator import (
        ephemeral_gpu_setup_problem,
        run_ephemeral_gpu_translation_job,
        should_bypass_ephemeral_gpu,
    )
    from services.gpu_stage_profiler import GpuStageProfiler

    # ---- Commit C: Controller Hub Ephemeral H100 Dispatch (with <=2-page CPU Bypass) ----
    _quick_pages = 0
    if norm_mode == "offline" and custom_provider is None:
        try:
            if ext == ".pdf" and file_bytes[:8].startswith(b"%PDF-"):
                _qdoc = pymupdf.open(stream=file_bytes, filetype="pdf")
                try:
                    _quick_pages = len(_qdoc)
                finally:
                    _qdoc.close()
            elif ext in (".png", ".jpg", ".jpeg"):
                _quick_pages = 1
            else:
                _quick_pages = len(parse_document_to_pages(file_bytes, original_filename, prefer_docling=False).get("pages") or [])
        except Exception:
            _quick_pages = 0

    _bypass_gpu, _dispatch_route = should_bypass_ephemeral_gpu(
        total_pages=_quick_pages,
        force_gpu=bool(force_ephemeral_gpu),
    )
    use_cloud_translation = finished_book is not None or uses_cloud_translation(
        original_filename,
        mode=norm_mode,
        literary_polish_mode=literary_polish_mode,
        quality_mode=quality_mode,
        custom_provider=custom_provider,
        force_ephemeral_gpu=bool(force_ephemeral_gpu),
    )
    if use_cloud_translation:
        _bypass_gpu = True
        _dispatch_route = "cloud_translation" if finished_book is None else H100_BATCH_JOB_TYPE
    _do_pat_for_burst = ""
    _node1_id_for_burst = os.environ.get("LOCALAI_NODE1_DROPLET_ID", "").strip()
    if not _bypass_gpu and norm_mode == "offline" and custom_provider is None:
        try:
            from services.runtime_secrets import get_runtime_secrets_service as _get_rts_gpu
            _pat_rec_g = _get_rts_gpu().vault.get_internal_record("do_personal_access_token") or {}
            _cand_pat = str(_pat_rec_g.get("value") or "").strip()
            if _cand_pat.startswith("dop_v1_") and _node1_id_for_burst.isdigit():
                _do_pat_for_burst = _cand_pat
        except Exception:
            _do_pat_for_burst = ""

    if not _bypass_gpu and _do_pat_for_burst:
        if existing_gpu_lease is None:
            _gpu_problem = ephemeral_gpu_setup_problem(
                total_pages=_quick_pages,
                has_do_token=lambda: True,
                force_gpu=bool(force_ephemeral_gpu),
            )
            if _gpu_problem:
                raise ValueError(_gpu_problem)
        with tenant_job_scope(ctx):
            _burst_t0 = time.perf_counter()
            if ext in (".pdf", ".png", ".jpg", ".jpeg"):
                _local_ref_pdf = prepare_uploaded_pdf(
                    file_bytes,
                    original_filename,
                    ctx=ctx,
                    storage_manager=storage_manager,
                    max_upload_mb=cfg.max_upload_mb,
                )
            else:
                _parsed_ref = parse_document_to_pages(file_bytes, original_filename, prefer_docling=False)
                _alloc_ref = storage_manager.allocate_upload_path(f"{doc_stem}.pdf", context=ctx)
                _local_ref_pdf = synthesize_reference_pdf_from_pages(_parsed_ref["pages"], _alloc_ref)

            _doc_id_burst: Optional[str] = None
            if auth_db is not None and ctx.user_id:
                _doc_id_burst = auth_db.record_document(
                    tenant_id=ctx.tenant_id,
                    user_id=ctx.user_id,
                    original_filename=original_filename or "document.pdf",
                    sha256=hashlib.sha256(file_bytes).hexdigest(),
                    size_bytes=len(file_bytes),
                    page_count=max(1, _quick_pages),
                    storage_path=str(_local_ref_pdf),
                )
                for _tl_b in clean_targets:
                    _ljid_b = ctx.job_id if total_langs == 1 else f"{ctx.job_id[:48]}_{_tl_b}"
                    auth_db.create_job(
                        job_id=_ljid_b,
                        tenant_id=ctx.tenant_id,
                        user_id=ctx.user_id,
                        document_id=_doc_id_burst,
                        original_filename=original_filename or "document.pdf",
                        source_lang=source_lang,
                        target_lang=_tl_b,
                        mode=norm_mode,
                        domain_profile=domain_profile,
                    )

            def _on_gpu_burst_progress(p_info: Dict[str, Any]) -> None:
                _g_pct = float(p_info.get("gpu_util_pct") or 0.0)
                _g_mem = float(p_info.get("gpu_mem_used_mb") or 0.0)
                _gpu_tag = f" [H100 GPU {int(_g_pct)}% · {int(_g_mem)} MiB]" if (_g_pct > 0 or _g_mem > 0) else ""
                _emit(
                    float(p_info.get("fraction") or 0.02),
                    f"{p_info.get('message') or 'Running on Ephemeral H100...'}{_gpu_tag}",
                    stage_num=int(p_info.get("stage_num") or 1),
                    completed=int(p_info.get("completed_pages") or 0),
                    total=int(p_info.get("total_pages") or _quick_pages),
                )

            from services.terminology_store import get_terminology_store as _get_ts_b

            _ts_b = _get_ts_b(storage_manager.base_dir / "book_terminology.db")
            with pymupdf.open(str(_local_ref_pdf)) as _src_doc_b:
                _src_text_b = "\n".join(_src_page.get_text() for _src_page in _src_doc_b)
            # Finds the glossary of an earlier edition, also when the file has another name.
            _ts_b.remember_book(tenant_id=ctx.tenant_id, book_context=clean_book_ctx, source_text=_src_text_b)
            _terms_b = {
                _tl_b: _ts_b.export_approved_glossary(
                    tenant_id=ctx.tenant_id, book_context=clean_book_ctx, source_lang=source_lang, target_lang=_tl_b
                )
                for _tl_b in clean_targets
            }
            _burst_handoff = run_ephemeral_gpu_translation_job(
                file_bytes=file_bytes,
                original_filename=original_filename or "document.pdf",
                source_lang=source_lang,
                target_langs=clean_targets,
                domain_profile=domain_profile,
                book_context=clean_book_ctx,
                ctx=ctx,
                storage_manager=storage_manager,
                repo_root=PROJECT_ROOT,
                api_token=_do_pat_for_burst,
                node1_droplet_id=_node1_id_for_burst,
                speed_mode=speed_mode,
                quality_mode=quality_mode,
                tone_profile=tone_profile,
                literary_polish_mode=literary_polish_mode,
                preferred_output_format=preferred_output_format,
                translate_images=bool(translate_images),
                selected_model_id=str(selected_model_id or "indictrans2_1b"),
                page_number_map=page_number_map,
                total_pages_hint=_quick_pages,
                tuning_overrides=gpu_tuning_overrides,
                progress_cb=_on_gpu_burst_progress,
                cancel_check=(controller.is_cancelled_fn if controller is not None else None),
                existing_lease=existing_gpu_lease,
                approved_terms=_terms_b,
            )

            _gpu_seconds = time.perf_counter() - _burst_t0
            _mf_b = _burst_handoff["manifest"]
            _prom_b = _burst_handoff["promoted_languages"]
            _tot_pg_b = int(_mf_b.get("page_count") or _quick_pages or 1)
            _ocr_pg_b = int(_mf_b.get("ocr_pages") or 0)
            _dir_pg_b = int(_mf_b.get("direct_pages") or _tot_pg_b)
            _langs_out_b: Dict[str, Dict[str, Any]] = {}

            for _tl_b in clean_targets:
                _ljid_b = ctx.job_id if total_langs == 1 else f"{ctx.job_id[:48]}_{_tl_b}"
                _lrec = _prom_b.get(_tl_b) or {}
                _ed_pl = _lrec.get("editable_payload") or {}
                _pgs_b = list(_ed_pl.get("pages") or [])
                _deliv_p = str(_lrec.get("deliverable_path") or "")
                _deliv_fn = str(_lrec.get("deliverable_filename") or "")
                _deliv_meta = _lrec.get("deliverable_meta") or {}
                _draft_p = str(_lrec.get("editable_draft_path") or "")
                # Zero-H100-Waste Post-Handoff Literary Transcreation (runs on Node 1 CPU after H100 destroys at $0/hr)
                _want_pub_trans = (
                    str(literary_polish_mode or "").strip().lower() == "publisher_transcreation"
                    or str(quality_mode or "").strip().lower() == "publisher_human"
                )
                _pdf_rebuilt_b = False
                if _want_pub_trans and _pgs_b:
                    _pt_res = None
                    _texts_in_pdf = [str(_p_b.get("translated_text") or "") for _p_b in _pgs_b]
                    try:
                        # Without this the screen keeps showing the last H100 message while the server works.
                        _emit(0.97, f"GPU finished and released. Running AI polish of the {SUPPORTED_LANGUAGES[_tl_b].name} book on the server...", stage_num=5)
                        from services.gpu_ephemeral_orchestrator import H100_HOURLY_USD_ESTIMATE
                        from services.publishing_pipeline import apply_polish_result_to_payload as _apply_polish_result
                        _fr_model = str(frontier_literary_model or "").strip() or DEFAULT_FRONTIER_LITERARY_MODEL
                        # A scan has no text before the GPU has read it.
                        _ts_b.remember_book(
                            tenant_id=ctx.tenant_id,
                            book_context=clean_book_ctx,
                            source_text="\n".join(str(_p_b.get("original_text") or "") for _p_b in _pgs_b),
                        )
                        _gloss_b = _ts_b.export_approved_glossary(
                            tenant_id=ctx.tenant_id,
                            book_context=clean_book_ctx,
                            source_lang=source_lang,
                            target_lang=_tl_b,
                        )
                        _pt_res = translate_book_within_budget(
                            _pgs_b,
                            source_lang=source_lang,
                            target_lang=_tl_b,
                            budget=BookBudget.for_pages(
                                len(_pgs_b), already_spent_usd=_gpu_seconds / 3600.0 * H100_HOURLY_USD_ESTIMATE / total_langs
                            ),
                            stronger_model=_fr_model,
                            domain_profile=domain_profile,
                            glossary=_gloss_b,
                            check_cancelled=_check_ctrl,
                            guide_path=_style_guide_path(_tl_b),
                        )
                        _pgs_b = list(_pt_res.get("pages") or _pgs_b)
                        # The worker scored the draft before this polish ran, so its summary is out of date.
                        _apply_polish_result(_ed_pl, _pt_res)
                        if _draft_p and Path(_draft_p).is_file():
                            import json as _json_pt
                            atomic_write_bytes(
                                Path(_draft_p),
                                _json_pt.dumps(_ed_pl, ensure_ascii=False, indent=2).encode("utf-8"),
                            )
                        # The GPU server's PDF stays when the polish changed nothing.
                        if _deliv_p and _texts_in_pdf != [str(_p_b.get("translated_text") or "") for _p_b in _pgs_b]:
                            _emit(
                                0.98,
                                f"Building the final {SUPPORTED_LANGUAGES[_tl_b].name} PDF on the server ({len(_pgs_b)} pages)...",
                                stage_num=5,
                            )
                            _rb_art = render_job_final_pdf_from_pages(
                                {
                                    "original_filename": original_filename or "document.pdf",
                                    "source_lang": source_lang,
                                    "input_payload_path": str(_local_ref_pdf) if _local_ref_pdf else "",
                                },
                                _pgs_b,
                                target_lang=_tl_b,
                                tenant_id=ctx.tenant_id,
                                book_title=clean_book_ctx.replace("_", " "),
                                translate_images=bool(translate_images),
                            )
                            if _rb_art and _rb_art.get("bytes"):
                                atomic_write_bytes(Path(_deliv_p), bytes(_rb_art["bytes"]))
                                # What the worker reported describes the PDF that was just replaced.
                                _deliv_meta = {
                                    **_deliv_meta,
                                    **{
                                        k: _rb_art.get(k)
                                        for k in (
                                            "truncated_pages", "missing_text_pages", "very_small_type_pages",
                                            "table_mismatch_pages", "truncation_warning",
                                        )
                                    },
                                }
                                _pdf_rebuilt_b = True
                    except JobCancelledByUser:
                        raise
                    except Exception as _pt_exc:
                        if _pt_res is None:
                            for _pg_b in _pgs_b:
                                mark_not_polished(_pg_b)
                        from services.runtime_incident_store import record_runtime_incident as _rec_pt
                        _rec_pt("web_app", "post_handoff_publisher_transcreation", _pt_exc, context=f"{ctx.job_id}:{_tl_b}", severity="warning")
                mark_pdf_problems(_pgs_b, _deliv_meta)
                _record_pdf_state_in_draft(_draft_p, _deliv_meta)
                _deliv_bytes = Path(_deliv_p).read_bytes() if _deliv_p and Path(_deliv_p).is_file() else b""
                _trunc_b = list(
                    (_deliv_meta.get("truncated_pages") or [])
                    if _pdf_rebuilt_b
                    else (_deliv_meta.get("truncated_pages") or _lrec.get("truncated_pages") or [])
                )
                _trunc_w_b = str(_deliv_meta.get("truncation_warning") or "")

                _exact_art_b = {
                    "filename": _deliv_fn,
                    "path": _deliv_p,
                    "bytes": _deliv_bytes,
                    "mime": _deliv_meta.get("mime", "application/pdf"),
                    "format_ext": _deliv_meta.get("format_ext", ".pdf"),
                    "preserved_images": int(_deliv_meta.get("preserved_images", 0)),
                    "collision_count": 0,
                    "preserved_original_format": True,
                    "translated_images_count": int(_deliv_meta.get("translated_images_count", 0)),
                    "translated_image_labels_count": int(_deliv_meta.get("translated_image_labels_count", 0)),
                    "truncated_pages": _trunc_b,
                    "truncation_warning": _trunc_w_b,
                } if _deliv_p else None

                try:
                    from datetime import datetime as _dt_rb, timezone as _tz_rb
                    get_default_background_job_runner().record_released_language(
                        ctx.tenant_id,
                        ctx.job_id,
                        _tl_b,
                        {
                            "target_lang": _tl_b,
                            "lang_name": SUPPORTED_LANGUAGES[_tl_b].name,
                            "filename": _deliv_fn,
                            "path": _deliv_p,
                            "draft_path": _draft_p,
                            "size_bytes": len(_deliv_bytes),
                            "page_count": len(_pgs_b),
                            "released_at": _dt_rb.now(_tz_rb.utc).isoformat(),
                            "truncated_pages": _trunc_b,
                            "truncation_warning": _trunc_w_b,
                        },
                    )
                except Exception as _rel_b_exc:
                    from services.runtime_incident_store import record_runtime_incident as _rec_b1
                    _rec_b1("web_app", "gpu_burst_record_released_language", _rel_b_exc, severity="debug")
                try:
                    from services.book_lineage_store import get_book_lineage_store as _get_bls_b
                    _bls_b = _get_bls_b()
                    _sbs_b = _bls_b.list_source_books(tenant_id=ctx.tenant_id, limit=100)
                    _ofn_l = str(original_filename or "").strip().lower()
                    _msb = next((_s for _s in _sbs_b if str(_s.get("original_filename") or "").strip().lower() == _ofn_l), None)
                    if _msb is not None and _deliv_p:
                        _bls_b.register_or_update_translation(
                            source_book_id=str(_msb["id"]),
                            tenant_id=ctx.tenant_id,
                            user_id=str(ctx.user_id or ""),
                            target_lang=_tl_b,
                            output_format=str(_deliv_meta.get("format_ext") or "pdf").lstrip(".").lower(),
                            filename=_deliv_fn,
                            stored_path=_deliv_p,
                            status="converted",
                            job_id=_ljid_b,
                        )
                except Exception as _lin_b_exc:
                    from services.runtime_incident_store import record_runtime_incident as _rec_b2
                    _rec_b2("web_app", "gpu_burst_register_lineage", _lin_b_exc, severity="debug")
                if auth_db is not None:
                    try:
                        auth_db.complete_job(
                            job_id=_ljid_b,
                            tenant_id=ctx.tenant_id,
                            document_id=_doc_id_burst,
                            page_count=len(_pgs_b),
                            ocr_pages=_ocr_pg_b,
                            direct_pages=_dir_pg_b,
                            export_filename=_deliv_fn or original_filename,
                            export_path=_deliv_p or _draft_p or str(_local_ref_pdf),
                        )
                    except Exception as _cmp_b_exc:
                        from services.runtime_incident_store import record_runtime_incident as _rec_b3
                        _rec_b3("web_app", "gpu_burst_complete_job", _cmp_b_exc, severity="debug")

                _exp_dict_b = {
                    str(int(_p["page_number"])): {
                        "page_number": int(_p["page_number"]),
                        "original_text": _p.get("original_text", ""),
                        "translated_text": _p.get("translated_text", ""),
                    }
                    for _p in _pgs_b
                }
                _langs_out_b[_tl_b] = {
                    "job_id": _ljid_b,
                    "tenant_id": ctx.tenant_id,
                    "user_id": ctx.user_id,
                    "document_id": _doc_id_burst,
                    "input_pdf_path": str(_local_ref_pdf),
                    "editable_draft_path": _draft_p,
                    "exact_copy_artifact": _exact_art_b,
                    "translated_regions": None,
                    "original_filename": original_filename,
                    "doc_stem": doc_stem,
                    "book_context": clean_book_ctx,
                    "source_lang": source_lang,
                    "target_lang": _tl_b,
                    "mode": norm_mode,
                    "page_count": len(_pgs_b),
                    "ocr_pages": _ocr_pg_b,
                    "direct_pages": _dir_pg_b,
                    "export_pages_dict": _exp_dict_b,
                    "pages": _pgs_b,
                    "suggestions": list(_ed_pl.get("suggestions") or []),
                    "publishing_quality": dict(_ed_pl.get("publishing_quality") or {}),
                    "book_bible_entities": list(_ed_pl.get("book_bible_entities") or []),
                    "page_number_map": dict(page_number_map or {}),
                    "proofreading_complete": False,
                }

            _burst_ms = round((time.perf_counter() - _burst_t0) * 1000.0, 2)
            _units_b = max(1, _tot_pg_b * max(1, total_langs))
            _mspp_b = round(_burst_ms / _units_b, 2)
            _ppm_b = round((_units_b / max(0.001, _burst_ms / 1000.0)) * 60.0, 1)
            return {
                "execution_route": "ephemeral_h100_burst",
                "ephemeral_droplet_id": _burst_handoff.get("ephemeral_droplet_id"),
                "peak_gpu_util_pct": _burst_handoff.get("peak_gpu_util_pct", 0.0),
                "peak_gpu_mem_mb": _burst_handoff.get("peak_gpu_mem_mb", 0.0),
                "handoff_manifest": _mf_b,
                "tenant_id": ctx.tenant_id,
                "user_id": ctx.user_id,
                "document_id": _doc_id_burst,
                "input_pdf_path": str(_local_ref_pdf),
                "original_filename": original_filename,
                "original_upload_bytes": file_bytes,
                "doc_stem": doc_stem,
                "book_context": clean_book_ctx,
                "source_lang": source_lang,
                "target_langs": clean_targets,
                "mode": norm_mode,
                "speed_mode": speed_mode,
                "page_count": _tot_pg_b,
                "ocr_pages": _ocr_pg_b,
                "direct_pages": _dir_pg_b,
                "router_telemetry": {
                    "digital_pages": _dir_pg_b,
                    "ocr_pages": _ocr_pg_b,
                    "total_pages": _tot_pg_b,
                    "ms_per_page": _mspp_b,
                },
                "batch_telemetry": {
                    "total_segments": _units_b,
                    "cache_hits": 0,
                    "dedup_hits": 0,
                    "inferred_segments": _units_b,
                    "hit_rate_pct": 0.0,
                    "elapsed_ms": float(_mf_b.get("elapsed_seconds") or 0.0) * 1000.0,
                },
                "layout_telemetry": {
                    "collision_count": 0,
                    "ms_per_page": _mspp_b,
                    "pages_per_min": _ppm_b,
                },
                "gpu_stage_telemetry": _burst_handoff.get("gpu_stage_telemetry") or {},
                "languages": _langs_out_b,
            }

    with tenant_job_scope(ctx), GpuStageProfiler(job_id=str(ctx.job_id or doc_stem)) as stage_profiler:
        pipeline_t0 = time.perf_counter()
        # Initialize per-tenant SQLite WAL Translation Memory Cache if not provided
        active_tm_cache = tm_cache
        if active_tm_cache is None:
            try:
                tm_db_path = resolve_within(storage_manager.get_tenant_root(ctx), "cache", "translation_memory.db")
                active_tm_cache = TranslationMemoryCache(db_path=tm_db_path)
            except Exception:
                active_tm_cache = TranslationMemoryCache()

        # ---- Stage 1 of 5: Universal Parse / OCR (shared across all target languages) ----
        stage_profiler.switch_stage("ocr")
        first_lang_name = SUPPORTED_LANGUAGES[clean_targets[0]].name
        _emit(
            0.02,
            f"Language 1 of {total_langs}: {first_lang_name} — Stage 1 of 5: Parse / OCR & Text Extraction...",
            stage_num=1,
        )

        if ext in (".pdf", ".png", ".jpg", ".jpeg"):
            input_pdf_path = prepare_uploaded_pdf(
                file_bytes,
                original_filename,
                ctx=ctx,
                storage_manager=storage_manager,
                max_upload_mb=cfg.max_upload_mb,
            )

            def _ocr_prog(page_dict: Dict[str, Any], completed: int, total: int, eta: float) -> None:
                pct = 0.02 + 0.14 * (completed / max(1, total))
                p_num = int(page_dict.get("page_number", completed))
                src_txt = page_dict.get("cleaned_text") or page_dict.get("text") or ""
                _emit(
                    pct,
                    f"Language 1 of {total_langs}: {first_lang_name} — Stage 1 of 5: Parse / OCR page {completed} of {total}",
                    stage_num=1,
                    completed=completed,
                    total=total,
                    eta=eta,
                    page_number=p_num,
                    original_text=_truncate_preview(src_txt),
                    original_text_full=src_txt,
                )

            ocr_res = (finished_book or {}).get("ocr") or run_ocr_job(
                pdf_path=str(input_pdf_path),
                target_lang=source_lang,
                dpi=cfg.ocr_dpi,
                max_workers=cfg.ocr_max_workers,
                tenant_context=ctx,
                storage_manager=storage_manager,
                progress_cb=_ocr_prog,
                cancel_check=(controller.is_cancelled_fn if controller is not None else None),
                pause_wait=(controller.wait_if_paused_or_cancelled if controller is not None else None),
            )
            if ocr_res.get("was_cancelled") or (controller is not None and controller.is_cancelled):
                raise JobCancelledByUser("Conversion stopped by user during Stage 1 OCR.")
            if not ocr_res.get("success") or not ocr_res.get("pages"):
                raise RuntimeError(ocr_res.get("error") or "OCR/extraction produced 0 pages.")
            extracted_pages = ocr_res["pages"]
            ocr_pages_count = int(ocr_res.get("ocr_pages", 0))
            direct_pages_count = int(ocr_res.get("direct_pages", 0))
        else:
            parsed = parse_document_to_pages(file_bytes, original_filename, prefer_docling=True)
            extracted_pages = parsed["pages"]
            ocr_pages_count = int(parsed.get("scanned_pages", 0))
            direct_pages_count = int(parsed.get("digital_pages", len(extracted_pages)))
            ref_pdf_path = storage_manager.allocate_upload_path(f"{doc_stem}.pdf", context=ctx)
            input_pdf_path = synthesize_reference_pdf_from_pages(extracted_pages, ref_pdf_path)
            for idx, pg_d in enumerate(extracted_pages, start=1):
                pct = 0.02 + 0.14 * (idx / max(1, len(extracted_pages)))
                _parsed_src_txt = pg_d.get("text", "")
                _emit(
                    pct,
                    f"Language 1 of {total_langs}: {first_lang_name} — Stage 1 of 5: Parsed section {idx} of {len(extracted_pages)}",
                    stage_num=1,
                    completed=idx,
                    total=len(extracted_pages),
                    page_number=int(pg_d.get("page_number", idx)),
                    original_text=_truncate_preview(_parsed_src_txt),
                    original_text_full=_parsed_src_txt,
                )

        # Stage A & B (Human-Grade Publishing): Pre-translation OCR repair, duplicate heading filter & Pass 0 Book Bible
        ocr_clean_res = clean_ocr_and_deduplicate_pages(extracted_pages)
        extracted_pages = ocr_clean_res["pages"]
        book_bible_entities = extract_book_bible_entities(extracted_pages, min_freq=2, max_terms=40)
        book_bible_block = format_book_bible_prompt_block(book_bible_entities)

        total_pages = len(extracted_pages)
        document_id: Optional[str] = None
        if auth_db is not None and ctx.user_id:
            document_id = auth_db.record_document(
                tenant_id=ctx.tenant_id,
                user_id=ctx.user_id,
                original_filename=original_filename or "document.pdf",
                sha256=hashlib.sha256(file_bytes).hexdigest(),
                size_bytes=len(file_bytes),
                page_count=total_pages,
                storage_path=str(input_pdf_path),
            )

        def _translate_with_cloud(
            source_pages: List[Dict[str, Any]],
            restored: Dict[int, str],
            target: str,
            on_page: Callable[[Dict[str, Any], int, int, float], None],
        ) -> Dict[str, Any]:
            book = []
            for idx, page in enumerate(source_pages, start=1):
                number = int(page.get("page_number", idx))
                text = str(page.get("cleaned_text") or page.get("text") or "").strip()
                book.append({"page_number": number, "original_text": text, "translated_text": restored.get(number, "")})

            def _pages_done(done_pages: List[Dict[str, Any]], done: int) -> None:
                first = done - len(done_pages) + 1
                for position, page in enumerate(done_pages, start=first):
                    on_page(page, position, len(book), 0.0)

            from services.terminology_store import get_terminology_store

            terms = get_terminology_store(storage_manager.base_dir / "book_terminology.db")
            # Finds the glossary of an earlier edition, also when the file has another name.
            terms.remember_book(
                tenant_id=ctx.tenant_id,
                book_context=clean_book_ctx,
                source_text="\n".join(p["original_text"] for p in book),
            )
            glossary = terms.export_approved_glossary(
                tenant_id=ctx.tenant_id, book_context=clean_book_ctx, source_lang=source_lang, target_lang=target
            )
            try:
                return translate_book_within_budget(
                    book,
                    source_lang=source_lang,
                    target_lang=target,
                    # An interrupted job already paid for the restored pages; those only need proofreading.
                    budget=BookBudget.for_pages(len(book) - len(restored) + len(restored) // 3),
                    finished_pages=set(restored),
                    stronger_model=str(frontier_literary_model or "").strip() or DEFAULT_FRONTIER_LITERARY_MODEL,
                    domain_profile=domain_profile,
                    book_bible_block=book_bible_block,
                    glossary=glossary,
                    on_pages_done=_pages_done,
                    check_cancelled=_check_ctrl,
                    guide_path=_style_guide_path(target),
                )
            except CloudTranslationUnavailable as exc:
                raise RuntimeError(
                    f"Cloud AI gave no usable translation ({exc}). No H100 was started. Check the DigitalOcean "
                    "inference balance and key, then try again."
                ) from exc

        # ---- Iterate each target language sequentially (0.16 -> 1.00) ----
        languages_out: Dict[str, Dict[str, Any]] = {}
        lang_span = 0.84 / max(1, total_langs)
        tm_total_pages = 0
        tm_cache_hits = 0
        tm_dedup_hits = 0
        tm_inferred_pages = 0
        tm_elapsed_ms = 0.0

        for lang_idx, tgt_lang in enumerate(clean_targets, start=1):
            lang_name = SUPPORTED_LANGUAGES[tgt_lang].name
            lang_base = 0.16 + (lang_idx - 1) * lang_span
            lang_job_id = ctx.job_id if total_langs == 1 else f"{ctx.job_id[:48]}_{tgt_lang}"
            lang_ctx = ctx.with_job(lang_job_id)

            if auth_db is not None and lang_ctx.user_id:
                auth_db.create_job(
                    job_id=lang_job_id,
                    tenant_id=lang_ctx.tenant_id,
                    user_id=lang_ctx.user_id,
                    document_id=document_id,
                    original_filename=original_filename or "document.pdf",
                    source_lang=source_lang,
                    target_lang=tgt_lang,
                    mode=norm_mode,
                    domain_profile=domain_profile,
                )

            try:
                with tenant_job_scope(lang_ctx):
                    # Stage 2 of 5: Language Conversion (0% -> 50% of lang_span)
                    stage_profiler.switch_stage("translate")
                    _emit(
                        lang_base,
                        f"Language {lang_idx} of {total_langs}: {lang_name} — Stage 2 of 5: Language Conversion — page 0 of {total_pages}",
                        stage_num=2,
                        completed=0,
                        total=total_pages,
                    )

                    def _trans_prog(page_dict: Dict[str, Any], completed: int, total: int, eta: float) -> None:
                        pct = lang_base + lang_span * (0.50 * (completed / max(1, total)))
                        p_num = int(page_dict.get("page_number", completed))
                        _orig_m2 = page_dict.get("original_text", "")
                        _tran_m2 = page_dict.get("translated_text", "")
                        _emit(
                            pct,
                            f"Language {lang_idx} of {total_langs}: {lang_name} — Stage 2 of 5: Language Conversion — page {completed} of {total}",
                            stage_num=2,
                            completed=completed,
                            total=total,
                            eta=eta,
                            page_number=p_num,
                            original_text=_truncate_preview(_orig_m2),
                            translated_text=_truncate_preview(_tran_m2),
                            original_text_full=_orig_m2,
                            translated_text_full=_tran_m2,
                        )

                    # Copy page dicts so each language starts cleanly, and check per-tenant TM cache + dedup
                    pages_copy = [dict(p) for p in extracted_pages]
                    t_trans_start = time.perf_counter()
                    cached_by_pnum: Dict[int, Dict[str, Any]] = {}
                    uncached_pages: List[Dict[str, Any]] = []
                    seen_key_to_first_pnum: Dict[str, int] = {}
                    dup_pnum_to_key: Dict[int, str] = {}
                    pnum_to_tm_key: Dict[int, str] = {}

                    source_by_pnum = {
                        int(p.get("page_number", i)): str(p.get("cleaned_text") or p.get("text") or "")
                        for i, p in enumerate(pages_copy, start=1)
                    }
                    precomp_for_lang: Dict[int, str] = {}
                    if isinstance(precompleted_pages_by_lang, dict):
                        _raw_pre = precompleted_pages_by_lang.get(tgt_lang) or {}
                        if isinstance(_raw_pre, dict):
                            for _pk, _pv in _raw_pre.items():
                                try:
                                    _pnum_i = int(_pk)
                                    _ptxt_s = str(_pv or "").strip()
                                    if _pnum_i > 0 and _ptxt_s:
                                        precomp_for_lang[_pnum_i] = without_added_ellipsis(
                                            _ptxt_s, source_by_pnum.get(_pnum_i, "")
                                        )
                                except Exception:
                                    continue

                    cloud_result: Optional[Dict[str, Any]] = None
                    if use_cloud_translation:
                        cloud_result = (
                            finished_book["languages"][tgt_lang]
                            if finished_book is not None
                            else _translate_with_cloud(pages_copy, precomp_for_lang, tgt_lang, _trans_prog)
                        )
                        for _cp in cloud_result["pages"]:
                            if str(_cp.get("translated_text") or "").strip():
                                _cp_num = int(_cp["page_number"])
                                _cp["translated_text"] = without_added_ellipsis(
                                    str(_cp["translated_text"]).strip(), source_by_pnum.get(_cp_num, "")
                                )
                                precomp_for_lang[_cp_num] = _cp["translated_text"]

                    poisoned_stage2_tm_keys: List[str] = []
                    rejected_cloud_pages: Set[int] = set()
                    for p_idx_c, pg_item in enumerate(pages_copy, start=1):
                        pn_c = int(pg_item.get("page_number", p_idx_c))
                        src_raw = str(pg_item.get("cleaned_text") or pg_item.get("text") or "").strip()
                        tm_total_pages += 1
                        if not src_raw:
                            cached_by_pnum[pn_c] = {
                                **pg_item,
                                "page_number": pn_c,
                                "original_text": src_raw,
                                "translated_text": "",
                            }
                            continue
                        t_key = compute_tm_key(
                            tenant_id=lang_ctx.tenant_id,
                            source_lang=source_lang,
                            target_lang=tgt_lang,
                            domain=domain_profile,
                            text=normalize_segment_text(src_raw),
                        )
                        pnum_to_tm_key[pn_c] = t_key
                        ready_text = precomp_for_lang.get(pn_c, "")
                        ready_text_is_clean = _text_matches_target_script(ready_text, tgt_lang) and not looks_truncated(
                            ready_text, src_raw
                        )
                        # A paid cloud page that fails the check is kept for review. The small model on this
                        # server would need many minutes for a worse text.
                        if ready_text and (ready_text_is_clean or cloud_result is not None):
                            if not ready_text_is_clean:
                                rejected_cloud_pages.add(pn_c)
                            tm_cache_hits += 1
                            cached_by_pnum[pn_c] = {
                                **pg_item,
                                "page_number": pn_c,
                                "original_text": src_raw,
                                "translated_text": precomp_for_lang[pn_c],
                            }
                            continue
                        hit_txt = (
                            active_tm_cache.get_validated(t_key, src_raw)
                            if hasattr(active_tm_cache, "get_validated")
                            else active_tm_cache.get(t_key)
                        )
                        if hit_txt is not None:
                            if _text_matches_target_script(hit_txt, tgt_lang):
                                tm_cache_hits += 1
                                cached_by_pnum[pn_c] = {
                                    **pg_item,
                                    "page_number": pn_c,
                                    "original_text": src_raw,
                                    "translated_text": hit_txt,
                                }
                                continue
                            poisoned_stage2_tm_keys.append(t_key)
                        if t_key in seen_key_to_first_pnum:
                            tm_dedup_hits += 1
                            dup_pnum_to_key[pn_c] = t_key
                        else:
                            seen_key_to_first_pnum[t_key] = pn_c
                            uncached_pages.append(pg_item)

                    if poisoned_stage2_tm_keys and hasattr(active_tm_cache, "delete_keys"):
                        try:
                            active_tm_cache.delete_keys(poisoned_stage2_tm_keys)
                        except Exception as _evict_exc:
                            import logging as _log_tm
                            _log_tm.getLogger(__name__).warning("Could not evict poisoned Stage-2 TM keys: %s", _evict_exc)

                    # Immediately emit checkpoint/TM-restored pages so UI jumps directly to the
                    # resumed checkpoint (e.g. Page 72/274) before translating remaining pages.
                    _pre_done_count = 0
                    if cached_by_pnum:
                        for _pn_pre in sorted(cached_by_pnum.keys()):
                            _pre_done_count += 1
                            _trans_prog(cached_by_pnum[_pn_pre], _pre_done_count, total_pages, 0.0)

                    def _trans_prog_uncached(page_dict: Dict[str, Any], completed: int, total: int, eta: float) -> None:
                        _trans_prog(page_dict, min(total_pages, _pre_done_count + completed), total_pages, eta)

                    # Phase 20: Load tenant-isolated approved TerminologyStore glossary once per target language.
                    _lang_approved_gloss = _load_book_approved_glossary(
                        storage_manager.base_dir if storage_manager is not None else None,
                        lang_ctx.tenant_id,
                        clean_book_ctx,
                        source_lang,
                        tgt_lang,
                    )

                    inferred_by_pnum: Dict[int, Dict[str, Any]] = {}
                    if uncached_pages:
                        user_cancelled = controller.is_cancelled_fn if controller is not None else None
                        try:
                            with indictrans2_inference_slot(
                                job_id=lang_job_id,
                                tenant_id=lang_ctx.tenant_id,
                                registry=thread_registry,
                                record_id=thread_record_id,
                                stage_label=f"Language {lang_idx}/{total_langs} ({lang_name}) — IndicTrans2 Translation",
                            ):
                                trans_res = run_translation_job(
                                    pages=uncached_pages,
                                    source_lang=source_lang,
                                    target_lang=tgt_lang,
                                    translator=translator,
                                    doc_id=lang_job_id,
                                    pdf_path=str(input_pdf_path),
                                    domain_profile=domain_profile,
                                    resume_from_recovery=False,
                                    tenant_context=lang_ctx,
                                    storage_manager=storage_manager,
                                    progress_cb=_trans_prog_uncached,
                                    cancel_check=(
                                        local_draft_limit(user_cancelled)
                                        if cloud_result is not None
                                        else user_cancelled
                                    ),
                                    pause_wait=(controller.wait_if_paused_or_cancelled if controller is not None else None),
                                    extra_glossary=_lang_approved_gloss or None,
                                    book_context=clean_book_ctx,
                                )
                        except Exception as _local_exc:
                            if cloud_result is None:
                                raise
                            # Only a few pages lack a cloud translation: keep the paid book and leave them for review.
                            from services.runtime_incident_store import record_runtime_incident as _rec_lt
                            _rec_lt("web_app", "local_draft_for_failed_cloud_pages", _local_exc, severity="warning")
                            trans_res = {}
                        stopped_early = bool(trans_res.get("was_cancelled")) and cloud_result is None
                        if stopped_early or (controller is not None and controller.is_cancelled):
                            raise JobCancelledByUser("Conversion stopped by user during Stage 2 Translation.")
                        new_tm_pairs: List[Tuple[str, str]] = []
                        for tp in trans_res.get("translated_pages", []):
                            pn_t = int(tp.get("page_number", 0))
                            inferred_by_pnum[pn_t] = tp
                            tm_inferred_pages += 1
                            tk = pnum_to_tm_key.get(pn_t)
                            tr_val = str(tp.get("translated_text") or "").strip()
                            src_val_t = str(tp.get("original_text") or tp.get("text") or "").strip()
                            if (
                                tk
                                and tr_val
                                and _text_matches_target_script(tr_val, tgt_lang)
                                and not looks_truncated(tr_val, src_val_t or None)
                            ):
                                new_tm_pairs.append((tk, tr_val))
                        if new_tm_pairs:
                            active_tm_cache.put_many(lang_ctx.tenant_id, new_tm_pairs)

                    tm_elapsed_ms += round((time.perf_counter() - t_trans_start) * 1000.0, 2)

                    # Reconstruct translated_pages in exact original page order
                    translated_pages: List[Dict[str, Any]] = []
                    for p_idx_r, pg_item in enumerate(pages_copy, start=1):
                        pn_r = int(pg_item.get("page_number", p_idx_r))
                        if pn_r in cached_by_pnum:
                            tp_final = cached_by_pnum[pn_r]
                        elif pn_r in inferred_by_pnum:
                            tp_final = inferred_by_pnum[pn_r]
                        elif pn_r in dup_pnum_to_key:
                            src_raw = str(pg_item.get("cleaned_text") or pg_item.get("text") or "").strip()
                            _dup_tk = dup_pnum_to_key[pn_r]
                            _dup_first_pn = seen_key_to_first_pnum.get(_dup_tk)
                            dedup_txt = (
                                active_tm_cache.get_validated(_dup_tk, src_raw)
                                if hasattr(active_tm_cache, "get_validated")
                                else active_tm_cache.get(_dup_tk)
                            ) or str((inferred_by_pnum.get(_dup_first_pn or 0) or {}).get("translated_text") or "")
                            tp_final = {
                                **pg_item,
                                "page_number": pn_r,
                                "original_text": src_raw,
                                "translated_text": dedup_txt,
                            }
                            _trans_prog(tp_final, p_idx_r, total_pages, 0.0)
                        else:
                            tp_final = {
                                **pg_item,
                                "page_number": pn_r,
                                "original_text": str(pg_item.get("cleaned_text") or pg_item.get("text") or ""),
                                "translated_text": "",
                            }
                        if isinstance(page_number_map, dict) and page_number_map:
                            _orig_bk_pg = page_number_map.get(pn_r, page_number_map.get(str(pn_r), pn_r))
                            tp_final = {**tp_final, "original_book_page": int(_orig_bk_pg)}
                        translated_pages.append(tp_final)

                    if cloud_result is not None:
                        restore_cloud_page_states(
                            translated_pages, cloud_result["pages"], rejected=rejected_cloud_pages
                        )

                    # Stage 3 of 5: Grammar Check — Parallel Safety-Gated Pass + Live Diffs (50% -> 75% of lang_span)
                    stage_profiler.switch_stage("polish")
                    _check_ctrl()
                    _emit(
                        lang_base + lang_span * 0.50,
                        f"Language {lang_idx} of {total_langs}: {lang_name} — Stage 3 of 5: Grammar Check ({safe_parallel_workers} worker(s)) — page 0 of {len(translated_pages)}",
                        stage_num=3,
                        completed=0,
                        total=len(translated_pages),
                        worker_count=safe_parallel_workers,
                    )
                    enh_counter = {"count": 0}

                    def _enh_cb(page_res: Dict[str, Any]) -> None:
                        _check_ctrl()
                        enh_counter["count"] += 1
                        c_n = enh_counter["count"]
                        tot_n = max(1, len(translated_pages))
                        pct = lang_base + lang_span * (0.50 + 0.12 * (c_n / tot_n))
                        p_num = int(page_res.get("page_number", c_n))
                        best_txt = (
                            page_res.get("enhanced_translation")
                            if page_res.get("status") == "Done" and page_res.get("enhanced_translation")
                            else page_res.get("current_translation", "")
                        )
                        _src_m3 = page_res.get("source_text", "")
                        _emit(
                            pct,
                            f"Language {lang_idx} of {total_langs}: {lang_name} — Stage 3 of 5: Grammar Enhancement — page {c_n} of {tot_n}",
                            stage_num=3,
                            completed=c_n,
                            total=tot_n,
                            page_number=p_num,
                            original_text=_truncate_preview(_src_m3),
                            translated_text=_truncate_preview(best_txt),
                            original_text_full=_src_m3,
                            translated_text_full=best_txt,
                        )

                    # Cloud pages are already proofread, so later rules must not rewrite them.
                    skip_enh = cloud_result is not None or bool(controller is not None and controller.skip_grammar)
                    if skip_enh:
                        enh_res = {"pages": {}}
                    elif norm_mode == "online":
                        clean_prov = (provider_name or "openai").strip().lower()
                        creds = {clean_prov: api_key.strip()} if (api_key or "").strip() else {}
                        with request_credentials_scope(creds):
                            enh_res = run_book_enhancement_job(
                                pages_data=translated_pages,
                                mode="online",
                                scope="all",
                                provider_name=clean_prov,
                                model_name=(model_name or "").strip(),
                                doc_stem=doc_stem,
                                source_lang=source_lang,
                                target_lang=tgt_lang,
                                redaction_enabled=bool(redaction_enabled),
                                allow_online_ai=True,
                                custom_provider=custom_provider,
                                tenant_context=lang_ctx,
                                storage_manager=storage_manager,
                                page_completed_cb=_enh_cb,
                                cancel_check=(controller.is_cancelled_fn if controller is not None else None),
                                pause_check=(controller.is_paused_fn if controller is not None else None),
                            )
                    else:
                        enh_res = run_book_enhancement_job(
                            pages_data=translated_pages,
                            mode="offline",
                            scope="all",
                            strategy="rule_based",
                            doc_stem=doc_stem,
                            source_lang=source_lang,
                            target_lang=tgt_lang,
                            allow_online_ai=False,
                            tenant_context=lang_ctx,
                            storage_manager=storage_manager,
                            page_completed_cb=_enh_cb,
                            cancel_check=(controller.is_cancelled_fn if controller is not None else None),
                            pause_check=(controller.is_paused_fn if controller is not None else None),
                        )
                    if enh_res.get("cancelled") or (controller is not None and controller.is_cancelled):
                        raise JobCancelledByUser("Conversion stopped by user during Stage 3 Enhancement.")

                    # Phase 24 + Max-Output Batch Upgrade: 8-block JSON Pass-2 Polisher via RuntimeSecrets failover
                    # (DigitalOcean Serverless -> Local Ollama -> Human-Only, 6-8x faster than per-paragraph HTTP)
                    if quality_mode == "studio_human" and cloud_result is None:
                        try:
                            import contextvars as _cv_sh
                            from concurrent.futures import ThreadPoolExecutor as _TPE_sh
                            from services.local_ai_formatter import resolve_ollama_parallel_workers as _res_ol_w

                            enh_pages_map = enh_res.get("pages", {})
                            _sh_jobs = []
                            for idx_h, p_h in enumerate(translated_pages, start=1):
                                _check_ctrl()
                                pn_h = int(p_h.get("page_number", idx_h))
                                e_pg = enh_pages_map.get(pn_h) or {}
                                draft_txt = (
                                    e_pg.get("enhanced_translation")
                                    if e_pg.get("status") == "Done" and e_pg.get("enhanced_translation")
                                    else p_h.get("translated_text", "")
                                )
                                src_txt = p_h.get("original_text") or e_pg.get("source_text") or ""
                                d_paras = [x for x in re.split(r"\n\s*\n", (draft_txt or "").replace("\r\n", "\n")) if x.strip()]
                                s_paras = [x for x in re.split(r"\n\s*\n", (src_txt or "").replace("\r\n", "\n")) if x.strip()]
                                if not d_paras:
                                    continue
                                blk_in = [
                                    {
                                        "block_id": f"p{pn_h}_b{bi}",
                                        "block_type": "paragraph",
                                        "source_text": s_paras[bi] if bi < len(s_paras) else src_txt[:600],
                                        "raw_translated_text": dp,
                                        "is_human_locked": bool(p_h.get("is_human_locked", False)),
                                    }
                                    for bi, dp in enumerate(d_paras)
                                ]
                                _sh_jobs.append((p_h, e_pg, blk_in))

                            def _run_sh_page(item_sh):
                                _check_ctrl()
                                _ph_i, _epg_i, _blk_i = item_sh
                                return _ph_i, _epg_i, polish_editorial_blocks_batch(
                                    _blk_i,
                                    source_lang=source_lang,
                                    target_lang=tgt_lang,
                                    tone_profile=tone_profile,
                                    batch_size=8,
                                )

                            if _sh_jobs:
                                _sh_w = min(len(_sh_jobs), _res_ol_w())
                                with _TPE_sh(max_workers=max(1, _sh_w), thread_name_prefix="phase6-studio") as _sh_pool:
                                    _sh_futs = [_sh_pool.submit(_cv_sh.copy_context().run, _run_sh_page, jb) for jb in _sh_jobs]
                                    for _sf in _sh_futs:
                                        p_h, e_pg, b_res = _sf.result()
                                        if b_res.get("ai_polished_count", 0) > 0:
                                            merged_txt = "\n\n".join(b["polished_text"] for b in b_res["blocks"])
                                            p_h["translated_text"] = merged_txt
                                            p_h["humanizer_polished"] = int(b_res.get("ai_polished_count", 0))
                                            p_h["humanizer_reverted"] = int(b_res.get("reverted_count", 0))
                                            if isinstance(e_pg, dict) and e_pg:
                                                e_pg["enhanced_translation"] = merged_txt
                        except JobCancelledByUser:
                            raise
                        except Exception as _sil_exc:
                            from services.runtime_incident_store import record_runtime_incident as _rec_inc
                            _rec_inc("web_app", "run_multilang_processing_stages_L3111", _sil_exc, severity="debug")

                    # Phase 21: Parallel deterministic language-specific grammar + safety check + word-level diff
                    _check_ctrl()
                    enhanced_by_page = enh_res.get("pages", {})
                    mesh_client = get_default_microservice_client()
                    gram_items: List[Dict[str, Any]] = []
                    for idx_g, p_g in enumerate(translated_pages, start=1):
                        pn_g = int(p_g.get("page_number", idx_g))
                        enh_pg = enhanced_by_page.get(pn_g) or {}
                        raw_g = (
                            enh_pg.get("enhanced_translation")
                            if enh_pg.get("status") == "Done" and enh_pg.get("enhanced_translation")
                            else p_g.get("translated_text", "")
                        )
                        orig_g = p_g.get("original_text") or enh_pg.get("source_text") or ""
                        gram_items.append({
                            "page_number": pn_g,
                            "raw_text": raw_g,
                            "original_text": orig_g,
                        })

                    def _grammar_worker(item: Dict[str, Any]) -> Dict[str, Any]:
                        payload = {
                            "text": item["raw_text"],
                            "target_lang": tgt_lang,
                            "source_text": item["original_text"],
                        }
                        g_rep = mesh_client.call(
                            "grammar_rag_service",
                            "inspect_and_fix_page_grammar",
                            payload,
                            fallback_fn=lambda pl: inspect_and_fix_page_grammar(
                                str(pl["text"]),
                                target_lang=str(pl["target_lang"]),
                                source_text=str(pl.get("source_text") or ""),
                            ),
                        )
                        return {
                            "page_number": item["page_number"],
                            "original_text": item["original_text"],
                            "grammar_report": g_rep,
                        }

                    gram_done_cnt = {"n": 0}
                    gram_lock = threading.Lock()

                    def _on_gram_page_done(p_num: int, res_item: Dict[str, Any], ms: float) -> None:
                        with gram_lock:
                            gram_done_cnt["n"] += 1
                            done_c = gram_done_cnt["n"]
                        tot_g = max(1, len(gram_items))
                        g_rep = res_item["grammar_report"]
                        pct = lang_base + lang_span * (0.62 + 0.13 * (done_c / tot_g))
                        fixes_n = int(g_rep.get("corrections_count", 0))
                        safety_lbl = "Reverted ⚠️" if g_rep.get("safety_status") == "reverted" else f"{fixes_n} fix(es)"
                        _orig_g3 = res_item.get("original_text", "")
                        _corr_g3 = g_rep.get("corrected_text", "")
                        _emit(
                            pct,
                            f"Language {lang_idx} of {total_langs}: {lang_name} — Stage 3 of 5: Grammar Check — page {done_c} of {tot_g} ({safety_lbl})",
                            stage_num=3,
                            completed=done_c,
                            total=tot_g,
                            page_number=p_num,
                            original_text=_truncate_preview(_orig_g3),
                            translated_text=_truncate_preview(_corr_g3),
                            original_text_full=_orig_g3,
                            translated_text_full=_corr_g3,
                            grammar_report=g_rep,
                            stage_elapsed_ms=ms,
                            worker_count=safe_parallel_workers,
                        )

                    gram_results, gram_cancelled = run_parallel_page_stage(
                        gram_items,
                        _grammar_worker,
                        max_workers=safe_parallel_workers,
                        stage="grammar",
                        controller=controller,
                        on_item_done=_on_gram_page_done,
                    )
                    if gram_cancelled:
                        raise JobCancelledByUser("Conversion stopped by user during Grammar Check.")
                    grammar_by_page: Dict[int, Dict[str, Any]] = {
                        int(r["page_number"]): r["grammar_report"] for r in gram_results
                    }

                    # Stage 4 of 5: Formatting & Page Alignment (75% -> 88% of lang_span)
                    _check_ctrl()
                    _emit(
                        lang_base + lang_span * 0.75,
                        f"Language {lang_idx} of {total_langs}: {lang_name} — Stage 4 of 5: Formatting & Page Alignment — page 0 of {len(translated_pages)}",
                        stage_num=4,
                        completed=0,
                        total=len(translated_pages),
                    )
                    export_pages_dict: Dict[str, Dict[str, Any]] = {}
                    aligned_pages: List[Dict[str, Any]] = []

                    src_doc = pymupdf.open(str(input_pdf_path))
                    try:
                        src_cnt = len(src_doc)
                        for idx, p in enumerate(translated_pages, start=1):
                            _check_ctrl()
                            p_num = int(p.get("page_number", idx))
                            enh_p = enhanced_by_page.get(p_num) or {}
                            final_text_raw = (
                                enh_p.get("enhanced_translation")
                                if enh_p.get("status") == "Done" and enh_p.get("enhanced_translation")
                                else p.get("translated_text", "")
                            )
                            gram_res = grammar_by_page.get(p_num) or inspect_and_fix_page_grammar(
                                final_text_raw,
                                target_lang=tgt_lang,
                                source_text=p.get("original_text") or enh_p.get("source_text") or "",
                            )
                            final_text = gram_res["corrected_text"] if cloud_result is None else final_text_raw
                            orig_text = p.get("original_text") or enh_p.get("source_text") or ""
                            w_pt, h_pt = 595.0, 842.0
                            if 1 <= p_num <= src_cnt:
                                rect = src_doc[p_num - 1].rect
                                w_pt, h_pt = round(float(rect.width), 1), round(float(rect.height), 1)
                            export_pages_dict[str(p_num)] = {
                                "page_number": p_num,
                                "original_text": orig_text,
                                "translated_text": final_text,
                            }
                            aligned_pages.append({
                                "page_number": p_num,
                                "original_text": orig_text,
                                "translated_text": final_text,
                                "initial_translated_text": final_text,
                                "grammar_corrections": gram_res["corrections_count"],
                                "grammar_rules_applied": gram_res["applied_rules"],
                                "grammar_report": gram_res,
                                "width_pt": w_pt,
                                "height_pt": h_pt,
                                "alignment": "right" if tgt_lang in ("urd", "ara") else "left",
                                "font_size": 11.5,
                                "line_spacing": 1.5,
                                "margin_preset": "normal",
                                "aligned": True,
                                **{k: p[k] for k in PAGE_STATE_KEYS if cloud_result is not None and k in p},
                            })
                            pct = lang_base + lang_span * (0.75 + 0.13 * (idx / max(1, len(translated_pages))))
                            _emit(
                                pct,
                                f"Language {lang_idx} of {total_langs}: {lang_name} — Stage 4 of 5: Formatting & Page Alignment — page {idx} of {len(translated_pages)}",
                                stage_num=4,
                                completed=idx,
                                total=len(translated_pages),
                                page_number=p_num,
                                original_text=_truncate_preview(orig_text),
                                translated_text=_truncate_preview(final_text),
                                original_text_full=orig_text,
                                translated_text_full=final_text,
                            )
                    finally:
                        src_doc.close()

                    # Goal 3a: Enrich aligned pages with exact source PDF geometry & obstacle counts
                    try:
                        geo_aligned = align_pages_to_source_geometry(
                            str(input_pdf_path),
                            aligned_pages,
                            target_lang=tgt_lang,
                        )
                        aligned_pages = geo_aligned["pages"]
                    except Exception as _sil_exc:
                        from services.runtime_incident_store import record_runtime_incident as _rec_inc
                        _rec_inc("web_app", "run_multilang_processing_stages_L3281", _sil_exc, severity="debug")

                    # Before the quality gate, so that a badly read page is counted as open.
                    mark_ocr_problems(aligned_pages, extracted_pages)

                    # Stage C & D (Human-Grade Publishing): Readability Quality Gate + optional Literary Copy-Editor Pass
                    if cloud_result is not None:
                        pub_qual = summarize_translated_pages(aligned_pages, cloud_result)
                    else:
                        pub_qual = run_literary_copy_editor_pass(
                            aligned_pages,
                            target_lang=tgt_lang,
                            source_lang=source_lang,
                            mode=literary_polish_mode,
                            domain_profile=domain_profile,
                            book_bible_block=book_bible_block,
                            glossary=_lang_approved_gloss or None,
                        )
                    aligned_pages = pub_qual["pages"]
                    for _ap in aligned_pages:
                        _apn = str(int(_ap["page_number"]))
                        if _apn in export_pages_dict:
                            export_pages_dict[_apn]["translated_text"] = _ap["translated_text"]
                    publishing_quality_summary = {
                        "average_readability_score": pub_qual["average_readability_score"],
                        "text_readability_score": pub_qual["text_readability_score"],
                        "polished_pages": pub_qual["polished_pages"],
                        "flagged_pages": pub_qual["flagged_pages"],
                        "ocr_repairs": ocr_clean_res["ocr_repairs"],
                        "duplicate_lines_removed": ocr_clean_res["duplicate_lines_removed"],
                        "headers_removed": ocr_clean_res["headers_removed"],
                        "book_bible_terms": len(book_bible_entities),
                        **{k: pub_qual[k] for k in CLOUD_SUMMARY_KEYS if k in pub_qual},
                    }

                    # Stage 5 of 5: Editing Suggestions & Better Word Choices (88% -> 100% of lang_span)
                    all_suggestions: List[Dict[str, Any]] = []
                    for idx, p in enumerate(aligned_pages, start=1):
                        p_num = int(p["page_number"])
                        p_suggs = generate_offline_suggestions(
                            p_num,
                            p["original_text"],
                            p["translated_text"],
                            target_lang=tgt_lang,
                        )
                        all_suggestions.extend(p_suggs)
                        pct = lang_base + lang_span * (0.88 + 0.12 * (idx / max(1, len(aligned_pages))))
                        _emit(
                            pct,
                            f"Language {lang_idx} of {total_langs}: {lang_name} — Stage 5 of 5: Editing Suggestions — page {idx} of {len(aligned_pages)}",
                            stage_num=5,
                            completed=idx,
                            total=len(aligned_pages),
                            page_number=p_num,
                        )

                    # Auto-persist an editable draft JSON + TXT copy to the user's Book Folder
                    # so the converted output is ALWAYS visible for editing (even across refreshes/restarts)
                    draft_saved_path = ""
                    draft_saved_name = ""
                    try:
                        import json as _json_mod
                        book_root_draft = resolve_within(
                            storage_manager.get_tenant_root(lang_ctx), "books", clean_book_ctx, tgt_lang
                        )
                        book_root_draft.mkdir(parents=True, exist_ok=True)
                        draft_json_name = f"{doc_stem}_{tgt_lang}_editable.json"
                        draft_json_path = resolve_within(book_root_draft, draft_json_name)
                        draft_payload = {
                            "original_filename": original_filename,
                            "doc_stem": doc_stem,
                            "book_context": clean_book_ctx,
                            "source_lang": source_lang,
                            "target_lang": tgt_lang,
                            "step_translation_checked": True,
                            "step_grammar_checked": True,
                            "step_aligned_to_input": True,
                            "step_human_polished": pub_qual["book_quality"]["is_ready"],
                            "pages": aligned_pages,
                        }
                        atomic_write_bytes(
                            draft_json_path,
                            _json_mod.dumps(draft_payload, ensure_ascii=False, indent=2).encode("utf-8"),
                        )
                        draft_saved_path = str(draft_json_path)
                        draft_saved_name = draft_json_name
                    except Exception as _sil_exc:
                        from services.runtime_incident_store import record_runtime_incident as _rec_inc
                        _rec_inc("web_app", "run_multilang_processing_stages_L3368", _sil_exc, severity="debug")

                    # Seed Translation Memory with already-translated Stage 2/3 units & paragraphs so
                    # Exact Same-Format Copy gets instant 0ms cache hits instead of re-translating 3,000+ regions!
                    if active_tm_cache is not None:
                        try:
                            _tp_by_pnum: Dict[int, Dict[str, Any]] = {
                                int(_tp_i.get("page_number", _idx_tp + 1)): _tp_i
                                for _idx_tp, _tp_i in enumerate(translated_pages or [])
                            }
                            _seed_map: Dict[str, str] = {}

                            def _add_seed_pair(_src_seg: str, _tgt_seg: str) -> None:
                                _s_clean = (_src_seg or "").strip()
                                _t_clean = (_tgt_seg or "").strip()
                                if not _s_clean or not _t_clean:
                                    return
                                if not _text_matches_target_script(_t_clean, tgt_lang):
                                    return
                                if looks_truncated(_t_clean, _s_clean):
                                    return
                                for _variant in (
                                    normalize_segment_text(_s_clean),
                                    normalize_segment_text(re.sub(r"\s+", " ", _s_clean)),
                                ):
                                    if _variant:
                                        _nk_v = compute_tm_key(
                                            tenant_id=lang_ctx.tenant_id,
                                            source_lang=source_lang,
                                            target_lang=tgt_lang,
                                            domain=domain_profile,
                                            text=_variant,
                                        )
                                        _seed_map[_nk_v] = _t_clean

                            for _sp in aligned_pages:
                                _pnum_sp = int(_sp.get("page_number", 0) or 0)
                                _sp_orig_full = str(_sp.get("original_text") or "").strip()
                                _sp_tran_full = str(_sp.get("translated_text") or "").strip()
                                _sp_page_trunc = looks_truncated(_sp_tran_full, _sp_orig_full or None)
                                _tp_orig = _tp_by_pnum.get(_pnum_sp) or {}
                                _raw_units = _tp_orig.get("units") or _tp_orig.get("translated_blocks") or []
                                _valid_units: List[Tuple[str, str]] = []
                                for _u_item in _raw_units:
                                    if not isinstance(_u_item, dict):
                                        continue
                                    _u_src = str(_u_item.get("english_text") or _u_item.get("text") or "").strip()
                                    _u_tgt = str(_u_item.get("translated_text") or _u_item.get("hindi_text") or "").strip()
                                    if _u_src and _u_tgt and not looks_truncated(_u_tgt, _u_src):
                                        _valid_units.append((_u_src, _u_tgt))

                                _aligned_paras = [
                                    x.strip()
                                    for x in re.split(r"\n\s*\n", _sp_tran_full.replace("\r\n", "\n"))
                                    if x.strip()
                                ]
                                if _valid_units:
                                    if not _sp_page_trunc and len(_aligned_paras) == len(_valid_units):
                                        for (_u_src, _u_tgt_s2), _u_tgt_s4 in zip(_valid_units, _aligned_paras):
                                            _add_seed_pair(_u_src, _u_tgt_s4 or _u_tgt_s2)
                                    else:
                                        for _u_src, _u_tgt_s2 in _valid_units:
                                            _add_seed_pair(_u_src, _u_tgt_s2)

                                if not _sp_page_trunc:
                                    _s_paras = [x.strip() for x in _sp_orig_full.split("\n") if x.strip()]
                                    _t_paras = [x.strip() for x in _sp_tran_full.split("\n") if x.strip()]
                                    if len(_s_paras) == len(_t_paras):
                                        for _so, _to in zip(_s_paras, _t_paras):
                                            _add_seed_pair(_so, _to)

                            if _seed_map:
                                active_tm_cache.put_many(lang_ctx.tenant_id, list(_seed_map.items()))
                        except Exception as _tm_seed_exc:
                            from services.runtime_incident_store import record_runtime_incident as _rec_tm_inc
                            _rec_tm_inc("web_app", "seed_stage4_tm_from_units", _tm_seed_exc, severity="debug")

                    # Auto-build Exact Same-Format Translated Copy (preserving 100% of pictures & layout)
                    stage_profiler.switch_stage("pdf_build")
                    exact_copy_artifact: Optional[Dict[str, Any]] = None
                    exact_saved_path = ""
                    exact_saved_name = ""
                    translated_regions_out: Optional[Dict[str, str]] = None
                    try:
                        _emit(
                            min(0.99, lang_base + lang_span * 0.96),
                            f"Language {lang_idx} of {total_langs}: {lang_name} — Finalizing (1/3): Preparing exact-layout copy...",
                            stage_num=5,
                            completed=len(aligned_pages),
                            total=len(aligned_pages),
                        )
                        # The cloud text must be printed as it is, not translated again region by region.
                        active_tr_obj = translator if cloud_result is None else None
                        if active_tr_obj is None and cloud_result is None:
                            try:
                                active_tr_obj = get_translator("indictrans2")
                            except Exception:
                                active_tr_obj = None

                        batch_cb_exact: Optional[Callable[[List[str]], List[str]]] = None
                        if active_tr_obj is not None:
                            def _batch_cb_exact(texts_in: List[str], _tr=active_tr_obj, _src=source_lang, _tgt=tgt_lang) -> List[str]:
                                _check_ctrl()
                                if hasattr(_tr, "translate_batch"):
                                    outs = _tr.translate_batch(texts_in, source=_src, target=_tgt, max_length=512)
                                    return [str(getattr(o, "translated_text", o)) for o in outs]
                                return [str(_tr.translate(t, _src, _tgt).translated_text) for t in texts_in]

                            setattr(
                                _batch_cb_exact,
                                "_is_ct2_cuda",
                                bool(
                                    getattr(active_tr_obj, "_ct2_translator", None) is not None
                                    and getattr(active_tr_obj, "_device", None) == "cuda"
                                ),
                            )
                            batch_cb_exact = _batch_cb_exact

                        # Scale the exact-copy time budget with book size (180 s + 4 s/page) so long books
                        # are not cut off mid-way and left in English; explicit env override still wins.
                        _exact_default_s = 180.0 + 4.0 * float(len(aligned_pages or []))
                        try:
                            _exact_env = os.environ.get("LOCALAI_EXACT_COPY_TIMEOUT_SECONDS")
                            _exact_timeout_s = max(30.0, float(_exact_env)) if _exact_env else _exact_default_s
                        except ValueError:
                            _exact_timeout_s = _exact_default_s
                        _exact_deadline = time.monotonic() + _exact_timeout_s

                        def _exact_prog_cb(sub_frac: float, sub_msg: str) -> None:
                            _emit(
                                min(0.995, lang_base + lang_span * (0.96 + 0.035 * max(0.0, min(1.0, float(sub_frac))))),
                                f"Language {lang_idx} of {total_langs}: {lang_name} — {sub_msg}",
                                stage_num=5,
                                completed=len(aligned_pages),
                                total=len(aligned_pages),
                            )

                        pref_fmt = (preferred_output_format or "same_as_input").strip().lower()
                        _in_ext_norm = ext.lstrip(".").lower()
                        _want_structured_alt = (
                            pref_fmt in SUPPORTED_OUTPUT_FORMATS
                            and pref_fmt != "same_as_input"
                            and pref_fmt != _in_ext_norm
                            and not (_in_ext_norm in ("jpg", "jpeg", "png") and pref_fmt == "pdf")
                        )
                        if _want_structured_alt:
                            exact_res = render_structured_document(
                                aligned_pages,
                                output_format=pref_fmt,
                                target_lang=tgt_lang,
                                doc_stem=doc_stem,
                                book_title=clean_book_ctx.replace("_", " "),
                                source_pdf_path=str(input_pdf_path),
                            )
                        else:
                            with indictrans2_inference_slot(
                                job_id=lang_job_id,
                                tenant_id=lang_ctx.tenant_id,
                                registry=thread_registry,
                                record_id=thread_record_id,
                                stage_label=f"Language {lang_idx}/{total_langs} ({lang_name}) — Exact Same-Format Copy",
                            ):
                                exact_res = build_universal_exact_copy(
                                    original_filename=original_filename or "document.pdf",
                                    original_file_bytes=file_bytes,
                                    source_pdf_path=str(input_pdf_path),
                                    translate_texts_fn=batch_cb_exact,
                                    translated_pages=aligned_pages,
                                    source_lang=source_lang,
                                    target_lang=tgt_lang,
                                    doc_stem=doc_stem,
                                    domain=domain_profile,
                                    tenant_id=lang_ctx.tenant_id,
                                    tm_cache=active_tm_cache if cloud_result is None else None,
                                    translate_images=bool(translate_images),
                                    progress_cb=_exact_prog_cb,
                                    cancel_check=(controller.is_cancelled_fn if controller is not None else None),
                                    pause_wait=(controller.wait_if_paused_or_cancelled if controller is not None else None),
                                    deadline_monotonic=_exact_deadline,
                                    glossary=_lang_approved_gloss or None,
                                    book_context=clean_book_ctx,
                                )
                        book_root_exact = resolve_within(
                            storage_manager.get_tenant_root(lang_ctx), "books", clean_book_ctx, tgt_lang
                        )
                        book_root_exact.mkdir(parents=True, exist_ok=True)
                        exact_saved_name = exact_res["filename"]
                        exact_out_path = resolve_within(book_root_exact, exact_saved_name)
                        atomic_write_bytes(exact_out_path, exact_res["bytes"])
                        exact_saved_path = str(exact_out_path)
                        translated_regions_out = exact_res.get("translated_regions")
                        _trunc_pgs_ex = list(exact_res.get("truncated_pages") or [])
                        _trunc_warn_ex = str(exact_res.get("truncation_warning") or "")
                        mark_pdf_problems(aligned_pages, exact_res)
                        _record_pdf_state_in_draft(draft_saved_path, exact_res)
                        exact_copy_artifact = {
                            "filename": exact_saved_name,
                            "path": exact_saved_path,
                            "bytes": exact_res["bytes"],
                            "mime": exact_res["mime"],
                            "format_ext": exact_res["format_ext"],
                            "preserved_images": int(exact_res.get("preserved_images", 0)),
                            "collision_count": int(exact_res.get("collision_count", 0)),
                            "preserved_original_format": bool(exact_res.get("preserved_original_format", True)),
                            "translated_images_count": int(exact_res.get("translated_images_count", 0)),
                            "translated_image_labels_count": int(exact_res.get("translated_image_labels_count", 0)),
                            "truncated_pages": _trunc_pgs_ex,
                            "truncation_warning": _trunc_warn_ex,
                        }
                        # Immediately release this completed language edition so the user can review/download
                        # it right away while remaining languages continue in the background!
                        try:
                            from datetime import datetime as _dt_rel, timezone as _tz_rel
                            get_default_background_job_runner().record_released_language(
                                lang_ctx.tenant_id,
                                ctx.job_id,
                                tgt_lang,
                                {
                                    "target_lang": tgt_lang,
                                    "lang_name": lang_name,
                                    "filename": exact_saved_name,
                                    "path": exact_saved_path,
                                    "draft_path": draft_saved_path,
                                    "size_bytes": len(exact_res["bytes"]),
                                    "page_count": len(aligned_pages),
                                    "released_at": _dt_rel.now(_tz_rel.utc).isoformat(),
                                    "truncated_pages": _trunc_pgs_ex,
                                    "truncation_warning": _trunc_warn_ex,
                                },
                            )
                        except Exception as _sil_exc:
                            from services.runtime_incident_store import record_runtime_incident as _rec_inc
                            _rec_inc("web_app", "run_multilang_processing_stages_L3599", _sil_exc, severity="debug")
                        try:
                            from services.book_lineage_store import get_book_lineage_store as _get_bls_rel
                            _bls_rel = _get_bls_rel()
                            _src_books_rel = _bls_rel.list_source_books(tenant_id=lang_ctx.tenant_id, limit=100)
                            _orig_fn_low = str(original_filename or "").strip().lower()
                            _match_sb = next(
                                (
                                    _sb_i for _sb_i in _src_books_rel
                                    if str(_sb_i.get("original_filename") or "").strip().lower() == _orig_fn_low
                                ),
                                None,
                            )
                            if _match_sb is not None:
                                _bls_rel.register_or_update_translation(
                                    source_book_id=str(_match_sb["id"]),
                                    tenant_id=lang_ctx.tenant_id,
                                    user_id=str(lang_ctx.user_id or ""),
                                    target_lang=tgt_lang,
                                    output_format=str(exact_res.get("format_ext") or "pdf").lstrip(".").lower(),
                                    filename=exact_saved_name,
                                    stored_path=exact_saved_path,
                                    status="converted",
                                    job_id=lang_job_id,
                                )
                        except Exception as _sil_exc:
                            from services.runtime_incident_store import record_runtime_incident as _rec_inc
                            _rec_inc("web_app", "run_multilang_processing_stages_L3625", _sil_exc, severity="debug")
                        _emit(
                            min(0.995, lang_base + lang_span * 0.99),
                            f"✅ {lang_name} book released to Book Library ({len(exact_res['bytes']) / (1024 * 1024):.1f} MB) — ready for review/download!",
                            stage_num=5,
                            completed=len(aligned_pages),
                            total=len(aligned_pages),
                        )
                    except Exception:
                        exact_copy_artifact = None

                    if auth_db is not None:
                        try:
                            auth_db.complete_job(
                                job_id=lang_job_id,
                                tenant_id=lang_ctx.tenant_id,
                                document_id=document_id,
                                page_count=len(aligned_pages),
                                ocr_pages=ocr_pages_count,
                                direct_pages=direct_pages_count,
                                export_filename=exact_saved_name or draft_saved_name or original_filename,
                                export_path=exact_saved_path or draft_saved_path or str(input_pdf_path),
                            )
                        except Exception as _sil_exc:
                            from services.runtime_incident_store import record_runtime_incident as _rec_inc
                            _rec_inc("web_app", "run_multilang_processing_stages_L3649", _sil_exc, severity="debug")

                    if isinstance(page_number_map, dict) and page_number_map:
                        for _ap_i, _ap_d in enumerate(aligned_pages, start=1):
                            _ap_pn = int(_ap_d.get("page_number", _ap_i))
                            _ap_d["original_book_page"] = int(
                                page_number_map.get(_ap_pn, page_number_map.get(str(_ap_pn), _ap_pn))
                            )

                    languages_out[tgt_lang] = {
                        "job_id": lang_job_id,
                        "tenant_id": lang_ctx.tenant_id,
                        "user_id": lang_ctx.user_id,
                        "document_id": document_id,
                        "input_pdf_path": str(input_pdf_path),
                        "editable_draft_path": draft_saved_path,
                        "exact_copy_artifact": exact_copy_artifact,
                        "translated_regions": translated_regions_out,
                        "original_filename": original_filename,
                        "doc_stem": doc_stem,
                        "book_context": clean_book_ctx,
                        "source_lang": source_lang,
                        "target_lang": tgt_lang,
                        "mode": norm_mode,
                        "page_count": len(aligned_pages),
                        "ocr_pages": ocr_pages_count,
                        "direct_pages": direct_pages_count,
                        "export_pages_dict": export_pages_dict,
                        "pages": aligned_pages,
                        "suggestions": all_suggestions,
                        "publishing_quality": publishing_quality_summary,
                        "book_bible_entities": book_bible_entities,
                        "page_number_map": dict(page_number_map or {}),
                        "proofreading_complete": False,
                    }
            except Exception as exc:
                if auth_db is not None:
                    auth_db.fail_job(job_id=lang_job_id, tenant_id=lang_ctx.tenant_id, error_message=str(exc))
                raise

        gpu_stage_telemetry = stage_profiler.stop()
        stage_profiler.write_to_job_log(storage_manager=storage_manager, ctx=ctx)
        total_elapsed_ms = round((time.perf_counter() - pipeline_t0) * 1000.0, 2)
        total_processed_units = max(1, total_pages * max(1, total_langs))
        ms_per_page = round(total_elapsed_ms / total_processed_units, 2)
        pages_per_min = round((total_processed_units / max(0.001, total_elapsed_ms / 1000.0)) * 60.0, 1)
        reused_pages = tm_cache_hits + tm_dedup_hits
        hit_rate_pct = round((reused_pages / max(1, tm_total_pages)) * 100.0, 1)

        return {
            "tenant_id": ctx.tenant_id,
            "user_id": ctx.user_id,
            "document_id": document_id,
            "input_pdf_path": str(input_pdf_path),
            "original_filename": original_filename,
            "original_upload_bytes": file_bytes,
            "doc_stem": doc_stem,
            "book_context": clean_book_ctx,
            "source_lang": source_lang,
            "target_langs": clean_targets,
            "mode": norm_mode,
            "speed_mode": speed_mode,
            "page_count": total_pages,
            "ocr_pages": ocr_pages_count,
            "direct_pages": direct_pages_count,
            "router_telemetry": {
                "digital_pages": direct_pages_count,
                "ocr_pages": ocr_pages_count,
                "total_pages": total_pages,
                "ms_per_page": ms_per_page,
            },
            "batch_telemetry": {
                "total_segments": tm_total_pages,
                "cache_hits": tm_cache_hits,
                "dedup_hits": tm_dedup_hits,
                "inferred_segments": tm_inferred_pages,
                "hit_rate_pct": hit_rate_pct,
                "elapsed_ms": tm_elapsed_ms,
            },
            "layout_telemetry": {
                "collision_count": 0,
                "ms_per_page": ms_per_page,
                "pages_per_min": pages_per_min,
            },
            "gpu_stage_telemetry": gpu_stage_telemetry,
            "execution_route": _dispatch_route,
            "languages": languages_out,
        }


def h100_batches_root(storage_manager: StorageManager, ctx: TenantJobContext) -> Path:
    """Where the H100 batches of this user are kept, so that a stopped batch can be continued."""
    return resolve_within(storage_manager.get_tenant_root(ctx), "batches", sanitize_stem(ctx.user_id or "user"))


def run_h100_book_batch(
    *,
    batch: BookBatch,
    ctx: TenantJobContext,
    storage_manager: StorageManager,
    event_cb: Optional[Callable[[PipelineProgressEvent], None]] = None,
    controller: Optional[JobExecutionController] = None,
    frontier_literary_model: str = "",
    **print_options: Any,
) -> Dict[str, Any]:
    """Background job: translates a batch on one H100 and saves every book to the Book Library."""
    cfg = print_options.get("settings") or load_server_settings()
    cancelled = controller.is_cancelled_fn if controller is not None else (lambda: False)
    names = [sanitize_stem(Path(b.filename).stem) for b in batch.books]

    def folder(book: Book) -> str:
        name = sanitize_stem(Path(book.filename).stem)
        return name if names.count(name) == 1 else f"{name}_{book.book_id[:6]}"

    def progress(fraction: float, text: str) -> None:
        if event_cb is not None:
            stage = 1 if fraction < 0.10 else 2 if fraction < 0.72 else 3 if fraction < 0.78 else 5
            event_cb(PipelineProgressEvent(kind="progress", fraction=fraction, message=text, stage_num=stage, stage_total=5))

    def read_book(path: Path) -> Dict[str, Any]:
        return run_ocr_job(
            pdf_path=str(path),
            target_lang=batch.source_lang,
            dpi=cfg.ocr_dpi,
            max_workers=cfg.ocr_max_workers,
            tenant_context=ctx,
            storage_manager=storage_manager,
            progress_cb=lambda _page, done, total, _eta: progress(0.05, f"Reading a book: page {done} of {total}"),
            cancel_check=cancelled,
        )

    def print_book(book: Book, finished: Dict[str, Any], number: int, say: SayFn) -> Dict[str, Any]:
        return run_multilang_processing_stages(
            file_bytes=batch.source_path(book).read_bytes(),
            original_filename=book.filename,
            source_lang=batch.source_lang,
            target_langs=batch.languages,
            book_context=folder(book),
            ctx=ctx if number == 1 else ctx.with_job(f"{ctx.job_id[:44]}_b{number}"),
            storage_manager=storage_manager,
            controller=controller,
            event_cb=lambda event: say(event.message if len(batch.books) == 1 else f"{book.filename}: {event.message}"),
            finished_book=finished,
            **print_options,
        )

    from services.terminology_store import get_terminology_store

    terms = get_terminology_store(storage_manager.base_dir / "book_terminology.db")
    batch.domain_profile = str(print_options.get("domain_profile") or batch.domain_profile)

    def glossary(book: Book, lang: str) -> Dict[str, str]:
        pages = (batch.source(book) or {}).get("pages") or []
        terms.remember_book(
            tenant_id=ctx.tenant_id,
            book_context=folder(book),
            source_text="\n".join(str(p.get("original_text") or "") for p in pages),
        )
        return terms.export_approved_glossary(
            tenant_id=ctx.tenant_id, book_context=folder(book), source_lang=batch.source_lang, target_lang=lang
        )

    batch.glossary = glossary
    with batch.only_run(), tenant_job_scope(ctx):
        return run_batch_from_screen(
            batch,
            ctx=ctx,
            storage=storage_manager,
            repo_root=PROJECT_ROOT,
            stronger_model=frontier_literary_model or DEFAULT_FRONTIER_LITERARY_MODEL,
            read_book=read_book,
            print_book=print_book,
            progress=progress,
            cancel_check=cancelled,
        )


def stream_multilang_processing_events(
    *,
    poll_interval: float = 0.4,
    thread_registry: Optional[ThreadMonitorRegistry] = None,
    **kwargs: Any,
) -> Iterator[PipelineProgressEvent]:
    """Runs `run_multilang_processing_stages` in a monitored daemon thread and yields events on the main thread."""
    ev_queue: "queue.Queue[PipelineProgressEvent]" = queue.Queue()
    reg = thread_registry if thread_registry is not None else get_default_thread_registry()
    ctx_arg: Optional[TenantJobContext] = kwargs.get("ctx")
    auth_db_arg = kwargs.get("auth_db")
    rec_id = reg.register_thread(
        job_id=(ctx_arg.job_id if ctx_arg else "") or "multilang_pipeline",
        tenant_id=(ctx_arg.tenant_id if ctx_arg else ""),
        user_id=(ctx_arg.user_id if ctx_arg else ""),
        task_type="multilang_pipeline",
        stage="Queued",
        status="queued",
        thread_name="localai-web-multilang",
    )

    def _event_sink(ev: PipelineProgressEvent) -> None:
        if ev.kind == "progress":
            reg.update_thread(rec_id, status="running", stage=ev.message)
        ev_queue.put(ev)

    def _worker() -> None:
        cur_t = threading.current_thread()
        reg.update_thread(rec_id, status="running", stage="Starting 5-stage multi-language pipeline", thread_id=cur_t.ident, thread_name=cur_t.name)
        try:
            bundle = run_multilang_processing_stages(
                event_cb=_event_sink,
                thread_registry=reg,
                thread_record_id=rec_id,
                **kwargs,
            )
            reg.complete_thread(rec_id, stage="Completed all languages", auth_db=auth_db_arg)
            ev_queue.put(
                PipelineProgressEvent(
                    kind="done",
                    fraction=1.0,
                    message="All 5 stages complete! Review proofreading suggestions in Word Studio.",
                    stage_num=5,
                    stage_total=5,
                    result=bundle,
                )
            )
        except Exception as exc:
            reg.fail_thread(rec_id, exc, auth_db=auth_db_arg)
            ev_queue.put(PipelineProgressEvent(kind="error", message=sanitize_error_message(exc), error=exc))

    thread = threading.Thread(target=_worker, name="localai-web-multilang", daemon=True)
    thread.start()

    last_fraction = 0.0
    last_message = "Starting multi-language pipeline..."
    last_stage = 1
    try:
        while True:
            try:
                ev = ev_queue.get(timeout=max(0.05, float(poll_interval)))
            except queue.Empty:
                if not thread.is_alive() and ev_queue.empty():
                    break
                yield PipelineProgressEvent(
                    kind="heartbeat",
                    fraction=last_fraction,
                    message=last_message,
                    stage_num=last_stage,
                    stage_total=5,
                )
                continue

            if ev.kind == "progress":
                last_fraction = ev.fraction
                last_message = ev.message
                last_stage = ev.stage_num
            yield ev
            if ev.kind in ("done", "error"):
                break
    finally:
        thread.join(timeout=2.0)


def mark_language_proofreading_complete(
    multi_bundle: Dict[str, Any],
    target_lang: str,
    *,
    complete: bool = True,
) -> Dict[str, Any]:
    """Marks a converted language bundle as proofreading-complete (unlocking Save & Publish)."""
    langs = multi_bundle.get("languages", {})
    if target_lang not in langs:
        raise ValueError(f"Language '{target_lang}' not found in multi-language bundle.")
    langs[target_lang]["proofreading_complete"] = bool(complete)
    return langs[target_lang]


def publish_multilang_documents(
    multi_bundle: Dict[str, Any],
    *,
    export_formats: List[str],
    target_langs: Optional[List[str]] = None,
    save_to_book_folder: bool = True,
    book_context: str = "",
    require_proofreading_complete: bool = True,
    layout_engine_preference: str = "auto",
    auto_start_bridge: bool = True,
    ctx: TenantJobContext,
    storage_manager: StorageManager,
    auth_db: Optional[AuthDatabase] = None,
    progress_cb: Optional[Callable[[int, int, Any], None]] = None,
) -> Dict[str, Any]:
    """
    Phase 6 / Phase 17 Save & Publish Gate:
    Exports one or more proofread target languages into any combination of:
      `pdf`, `themed_pdf` (book-theme-matched PDF with native `/Trans` page transitions),
      `animated_html` (offline 3D animated interactive flipbook), `docx`, `txt`, `md`, and `zip`.
    Saves strictly under `<tenant_root>/books/<sanitized_book_context>/<target_lang>/`.
    """
    valid_fmts = {
        "pdf",
        "precision_layout_pdf",
        "seamless_copy",
        "themed_pdf",
        "animated_html",
        "docx",
        "xlsx",
        "html",
        "txt",
        "md",
        "zip",
    }
    chosen_fmts = [f.strip().lower() for f in (export_formats or []) if f.strip().lower() in valid_fmts]
    if not chosen_fmts:
        raise ValueError(
            "Please select at least one export format "
            "(pdf, precision_layout_pdf, seamless_copy, themed_pdf, animated_html, docx, xlsx, html, txt, md, zip)."
        )

    langs_map = multi_bundle.get("languages", {})
    selected_langs = list(target_langs or multi_bundle.get("target_langs") or list(langs_map.keys()))
    if not selected_langs:
        raise ValueError("No target languages available to publish.")

    if require_proofreading_complete:
        incomplete = [lg for lg in selected_langs if not langs_map.get(lg, {}).get("proofreading_complete")]
        if incomplete:
            raise ValueError(
                f"Proofreading is not yet marked complete for: {', '.join(incomplete)}. "
                "Please review and click 'Mark Proofreading Complete' in Word Studio first."
            )

    doc_stem = sanitize_stem(multi_bundle.get("doc_stem") or "document")
    clean_book_ctx = sanitize_stem(book_context or multi_bundle.get("book_context") or doc_stem)
    per_lang_artifacts: Dict[str, Dict[str, Dict[str, Any]]] = {}
    saved_paths: List[str] = []
    warnings: List[str] = []

    need_pdf = ("pdf" in chosen_fmts) or ("zip" in chosen_fmts and len(chosen_fmts) == 1)
    need_precision_layout_pdf = "precision_layout_pdf" in chosen_fmts
    need_seamless_copy = "seamless_copy" in chosen_fmts
    need_themed_pdf = "themed_pdf" in chosen_fmts
    need_animated_html = "animated_html" in chosen_fmts
    need_txt = "txt" in chosen_fmts
    need_md = "md" in chosen_fmts
    need_docx = "docx" in chosen_fmts
    need_xlsx = "xlsx" in chosen_fmts
    need_html = "html" in chosen_fmts
    need_zip = "zip" in chosen_fmts

    # Extract input book visual theme once (used for themed_pdf & animated_html)
    book_theme: Optional[Dict[str, Any]] = None
    if need_themed_pdf or need_animated_html:
        first_src_pdf = langs_map[selected_langs[0]].get("input_pdf_path")
        if first_src_pdf and Path(str(first_src_pdf)).is_file():
            try:
                book_theme = extract_book_theme(str(first_src_pdf))
            except Exception as theme_exc:
                warnings.append(f"Used default editorial theme (could not inspect source PDF theme: {theme_exc}).")
        if book_theme is None:
            book_theme = {
                "theme_id": "classic_literary",
                "theme_name": "Classic Literary",
                "description": "Timeless book-first cream typography with subtle accent folios.",
                "bg_rgb": [0.988, 0.976, 0.953],
                "bg_hex": "#FCF9F3",
                "surface_hex": "#FFFFFF",
                "ink_rgb": [0.13, 0.12, 0.11],
                "ink_hex": "#211E1C",
                "muted_hex": "#6B655D",
                "accent_rgb": [0.12, 0.28, 0.48],
                "accent_hex": "#1E477A",
                "accent_soft_hex": "#EBF1F8",
                "is_dark": False,
                "heading_font_family": "'Georgia', serif",
                "body_font_family": "'Inter', system-ui, sans-serif",
                "pdf_transition_style": "Fade",
                "pdf_transition_duration": 0.55,
                "animation_style": "book-curl",
            }

    with tenant_job_scope(ctx):
        book_root = resolve_within(storage_manager.get_tenant_root(ctx), "books", clean_book_ctx)
        if save_to_book_folder:
            book_root.mkdir(parents=True, exist_ok=True)

        total_publish_steps = max(
            1,
            sum(max(1, len(langs_map[lg]["export_pages_dict"])) for lg in selected_langs),
        )
        completed_before_lang = 0

        for lg in selected_langs:
            lb = langs_map[lg]
            lg_ctx = ctx.with_job(lb["job_id"])
            lg_dir = resolve_within(book_root, lg)
            if save_to_book_folder:
                lg_dir.mkdir(parents=True, exist_ok=True)

            exp_pages = lb["export_pages_dict"]
            ordered_nums = sorted(int(k) for k in exp_pages.keys())
            lang_step_count = max(1, len(ordered_nums))
            per_lang_artifacts[lg] = {}
            primary_name = ""
            primary_path = ""

            if need_pdf:
                pdf_name = f"{doc_stem}_{lg}.pdf"
                pdf_path = storage_manager.allocate_export_path(pdf_name, context=lg_ctx)

                def _pdf_progress(c: int, _t: int, eta: Any, _base: int = completed_before_lang) -> None:
                    if progress_cb is not None:
                        progress_cb(min(total_publish_steps, _base + int(c)), total_publish_steps, eta)

                run_pdf_export_job(
                    source_pdf_path=str(lb["input_pdf_path"]),
                    output_pdf_path=str(pdf_path),
                    checkpoint_data={"pages": exp_pages},
                    target_lang=lg,
                    progress_cb=_pdf_progress if progress_cb is not None else None,
                )
                pdf_bytes = pdf_path.read_bytes()
                per_lang_artifacts[lg]["pdf"] = {
                    "filename": pdf_name,
                    "path": str(pdf_path),
                    "bytes": pdf_bytes,
                    "mime": "application/pdf",
                }
                primary_name, primary_path = pdf_name, str(pdf_path)
                if save_to_book_folder:
                    bp = resolve_within(lg_dir, pdf_name)
                    atomic_write_bytes(bp, pdf_bytes)
                    saved_paths.append(str(bp))

            if need_precision_layout_pdf:
                prec_name = f"{doc_stem}_{lg}_precision_layout.pdf"
                prec_path = storage_manager.allocate_export_path(prec_name, context=lg_ctx)
                prec_res = export_precision_layout_pdf(
                    source_pdf_path=str(lb["input_pdf_path"]),
                    output_pdf_path=str(prec_path),
                    source_lang=str(multi_bundle.get("source_lang") or "eng"),
                    target_lang=lg,
                    translated_pages=exp_pages,
                    engine_preference=layout_engine_preference,
                    auto_start_bridge=auto_start_bridge,
                )
                prec_bytes = prec_res["pdf_bytes"]
                per_lang_artifacts[lg]["precision_layout_pdf"] = {
                    "filename": prec_name,
                    "path": str(prec_path),
                    "bytes": prec_bytes,
                    "mime": "application/pdf",
                    "engine_used": prec_res["engine_used"],
                    "preserved_images": prec_res["preserved_images"],
                    "preserved_formulas": prec_res["preserved_formulas"],
                    "collision_count": prec_res["collision_count"],
                }
                if not primary_name:
                    primary_name, primary_path = prec_name, str(prec_path)
                if save_to_book_folder:
                    bp = resolve_within(lg_dir, prec_name)
                    atomic_write_bytes(bp, prec_bytes)
                    saved_paths.append(str(bp))

            if need_seamless_copy:
                page_list_seamless = [
                    {
                        "page_number": n,
                        "original_text": exp_pages[str(n)].get("original_text", ""),
                        "translated_text": exp_pages[str(n)].get("translated_text", ""),
                    }
                    for n in ordered_nums
                ]
                seamless_res = build_seamless_converted_copy(
                    original_filename=str(multi_bundle.get("original_filename") or f"{doc_stem}.pdf"),
                    source_pdf_path=str(lb.get("input_pdf_path") or ""),
                    translated_pages=page_list_seamless,
                    target_lang=lg,
                    doc_stem=doc_stem,
                    original_file_bytes=multi_bundle.get("original_upload_bytes"),
                    translated_regions=lb.get("translated_regions"),
                    source_lang=str(multi_bundle.get("source_lang") or "eng"),
                )
                s_name = seamless_res["filename"]
                s_bytes = seamless_res["bytes"]
                s_path = storage_manager.allocate_export_path(s_name, context=lg_ctx)
                atomic_write_bytes(s_path, s_bytes)
                per_lang_artifacts[lg]["seamless_copy"] = {
                    "filename": s_name,
                    "path": str(s_path),
                    "bytes": s_bytes,
                    "mime": seamless_res["mime"],
                    "preserved_original_format": seamless_res["preserved_original_format"],
                    "collision_count": seamless_res.get("collision_count", 0),
                }
                if not primary_name:
                    primary_name, primary_path = s_name, str(s_path)
                if save_to_book_folder:
                    bp = resolve_within(lg_dir, s_name)
                    atomic_write_bytes(bp, s_bytes)
                    saved_paths.append(str(bp))

            if need_themed_pdf and book_theme is not None:
                themed_pdf_name = f"{doc_stem}_{lg}_themed.pdf"
                themed_pdf_path = storage_manager.allocate_export_path(themed_pdf_name, context=lg_ctx)
                lang_label_str = SUPPORTED_LANGUAGES[lg].name if lg in SUPPORTED_LANGUAGES else lg.upper()
                page_list_for_theme = [
                    {
                        "page_number": n,
                        "original_text": exp_pages[str(n)].get("original_text", ""),
                        "translated_text": exp_pages[str(n)].get("translated_text", ""),
                    }
                    for n in ordered_nums
                ]
                base_pdf_for_theme = per_lang_artifacts[lg].get("pdf", {}).get("bytes")
                themed_res = build_themed_pdf(
                    str(lb["input_pdf_path"]),
                    page_list_for_theme,
                    target_lang=lg,
                    book_title=clean_book_ctx.replace("_", " "),
                    language_label=lang_label_str,
                    theme=book_theme,
                    base_rendered_pdf_bytes=base_pdf_for_theme,
                )
                themed_bytes = themed_res["pdf_bytes"]
                atomic_write_bytes(themed_pdf_path, themed_bytes)
                per_lang_artifacts[lg]["themed_pdf"] = {
                    "filename": themed_pdf_name,
                    "path": str(themed_pdf_path),
                    "bytes": themed_bytes,
                    "mime": "application/pdf",
                    "transition": themed_res.get("pdf_transition", {}),
                }
                if not primary_name:
                    primary_name, primary_path = themed_pdf_name, str(themed_pdf_path)
                if save_to_book_folder:
                    bp = resolve_within(lg_dir, themed_pdf_name)
                    atomic_write_bytes(bp, themed_bytes)
                    saved_paths.append(str(bp))

            if need_animated_html and book_theme is not None:
                anim_name = f"{doc_stem}_{lg}_animated.html"
                anim_path = storage_manager.allocate_export_path(anim_name, context=lg_ctx)
                lang_label_str = SUPPORTED_LANGUAGES[lg].name if lg in SUPPORTED_LANGUAGES else lg.upper()
                single_lang_pages = [
                    {
                        "page_number": n,
                        "original_text": exp_pages[str(n)].get("original_text", ""),
                        "translated_text": exp_pages[str(n)].get("translated_text", ""),
                    }
                    for n in ordered_nums
                ]
                anim_res = build_animated_flipbook_html(
                    {lg: single_lang_pages},
                    book_title=clean_book_ctx.replace("_", " "),
                    theme=book_theme,
                    language_labels={lg: lang_label_str},
                    default_lang=lg,
                )
                anim_bytes = anim_res["html_bytes"]
                atomic_write_bytes(anim_path, anim_bytes)
                per_lang_artifacts[lg]["animated_html"] = {
                    "filename": anim_name,
                    "path": str(anim_path),
                    "bytes": anim_bytes,
                    "mime": "text/html; charset=utf-8",
                }
                if not primary_name:
                    primary_name, primary_path = anim_name, str(anim_path)
                if save_to_book_folder:
                    bp = resolve_within(lg_dir, anim_name)
                    atomic_write_bytes(bp, anim_bytes)
                    saved_paths.append(str(bp))

            if need_txt:
                txt_name = f"{doc_stem}_{lg}.txt"
                txt_path = storage_manager.allocate_export_path(txt_name, context=lg_ctx)
                combined_txt = "\n\n".join(
                    f"=== Page {n} ===\n{exp_pages[str(n)].get('translated_text', '')}"
                    for n in ordered_nums
                )
                t_res = export_to_txt(combined_txt, txt_path, overwrite=True)
                if not t_res.get("success"):
                    raise RuntimeError(t_res.get("error") or f"TXT export failed for {lg}.")
                txt_bytes = txt_path.read_bytes()
                per_lang_artifacts[lg]["txt"] = {
                    "filename": txt_name,
                    "path": str(txt_path),
                    "bytes": txt_bytes,
                    "mime": "text/plain; charset=utf-8",
                }
                if not primary_name:
                    primary_name, primary_path = txt_name, str(txt_path)
                if save_to_book_folder:
                    bp = resolve_within(lg_dir, txt_name)
                    atomic_write_bytes(bp, txt_bytes)
                    saved_paths.append(str(bp))

            if need_md:
                md_name = f"{doc_stem}_{lg}.md"
                md_path = storage_manager.allocate_export_path(md_name, context=lg_ctx)
                lang_title = SUPPORTED_LANGUAGES[lg].name if lg in SUPPORTED_LANGUAGES else lg
                md_body = f"# {clean_book_ctx} ({lang_title})\n\n" + "\n\n".join(
                    f"## Page {n}\n\n{exp_pages[str(n)].get('translated_text', '')}"
                    for n in ordered_nums
                )
                md_bytes = md_body.encode("utf-8")
                atomic_write_bytes(md_path, md_bytes)
                per_lang_artifacts[lg]["md"] = {
                    "filename": md_name,
                    "path": str(md_path),
                    "bytes": md_bytes,
                    "mime": "text/markdown; charset=utf-8",
                }
                if not primary_name:
                    primary_name, primary_path = md_name, str(md_path)
                if save_to_book_folder:
                    bp = resolve_within(lg_dir, md_name)
                    atomic_write_bytes(bp, md_bytes)
                    saved_paths.append(str(bp))

            if need_docx:
                rendered_docx = render_structured_document(
                    lb.get("pages") or [
                        {"page_number": n, "original_text": exp_pages[str(n)].get("original_text", ""), "translated_text": exp_pages[str(n)].get("translated_text", "")}
                        for n in ordered_nums
                    ],
                    output_format="docx",
                    target_lang=lg,
                    doc_stem=doc_stem,
                    book_title=clean_book_ctx.replace("_", " "),
                    source_pdf_path=str(lb.get("input_pdf_path") or "") or None,
                )
                docx_name = rendered_docx["filename"]
                docx_bytes = rendered_docx["bytes"]
                docx_path = storage_manager.allocate_export_path(docx_name, context=lg_ctx)
                atomic_write_bytes(docx_path, docx_bytes)
                per_lang_artifacts[lg]["docx"] = {
                    "filename": docx_name,
                    "path": str(docx_path),
                    "bytes": docx_bytes,
                    "mime": rendered_docx["mime"],
                }
                if not primary_name:
                    primary_name, primary_path = docx_name, str(docx_path)
                if save_to_book_folder:
                    bp = resolve_within(lg_dir, docx_name)
                    atomic_write_bytes(bp, docx_bytes)
                    saved_paths.append(str(bp))

            if need_xlsx:
                rendered_xlsx = render_structured_document(
                    lb.get("pages") or [
                        {"page_number": n, "original_text": exp_pages[str(n)].get("original_text", ""), "translated_text": exp_pages[str(n)].get("translated_text", "")}
                        for n in ordered_nums
                    ],
                    output_format="xlsx",
                    target_lang=lg,
                    doc_stem=doc_stem,
                    book_title=clean_book_ctx.replace("_", " "),
                )
                xlsx_name = rendered_xlsx["filename"]
                xlsx_bytes = rendered_xlsx["bytes"]
                xlsx_path = storage_manager.allocate_export_path(xlsx_name, context=lg_ctx)
                atomic_write_bytes(xlsx_path, xlsx_bytes)
                per_lang_artifacts[lg]["xlsx"] = {
                    "filename": xlsx_name,
                    "path": str(xlsx_path),
                    "bytes": xlsx_bytes,
                    "mime": rendered_xlsx["mime"],
                }
                if not primary_name:
                    primary_name, primary_path = xlsx_name, str(xlsx_path)
                if save_to_book_folder:
                    bp = resolve_within(lg_dir, xlsx_name)
                    atomic_write_bytes(bp, xlsx_bytes)
                    saved_paths.append(str(bp))

            if need_html:
                rendered_html = render_structured_document(
                    lb.get("pages") or [
                        {"page_number": n, "original_text": exp_pages[str(n)].get("original_text", ""), "translated_text": exp_pages[str(n)].get("translated_text", "")}
                        for n in ordered_nums
                    ],
                    output_format="html",
                    target_lang=lg,
                    doc_stem=doc_stem,
                    book_title=clean_book_ctx.replace("_", " "),
                    source_pdf_path=str(lb.get("input_pdf_path") or "") or None,
                )
                html_name = rendered_html["filename"]
                html_bytes = rendered_html["bytes"]
                html_path = storage_manager.allocate_export_path(html_name, context=lg_ctx)
                atomic_write_bytes(html_path, html_bytes)
                per_lang_artifacts[lg]["html"] = {
                    "filename": html_name,
                    "path": str(html_path),
                    "bytes": html_bytes,
                    "mime": rendered_html["mime"],
                }
                if not primary_name:
                    primary_name, primary_path = html_name, str(html_path)
                if save_to_book_folder:
                    bp = resolve_within(lg_dir, html_name)
                    atomic_write_bytes(bp, html_bytes)
                    saved_paths.append(str(bp))

            if auth_db is not None and primary_name:
                auth_db.complete_job(
                    job_id=lb["job_id"],
                    tenant_id=lg_ctx.tenant_id,
                    document_id=lb.get("document_id"),
                    page_count=lb.get("page_count", len(ordered_nums)),
                    ocr_pages=lb.get("ocr_pages", 0),
                    direct_pages=lb.get("direct_pages", 0),
                    export_filename=primary_name,
                    export_path=primary_path,
                )

            completed_before_lang += lang_step_count
            if progress_cb is not None:
                progress_cb(min(total_publish_steps, completed_before_lang), total_publish_steps, "")

        animated_book_artifact: Optional[Dict[str, Any]] = None
        if need_animated_html and book_theme is not None:
            all_lang_pages: Dict[str, List[Dict[str, Any]]] = {}
            all_lang_labels: Dict[str, str] = {}
            for lg in selected_langs:
                ep = langs_map[lg]["export_pages_dict"]
                all_lang_labels[lg] = SUPPORTED_LANGUAGES[lg].name if lg in SUPPORTED_LANGUAGES else lg.upper()
                all_lang_pages[lg] = [
                    {
                        "page_number": n,
                        "original_text": ep[str(n)].get("original_text", ""),
                        "translated_text": ep[str(n)].get("translated_text", ""),
                    }
                    for n in sorted(int(k) for k in ep.keys())
                ]
            multi_anim = build_animated_flipbook_html(
                all_lang_pages,
                book_title=clean_book_ctx.replace("_", " "),
                theme=book_theme,
                language_labels=all_lang_labels,
                default_lang=selected_langs[0],
            )
            multi_anim_name = f"{doc_stem}_animated_book.html"
            animated_book_artifact = {
                "filename": multi_anim_name,
                "bytes": multi_anim["html_bytes"],
                "html": multi_anim["html"],
                "mime": "text/html; charset=utf-8",
            }
            if save_to_book_folder:
                ap = resolve_within(book_root, multi_anim_name)
                atomic_write_bytes(ap, multi_anim["html_bytes"])
                saved_paths.append(str(ap))

        zip_artifact: Optional[Dict[str, Any]] = None
        if need_zip:
            zip_name = f"{doc_stem}_multilang.zip"
            zbuf = io.BytesIO()
            with zipfile.ZipFile(zbuf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
                for lg, fmt_map in per_lang_artifacts.items():
                    for _fk, art in fmt_map.items():
                        zf.writestr(f"{clean_book_ctx}/{lg}/{art['filename']}", art["bytes"])
                if animated_book_artifact is not None:
                    zf.writestr(f"{clean_book_ctx}/{animated_book_artifact['filename']}", animated_book_artifact["bytes"])
            zip_bytes = zbuf.getvalue()
            zip_artifact = {
                "filename": zip_name,
                "bytes": zip_bytes,
                "mime": "application/zip",
            }
            if save_to_book_folder:
                zp = resolve_within(book_root, zip_name)
                atomic_write_bytes(zp, zip_bytes)
                saved_paths.append(str(zp))

        if progress_cb is not None:
            progress_cb(total_publish_steps, total_publish_steps, "")

        return {
            "book_context": clean_book_ctx,
            "target_langs": selected_langs,
            "export_formats": chosen_fmts,
            "per_language": per_lang_artifacts,
            "zip_artifact": zip_artifact,
            "animated_book_artifact": animated_book_artifact,
            "book_theme": book_theme,
            "saved_paths": saved_paths,
            "warnings": warnings,
        }


# Suggested Cloud AI Models for optional MS Word Studio overall document enhancement
SUGGESTED_AI_MODELS: Dict[str, Dict[str, Any]] = {
    "anthropic": {
        "display_name": "Claude (Anthropic)",
        "recommended": "claude-sonnet-4-20250514",
        "models": ["claude-sonnet-4-20250514", "claude-3-5-haiku-20241022"],
        "strength": "Best for natural Indian language prose, book tone & faithful nuance",
    },
    "openai": {
        "display_name": "ChatGPT (OpenAI)",
        "recommended": "gpt-4o",
        "models": ["gpt-4o", "gpt-4o-mini"],
        "strength": "Fast, balanced grammar polish & structured formatting",
    },
    "gemini": {
        "display_name": "Gemini (Google)",
        "recommended": "gemini-2.5-flash",
        "models": ["gemini-2.5-flash", "gemini-2.5-pro"],
        "strength": "Strong Indic script fluency & long-document speed",
    },
    "deepseek": {
        "display_name": "DeepSeek",
        "recommended": "deepseek-chat",
        "models": ["deepseek-chat"],
        "strength": "Cost-effective general grammar correction",
    },
}

VALID_ALIGNMENTS = ("left", "center", "right", "justify")
VALID_FONT_FAMILIES = ("Noto Serif", "Noto Sans", "Noto Nastaliq Urdu")
MARGIN_PRESETS: Dict[str, str] = {
    "narrow": "18px 22px",
    "normal": "32px 42px",
    "wide": "44px 64px",
}


def apply_page_editor_changes(
    processed_bundle: Dict[str, Any],
    page_number: int,
    *,
    translated_text: str,
    alignment: str = "left",
    font_size: float = 11.5,
    line_spacing: float = 1.5,
    margin_preset: str = "normal",
    font_family: str = "Noto Serif",
    paragraph_spacing: int = 6,
    first_line_indent_em: Optional[float] = None,
    show_header: bool = False,
    header_text: str = "",
    show_footer: bool = False,
    footer_text: str = "",
    show_page_numbers: bool = True,
    apply_layout_to_all: bool = False,
) -> Dict[str, Any]:
    """
    Applies manual Word-editor text corrections and page alignment/typography settings
    to `processed_bundle` in place and returns the updated page record.
    """
    clean_align = alignment if alignment in VALID_ALIGNMENTS else "left"
    clean_margin = margin_preset if margin_preset in MARGIN_PRESETS else "normal"
    clean_font = font_family if font_family in VALID_FONT_FAMILIES else "Noto Serif"
    clean_fs = max(8.0, min(24.0, float(font_size)))
    clean_ls = max(1.0, min(2.5, float(line_spacing)))
    clean_ps = max(0, min(18, int(paragraph_spacing)))

    pages = processed_bundle.get("pages", [])
    export_dict = processed_bundle.setdefault("export_pages_dict", {})
    updated_page: Optional[Dict[str, Any]] = None

    for p in pages:
        p_num = int(p.get("page_number", 0))
        if apply_layout_to_all or p_num == int(page_number):
            p["alignment"] = clean_align
            p["font_family"] = clean_font
            p["font_size"] = clean_fs
            p["line_spacing"] = clean_ls
            p["paragraph_spacing"] = clean_ps
            if first_line_indent_em is not None:
                p["first_line_indent_em"] = max(0.0, min(4.0, float(first_line_indent_em)))
            p["margin_preset"] = clean_margin
            p["show_header"] = bool(show_header)
            p["header_text"] = str(header_text or "")[:120]
            p["show_footer"] = bool(show_footer)
            p["footer_text"] = str(footer_text or "")[:120]
            p["show_page_numbers"] = bool(show_page_numbers)
            exp_entry = export_dict.setdefault(str(p_num), {"page_number": p_num, "translated_text": p.get("translated_text", "")})
            exp_entry["alignment"] = clean_align
            exp_entry["font_family"] = clean_font
            exp_entry["font_size"] = clean_fs
            exp_entry["line_spacing"] = clean_ls

        if p_num == int(page_number):
            p["translated_text"] = translated_text
            p["edited"] = True
            export_dict[str(p_num)]["translated_text"] = translated_text
            updated_page = p

    if updated_page is None:
        raise ValueError(f"Page {page_number} not found in processed document.")
    return updated_page


def find_and_replace_in_bundle(
    processed_bundle: Dict[str, Any],
    find_text: str,
    replace_text: str,
    *,
    page_number: Optional[int] = None,
    case_sensitive: bool = False,
) -> Dict[str, Any]:
    """
    Replaces `find_text` with `replace_text` on either a single `page_number` or
    across all pages (`page_number=None`), updating both `pages` and `export_pages_dict`.
    """
    needle = find_text or ""
    if not needle:
        return {"replacements": 0, "pages_modified": 0}

    flags = 0 if case_sensitive else re.IGNORECASE
    pattern = re.compile(re.escape(needle), flags)
    export_dict = processed_bundle.setdefault("export_pages_dict", {})
    total_repls = 0
    pages_mod = 0

    for p in processed_bundle.get("pages", []):
        pn = int(p.get("page_number", 0))
        if page_number is not None and pn != int(page_number):
            continue
        cur = p.get("translated_text", "") or ""
        new_txt, count = pattern.subn(lambda _m: replace_text, cur)
        if count > 0:
            p["translated_text"] = new_txt
            p["edited"] = True
            exp_entry = export_dict.setdefault(str(pn), {"page_number": pn, "translated_text": new_txt})
            exp_entry["translated_text"] = new_txt
            total_repls += count
            pages_mod += 1

    return {"replacements": total_repls, "pages_modified": pages_mod}


def set_page_approval(
    processed_bundle: Dict[str, Any],
    page_number: int,
    approved: bool = True,
) -> Dict[str, Any]:
    """Marks a page as approved (`✅`) or pending review and returns approval summary."""
    pages = processed_bundle.get("pages", [])
    found = False
    for p in pages:
        if int(p.get("page_number", 0)) == int(page_number):
            p["approved"] = bool(approved)
            p["review_approved"] = bool(approved)
            found = True
            break
    if not found:
        raise ValueError(f"Page {page_number} not found in processed document.")

    total = len(pages)
    approved_cnt = sum(1 for p in pages if p.get("approved"))
    return {
        "approved_count": approved_cnt,
        "total_pages": total,
        "completion_pct": round((approved_cnt / max(1, total)) * 100.0, 1),
    }


def reset_page_to_original(
    processed_bundle: Dict[str, Any],
    page_number: int,
) -> Dict[str, Any]:
    """Resets a page's edited text back to its original source/initial translation."""
    export_dict = processed_bundle.setdefault("export_pages_dict", {})
    for p in processed_bundle.get("pages", []):
        pn = int(p.get("page_number", 0))
        if pn == int(page_number):
            baseline = p.get("initial_translated_text") if p.get("initial_translated_text") is not None else p.get("original_text", "")
            p["translated_text"] = baseline
            p["edited"] = False
            p["approved"] = False
            p["review_approved"] = False
            exp_entry = export_dict.setdefault(str(pn), {"page_number": pn, "translated_text": baseline})
            exp_entry["translated_text"] = baseline
            return p
    raise ValueError(f"Page {page_number} not found in processed document.")


def enhance_bundle_with_ai(
    processed_bundle: Dict[str, Any],
    *,
    provider_name: str,
    model_name: str,
    api_key: str,
    scope: str = "all",
    target_page: Optional[int] = None,
    redaction_enabled: bool = True,
    ctx: TenantJobContext,
    storage_manager: StorageManager,
    custom_provider: Optional[Any] = None,
    progress_cb: Optional[Callable[[int, int, float, float], None]] = None,
    thread_registry: Optional[ThreadMonitorRegistry] = None,
    auth_db: Optional[AuthDatabase] = None,
) -> Dict[str, Any]:
    """
    Enhances either the active page (`scope='current'`) or the entire document (`scope='all'`)
    using the user's chosen suggested AI model (Claude, ChatGPT, Gemini, DeepSeek).
    Binds `api_key` strictly via `request_credentials_scope()` inside `tenant_job_scope(ctx)`.
    Strictly records execution and any failures in `ThreadMonitorRegistry`.
    """
    clean_provider = (provider_name or "anthropic").strip().lower()
    if clean_provider not in SUGGESTED_AI_MODELS:
        raise ValueError(f"Unsupported AI provider '{provider_name}'.")
    if custom_provider is None and not (api_key or "").strip():
        raise ValueError("Please enter your API key to enhance with an AI model.")

    norm_scope = "current" if scope == "current" else "all"
    pages_input = [
        {
            "page_number": int(p["page_number"]),
            "text": p.get("original_text", ""),
            "translated_text": p.get("translated_text", ""),
        }
        for p in processed_bundle.get("pages", [])
    ]
    target_list = [int(target_page)] if (norm_scope == "current" and target_page is not None) else []
    creds = {clean_provider: api_key.strip()} if (api_key or "").strip() else {}

    reg = thread_registry if thread_registry is not None else get_default_thread_registry()
    rec_id = reg.register_thread(
        job_id=ctx.job_id or processed_bundle.get("job_id", "ai_polish"),
        tenant_id=ctx.tenant_id,
        user_id=ctx.user_id,
        task_type=f"online_ai_polish ({clean_provider})",
        stage=f"Polishing ({norm_scope})",
        status="running",
    )
    try:
        with tenant_job_scope(ctx):
            with request_credentials_scope(creds):
                enh_res = run_book_enhancement_job(
                    pages_data=pages_input,
                    mode="online",
                    scope=norm_scope,
                    provider_name=clean_provider,
                    model_name=(model_name or SUGGESTED_AI_MODELS[clean_provider]["recommended"]).strip(),
                    doc_stem=processed_bundle.get("doc_stem", "document"),
                    source_lang=processed_bundle.get("source_lang", "eng"),
                    target_lang=processed_bundle.get("target_lang", "hin"),
                    redaction_enabled=bool(redaction_enabled),
                    allow_online_ai=True,
                    target_pages=target_list,
                    custom_provider=custom_provider,
                    tenant_context=ctx,
                    storage_manager=storage_manager,
                    progress_cb=progress_cb,
                )
        reg.complete_thread(rec_id, stage="AI Polish Completed", auth_db=auth_db)
    except Exception as exc:
        reg.fail_thread(rec_id, exc, auth_db=auth_db)
        raise

    enh_pages = enh_res.get("pages", {})
    updated_count = 0
    for p in processed_bundle.get("pages", []):
        p_num = int(p["page_number"])
        ep = enh_pages.get(p_num)
        if ep and ep.get("status") == "Done" and ep.get("enhanced_translation"):
            p["translated_text"] = ep["enhanced_translation"]
            p["ai_enhanced"] = True
            p["ai_provider_used"] = f"{SUGGESTED_AI_MODELS[clean_provider]['display_name']} ({model_name})"
            processed_bundle["export_pages_dict"][str(p_num)]["translated_text"] = ep["enhanced_translation"]
            updated_count += 1

    return {
        "updated_pages": updated_count,
        "total_target": enh_res.get("total_target", 0),
        "provider": clean_provider,
        "model": model_name,
    }


def _render_coordinator_admission_panel(
    *,
    current_user: AuthenticatedUser,
    coordinator: JobCoordinator,
    bg_runner: Optional[BackgroundJobRunner] = None,
) -> bool:
    """
    Phase 9 Top-of-App Refresh-Safe Active Job Panel & Single-Active-Job Admission Guard.
    - Runs on every page load / browser refresh (F5).
    - If the logged-in user owns a running job: automatically re-attaches and renders
      progress bar, stage, ETA, chunk chips, completed-page preview, Refresh, and Cancel
      (defers rendering to `_render_background_conversion_banner` when tracked by `bg_runner`).
    - If another user owns a running job: shows ONLY a privacy-safe generic busy banner
      (zero disclosure of the other user's identity, filename, or text).
    - Returns `can_submit` (True if a new job can be started right now).
    """
    adm = coordinator.get_server_admission_status(current_user.tenant_id)
    own_job = adm.get("own_active_job")

    if own_job is not None:
        if bg_runner is not None and bg_runner.get_job(current_user.tenant_id, own_job["job_id"]) is not None:
            return bool(adm["can_submit"])
        with st.container(border=True):
            h1, h2, h3 = st.columns([3.6, 1.0, 1.1])
            eta_s = own_job.get("eta_seconds")
            eta_str = f" · ETA ~{format_duration(eta_s)}" if eta_s is not None else ""
            with h1:
                st.markdown(
                    f"##### 🔄 Live Running Job — `{own_job['original_filename']}` "
                    f"(`{own_job['source_lang']}` → `{own_job['target_lang']}`)"
                )
            with h2:
                if st.button("🔄 Refresh Status", key=f"coord_ref_{own_job['job_id']}"):
                    st.rerun()
            with h3:
                if st.button(
                    "⏹ Cancel Job",
                    disabled=bool(own_job.get("cancel_requested")),
                    key=f"coord_can_{own_job['job_id']}",
                ):
                    try:
                        coordinator.request_cancel(own_job["job_id"], current_user.tenant_id)
                        st.warning("Cancellation requested — stopping safely...")
                        st.rerun()
                    except Exception as exc:
                        st.error(sanitize_error_message(exc))

            pct = int(own_job.get("progress_pct", 0))
            st.progress(
                min(1.0, max(0.0, pct / 100.0)),
                text=(
                    f"{own_job['stage_message']} · "
                    f"{own_job['completed_pages']}/{own_job['total_pages']} page(s) ({pct}%){eta_str}"
                ),
            )

            # Per-chunk status chips when running in chunked parallel mode
            chunks = own_job.get("chunk_statuses") or []
            if chunks:
                chip_icons = {"pending": "⏳", "running": "🔄", "done": "✅", "failed": "❌"}
                chip_parts = [
                    f"**Chunk {ch['chunk_index']}** (p.{ch['start_page']}–{ch['end_page']}): "
                    f"{chip_icons.get(ch.get('status', 'pending'), '⏳')}"
                    for ch in chunks
                ]
                st.caption(" &nbsp;|&nbsp; ".join(chip_parts))

            # Completed-page side-by-side preview (survives F5 refresh!)
            previews = own_job.get("completed_page_previews") or {}
            if previews:
                recent_pns = sorted(int(k) for k in previews.keys())[-2:]
                with st.expander(
                    f"👀 Live Completed Pages ({len(previews)} ready)",
                    expanded=False,
                ):
                    for pn in reversed(recent_pns):
                        pv = previews[pn]
                        pc1, pc2 = st.columns(2)
                        with pc1:
                            st.caption(f"Page {pn} — Original")
                            st.text(pv.get("original_text", ""))
                        with pc2:
                            st.caption(f"Page {pn} — Converted")
                            st.text(pv.get("translated_text", ""))
        return bool(adm["can_submit"])

    if adm.get("busy_by_other"):
        with st.container(border=True):
            bc1, bc2 = st.columns([4.2, 1.3])
            with bc1:
                st.warning(f"⏳ {adm['busy_message']}")
            with bc2:
                if st.button("🔄 Check Availability", key="coord_check_avail"):
                    st.rerun()
        return False

    # Unified privacy-safe live server-busy banner (background jobs, gate queue, CPU/RAM saturation)
    _busy_reasons: List[str] = []
    if bg_runner is not None:
        try:
            _all_live = len(bg_runner.list_live_job_ids())
            _own_live = len(bg_runner.list_live_job_ids(current_user.tenant_id))
            if _all_live > _own_live:
                _busy_reasons.append("processing another conversion job")
        except Exception as _bg_busy_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("web_app", "admission_bg_busy_check", _bg_busy_exc, severity="debug")
    try:
        from services.gate_jobs import get_gate_queue_status as _get_gate_q
        if _get_gate_q().get("busy"):
            _busy_reasons.append("running a publisher-grade PDF quality check (G1–G10)")
    except Exception as _gq_exc:
        from services.runtime_incident_store import record_runtime_incident as _rec_inc
        _rec_inc("web_app", "admission_gate_queue_check", _gq_exc, severity="debug")
    try:
        from services.elastic_resource_scheduler import probe_live_infra_metrics as _probe_busy_m
        _bm = _probe_busy_m()
        if float(_bm.get("cpu_usage_pct") or 0.0) >= 85.0 or float(_bm.get("ram_usage_pct") or 0.0) >= 85.0:
            _busy_reasons.append(
                f"under heavy load (CPU {_bm.get('cpu_usage_pct', 0):.0f}%, RAM {_bm.get('ram_usage_pct', 0):.0f}%)"
            )
    except Exception as _lm_exc:
        from services.runtime_incident_store import record_runtime_incident as _rec_inc
        _rec_inc("web_app", "admission_infra_load_check", _lm_exc, severity="debug")
    if _busy_reasons:
        with st.container(border=True):
            sbc1, sbc2 = st.columns([4.2, 1.3])
            with sbc1:
                st.warning(
                    f"⏳ **Server is currently busy** ({'; '.join(_busy_reasons)}). "
                    "New jobs and publishing checks will queue automatically — please wait a moment or click **Refresh Status**."
                )
            with sbc2:
                if st.button("🔄 Refresh Status", key="server_busy_refresh_btn"):
                    st.rerun()

    # Check if the user's most recent coordinator job just completed and can be loaded
    recent = coordinator.get_recent_job_for_tenant(current_user.tenant_id)
    if (
        recent is not None
        and (bg_runner is None or bg_runner.get_job(current_user.tenant_id, recent["job_id"]) is None)
        and recent["status"] == "completed"
        and recent.get("result_bundle") is not None
        and st.session_state.get("last_loaded_coord_job_id") != recent["job_id"]
    ):
        # Auto-load unified chunked result into Step 3 & Proofreading Studio immediately
        res_c = recent["result_bundle"]
        if st.session_state.get("multi_bundle") is None and isinstance(res_c, dict):
            tgt_c = res_c.get("target_lang", "hin")
            st.session_state["processed_bundle"] = res_c
            st.session_state["multi_bundle"] = {
                "tenant_id": res_c["tenant_id"],
                "user_id": res_c["user_id"],
                "document_id": res_c.get("document_id"),
                "input_pdf_path": res_c.get("input_pdf_path"),
                "original_filename": res_c["original_filename"],
                "doc_stem": res_c["doc_stem"],
                "book_context": res_c["book_context"],
                "source_lang": res_c["source_lang"],
                "target_langs": [tgt_c],
                "mode": res_c.get("mode", "offline"),
                "page_count": res_c["page_count"],
                "languages": {tgt_c: res_c},
            }
            st.session_state["word_active_lang"] = tgt_c
            st.session_state["last_loaded_coord_job_id"] = recent["job_id"]
        with st.container(border=True):
            lc1, lc2 = st.columns([4.0, 1.5])
            with lc1:
                cs = (recent["result_bundle"].get("chunk_summary") or {})
                chunk_note = f" ({cs.get('total_chunks')} chunks merged into 1 document)" if cs else ""
                st.success(
                    f"✅ Conversion finished for `{recent['original_filename']}`{chunk_note} "
                    f"in {format_duration(recent['elapsed_seconds'])}!"
                )
            with lc2:
                if st.button("📥 Load Unified Result", type="primary", key=f"coord_load_{recent['job_id']}"):
                    res = recent["result_bundle"]
                    st.session_state["processed_bundle"] = res
                    # Also wrap into multi_bundle so Phase 6 Save & Publish + Proofreading Studio work seamlessly
                    tgt = res.get("target_lang", "hin")
                    st.session_state["multi_bundle"] = {
                        "tenant_id": res["tenant_id"],
                        "user_id": res["user_id"],
                        "document_id": res.get("document_id"),
                        "input_pdf_path": res.get("input_pdf_path"),
                        "original_filename": res["original_filename"],
                        "doc_stem": res["doc_stem"],
                        "book_context": res["book_context"],
                        "source_lang": res["source_lang"],
                        "target_langs": [tgt],
                        "mode": res.get("mode", "offline"),
                        "page_count": res["page_count"],
                        "languages": {tgt: res},
                    }
                    st.session_state["word_active_lang"] = tgt
                    st.session_state["last_loaded_coord_job_id"] = recent["job_id"]
                    st.rerun()

    return True


def build_workflow_stepper_html(
    *,
    stage_num: int,
    status: str,
    source_lang: str,
    target_langs: Sequence[str],
    language_status: Optional[Dict[str, str]] = None,
) -> str:
    """
    Renders a clean, self-contained HTML visual workflow stepper (6 stages) plus
    per-language conversion pills so users always see exact pipeline & language status.
    """
    steps = [
        (1, "📄 Parse / OCR"),
        (2, "🌐 Convert Language"),
        (3, "✍️ Grammar Check"),
        (4, "📐 Format & Align"),
        (5, "💡 Suggestions"),
        (6, "🚀 Proofread & Publish"),
    ]
    step_pills: List[str] = []
    for num, label in steps:
        if status == "completed" or num < stage_num:
            bg, fg, border, icon = "#DCFCE7", "#166534", "#86EFAC", "✓"
        elif status == "failed" and num == stage_num:
            bg, fg, border, icon = "#FEE2E2", "#991B1B", "#FCA5A5", "✕"
        elif num == stage_num:
            bg, fg, border, icon = "#DBEAFE", "#1E40AF", "#60A5FA", "●"
        else:
            bg, fg, border, icon = "#F3F4F6", "#6B7280", "#E5E7EB", "○"
        step_pills.append(
            f"<span style='display:inline-flex;align-items:center;gap:5px;padding:4px 10px;"
            f"border-radius:999px;font-size:12px;font-weight:600;background:{bg};color:{fg};"
            f"border:1px solid {border};white-space:nowrap;'>{icon} {html_lib.escape(label)}</span>"
        )

    src_name = SUPPORTED_LANGUAGES[source_lang].name if source_lang in SUPPORTED_LANGUAGES else source_lang.upper()
    lang_st = language_status or {}
    lang_pills: List[str] = []
    for lg in (target_langs or []):
        lg_name = SUPPORTED_LANGUAGES[lg].name if lg in SUPPORTED_LANGUAGES else lg.upper()
        st_val = "done" if status == "completed" else lang_st.get(lg, "pending")
        if st_val == "done":
            lbg, lfg, lbd, lic = "#DCFCE7", "#166534", "#86EFAC", "✅"
        elif st_val == "running":
            lbg, lfg, lbd, lic = "#FEF3C7", "#92400E", "#FCD34D", "🔄"
        else:
            lbg, lfg, lbd, lic = "#F3F4F6", "#4B5563", "#E5E7EB", "⏳"
        lang_pills.append(
            f"<span style='display:inline-flex;align-items:center;gap:4px;padding:3px 9px;"
            f"border-radius:999px;font-size:12px;font-weight:600;background:{lbg};color:{lfg};"
            f"border:1px solid {lbd};'>{lic} {html_lib.escape(lg_name)}</span>"
        )

    return (
        "<div style='display:flex;flex-direction:column;gap:8px;margin:4px 0 10px 0;'>"
        "<div style='display:flex;flex-wrap:wrap;align-items:center;gap:6px;'>"
        + " <span style='color:#9CA3AF;font-size:12px;'>→</span> ".join(step_pills)
        + "</div>"
        "<div style='display:flex;flex-wrap:wrap;align-items:center;gap:6px;font-size:12px;color:#4B5563;'>"
        f"<strong>Translation Route:</strong> <span>{html_lib.escape(src_name)}</span> "
        "<span style='color:#9CA3AF;'>➜</span> "
        + " ".join(lang_pills)
        + "</div></div>"
    )


_ACTIVE_JOB_STATES = ("running", "pausing", "resuming", "stopping", "paused", "queued")


def _is_studio_job(job: Dict[str, Any]) -> bool:
    """AI work on a book that is open in the Page Editing Studio, not a conversion."""
    return str(job.get("module") or "") == "studio_proofread" or str(job.get("job_type") or "").startswith("studio_")


def _conversion_to_show(jobs: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The conversion whose progress is shown: the one at work, else the next one, else the newest."""
    conversions = [job for job in jobs if not _is_studio_job(job)]
    active = [job for job in conversions if str(job.get("status") or "").lower() in _ACTIVE_JOB_STATES]
    active.sort(key=lambda job: _ACTIVE_JOB_STATES.index(str(job.get("status") or "").lower()))
    return next(iter(active or conversions), None)


def _finished_work_label(job: Dict[str, Any]) -> str:
    return "AI work in the Page Editing Studio" if _is_studio_job(job) else "Translation"


def _upload_limit(max_mb: int) -> Dict[str, int]:
    """The upload box names its own limit, which must be the one of the workspace. Older Streamlit cannot set it."""
    can_set = "max_upload_size" in inspect.signature(st.file_uploader).parameters
    return {"max_upload_size": int(max_mb)} if can_set else {}


def _render_completed_while_away(
    *, current_user: AuthenticatedUser, bg_runner: BackgroundJobRunner, durable_snap: Dict[str, Any]
) -> None:
    unviewed = durable_snap.get("completed_unviewed") or []
    if unviewed:
        for u_job in unviewed[:3]:
            ujid = str(u_job.get("id") or "")
            _u_lang = str(u_job.get("target_lang") or "").strip().lower()
            _u_lang_lbl = SUPPORTED_LANGUAGES[_u_lang].name if _u_lang in SUPPORTED_LANGUAGES else (_u_lang.upper() if _u_lang else "Target")
            _u_lang_txt = f" · Language: **{_u_lang_lbl}**" if _u_lang else ""
            _u_out_name = Path(str(u_job.get("final_output_path") or "")).name
            with st.container(border=True):
                uc1, uc2, uc3 = st.columns([3.8, 1.5, 1.0])
                with uc1:
                    from services.book_library_spotlight import format_iso_timestamp_ist as _fmt_ist_away
                    st.markdown(
                        f"##### 🎉 Completed While You Were Away — `{u_job.get('original_filename') or ujid}`\n"
                        f"{_finished_work_label(u_job)}{_u_lang_txt} · {int(u_job.get('completed_units') or 0)} page(s) · "
                        f"Completed at `{_fmt_ist_away(u_job.get('completed_at'))}`"
                    )
                    if _u_out_name:
                        st.caption(f"Artifact: `{_u_out_name}`")
                with uc2:
                    if u_job.get("final_output_path"):
                        prep_key = f"durable_art_ready_{ujid}"
                        if st.session_state.get(prep_key):
                            art_tup = bg_runner.read_final_artifact_bytes(
                                user_id=current_user.user_id,
                                tenant_id=current_user.tenant_id,
                                job_id=ujid,
                            )
                            if art_tup:
                                _art_mb = len(art_tup[0]) / (1024.0 * 1024.0)
                                _sz_txt = f"{_art_mb:.1f} MB" if _art_mb >= 1.0 else f"{max(1, len(art_tup[0]) // 1024)} KB"
                                st.download_button(
                                    f"⬇️ Download {_u_lang_lbl} ({_sz_txt})",
                                    data=art_tup[0],
                                    file_name=art_tup[1],
                                    mime=art_tup[2],
                                    key=f"durable_dl_{ujid}",
                                    type="primary",
                                    on_click="ignore",
                                    width="stretch",
                                )
                                # Check PDF script purity across start/middle/end pages
                                if _u_lang and str(art_tup[1]).lower().endswith(".pdf"):
                                    _away_aud_k = f"_away_script_aud_{ujid}_{len(art_tup[0])}"
                                    if _away_aud_k not in st.session_state:
                                        from translation.script_guard import audit_pdf_target_script as _aud_pdf_away
                                        st.session_state[_away_aud_k] = _aud_pdf_away(art_tup[0], _u_lang)
                                    _away_aud = st.session_state[_away_aud_k]
                                    if isinstance(_away_aud, dict) and not _away_aud.get("ok", True):
                                        st.warning(
                                            f"⚠️ Script warning: expected **{_away_aud.get('expected_script')}**, "
                                            f"found **{_away_aud.get('detected_script')}**. Open Step 3 Preview to re-translate cleanly."
                                        )
                        else:
                            if st.button("📦 Prepare Download", key=f"durable_prep_{ujid}", width="stretch"):
                                st.session_state[prep_key] = True
                                st.rerun()
                with uc3:
                    if st.button("✓ Mark Viewed", key=f"durable_seen_{ujid}", width="stretch"):
                        bg_runner.mark_job_viewed(
                            user_id=current_user.user_id,
                            tenant_id=current_user.tenant_id,
                            job_id=ujid,
                        )
                        st.rerun()


def _render_live_conversion(
    *,
    current_user: AuthenticatedUser,
    bg_runner: BackgroundJobRunner,
    durable_snap: Dict[str, Any],
    in_fragment: bool = False,
) -> None:
    """Renders the live visual workflow of the running conversion, or the result of the newest one."""
    jobs = bg_runner.list_jobs(
        current_user.tenant_id,
        include_page_bodies=False,
        user_id=current_user.user_id,
    )
    if not jobs:
        resumable = durable_snap.get("resumable_jobs") or []
        if resumable:
            r0 = resumable[0]
            st.info(
                f"⏸️ **Saved Server Checkpoint:** `{r0.get('original_filename')}` "
                f"(`{r0.get('status')}`, {int(r0.get('completed_units') or 0)} unit(s) preserved). "
                "Your input file and progress checkpoint are safely persisted on the server."
            )
        return
    latest = _conversion_to_show(jobs)
    if latest is None:
        return
    status = latest["status"]
    stage_num = int(latest.get("stage_num", 1))
    targets = latest.get("target_langs") or []
    lang_status = latest.get("language_status") or {}

    if status in ("queued", "running", "pausing", "paused", "resuming", "stopping"):
        with st.container(border=True):
            hdr_c1, hdr_c2 = st.columns([4.6, 1.1])
            eta_s = latest.get("eta_seconds")
            eta_str = f" · ETA ~{format_duration(eta_s)}" if (eta_s is not None and status == "running") else ""
            done_pgs = int(latest.get("translated_pages_count", 0))
            pct_int = int(round(float(latest.get("fraction", 0.0)) * 100))
            state_badges = {
                "queued": "⏳ Queued",
                "running": "🔄 Live Conversion Workflow",
                "pausing": "⏳ Pausing at Page Boundary…",
                "paused": "⏸️ Paused (0% Active Inference)",
                "resuming": "⏳ Resuming Conversion…",
                "stopping": "⏳ Stopping & Releasing Resources…",
            }
            _raw_frac = float(latest.get("fraction", 0.0))
            _disp_frac = min(0.96, _raw_frac) if status in ("running", "queued", "pausing", "resuming") else _raw_frac
            _disp_pct = int(round(_disp_frac * 100))
            _disp_eta = (
                " · Finalizing stage…"
                if (status == "running" and _raw_frac >= 0.96)
                else eta_str
            )
            with hdr_c1:
                st.markdown(
                    f"#### {state_badges.get(status, '🔄 Live Conversion Workflow')} — `{latest['original_filename']}` "
                    f"({_disp_pct}% · Elapsed {format_duration(latest.get('elapsed_seconds', 0.0))}{_disp_eta})"
                )
            with hdr_c2:
                if st.button("🔄 Refresh", key=f"bg_refresh_{latest['job_id']}"):
                    st.rerun()

            st.markdown(
                build_workflow_stepper_html(
                    stage_num=stage_num,
                    status="running",
                    source_lang=latest.get("source_lang", "eng"),
                    target_langs=targets,
                    language_status=lang_status,
                ),
                unsafe_allow_html=True,
            )
            _pbar_msg = (
                f"{latest.get('message', 'Working...')} (Finalizing — still in progress)"
                if (status == "running" and _raw_frac >= 0.96)
                else str(latest.get("message", "Working..."))
            )
            _book_tot_live = int(latest.get("book_total_pages") or latest.get("total_pages") or latest.get("total_units") or 0)
            if _book_tot_live <= 0:
                _m_tot_hdr = re.search(r"\bof\s+(\d+)\b", str(_pbar_msg))
                if _m_tot_hdr:
                    _book_tot_live = int(_m_tot_hdr.group(1))
            _t_langs_live = list(latest.get("target_langs") or [])
            _counts_by_lang = dict(latest.get("completed_counts_by_lang") or {})
            _released_langs = dict(latest.get("released_languages") or {})
            if len(_t_langs_live) > 1 and _book_tot_live > 0:
                _pbar_summary_tail = f"{_book_tot_live} book pages × {len(_t_langs_live)} langs ({done_pgs} translated)"
            else:
                # A book on the H100 reports its pages in the message only.
                _pbar_summary_tail = f"{done_pgs} page(s) ready" if done_pgs else ""
            st.progress(_disp_frac, text=" · ".join(t for t in (_pbar_msg, _pbar_summary_tail) if t))
            # Phase C: Accurate Per-Language Throughput Matrix (274/274 per lang, NEVER 1088/1088!)
            if len(_t_langs_live) > 1 and status in ("running", "pausing", "paused", "resuming"):
                _tot_pgs_live = max(1, _book_tot_live)
                _spd_live = float(latest.get("pages_per_min") or 0.0)
                # Detect which language index (0-based) is currently active from "Language X of N"
                _active_lang_idx = 0
                _m_lidx = re.search(r"Language\s+(\d+)\s+of\s+\d+", str(_pbar_msg))
                if _m_lidx:
                    _active_lang_idx = max(0, min(len(_t_langs_live) - 1, int(_m_lidx.group(1)) - 1))
                else:
                    for _li_chk, _lg_chk in enumerate(_t_langs_live):
                        _lbl_chk = SUPPORTED_LANGUAGES[_lg_chk].name if _lg_chk in SUPPORTED_LANGUAGES else str(_lg_chk)
                        if str(_lbl_chk).lower() in str(_pbar_msg).lower():
                            _active_lang_idx = _li_chk
                            break
                _m_cols = st.columns(min(4, len(_t_langs_live)))
                for _mi, _mlg in enumerate(_t_langs_live[:4]):
                    _mlg_code = str(_mlg).strip().lower()
                    _mlg_label = SUPPORTED_LANGUAGES[_mlg_code].name if _mlg_code in SUPPORTED_LANGUAGES else _mlg_code.upper()
                    _lg_done = int(_counts_by_lang.get(_mlg_code, 0))
                    _is_released = _mlg_code in _released_langs
                    if _is_released or _mi < _active_lang_idx:
                        _disp_done = max(_lg_done, _tot_pgs_live) if _is_released else min(_tot_pgs_live, _lg_done or _tot_pgs_live)
                        _m_cols[_mi].metric(
                            f"🌐 {_mlg_label}",
                            f"{_disp_done}/{_tot_pgs_live}",
                            "✅ Ready" if _is_released else "✅ Done",
                        )
                    elif _mi == _active_lang_idx:
                        _m_cols[_mi].metric(
                            f"🌐 {_mlg_label}",
                            f"{min(_tot_pgs_live, _lg_done)}/{_tot_pgs_live}",
                            f"{_spd_live:.1f} pg/min" if _spd_live > 0 else "🔄 Active",
                        )
                    else:
                        _m_cols[_mi].metric(
                            f"🌐 {_mlg_label}",
                            f"0/{_tot_pgs_live}",
                            "⏳ Queued",
                        )
            # Immediate Per-Language Book Release Bar (user can review/download finished languages right away!)
            if _released_langs and status in ("running", "pausing", "paused", "resuming"):
                with st.container(border=True):
                    st.caption("📚 **Completed Languages Released to Book Library (Ready Now While Remaining Languages Run):**")
                    _rel_cols = st.columns(min(4, len(_released_langs)))
                    for _ri, (_rlg, _rinfo) in enumerate(list(_released_langs.items())[:4]):
                        _r_name = str(_rinfo.get("lang_name") or _rlg.upper())
                        _r_mb = float(_rinfo.get("size_bytes") or 0) / (1024 * 1024)
                        _r_path = str(_rinfo.get("path") or "")
                        with _rel_cols[_ri]:
                            st.markdown(f"**✅ {_r_name}** (`{_r_mb:.1f} MB`)")
                            if _rinfo.get("truncation_warning"):
                                st.warning(str(_rinfo["truncation_warning"]))
                            if st.button(
                                f"📝 Open {_r_name} in Studio",
                                key=f"rel_open_studio_{latest['job_id']}_{_rlg}",
                                width="stretch",
                            ):
                                _rel_part = bg_runner.get_partial_editor_bundle(
                                    current_user.tenant_id,
                                    latest["job_id"],
                                    target_lang=_rlg,
                                    user_id=current_user.user_id,
                                )
                                _rel_draft_str = str(_rinfo.get("draft_path") or "")
                                _rel_books_root = None
                                if _rel_draft_str:
                                    try:
                                        _dp_obj = Path(_rel_draft_str)
                                        if len(_dp_obj.parents) >= 3:
                                            _rel_books_root = _dp_obj.parents[2]
                                    except Exception:
                                        _rel_books_root = None
                                _rel_bundle = resolve_preferred_job_bundle_or_pages(
                                    partial_bundle=_rel_part,
                                    books_root=_rel_books_root,
                                    book_context=str(latest.get("book_context") or ""),
                                    doc_stem=Path(str(latest.get("original_filename") or "document.pdf")).stem,
                                    target_lang=_rlg,
                                    original_filename=str(latest.get("original_filename") or "document.pdf"),
                                    job_id=str(latest.get("job_id") or ""),
                                    draft_path=_rel_draft_str,
                                )
                                if isinstance(_rel_bundle, dict) and _rel_bundle.get("pages"):
                                    _rel_bundle["origin_route"] = "Translate & Convert (Step 2 — Released Edition)"
                                    _norm_rel_mb = normalize_hydrated_multi_bundle(
                                        original_filename=str(latest.get("original_filename") or "document.pdf"),
                                        source_lang=str(latest.get("source_lang") or "eng"),
                                        languages={_rlg: _rel_bundle},
                                        book_context=str(latest.get("book_context") or ""),
                                        released_languages=_released_langs if isinstance(_released_langs, dict) else None,
                                    )
                                    st.session_state["processed_bundle"] = _norm_rel_mb["languages"][_rlg]
                                    st.session_state["multi_bundle"] = _norm_rel_mb
                                    st.session_state.pop("word_active_page", None)
                                    request_tab_navigation(
                                        st.session_state,
                                        "word",
                                        notice=f"✅ Opened completed **{_r_name}** book in Page Editing Studio while remaining languages finish.",
                                    )
                                    st.rerun()
                                else:
                                    request_tab_navigation(
                                        st.session_state,
                                        "books",
                                        notice=f"✅ **{_r_name}** book is ready in Book Library (`{_r_path or _r_name}`).",
                                    )
                                    st.rerun()
            if status == "queued" and latest.get("queue_position"):
                qpos = int(latest.get("queue_position") or 1)
                st.info(
                    f"⏳ **You are #{qpos} in the Server Queue (`{latest['original_filename']}`)** — "
                    "Your conversion will start **automatically** the moment server resources free up. "
                    "You can safely switch tabs or close your browser and come back."
                )
            _elapsed_now = float(latest.get("elapsed_seconds") or 0.0)
            _is_long_finalizing = bool(
                status == "running"
                and done_pgs > 0
                and _disp_frac >= 0.90
                and _elapsed_now >= 120.0
            )
            if _is_long_finalizing:
                st.warning(
                    f"⏳ **Finalizing has been running for {format_duration(_elapsed_now)}.** "
                    f"All **{done_pgs} translated page(s)** are ALREADY safely saved on disk. "
                    "Click **⚡ Finish Now & Open Ready Pages** below to complete immediately without waiting."
                )
                if st.button(
                    f"⚡ Finish Now & Open {done_pgs} Ready Page(s) →",
                    type="primary",
                    width="stretch",
                    key=f"bg_finish_now_ready_{latest['job_id']}",
                ):
                    _part_bundle = bg_runner.get_partial_editor_bundle(
                        current_user.tenant_id, latest["job_id"], user_id=current_user.user_id
                    )
                    bg_runner.cancel_job(current_user.tenant_id, latest["job_id"], user_id=current_user.user_id)
                    if isinstance(_part_bundle, dict) and _part_bundle.get("pages"):
                        _t_lg = str(_part_bundle.get("target_lang") or (latest.get("target_langs") or ["hin"])[0])
                        _norm_part_mb = normalize_hydrated_multi_bundle(
                            original_filename=str(latest.get("original_filename") or "document.pdf"),
                            source_lang=str(latest.get("source_lang") or "eng"),
                            languages={_t_lg: _part_bundle},
                            book_context=str(latest.get("book_context") or ""),
                        )
                        st.session_state["processed_bundle"] = _norm_part_mb["languages"][_t_lg]
                        st.session_state["multi_bundle"] = _norm_part_mb
                        st.session_state["pipeline_step"] = 3
                    st.session_state.pop("active_bg_job_id", None)
                    st.rerun()

            # ---- Phase 23: Strict State-Machine Runtime Controls with Clear When & Why Guidance ----
            ctrl_c1, ctrl_c2, ctrl_c3, ctrl_c4 = st.columns([1.2, 1.4, 1.4, 1.4])
            is_stopping_now = status == "stopping"
            is_pausing_now = status == "pausing"
            is_resuming_now = status == "resuming"
            with ctrl_c1:
                if status in ("paused", "pausing"):
                    if st.button(
                        "▶️ Resume" if status == "paused" else "⏳ Pausing…",
                        type="primary",
                        key=f"bg_resume_{latest['job_id']}",
                        disabled=(is_stopping_now or is_pausing_now),
                        width="stretch",
                        help="Resumes conversion from the exact paused page checkpoint.",
                    ):
                        bg_runner.resume_job(current_user.tenant_id, latest["job_id"], user_id=current_user.user_id)
                        st.rerun()
                else:
                    if st.button(
                        "⏳ Resuming…" if is_resuming_now else "⏸️ Pause",
                        key=f"bg_pause_{latest['job_id']}",
                        disabled=(is_stopping_now or is_resuming_now or status == "queued"),
                        width="stretch",
                        help="Temporarily freezes after the current page finishes (0% active inference). Resume anytime from exact checkpoint.",
                    ):
                        bg_runner.pause_job(current_user.tenant_id, latest["job_id"], user_id=current_user.user_id)
                        st.rerun()
            with ctrl_c2:
                if st.button(
                    "⏳ Stopping…" if is_stopping_now else "⏹️ Stop & Keep Pages",
                    key=f"bg_cancel_{latest['job_id']}",
                    disabled=is_stopping_now,
                    width="stretch",
                    help="Ends the job early, releases CPU/RAM immediately, and preserves all completed pages so you can proofread/export right away.",
                ):
                    bg_runner.cancel_job(current_user.tenant_id, latest["job_id"], user_id=current_user.user_id)
                    st.rerun()
            with ctrl_c3:
                cur_skip_g = bool(latest.get("skip_grammar"))
                if st.button(
                    "⏭️ Skip AI Grammar: ON" if cur_skip_g else "⏭️ Skip AI Grammar: OFF",
                    key=f"bg_skipg_{latest['job_id']}",
                    disabled=is_stopping_now,
                    width="stretch",
                    help="Turn ON to speed up 100+ page books by skipping inline LLM grammar (you can re-run AI Grammar anytime in the Inspector or Studio).",
                ):
                    bg_runner.set_skip_grammar(current_user.tenant_id, latest["job_id"], not cur_skip_g)
                    st.rerun()
            with ctrl_c4:
                elapsed_live = float(latest.get("elapsed_seconds") or 0.0)
                ppm = round((done_pgs / (elapsed_live / 60.0)), 1) if (done_pgs > 0 and elapsed_live > 1.0) else 0.0
                st.caption(f"**State:** `{status.upper()}`" + (f" · Speed: `{ppm} pg/min`" if ppm else ""))
            st.caption(
                "💡 **Control Guide:** **⏸️ Pause** freezes safely at 0% CPU (resume anytime) · "
                "**⏹️ Stop & Keep Pages** stops early & saves all finished pages immediately · "
                "**⏭️ Skip AI Grammar** speeds up large books (you can still re-run & benchmark AI Grammar below)."
            )

            ready_page_nums = sorted(int(x) for x in (latest.get("completed_page_numbers") or []))
            ready_set = set(ready_page_nums)
            page_states = latest.get("page_states") or {}
            gram_summary = latest.get("grammar_summary") or {}
            ev_log = latest.get("recent_events") or []

            # ---- Phase 21+: Windowed Interactive Per-Page Queue with Live View Button & Lazy LRU Loader ----
            if ready_page_nums or page_states:
                with st.expander(
                    f"📊 Live Per-Page Progress & Grammar Inspector ({done_pgs} page(s) ready · "
                    f"{int(gram_summary.get('total_corrections', 0))} grammar fix(es))",
                    expanded=True,
                ):
                    tab_grid, tab_gram, tab_prev = st.tabs([
                        "📋 Per-Page Queue & View",
                        "🔍 Live Grammar Check Inspector",
                        "👀 Side-by-Side Preview & Log",
                    ])
                    with tab_grid:
                        all_pnums = sorted(set(ready_page_nums + [int(k) for k in page_states.keys()]))
                        if all_pnums:
                            job_id_cur = latest["job_id"]
                            badge_map = {"done": "✅", "running": "🔄", "pending": "⏳"}

                            # Filter & 15-row window pagination controls (keeps VPS DOM & RAM flat on 300+ page books)
                            fc1, fc2, fc3, fc4 = st.columns([1.8, 0.9, 1.3, 0.9])
                            with fc1:
                                q_filter = st.radio(
                                    "Queue Filter",
                                    options=["all", "ready", "processing"],
                                    horizontal=True,
                                    format_func=lambda f: {
                                        "all": f"All ({len(all_pnums)})",
                                        "ready": f"✅ Ready ({len(ready_page_nums)})",
                                        "processing": f"🔄 In Progress ({max(0, len(all_pnums) - len(ready_page_nums))})",
                                    }[f],
                                    label_visibility="collapsed",
                                    key=f"pq_filter_{job_id_cur}",
                                )
                            if q_filter == "ready":
                                filtered_pnums = [
                                    pn for pn in all_pnums
                                    if is_page_sequence_complete(page_states.get(pn), ready_set, pn)
                                ]
                            elif q_filter == "processing":
                                filtered_pnums = [
                                    pn for pn in all_pnums
                                    if not is_page_sequence_complete(page_states.get(pn), ready_set, pn)
                                ]
                            else:
                                filtered_pnums = all_pnums

                            win_key = f"pq_win_{job_id_cur}"
                            cur_win = int(st.session_state.get(win_key, 0))
                            vis_pnums, safe_win, total_wins = paginate_page_numbers(
                                filtered_pnums, window_index=cur_win, page_size=15
                            )
                            st.session_state[win_key] = safe_win

                            with fc2:
                                if st.button("◀ Prev", key=f"pq_prev_{job_id_cur}", disabled=(safe_win <= 0), width="stretch"):
                                    st.session_state[win_key] = max(0, safe_win - 1)
                                    st.rerun()
                            with fc3:
                                if vis_pnums:
                                    st.caption(f"Pages **{vis_pnums[0]}–{vis_pnums[-1]}** (Window {safe_win + 1}/{total_wins})")
                                else:
                                    st.caption("No matching pages")
                            with fc4:
                                if st.button("Next ▶", key=f"pq_next_{job_id_cur}", disabled=(safe_win >= total_wins - 1), width="stretch"):
                                    st.session_state[win_key] = min(total_wins - 1, safe_win + 1)
                                    st.rerun()

                            # Header row
                            hc = st.columns([0.85, 0.9, 0.9, 1.05, 0.9, 0.85, 1.05])
                            for col_h, lbl_h in zip(hc, ["**Page**", "**1. OCR**", "**2. Trans**", "**3. Grammar**", "**4. Align**", "**Time**", "**View**"]):
                                col_h.markdown(lbl_h)

                            active_view = st.session_state.get("active_live_view_page")
                            for pn in vis_pnums:
                                ps = page_states.get(pn) or {}
                                ss = ps.get("stage_status") or {}
                                gp = ps.get("grammar_report") or {}
                                ms_map = ps.get("stage_ms") or {}
                                total_ms = round(sum(float(v) for v in ms_map.values()), 1) if ms_map else 0.0
                                g_badge = (
                                    "⚠️ Rev"
                                    if gp.get("safety_status") == "reverted"
                                    else (f"✅ {int(gp.get('corrections_count', 0))}" if gp else badge_map.get(ss.get(3, "pending"), "⏳"))
                                )
                                seq_done = is_page_sequence_complete(ps, ready_set, pn)
                                is_open_now = (active_view == (job_id_cur, pn))

                                rc = st.columns([0.85, 0.9, 0.9, 1.05, 0.9, 0.85, 1.05])
                                rc[0].write(f"**P.{pn}**")
                                rc[1].write(badge_map.get(ss.get(1, "pending"), "⏳"))
                                rc[2].write(badge_map.get(ss.get(2, "pending"), "⏳"))
                                rc[3].write(g_badge)
                                rc[4].write(badge_map.get(ss.get(4, "pending"), "⏳"))
                                rc[5].write(f"{total_ms}ms" if total_ms > 0 else "—")
                                with rc[6]:
                                    if seq_done:
                                        if st.button(
                                            "📐 View & Align",
                                            type="primary",
                                            key=f"pq_view_{job_id_cur}_{pn}",
                                            width="stretch",
                                            help="Opens full-width Side-by-Side Input vs Output Alignment Viewer pop-up with AI Alignment button.",
                                        ):
                                            st.session_state["_open_alignment_dialog_req"] = {
                                                "job_id": job_id_cur,
                                                "page_number": pn,
                                            }
                                            st.session_state["active_live_view_page"] = (job_id_cur, pn)
                                            st.rerun()
                                    else:
                                        st.button(
                                            "⏳ Wait",
                                            disabled=True,
                                            key=f"pq_wait_{job_id_cur}_{pn}",
                                            width="stretch",
                                        )

                            # Memory-managed Single-Page Viewer Drawer (loads ONLY 1 page via bounded LRU!)
                            if isinstance(active_view, tuple) and len(active_view) == 2 and active_view[0] == job_id_cur:
                                view_pn = int(active_view[1])
                                page_obj = bg_runner.get_completed_page(current_user.tenant_id, job_id_cur, view_pn)
                                st.divider()
                                with st.container(border=True):
                                    vh1, vh2, vh3, vh4 = st.columns([2.6, 0.95, 0.95, 0.95])
                                    ready_idx = ready_page_nums.index(view_pn) if view_pn in ready_page_nums else -1
                                    with vh1:
                                        st.markdown(f"##### 👁️ Live Page Viewer — Page {view_pn} (Lazy LRU Loaded)")
                                    with vh2:
                                        if st.button(
                                            "◀ Prev Ready",
                                            disabled=(ready_idx <= 0),
                                            key=f"pq_drawer_prev_{job_id_cur}_{view_pn}",
                                            width="stretch",
                                        ):
                                            st.session_state["active_live_view_page"] = (job_id_cur, ready_page_nums[ready_idx - 1])
                                            st.rerun()
                                    with vh3:
                                        if st.button(
                                            "Next Ready ▶",
                                            disabled=(ready_idx < 0 or ready_idx >= len(ready_page_nums) - 1),
                                            key=f"pq_drawer_next_{job_id_cur}_{view_pn}",
                                            width="stretch",
                                        ):
                                            st.session_state["active_live_view_page"] = (job_id_cur, ready_page_nums[ready_idx + 1])
                                            st.rerun()
                                    with vh4:
                                        if st.button(
                                            "✖ Close",
                                            key=f"pq_drawer_close_{job_id_cur}_{view_pn}",
                                            width="stretch",
                                        ):
                                            st.session_state.pop("active_live_view_page", None)
                                            st.rerun()

                                    if page_obj:
                                        vc1, vc2 = st.columns(2)
                                        with vc1:
                                            st.markdown("**Original Source**")
                                            st.text_area(
                                                "orig_drawer",
                                                value=_truncate_preview(str(page_obj.get("original_text") or "")),
                                                height=240,
                                                disabled=True,
                                                label_visibility="collapsed",
                                                key=f"pq_drawer_orig_{job_id_cur}_{view_pn}",
                                            )
                                        with vc2:
                                            st.markdown("**Converted Target Language**")
                                            st.text_area(
                                                "trans_drawer",
                                                value=_truncate_preview(str(page_obj.get("translated_text") or "")),
                                                height=240,
                                                disabled=True,
                                                label_visibility="collapsed",
                                                key=f"pq_drawer_trans_{job_id_cur}_{view_pn}",
                                            )
                                        g_full = page_obj.get("grammar_report")
                                        if isinstance(g_full, dict) and g_full.get("diff_html"):
                                            with st.expander(
                                                f"🔍 Grammar Diff for Page {view_pn} ({int(g_full.get('corrections_count', 0))} fix(es))",
                                                expanded=False,
                                            ):
                                                st.markdown(g_full["diff_html"], unsafe_allow_html=True)
                                    else:
                                        st.info(f"Page {view_pn} is still finalizing...")
                        else:
                            st.info("Waiting for the first page to complete...")

                    with tab_gram:
                        from services.ai_alignment_engine import (
                            get_suggested_grammar_and_alignment_models as _get_sug_gm_models,
                            run_grammar_check_and_benchmark as _run_gm_bench,
                        )

                        gm1, gm2, gm3 = st.columns(3)
                        gm1.metric("Pages Grammar-Checked", int(gram_summary.get("pages_checked", 0)))
                        gm2.metric("Total Grammar Fixes", int(gram_summary.get("total_corrections", 0)))
                        gm3.metric("Safety-Reverted Pages", int(gram_summary.get("reverted_pages", 0)))

                        _live_tgt_lg = str(latest.get("current_lang") or (targets[0] if targets else "hin"))
                        _gm_models = _get_sug_gm_models(probe_ollama=True)
                        _gm_m_ids = [m[0] for m in _gm_models]
                        _gm_m_lbls = {m[0]: m[1] for m in _gm_models}

                        # Interactive Grammar Re-Run & Benchmark Console
                        with st.container(border=True):
                            st.markdown("##### 🧪 Interactive Grammar Re-Run & Benchmark Console")
                            st.caption(
                                "Pick a suggested Grammar AI model below to re-check any ready page (or all ready pages), "
                                "apply safe grammar/punctuation improvements, and benchmark the Before → After score."
                            )
                            _gr_pns = ready_page_nums or sorted(int(k) for k in page_states.keys())
                            if _gr_pns:
                                gc1, gc2, gc3 = st.columns([2.1, 1.3, 1.5])
                                with gc1:
                                    _sel_gm_model = st.selectbox(
                                        "Suggested Grammar Model",
                                        options=_gm_m_ids,
                                        format_func=lambda k: _gm_m_lbls.get(k, k),
                                        key=f"live_gm_model_{latest['job_id']}",
                                    )
                                with gc2:
                                    _gm_scope = st.selectbox(
                                        "Page Scope",
                                        options=["all_ready"] + [str(p) for p in _gr_pns],
                                        format_func=lambda s: f"All Ready ({len(_gr_pns)} pg)" if s == "all_ready" else f"Page {s}",
                                        key=f"live_gm_scope_{latest['job_id']}",
                                    )
                                with gc3:
                                    st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
                                    if st.button(
                                        "🔄 Re-Run Grammar & Benchmark",
                                        type="primary",
                                        width="stretch",
                                        key=f"live_gm_rerun_btn_{latest['job_id']}",
                                    ):
                                        _target_pns = _gr_pns if _gm_scope == "all_ready" else [int(_gm_scope)]
                                        _gm_results = []
                                        _gpbar = st.progress(0.0, text=f"Benchmarking grammar with `{_sel_gm_model}`...")
                                        for _gi, _gpn in enumerate(_target_pns, start=1):
                                            _gpbar.progress(_gi / max(1, len(_target_pns)), text=f"Grammar check Page {_gpn}/{len(_target_pns)}...")
                                            _pg_obj = bg_runner.get_completed_page(current_user.tenant_id, latest["job_id"], _gpn) or {}
                                            _bres = _run_gm_bench(
                                                str(_pg_obj.get("original_text") or ""),
                                                str(_pg_obj.get("translated_text") or ""),
                                                target_lang=_live_tgt_lg,
                                                model_name=_sel_gm_model,
                                                page_number=_gpn,
                                            )
                                            if _bres["changed"]:
                                                bg_runner.update_completed_page(
                                                    current_user.tenant_id,
                                                    latest["job_id"],
                                                    _gpn,
                                                    translated_text=_bres["after_text"],
                                                )
                                            _gm_results.append(_bres)
                                        _gpbar.progress(1.0, text="Grammar benchmark complete!")
                                        st.session_state[f"live_gm_bench_res_{latest['job_id']}"] = _gm_results
                                        st.rerun()

                                _last_gm_bench = st.session_state.get(f"live_gm_bench_res_{latest['job_id']}")
                                if isinstance(_last_gm_bench, list) and _last_gm_bench:
                                    _avg_b = int(round(sum(r["before_score"] for r in _last_gm_bench) / len(_last_gm_bench)))
                                    _avg_a = int(round(sum(r["after_score"] for r in _last_gm_bench) / len(_last_gm_bench)))
                                    _chg_n = sum(1 for r in _last_gm_bench if r["changed"])
                                    st.success(
                                        f"🏆 **Grammar Benchmark Result (`{_last_gm_bench[0]['engine_used']}`):** "
                                        f"Readability **{_avg_b}/100 → {_avg_a}/100** ({_avg_a - _avg_b:+d}) · "
                                        f"**{_chg_n}/{len(_last_gm_bench)} page(s) improved** · Numbers 100% locked."
                                    )
                                    st.dataframe(
                                        [
                                            {
                                                "Page": r["page_number"],
                                                "Before": f"{r['before_score']}/100",
                                                "After": f"{r['after_score']}/100",
                                                "Delta": f"{r['delta']:+d}",
                                                "Improved": "✅ Yes" if r["changed"] else "— Clean",
                                                "Time": f"{r['elapsed_seconds']}s",
                                            }
                                            for r in _last_gm_bench
                                        ],
                                        width="stretch",
                                        hide_index=True,
                                    )
                                    for _r in _last_gm_bench[:3]:
                                        if _r["changed"]:
                                            st.markdown(f"**Page {_r['page_number']} Word-Level Diff:**")
                                            st.markdown(_r["diff_html"], unsafe_allow_html=True)
                            else:
                                st.info("Waiting for the first page to complete so you can run & benchmark Grammar Check.")

                        gram_pages = [
                            pn for pn in sorted(page_states.keys())
                            if isinstance((page_states.get(pn) or {}).get("grammar_report"), dict)
                        ]
                        if gram_pages:
                            with st.expander("📋 Stage 3 Inline Rule Report (Per Page)", expanded=False):
                                sel_gpn = st.selectbox(
                                    "Inspect Stage 3 Grammar Report",
                                    options=gram_pages,
                                    index=len(gram_pages) - 1,
                                    format_func=lambda x: f"Page {x}",
                                    key=f"live_gram_sel_{latest['job_id']}",
                                )
                                lazy_g_page = bg_runner.get_completed_page(current_user.tenant_id, latest["job_id"], sel_gpn) or {}
                                g_rep = lazy_g_page.get("grammar_report") or page_states[sel_gpn]["grammar_report"]
                                st.caption(
                                    f"**Rule Family:** `{g_rep.get('rule_family', '')}` · "
                                    f"**Fixes:** `{int(g_rep.get('corrections_count', 0))}` · "
                                    f"**Safety Gate:** `{str(g_rep.get('safety_status', 'passed')).upper()}` · "
                                    f"**Elapsed:** `{g_rep.get('elapsed_ms', 0)} ms`"
                                )
                                if g_rep.get("rule_labels"):
                                    st.markdown("**Rules Fired:** " + " · ".join(f"`{lbl}`" for lbl in g_rep["rule_labels"]))
                                if g_rep.get("safety_warnings"):
                                    st.warning("Safety Guard Notice: " + "; ".join(g_rep["safety_warnings"]))
                                st.markdown(g_rep.get("diff_html", ""), unsafe_allow_html=True)

                    with tab_prev:
                        if ready_page_nums:
                            _pv_top1, _pv_top2 = st.columns([2.0, 1.8])
                            with _pv_top1:
                                sel_pn = st.selectbox(
                                    "Select Page to Inspect Alignment",
                                    options=ready_page_nums,
                                    index=len(ready_page_nums) - 1,
                                    format_func=lambda x: f"Page {x}",
                                    key=f"live_prev_sel_{latest['job_id']}",
                                )
                            with _pv_top2:
                                st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
                                if st.button(
                                    f"📐 Open Full-Page Alignment Viewer & AI Aligner (Page {sel_pn})",
                                    type="primary",
                                    width="stretch",
                                    key=f"live_open_align_dlg_{latest['job_id']}",
                                ):
                                    st.session_state["_open_alignment_dialog_req"] = {
                                        "job_id": latest["job_id"],
                                        "page_number": int(sel_pn),
                                    }
                                    st.rerun()

                            p_obj = bg_runner.get_completed_page(current_user.tenant_id, latest["job_id"], sel_pn) or {}
                            from services.ai_alignment_engine import score_alignment_parity as _score_ap_prev
                            _live_tgt_pv = str(latest.get("current_lang") or (targets[0] if targets else "hin"))
                            _ap_prev = _score_ap_prev(
                                str(p_obj.get("original_text") or ""),
                                str(p_obj.get("translated_text") or ""),
                                target_lang=_live_tgt_pv,
                                current_alignment=str(p_obj.get("alignment") or "justify"),
                            )
                            st.caption(
                                f"📐 **Page {sel_pn} Alignment Parity vs Input:** **`{_ap_prev['parity_score']}%`** · "
                                f"Paragraphs: Input `{_ap_prev['input_blueprint']['paragraph_count']}` vs Output `{_ap_prev['output_paragraphs']}` · "
                                "Click **📐 Open Full-Page Alignment Viewer & AI Aligner** above for spacious side-by-side layout view & 1-click AI alignment."
                            )
                        if ev_log:
                            st.caption("Recent workflow events:")
                            st.code("\n".join(ev_log[-6:]), language="text")

                # Trigger Full-Width Side-by-Side Alignment Viewer Pop-Up when requested
                _align_req = st.session_state.get("_open_alignment_dialog_req")
                if isinstance(_align_req, dict) and _align_req.get("job_id") == latest["job_id"] and ready_page_nums:
                    from services.alignment_viewer_ui import show_side_by_side_alignment_dialog

                    _dlg_tgt_lg = str(latest.get("current_lang") or (targets[0] if targets else "hin"))
                    show_side_by_side_alignment_dialog(
                        job_id=latest["job_id"],
                        filename=latest["original_filename"],
                        target_lang=_dlg_tgt_lg,
                        page_numbers=ready_page_nums,
                        initial_page=int(_align_req.get("page_number") or ready_page_nums[0]),
                        load_page_fn=lambda pn: bg_runner.get_completed_page(current_user.tenant_id, latest["job_id"], pn),
                        save_page_fn=lambda pn, txt, alg: bg_runner.update_completed_page(
                            current_user.tenant_id, latest["job_id"], pn, translated_text=txt, alignment=alg
                        ),
                    )

    elif status == "completed" and st.session_state.get("last_loaded_bg_job_id") != latest["job_id"]:
        # Auto-attach completed multi-language bundle so Step 3 & Step 4 appear immediately
        res_auto = latest.get("result_bundle")
        attached_now = False
        if isinstance(res_auto, dict) and "languages" in res_auto:
            st.session_state["multi_bundle"] = res_auto
            first_lg = res_auto["target_langs"][0]
            st.session_state["processed_bundle"] = res_auto["languages"][first_lg]
            st.session_state["word_active_lang"] = first_lg
            st.session_state["last_loaded_bg_job_id"] = latest["job_id"]
            attached_now = True
        elif isinstance(res_auto, dict) and "pages" in res_auto:
            st.session_state["processed_bundle"] = res_auto
            st.session_state["last_loaded_bg_job_id"] = latest["job_id"]
            attached_now = True

        if attached_now and in_fragment:
            try:
                st.rerun(scope="app")
            except TypeError:
                st.rerun()

        with st.container(border=True):
            st.markdown(
                build_workflow_stepper_html(
                    stage_num=6,
                    status="completed",
                    source_lang=latest.get("source_lang", "eng"),
                    target_langs=targets,
                    language_status={t: "done" for t in targets},
                ),
                unsafe_allow_html=True,
            )
            bc1, bc2 = st.columns([4.2, 1.5])
            with bc1:
                st.success(
                    f"✅ Conversion finished for `{latest['original_filename']}` "
                    f"in {format_duration(latest['elapsed_seconds'])} — ready for Proofreading & Publish!"
                )
            with bc2:
                if st.button("📥 Load into Step 3 / Studio", type="primary", key=f"bg_load_{latest['job_id']}"):
                    res = latest.get("result_bundle")
                    if isinstance(res, dict) and "languages" in res:
                        st.session_state["multi_bundle"] = res
                        first_lg = res["target_langs"][0]
                        st.session_state["processed_bundle"] = res["languages"][first_lg]
                        st.session_state["word_active_lang"] = first_lg
                    elif isinstance(res, dict) and "pages" in res:
                        st.session_state["processed_bundle"] = res
                    else:
                        partial_b = bg_runner.get_partial_editor_bundle(current_user.tenant_id, latest["job_id"])
                        if partial_b:
                            st.session_state["processed_bundle"] = partial_b
                            st.session_state["word_active_lang"] = partial_b.get("target_lang", "hin")
                    st.session_state["last_loaded_bg_job_id"] = latest["job_id"]
                    st.rerun()
    elif status in ("cancelled", "interrupted") and st.session_state.get("dismissed_bg_err_id") != latest["job_id"]:
        ready_pnums_int = sorted(int(x) for x in (latest.get("completed_page_numbers") or []))
        preserved_cnt = int(latest.get("completed_pages_count") or len(ready_pnums_int))
        is_interrupted = (status == "interrupted")
        with st.container(border=True):
            cc1, cc2, cc3 = st.columns([3.4, 1.5, 0.9])
            with cc1:
                if is_interrupted:
                    st.warning(
                        f"🔄 Server restarted during `{latest['original_filename']}` — "
                        f"**{preserved_cnt} completed page(s)** were preserved on disk and can be viewed below or loaded into Studio."
                    )
                else:
                    st.warning(
                        f"⏹️ Conversion stopped for `{latest['original_filename']}` — "
                        f"**{preserved_cnt} completed page(s)** preserved."
                    )
            with cc2:
                if st.button("📥 Load Preserved Pages", type="primary", key=f"bg_load_part_{latest['job_id']}"):
                    partial_b = bg_runner.get_partial_editor_bundle(current_user.tenant_id, latest["job_id"])
                    if partial_b:
                        st.session_state["processed_bundle"] = partial_b
                        st.session_state["word_active_lang"] = partial_b.get("target_lang", "hin")
                    st.session_state["dismissed_bg_err_id"] = latest["job_id"]
                    st.rerun()
            with cc3:
                if st.button("Dismiss", key=f"bg_dismiss_can_{latest['job_id']}"):
                    st.session_state["dismissed_bg_err_id"] = latest["job_id"]
                    st.rerun()
            if ready_pnums_int:
                with st.expander(f"👁️ View Preserved Completed Pages ({preserved_cnt} page(s))", expanded=False):
                    sel_int_pn = st.selectbox(
                        "Select Completed Page to View",
                        options=ready_pnums_int,
                        format_func=lambda x: f"Page {x}",
                        key=f"int_view_sel_{latest['job_id']}",
                    )
                    int_pg = bg_runner.get_completed_page(current_user.tenant_id, latest["job_id"], int(sel_int_pn))
                    if int_pg:
                        ic1, ic2 = st.columns(2)
                        with ic1:
                            st.markdown("**Original Source**")
                            st.text_area(
                                "int_orig",
                                value=str(int_pg.get("original_text") or ""),
                                height=200,
                                disabled=True,
                                label_visibility="collapsed",
                                key=f"int_orig_{latest['job_id']}_{sel_int_pn}",
                            )
                        with ic2:
                            st.markdown("**Converted Target Language**")
                            st.text_area(
                                "int_trans",
                                value=str(int_pg.get("translated_text") or ""),
                                height=200,
                                disabled=True,
                                label_visibility="collapsed",
                                key=f"int_trans_{latest['job_id']}_{sel_int_pn}",
                            )
    elif status == "failed" and st.session_state.get("dismissed_bg_err_id") != latest["job_id"]:
        with st.container(border=True):
            st.markdown(
                build_workflow_stepper_html(
                    stage_num=stage_num,
                    status="failed",
                    source_lang=latest.get("source_lang", "eng"),
                    target_langs=targets,
                    language_status=lang_status,
                ),
                unsafe_allow_html=True,
            )
            _err_msg_txt = str(latest.get("error_message") or "Unknown error")
            st.error(
                f"❌ Conversion failed (`{latest['original_filename']}`): {_err_msg_txt}"
            )
            # 1-Click Recovery CTA Buttons (auto-detect best genuinely ready model on disk)
            _fail_src = str(latest.get("source_lang") or "eng")
            _fail_tgt = str((targets or ["hin"])[0])
            _ready_alts = [
                m
                for m in list_available_translation_models(
                    _fail_src,
                    _fail_tgt,
                    allow_online_ai=False,
                    probe_ollama=False,
                    models_root=PROJECT_ROOT / "models",
                )
                if m.get("ready")
            ]
            _best_alt = _ready_alts[0] if _ready_alts else None
            _is_adm_err = str(getattr(current_user, "role", "") or "").lower() == "admin"

            cta1, cta2, cta3 = st.columns([2.1, 1.5, 0.9])
            with cta1:
                if _best_alt is not None:
                    if st.button(
                        f"🔄 Switch to {_best_alt['label']} & Retry →",
                        type="primary",
                        width="stretch",
                        key=f"bg_cta_switch_retry_{latest['job_id']}",
                    ):
                        st.session_state["_pending_translation_model_id"] = _best_alt["model_id"]
                        st.session_state.pop("_preflight_selected_primary_model", None)
                        st.session_state.pop("pf_dialog_primary_model", None)
                        st.session_state["dismissed_bg_err_id"] = latest["job_id"]
                        st.session_state["_preflight_modal_open"] = True
                        st.session_state["_preflight_dismissed_sig"] = ""
                        request_tab_navigation(st.session_state, "translate")
                        st.rerun()
                else:
                    if st.button(
                        "📖 Review Settings & Retry →",
                        type="primary",
                        width="stretch",
                        key=f"bg_cta_retry_{latest['job_id']}",
                    ):
                        st.session_state["dismissed_bg_err_id"] = latest["job_id"]
                        request_tab_navigation(st.session_state, "translate")
                        st.rerun()
            with cta2:
                if _is_adm_err:
                    if st.button(
                        "📦 Open Admin Model Checklist",
                        width="stretch",
                        key=f"bg_cta_admin_models_{latest['job_id']}",
                    ):
                        st.session_state["dismissed_bg_err_id"] = latest["job_id"]
                        request_tab_navigation(st.session_state, "gov")
                        st.rerun()
            with cta3:
                if st.button("✖️ Dismiss", width="stretch", key=f"bg_dismiss_{latest['job_id']}"):
                    st.session_state["dismissed_bg_err_id"] = latest["job_id"]
                    st.rerun()


def _render_bg_tracker_body(
    *,
    current_user: AuthenticatedUser,
    bg_runner: BackgroundJobRunner,
    in_fragment: bool = False,
) -> None:
    """The running conversion comes first, so that finished work never pushes it out of sight."""
    durable_snap = bg_runner.get_active_and_recent_for_user(
        user_id=current_user.user_id,
        tenant_id=current_user.tenant_id,
        limit=10,
    )
    _render_live_conversion(
        current_user=current_user, bg_runner=bg_runner, durable_snap=durable_snap, in_fragment=in_fragment
    )
    _render_completed_while_away(current_user=current_user, bg_runner=bg_runner, durable_snap=durable_snap)


def _render_background_conversion_banner(
    *,
    current_user: AuthenticatedUser,
    bg_runner: BackgroundJobRunner,
) -> None:
    """
    Persistent, auto-refreshing visual workflow tracker rendered above all tabs.
    Uses `@st.fragment(run_every="2s")` while a job is actively running so switching
    or working in other tabs NEVER loses progress view or resets user edits.
    Also bootstraps authoritative durable jobs on login/reload (Completed While Away & checkpoints).
    """
    jobs = bg_runner.list_jobs(
        current_user.tenant_id,
        include_page_bodies=False,
        user_id=current_user.user_id,
    )
    durable_snap = bg_runner.get_active_and_recent_for_user(
        user_id=current_user.user_id,
        tenant_id=current_user.tenant_id,
        limit=10,
    )
    has_durable = bool(
        durable_snap.get("completed_unviewed") or durable_snap.get("resumable_jobs")
    )
    if not jobs and not has_durable:
        return
    latest_status = (_conversion_to_show(jobs) or {}).get("status")
    if (
        latest_status in ("queued", "running", "pausing", "resuming", "stopping")
        and hasattr(st, "fragment")
        and bg_runner.may_run(current_user.tenant_id, current_user.user_id, "translator")
    ):
        @st.fragment(run_every="2s")
        def _live_poll_fragment() -> None:
            # A fragment refresh skips the page's own checks.
            if not bg_runner.may_run(current_user.tenant_id, current_user.user_id, "translator"):
                st.rerun(scope="app")
            _render_bg_tracker_body(
                current_user=current_user,
                bg_runner=bg_runner,
                in_fragment=True,
            )

        _live_poll_fragment()
    else:
        _render_bg_tracker_body(
            current_user=current_user,
            bg_runner=bg_runner,
            in_fragment=False,
        )


def _render_other_conversion(*, current_user: AuthenticatedUser, bg_runner: BackgroundJobRunner, job_id: str) -> None:
    """In the Studio: the book that is being converted meanwhile, with the same figures as everywhere else."""
    job = bg_runner.get_job(current_user.tenant_id, job_id, user_id=current_user.user_id, include_page_bodies=False)
    # A fragment refresh skips the page's own checks.
    if job is None or not bg_runner.may_run(current_user.tenant_id, current_user.user_id, "studio_proofread"):
        return
    ready = int(job.get("completed_pages_count") or 0)
    text_col, button_col = st.columns([3.0, 1.4])
    with text_col:
        if job.get("status") == "running":
            st.info(
                f"🔄 Another book is being converted: `{job['original_filename']}` · "
                f"**{float(job.get('fraction') or 0.0) * 100:.0f}%** · {job.get('message') or ''}"
            )
        else:
            st.info(f"`{job['original_filename']}` is no longer being converted. Open it from My History.")
    with button_col:
        if st.button(
            "👀 Inspect Completed Pages",
            disabled=not ready,
            key="studio_load_partial_btn",
            help="Opens the pages that are ready. A book on the H100 can be opened when it is finished.",
        ):
            partial = bg_runner.get_partial_editor_bundle(current_user.tenant_id, job_id, user_id=current_user.user_id)
            if partial:
                st.session_state["processed_bundle"] = partial
                st.session_state.pop("studio_local_bundle", None)
                st.rerun()


def _render_word_studio_tab(
    *,
    processed_bundle: Optional[Dict[str, Any]],
    multi_bundle: Optional[Dict[str, Any]] = None,
    code_to_label: Optional[Dict[str, str]] = None,
    session_token: str,
    auth_db: AuthDatabase,
    storage_manager: StorageManager,
    current_user: Optional[AuthenticatedUser] = None,
    bg_runner: Optional[BackgroundJobRunner] = None,
    allow_online_ai: bool = True,
    ai_corr_studio_enabled: bool = False,
) -> None:
    """
    Renders the Phase 8 MS Word–style Live Proofreading Studio:
    - Source Picker: Active/Completed Conversion Job (including live partial pages while running!)
      OR any file from the user's tenant-isolated Local Book Folder
    - Multi-language switcher & Proofreading Complete toggle
    - Expanded MS Word Document Ribbon (alignment, font family, size, line/paragraph spacing,
      margins, header/footer, page numbers, quick cleanup buttons, Save to Book Folder)
    - Split-view editor + live Word paper print preview
    - Editing Suggestions & Better Word Choices (Accept / Reject)
    - Local Offline AI Formatting & Proofreading Assistant (Ollama loopback + offline fallback)
    - Optional Suggested Cloud AI Model (Claude / ChatGPT / Gemini / DeepSeek) overall polish
    """
    lang_label = lambda code: (code_to_label or {}).get(code, code)

    # ---- Source Picker: Active Conversion / Completed Job vs Local Book Folder ----
    with st.container(border=True):
        st.markdown("##### 📂 Proofreading Source — Active Job or Local Book Folder")
        sp1, sp2 = st.columns([1.4, 2.6])
        with sp1:
            _pend_sm = st.session_state.pop("_pending_studio_source_mode", None)
            if _pend_sm in ("conversion", "local_file"):
                st.session_state["studio_source_mode"] = _pend_sm
            source_mode = st.radio(
                "Choose what to proofread right now",
                options=["conversion", "local_file"],
                index=1 if (st.session_state.get("studio_local_bundle") is not None and processed_bundle is None and multi_bundle is None) else 0,
                format_func=lambda m: "🔄 Active / Completed Conversion" if m == "conversion" else "📂 Local Book Folder File",
                horizontal=True,
                key="studio_source_mode",
            )

        with sp2:
            if source_mode == "local_file":
                try:
                    ctx_list = auth_db.mint_verified_context_for_session(session_token)
                    editable_files = list_tenant_editable_files(ctx_list, storage_manager)
                except Exception as exc:
                    editable_files = []
                    st.error(f"Could not list local files: {sanitize_error_message(exc)}")

                if not editable_files:
                    st.info("No editable files (.pdf, .txt, .md, .json) found in your Book Folder yet. Export or save a book first.")
                else:
                    fc1, fc2 = st.columns([3.0, 1.2])
                    with fc1:
                        chosen_file = st.selectbox(
                            "Select File from Your Private Book Folder",
                            options=editable_files,
                            format_func=lambda f: f"{f['display_label']} ({f['size_kb']} KB)",
                            key="studio_local_file_select",
                        )
                        # Auto-load the selected Book Library file immediately when selection changes
                        if chosen_file and st.session_state.get("_studio_loaded_local_path") != chosen_file["path"]:
                            try:
                                ctx_auto = auth_db.mint_verified_context_for_session(session_token)
                                _auto_loaded = load_local_file_into_editor_bundle(
                                    chosen_file["path"],
                                    ctx=ctx_auto,
                                    storage_manager=storage_manager,
                                )
                                st.session_state["studio_local_bundle"] = _auto_loaded
                                st.session_state["_studio_loaded_local_path"] = chosen_file["path"]
                                st.session_state.pop("word_active_page", None)
                            except Exception as _auto_exc:
                                st.session_state.pop("studio_local_bundle", None)
                                st.session_state["_studio_loaded_local_path"] = chosen_file["path"]
                                st.error(f"Could not load `{chosen_file['display_label']}`: {sanitize_error_message(_auto_exc)}")
                    with fc2:
                        st.write("")
                        if st.button("📂 Reload into Studio", type="primary", key="studio_load_local_btn"):
                            try:
                                ctx_ld = auth_db.mint_verified_context_for_session(session_token)
                                loaded = load_local_file_into_editor_bundle(
                                    chosen_file["path"],
                                    ctx=ctx_ld,
                                    storage_manager=storage_manager,
                                )
                                st.session_state["studio_local_bundle"] = loaded
                                st.session_state["_studio_loaded_local_path"] = chosen_file["path"]
                                st.session_state.pop("word_active_page", None)
                                st.success(f"Loaded `{loaded['original_filename']}` ({loaded['page_count']} page(s)).")
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Failed to load file: {sanitize_error_message(exc)}")
            elif source_mode == "conversion":
                # Always show which active/completed book needs proofreading right now
                _cur_conv_b = processed_bundle
                if _cur_conv_b is None and isinstance(multi_bundle, dict) and isinstance(multi_bundle.get("languages"), dict) and multi_bundle["languages"]:
                    _cur_conv_b = next(iter(multi_bundle["languages"].values()), None)
                if isinstance(_cur_conv_b, dict) and _cur_conv_b.get("pages"):
                    _cb_name = str(_cur_conv_b.get("original_filename") or _cur_conv_b.get("book_context") or "Converted Book")
                    _cb_lang = lang_label(str(_cur_conv_b.get("target_lang") or ""))
                    _cb_pgs = len(_cur_conv_b.get("pages") or [])
                    _cb_done = bool(_cur_conv_b.get("proofreading_complete"))
                    st.info(
                        f"📖 **Book to Proofread:** `{_cb_name}` · **{_cb_pgs} page(s)** · "
                        f"Target: `{_cb_lang}` · Status: **{'✅ Proofreading Complete' if _cb_done else '⏳ Proofreading Pending'}**"
                    )
                if bg_runner is not None and current_user is not None:
                    all_bg = bg_runner.list_jobs(
                        current_user.tenant_id, active_only=False, include_page_bodies=False, user_id=current_user.user_id
                    )
                    active_bg = [j for j in all_bg if j.get("status") == "running" and not _is_studio_job(j)]
                    completed_bg = [j for j in all_bg if j.get("status") == "completed" and j.get("result_bundle")]
                    if active_bg:
                        _live_id = active_bg[0]["job_id"]

                        def _other_conversion() -> None:
                            _render_other_conversion(current_user=current_user, bg_runner=bg_runner, job_id=_live_id)

                        st.fragment(_other_conversion, run_every="3s")()
                    elif completed_bg:
                        latest_done = completed_bg[0]
                        if processed_bundle is None and multi_bundle is None:
                            res_done = latest_done["result_bundle"]
                            if isinstance(res_done, dict) and "languages" in res_done:
                                multi_bundle = res_done
                                first_lg = res_done["target_langs"][0]
                                processed_bundle = res_done["languages"][first_lg]
                                st.session_state["multi_bundle"] = multi_bundle
                                st.session_state["processed_bundle"] = processed_bundle
                                st.session_state["word_active_lang"] = first_lg
                            elif isinstance(res_done, dict) and "pages" in res_done:
                                processed_bundle = res_done
                                st.session_state["processed_bundle"] = processed_bundle
                        cc1, cc2 = st.columns([3.0, 1.4])
                        with cc1:
                            picked_done = st.selectbox(
                                "Completed Conversion Jobs Ready to Proofread",
                                options=completed_bg,
                                format_func=lambda j: f"📖 {j['original_filename']} ({', '.join(j.get('target_langs') or [])})",
                                key="studio_completed_job_select",
                            )
                        with cc2:
                            st.write("")
                            if st.button("📝 Load Book", type="primary", key="studio_open_completed_btn"):
                                res_p = picked_done["result_bundle"]
                                if isinstance(res_p, dict) and "languages" in res_p:
                                    st.session_state["multi_bundle"] = res_p
                                    first_lg = res_p["target_langs"][0]
                                    st.session_state["processed_bundle"] = res_p["languages"][first_lg]
                                    st.session_state["word_active_lang"] = first_lg
                                elif isinstance(res_p, dict) and "pages" in res_p:
                                    st.session_state["processed_bundle"] = res_p
                                st.session_state.pop("studio_local_bundle", None)
                                st.rerun()
                    elif not (isinstance(_cur_conv_b, dict) and _cur_conv_b.get("pages")):
                        st.info("No converted book loaded yet. Convert a book in **📖 Translate & Convert** or choose **📂 Local Book Folder File**.")

    active_lang: Optional[str] = None
    active_bundle: Optional[Dict[str, Any]] = None
    editing_local_file = (source_mode == "local_file")

    if editing_local_file:
        active_bundle = st.session_state.get("studio_local_bundle")
        if active_bundle is None or not active_bundle.get("pages"):
            st.info(
                "Select a file from **Your Private Book Folder** above (or click **📂 Reload into Studio**) "
                "to open it here for proofreading."
            )
            return
        st.info(
            f"📂 **Editing Local Book Folder File:** `{active_bundle.get('original_filename', '')}` · "
            f"**{len(active_bundle.get('pages') or [])} page(s)**"
        )
    else:
        active_bundle = processed_bundle
        if multi_bundle and multi_bundle.get("languages"):
            avail_langs = list(multi_bundle.get("target_langs") or multi_bundle["languages"].keys())
            if "word_active_lang" not in st.session_state or st.session_state["word_active_lang"] not in avail_langs:
                st.session_state["word_active_lang"] = avail_langs[0]

            with st.container(border=True):
                lc1, lc2, lc3 = st.columns([2.0, 2.0, 1.8])
                with lc1:
                    chosen_lang = st.selectbox(
                        "Active Target Language",
                        options=avail_langs,
                        index=avail_langs.index(st.session_state["word_active_lang"]),
                        format_func=lambda lg: (
                            f"{'✅' if multi_bundle['languages'][lg].get('proofreading_complete') else '⏳'} "
                            f"{lang_label(lg)}"
                        ),
                        key="word_lang_select",
                    )
                    if chosen_lang != st.session_state["word_active_lang"]:
                        st.session_state["word_active_lang"] = chosen_lang
                        st.session_state.pop("word_active_page", None)
                        st.rerun()
                    active_lang = chosen_lang
                    active_bundle = multi_bundle["languages"][active_lang]

                completed_count = sum(
                    1 for lg in avail_langs if multi_bundle["languages"][lg].get("proofreading_complete")
                )
                is_cur_done = bool(active_bundle.get("proofreading_complete"))
                _has_saved_disk = bool(
                    active_bundle.get("saved_to_library")
                    or active_bundle.get("published_files")
                    or active_bundle.get("exact_copy_artifact")
                )

                with lc2:
                    st.metric(
                        "Languages Proofread",
                        f"{completed_count} / {len(avail_langs)} Language(s)",
                        "✅ Saved in Library" if (is_cur_done and _has_saved_disk) else ("⏳ Click Stage 5 Save to Library" if is_cur_done else "Complete Steps 1–5 Below"),
                    )
                with lc3:
                    if is_cur_done and _has_saved_disk:
                        st.success(f"✅ {lang_label(active_lang)} Saved in Library")
                        if st.button("📚 Open Book Library →", type="primary", width="stretch", key=f"word_top_goto_lib_{active_lang}"):
                            st.session_state["_pending_books_reset_filters"] = True
                            request_tab_navigation(st.session_state, "books")
                            st.rerun()
                    else:
                        st.info("Follow the unified **5-Stage Studio** below → Click **Stage 5: Save to Library** to publish.")

    if active_bundle is None or not active_bundle.get("pages"):
        st.info(
            "Step 1 required: Upload and convert a document in **📖 Translate & Convert** first. "
            "Once processed, your book will appear here for 1-click full-book proofreading."
        )
        if st.button("📖 Go to Step 1: Translate & Convert →", type="primary", key="word_empty_go_translate"):
            request_tab_navigation(st.session_state, "translate")
            st.rerun()
        return

    # Show 1-click status notice cleanly above the unified 5-Stage Studio
    _top_notice = st.session_state.pop("studio_action_notice", None)
    if _top_notice:
        _nlvl, _nmsg = _top_notice
        getattr(st, _nlvl if _nlvl in ("success", "warning", "error", "info") else "info")(_nmsg)

    # Approvals and corrections of this book that are on disk come back after a reload or a restart.
    _page_store = None
    if current_user is not None:
        _page_store = StudioPageStore(
            auth_db.db_path,
            tenant_id=current_user.tenant_id,
            doc_key=f"{active_bundle.get('doc_stem', 'doc')}_{active_lang or active_bundle.get('target_lang', 'tgt')}",
            session=st.session_state,
        )
        try:
            _restored_n = _page_store.restore_pages(active_bundle)
            if _restored_n:
                st.info(f"💾 Your saved approvals and corrections were restored on {_restored_n} page(s).")
        except Exception as _restore_exc:
            record_runtime_incident("web_app", "restore_studio_pages", _restore_exc, context="page editor", severity="error")
            st.error("Your saved approvals and corrections could not be loaded. Please reload the app before you go on.")

    def _save_changed_pages() -> None:
        if _page_store is None:
            return
        try:
            _page_store.save_changed_pages(active_bundle)
        except Exception as _save_exc:
            record_runtime_incident("web_app", "save_studio_pages", _save_exc, context="page editor", severity="error")
            st.session_state["studio_action_notice"] = (
                "error",
                "Your last change is only in this browser tab, because it could not be saved. Do not reload the page.",
            )

    # ---- Guided 5-Step AI Book Enhancement Studio + Full-Book Document Viewer ----
    with st.container(border=True):
        from services.runtime_secrets import get_runtime_secrets_service as _get_rts_top
        _rts_top_sum = _get_rts_top().get_active_ai_subsystem_summary()
        _bk_title_top = str(active_bundle.get("original_filename") or active_bundle.get("book_context") or "Current Book")
        _bk_lang_top = str(active_bundle.get("target_lang") or "hin")
        _bk_pg_cnt = len(active_bundle.get("pages") or [])
        _lk_top = active_lang or _bk_lang_top
        from services.book_quality_benchmark import classify_bundle_empty_triage as _classify_empty_triage
        _empty_triage = _classify_empty_triage(active_bundle)
        _is_catastrophic_empty = bool(_empty_triage.get("is_catastrophic_empty"))
        _origin_route_lbl = str(
            active_bundle.get("origin_route")
            or ("Local Book Folder File" if editing_local_file else "Active Translation Job")
        )
        _jid_short = str(active_bundle.get("job_id") or "")[:12] or "local-draft"
        st.caption(
            f"📍 **Route:** `{_origin_route_lbl}` → **Page Editing Studio** · "
            f"**Job ID:** `{_jid_short}` · **Language:** `{lang_label(_lk_top)}` · "
            f"**Coverage:** `{_empty_triage.get('translated_pages', 0)}/{_bk_pg_cnt}` page(s) "
            f"(`{_empty_triage.get('output_words', 0):,}` translated words)"
        )

        if _is_catastrophic_empty:
            st.error(
                f"🚨 **BROKEN / EMPTY TRANSLATION DETECTED — RECOMMENDED: DELETE PERMANENTLY & MOVE TO NEXT JOB**\n\n"
                f"Input has **{_empty_triage.get('input_words', 0):,} words**, but output has only "
                f"**{_empty_triage.get('output_words', 0):,} translated words** "
                f"(`{_empty_triage.get('translated_pages', 0)}/{_bk_pg_cnt}` pages). "
                "AI polishing or Auto-Fix cannot repair an empty translation. "
                "Your original **Source Book PDF** will remain safe in Book Library."
            )
            _del_confirm_k = f"_confirm_perm_del_broken_{_jid_short}_{_lk_top}"
            _tc1, _tc2 = st.columns([1.8, 1.4])
            with _tc1:
                if not st.session_state.get(_del_confirm_k):
                    if st.button(
                        "🗑️ Permanently Delete Broken Job & Move to Next Job",
                        type="primary",
                        width="stretch",
                        key=f"studio_perm_del_init_{_jid_short}_{_lk_top}",
                    ):
                        st.session_state[_del_confirm_k] = True
                        st.rerun()
                else:
                    _dc1, _dc2 = st.columns(2)
                    with _dc1:
                        if st.button(
                            "✅ Confirm Permanent Delete",
                            type="primary",
                            width="stretch",
                            key=f"studio_perm_del_confirm_{_jid_short}_{_lk_top}",
                        ):
                            from services.book_lineage_store import get_book_lineage_store as _get_bls_del
                            from services.durable_job_store import get_default_durable_job_store as _get_djs_del
                            from services.job_recovery import permanently_delete_broken_job_and_artifacts as _perm_del_broken
                            _del_res = _perm_del_broken(
                                active_bundle,
                                tenant_id=current_user.tenant_id if current_user else "default",
                                user_id=current_user.user_id if current_user else "anonymous",
                                durable_store=_get_djs_del(),
                                auth_db=auth_db,
                                lineage_store=_get_bls_del(),
                                bg_runner=bg_runner if bg_runner is not None else _get_cached_background_job_runner(),
                            )
                            st.session_state.pop(_del_confirm_k, None)
                            for _clr_k in (
                                "processed_bundle",
                                "multi_bundle",
                                "studio_local_bundle",
                                "active_bg_job_id",
                                "active_journey_job_id",
                                "segments",
                                "studio_full_book_viewer_open",
                            ):
                                st.session_state.pop(_clr_k, None)
                            st.session_state["_pending_books_reset_filters"] = True
                            request_tab_navigation(
                                st.session_state,
                                "books",
                                notice=(
                                    f"🗑️ Permanently deleted broken job (`{_bk_title_top}` · "
                                    f"{len(_del_res.get('deleted_files') or [])} broken artifact(s) removed). "
                                    "Original Source Book is preserved — select your next job below."
                                ),
                            )
                            st.rerun()
                    with _dc2:
                        if st.button("Cancel", width="stretch", key=f"studio_perm_del_cancel_{_jid_short}_{_lk_top}"):
                            st.session_state.pop(_del_confirm_k, None)
                            st.rerun()
            with _tc2:
                if st.button(
                    "🔄 Discard Draft & Re-Translate Fresh",
                    width="stretch",
                    key=f"studio_discard_retranslate_{_jid_short}_{_lk_top}",
                ):
                    from services.book_lineage_store import get_book_lineage_store as _get_bls_rt
                    from services.durable_job_store import get_default_durable_job_store as _get_djs_rt
                    from services.job_recovery import permanently_delete_broken_job_and_artifacts as _perm_del_rt
                    _perm_del_rt(
                        active_bundle,
                        tenant_id=current_user.tenant_id if current_user else "default",
                        user_id=current_user.user_id if current_user else "anonymous",
                        durable_store=_get_djs_rt(),
                        auth_db=auth_db,
                        lineage_store=_get_bls_rt(),
                        bg_runner=bg_runner if bg_runner is not None else _get_cached_background_job_runner(),
                    )
                    for _clr_k in ("processed_bundle", "multi_bundle", "studio_local_bundle", "active_bg_job_id"):
                        st.session_state.pop(_clr_k, None)
                    request_tab_navigation(
                        st.session_state,
                        "translate",
                        notice=f"🔄 Discarded empty draft for `{_bk_title_top}`. Select your Source Book from Library to start a clean fresh translation.",
                    )
                    st.rerun()
            return

        _scard = compute_book_quality_scorecard(active_bundle)
        _sd = _scard["steps_done"]
        _steps_done_n = sum(1 for v in _sd.values() if v)
        _default_studio_ai_m = (
            str(st.session_state.get("sidebar_frontier_literary_model") or _rts_top_sum.get("do_polish_model") or DEFAULT_FRONTIER_LITERARY_MODEL)
            if isinstance(_rts_top_sum, dict) and _rts_top_sum.get("do_inference_configured")
            else "qwen2.5:1.5b-instruct"
        )
        _chosen_ai_m = st.session_state.get("studio_local_llm_model") or _default_studio_ai_m

        def _sync_bundle_state() -> None:
            _save_changed_pages()
            for _apg in active_bundle.get("pages", []):
                _apn = int(_apg.get("page_number", 0))
                if _apn > 0:
                    st.session_state[f"_pending_sync_word_edit_{_lk_top}_{_apn}"] = _apg.get("translated_text", "")
            if editing_local_file:
                st.session_state["studio_local_bundle"] = active_bundle
            elif multi_bundle and active_lang:
                multi_bundle["languages"][active_lang] = active_bundle
                st.session_state["multi_bundle"] = multi_bundle
            st.session_state["processed_bundle"] = active_bundle

        st.markdown(f"##### ✨ Guided AI Book Enhancement Studio — `{_bk_title_top}` ({_bk_pg_cnt} Pages)")
        # 5-Step Visual Journey Rail
        _dot = lambda ok, is_nxt: "✅" if ok else ("🔵" if is_nxt else "⚪")
        st.markdown(
            f"{_dot(_sd['translate'], _scard['next_step_key'] == 'translate')} **1. Correct Translation** &nbsp;→&nbsp; "
            f"{_dot(_sd['grammar'], _scard['next_step_key'] == 'grammar')} **2. 100% Grammar** &nbsp;→&nbsp; "
            f"{_dot(_sd['align'], _scard['next_step_key'] == 'align')} **3. Input Alignment** &nbsp;→&nbsp; "
            f"{_dot(_sd['humanize'], _scard['next_step_key'] == 'humanize')} **4. Human-Grade Polish** &nbsp;→&nbsp; "
            f"{_dot(_sd['saved'], _scard['next_step_key'] == 'saved')} **5. Save to Library**"
        )
        # Live Quality Scorecard
        qm1, qm2, qm3, qm4 = st.columns(4)
        qm1.metric("Human Readability", f"{_scard['human_readability']} / 100")
        qm2.metric("Pipeline Steps", f"{_steps_done_n} / 5")
        qm3.metric("Approved Pages", f"{_scard['approved_pages']} / {_bk_pg_cnt}")
        qm4.metric("Active AI Engine", _rts_top_sum["active_provider"].replace("_", " ").title())

        from services.studio_background_pipeline import (
            apply_completed_studio_job_to_bundle as _apply_studio_bg_res,
            find_active_or_completed_studio_job as _find_studio_bg_job,
            launch_studio_ai_background_job as _launch_studio_bg_job,
        )

        _studio_bg_runner = bg_runner if bg_runner is not None else _get_cached_background_job_runner()
        _studio_treg = _get_cached_thread_registry()
        _tracked_studio_jid = str(st.session_state.get("active_studio_bg_job_id") or "")
        _studio_bg_snap = (
            _find_studio_bg_job(
                _studio_bg_runner,
                tenant_id=current_user.tenant_id,
                user_id=current_user.user_id,
                tracked_job_id=_tracked_studio_jid,
                book_title=_bk_title_top,
            )
            if current_user is not None
            else None
        )
        _studio_bg_status = str((_studio_bg_snap or {}).get("status") or "").lower()
        _studio_bg_active = _studio_bg_status in ("running", "queued", "pausing", "paused", "resuming")

        # Auto-apply completed background Studio AI result when user returns from another tab or fragment finishes
        if _studio_bg_snap is not None and _studio_bg_status == "completed":
            _applied_jid = str(_studio_bg_snap.get("job_id") or "")
            if _applied_jid and st.session_state.get("_last_applied_studio_bg_jid") != _applied_jid:
                _texts_before = {int(p["page_number"]): p.get("translated_text") for p in active_bundle.get("pages", [])}
                _res_meta = _apply_studio_bg_res(active_bundle, _studio_bg_snap)
                # An older saved draft of a page would otherwise come back over its new text.
                for _p in active_bundle.get("pages", []):
                    _pn = int(_p["page_number"])
                    if _p.get("translated_text") != _texts_before.get(_pn) and current_user is not None:
                        auth_db.clear_studio_draft(
                            tenant_id=current_user.tenant_id,
                            doc_key=f"{active_bundle.get('doc_stem', 'doc')}_{_lk_top}",
                            page_number=_pn,
                        )
                _sync_bundle_state()
                if isinstance(_res_meta, dict):
                    st.session_state["studio_book_ai_result"] = _res_meta
                st.session_state["_last_applied_studio_bg_jid"] = _applied_jid
                st.session_state.pop("active_studio_bg_job_id", None)
                st.rerun()
        elif _studio_bg_snap is not None and _studio_bg_status in ("failed", "cancelled", "stopped"):
            _err_st = str(_studio_bg_snap.get("error") or _studio_bg_snap.get("message") or "Stopped.")
            if _studio_bg_status == "failed":
                st.error(f"Studio AI background job failed: {_err_st}")
            else:
                st.warning(f"Studio AI background job stopped: {_err_st}")
            st.session_state.pop("active_studio_bg_job_id", None)

        def _trigger_studio_bg(action_code: str, page_number: Optional[int] = None) -> None:
            if current_user is None:
                st.error("Sign in required to launch background AI enhancement.")
                return
            try:
                _new_sjid = _launch_studio_bg_job(
                    bg_runner=_studio_bg_runner,
                    thread_registry=_studio_treg,
                    tenant_id=current_user.tenant_id,
                    user_id=current_user.user_id,
                    active_bundle=active_bundle,
                    action=action_code,
                    model_name=_chosen_ai_m,
                    book_title=_bk_title_top,
                    target_lang=_bk_lang_top,
                    page_number=page_number,
                )
                st.session_state["active_studio_bg_job_id"] = _new_sjid
                st.session_state.pop("_last_applied_studio_bg_jid", None)
                st.rerun()
            except Exception as _st_bg_exc:
                st.error(f"Could not start Studio background job: {sanitize_error_message(_st_bg_exc)}")

        # Highlighted Next Step + Publication-Ready Shortcut + Smart Defect-Only Hero Pipeline Button
        _has_exact_saved = bool(
            isinstance(active_bundle.get("exact_copy_artifact"), dict)
            or active_bundle.get("editable_draft_path")
        )
        if _scard["human_readability"] >= 92 and _has_exact_saved:
            pr1, pr2 = st.columns([3.1, 1.2])
            with pr1:
                st.success(
                    f"✅ **Publication-Ready (`{_scard['human_readability']}/100`):** Your 100% layout-aligned book is "
                    "already saved in **📚 Book Library** — no extra AI run is required unless you want to scan for `<92/100` pages."
                )
            with pr2:
                if st.button("📚 Open Book Library", width="stretch", key=f"studio_go_lib_{_lk_top}"):
                    request_tab_navigation(
                        st.session_state,
                        "books",
                        notice=f"📚 Ready to download `{_bk_title_top}` from Book Library.",
                    )
                    st.rerun()

        hc1, hc2 = st.columns([2.5, 1.8])
        with hc1:
            st.info(f"**👉 Next Recommended Step:** {_scard['next_step_label']}")
        with hc2:
            if st.button(
                f"🚀 Run Complete AI Pipeline (Smart: <92 Pages · {_bk_pg_cnt} Total)",
                type="secondary" if (_scard["human_readability"] >= 92 and _has_exact_saved) else "primary",
                width="stretch",
                disabled=_studio_bg_active,
                key=f"book_ai_run_all4_{_lk_top}",
                help="Scans all pages in <1s and runs AI polish ONLY on pages scoring <92/100 (zero wasted GPU time on clean pages).",
            ):
                _trigger_studio_bg("all4")

        # Live Auto-Refreshing Background Progress Monitor (Zero Ghost Cards + Safe Tab Switching!)
        if _studio_bg_active and _studio_bg_snap is not None and current_user is not None:
            _live_sjid = str(_studio_bg_snap["job_id"])

            @st.fragment(run_every="2s")
            def _render_live_studio_bg_progress() -> None:
                if auth_db is not None and "word" not in auth_db.modules_for_user(
                    current_user.tenant_id, current_user.user_id
                ):
                    st.rerun(scope="app")
                _cur_s = _studio_bg_runner.get_job(
                    current_user.tenant_id, _live_sjid, user_id=current_user.user_id
                )
                if _cur_s is None:
                    return
                _cur_st = str(_cur_s.get("status") or "").lower()
                if _cur_st in ("completed", "failed", "cancelled", "stopped"):
                    st.rerun(scope="app")
                    return
                _frac = max(0.0, min(1.0, float(_cur_s.get("fraction") or 0.0)))
                _el = float(_cur_s.get("elapsed_seconds") or 0.0)
                _msg = str(_cur_s.get("message") or "Running Studio AI enhancement...")
                with st.container(border=True):
                    st.progress(_frac, text=f"🔄 {_msg} ({_frac * 100:.0f}% · {_el:.0f}s)")
                    sc1, sc2, sc3 = st.columns([2.6, 1.0, 1.0])
                    with sc1:
                        st.caption(
                            f"🧵 **Durable Background Thread `{_live_sjid}`** · Live in **🧵 Threads & System Monitor** — "
                            "safe to switch tabs or refresh (`F5`)."
                        )
                    with sc2:
                        if _cur_st == "paused":
                            if st.button("▶️ Resume", key=f"studio_bg_res_{_live_sjid}", width="stretch", type="primary"):
                                _studio_bg_runner.resume_job(current_user.tenant_id, _live_sjid, user_id=current_user.user_id)
                                st.rerun()
                        else:
                            if st.button("⏸️ Pause", key=f"studio_bg_pause_{_live_sjid}", width="stretch"):
                                _studio_bg_runner.pause_job(current_user.tenant_id, _live_sjid, user_id=current_user.user_id)
                                st.rerun()
                    with sc3:
                        if st.button("⏹️ Stop", key=f"studio_bg_stop_{_live_sjid}", width="stretch"):
                            _studio_bg_runner.cancel_job(current_user.tenant_id, _live_sjid, user_id=current_user.user_id)
                            st.session_state.pop("active_studio_bg_job_id", None)
                            st.rerun(scope="app")

            _render_live_studio_bg_progress()

        # Individual Step Buttons (All Durable Background Threads — Safe to Switch Tabs)
        st.caption("Or run / re-run any individual enhancement step across the entire book:")
        ba0, ba1, ba2, ba3, ba4 = st.columns(5)
        with ba0:
            if st.button(
                "1. ✅ Fix Translation",
                type="primary" if _scard["next_step_key"] == "translate" else "secondary",
                width="stretch",
                disabled=_studio_bg_active,
                key=f"book_ai_trn_{_lk_top}",
            ):
                _trigger_studio_bg("translate")
        with ba1:
            if st.button(
                "2. ✍️ 100% Grammar",
                type="primary" if _scard["next_step_key"] == "grammar" else "secondary",
                width="stretch",
                disabled=_studio_bg_active,
                key=f"book_ai_gram_{_lk_top}",
            ):
                _trigger_studio_bg("grammar")
        with ba2:
            if st.button(
                "3. 📐 Match Alignment",
                type="primary" if _scard["next_step_key"] == "align" else "secondary",
                width="stretch",
                disabled=_studio_bg_active,
                key=f"book_ai_fmt_{_lk_top}",
            ):
                _trigger_studio_bg("align")
        with ba3:
            if st.button(
                "4. 🏆 Human Polish",
                type="primary" if _scard["next_step_key"] == "humanize" else "secondary",
                width="stretch",
                disabled=_studio_bg_active,
                key=f"book_ai_human_{_lk_top}",
            ):
                _trigger_studio_bg("humanize")
        with ba4:
            if st.button(
                "💡 Better Words",
                width="stretch",
                disabled=_studio_bg_active,
                key=f"book_ai_sug_{_lk_top}",
            ):
                _trigger_studio_bg("suggestions")
        # Inline Book-Level Effect Summary + Strict 7-Gate Quality Checklist + Before/After Diff & 1-Click Page Revert
        _bk_ai_res = st.session_state.get("studio_book_ai_result")
        if isinstance(_bk_ai_res, dict):
            st.success(
                f"**{_bk_ai_res['action']}** on `{_bk_ai_res['book']}` (`{_bk_ai_res['elapsed']}s`) — {_bk_ai_res['detail']}"
            )
            _rework_chk = active_bundle.get("studio_rework_checklist")
            if isinstance(_rework_chk, dict) and _rework_chk.get("checklist"):
                _pub_ok = bool(_rework_chk.get("publication_ready"))
                _chk_hdr = (
                    f"✅ Strict 7-Gate Rework Quality Checklist — Publication Ready ({_rework_chk.get('overall_score', 0)}/100 · {_rework_chk.get('overall_grade', 'A')})"
                    if _pub_ok
                    else f"⚠️ Strict 7-Gate Rework Quality Checklist — Review Flagged Items ({_rework_chk.get('overall_score', 0)}/100)"
                )
                with st.expander(_chk_hdr, expanded=not _pub_ok):
                    st.dataframe(
                        [
                            {
                                "Status": {"PASS": "✅ PASS", "WARN": "⚠️ WARN", "FAIL": "❌ FAIL"}.get(g["status"], g["status"]),
                                "Quality Gate": g["label"],
                                "Result": g["metric"],
                                "Verification Detail": g["detail"],
                            }
                            for g in _rework_chk["checklist"]
                        ],
                        width="stretch",
                        hide_index=True,
                    )
            _changed_diff_pgs = [
                p for p in (active_bundle.get("pages") or [])
                if isinstance(p, dict)
                and p.get("pre_pipeline_text")
                and str(p.get("pre_pipeline_text")).strip() != str(p.get("translated_text") or "").strip()
            ]
            if _changed_diff_pgs:
                with st.expander(f"🔍 Inspect Before vs. After Changes ({len(_changed_diff_pgs)} page(s) improved) & 1-Click Undo", expanded=False):
                    _diff_pg = st.selectbox(
                        "Select Improved Page to Inspect",
                        options=_changed_diff_pgs,
                        format_func=lambda p: f"Page {p.get('page_number', '?')}",
                        key=f"studio_diff_pg_sel_{_lk_top}",
                    )
                    if _diff_pg is not None:
                        _dpn = int(_diff_pg.get("page_number") or 1)
                        _dc1, _dc2 = st.columns(2)
                        with _dc1:
                            st.caption("Before AI Pipeline")
                            st.text_area(
                                "Before",
                                value=str(_diff_pg.get("pre_pipeline_text") or ""),
                                height=160,
                                disabled=True,
                                label_visibility="collapsed",
                                key=f"studio_diff_before_{_lk_top}_{_dpn}",
                            )
                        with _dc2:
                            st.caption("After AI Pipeline")
                            st.text_area(
                                "After",
                                value=str(_diff_pg.get("translated_text") or ""),
                                height=160,
                                disabled=True,
                                label_visibility="collapsed",
                                key=f"studio_diff_after_{_lk_top}_{_dpn}",
                            )
                        if st.button(f"↩️ Revert Page {_dpn} to Pre-Pipeline Text", key=f"studio_revert_pg_{_lk_top}_{_dpn}"):
                            _diff_pg["translated_text"] = str(_diff_pg.get("pre_pipeline_text") or "")
                            _diff_pg["literary_polished"] = False
                            mark_not_polished(_diff_pg)
                            _sync_bundle_state()
                            st.success(f"Reverted Page {_dpn} cleanly.")
                            st.rerun()
            if _bk_ai_res.get("suggestions"):
                st.dataframe(
                    [
                        {
                            "Page": s.get("page_number", ""),
                            "Original": s.get("original_phrase", ""),
                            "Suggested": s.get("suggested_phrase", ""),
                            "Reason": s.get("reason", ""),
                        }
                        for s in _bk_ai_res["suggestions"]
                    ],
                    width="stretch",
                    hide_index=True,
                )

        # ---- Deliverable-Aware Pre-Viewer Benchmark & Format-Selectable Final Output Viewer ----
        _all_4_sequences_done = bool(
            _sd.get("translate")
            and _sd.get("grammar")
            and _sd.get("align")
            and _sd.get("humanize")
        )
        if not _all_4_sequences_done:
            st.session_state["studio_full_book_viewer_open"] = False
            st.caption(
                "🔒 **Deliverable Benchmark & Final Output Viewer are locked** until all 4 sequences above are completed "
                "(1. Correct Translation → 2. 100% Grammar → 3. Input Alignment → 4. Human-Grade Polish)."
            )
        else:
            from services.book_quality_benchmark import (
                auto_fix_flagged_benchmark_pages as _auto_fix_bm,
                run_book_deliverable_benchmark as _run_bm,
            )

            st.divider()
            st.markdown("##### 🏆 Deliverable Readiness Benchmark — Input vs Output & Human-Readability Audit")
            _bm_rep = active_bundle.get("benchmark_report")
            _bm_ctrl1, _bm_ctrl2, _bm_ctrl3 = st.columns([1.8, 1.4, 1.4])
            with _bm_ctrl1:
                _use_ai_judge = st.checkbox(
                    f"Include AI Model Critic (`{_chosen_ai_m}`)",
                    value=True,
                    key=f"studio_bm_ai_critic_{_lk_top}",
                    help="Uses the active AI model to compare Input vs Output excerpts for human-likeness & meaning fidelity.",
                )
            with _bm_ctrl2:
                if st.button(
                    "🔄 Re-Run Benchmark Audit" if isinstance(_bm_rep, dict) else "🔬 Run Final Benchmark Audit",
                    type="secondary" if isinstance(_bm_rep, dict) else "primary",
                    width="stretch",
                    key=f"studio_bm_run_btn_{_lk_top}",
                ):
                    _t0 = time.monotonic()
                    _pbar = st.progress(0.0, text="Benchmarking Input vs Output across every page & word...")
                    _bm_rep = _run_bm(
                        active_bundle,
                        model_name=_chosen_ai_m,
                        use_ai_critic=_use_ai_judge,
                        progress_cb=lambda f, m: _pbar.progress(min(1.0, float(f)), text=m),
                    )
                    _pbar.progress(1.0, text=f"Benchmark complete: {_bm_rep['overall_score']}/100 ({_bm_rep['grade']})")
                    _sync_bundle_state()
                    st.rerun()
            with _bm_ctrl3:
                _flagged_pgs = list(_bm_rep.get("flagged_page_numbers") or []) if isinstance(_bm_rep, dict) else []
                _bm_is_cat = isinstance(_bm_rep, dict) and _bm_rep.get("triage_status") == "CATASTROPHIC_EMPTY"
                if isinstance(_bm_rep, dict) and _flagged_pgs and not _bm_is_cat:
                    if st.button(
                        f"⚡ Auto-Fix {len(_flagged_pgs)} Flagged Page(s)",
                        type="primary",
                        width="stretch",
                        key=f"studio_bm_autofix_{_lk_top}",
                        help="Runs targeted Translation + Grammar + Alignment + Human Polish only on pages below benchmark, then re-audits.",
                    ):
                        _t0 = time.monotonic()
                        _pbar = st.progress(0.0, text=f"Auto-fixing {len(_flagged_pgs)} flagged page(s)...")
                        _fx = _auto_fix_bm(
                            active_bundle,
                            model_name=_chosen_ai_m,
                            use_ai_critic=_use_ai_judge,
                            progress_cb=lambda f, m: _pbar.progress(min(1.0, float(f)), text=m),
                        )
                        _pbar.progress(1.0, text=f"Auto-fix complete: {_fx['before_score']} → {_fx['after_score']}/100!")
                        _sync_bundle_state()
                        st.session_state["studio_book_ai_result"] = {
                            "action": "⚡ Benchmark Self-Healing Auto-Fix",
                            "book": _bk_title_top,
                            "pages": _fx["fixed_pages"],
                            "detail": f"Improved benchmark score from {_fx['before_score']}/100 → {_fx['after_score']}/100 across {_fx['fixed_pages']} flagged page(s).",
                            "elapsed": round(time.monotonic() - _t0, 2),
                            "suggestions": [],
                        }
                        st.rerun()

            _viewer_unlocked = False
            if not isinstance(_bm_rep, dict):
                st.session_state["studio_full_book_viewer_open"] = False
                st.info(
                    "👉 **Pre-Delivery Check Required:** Click **🔬 Run Final Benchmark Audit** above so KLINGUA AI "
                    "verifies every page and word (Input vs Output completeness, factual integrity, and human naturalness) "
                    "before unlocking the Final Output Viewer."
                )
            else:
                _bm_score = int(_bm_rep.get("overall_score", 0))
                _bm_grade = str(_bm_rep.get("grade", "B"))
                _bm_glabel = str(_bm_rep.get("grade_label", ""))
                _bm_passed = bool(_bm_rep.get("passed", False)) or (float(_bm_score or 0.0) >= 90.0)
                _pillars = _bm_rep.get("pillars") or {}
                _aic = _bm_rep.get("ai_critic") or {}

                # Executive Deliverable Banner
                _b_bg = "#ecfdf5" if _bm_passed else "#fffbeb"
                _b_bd = "#10b981" if _bm_passed else "#f59e0b"
                _b_fg = "#065f46" if _bm_passed else "#92400e"
                _b_ico = "🏆" if _bm_passed else "⚠️"
                _b_headline = (
                    f"CERTIFIED HUMAN-GRADE DELIVERABLE · Grade {_bm_grade} ({_bm_score}/100) — {_bm_glabel}"
                    if _bm_passed
                    else f"BENCHMARK REVIEW NEEDED · Grade {_bm_grade} ({_bm_score}/100) — {_bm_glabel}"
                )
                st.markdown(
                    f"<div style='background:{_b_bg};border:1.5px solid {_b_bd};border-radius:10px;"
                    f"padding:14px 18px;margin:8px 0 12px 0;color:{_b_fg};'>"
                    f"<div style='font-size:16px;font-weight:700;'>{_b_ico} {html_lib.escape(_b_headline)}</div>"
                    f"<div style='font-size:13px;margin-top:4px;'>Input: <b>{_bm_rep.get('total_input_words', 0):,} words</b> → "
                    f"Output: <b>{_bm_rep.get('total_output_words', 0):,} words</b> across <b>{_bm_rep.get('total_pages', 0)} page(s)</b> · "
                    f"AI Critic: <b>{html_lib.escape(str(_aic.get('verdict', 'System Deep Audit')))}</b></div></div>",
                    unsafe_allow_html=True,
                )

                # 5 Pillar Score Bars
                _pc1, _pc2, _pc3, _pc4, _pc5 = st.columns(5)
                _pc1.metric("Completeness", f"{_pillars.get('completeness', 0)}/100")
                _pc2.metric("Factual & Numbers", f"{_pillars.get('factual_integrity', 0)}/100")
                _pc3.metric("Word Readability", f"{_pillars.get('word_readability', 0)}/100")
                _pc4.metric("Human Naturalness", f"{_pillars.get('human_naturalness', 0)}/100")
                _pc5.metric("Layout Parity", f"{_pillars.get('structural_parity', 0)}/100")

                # App Deliverables Self-Awareness Checklist + AI Critic Summary
                _dl_c1, _dl_c2 = st.columns([1.4, 1.2])
                with _dl_c1:
                    st.markdown("**📋 Deliverable Readiness Checklist**")
                    for _dl in _bm_rep.get("deliverables") or []:
                        _di = "✅" if _dl.get("passed") else "❌"
                        st.markdown(f"- {_di} **{_dl.get('label')}** — _{_dl.get('detail')}_")
                with _dl_c2:
                    st.markdown("**🤖 AI Model Critic Verdict (Input vs Output)**")
                    if _aic.get("used_ai"):
                        st.success(
                            f"**{_aic.get('verdict')}** (`{_aic.get('model')}`) · "
                            f"Overall: **{_aic.get('model_overall_score')}/100** · "
                            f"Human-Likeness: **{_aic.get('human_likeness_score')}/100** · "
                            f"Fidelity: **{_aic.get('meaning_fidelity_score')}/100**\n\n"
                            f"{_aic.get('editor_summary', '')}"
                        )
                        for _fn in _aic.get("flagged_notes") or []:
                            st.caption(f"• {_fn}")
                    else:
                        st.caption(
                            f"System Deep Audit active ({_aic.get('fallback_reason') or 'AI critic skipped'}). "
                            "Enable Local Ollama or DigitalOcean Serverless Inference in Admin Vault for hybrid AI critic scoring."
                        )

                # Page-by-Page Input vs Output Word Readability Table
                with st.expander(
                    f"🔍 Page-by-Page Input vs Output Comparison & Word Audit ({len(_bm_rep.get('page_reports') or [])} Pages)",
                    expanded=not _bm_passed,
                ):
                    st.dataframe(
                        [
                            {
                                "Page": r["page_number"],
                                "Score": f"{r['page_score']}/100",
                                "Input Words": r["src_words"],
                                "Output Words": r["tgt_words"],
                                "Completeness": f"{r['completeness_score']}%",
                                "Readability": f"{r['readability_score']}%",
                                "Leaked Words": ", ".join(r.get("leaked_words") or []) or "—",
                                "Missing Numbers": ", ".join(r.get("missing_numbers") or []) or "—",
                                "Status": "✅ Ready" if not r["needs_fix"] else f"⚠️ {('; '.join(r['critical_issues'] + r['issues']))[:80]}",
                            }
                            for r in (_bm_rep.get("page_reports") or [])
                        ],
                        width="stretch",
                        hide_index=True,
                    )

                if _bm_passed:
                    _viewer_unlocked = True
                elif _bm_rep.get("triage_status") == "CATASTROPHIC_EMPTY":
                    _viewer_unlocked = False
                    st.session_state["studio_full_book_viewer_open"] = False
                    st.error(
                        "🚫 **Final Viewer Locked:** Output is empty/corrupted (`0` translated words). "
                        "Use **🗑️ Permanently Delete Broken Job & Move to Next Job** above instead of exporting a blank file."
                    )
                else:
                    _viewer_unlocked = st.checkbox(
                        "⚠️ Unlock Final Output Viewer anyway (recommended: click ⚡ Auto-Fix Flagged Pages first)",
                        value=False,
                        key=f"studio_bm_override_{_lk_top}",
                    )
                    if not _viewer_unlocked:
                        st.session_state["studio_full_book_viewer_open"] = False

            if _viewer_unlocked:
                st.divider()
                st.markdown("##### 👁️ Final Output Preview — Choose Format to Inspect Before Saving / Downloading")
                _fmt_labels = {
                    "pdf": "📄 PDF Viewer (Rendered Pages)",
                    "docx": "📝 Word Document (.docx)",
                    "html": "🌐 Interactive HTML Book (.html)",
                    "xlsx": "📊 Excel Bilingual Sheet (.xlsx)",
                    "txt": "📃 Plain Text (.txt)",
                    "md": "📑 Markdown (.md)",
                }
                _vf_col1, _vf_col2 = st.columns([2.2, 1.3])
                with _vf_col1:
                    _chosen_view_fmt = st.selectbox(
                        "Which format would you like to view the final output in?",
                        options=list(_fmt_labels.keys()),
                        format_func=lambda f: _fmt_labels.get(f, f.upper()),
                        key=f"studio_final_view_fmt_{_lk_top}",
                    )
                with _vf_col2:
                    st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
                    _viewer_open_now = bool(st.session_state.get("studio_full_book_viewer_open", False))
                    if st.button(
                        "✖️ Close Final Viewer" if _viewer_open_now else f"👁️ View Final {_chosen_view_fmt.upper()}",
                        type="primary",
                        width="stretch",
                        key=f"book_ai_view_btn_{_lk_top}",
                    ):
                        st.session_state["studio_full_book_viewer_open"] = not _viewer_open_now
                        st.rerun()

                if st.session_state.get("studio_full_book_viewer_open", False):
                    _all_pages_sorted = sorted(
                        active_bundle.get("pages") or [],
                        key=lambda p: int(p.get("page_number", 0)),
                    )
                    _bk_stem = str(active_bundle.get("doc_stem") or _bk_title_top or "book")
                    _fp_hash = hashlib.sha1(
                        "".join(
                            f"{p.get('page_number')}:{p.get('translated_text', '')[:120]}:{len(str(p.get('translated_text', '')))}"
                            for p in _all_pages_sorted
                        ).encode("utf-8", errors="replace")
                    ).hexdigest()[:12]
                    _cache_key = f"{_bk_stem}|{_bk_lang_top}|{_chosen_view_fmt}|{_fp_hash}"
                    _cached_art = st.session_state.get("_studio_final_viewer_art")
                    if not isinstance(_cached_art, dict) or _cached_art.get("cache_key") != _cache_key:
                        with st.spinner(f"Rendering final {_chosen_view_fmt.upper()} preview for `{_bk_title_top}`..."):
                            from services.file_naming import resolve_stage_token as _resolve_stg_fv
                            _rendered_art = render_structured_document(
                                _all_pages_sorted,
                                output_format=_chosen_view_fmt,
                                target_lang=_bk_lang_top,
                                source_lang=str(active_bundle.get("source_lang") or "eng"),
                                doc_stem=_bk_stem,
                                book_title=_bk_title_top,
                                stage=_resolve_stg_fv(active_bundle),
                                source_pdf_path=str(active_bundle.get("input_pdf_path") or "") or None,
                            )
                            _cached_art = {
                                "cache_key": _cache_key,
                                "bytes": _rendered_art["bytes"],
                                "filename": _rendered_art["filename"],
                                "mime": _rendered_art["mime"],
                                "format": _chosen_view_fmt,
                            }
                            st.session_state["_studio_final_viewer_art"] = _cached_art

                    _art_bytes = _cached_art["bytes"]
                    _art_fname = _cached_art["filename"]
                    _art_mime = _cached_art["mime"]
                    _art_kb = round(len(_art_bytes) / 1024.0, 1)

                    _vh1, _vh2 = st.columns([3.0, 1.6])
                    with _vh1:
                        st.markdown(
                            f"#### 📖 Final {_chosen_view_fmt.upper()} Preview (Inspect-Only) — `{_art_fname}` ({_art_kb} KB)"
                        )
                    with _vh2:
                        st.info("📚 All downloads happen exclusively from **Book Library** below.")

                    _pv_page_key = f"studio_final_viewer_pg_{_lk_top}_{_chosen_view_fmt}"
                    _cur_vpg = int(st.session_state.get(_pv_page_key, 1))
                    _preview = extract_structured_preview(
                        _art_bytes,
                        _art_fname,
                        page_number=_cur_vpg,
                        dpi=130,
                    )
                    _total_vpg = max(1, int(_preview.get("page_count", 1)))
                    if _total_vpg > 1:
                        _vp1, _vp2, _vp3 = st.columns([1, 2, 1])
                        with _vp1:
                            if st.button("◀ Prev Page", disabled=_cur_vpg <= 1, width="stretch", key=f"sfv_prev_{_lk_top}_{_chosen_view_fmt}"):
                                st.session_state[_pv_page_key] = max(1, _cur_vpg - 1)
                                st.rerun()
                        with _vp2:
                            st.markdown(
                                f"<div style='text-align:center;padding-top:6px;font-weight:600;'>"
                                f"Page {_preview.get('page_number', _cur_vpg)} of {_total_vpg}</div>",
                                unsafe_allow_html=True,
                            )
                        with _vp3:
                            if st.button("Next Page ▶", disabled=_cur_vpg >= _total_vpg, width="stretch", key=f"sfv_next_{_lk_top}_{_chosen_view_fmt}"):
                                st.session_state[_pv_page_key] = min(_total_vpg, _cur_vpg + 1)
                                st.rerun()

                    _pkind = _preview.get("kind", "text")
                    if _pkind == "pdf" and _preview.get("png_bytes"):
                        st.image(
                            _preview["png_bytes"],
                            caption=f"{_art_fname} — Page {_preview.get('page_number', 1)} of {_total_vpg}",
                            width="stretch",
                        )
                    elif _pkind == "html":
                        render_html_iframe(st, _preview.get("html", ""), height=560)
                    elif _pkind == "docx":
                        _docx_paras = _preview.get("page_paragraphs") or []
                        _vdir = "rtl" if _bk_lang_top in ("urd", "ara") else "ltr"
                        _docx_html = "".join(
                            f"<p style='margin:0 0 12px 0;text-indent:1.5em;'>{html_lib.escape(p)}</p>"
                            for p in _docx_paras
                        )
                        st.caption(
                            f"DOCX Preview · {len(_preview.get('paragraphs') or [])} paragraph(s) · "
                            f"{int(_preview.get('image_count', 0))} embedded image(s)"
                        )
                        st.markdown(
                            f"<div style='background:#ffffff;color:#111827;padding:28px 34px;border:1px solid #cbd5e1;"
                            f"border-radius:8px;max-height:560px;overflow-y:auto;direction:{_vdir};"
                            f"text-align:justify;line-height:1.75;font-family:Noto Serif,Georgia,serif;'>"
                            f"{_docx_html or '<em>(Empty document)</em>'}</div>",
                            unsafe_allow_html=True,
                        )
                    elif _pkind == "xlsx":
                        _xrows = _preview.get("rows") or []
                        if _xrows:
                            st.dataframe(_xrows, width="stretch")
                        else:
                            st.info("No rows found in Excel sheet.")
                    elif _pkind == "markdown":
                        st.markdown(_preview.get("text_preview", ""))
                    else:
                        st.text_area(
                            "Final Plain Text Output",
                            value=_preview.get("text_preview", ""),
                            height=480,
                            disabled=True,
                            key=f"sfv_txt_{_lk_top}_{_chosen_view_fmt}",
                        )

                # ---- Stage 5: Harmonized Publish to 📚 Book Library (Single Download Door) ----
                st.divider()
                st.markdown("##### 5. 📚 Complete Proofreading & Publish to Book Library (All Downloads Happen Here)")
                _pub_c1, _pub_c2, _pub_c3 = st.columns([1.8, 1.8, 1.3])
                with _pub_c1:
                    _pub_fmts = st.multiselect(
                        "Formats to Publish to Book Library",
                        options=["pdf", "docx", "html", "xlsx", "txt", "md"],
                        default=["pdf", "docx"],
                        format_func=lambda f: {"pdf": "📄 PDF", "docx": "📝 DOCX", "html": "🌐 HTML", "xlsx": "📊 XLSX", "txt": "📃 TXT", "md": "📑 MD"}[f],
                        key=f"studio_stage5_pub_fmts_{_lk_top}",
                    )
                with _pub_c2:
                    st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
                    if st.button(
                        "✅ Complete Proofreading & Publish to 📚 Book Library",
                        type="primary",
                        width="stretch",
                        disabled=(not _pub_fmts),
                        key=f"studio_stage5_publish_btn_{_lk_top}",
                    ):
                        try:
                            if multi_bundle and active_lang:
                                mark_language_proofreading_complete(multi_bundle, active_lang, complete=True)
                                st.session_state["multi_bundle"] = multi_bundle
                            active_bundle["proofreading_complete"] = True
                            if not active_bundle.get("source_book_id") and st.session_state.get("active_source_book_id"):
                                active_bundle["source_book_id"] = st.session_state["active_source_book_id"]
                            ctx_mv = auth_db.mint_verified_context_for_session(session_token)
                            _saved_names = []
                            for _pf in _pub_fmts:
                                mv_res = save_editor_bundle_to_book_folder(
                                    active_bundle,
                                    book_context=active_bundle.get("book_context") or active_bundle.get("doc_stem") or "my_book",
                                    export_format=_pf,
                                    ctx=ctx_mv,
                                    storage_manager=storage_manager,
                                    replace_latest=True,
                                )
                                _saved_names.append(mv_res["filename"])
                            _sync_bundle_state()
                            st.session_state["studio_action_notice"] = (
                                "success",
                                f"🎉 Proofreading complete! Published **{', '.join(_saved_names)}** into **📚 Book Library**. "
                                "Click **📚 Open Book Library to Download →** to download your certified final copy.",
                            )
                            st.rerun()
                        except Exception as mv_exc:
                            st.error(f"Could not publish to Book Library: {sanitize_error_message(mv_exc)}")
                with _pub_c3:
                    st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
                    if st.button(
                        "📚 Open Book Library →",
                        type="secondary" if not active_bundle.get("proofreading_complete") else "primary",
                        width="stretch",
                        key=f"studio_stage5_goto_lib_{_lk_top}",
                    ):
                        request_tab_navigation(st.session_state, "books")
                        st.rerun()

    # Optional Secondary Tools (Cleanly Tucked Below Unified 5-Stage Sequence)
    _opt_c1, _opt_c2 = st.columns([2.6, 1.4])
    with _opt_c1:
        _open_page_editor = st.toggle(
            f"✏️ Open Manual Page-by-Page Editor (Optional — pick a specific page of `{active_bundle.get('original_filename', 'Book')}` to edit)",
            value=False,
            key=f"studio_manual_page_toggle_{active_bundle.get('job_id', 'cur')}",
        )
    with _opt_c2:
        if ai_corr_studio_enabled and not _is_catastrophic_empty:
            if st.button(
                "✍️ Hand Off to Editorial Studio →",
                width="stretch",
                key=f"handoff_word_to_editorial_{active_bundle.get('job_id', 'cur')}",
            ):
                from services.editorial_studio import open_bundle_in_studio
                open_bundle_in_studio(st.session_state, active_bundle)
                st.session_state["editorial_origin_route"] = f"Page Editing Studio ({lang_label(_lk_top)})"
                st.session_state["ed_active_stage"] = "setup"
                st.session_state["_pending_ai_corr_mode"] = "editorial"
                request_tab_navigation(
                    st.session_state,
                    "ai_corr",
                    notice=f"➡️ Opened '{st.session_state['editorial_book_title']}' in **✍️ Editorial Studio** ({len(st.session_state['segments'])} segments).",
                )
                st.rerun()
    if not _open_page_editor:
        st.caption(
            "1-Click Entire-Book mode is active above. Turn on the toggle only if you want to edit a specific page manually."
        )
        return

    pages = active_bundle["pages"]
    page_numbers = [int(p["page_number"]) for p in pages]
    if "word_active_page" not in st.session_state or st.session_state["word_active_page"] not in page_numbers:
        st.session_state["word_active_page"] = page_numbers[0]

    cur_p_num = int(st.session_state["word_active_page"])
    cur_idx = page_numbers.index(cur_p_num)
    cur_page = pages[cur_idx]
    lang_key = active_lang or active_bundle.get("target_lang", "tgt")
    editor_key = f"word_edit_{lang_key}_{cur_p_num}"
    pending_sync_key = f"_pending_sync_{editor_key}"
    draft_doc_key = f"{active_bundle.get('doc_stem', 'doc')}_{lang_key}"

    def _queue_editor_sync(new_text: Optional[str] = None, *, page_num: Optional[int] = None) -> None:
        """Queues a Streamlit-safe widget value sync so text_area reflects programmatic edits after st.rerun()."""
        target_pn = cur_p_num if page_num is None else int(page_num)
        t_editor_key = f"word_edit_{lang_key}_{target_pn}"
        if new_text is not None:
            st.session_state[f"_pending_sync_{t_editor_key}"] = new_text
        if current_user is not None:
            try:
                auth_db.clear_studio_draft(
                    tenant_id=current_user.tenant_id,
                    doc_key=draft_doc_key,
                    page_number=target_pn,
                )
            except Exception as _sil_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                _rec_inc("web_app", "_queue_editor_sync_L7215", _sil_exc, severity="debug")

    # Display one-shot status notice from previous rerun (e.g. Local AI / Quick Cleanup / Cloud AI)
    _studio_notice = st.session_state.pop("studio_action_notice", None)
    if isinstance(_studio_notice, tuple) and len(_studio_notice) == 2:
        _n_level, _n_msg = _studio_notice
        if _n_level == "warning":
            st.warning(_n_msg)
        elif _n_level == "info":
            st.info(_n_msg)
        else:
            st.success(_n_msg)

    # ---- Layer 2: Photoshop / Figma-Inspired Focus Studio (Guided Exception Flow) ----
    from services.pagination_state import (
        apply_widget_page_change as _word_apply_pg,
        step_pagination_state as _word_step_pg,
        sync_pagination_widget_before_render as _word_sync_pg,
    )
    from services.studio_guided_assistant import (
        STYLE_PRESETS as _STUDIO_STYLE_PRESETS,
        analyze_page_editing_recommendations as _analyze_page_recs,
        build_book_publish_summary as _build_publish_summary,
    )
    from services.studio_page_translation import render_page_translation as _render_page_translation
    from services.studio_ribbon_actions import (
        apply_bulk_cleanup_action as _studio_bulk_clean,
        build_live_wysiwyg_page_html as _studio_wysiwyg_html,
        sync_ribbon_layout_live as _studio_sync_layout,
    )

    def _persist_manual_bundle() -> None:
        _save_changed_pages()
        if editing_local_file:
            st.session_state["studio_local_bundle"] = active_bundle
        elif multi_bundle and active_lang:
            multi_bundle["languages"][active_lang] = active_bundle
            st.session_state["multi_bundle"] = multi_bundle
        st.session_state["processed_bundle"] = active_bundle

    def _jump_to_page(target_pn: int) -> None:
        st.session_state["word_active_page"] = int(target_pn)

    # All-Languages 9-Category Translation QA Review Dashboard & Terminology Manager
    from services.qa_review_ui import render_studio_qa_and_terminology_panel as _render_qa_panel
    _render_qa_panel(
        st,
        active_bundle=active_bundle,
        current_user=current_user,
        sync_bundle_fn=_persist_manual_bundle,
        storage_base_dir=storage_manager.base_dir,
        key_suffix=f"{lang_key}",
    )

    def _page_status_label(pn: int) -> str:
        pg = next((x for x in pages if int(x["page_number"]) == pn), None)
        if not pg:
            return f"Page {pn}"
        sc = pg.get("readability_score")
        sc_tag = f" · {int(sc)}/100" if sc is not None else ""
        if only_pdf_is_open(pg):
            return f"📄 Page {pn} (Text done, make the PDF again)"
        if page_state(pg) != "ok":
            return f"⚠️ Page {pn} (Needs Review)"
        if pg.get("approved"):
            return f"✅ Page {pn} (Approved{sc_tag})"
        if sc is not None and int(sc) < 85:
            return f"⚠️ Page {pn} (Needs Review{sc_tag})"
        if pg.get("ai_enhanced") or pg.get("literary_polished"):
            return f"✨ Page {pn} (AI Polished{sc_tag})"
        if pg.get("edited"):
            return f"✏️ Page {pn} (Edited{sc_tag})"
        return f"⏳ Page {pn} (Pending{sc_tag})"

    _word_sel_key = f"word_page_select_{lang_key}"
    cur_p_num = _word_sync_pg(
        st.session_state,
        logical_key="word_active_page",
        widget_key=_word_sel_key,
        valid_pages=page_numbers,
    )
    cur_idx = page_numbers.index(cur_p_num) if cur_p_num in page_numbers else 0
    cur_page = pages[cur_idx]
    editor_key = f"word_edit_{lang_key}_{cur_p_num}"
    pending_sync_key = f"_pending_sync_{editor_key}"

    _page_recs = _analyze_page_recs(
        cur_page,
        pages,
        target_lang=str(active_bundle.get("target_lang", "hin")),
    )
    _flagged_pns = _page_recs["flagged_pages"]
    _next_flagged_pn = _page_recs["next_flagged_page"]
    _next_unapproved_pn = _page_recs["next_unapproved_page"]
    # The AI steps mark every page as approved, so an open page does not count.
    approved_count = sum(1 for p in pages if p.get("approved") and (page_state(p) == "ok" or only_pdf_is_open(p)))

    # Read current page layout values (synced via Right Inspector 🎨 Style tab)
    alignment = str(cur_page.get("alignment", "left"))
    if alignment not in VALID_ALIGNMENTS:
        alignment = "left"
    font_size = float(cur_page.get("font_size", 11.5))
    line_spacing = float(cur_page.get("line_spacing", 1.5))
    margin_preset = str(cur_page.get("margin_preset", "normal"))
    if margin_preset not in MARGIN_PRESETS:
        margin_preset = "normal"
    font_family = str(cur_page.get("font_family", "Noto Serif"))
    if font_family not in VALID_FONT_FAMILIES:
        font_family = VALID_FONT_FAMILIES[0]
    paragraph_spacing = int(cur_page.get("paragraph_spacing", 6))
    first_line_indent_em = float(cur_page.get("first_line_indent_em", cur_page.get("indent_em", 0.0)) or 0.0)
    show_header = bool(cur_page.get("show_header", False))
    header_text = str(cur_page.get("header_text", active_bundle.get("book_context", "")))
    show_footer = bool(cur_page.get("show_footer", False))
    footer_text = str(cur_page.get("footer_text", ""))
    show_page_numbers = bool(cur_page.get("show_page_numbers", True))

    # ---- 1. Single-Row Top Command Bar (Clean, Distraction-Free) ----
    with st.container(border=True):
        st.progress(
            approved_count / max(1, len(pages)),
            text=f"📋 Book Review Progress: {approved_count} / {len(pages)} page(s) approved"
            + (f" · ⚠️ {len(_flagged_pns)} flagged for quick review" if _flagged_pns else " · ✅ No flagged pages")
            + (f" · 📄 {len(_page_recs['pdf_pages'])} only need a new PDF" if _page_recs["pdf_pages"] else ""),
        )
        tb1, tb2, tb3, tb4, tb5 = st.columns([0.9, 1.8, 1.3, 1.5, 1.4])
        with tb1:
            nv1, nv2 = st.columns(2)
            with nv1:
                st.button(
                    "◀",
                    disabled=(cur_idx <= 0),
                    key=f"word_prev_{lang_key}",
                    help="Previous page",
                    width="stretch",
                    on_click=_word_step_pg,
                    kwargs={
                        "session_state": st.session_state,
                        "logical_key": "word_active_page",
                        "widget_key": _word_sel_key,
                        "valid_pages": page_numbers,
                        "delta": -1,
                    },
                )
            with nv2:
                st.button(
                    "▶",
                    disabled=(cur_idx >= len(page_numbers) - 1),
                    key=f"word_next_{lang_key}",
                    help="Next page",
                    width="stretch",
                    on_click=_word_step_pg,
                    kwargs={
                        "session_state": st.session_state,
                        "logical_key": "word_active_page",
                        "widget_key": _word_sel_key,
                        "valid_pages": page_numbers,
                        "delta": 1,
                    },
                )
        with tb2:
            st.selectbox(
                "Active Page",
                options=page_numbers,
                format_func=_page_status_label,
                key=_word_sel_key,
                label_visibility="collapsed",
                on_change=_word_apply_pg,
                kwargs={
                    "session_state": st.session_state,
                    "logical_key": "word_active_page",
                    "widget_key": _word_sel_key,
                    "valid_pages": page_numbers,
                },
            )
        with tb3:
            if _next_flagged_pn is not None:
                if st.button(
                    f"🎯 Next Flagged (Pg {_next_flagged_pn})",
                    width="stretch",
                    key=f"word_jump_flagged_{lang_key}_{cur_p_num}",
                    help=f"Jump directly to the next page needing review ({len(_flagged_pns)} flagged total).",
                ):
                    _jump_to_page(_next_flagged_pn)
                    st.rerun()
            elif _next_unapproved_pn is not None:
                if st.button(
                    f"⏭ Next Pending (Pg {_next_unapproved_pn})",
                    width="stretch",
                    key=f"word_jump_unapp_{lang_key}_{cur_p_num}",
                    help="Jump to the next unapproved page.",
                ):
                    _jump_to_page(_next_unapproved_pn)
                    st.rerun()
            else:
                st.button(
                    "✅ All Reviewed",
                    width="stretch",
                    disabled=True,
                    key=f"word_all_reviewed_{lang_key}_{cur_p_num}",
                )
        with tb4:
            _same_orig_tr = (
                editing_local_file
                or str(cur_page.get("original_text") or "").strip() == str(cur_page.get("translated_text") or "").strip()
            )
            _vm_opts = ["editor_wysiwyg", "split", "focus"]
            if "word_view_mode" not in st.session_state or st.session_state["word_view_mode"] not in _vm_opts:
                st.session_state["word_view_mode"] = "editor_wysiwyg" if _same_orig_tr else "split"
            view_mode = st.selectbox(
                "Workspace View",
                options=_vm_opts,
                format_func=lambda v: {
                    "editor_wysiwyg": "✏️ Editor + Live Preview",
                    "split": "📄 Original | Translated",
                    "focus": "🎯 Focus Editor",
                }[v],
                key="word_view_mode",
                label_visibility="collapsed",
            )
        with tb5:
            cur_approved = bool(cur_page.get("approved", False)) and (page_state(cur_page) == "ok" or only_pdf_is_open(cur_page))
            _approve_btn_lbl = (
                "✅ Approved (Undo)"
                if cur_approved
                else (
                    f"✓ Approve → Pg {_next_flagged_pn}"
                    if _next_flagged_pn is not None
                    else (
                        f"✓ Approve → Pg {_next_unapproved_pn}"
                        if _next_unapproved_pn is not None
                        else "✓ Approve Page"
                    )
                )
            )
            _approve_clicked = st.button(
                _approve_btn_lbl,
                type="primary" if not cur_approved else "secondary",
                width="stretch",
                key=f"word_approve_next_{lang_key}_{cur_p_num}",
                help="Saves your current page edits, marks this page Approved, and moves smoothly to the next page.",
            )

        # Guided 1-line smart recommendation strip
        _open_why = why_open(cur_page)
        if only_pdf_is_open(cur_page):
            st.info(f"📄 The text of Page {cur_p_num} is done, but its PDF is not: {_open_why}")
        elif _open_why:
            st.warning(f"⚠️ Page {cur_p_num} needs review: {_open_why}")
        elif _page_recs["severity"] == "attention":
            st.warning(_page_recs["headline"])
        elif _page_recs["severity"] == "info":
            st.info(_page_recs["headline"])
        else:
            st.success(_page_recs["headline"])

    # ---- 2. Photoshop / Figma-Style Two-Column Workspace (72% Canvas | 28% Tabbed Inspector) ----
    _canvas_col, _inspector_col = st.columns([2.6, 1.05], gap="medium")

    with _canvas_col:
        restored_draft = None
        if current_user is not None:
            try:
                restored_draft = auth_db.load_studio_draft(
                    tenant_id=current_user.tenant_id,
                    doc_key=draft_doc_key,
                    page_number=cur_p_num,
                )
            except Exception:
                restored_draft = None
        initial_editor_text = cur_page.get("translated_text", "")
        if restored_draft and restored_draft.get("draft_text") and restored_draft["draft_text"] != initial_editor_text:
            hhmm = str(restored_draft.get("updated_at") or "")[11:16] or "recent"
            st.info(f"💾 Restored unsaved draft from {hhmm} UTC (auto-saved).")
            initial_editor_text = restored_draft["draft_text"]

        if pending_sync_key in st.session_state:
            st.session_state[editor_key] = st.session_state.pop(pending_sync_key)

        if view_mode == "editor_wysiwyg":
            ed_c, pv_c = st.columns([1.0, 1.05], gap="small")
            with ed_c:
                st.markdown(f"**✏️ Page {cur_p_num} Editor**")
                edited_text = st.text_area(
                    "Edit Translated Page",
                    value=initial_editor_text,
                    height=460,
                    key=editor_key,
                    label_visibility="collapsed",
                )
            with pv_c:
                st.markdown(
                    f"**🖨️ Live Print Preview — Page {cur_p_num}** "
                    f"(`{alignment.title()}` · `{font_size}pt` · `{font_family}`)"
                )
                st.markdown(
                    _studio_wysiwyg_html(
                        edited_text,
                        alignment=alignment,
                        font_size=font_size,
                        line_spacing=line_spacing,
                        margin_preset=margin_preset,
                        font_family=font_family,
                        paragraph_spacing=paragraph_spacing,
                        first_line_indent_em=first_line_indent_em,
                        show_header=show_header,
                        header_text=header_text,
                        show_footer=show_footer,
                        footer_text=footer_text,
                        show_page_numbers=show_page_numbers,
                        page_number=cur_p_num,
                        is_rtl=str(active_bundle.get("target_lang", "")).lower() in ("urd", "ara"),
                    ),
                    unsafe_allow_html=True,
                )
        elif view_mode == "split":
            orig_c, ed_c = st.columns([0.95, 1.15], gap="small")
            with orig_c:
                st.markdown(f"**📄 Original Source — Page {cur_p_num}**")
                st.text_area(
                    "Original Reference (read-only)",
                    value=cur_page.get("original_text", ""),
                    height=460,
                    disabled=True,
                    key=f"word_orig_{lang_key}_{cur_p_num}",
                    label_visibility="collapsed",
                )
            with ed_c:
                st.markdown(f"**✏️ Translated Document — Page {cur_p_num}**")
                edited_text = st.text_area(
                    "Edit Translated Page",
                    value=initial_editor_text,
                    height=460,
                    key=editor_key,
                    label_visibility="collapsed",
                )
        else:
            st.markdown(f"**🎯 Focus Editor — Page {cur_p_num} of {len(page_numbers)}**")
            edited_text = st.text_area(
                "Edit Translated Page",
                value=initial_editor_text,
                height=500,
                key=editor_key,
                label_visibility="collapsed",
            )

        # Auto-save draft seamlessly on every edit so changes are never lost on page switch
        if edited_text != cur_page.get("translated_text", ""):
            cur_page["translated_text"] = edited_text
            cur_page["edited"] = True
            _persist_manual_bundle()
            if current_user is not None:
                try:
                    auth_db.save_studio_draft(
                        tenant_id=current_user.tenant_id,
                        doc_key=draft_doc_key,
                        page_number=cur_p_num,
                        draft_text=edited_text,
                        layout={"alignment": alignment, "font_size": font_size, "line_spacing": line_spacing},
                    )
                except Exception as _sil_exc:
                    from services.runtime_incident_store import record_runtime_incident as _rec_inc
                    _rec_inc("web_app", "_render_word_studio_tab_L7576", _sil_exc, severity="debug")

        # Handle Top Command Bar Approve & Next click (now that edited_text is available)
        if _approve_clicked:
            apply_page_editor_changes(
                active_bundle,
                cur_p_num,
                translated_text=edited_text,
                alignment=alignment,
                font_size=font_size,
                line_spacing=line_spacing,
                margin_preset=margin_preset,
                font_family=font_family,
                paragraph_spacing=paragraph_spacing,
                first_line_indent_em=first_line_indent_em,
                show_header=show_header,
                header_text=header_text,
                show_footer=show_footer,
                footer_text=footer_text,
                show_page_numbers=show_page_numbers,
                apply_layout_to_all=False,
            )
            _new_app = not cur_approved
            set_page_approval(active_bundle, cur_p_num, approved=_new_app)
            if current_user is not None:
                try:
                    auth_db.clear_studio_draft(
                        tenant_id=current_user.tenant_id,
                        doc_key=draft_doc_key,
                        page_number=cur_p_num,
                    )
                except Exception as _sil_exc:
                    from services.runtime_incident_store import record_runtime_incident as _rec_inc
                    _rec_inc("web_app", "_render_word_studio_tab_L7608", _sil_exc, severity="debug")
            _persist_manual_bundle()
            _still_open = why_open(cur_page) if _new_app and not only_pdf_is_open(cur_page) else ""
            if _still_open:
                st.session_state["studio_action_notice"] = ("warning", f"Page {cur_p_num} still needs review: {_still_open}")
            elif _new_app:
                _dest_pn = _next_flagged_pn or _next_unapproved_pn
                if _dest_pn is not None and _dest_pn != cur_p_num:
                    _jump_to_page(_dest_pn)
                    st.session_state["studio_action_notice"] = (
                        "success",
                        f"✅ Page {cur_p_num} saved & approved — jumped to Page {_dest_pn}.",
                    )
                else:
                    st.session_state["studio_action_notice"] = (
                        "success",
                        f"✅ Page {cur_p_num} saved & approved! All pages are ready to publish below.",
                    )
            else:
                st.session_state["studio_action_notice"] = ("info", f"Page {cur_p_num} marked Pending.")
            st.rerun()

        # Compact Canvas Footer Status Strip
        wc = len((edited_text or "").split())
        cc = len(edited_text or "")
        _sc_val = _page_recs["readability_score"]
        _sc_chip = f" · Readability: `{_sc_val}/100`" if _sc_val is not None else ""
        _st_badges = []
        if cur_page.get("approved"):
            _st_badges.append("Approved")
        if cur_page.get("edited"):
            _st_badges.append("Auto-Saved")
        if cur_page.get("ai_enhanced"):
            _st_badges.append(f"AI Polished ({cur_page.get('ai_provider_used', 'AI')})")
        _st_label = " · ".join(_st_badges) if _st_badges else "Ready"
        st.caption(
            f"📄 Page **{cur_p_num}/{len(page_numbers)}** · **{wc} words** · {cc} chars{_sc_chip} · "
            f"Status: `{_st_label}` · `{active_bundle.get('source_lang', 'eng')}` → `{active_bundle.get('target_lang', 'hin')}`"
        )

    # ---- Right Tabbed Inspector Panel (Photoshop / Figma Style: ✨ Assist | 🎨 Style | 🧹 Tools) ----
    with _inspector_col:
        with st.container(border=True):
            _insp_assist, _insp_style, _insp_tools = st.tabs(["✨ Assist", "🎨 Style", "🧹 Tools"])

            # ---- TAB 1: ✨ Assist (Guided Recommendations + Scoped AI Quick-Fix) ----
            with _insp_assist:
                def _save_translated_words(new_text: str) -> None:
                    cur_page["translated_text"] = new_text
                    cur_page["edited"] = True
                    cur_page["approved"] = cur_page["review_approved"] = False
                    _queue_editor_sync(new_text, page_num=cur_p_num)
                    _persist_manual_bundle()
                    st.session_state["studio_action_notice"] = (
                        "success",
                        f"Translated the selected words on Page {cur_p_num}. Please check them.",
                    )
                    st.rerun()

                _render_page_translation(
                    st,
                    page=cur_page,
                    text=edited_text or "",
                    source_lang=str(active_bundle.get("source_lang") or "eng"),
                    target_lang=str(active_bundle.get("target_lang") or "hin"),
                    tenant_id=current_user.tenant_id if current_user is not None else "local",
                    key=f"{lang_key}_{cur_p_num}",
                    job_active=_studio_bg_active,
                    translate_page=lambda: _trigger_studio_bg("draft_page", cur_p_num),
                    save_text=_save_translated_words,
                )
                st.divider()
                _qfixes = _page_recs["quick_fixes"]
                if _qfixes:
                    st.markdown(f"**Guided Fixes — Page {cur_p_num}**")
                    for _qf in _qfixes:
                        if st.button(
                            _qf["label"],
                            width="stretch",
                            key=f"insp_qf_{_qf['id']}_{lang_key}_{cur_p_num}",
                            help=_qf["reason"],
                        ):
                            if _qf["action"] in ("join_lines", "fix_punctuation", "format_bullets"):
                                cur_page["translated_text"] = edited_text
                                _bres = _studio_bulk_clean(
                                    active_bundle,
                                    action=_qf["action"],
                                    target_lang=active_bundle.get("target_lang", "hin"),
                                    scope="page",
                                    page_number=cur_p_num,
                                )
                                _queue_editor_sync(cur_page.get("translated_text", ""), page_num=cur_p_num)
                                _persist_manual_bundle()
                                st.session_state["studio_action_notice"] = ("success", _bres["summary"])
                                st.rerun()
                            elif _qf["action"] == "ai_fix_grammar":
                                with st.spinner(f"AI polishing Page {cur_p_num}..."):
                                    _res_qf = local_ai_fix_grammar(
                                        edited_text,
                                        target_lang=str(active_bundle.get("target_lang", "hin")),
                                        model_name=_chosen_ai_m,
                                    )
                                cur_page["translated_text"] = _res_qf["text"]
                                cur_page["ai_enhanced"] = True
                                _queue_editor_sync(_res_qf["text"], page_num=cur_p_num)
                                _persist_manual_bundle()
                                st.session_state["studio_action_notice"] = (
                                    "success",
                                    f"🪄 AI grammar polish applied to Page {cur_p_num}.",
                                )
                                st.rerun()
                else:
                    st.caption(f"✅ No layout or spacing issues detected on Page {cur_p_num}.")

                st.divider()
                st.markdown("**🤖 Scoped AI Quick-Fix**")
                _ai_scope = st.radio(
                    "AI Scope",
                    options=["page", "book"],
                    horizontal=True,
                    format_func=lambda s: f"Page {cur_p_num}" if s == "page" else f"All {len(page_numbers)} Pages (BG)",
                    key=f"insp_ai_scope_{lang_key}",
                    label_visibility="collapsed",
                )
                _tgt_disp_lang = str(active_bundle.get("target_lang", "hin"))
                from services.hitl_refiner import build_xss_safe_word_diff_html as _build_studio_diff

                if _ai_scope == "book":
                    st.caption(
                        f"Runs across **all {len(page_numbers)} pages** in a background thread "
                        "(visible in Threads & System Monitor — never blocks editing)."
                    )
                    if st.button(
                        f"🚀 Run Full 7-Gate AI ({len(page_numbers)} Pages)",
                        type="primary",
                        width="stretch",
                        disabled=_studio_bg_active,
                        key=f"insp_bg_all4_{lang_key}",
                    ):
                        _trigger_studio_bg("all4")
                    if st.button(
                        f"🪄 Fix Grammar — All {len(page_numbers)} Pages",
                        width="stretch",
                        disabled=_studio_bg_active,
                        key=f"insp_bg_gram_{lang_key}",
                    ):
                        _trigger_studio_bg("grammar")
                    if st.button(
                        f"📐 Auto-Align — All {len(page_numbers)} Pages",
                        width="stretch",
                        disabled=_studio_bg_active,
                        key=f"insp_bg_align_{lang_key}",
                    ):
                        _trigger_studio_bg("align")
                    if st.button(
                        f"💡 Suggest Words — All {len(page_numbers)} Pages",
                        width="stretch",
                        disabled=_studio_bg_active,
                        key=f"insp_bg_sug_{lang_key}",
                    ):
                        _trigger_studio_bg("suggestions")
                else:
                    if st.button(
                        f"🪄 Fix Grammar (Page {cur_p_num})",
                        width="stretch",
                        key=f"insp_pg_gram_{lang_key}_{cur_p_num}",
                    ):
                        _t0 = time.monotonic()
                        with st.spinner(f"Fixing grammar on Page {cur_p_num}..."):
                            res_g = local_ai_fix_grammar(
                                edited_text,
                                target_lang=_tgt_disp_lang,
                                model_name=_chosen_ai_m,
                            )
                        _el = round(time.monotonic() - _t0, 2)
                        _used_fb_g = bool(res_g.get("used_fallback"))
                        _fb_rsn_g = str(res_g.get("fallback_reason") or "").strip()
                        cur_page["translated_text"] = res_g["text"]
                        if not _used_fb_g:
                            cur_page["ai_enhanced"] = True
                        _queue_editor_sync(res_g["text"], page_num=cur_p_num)
                        _persist_manual_bundle()
                        _changed_g = res_g["text"].strip() != (edited_text or "").strip()
                        if _used_fb_g and _fb_rsn_g:
                            _sum_g = (
                                f"AI unavailable ({_fb_rsn_g}) — applied basic offline punctuation rules only."
                                if _changed_g
                                else f"AI did not run ({_fb_rsn_g}) — offline rules found no punctuation changes."
                            )
                            st.session_state["studio_action_notice"] = (
                                "warning",
                                f"⚠️ Fix Grammar ran offline fallback only: {_fb_rsn_g}",
                            )
                        else:
                            _sum_g = (
                                f"Polished grammar on Page {cur_p_num}."
                                if _changed_g
                                else f"Page {cur_p_num} grammar is already clean."
                            )
                        st.session_state["studio_local_ai_last_result"] = {
                            "action": "🪄 Fix Grammar",
                            "page": cur_p_num,
                            "elapsed": _el,
                            "changed": _changed_g,
                            "used_fallback": _used_fb_g,
                            "fallback_reason": _fb_rsn_g,
                            "engine": str(res_g.get("engine") or ""),
                            "summary": _sum_g,
                            "before": edited_text or "",
                            "after": res_g["text"] or "",
                        }
                        st.rerun()
                    if st.button(
                        f"📐 Auto-Format (Page {cur_p_num})",
                        width="stretch",
                        key=f"insp_pg_fmt_{lang_key}_{cur_p_num}",
                    ):
                        _t0 = time.monotonic()
                        with st.spinner(f"Formatting Page {cur_p_num}..."):
                            res_f = local_ai_auto_format_page(
                                edited_text,
                                target_lang=_tgt_disp_lang,
                                model_name=_chosen_ai_m,
                            )
                        _el = round(time.monotonic() - _t0, 2)
                        _used_fb_f = bool(res_f.get("used_fallback"))
                        _fb_rsn_f = str(res_f.get("fallback_reason") or "").strip()
                        cur_page["translated_text"] = res_f["text"]
                        _queue_editor_sync(res_f["text"], page_num=cur_p_num)
                        _persist_manual_bundle()
                        _changed_f = res_f["text"].strip() != (edited_text or "").strip()
                        if _used_fb_f and _fb_rsn_f:
                            _sum_f = (
                                f"AI unavailable ({_fb_rsn_f}) — applied basic offline formatting rules only."
                                if _changed_f
                                else f"AI did not run ({_fb_rsn_f}) — offline rules found no formatting changes."
                            )
                            st.session_state["studio_action_notice"] = (
                                "warning",
                                f"⚠️ Auto-Format ran offline fallback only: {_fb_rsn_f}",
                            )
                        else:
                            _sum_f = (
                                f"Cleaned paragraphs on Page {cur_p_num}."
                                if _changed_f
                                else f"Page {cur_p_num} formatting is already clean."
                            )
                        st.session_state["studio_local_ai_last_result"] = {
                            "action": "📐 Auto-Format",
                            "page": cur_p_num,
                            "elapsed": _el,
                            "changed": _changed_f,
                            "used_fallback": _used_fb_f,
                            "fallback_reason": _fb_rsn_f,
                            "engine": str(res_f.get("engine") or ""),
                            "summary": _sum_f,
                            "before": edited_text or "",
                            "after": res_f["text"] or "",
                        }
                        st.rerun()
                    if st.button(
                        f"💡 Suggest Better Words (Page {cur_p_num})",
                        width="stretch",
                        key=f"insp_pg_sug_{lang_key}_{cur_p_num}",
                    ):
                        with st.spinner(f"Analyzing word choices on Page {cur_p_num}..."):
                            res_s = local_ai_suggest_word_improvements(
                                edited_text,
                                target_lang=_tgt_disp_lang,
                                model_name=_chosen_ai_m,
                                page_number=cur_p_num,
                            )
                        new_sugs = res_s.get("suggestions", [])
                        _used_fb_s = bool(res_s.get("used_fallback"))
                        _fb_rsn_s = str(res_s.get("fallback_reason") or "").strip()
                        if new_sugs:
                            active_bundle.setdefault("suggestions", []).extend(new_sugs)
                            _persist_manual_bundle()
                        if _used_fb_s and _fb_rsn_s:
                            st.session_state["studio_action_notice"] = (
                                "warning",
                                f"AI unavailable ({_fb_rsn_s}) — added {len(new_sugs)} offline rule suggestion(s) for Page {cur_p_num}."
                                if new_sugs
                                else f"⚠️ Suggest Better Words could not reach AI: {_fb_rsn_s}. Raise the monthly cap in Admin Governance → AI Budget or configure an AI provider.",
                            )
                        else:
                            st.session_state["studio_action_notice"] = (
                                "success" if new_sugs else "info",
                                f"Added {len(new_sugs)} word suggestion(s) for Page {cur_p_num}."
                                if new_sugs
                                else f"No additional word suggestions needed on Page {cur_p_num}.",
                            )
                        st.rerun()

                # Compact inline Before/After diff card (only when a single-page fix just ran)
                _last_ai_res = st.session_state.get("studio_local_ai_last_result")
                if isinstance(_last_ai_res, dict) and int(_last_ai_res.get("page", -1)) == cur_p_num:
                    if _last_ai_res.get("used_fallback") and _last_ai_res.get("fallback_reason"):
                        st.warning(f"**{_last_ai_res['action']}** ({_last_ai_res.get('elapsed', 0)}s): {_last_ai_res['summary']}")
                    else:
                        st.caption(f"**{_last_ai_res['action']}** ({_last_ai_res.get('elapsed', 0)}s): {_last_ai_res['summary']}")
                    if _last_ai_res.get("changed") and _last_ai_res.get("before") and _last_ai_res.get("after"):
                        with st.expander("🔍 View Before / After Diff", expanded=False):
                            st.markdown(
                                _build_studio_diff(_last_ai_res["before"], _last_ai_res["after"]),
                                unsafe_allow_html=True,
                            )
                    if st.button("✖ Dismiss Diff", key=f"clr_loc_ai_res_{lang_key}_{cur_p_num}", width="stretch"):
                        st.session_state.pop("studio_local_ai_last_result", None)
                        st.rerun()

                # Pending Word Suggestions for this page (clean inline cards)
                all_lang_suggestions = active_bundle.setdefault("suggestions", [])
                page_suggestions = [s for s in all_lang_suggestions if int(s.get("page_number", 0)) == cur_p_num]
                pending_sugs = [s for s in page_suggestions if s.get("status", "pending") == "pending"]
                if pending_sugs:
                    st.divider()
                    st.markdown(f"**💡 Word Suggestions ({len(pending_sugs)} pending)**")
                    for s_idx, sug in enumerate(pending_sugs[:6]):
                        s_id = sug.get("suggestion_id", f"s_{s_idx}")
                        st.caption(f"`{sug.get('original_phrase', '')}` → **`{sug.get('suggested_phrase', '')}`**")
                        sc_a, sc_r = st.columns(2)
                        with sc_a:
                            if st.button("✅ Apply", key=f"sug_acc_{lang_key}_{cur_p_num}_{s_id}", width="stretch"):
                                apply_suggestion_action(active_bundle, s_id, "accept")
                                if current_user is not None:
                                    try:
                                        from services.terminology_store import TerminologyStore as _TStoreLearn

                                        _ts_learn = _TStoreLearn(storage_manager.base_dir / "book_terminology.db")
                                        _ts_learn.learn_approved_suggestion(
                                            tenant_id=current_user.tenant_id,
                                            book_context=str(active_bundle.get("book_context") or "default"),
                                            source_lang=str(active_bundle.get("source_lang") or "eng"),
                                            target_lang=str(active_bundle.get("target_lang") or _tgt_disp_lang),
                                            original_phrase=str(sug.get("original_phrase") or ""),
                                            suggested_phrase=str(sug.get("suggested_phrase") or ""),
                                            updated_by=str(current_user.username or current_user.user_id),
                                        )
                                    except Exception as _lrn_exc:
                                        from services.runtime_incident_store import record_runtime_incident as _rec_inc
                                        _rec_inc("web_app", "studio_learn_suggestion", _lrn_exc, severity="debug")
                                _queue_editor_sync(cur_page.get("translated_text", ""))
                                _persist_manual_bundle()
                                st.session_state["studio_action_notice"] = ("success", f"Applied suggestion on Page {cur_p_num}.")
                                st.rerun()
                        with sc_r:
                            if st.button("✖ Skip", key=f"sug_rej_{lang_key}_{cur_p_num}_{s_id}", width="stretch"):
                                apply_suggestion_action(active_bundle, s_id, "reject")
                                _persist_manual_bundle()
                                st.rerun()

                # Optional Cloud AI Polish (cleanly tucked away only when enabled by Admin)
                if allow_online_ai:
                    with st.expander("☁️ Cloud AI Polish (Claude / GPT / Gemini)", expanded=False):
                        ai_prov = st.selectbox(
                            "Provider",
                            options=list(SUGGESTED_AI_MODELS.keys()),
                            format_func=lambda k: SUGGESTED_AI_MODELS[k]["display_name"],
                            key="word_ai_provider",
                        )
                        ai_model = st.selectbox(
                            "Model",
                            options=SUGGESTED_AI_MODELS[ai_prov]["models"],
                            key=f"word_ai_model_{ai_prov}",
                        )
                        ai_redact = st.checkbox("Redact PII", value=True, key="word_ai_redact")
                        st.text_input(
                            f"{SUGGESTED_AI_MODELS[ai_prov]['display_name']} API Key",
                            value=st.session_state.get("online_api_key", ""),
                            type="password",
                            key="word_ai_online_api_key",
                        )
                        if st.button(f"✨ Polish Page {cur_p_num}", key=f"word_ai_btn_one_{lang_key}", width="stretch"):
                            api_key_val = str(st.session_state.get("word_ai_online_api_key") or st.session_state.get("online_api_key") or "")
                            if not api_key_val.strip():
                                st.error("Enter your API key above.")
                            else:
                                try:
                                    ctx_ai = auth_db.mint_verified_context_for_session(session_token, job_id=active_bundle["job_id"])
                                    res_ai = enhance_bundle_with_ai(
                                        active_bundle,
                                        provider_name=ai_prov,
                                        model_name=ai_model,
                                        api_key=api_key_val,
                                        scope="current",
                                        target_page=cur_p_num,
                                        redaction_enabled=ai_redact,
                                        ctx=ctx_ai,
                                        storage_manager=storage_manager,
                                    )
                                    _queue_editor_sync(cur_page.get("translated_text", ""), page_num=cur_p_num)
                                    _persist_manual_bundle()
                                    st.session_state["studio_action_notice"] = (
                                        "success",
                                        f"Cloud AI polished Page {cur_p_num} ({res_ai['updated_pages']} updated).",
                                    )
                                    st.rerun()
                                except Exception as exc:
                                    st.error(f"Cloud AI failed: {sanitize_error_message(exc)}")

            # ---- TAB 2: 🎨 Style (1-Click Presets + Clean Fine-Tune Typography) ----
            with _insp_style:
                style_scope = st.radio(
                    "Apply Style To",
                    options=["all", "page"],
                    horizontal=True,
                    format_func=lambda s: f"All {len(page_numbers)} Pages" if s == "all" else f"Page {cur_p_num} Only",
                    key=f"insp_style_scope_{lang_key}",
                )
                style_apply_all = (style_scope == "all")

                st.markdown("**1-Click Book Presets**")
                for _p_key, _p_def in _STUDIO_STYLE_PRESETS.items():
                    if st.button(
                        _p_def["label"],
                        width="stretch",
                        key=f"insp_preset_{_p_key}_{lang_key}_{cur_p_num}",
                        help=_p_def["description"],
                    ):
                        _n_pr = _studio_sync_layout(
                            active_bundle,
                            cur_p_num,
                            layout=dict(_p_def["layout"]),
                            apply_to_all=style_apply_all,
                        )
                        _persist_manual_bundle()
                        st.session_state["studio_action_notice"] = (
                            "success",
                            f"🎨 Applied **{_p_def['label']}** preset to **{_n_pr} page(s)**.",
                        )
                        st.rerun()

                with st.expander("⚙️ Fine-Tune Typography & Margins", expanded=False):
                    new_alignment = st.selectbox(
                        "Alignment",
                        options=list(VALID_ALIGNMENTS),
                        index=VALID_ALIGNMENTS.index(alignment),
                        format_func=lambda a: {"left": "⬅ Left", "center": "⬌ Center", "right": "➡ Right", "justify": "☰ Justify"}[a],
                        key=f"word_align_{lang_key}_{cur_p_num}",
                    )
                    new_font_family = st.selectbox(
                        "Font Family",
                        options=list(VALID_FONT_FAMILIES),
                        index=VALID_FONT_FAMILIES.index(font_family),
                        key=f"word_ff_{lang_key}_{cur_p_num}",
                    )
                    new_font_size = st.slider(
                        "Font Size (pt)",
                        min_value=9.0,
                        max_value=18.0,
                        value=font_size,
                        step=0.5,
                        key=f"word_fs_{lang_key}_{cur_p_num}",
                    )
                    new_line_spacing = st.slider(
                        "Line Spacing",
                        min_value=1.1,
                        max_value=2.2,
                        value=line_spacing,
                        step=0.1,
                        key=f"word_ls_{lang_key}_{cur_p_num}",
                    )
                    new_para_spacing = st.slider(
                        "Paragraph Spacing (pt)",
                        min_value=0,
                        max_value=18,
                        value=paragraph_spacing,
                        step=2,
                        key=f"word_ps_{lang_key}_{cur_p_num}",
                    )
                    new_indent = st.slider(
                        "First-Line Indent (em)",
                        min_value=0.0,
                        max_value=3.0,
                        value=first_line_indent_em,
                        step=0.25,
                        key=f"word_indent_{lang_key}_{cur_p_num}",
                    )
                    new_margin = st.selectbox(
                        "Margins",
                        options=list(MARGIN_PRESETS.keys()),
                        index=list(MARGIN_PRESETS.keys()).index(margin_preset),
                        format_func=lambda m: m.title(),
                        key=f"word_margin_{lang_key}_{cur_p_num}",
                    )
                    new_show_hdr = st.checkbox("Header", value=show_header, key=f"word_hdr_{lang_key}_{cur_p_num}")
                    new_hdr_txt = st.text_input("Header text", value=header_text, disabled=not new_show_hdr, key=f"word_hdr_txt_{lang_key}_{cur_p_num}")
                    new_show_ftr = st.checkbox("Footer", value=show_footer, key=f"word_ftr_{lang_key}_{cur_p_num}")
                    new_ftr_txt = st.text_input("Footer text", value=footer_text, disabled=not new_show_ftr, key=f"word_ftr_txt_{lang_key}_{cur_p_num}")
                    new_show_pgnum = st.checkbox("Show Page Numbers", value=show_page_numbers, key=f"word_pgnum_{lang_key}_{cur_p_num}")

                    if st.button(
                        f"⚡ Apply Style ({'All ' + str(len(page_numbers)) + ' Pages' if style_apply_all else 'Page ' + str(cur_p_num)})",
                        type="primary",
                        width="stretch",
                        key=f"qc_apply_layout_{lang_key}_{cur_p_num}",
                    ):
                        _custom_layout = {
                            "alignment": new_alignment,
                            "font_size": new_font_size,
                            "line_spacing": new_line_spacing,
                            "margin_preset": new_margin,
                            "font_family": new_font_family,
                            "paragraph_spacing": new_para_spacing,
                            "first_line_indent_em": new_indent,
                            "show_header": new_show_hdr,
                            "header_text": new_hdr_txt,
                            "show_footer": new_show_ftr,
                            "footer_text": new_ftr_txt,
                            "show_page_numbers": new_show_pgnum,
                        }
                        _n_upd = _studio_sync_layout(
                            active_bundle,
                            cur_p_num,
                            layout=_custom_layout,
                            apply_to_all=style_apply_all,
                        )
                        _persist_manual_bundle()
                        st.session_state["studio_action_notice"] = (
                            "success",
                            f"✅ Applied **{new_alignment.title()} · {new_font_size}pt {new_font_family}** to **{_n_upd} page(s)**.",
                        )
                        st.rerun()

            # ---- TAB 3: 🧹 Tools (Cleanup, Bulk Approve, Find & Replace, Revert) ----
            with _insp_tools:
                tools_scope = st.radio(
                    "Cleanup Scope",
                    options=["page", "all"],
                    horizontal=True,
                    format_func=lambda s: f"Page {cur_p_num}" if s == "page" else f"All {len(page_numbers)} Pages",
                    key="word_ribbon_scope",
                )
                if st.button("🔗 Join Broken Lines", width="stretch", key=f"qc_join_{lang_key}_{cur_p_num}"):
                    cur_page["translated_text"] = edited_text
                    _bres = _studio_bulk_clean(
                        active_bundle,
                        action="join_lines",
                        target_lang=active_bundle.get("target_lang", "hin"),
                        scope=tools_scope,
                        page_number=cur_p_num,
                    )
                    for _mp in _bres["modified_page_numbers"]:
                        _mpg = next((p for p in active_bundle.get("pages", []) if int(p.get("page_number", 0)) == _mp), None)
                        if _mpg:
                            _queue_editor_sync(_mpg.get("translated_text", ""), page_num=_mp)
                    _persist_manual_bundle()
                    st.session_state["studio_action_notice"] = ("success", _bres["summary"])
                    st.rerun()

                if st.button("✨ Fix Punctuation / Spacing", width="stretch", key=f"qc_punct_{lang_key}_{cur_p_num}"):
                    cur_page["translated_text"] = edited_text
                    _bres = _studio_bulk_clean(
                        active_bundle,
                        action="fix_punctuation",
                        target_lang=active_bundle.get("target_lang", "hin"),
                        scope=tools_scope,
                        page_number=cur_p_num,
                    )
                    for _mp in _bres["modified_page_numbers"]:
                        _mpg = next((p for p in active_bundle.get("pages", []) if int(p.get("page_number", 0)) == _mp), None)
                        if _mpg:
                            _queue_editor_sync(_mpg.get("translated_text", ""), page_num=_mp)
                    _persist_manual_bundle()
                    st.session_state["studio_action_notice"] = ("success", _bres["summary"])
                    st.rerun()

                if st.button("• Format Bullets", width="stretch", key=f"qc_bullets_{lang_key}_{cur_p_num}"):
                    cur_page["translated_text"] = edited_text
                    _bres = _studio_bulk_clean(
                        active_bundle,
                        action="format_bullets",
                        target_lang=active_bundle.get("target_lang", "hin"),
                        scope=tools_scope,
                        page_number=cur_p_num,
                    )
                    for _mp in _bres["modified_page_numbers"]:
                        _mpg = next((p for p in active_bundle.get("pages", []) if int(p.get("page_number", 0)) == _mp), None)
                        if _mpg:
                            _queue_editor_sync(_mpg.get("translated_text", ""), page_num=_mp)
                    _persist_manual_bundle()
                    st.session_state["studio_action_notice"] = ("success", _bres["summary"])
                    st.rerun()

                if st.button(f"✅ Approve All {len(page_numbers)} Pages", width="stretch", key=f"qc_approve_all_{lang_key}"):
                    _studio_bulk_clean(active_bundle, action="approve_all", scope="all")
                    _persist_manual_bundle()
                    st.session_state["studio_action_notice"] = (
                        "success",
                        f"✅ Approved all {len(page_numbers)} page(s) in this book.",
                    )
                    st.rerun()

                if st.button(f"↩️ Revert Page {cur_p_num}", width="stretch", key=f"qc_revert_{lang_key}_{cur_p_num}"):
                    reverted_pg = reset_page_to_original(active_bundle, cur_p_num)
                    _queue_editor_sync(reverted_pg.get("translated_text", ""))
                    _persist_manual_bundle()
                    st.session_state["studio_action_notice"] = ("info", f"Reverted Page {cur_p_num} to its initial translation.")
                    st.rerun()

                with st.expander("🔍 Find & Replace", expanded=False):
                    fr_find = st.text_input("Find", key=f"fr_find_{lang_key}")
                    fr_repl = st.text_input("Replace with", key=f"fr_repl_{lang_key}")
                    fr_scope = st.selectbox(
                        "Scope",
                        options=["all", "page"],
                        format_func=lambda s: "Entire Book" if s == "all" else f"Page {cur_p_num} Only",
                        key=f"fr_scope_{lang_key}",
                    )
                    if st.button("🔁 Replace", key=f"fr_btn_{lang_key}", disabled=(not fr_find), width="stretch"):
                        fr_out = find_and_replace_in_bundle(
                            active_bundle,
                            fr_find,
                            fr_repl,
                            page_number=cur_p_num if fr_scope == "page" else None,
                        )
                        for _pg in active_bundle.get("pages", []):
                            _pn = int(_pg.get("page_number", 0))
                            if fr_scope == "all" or _pn == cur_p_num:
                                _queue_editor_sync(_pg.get("translated_text", ""), page_num=_pn)
                        _persist_manual_bundle()
                        st.session_state["studio_action_notice"] = (
                            "success",
                            f"Replaced {fr_out['replacements']} occurrence(s) across {fr_out['pages_modified']} page(s).",
                        )
                        st.rerun()

    # ---- Layer 3: Unmistakable Whole-Book Publish Bar (Saves ENTIRE Book to Library) ----
    _pub_sum = _build_publish_summary(active_bundle)
    with st.container(border=True):
        pub_h1, pub_h2 = st.columns([2.6, 1.4])
        with pub_h1:
            st.markdown(f"##### 📚 Publish Entire Book to Library — All {_pub_sum['total_pages']} Pages")
            st.caption(
                f"**Scope:** {_pub_sum['scope_text']} · "
                f"Exports your **complete {_pub_sum['total_pages']}-page book** (all page edits & typography) into `books/{{folder}}/`."
            )
        with pub_h2:
            st.markdown(f"**Status:** {_pub_sum['readiness_badge']}")

        sv1, sv2, sv3 = st.columns([1.8, 1.2, 1.5])
        with sv1:
            save_ctx_name = st.text_input(
                "Target Book Folder",
                value=active_bundle.get("book_context", "my_book"),
                key=f"studio_save_ctx_{lang_key}",
            )
        with sv2:
            save_fmt = st.selectbox(
                "Export Format",
                options=["pdf", "docx", "xlsx", "html", "txt", "md"],
                format_func=lambda f: {
                    "pdf": "📄 PDF (Entire Book)",
                    "docx": "📝 Word (.docx)",
                    "xlsx": "📊 Excel (.xlsx)",
                    "html": "🌐 HTML",
                    "txt": "📃 TXT",
                    "md": "🧾 Markdown",
                }[f],
                key=f"studio_save_fmt_{lang_key}",
            )
        with sv3:
            st.write("")
            if st.button(
                f"📚 Publish Entire Book ({_pub_sum['total_pages']} Pages)",
                type="primary",
                width="stretch",
                key=f"studio_save_book_btn_{lang_key}",
            ):
                try:
                    apply_page_editor_changes(
                        active_bundle,
                        cur_p_num,
                        translated_text=edited_text,
                        alignment=alignment,
                        font_size=font_size,
                        line_spacing=line_spacing,
                        margin_preset=margin_preset,
                        font_family=font_family,
                        paragraph_spacing=paragraph_spacing,
                        first_line_indent_em=first_line_indent_em,
                        show_header=show_header,
                        header_text=header_text,
                        show_footer=show_footer,
                        footer_text=footer_text,
                        show_page_numbers=show_page_numbers,
                        apply_layout_to_all=False,
                    )
                    ctx_sv = auth_db.mint_verified_context_for_session(session_token)
                    saved_res = save_editor_bundle_to_book_folder(
                        active_bundle,
                        book_context=save_ctx_name,
                        export_format=save_fmt,
                        ctx=ctx_sv,
                        storage_manager=storage_manager,
                    )
                    st.session_state["studio_last_published_book"] = {
                        "filename": saved_res["filename"],
                        "book_context": saved_res["book_context"],
                        "pages": _pub_sum["total_pages"],
                    }
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not publish book to Library: {sanitize_error_message(exc)}")

        _last_pub = st.session_state.get("studio_last_published_book")
        if isinstance(_last_pub, dict) and _last_pub.get("filename"):
            pc1, pc2 = st.columns([2.6, 1.4])
            with pc1:
                st.success(
                    f"✅ Published complete **{_last_pub.get('pages', _pub_sum['total_pages'])}-page book** "
                    f"as `{_last_pub['filename']}` in `books/{_last_pub['book_context']}/`!"
                )
            with pc2:
                if st.button(
                    "📚 Open & Download in Book Library →",
                    type="primary",
                    width="stretch",
                    key=f"studio_pub_open_lib_{lang_key}",
                ):
                    st.session_state["library_filter_book_context"] = ""
                    st.session_state["library_search_query"] = ""
                    st.session_state["library_status_filter"] = "all"
                    request_tab_navigation(
                        st.session_state,
                        "books",
                        notice=f"📚 Opened Book Library for `{_last_pub['filename']}`.",
                    )
                    st.rerun()


def _render_ai_correction_tab(
    *,
    processed_bundle: Optional[Dict[str, Any]],
    multi_bundle: Optional[Dict[str, Any]] = None,
    code_to_label: Optional[Dict[str, str]] = None,
    session_token: str,
    auth_db: AuthDatabase,
    storage_manager: StorageManager,
    current_user: AuthenticatedUser,
) -> None:
    """
    Dedicated, always-visible Local AI Correction & Offline Book RAG tab:
    - Real-time Ollama health bar, installed model prioritization, and 1-click Test Local AI Now.
    - Works on Active/Completed Conversion jobs, Local Book Folder files, or a Direct Text Sandbox.
    - Side-by-side Before vs. After + inline word-level diff, latency, engine badge, and safety guard.
    - Batch page-range correction + Tenant-isolated SQLite FTS5 Offline Book RAG & Q&A.
    """
    lang_label = lambda code: (code_to_label or {}).get(code, code)
    st.subheader("🤖 DigitalOcean AI Correction & Offline Book RAG")
    st.caption(
        "Polish translations with your DigitalOcean Serverless Inference AI model (with automatic Local Ollama / offline fallback), "
        "inspect Before vs. After word diffs, and keep terminology consistent across chapters using Offline Book RAG."
    )

    # Tenant-isolated SQLite FTS5 Offline RAG store
    ctx_rag = auth_db.mint_verified_context_for_session(session_token)
    with tenant_job_scope(ctx_rag):
        rag_db_path = resolve_within(storage_manager.get_tenant_root(ctx_rag), "rag", "knowledge_index.db")
    rag_engine = OfflineBookRAG(rag_db_path)

    # ---- 1. Unified DigitalOcean Serverless Inference Command Bar ----
    from services.editorial_studio_ui import render_do_ai_command_bar
    _do_corr_bar = render_do_ai_command_bar(key_prefix="ai_corr_do", current_user=current_user)
    chosen_model = _do_corr_bar["selected_model"]

    # ---- 2. Source Selector (Active Job / Book Folder / Direct Text Sandbox) ----
    with st.container(border=True):
        sc1, sc2 = st.columns([1.8, 2.2])
        with sc1:
            corr_source = st.radio(
                "What would you like to correct?",
                options=["conversion", "local_file", "sandbox"],
                index=0 if (multi_bundle or processed_bundle) else 2,
                format_func=lambda m: {
                    "conversion": "📄 Active / Completed Conversion",
                    "local_file": "📂 Local Book Folder File",
                    "sandbox": "✍️ Direct Text Sandbox",
                }[m],
                horizontal=True,
                key="ai_corr_source_mode",
            )

        active_bundle: Optional[Dict[str, Any]] = None
        active_lang: Optional[str] = None
        if corr_source == "conversion":
            if multi_bundle and multi_bundle.get("languages"):
                avail_langs = list(multi_bundle.get("target_langs") or multi_bundle["languages"].keys())
                with sc2:
                    active_lang = st.selectbox(
                        "Target Language",
                        options=avail_langs,
                        format_func=lang_label,
                        key="ai_corr_lang_select",
                    )
                active_bundle = multi_bundle["languages"][active_lang]
            elif processed_bundle and processed_bundle.get("pages"):
                active_bundle = processed_bundle
                active_lang = processed_bundle.get("target_lang", "hin")
                with sc2:
                    st.caption(f"Loaded: `{active_bundle.get('original_filename', 'document')}` ({len(active_bundle['pages'])} page(s))")
            else:
                with sc2:
                    st.info("No active conversion job loaded yet. Translate a document or switch to **Direct Text Sandbox**.")
        elif corr_source == "local_file":
            with sc2:
                editable_files = list_tenant_editable_files(ctx_rag, storage_manager)
                if not editable_files:
                    st.info("No editable files in your Book Folder yet.")
                else:
                    lf1, lf2 = st.columns([2.6, 1.2])
                    with lf1:
                        picked_f = st.selectbox(
                            "Book Folder File",
                            options=editable_files,
                            format_func=lambda f: f"{f['display_label']} ({f['size_kb']} KB)",
                            key="ai_corr_local_select",
                        )
                    with lf2:
                        st.write("")
                        if st.button("📂 Load File", key="ai_corr_load_local_btn"):
                            st.session_state["studio_local_bundle"] = load_local_file_into_editor_bundle(
                                picked_f["path"],
                                ctx=ctx_rag,
                                storage_manager=storage_manager,
                            )
                            st.rerun()
            if st.session_state.get("studio_local_bundle"):
                active_bundle = st.session_state["studio_local_bundle"]
                active_lang = active_bundle.get("target_lang", "hin")
        else:
            with sc2:
                sandbox_lang = st.selectbox(
                    "Language of Text",
                    options=list((code_to_label or {"hin": "Hindi", "eng": "English"}).keys()),
                    index=list((code_to_label or {"hin": "Hindi"}).keys()).index("hin")
                    if "hin" in (code_to_label or {"hin": "Hindi"})
                    else 0,
                    format_func=lang_label,
                    key="ai_corr_sandbox_lang",
                )

    # ---- 3. Correction Controls & RAG Toggle ----
    book_ctx_active = (active_bundle or {}).get("book_context") or "sandbox"
    tgt_lang_active = (
        st.session_state.get("ai_corr_sandbox_lang", "hin")
        if corr_source == "sandbox"
        else (active_lang or (active_bundle or {}).get("target_lang", "hin"))
    )

    with st.container(border=True):
        cc1, cc2, cc3 = st.columns([1.8, 1.8, 1.2])
        with cc1:
            corr_mode = st.selectbox(
                "Correction Mode",
                options=list(CORRECTION_MODES.keys()),
                format_func=lambda k: CORRECTION_MODES[k]["label"],
                key="ai_corr_mode_select",
            )
        with cc2:
            custom_instr = st.text_input(
                "Optional Custom Instruction",
                placeholder="e.g. Use formal Hindi; keep technical terms in English",
                key="ai_corr_custom_instr",
            )
        with cc3:
            rag_stats = rag_engine.get_stats(current_user.tenant_id, book_context=book_ctx_active if corr_source != "sandbox" else None)
            use_rag = st.toggle(
                "📚 Use Book RAG Context",
                value=(rag_stats["chunks"] > 0 or rag_stats["glossary_terms"] > 0),
                help="Retrieves matching glossary terms & approved book excerpts (<250 tokens) to keep names and terminology consistent.",
                key="ai_corr_use_rag",
            )
            st.caption(f"RAG: {rag_stats['pages']} pg · {rag_stats['glossary_terms']} terms")

        # Determine text to correct
        cur_p_num: Optional[int] = None
        input_text_to_correct = ""
        page_numbers: List[int] = []
        if corr_source == "sandbox":
            input_text_to_correct = st.text_area(
                "Paste any text to polish with Local AI",
                value=st.session_state.get(
                    "ai_corr_sandbox_text",
                    "हमारे होटल में आपका स्वागत है . और सेवा बहुत अच्छा है",
                ),
                height=160,
                key="ai_corr_sandbox_text",
            )
        elif active_bundle and active_bundle.get("pages"):
            pages = active_bundle["pages"]
            page_numbers = [int(p["page_number"]) for p in pages]
            cur_p_num = st.selectbox(
                "Select Page to Correct",
                options=page_numbers,
                format_func=lambda pn: f"Page {pn} of {len(page_numbers)}",
                key=f"ai_corr_page_select_{tgt_lang_active}",
            )
            cur_pg_obj = next((p for p in pages if int(p["page_number"]) == int(cur_p_num)), pages[0])
            input_text_to_correct = cur_pg_obj.get("translated_text", "")
            st.text_area(
                f"Current Text — Page {cur_p_num}",
                value=input_text_to_correct,
                height=160,
                disabled=True,
                key=f"ai_corr_preview_in_{tgt_lang_active}_{cur_p_num}",
            )

        btn_r1, btn_r2 = st.columns([1.6, 2.0])
        with btn_r1:
            run_single = st.button(
                "🚀 Run Local AI Correction",
                type="primary",
                disabled=(not (input_text_to_correct or "").strip()),
                key="ai_corr_run_single_btn",
                width="stretch",
            )

        if run_single and (input_text_to_correct or "").strip():
            rag_block = ""
            rag_hits_meta = {"chunks": 0, "glossary": 0}
            if use_rag:
                retrieved = rag_engine.retrieve_context(
                    tenant_id=current_user.tenant_id,
                    query_text=input_text_to_correct,
                    book_context=book_ctx_active if corr_source != "sandbox" else None,
                    target_lang=tgt_lang_active,
                    exclude_page=cur_p_num,
                    top_k=3,
                )
                rag_block = format_rag_prompt_block(retrieved)
                rag_hits_meta = {
                    "chunks": len(retrieved.get("chunks") or []),
                    "glossary": len(retrieved.get("glossary") or []),
                }
                st.session_state["ai_corr_last_rag_trace"] = {
                    "action": "AI Correction Grounding",
                    "query_preview": input_text_to_correct[:160],
                    "trace": retrieved.get("trace") or {},
                    "chunks": retrieved.get("chunks") or [],
                    "glossary": retrieved.get("glossary") or [],
                    "prompt_block": rag_block,
                }
            with st.spinner(f"Running Local AI (`{chosen_model}`) — this may take a few seconds on CPU..."):
                corr_res = local_ai_correct_text(
                    input_text_to_correct,
                    target_lang=tgt_lang_active,
                    model_name=chosen_model,
                    correction_mode=corr_mode,
                    custom_instruction=custom_instr,
                    rag_context=rag_block,
                )
            st.session_state["ai_corr_pending_result"] = {
                "source_mode": corr_source,
                "page_number": cur_p_num,
                "target_lang": tgt_lang_active,
                "before": input_text_to_correct,
                "result": corr_res,
                "rag_hits": rag_hits_meta,
            }

        # Batch page-range correction for multi-page documents
        if corr_source != "sandbox" and active_bundle and len(page_numbers) > 1:
            with btn_r2:
                with st.expander(f"📚 Batch Correct Page Range (1–{len(page_numbers)})", expanded=False):
                    bp1, bp2, bp3 = st.columns([1.0, 1.0, 1.4])
                    with bp1:
                        b_start = st.number_input("From Page", min_value=1, max_value=len(page_numbers), value=1, key="ai_corr_b_start")
                    with bp2:
                        b_end = st.number_input("To Page", min_value=1, max_value=len(page_numbers), value=min(3, len(page_numbers)), key="ai_corr_b_end")
                    with bp3:
                        st.write("")
                        run_batch = st.button("▶ Run Batch Correction", key="ai_corr_run_batch_btn")
                    if run_batch:
                        lo_p, hi_p = int(min(b_start, b_end)), int(max(b_start, b_end))
                        target_pns = [pn for pn in page_numbers if lo_p <= pn <= hi_p]
                        b_prog = st.progress(0.0, text=f"Polishing {len(target_pns)} page(s) with `{chosen_model}`...")
                        llm_used_cnt = 0
                        changed_cnt = 0
                        for idx_b, pn_b in enumerate(target_pns, start=1):
                            pg_b = next(p for p in active_bundle["pages"] if int(p["page_number"]) == pn_b)
                            txt_b = pg_b.get("translated_text", "")
                            rag_blk_b = ""
                            if use_rag and txt_b.strip():
                                ret_b = rag_engine.retrieve_context(
                                    tenant_id=current_user.tenant_id,
                                    query_text=txt_b,
                                    book_context=book_ctx_active,
                                    target_lang=tgt_lang_active,
                                    exclude_page=pn_b,
                                    top_k=3,
                                )
                                rag_blk_b = format_rag_prompt_block(ret_b)
                            r_b = local_ai_correct_text(
                                txt_b,
                                target_lang=tgt_lang_active,
                                model_name=chosen_model,
                                correction_mode=corr_mode,
                                custom_instruction=custom_instr,
                                rag_context=rag_blk_b,
                            )
                            if not r_b["used_fallback"]:
                                llm_used_cnt += 1
                            if r_b["changed"]:
                                changed_cnt += 1
                                apply_page_editor_changes(active_bundle, pn_b, translated_text=r_b["text"])
                                st.session_state[f"_pending_sync_word_edit_{tgt_lang_active}_{pn_b}"] = r_b["text"]
                            b_prog.progress(idx_b / max(1, len(target_pns)), text=f"Polished Page {pn_b} ({idx_b}/{len(target_pns)})...")
                        if corr_source == "local_file":
                            st.session_state["studio_local_bundle"] = active_bundle
                        elif multi_bundle and active_lang:
                            multi_bundle["languages"][active_lang] = active_bundle
                            st.session_state["multi_bundle"] = multi_bundle
                        st.session_state["processed_bundle"] = active_bundle
                        st.success(
                            f"Batch complete: polished {len(target_pns)} page(s) · "
                            f"{llm_used_cnt} via Local Ollama · {changed_cnt} page(s) updated."
                        )

    # ---- 4. Before vs. After Visual Diff & Apply Gate ----
    pending = st.session_state.get("ai_corr_pending_result")
    if pending:
        p_res = pending["result"]
        r_hits = pending.get("rag_hits") or {"chunks": 0, "glossary": 0}
        with st.container(border=True):
            st.markdown("##### 🔍 Before vs. After Comparison")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(
                "Engine Used",
                "🟢 Local Ollama" if not p_res["used_fallback"] else "⚪ Offline Rules",
                p_res["model"] if not p_res["used_fallback"] else "Fallback",
            )
            m2.metric("Latency", f"{p_res['elapsed_seconds']}s", "Changed" if p_res["changed"] else "No diff")
            m3.metric("RAG Context", f"{r_hits['chunks']} excerpts", f"{r_hits['glossary']} glossary terms")
            m4.metric("Safety Guard", "✅ Passed" if p_res["safety_ok"] else "⚠️ Guarded", "Numbers & dates")

            if p_res["used_fallback"]:
                st.warning(f"Fell back to deterministic `offline_rules`: {p_res.get('fallback_reason') or 'Local LLM unavailable.'}")

            st.markdown("**Highlighted Word-Level Diff** *(red = removed, green = added)*")
            st.markdown(p_res["diff_html"], unsafe_allow_html=True)

            dc1, dc2 = st.columns(2)
            with dc1:
                st.caption("Before")
                st.text_area("diff_before", value=pending["before"], height=160, disabled=True, label_visibility="collapsed", key="ai_corr_diff_before")
            with dc2:
                st.caption("After (AI Corrected)")
                st.text_area("diff_after", value=p_res["text"], height=160, disabled=True, label_visibility="collapsed", key="ai_corr_diff_after")

            ac1, ac2 = st.columns([1.4, 1.2])
            if pending["source_mode"] != "sandbox" and active_bundle is not None and pending.get("page_number") is not None:
                with ac1:
                    if st.button("✅ Apply Correction to Page", type="primary", key="ai_corr_apply_btn", width="stretch"):
                        pn_apply = int(pending["page_number"])
                        apply_page_editor_changes(active_bundle, pn_apply, translated_text=p_res["text"])
                        st.session_state[f"_pending_sync_word_edit_{pending['target_lang']}_{pn_apply}"] = p_res["text"]
                        if pending["source_mode"] == "local_file":
                            st.session_state["studio_local_bundle"] = active_bundle
                        elif multi_bundle and active_lang:
                            multi_bundle["languages"][active_lang] = active_bundle
                            st.session_state["multi_bundle"] = multi_bundle
                        st.session_state["processed_bundle"] = active_bundle
                        st.session_state.pop("ai_corr_pending_result", None)
                        st.success(f"Applied AI correction to Page {pn_apply}! Synced with Page Editing Studio.")
                        st.rerun()
            with ac2:
                if st.button("❌ Discard", key="ai_corr_discard_btn", width="stretch"):
                    st.session_state.pop("ai_corr_pending_result", None)
                    st.rerun()

    # ---- 5. Offline Book RAG — Library Ingestion, Rebuild Book, How RAG Works & Q&A ----
    st.divider()
    with st.container(border=True):
        st.subheader("📚 Offline Book RAG — Library Ingestion, Book Rebuild & Live Trace")
        st.caption(
            "Zero-GPU SQLite FTS5 knowledge base isolated to your workspace. Ingest books from your Book Library, "
            "rebuild consistent glossary-enforced books from RAG, and inspect exactly how RAG grounds Ollama."
        )

        # ---- 5A. Visual "How Offline RAG Works" Pipeline Strip + Live Retrieval Trace ----
        st.markdown(
            "<div style='display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin:4px 0 12px 0;'>"
            "<span style='padding:4px 10px;border-radius:999px;font-size:12px;font-weight:600;background:#EFF6FF;color:#1D4ED8;border:1px solid #BFDBFE;'>1. Ingest Library Book → SQLite FTS5</span>"
            "<span style='color:#9CA3AF;'>→</span>"
            "<span style='padding:4px 10px;border-radius:999px;font-size:12px;font-weight:600;background:#FEF3C7;color:#92400E;border:1px solid #FDE68A;'>2. Match & Rank (BM25 + Indic Tokens)</span>"
            "<span style='color:#9CA3AF;'>→</span>"
            "<span style='padding:4px 10px;border-radius:999px;font-size:12px;font-weight:600;background:#F3E8FF;color:#6B21A8;border:1px solid #E9D5FF;'>3. Inject Compact &lt;250-Token Context + Glossary</span>"
            "<span style='color:#9CA3AF;'>→</span>"
            "<span style='padding:4px 10px;border-radius:999px;font-size:12px;font-weight:600;background:#DCFCE7;color:#166534;border:1px solid #86EFAC;'>4. Local Ollama Polish / Book Rebuild</span>"
            "</div>",
            unsafe_allow_html=True,
        )

        all_rag_stats = rag_engine.get_stats(current_user.tenant_id)
        indexed_books = rag_engine.list_indexed_books(current_user.tenant_id)
        rs1, rs2, rs3, rs4 = st.columns(4)
        rs1.metric("Indexed Books", str(len(indexed_books)))
        rs2.metric("Indexed Pages", str(all_rag_stats["pages"]))
        rs3.metric("Searchable Chunks", str(all_rag_stats["chunks"]), "FTS5 ON" if all_rag_stats["fts5_enabled"] else "Unicode")
        rs4.metric("Glossary Rules", str(all_rag_stats["glossary_terms"]))

        last_trace = st.session_state.get("ai_corr_last_rag_trace")
        with st.expander(
            "🔬 How RAG Worked on Your Last Query (Live Retrieval Trace)"
            + (f" — {last_trace['action']}" if last_trace else " — run AI Correction or Ask RAG to inspect"),
            expanded=bool(last_trace),
        ):
            if not last_trace:
                st.info(
                    "Ingest a book below, then run **Run Local AI Correction** (with `Use Book RAG Context` ON) "
                    "or **Ask Offline RAG** to see the exact tokens matched, retrieval speed (ms), retrieved `[Page N]` "
                    "chunks, and the `<reference_context>` block injected into Ollama."
                )
            else:
                tr_meta = last_trace.get("trace") or {}
                tm1, tm2, tm3, tm4 = st.columns(4)
                tm1.metric("Retrieval Speed", f"{tr_meta.get('retrieval_ms', 0.0)} ms")
                tm2.metric("Match Method", str(tr_meta.get("match_method", "none")))
                tm3.metric("Retrieved Chunks", str(len(last_trace.get("chunks") or [])))
                tm4.metric("Matched Glossary", str(len(last_trace.get("glossary") or [])))
                q_toks = tr_meta.get("query_tokens") or []
                if q_toks:
                    st.caption("Extracted Query Tokens: " + ", ".join(f"`{t}`" for t in q_toks))
                if last_trace.get("glossary"):
                    st.markdown("**Matched Glossary Rules:**")
                    for gm in last_trace["glossary"]:
                        st.markdown(f"- `{gm['source_term']}` → **`{gm['target_term']}`**")
                if last_trace.get("chunks"):
                    st.markdown("**Top Retrieved Book Chunks:**")
                    for ch in last_trace["chunks"]:
                        st.markdown(
                            f"- **`{ch.get('book_context', '')}` · Page {ch.get('page_number', '?')}**: "
                            f"{str(ch.get('translated_text') or ch.get('source_text') or '')[:200]}"
                        )
                if last_trace.get("prompt_block"):
                    st.caption(f"Exact `<reference_context>` injected into Ollama ({len(last_trace['prompt_block'])} chars):")
                    st.code(last_trace["prompt_block"], language="text")

        # ---- 5B. Ingest Books Saved in Your Book Library ----
        st.markdown("##### 📥 Ingest Books from Your Book Library into RAG")
        lib_files = list_tenant_editable_files(ctx_rag, storage_manager)
        ing1, ing2, ing3 = st.columns([2.4, 1.3, 1.3])
        if not lib_files:
            with ing1:
                st.info("No editable books (.pdf, .txt, .md, .json) saved in your Book Library yet. Convert & save a book first.")
        else:
            with ing1:
                picked_lib_file = st.selectbox(
                    "Select Book from Your Book Library",
                    options=lib_files,
                    format_func=lambda f: f"{f['display_label']} ({f['size_kb']} KB)",
                    key="rag_ingest_library_select",
                )
            with ing2:
                st.write("")
                if st.button("📥 Ingest Selected Book", type="primary", key="rag_ingest_one_btn", width="stretch"):
                    try:
                        loaded_b = load_local_file_into_editor_bundle(
                            picked_lib_file["path"],
                            ctx=ctx_rag,
                            storage_manager=storage_manager,
                        )
                        idx_out = rag_engine.index_book_pages(
                            tenant_id=current_user.tenant_id,
                            book_context=loaded_b["book_context"],
                            pages=loaded_b["pages"],
                            target_lang=loaded_b.get("target_lang", "hin"),
                        )
                        st.success(
                            f"Ingested `{loaded_b['original_filename']}` into RAG: "
                            f"{idx_out['indexed_pages']} page(s), {idx_out['indexed_chunks']} chunk(s)."
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not ingest book: {sanitize_error_message(exc)}")
            with ing3:
                st.write("")
                if st.button(f"📚 Ingest ALL ({len(lib_files)})", key="rag_ingest_all_btn", width="stretch"):
                    prog_ing = st.progress(0.0, text="Ingesting Book Library into Offline RAG...")
                    ok_cnt, total_chunks_ing = 0, 0
                    for idx_f, lf in enumerate(lib_files, start=1):
                        try:
                            lb_i = load_local_file_into_editor_bundle(
                                lf["path"],
                                ctx=ctx_rag,
                                storage_manager=storage_manager,
                            )
                            io_res = rag_engine.index_book_pages(
                                tenant_id=current_user.tenant_id,
                                book_context=lb_i["book_context"],
                                pages=lb_i["pages"],
                                target_lang=lb_i.get("target_lang", "hin"),
                            )
                            ok_cnt += 1
                            total_chunks_ing += int(io_res["indexed_chunks"])
                        except Exception as _sil_exc:
                            from services.runtime_incident_store import record_runtime_incident as _rec_inc
                            _rec_inc("web_app", "_render_ai_correction_tab_L8741", _sil_exc, severity="debug")
                        prog_ing.progress(idx_f / max(1, len(lib_files)), text=f"Ingested {idx_f}/{len(lib_files)} book(s)...")
                    st.success(f"Ingested {ok_cnt} of {len(lib_files)} library book(s) ({total_chunks_ing} searchable chunks)!")
                    st.rerun()

        if active_bundle and active_bundle.get("pages"):
            if st.button("📥 Also Index Currently Loaded Conversion into RAG", key="ai_corr_index_rag_btn"):
                idx_out = rag_engine.index_book_pages(
                    tenant_id=current_user.tenant_id,
                    book_context=book_ctx_active,
                    pages=active_bundle["pages"],
                    target_lang=tgt_lang_active,
                )
                st.success(
                    f"Indexed {idx_out['indexed_pages']} page(s) ({idx_out['indexed_chunks']} chunks) "
                    f"for `{idx_out['book_context']}`."
                )
                st.rerun()

        if indexed_books:
            with st.expander(f"📋 Indexed Books Currently in RAG ({len(indexed_books)})", expanded=False):
                for ib in indexed_books:
                    ib1, ib2 = st.columns([3.8, 1.0])
                    with ib1:
                        st.markdown(
                            f"**`{ib['book_context']}`** (`{lang_label(ib['target_lang'])}`) · "
                            f"{ib['page_count']} page(s) · {ib['chunk_count']} chunk(s)"
                        )
                    with ib2:
                        if st.button("🗑️ Remove", key=f"rag_del_{ib['book_context']}_{ib['target_lang']}"):
                            rag_engine.delete_indexed_book(
                                current_user.tenant_id,
                                ib["book_context"],
                                target_lang=ib["target_lang"],
                            )
                            st.rerun()

        # ---- 5C. Rebuild Book from RAG ----
        st.divider()
        st.markdown("##### 🔨 Rebuild Book from RAG (Consistent Terminology + Optional Local Ollama Polish)")
        if not indexed_books:
            st.info("Ingest at least one book from your Book Library above to rebuild a book from RAG.")
        else:
            rb1, rb2, rb3 = st.columns([2.0, 1.4, 1.4])
            with rb1:
                chosen_rb_book = st.selectbox(
                    "Indexed RAG Book to Rebuild",
                    options=indexed_books,
                    format_func=lambda b: f"{b['book_context']} ({lang_label(b['target_lang'])} · {b['page_count']} pg)",
                    key="rag_rebuild_book_select",
                )
            with rb2:
                rb_format = st.selectbox(
                    "Output Format",
                    options=["pdf", "txt", "md"],
                    format_func=lambda f: {"pdf": "📄 PDF", "txt": "📃 TXT", "md": "🧾 Markdown"}[f],
                    key="rag_rebuild_fmt_select",
                )
            with rb3:
                rb_apply_glossary = st.checkbox("Enforce RAG Glossary", value=True, key="rag_rebuild_gloss_chk")
                rb_ollama_polish = st.checkbox(
                    "Also Polish with Local Ollama",
                    value=False,
                    help="Runs RAG-grounded Local Ollama polish on every rebuilt page (slower on CPU).",
                    key="rag_rebuild_ollama_chk",
                )

            if st.button("🔨 Rebuild Book from RAG Now", type="primary", key="rag_rebuild_run_btn"):
                try:
                    rebuilt_bundle = rag_engine.rebuild_book_pages_from_rag(
                        tenant_id=current_user.tenant_id,
                        book_context=chosen_rb_book["book_context"],
                        target_lang=chosen_rb_book["target_lang"],
                        apply_glossary=rb_apply_glossary,
                    )
                    rebuilt_bundle["user_id"] = current_user.user_id
                    ollama_polished_cnt = 0
                    if rb_ollama_polish:
                        rb_pages = rebuilt_bundle["pages"]
                        rb_prog = st.progress(0.0, text=f"Polishing {len(rb_pages)} rebuilt page(s) with `{chosen_model}`...")
                        for idx_p, pg_r in enumerate(rb_pages, start=1):
                            pn_r = int(pg_r["page_number"])
                            ret_r = rag_engine.retrieve_context(
                                tenant_id=current_user.tenant_id,
                                query_text=pg_r["translated_text"],
                                book_context=chosen_rb_book["book_context"],
                                target_lang=chosen_rb_book["target_lang"],
                                exclude_page=pn_r,
                                top_k=3,
                            )
                            rag_blk_r = format_rag_prompt_block(ret_r)
                            c_r = local_ai_correct_text(
                                pg_r["translated_text"],
                                target_lang=chosen_rb_book["target_lang"],
                                model_name=chosen_model,
                                correction_mode="consistency",
                                rag_context=rag_blk_r,
                            )
                            if not c_r["used_fallback"]:
                                ollama_polished_cnt += 1
                            if c_r["changed"]:
                                apply_page_editor_changes(rebuilt_bundle, pn_r, translated_text=c_r["text"])
                            rb_prog.progress(idx_p / max(1, len(rb_pages)), text=f"Polished Page {pn_r}/{len(rb_pages)}...")

                    saved_rb = save_editor_bundle_to_book_folder(
                        rebuilt_bundle,
                        book_context=rebuilt_bundle["book_context"],
                        export_format=rb_format,
                        ctx=ctx_rag,
                        storage_manager=storage_manager,
                    )
                    st.session_state["rag_last_rebuilt"] = {
                        "bundle": rebuilt_bundle,
                        "saved": saved_rb,
                        "ollama_polished": ollama_polished_cnt,
                    }
                    st.success(
                        f"✅ Rebuilt `{saved_rb['filename']}` ({rebuilt_bundle['page_count']} page(s) · "
                        f"{rebuilt_bundle['glossary_replacements']} glossary fix(es)"
                        + (f" · {ollama_polished_cnt} page(s) polished via Local Ollama" if rb_ollama_polish else "")
                        + f") and saved to `books/{saved_rb['book_context']}/`!"
                    )
                except Exception as exc:
                    st.error(f"Could not rebuild book from RAG: {sanitize_error_message(exc)}")

            last_rb = st.session_state.get("rag_last_rebuilt")
            if last_rb:
                rb_sv = last_rb["saved"]
                dl_c1, dl_c2 = st.columns([1.5, 1.5])
                with dl_c1:
                    st.download_button(
                        label=f"⬇️ Download {rb_sv['filename']}",
                        data=rb_sv["bytes"],
                        file_name=rb_sv["filename"],
                        mime=rb_sv["mime"],
                        type="primary",
                        key=f"dl_rag_rebuilt_{rb_sv['filename']}",
                        width="stretch",
                    )
                with dl_c2:
                    if st.button("📝 Open Rebuilt Book in Page Editing Studio", key="open_rag_rebuilt_studio", width="stretch"):
                        st.session_state["studio_local_bundle"] = last_rb["bundle"]
                        st.session_state["processed_bundle"] = last_rb["bundle"]
                        st.session_state.pop("word_active_page", None)
                        st.success("Loaded rebuilt book into **📝 Page Editing Studio**!")

        # ---- 5D. Preferred Terminology Glossary & Grounded Book Q&A ----
        st.divider()
        rc1, rc2 = st.columns([1.5, 2.1])
        with rc1:
            with st.form("rag_glossary_add_form", clear_on_submit=True):
                st.markdown("**➕ Add Preferred Terminology Rule**")
                g_src = st.text_input("Source Term", placeholder="e.g. Front Office")
                g_tgt = st.text_input("Preferred Translation", placeholder="e.g. फ्रंट ऑफिस")
                if st.form_submit_button("💾 Save Term to RAG"):
                    if g_src.strip() and g_tgt.strip():
                        rag_engine.add_glossary_entries(
                            tenant_id=current_user.tenant_id,
                            book_context=book_ctx_active if corr_source != "sandbox" else "global",
                            entries=[(g_src.strip(), g_tgt.strip())],
                            target_lang=tgt_lang_active,
                        )
                        if corr_source != "sandbox" and active_bundle:
                            # The translation reads its terms from the terminology store.
                            from services.terminology_store import get_terminology_store

                            get_terminology_store(storage_manager.base_dir / "book_terminology.db").upsert_term(
                                tenant_id=current_user.tenant_id,
                                book_context=book_ctx_active,
                                source_lang=str(active_bundle.get("source_lang") or "eng"),
                                target_lang=tgt_lang_active,
                                source_term=g_src,
                                approved_translation=g_tgt,
                                updated_by=str(current_user.user_id),
                            )
                        st.success(f"Saved `{g_src.strip()} → {g_tgt.strip()}` to the glossary.")
                        st.rerun()
            saved_gloss = rag_engine.list_glossary(current_user.tenant_id, limit=15)
            if saved_gloss:
                st.caption("Active RAG Glossary Rules:")
                for sg in saved_gloss[:8]:
                    st.caption(f"• `{sg['source_term']}` → **{sg['target_term']}** *({sg['book_context']})*")

        with rc2:
            rag_q = st.text_input(
                "🔎 Ask or Search Your Indexed Books (with Page Citations)",
                placeholder="e.g. Where is guest service discussed? / Summarize hotel rules",
                key="ai_corr_rag_question",
            )
            if st.button("🔍 Ask Offline RAG", key="ai_corr_rag_ask_btn", disabled=(not (rag_q or "").strip())):
                ret_qa = rag_engine.retrieve_context(
                    tenant_id=current_user.tenant_id,
                    query_text=rag_q,
                    book_context=None,
                    target_lang=None,
                    top_k=4,
                )
                qa_block = format_rag_prompt_block(ret_qa)
                st.session_state["ai_corr_last_rag_trace"] = {
                    "action": "Book Q&A Search",
                    "query_preview": rag_q[:160],
                    "trace": ret_qa.get("trace") or {},
                    "chunks": ret_qa.get("chunks") or [],
                    "glossary": ret_qa.get("glossary") or [],
                    "prompt_block": qa_block,
                }
                with st.spinner(f"Answering from indexed books via `{chosen_model}`..."):
                    qa_res = local_ai_answer_with_rag(
                        rag_q,
                        retrieved_chunks=ret_qa["chunks"],
                        glossary_entries=ret_qa["glossary"],
                        target_lang=tgt_lang_active,
                        model_name=chosen_model,
                    )
                st.session_state["ai_corr_rag_qa_res"] = qa_res
                st.rerun()

            qa_out = st.session_state.get("ai_corr_rag_qa_res")
            if qa_out:
                cites = ", ".join(f"Page {p}" for p in qa_out.get("citations") or []) or "No page citations"
                st.markdown(qa_out["answer"])
                st.caption(
                    f"Engine: `{qa_out['engine']}` · Latency: `{qa_out['elapsed_seconds']}s` · Citations: **{cites}**"
                )


def _render_auth_gate(auth_db: AuthDatabase, settings: WebServerSettings) -> None:
    """
    Phase 11 Hardened Landing Page:
    - Handles Google OAuth 2.0 / OIDC callback (?code=...&state=...) and clears query params.
    - Default view is strictly Sign In (Email/Username + Password, plus Continue with Google when configured).
    - No instant unverified signup tab: registration creates an inactive, unverified account,
      emails a 6-digit OTP code, and directs the user to the Verify Email Code view.
    """
    # Handle Google OAuth callback query parameters first and clear them immediately
    qp_code = st.query_params.get("code")
    qp_state = st.query_params.get("state")
    if qp_code and qp_state:
        code_str = qp_code[0] if isinstance(qp_code, list) else str(qp_code)
        state_str = qp_state[0] if isinstance(qp_state, list) else str(qp_state)
        st.query_params.clear()
        try:
            _g_user, g_token = handle_oauth_callback(auth_db, code=code_str, state=state_str)
            st.session_state["auth_session_token"] = g_token
            st.session_state["last_export_result"] = None
            st.rerun()
        except AuthError as err:
            st.error(f"Google Sign-In failed: {sanitize_error_message(err)}")

    # ---- Phase 15: One-Time Initial Administrator Setup (only when 0 users exist) ----
    if not auth_db.has_any_users():
        _setup_icon = PROJECT_ROOT / "assets" / "klingua_app_icon.png"
        _setup_primary = PROJECT_ROOT / "assets" / "klingua_primary_logo.png"
        if _setup_icon.is_file():
            _sc1, _sc2 = st.columns([0.11, 0.89], vertical_alignment="center")
            with _sc1:
                st.image(str(_setup_icon), width=76)
            with _sc2:
                st.title("KLINGUA AI — Initial Administrator Setup")
                st.caption("AI Multilingual Translation & Intelligence · Official Asset Package v1.0")
        elif _setup_primary.is_file():
            st.image(str(_setup_primary), width=260)
            st.subheader("Initial Administrator Setup")
        else:
            st.title("🚀 KLINGUA AI — Initial Administrator Setup")
        st.info(
            "Welcome! No accounts exist yet on this server. Create the first **System Administrator** "
            "account below (no SMTP configuration required). Once created, this setup screen disappears permanently."
        )
        with st.container(border=True):
            with st.form("initial_admin_setup_form"):
                setup_user = st.text_input("Admin Username", placeholder="e.g. admin")
                setup_email = st.text_input("Admin Email", placeholder="e.g. admin@yourdomain.com")
                setup_name = st.text_input("Full Name", value="System Administrator")
                setup_pw = st.text_input("Password (min 8 chars, upper/lower/digit)", type="password")
                setup_pw2 = st.text_input("Confirm Password", type="password")
                setup_submit = st.form_submit_button("Create Administrator & Sign In", type="primary")
            if setup_submit:
                if setup_pw != setup_pw2:
                    st.error("Passwords do not match.")
                else:
                    try:
                        admin_user = auth_db.register_user(
                            username=setup_user,
                            email=setup_email,
                            password=setup_pw,
                            full_name=setup_name,
                        )
                        token = auth_db.create_session(admin_user)
                        st.session_state["auth_session_token"] = token
                        st.session_state["last_export_result"] = None
                        st.rerun()
                    except AuthError as err:
                        st.error(sanitize_error_message(err))
        return

    _auth_dark_logo = PROJECT_ROOT / "assets" / "klingua_dark_logo.png"
    _auth_primary_logo = PROJECT_ROOT / "assets" / "klingua_primary_logo.png"
    if _auth_dark_logo.is_file():
        _ac1, _ac2 = st.columns([0.28, 0.72], vertical_alignment="center")
        with _ac1:
            st.image(str(_auth_dark_logo), width=220)
        with _ac2:
            st.title("Sign In")
            st.caption("AI Multilingual Translation & Intelligence · Sign in to access your isolated workspace, translation pipeline, and document history.")
    elif _auth_primary_logo.is_file():
        st.image(str(_auth_primary_logo), width=280)
        st.caption("Sign in to access your isolated workspace, translation pipeline, and document history.")
    else:
        st.title("🔐 KLINGUA AI — Sign In")
        st.caption("Sign in to access your isolated workspace, translation pipeline, and document history.")

    if "auth_gate_view" not in st.session_state:
        st.session_state["auth_gate_view"] = "signin"
    view = st.session_state["auth_gate_view"]

    if st.session_state.get("auth_gate_notice"):
        st.success(st.session_state.pop("auth_gate_notice"))

    # ---- View 1: Sign In (Default Landing Screen) ----
    if view == "signin":
        with st.container(border=True):
            with st.form("login_form"):
                identifier = st.text_input("Username or Email")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Sign In", type="primary")
            if submitted:
                try:
                    user = auth_db.authenticate(identifier=identifier, password=password)
                    token = auth_db.create_session(user)
                    st.session_state["auth_session_token"] = token
                    st.session_state["last_export_result"] = None
                    st.rerun()
                except EmailNotVerifiedError as err:
                    st.warning(str(err))
                    if "@" in (identifier or ""):
                        st.session_state["pending_verify_email"] = identifier.strip().lower()
                    st.session_state["auth_gate_view"] = "verify"
                    st.rerun()
                except AuthError as err:
                    st.error(sanitize_error_message(err))

            if is_google_oauth_configured():
                st.divider()
                if st.button("🔵 Continue with Google", key="google_oauth_start_btn"):
                    try:
                        auth_url = build_authorization_url(auth_db)
                        st.link_button("➡️ Open Google Sign-In", auth_url, type="primary")
                    except AuthError as err:
                        st.error(sanitize_error_message(err))

        nav_c1, nav_c2 = st.columns(2)
        with nav_c1:
            if st.button("📧 Have a verification code? Verify Email", key="goto_verify_btn"):
                st.session_state["auth_gate_view"] = "verify"
                st.rerun()
        with nav_c2:
            if settings.allow_registration:
                if st.button("📝 Register New Account", key="goto_register_btn"):
                    st.session_state["auth_gate_view"] = "register"
                    st.rerun()

    # ---- View 2: Verify Email Code (OTP) ----
    elif view == "verify":
        with st.container(border=True):
            st.subheader("📧 Verify Your Email Address")
            st.caption("Enter the 6-digit verification code sent to your email to activate your account.")
            default_email = st.session_state.get("pending_verify_email", "")
            with st.form("verify_code_form"):
                v_email = st.text_input("Email Address", value=default_email)
                v_code = st.text_input("6-Digit Verification Code", max_chars=6, placeholder="123456")
                v_submitted = st.form_submit_button("✅ Verify & Activate Account", type="primary")
            if v_submitted:
                try:
                    auth_db.verify_email_code(email=v_email, code=v_code)
                    st.session_state["auth_gate_notice"] = (
                        "Email verified and account activated! You can now sign in with your password."
                    )
                    st.session_state["auth_gate_view"] = "signin"
                    st.rerun()
                except AuthError as err:
                    st.error(sanitize_error_message(err))

            rc1, rc2 = st.columns(2)
            with rc1:
                if st.button("🔄 Resend Verification Code (60s cooldown)", key="resend_otp_btn"):
                    try:
                        sender = build_email_sender()
                        auth_db.resend_verification_code(
                            email=st.session_state.get("pending_verify_email") or default_email,
                            email_sender=sender,
                        )
                        st.success("A new 6-digit verification code has been emailed.")
                    except (AuthError, EmailConfigError) as err:
                        st.error(sanitize_error_message(err))
            with rc2:
                if st.button("◀ Back to Sign In", key="verify_back_signin"):
                    st.session_state["auth_gate_view"] = "signin"
                    st.rerun()

    # ---- View 3: Register New Account (Pending Email Verification) ----
    elif view == "register" and settings.allow_registration:
        with st.container(border=True):
            st.subheader("📝 Register New Account")
            st.caption(
                "New accounts require 6-digit email verification before you can sign in. "
                "Your account will remain inactive until verified."
            )
            with st.form("register_form"):
                full_name = st.text_input("Full Name")
                username = st.text_input("Username (3–40 chars)")
                email = st.text_input("Email")
                reg_password = st.text_input("Password (minimum 8 characters)", type="password")
                reg_confirm = st.text_input("Confirm Password", type="password")
                reg_submitted = st.form_submit_button("Create Account & Send Verification Code", type="primary")
            if reg_submitted:
                if reg_password != reg_confirm:
                    st.error("Passwords do not match.")
                else:
                    try:
                        sender = build_email_sender()
                        auth_db.register_pending_user(
                            full_name=full_name,
                            username=username,
                            email=email,
                            password=reg_password,
                            email_sender=sender,
                        )
                        st.session_state["pending_verify_email"] = (email or "").strip().lower()
                        st.session_state["auth_gate_notice"] = (
                            "Account created. Check your email for your 6-digit verification code to activate your account."
                        )
                        st.session_state["auth_gate_view"] = "verify"
                        st.rerun()
                    except (AuthError, EmailConfigError) as err:
                        st.error(sanitize_error_message(err))

            if st.button("◀ Back to Sign In", key="reg_back_signin"):
                st.session_state["auth_gate_view"] = "signin"
                st.rerun()
    else:
        st.session_state["auth_gate_view"] = "signin"
        st.rerun()


def _render_step_banner(active_step: int) -> None:
    """Renders a clean 4-step guided workflow indicator."""
    steps = [
        (1, "1. Upload & Auto-Detect"),
        (2, "2. Multi-Lang Pipeline"),
        (3, "3. Proofreading Studio"),
        (4, "4. Save & Publish"),
    ]
    cols = st.columns(4)
    for col, (num, label) in zip(cols, steps):
        with col:
            if num < active_step:
                st.success(f"✓ {label}")
            elif num == active_step:
                st.info(f"▶ **{label}**")
            else:
                st.caption(f"○ {label}")


def _mime_for_path(fpath: Path) -> str:
    ext = fpath.suffix.lower()
    if ext == ".pdf":
        return "application/pdf"
    if ext in (".jpg", ".jpeg"):
        return "image/jpeg"
    if ext == ".png":
        return "image/png"
    if ext == ".docx":
        return "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    if ext == ".pptx":
        return "application/vnd.openxmlformats-officedocument.presentationml.presentation"
    if ext == ".xlsx":
        return "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    if ext == ".html":
        return "text/html; charset=utf-8"
    if ext == ".epub":
        return "application/epub+zip"
    if ext == ".md":
        return "text/markdown; charset=utf-8"
    if ext == ".zip":
        return "application/zip"
    return "text/plain; charset=utf-8"


def _render_threads_and_cloud_advisor_tab(
    *,
    current_user: AuthenticatedUser,
    thread_registry: ThreadMonitorRegistry,
    settings: WebServerSettings,
    auth_db: Optional[AuthDatabase] = None,
    source_lang: str = "eng",
    target_lang: str = "hin",
) -> None:
    """
    Admin-Only System Operations Tab (Phase 7 + Phase 10):
      1. Live Worker Threads & Strict Error Monitor with per-thread ⏹ Stop Thread buttons
      2. OS CPU / Memory / Disk Monitor & Dependency Preflight / Installer
      3. Load-Based Cloud Infrastructure Sizing Advisor (DigitalOcean Tiers 1 / 2 / 3)
    """
    try:
        require_admin(current_user)
    except AuthError as err:
        st.error(sanitize_error_message(err))
        return

    # ---- Panel 1: Live Thread & Strict Error Monitor (with per-thread Stop) ----
    with st.container(border=True):
        hdr1, hdr2 = st.columns([4, 1])
        with hdr1:
            st.subheader("🧵 Live Worker Threads & Strict Error Monitor")
            st.caption(
                "Tracks active and recent background threads, IndicTrans2 ML lock contention, and sanitized errors. "
                "API keys, passwords, and raw document text are never logged or shown."
            )
        with hdr2:
            if st.button("🔄 Refresh", key="refresh_threads_monitor"):
                st.rerun()

        include_all = st.toggle("Admin: Show threads across all tenants", value=True, key="thr_admin_all")
        summary = thread_registry.get_summary(tenant_id=current_user.tenant_id, include_all=include_all)
        os_m = get_os_performance_metrics(storage_path=settings.storage_root)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Active Threads", str(summary["active"]))
        c2.metric("Waiting on ML Lock", str(summary["waiting_ml_lock"]))
        c3.metric("Completed", str(summary["completed"]))
        c4.metric("Failed (Errors)", str(summary["failed"]))

        from services.elastic_resource_scheduler import probe_live_infra_metrics as _probe_gpu_thr
        _thr_live_m = _probe_gpu_thr()
        if _thr_live_m.get("cuda_available") or float(_thr_live_m.get("vram_total_gb") or 0.0) > 0.0:
            oc1, oc2, oc3, oc4, oc5 = st.columns(5)
            oc1.metric("OS CPU", f"{os_m['cpu_percent']}%", f"{os_m['cpu_count']} cores")
            oc2.metric("System RAM", f"{os_m['ram_percent']}%", f"{os_m['ram_used_gb']} / {os_m['ram_total_gb']} GB")
            oc3.metric(
                "GPU Load",
                f"{_thr_live_m.get('gpu_util_pct', 0.0):.0f}%",
                f"{_thr_live_m.get('vram_used_gb', 0.0):.1f}/{_thr_live_m.get('vram_total_gb', 0.0):.0f} GB · {_thr_live_m.get('gpu_power_w', 0.0):.0f}W",
            )
            oc4.metric("App RSS", f"{os_m['process_rss_mb']} MB")
            oc5.metric("Disk Free", f"{os_m['disk_free_gb']} GB")
        else:
            oc1, oc2, oc3, oc4 = st.columns(4)
            oc1.metric("OS CPU", f"{os_m['cpu_percent']}%", f"{os_m['cpu_count']} cores")
            oc2.metric("System RAM", f"{os_m['ram_percent']}%", f"{os_m['ram_used_gb']} / {os_m['ram_total_gb']} GB")
            oc3.metric("App RSS", f"{os_m['process_rss_mb']} MB")
            oc4.metric("Disk Free", f"{os_m['disk_free_gb']} GB")

        rows = thread_registry.list_threads(
            tenant_id=current_user.tenant_id,
            include_all=include_all,
            limit=50,
        )
        if not rows:
            st.info("No background worker threads recorded yet. Run a conversion job to see live tracking here.")
        else:
            status_icons = {
                "queued": "⏳ Queued",
                "waiting_ml_lock": "🟡 Waiting ML Lock",
                "running": "🟢 Running",
                "cancelling": "🟠 Stopping...",
                "cancelled": "⏹ Cancelled",
                "completed": "✅ Completed",
                "failed": "🔴 Failed",
            }
            for row in rows:
                with st.container(border=True):
                    tc1, tc2, tc3, tc4 = st.columns([2.2, 2.0, 0.9, 1.1])
                    with tc1:
                        st.markdown(
                            f"**{status_icons.get(row['status'], row['status'])}** · "
                            f"`{row['task_type']}` · Job `{row['job_id']}`"
                        )
                        from services.book_library_spotlight import format_iso_timestamp_ist as _fmt_ist_thr
                        st.caption(
                            f"Thread: `{row['thread_name']}` (id `{row['thread_id']}`) · "
                            f"Tenant: `{row['tenant_id']}` · Started `{_fmt_ist_thr(row['started_at'])}`"
                        )
                    with tc2:
                        st.write(f"**Stage:** {row['stage']}")
                    with tc3:
                        st.metric("Elapsed", f"{row['elapsed_seconds']}s")
                    with tc4:
                        if row["status"] in ("queued", "waiting_ml_lock", "running"):
                            if st.button(
                                "⏹ Stop Thread",
                                key=f"stop_thr_{row['record_id']}",
                                disabled=bool(row.get("cancel_requested")),
                            ):
                                try:
                                    stop_thread(
                                        row["record_id"],
                                        actor=current_user,
                                        registry=thread_registry,
                                        auth_db=auth_db,
                                    )
                                    st.warning(f"Stop requested for thread `{row['record_id']}`.")
                                    st.rerun()
                                except Exception as exc:
                                    st.error(sanitize_error_message(exc))
                        else:
                            st.caption(status_icons.get(row["status"], row["status"]))
                    if row["status"] == "failed" and row.get("error_message"):
                        st.error(f"**Error Details ({row.get('error_type') or 'Exception'}):** {row['error_message']}")

    st.divider()

    # ---- Panel 1.5: Admin Dependency Check & Installer ----
    with st.container(border=True):
        st.subheader("🔧 Runtime Dependencies Preflight (Admin Only)")
        if st.button("🔧 Check & Install Missing Python Dependencies", key="admin_dep_check_btn"):
            with st.spinner("Checking runtime dependencies..."):
                dep_status = check_runtime_dependencies(source_lang=source_lang, target_lang=target_lang)
                if dep_status["missing_python_packages"]:
                    inst_res = install_missing_python_dependencies(dep_status["missing_python_packages"])
                    if inst_res["success"]:
                        st.success(f"Installed: {', '.join(inst_res['installed'])}")
                    else:
                        st.error(inst_res["error"])
                    dep_status = check_runtime_dependencies(source_lang=source_lang, target_lang=target_lang)
                st.session_state["last_dep_check"] = dep_status
        dep_report = st.session_state.get("last_dep_check")
        if dep_report:
            if dep_report["ready"]:
                st.success("All core runtime dependencies are ready.")
            else:
                st.warning("Some dependencies need attention:")
            for chk in dep_report["checks"]:
                icon = "✅" if chk["ok"] else "⚠️"
                st.caption(f"{icon} **{chk['name']}**: {chk['detail']}")

    st.divider()

    # ---- Panel 2: Load-Based Cloud Infrastructure Sizing Advisor ----
    with st.container(border=True):
        st.subheader("☁️ Cloud Infrastructure Sizing Advisor (DigitalOcean)")
        st.caption(
            "Adjust your expected user load and document profile below to get deterministic Droplet, RAM, "
            "OCR/ML worker concurrency, storage, and architecture tier recommendations."
        )

        f1, f2, f3 = st.columns(3)
        with f1:
            concurrent_users = st.slider("Concurrent Users", min_value=1, max_value=200, value=5, key="adv_users")
            avg_pages = st.slider("Avg Pages / Document", min_value=1, max_value=500, value=25, key="adv_pages")
        with f2:
            docs_per_day = st.number_input("Documents / Day", min_value=1, max_value=10000, value=20, step=5, key="adv_docs")
            scanned_ocr_pct = st.slider("Scanned OCR %", min_value=0, max_value=100, value=30, key="adv_ocr")
        with f3:
            langs_per_job = st.slider("Target Languages / Job", min_value=1, max_value=10, value=2, key="adv_langs")
            use_docling = st.toggle("Docling Parser Enabled", value=False, key="adv_docling")
            use_online_ai = st.toggle("Online AI Polish Enabled", value=False, key="adv_online_ai")

        rec = recommend_cloud_infra(
            concurrent_users=concurrent_users,
            avg_pages_per_doc=avg_pages,
            docs_per_day=int(docs_per_day),
            scanned_ocr_percent=scanned_ocr_pct,
            target_languages_per_job=langs_per_job,
            use_docling_parser=use_docling,
            use_online_ai_polish=use_online_ai,
        )

        st.markdown(f"#### 🏆 Recommended Tier: **{rec['tier_name']}**")
        st.info(f"**DigitalOcean Spec:** {rec['droplet_spec']}\n\n**Architecture:** {rec['architecture']}")

        rm1, rm2, rm3, rm4, rm5 = st.columns(5)
        rm1.metric("Peak RAM", f"{rec['peak_ram_gb']} GB")
        rm2.metric("Est. Monthly Cost", rec["estimated_monthly_usd_range"])
        rm3.metric("OCR / ML Workers", f"{rec['recommended_ocr_workers']} / {rec['recommended_ml_workers']}")
        rm4.metric("30-Day Storage", f"{rec['recommended_storage_gb']} GB")
        rm5.metric("Est. Doc Turnaround", format_duration(rec["estimated_doc_turnaround_seconds"]))

        st.caption(
            f"Daily volume: **{rec['daily_pages']:,} pages/day** "
            f"({rec['daily_ocr_pages']:,} OCR pages · {rec['daily_translation_pages']:,} translated page-runs/day) · "
            f"Recommended vCPUs: **{rec['recommended_vcpus']}**"
        )

        if rec["bottleneck_warnings"]:
            st.markdown("##### ⚠️ Bottleneck Warnings")
            for w in rec["bottleneck_warnings"]:
                st.warning(w)

        if rec["optimization_tips"]:
            st.markdown("##### 💡 Optimization Tips")
            for tip in rec["optimization_tips"]:
                st.caption(f"• {tip}")


def _render_admin_governance_tab(
    *,
    current_user: AuthenticatedUser,
    auth_db: AuthDatabase,
) -> None:
    """
    Phase 10 Admin-Only Governance Console:
      1. Runtime System Settings (persisted to SQLite `system_settings`)
      2. User Management (Role assignment, Activate/Deactivate, Unlock)
      3. Metadata-Only Audit Log Viewer
    """
    try:
        require_admin(current_user)
    except AuthError as err:
        st.error(sanitize_error_message(err))
        return

    st.subheader("🛡️ Admin Governance & System Controls")
    st.caption("All administrative actions are RBAC-enforced in SQLite and recorded in the metadata-only audit log.")

    # ---- 1-Click Client Demo Pre-Flight Check ----
    with st.container(border=True):
        pf_h1, pf_h2 = st.columns([2.6, 1.4])
        with pf_h1:
            st.markdown("#### 🎯 Client Demo Pre-Flight Check")
            st.caption("Run 5 seconds before any client demo to verify RAM, AI Engine (DO/Ollama), Indic HarfBuzz Fonts, Zero Stuck Jobs & Human-Translation Gate.")
        with pf_h2:
            if st.button("🎯 Run Demo Pre-Flight Now", type="primary", width="stretch", key="admin_demo_preflight_btn"):
                from services.demo_preflight import run_client_demo_preflight as _run_pf
                _pf_bg = get_default_background_job_runner()
                _pf_store = getattr(_pf_bg, "_durable_store", None)
                st.session_state["_admin_demo_preflight_res"] = _run_pf(
                    durable_store=_pf_store,
                    bg_runner=_pf_bg,
                    user_id=current_user.user_id,
                    tenant_id=current_user.tenant_id,
                    probe_network=True,
                )
                st.rerun()
        _pf_res = st.session_state.get("_admin_demo_preflight_res")
        if isinstance(_pf_res, dict):
            _ov = str(_pf_res.get("overall") or "READY")
            if _ov == "READY":
                st.success(f"🟢 **100% READY FOR CLIENT DEMO** ({_pf_res.get('green_count', 0)}/{len(_pf_res.get('checks') or [])} checks green in {_pf_res.get('elapsed_ms', 0)} ms)")
            elif _ov == "READY_WITH_WARNINGS":
                st.warning(f"🟡 **DEMO READY WITH NOTES** ({_pf_res.get('green_count', 0)} green · {_pf_res.get('amber_count', 0)} amber in {_pf_res.get('elapsed_ms', 0)} ms)")
            else:
                st.error(f"🔴 **ACTION REQUIRED BEFORE DEMO** ({_pf_res.get('red_count', 0)} blocker(s) found)")
            for _chk in (_pf_res.get("checks") or []):
                _ico = "🟢" if _chk["status"] == "green" else ("🟡" if _chk["status"] == "amber" else "🔴")
                st.markdown(f"{_ico} **{_chk['label']}** — {_chk['detail']}")

    # ---- Layer 2: Live Self-Diagnostic & Runtime Incident Center ----
    from services.runtime_incident_store import get_runtime_incident_store as _get_inc_store
    _inc_store = _get_inc_store()
    _inc_sum = _inc_store.get_summary()
    _inc_badge = f"🔴 {_inc_sum['open_incidents']} Open Incident(s)" if _inc_sum["open_incidents"] > 0 else "🟢 0 Open Incidents"
    with st.expander(f"🩺 Live Self-Diagnostic & Runtime Incident Center ({_inc_badge})", expanded=(_inc_sum["open_incidents"] > 0)):
        dc1, dc2, dc3, dc4 = st.columns([1.2, 1.2, 1.4, 1.4])
        dc1.metric("Open Incidents", str(_inc_sum["open_incidents"]), f"{_inc_sum['open_occurrences']} total hit(s)")
        dc2.metric("Resolved", str(_inc_sum["resolved_incidents"]))
        with dc3:
            if st.button("🔬 Run Full Code Self-Audit", type="primary", width="stretch", key="admin_run_self_audit_btn"):
                from services.code_self_audit import run_code_self_audit as _run_csa
                st.session_state["_admin_last_self_audit"] = _run_csa(PROJECT_ROOT)
                st.rerun()
        with dc4:
            if st.button("🧹 Clear All Incidents", width="stretch", key="admin_clear_incidents_btn", disabled=(_inc_sum["open_incidents"] + _inc_sum["minor_notes"] + _inc_sum["resolved_incidents"] == 0)):
                _inc_store.clear_incidents(resolved_only=False)
                st.success("Cleared runtime incident history.")
                st.rerun()

        _last_sa = st.session_state.get("_admin_last_self_audit")
        if isinstance(_last_sa, dict):
            if _last_sa.get("ok"):
                st.success(
                    f"✅ **Code Self-Audit PASSED** — Scanned `{_last_sa['files_scanned']}` files · "
                    f"0 syntax errors · 0 duplicate widget keys · 0 broken service calls · "
                    f"Silent `except:pass` debt: `{_last_sa['silent_except_total']}/{_last_sa['silent_except_budget_max']}`."
                )
            else:
                st.error(
                    f"❌ **Code Self-Audit Found {_last_sa.get('hard_violations_count', 0)} Violation(s)** — "
                    f"Broken calls: `{len(_last_sa.get('broken_service_calls') or [])}` · "
                    f"Duplicate keys: `{len(_last_sa.get('duplicate_widget_keys') or [])}`."
                )

        _open_incs = _inc_store.list_incidents(include_resolved=False, limit=30)
        if not _open_incs:
            st.info("🟢 No open runtime incidents recorded. Critical caught errors will automatically appear here with suggested auto-fixes.")
        else:
            for _inc in _open_incs:
                ic1, ic2 = st.columns([3.8, 0.9])
                with ic1:
                    st.warning(
                        f"**[{_inc['severity'].upper()}] `{_inc['module']}.{_inc['function_name']}`** "
                        f"(`{_inc['error_type']}` · `{_inc['occurrence_count']}x` · last `{str(_inc['last_seen'])[:19]}`)\n\n"
                        f"{_inc['sanitized_message']}\n\n"
                        f"💡 **Suggested Fix:** {_inc['suggested_fix']}"
                    )
                with ic2:
                    if st.button("✅ Resolve", key=f"admin_res_inc_{_inc['id']}", width="stretch"):
                        _inc_store.resolve_incident(_inc["id"])
                        st.rerun()

        if _inc_sum["minor_notes"]:
            st.caption(
                f"🗒️ **{_inc_sum['minor_notes']} minor note(s), not counted as incidents** "
                "(a step failed and the app used its fallback):"
            )
            st.dataframe(
                [
                    {
                        "Where": f"{_note['module']}.{_note['function_name']}",
                        "What": f"{_note['error_type']}: {_note['sanitized_message']}",
                        "Times": _note["occurrence_count"],
                        "Last": str(_note["last_seen"])[:19],
                    }
                    for _note in _inc_store.list_minor_notes(limit=30)
                ],
                hide_index=True,
                width="stretch",
            )

    # ---- Cloud & AI Access Keys Vault (Zero-SSH Runtime Config) ----
    with st.expander("🔑 Cloud & AI Access Keys Vault (DigitalOcean Inference, Spaces, Local Ollama & Failover)", expanded=True):
        from services.admin_vault_ui import render_admin_access_keys_vault
        render_admin_access_keys_vault(current_user)

    # ---- AI Cost Analytics (Daily & Monthly) & RBAC Per-User Monthly Budgets ----
    with st.expander("💰 AI Cost Analytics (Today & Month) & RBAC Per-User Monthly Budgets", expanded=True):
        from services.admin_ai_budget_ui import render_admin_ai_cost_and_rbac_panel
        render_admin_ai_cost_and_rbac_panel(current_user=current_user, auth_db=auth_db)

    # ---- Elastic Infrastructure Utilization & Multi-User Auto-Queue Scheduler ----
    with st.expander("⚡ Elastic Infrastructure Utilization & Multi-User Auto-Queue", expanded=True):
        from services.elastic_resource_scheduler import (
            get_elastic_policy as _get_el_pol,
            set_elastic_policy as _set_el_pol,
        )
        _q_sum = _get_cached_background_job_runner().get_queue_summary()
        _el_alloc = _q_sum["allocation"]
        _el_m = _el_alloc["metrics"]
        _el_pol = _get_el_pol()

        if _el_m.get("cuda_available") or float(_el_m.get("vram_total_gb") or 0.0) > 0.0:
            em1, em2, em_gpu, em3, em4, em5 = st.columns(6)
            em1.metric("CPU Usage", f"{_el_m['cpu_usage_pct']}%", f"{_el_m['cpu_cores']} vCPU")
            em2.metric("RAM Usage", f"{_el_m['ram_usage_pct']}%", f"{_el_m['available_ram_gb']:.1f} / {_el_m['total_ram_gb']:.1f} GB free")
            em_gpu.metric(
                "GPU Usage",
                f"{_el_m.get('gpu_util_pct', 0.0):.0f}%",
                f"{_el_m.get('vram_used_gb', 0.0):.1f}/{_el_m.get('vram_total_gb', 0.0):.0f} GB · {_el_m.get('gpu_power_w', 0.0):.0f}W",
            )
            em3.metric("Elastic Mode", _el_alloc["mode_badge"].split(" ", 1)[-1], f"Threads: {_el_alloc['torch_threads']} · Batch: {_el_alloc['indictrans_batch_size']}")
            em4.metric("Running Jobs", f"{_q_sum['active_count']} / {_el_alloc['max_concurrent_jobs']}", f"Workers: {_el_alloc['parallel_workers']}")
            em5.metric("FIFO Queue", str(_q_sum["queued_count"]), "Auto-Starts When Free")
        else:
            em1, em2, em3, em4, em5 = st.columns(5)
            em1.metric("CPU Usage", f"{_el_m['cpu_usage_pct']}%", f"{_el_m['cpu_cores']} vCPU")
            em2.metric("RAM Usage", f"{_el_m['ram_usage_pct']}%", f"{_el_m['available_ram_gb']:.1f} / {_el_m['total_ram_gb']:.1f} GB free")
            em3.metric("Elastic Mode", _el_alloc["mode_badge"].split(" ", 1)[-1], f"Threads: {_el_alloc['torch_threads']} · Batch: {_el_alloc['indictrans_batch_size']}")
            em4.metric("Running Jobs", f"{_q_sum['active_count']} / {_el_alloc['max_concurrent_jobs']}", f"Workers: {_el_alloc['parallel_workers']}")
            em5.metric("FIFO Queue", str(_q_sum["queued_count"]), "Auto-Starts When Free")

        ec1, ec2, ec3, ec4 = st.columns([1.2, 1.3, 1.3, 1.2])
        with ec1:
            _el_on = st.checkbox("Elastic Turbo ON", value=bool(_el_pol["elastic_enabled"]), key="admin_el_on")
        with ec2:
            _el_wm = st.slider("RAM Safety Watermark %", 55, 90, int(_el_pol["ram_watermark_pct"]), key="admin_el_wm")
        with ec3:
            _el_slots = st.number_input("Max Concurrent (0=Auto)", 0, 8, int(_el_pol["max_concurrent_override"]), key="admin_el_slots")
        with ec4:
            st.markdown("<div style='height:24px;'></div>", unsafe_allow_html=True)
            if st.button("💾 Apply Elastic Policy", type="primary", width="stretch", key="admin_el_save"):
                _set_el_pol(
                    current_user,
                    elastic_enabled=_el_on,
                    ram_watermark_pct=float(_el_wm),
                    max_concurrent_override=int(_el_slots),
                )
                st.success("Elastic scheduler policy updated immediately.")
                st.rerun()

    # ---- 0. Optional Feature Module Controls (Master ON/OFF Switch — Zero Data Loss) ----
    with st.container(border=True):
        st.markdown("##### ⚖️ Optional Module Controls — NyayaFlow AI [ON / OFF]")
        nf_cfg = auth_db.get_module_config(NYAYAFLOW_MODULE_KEY, default_enabled=True)
        from services.fleet_code_deployer import resolve_local_git_sha as _resolve_nf_sha
        from services.nyayaflow_fleet_controller import (
            NyayaFlowFleetStateStore as _NfFleetStore,
            handle_admin_nyayaflow_module_toggle as _handle_nf_toggle,
            is_remote_nyayaflow_bridge_active as _is_nf_remote,
            sync_code_to_nyayaflow_node3 as _sync_nf_node3,
        )
        from services.nyayaflow_toggle_ui import forget_pending_switch_off, render_switch_off
        _nf_storage_root = (load_server_settings().storage_root or (PROJECT_ROOT / "storage"))
        _nf_node3_st = _NfFleetStore(db_path=_nf_storage_root / "nyayaflow_fleet_state.db").get_state()

        mc1, mc2 = st.columns([2.2, 1.4])
        with mc1:
            nf_on_now = bool(nf_cfg["is_enabled"])
            st.write(
                f"Global Status: **{'🟢 ENABLED (ON)' if nf_on_now else '🔴 DISABLED (OFF)'}** · "
                f"Last updated by `{nf_cfg.get('updated_by') or 'default'}`"
                + (f" at `{str(nf_cfg.get('updated_at'))[:19]}`" if nf_cfg.get("updated_at") else "")
            )
            if _is_nf_remote() or _nf_node3_st.get("droplet_id"):
                _n3_id = _nf_node3_st.get("droplet_id") or "pending"
                _n3_pwr = _nf_node3_st.get("power_status") or "not_created"
                _n3_priv = _nf_node3_st.get("private_ip") or "—"
                _n1_sha = _resolve_nf_sha(PROJECT_ROOT)
                _n3_sha = str(_nf_node3_st.get("deployed_sha") or "—").strip()
                _n3_parity = ""
                if _n3_pwr == "active":
                    _n3_parity = f" · Release `{_n3_sha}` " + ("✅ in sync" if _n3_sha == _n1_sha else f"⚠️ Node 1 is `{_n1_sha}`")
                st.caption(
                    f"🖥️ **Dedicated NyayaFlow Node 3 (`ubuntu-s-2vcpu-2gb-amd-blr1` · Tag `NAYAY`):** "
                    f"Droplet `{_n3_id}` · Power `{_n3_pwr}` · VPC `{_n3_priv}` · HTTPS Proxy `/nyayaflow/`{_n3_parity}"
                )
            st.caption(
                "Switching NyayaFlow AI OFF powers down Node 3, snapshots it, then deletes it to stop billing (it is "
                "kept if the snapshot fails) — switching ON rebuilds it from that snapshot, which takes several minutes."
            )
        with mc2:
            def _resolve_do_pat_and_inf_for_nf() -> Tuple[str, Dict[str, str]]:
                try:
                    from services.runtime_secrets import get_runtime_secrets_service as _get_rts_nf
                    _v_nf = _get_rts_nf().vault
                    _pat_v = str(((_v_nf.get_internal_record("do_personal_access_token") or {}).get("value")) or "").strip()
                    _inf_s = {
                        _k: str(((_v_nf.get_internal_record(_k) or {}).get("value")) or "").strip()
                        for _k in ("do_model_access_key", "do_base_url", "do_legal_model", "do_polish_model")
                    }
                    return _pat_v, _inf_s
                except Exception as _sec_nf_exc:
                    from services.runtime_incident_store import record_runtime_incident as _rec_nf_sec
                    _rec_nf_sec("web_app", "resolve_do_pat_for_nyayaflow_toggle", _sec_nf_exc, severity="debug")
                    return "", {}

            if nf_on_now:
                def _switch_nf_off() -> None:
                    set_module_enabled(auth_db, current_user, NYAYAFLOW_MODULE_KEY, False)
                    _pat_nf, _inf_nf = _resolve_do_pat_and_inf_for_nf()
                    if _pat_nf:
                        try:
                            _handle_nf_toggle(
                                current_user=current_user,
                                enabled=False,
                                repo_root=PROJECT_ROOT,
                                storage_root=_nf_storage_root,
                                do_api_token=_pat_nf,
                                node1_droplet_id=os.environ.get("LOCALAI_NODE1_DROPLET_ID", ""),
                                inference_secrets=_inf_nf,
                            )
                        except Exception as _nf_off_exc:
                            from services.runtime_incident_store import record_runtime_incident as _rec_nf_off
                            _rec_nf_off("web_app", "admin_nf_toggle_off", _nf_off_exc, severity="warning")
                    st.warning("NyayaFlow AI switched OFF. Node 3 will be snapshotted and then deleted.")
                    st.rerun()

                render_switch_off(_switch_nf_off)
                if str(_nf_node3_st.get("power_status") or "").strip().lower() == "active":
                    if st.button("🔄 Sync Latest Code to Node 3", width="stretch", key="admin_nf_sync_code_btn"):
                        with st.spinner("Syncing latest release to Dedicated NyayaFlow Node 3 over VPC..."):
                            try:
                                _sync_res = _sync_nf_node3(
                                    repo_root=PROJECT_ROOT,
                                    storage_root=_nf_storage_root,
                                    force=True,
                                )
                            except Exception as _nf_sync_exc:
                                _sync_res = {"ok": False, "error": sanitize_error_message(_nf_sync_exc)}
                        if _sync_res.get("ok"):
                            st.success(f"Synced Node 3 to `{_sync_res.get('git_sha', 'latest')}` and verified health.")
                            st.rerun()
                        else:
                            st.error(str(_sync_res.get("error") or "Node 3 release sync failed."))
            else:
                forget_pending_switch_off()
                if st.button("🟢 Switch NyayaFlow AI ON", type="primary", width="stretch", key="admin_nf_toggle_on"):
                    set_module_enabled(auth_db, current_user, NYAYAFLOW_MODULE_KEY, True)
                    _pat_nf, _inf_nf = _resolve_do_pat_and_inf_for_nf()
                    if _pat_nf:
                        try:
                            _handle_nf_toggle(
                                current_user=current_user,
                                enabled=True,
                                repo_root=PROJECT_ROOT,
                                storage_root=_nf_storage_root,
                                do_api_token=_pat_nf,
                                node1_droplet_id=os.environ.get("LOCALAI_NODE1_DROPLET_ID", ""),
                                inference_secrets=_inf_nf,
                            )
                        except Exception as _nf_on_exc:
                            from services.runtime_incident_store import record_runtime_incident as _rec_nf_on
                            _rec_nf_on("web_app", "admin_nf_toggle_on", _nf_on_exc, severity="warning")
                    st.success("NyayaFlow AI switched ON and Dedicated Node 3 Droplet start (`power_on`) issued!")
                    st.rerun()

        st.divider()
        st.markdown("##### 🧾 Optional Module Controls — Klingua InvoiceFlow AI (VIM & ERP) [ON / OFF]")
        invf_cfg = auth_db.get_module_config(INVOICEFLOW_MODULE_KEY, default_enabled=True)
        ic1, ic2 = st.columns([2.2, 1.4])
        with ic1:
            invf_on_now = bool(invf_cfg["is_enabled"])
            st.write(
                f"Global Status: **{'🟢 ENABLED (ON)' if invf_on_now else '🔴 DISABLED (OFF)'}** · "
                f"Last updated by `{invf_cfg.get('updated_by') or 'default'}`"
            )
            st.caption(
                "Switching InvoiceFlow AI OFF hides its navigation tab, camera scanner, and ERP handoff cleanly "
                "with zero data loss — all invoices, master mirrors & ERP profiles stay preserved."
            )
        with ic2:
            if invf_on_now:
                if st.button("🔴 Switch InvoiceFlow AI OFF", width="stretch", key="admin_invf_toggle_off"):
                    set_module_enabled(auth_db, current_user, INVOICEFLOW_MODULE_KEY, False)
                    st.warning("Klingua InvoiceFlow AI switched OFF. All invoice data is safely preserved.")
                    st.rerun()
            else:
                if st.button("🟢 Switch InvoiceFlow AI ON", type="primary", width="stretch", key="admin_invf_toggle_on"):
                    set_module_enabled(auth_db, current_user, INVOICEFLOW_MODULE_KEY, True)
                    st.success("Klingua InvoiceFlow AI switched ON!")
                    st.rerun()

        st.divider()
        st.markdown("##### 🤖 Optional Module Controls — AI Correction & Editorial Studio (DigitalOcean AI) [ON / OFF]")
        aic_cfg = auth_db.get_module_config(AI_CORRECTION_STUDIO_MODULE_KEY, default_enabled=True)
        ac1, ac2 = st.columns([2.2, 1.4])
        with ac1:
            aic_on_now = bool(aic_cfg["is_enabled"])
            st.write(
                f"Global Status: **{'🟢 ENABLED (ON)' if aic_on_now else '🔴 DISABLED (OFF)'}** · "
                f"Last updated by `{aic_cfg.get('updated_by') or 'default'}`"
            )
            st.caption(
                "Switching AI Correction & Editorial Studio OFF hides the DigitalOcean AI editorial tab cleanly "
                "with zero data loss — all drafts, glossaries & RAG indexes remain preserved."
            )
        with ac2:
            if aic_on_now:
                if st.button("🔴 Switch AI Correction Studio OFF", width="stretch", key="admin_aic_toggle_off"):
                    set_module_enabled(auth_db, current_user, AI_CORRECTION_STUDIO_MODULE_KEY, False)
                    st.warning("AI Correction & Editorial Studio switched OFF. All drafts & RAG data are preserved.")
                    st.rerun()
            else:
                if st.button("🟢 Switch AI Correction Studio ON", type="primary", width="stretch", key="admin_aic_toggle_on"):
                    set_module_enabled(auth_db, current_user, AI_CORRECTION_STUDIO_MODULE_KEY, True)
                    st.success("AI Correction & Editorial Studio switched ON!")
                    st.rerun()

        with st.expander("🏢 Per-Workspace (Tenant) Module Overrides", expanded=False):
            ov1, ov2, ov3 = st.columns([1.8, 1.3, 1.0])
            with ov1:
                ov_tid = st.text_input("Workspace / Tenant ID", value=current_user.tenant_id, key="admin_nf_ov_tid")
            with ov2:
                ov_val = st.selectbox("Override", options=["inherit", "on", "off"], key="admin_nf_ov_val")
            with ov3:
                st.write("")
                if st.button("Apply Override", key="admin_nf_ov_apply", width="stretch"):
                    val_opt = None if ov_val == "inherit" else (ov_val == "on")
                    try:
                        set_tenant_module_override(auth_db, current_user, ov_tid, NYAYAFLOW_MODULE_KEY, val_opt)
                    except AuthError as err:
                        st.error(sanitize_error_message(err))
                    else:
                        st.success(f"Applied override `{ov_val}` for `{ov_tid}`.")
                        st.rerun()
            cur_ovs = auth_db.list_tenant_module_overrides(NYAYAFLOW_MODULE_KEY)
            if cur_ovs:
                st.dataframe(cur_ovs, width="stretch", hide_index=True)

    # ---- 1. System Settings Form ----
    with st.container(border=True):
        st.markdown("##### ⚙️ Runtime System Settings")
        cur_cfg = auth_db.get_system_settings()
        with st.form("admin_system_settings_form"):
            s1, s2, s3 = st.columns(3)
            with s1:
                max_up = st.number_input("Max Upload (MB)", min_value=5, max_value=500, value=int(cur_cfg["max_upload_mb"]))
                ocr_dpi = st.number_input("OCR DPI", min_value=72, max_value=400, value=int(cur_cfg["ocr_dpi"]))
            with s2:
                max_conc = st.number_input("Max Concurrent Jobs", min_value=1, max_value=8, value=int(cur_cfg["max_concurrent_jobs"]))
                chk_workers = st.number_input("Default Chunk Workers", min_value=1, max_value=4, value=int(cur_cfg["chunk_workers"]))
            with s3:
                ret_days = st.number_input("Retention Days", min_value=1, max_value=365, value=int(cur_cfg["retention_days"]))
                allow_reg = st.checkbox("Allow Self-Registration (Email OTP)", value=bool(cur_cfg["allow_self_registration"]))
                allow_online = st.checkbox("Allow Online Cloud AI Polish", value=bool(cur_cfg["allow_online_ai"]))
                enable_pii = st.checkbox(
                    "🛡️ Enable PII Redaction Check for Book Processing",
                    value=bool(cur_cfg.get("enable_pii_redaction", True)),
                    help="When ON, emails, phone numbers, and IDs are masked before sending text to AI models. Turn OFF if you want raw book text processed without PII masking.",
                )
            allowed_domains_txt = st.text_input(
                "Allowed Signup Email Domains (optional, comma-separated)",
                value=str(cur_cfg.get("allowed_signup_domains") or ""),
                placeholder="e.g. company.com, partner.org (leave blank to allow all)",
            )
            save_cfg = st.form_submit_button("💾 Save Governance Settings", type="primary")
        if save_cfg:
            try:
                auth_db.update_system_settings(
                    current_user,
                    {
                        "max_upload_mb": int(max_up),
                        "ocr_dpi": int(ocr_dpi),
                        "max_concurrent_jobs": int(max_conc),
                        "chunk_workers": int(chk_workers),
                        "retention_days": int(ret_days),
                        "allow_self_registration": bool(allow_reg),
                        "allow_online_ai": bool(allow_online),
                        "enable_pii_redaction": bool(enable_pii),
                        "allowed_signup_domains": allowed_domains_txt,
                    },
                )
                st.success("Governance settings updated and persisted to SQLite.")
                st.rerun()
            except AuthError as err:
                st.error(sanitize_error_message(err))

    st.divider()

    # ---- 2. User Management ----
    render_user_management(current_user=current_user, auth_db=auth_db, bg_runner=get_default_background_job_runner())

    st.divider()

    # ---- 3. Admin Unified Log Center (View All Logs + Safe Clear) ----
    with st.container(border=True):
        st.markdown("##### 📜 Admin Unified Log Center (Security, Vault, Server & Job Logs)")
        st.caption(
            "Governance & Security Audit Logs record who signed in, changed settings, or ran jobs — "
            "**never** passwords, API keys, or private book text. All server log output is automatically secret-redacted."
        )
        lt1, lt2, lt3, lt4 = st.tabs([
            "🛡️ Governance & Security Audit",
            "🔑 Vault Audit Log",
            "🖥️ Live Server Log (streamlit.log)",
            "⚙️ Background Job Events",
        ])

        with lt1:
            try:
                events = auth_db.list_all_audit_events(current_user, limit=200)
            except AuthError as err:
                st.error(sanitize_error_message(err))
                events = []
            if not events:
                st.info("No governance audit events recorded yet.")
            else:
                st.dataframe(events, width="stretch", hide_index=True)
            c_g1, c_g2 = st.columns([2.2, 1.2])
            with c_g1:
                confirm_clear_gov = st.checkbox("Confirm clearing Governance Audit Log", key="gov_confirm_clear_audit")
            with c_g2:
                if st.button("🗑️ Clear Governance Log", disabled=not confirm_clear_gov, width="stretch", key="gov_btn_clear_audit"):
                    n_del = auth_db.clear_audit_events(current_user)
                    st.success(f"Cleared {n_del} old audit record(s) (accountability marker preserved).")
                    st.rerun()

        with lt2:
            from services.runtime_secrets import get_runtime_secrets_service
            _rts_log = get_runtime_secrets_service()
            v_events = _rts_log.list_audit(current_user, limit=200)
            if not v_events:
                st.info("No Credential Vault events recorded yet.")
            else:
                st.dataframe(v_events, width="stretch", hide_index=True)
            c_v1, c_v2 = st.columns([2.2, 1.2])
            with c_v1:
                confirm_clear_v = st.checkbox("Confirm clearing Vault Audit Log", key="gov_confirm_clear_vault")
            with c_v2:
                if st.button("🗑️ Clear Vault Log", disabled=not confirm_clear_v, width="stretch", key="gov_btn_clear_vault"):
                    n_v = _rts_log.vault.clear_audit_log(current_user)
                    st.success(f"Cleared {n_v} vault audit record(s).")
                    st.rerun()

        with lt3:
            from services.admin_logs import read_server_log_tail, truncate_server_log
            from services.runtime_secrets import get_runtime_secrets_service
            _rts_srv = get_runtime_secrets_service()
            sl1, sl2 = st.columns([1.2, 2.2])
            with sl1:
                n_tail = st.selectbox("Show last lines", options=[50, 200, 500], index=1, key="gov_srv_log_n")
            with sl2:
                kw_filt = st.text_input("Filter by keyword (optional)", value="", placeholder="e.g. ERROR, traceback, uvicorn", key="gov_srv_log_kw")
            srv_log = read_server_log_tail(
                current_user,
                max_lines=int(n_tail),
                keyword=kw_filt,
                redact_fn=_rts_srv.vault.redact_secrets,
            )
            st.caption(f"File: `{srv_log['path']}` · Size: `{round(srv_log['size_bytes'] / 1024.0, 1)} KB`")
            if srv_log["text"]:
                st.code(srv_log["text"], language="text")
                st.download_button(
                    "⬇️ Download Redacted Server Log",
                    data=srv_log["text"].encode("utf-8"),
                    file_name="klingua_server_log.txt",
                    mime="text/plain",
                    key="gov_dl_srv_log",
                )
            else:
                st.info("Server log is empty or no lines match your filter.")
            c_s1, c_s2 = st.columns([2.2, 1.2])
            with c_s1:
                confirm_clear_srv = st.checkbox("Confirm truncating logs/streamlit.log in-place", key="gov_confirm_clear_srv")
            with c_s2:
                if st.button("🗑️ Clear Server Log", disabled=not confirm_clear_srv, width="stretch", key="gov_btn_clear_srv"):
                    t_res = truncate_server_log(current_user)
                    st.success(t_res["message"])
                    st.rerun()

        with lt4:
            _bg_log_runner = _get_cached_background_job_runner()
            _d_store = getattr(_bg_log_runner, "durable_store", None)
            if _d_store is None:
                st.info("Durable job event log is not initialized yet.")
            else:
                j_events = _d_store.list_recent_job_events(limit=200)
                if not j_events:
                    st.info("No background job events recorded yet.")
                else:
                    st.dataframe(j_events, width="stretch", hide_index=True)
                c_j1, c_j2 = st.columns([2.2, 1.2])
                with c_j1:
                    confirm_clear_j = st.checkbox("Confirm pruning finished Background Job Events", key="gov_confirm_clear_jobs")
                with c_j2:
                    if st.button("🗑️ Prune Finished Job Events", disabled=not confirm_clear_j, width="stretch", key="gov_btn_clear_jobs"):
                        n_j = _d_store.prune_completed_job_events()
                        st.success(f"Pruned {n_j} finished job event(s). Active jobs remain untouched.")
                        st.rerun()

    st.divider()

    # ---- 4. Phase 14 System Health & Self-Healing Engine (Full User Control & Action Log) ----
    with st.container(border=True):
        st.markdown("##### 🩺 System Health & Self-Healing Engine — Full Control Center")
        st.caption(
            "Select any combination of application subsystems to inspect or heal, or trigger targeted 1-click "
            "repairs below. Every action taken is logged transparently in the report table."
        )
        settings_local = load_server_settings()
        healer = SelfHealingManager(
            base_dir=PROJECT_ROOT,
            storage_root=settings_local.storage_root,
            db_path=settings_local.auth_db_path,
        )
        job_coord_admin = _get_cached_job_coordinator()
        model_mgr_heal = _get_model_memory_manager()

        # Persisted one-shot notice from previous self-heal action
        _heal_notice = st.session_state.pop("gov_self_heal_notice", None)
        if isinstance(_heal_notice, tuple) and len(_heal_notice) == 2:
            _hlvl, _hmsg = _heal_notice
            if _hlvl == "warning":
                st.warning(_hmsg)
            elif _hlvl == "error":
                st.error(_hmsg)
            else:
                st.success(_hmsg)

        health_report = st.session_state.get("phase14_health_report")
        if health_report is None:
            health_report = _run_startup_self_heal(
                str(settings_local.storage_root) if settings_local.storage_root else "",
                str(settings_local.auth_db_path),
            )

        # ---- Granular Aspect Selection Checkboxes (Full Control) ----
        st.markdown("**1. Choose Which Application Aspects to Check & Heal:**")
        ck_r1 = st.columns(4)
        with ck_r1[0]:
            chk_dirs = st.checkbox("📁 Storage & Temp Files", value=True, key="sh_chk_dirs")
        with ck_r1[1]:
            chk_sql = st.checkbox("🗄️ SQLite DB & Stale Jobs", value=True, key="sh_chk_sql")
        with ck_r1[2]:
            chk_cfg = st.checkbox("⚙️ Pipeline Speed Configs", value=True, key="sh_chk_cfg")
        with ck_r1[3]:
            chk_deps = st.checkbox("📦 Packages, OCR & Fonts", value=True, key="sh_chk_deps")

        ck_r2 = st.columns(4)
        with ck_r2[0]:
            chk_ollama = st.checkbox("🤖 Local Ollama LLM Probe", value=True, key="sh_chk_ollama")
        with ck_r2[1]:
            chk_models = st.checkbox("🧠 ML Models & Torchvision ABI", value=True, key="sh_chk_models")
        with ck_r2[2]:
            chk_rag_tm = st.checkbox("📚 Offline RAG & TM Cache", value=True, key="sh_chk_rag_tm")
        with ck_r2[3]:
            chk_locks = st.checkbox("🔓 Job Admission Locks", value=True, key="sh_chk_locks")

        ck_r3 = st.columns(2)
        with ck_r3[0]:
            chk_yanfu = st.checkbox(
                "📐 Tier 2 Yanfu Layout Engine & IndicTrans2 Bridge (8099)",
                value=True,
                key="sh_chk_yanfu",
            )
        with ck_r3[1]:
            chk_auto_bridge = st.checkbox(
                "🔌 Auto-start IndicTrans2 Bridge (127.0.0.1:8099) during check",
                value=False,
                key="sh_chk_auto_bridge",
            )

        hb1, hb2 = st.columns([1.8, 1.4])
        with hb1:
            if st.button("🚀 Run Selected Self-Heal Checks Now", type="primary", key="gov_run_self_heal", width="stretch"):
                with st.spinner("Running selected self-healing checks across the application..."):
                    fresh = healer.run_targeted_self_heal(
                        db_path=settings_local.auth_db_path,
                        check_directories=chk_dirs,
                        check_sqlite=chk_sql,
                        check_configs=chk_cfg,
                        check_dependencies=chk_deps,
                        probe_ollama=chk_ollama,
                        check_models_and_abi=chk_models,
                        check_rag_and_tm=chk_rag_tm,
                        check_job_locks=chk_locks,
                        check_yanfu_tier2=chk_yanfu,
                        check_service_mesh=True,
                        auto_start_bridge=chk_auto_bridge,
                        reset_stuck_job_locks=False,
                        job_coordinator=job_coord_admin,
                        tenant_id=current_user.tenant_id,
                    )
                st.session_state["phase14_health_report"] = fresh
                n_acts = len(fresh.get("actions_taken") or [])
                st.session_state["gov_self_heal_notice"] = (
                    "success" if fresh.get("healthy") else "warning",
                    f"Completed {n_acts} self-healing check(s) in {fresh.get('elapsed_ms', 0)} ms "
                    f"(Overall: {'Healthy ✅' if fresh.get('healthy') else 'Needs Attention ⚠️'}).",
                )
                st.rerun()
        with hb2:
            if st.button("🔓 Force-Clear Stuck Job Locks", key="gov_clear_job_locks", width="stretch"):
                fresh_lk = healer.run_targeted_self_heal(
                    db_path=settings_local.auth_db_path,
                    check_directories=False,
                    check_sqlite=True,
                    check_configs=False,
                    check_dependencies=False,
                    probe_ollama=False,
                    check_models_and_abi=False,
                    check_rag_and_tm=False,
                    check_job_locks=True,
                    reset_stuck_job_locks=True,
                    job_coordinator=job_coord_admin,
                    tenant_id=current_user.tenant_id,
                )
                st.session_state["phase14_health_report"] = fresh_lk
                st.session_state["gov_self_heal_notice"] = (
                    "success",
                    f"Cleared {fresh_lk.get('job_locks', {}).get('cleared', 0)} active coordinator lock(s) and "
                    f"healed {fresh_lk.get('sqlite', {}).get('stale_jobs_healed', 0)} stale SQLite job(s).",
                )
                st.rerun()

        # Quick 1-click individual targeted repairs
        st.markdown("**2. Quick 1-Click Targeted Actions:**")
        qa1, qa2, qa3, qa4 = st.columns(4)
        with qa1:
            if st.button("🧹 Clean Temp & Dirs", key="gov_quick_dirs", width="stretch"):
                r_d = healer.run_targeted_self_heal(
                    check_directories=True, check_sqlite=False, check_configs=False,
                    check_dependencies=False, probe_ollama=False, check_models_and_abi=False,
                    check_rag_and_tm=False, check_job_locks=False,
                )
                st.session_state["phase14_health_report"] = r_d
                st.session_state["gov_self_heal_notice"] = ("success", r_d["actions_taken"][0]["detail"])
                st.rerun()
        with qa2:
            if st.button("🗄️ Heal SQLite DB", key="gov_quick_sql", width="stretch"):
                r_s = healer.run_targeted_self_heal(
                    db_path=settings_local.auth_db_path,
                    check_directories=False, check_sqlite=True, check_configs=False,
                    check_dependencies=False, probe_ollama=False, check_models_and_abi=False,
                    check_rag_and_tm=False, check_job_locks=False,
                )
                st.session_state["phase14_health_report"] = r_s
                st.session_state["gov_self_heal_notice"] = ("success", r_s["actions_taken"][0]["detail"])
                st.rerun()
        with qa3:
            if st.button("🤖 Probe Local Ollama", key="gov_quick_ollama", width="stretch"):
                r_o = healer.run_targeted_self_heal(
                    check_directories=False, check_sqlite=False, check_configs=False,
                    check_dependencies=False, probe_ollama=True, check_models_and_abi=False,
                    check_rag_and_tm=False, check_job_locks=False,
                )
                st.session_state["phase14_health_report"] = r_o
                st.session_state["gov_self_heal_notice"] = ("success", r_o["actions_taken"][0]["detail"])
                st.rerun()
        with qa4:
            if st.button("🧠 Unload Active ML Model", key="gov_quick_unload_ml", width="stretch"):
                prev_m = model_mgr_heal.active_model_id
                model_mgr_heal.unload_active_model()
                st.session_state["gov_self_heal_notice"] = (
                    "success",
                    f"Unloaded active model `{prev_m}` and ran garbage collection." if prev_m else "No heavy translation model was loaded in RAM (0 MB).",
                )
                st.rerun()

        # ---- Top Summary Metrics ----
        hc1, hc2, hc3, hc4 = st.columns(4)
        sql_info = health_report.get("sqlite", {})
        dep_info = health_report.get("dependencies", {})
        font_info = dep_info.get("fonts", {})
        ollama_info = health_report.get("ollama") or {}
        hc1.metric("SQLite Integrity", str(sql_info.get("integrity", "ok")).upper(), f"{int(sql_info.get('stale_jobs_healed', 0))} stale healed")
        hc2.metric("Core Packages", "OK" if dep_info.get("all_core_ok", True) else "Missing", f"{font_info.get('noto_count', 0)} Noto fonts")
        hc3.metric("Local Ollama", "🟢 Online" if ollama_info.get("available") else "⚪ Offline/Skipped", f"{len(ollama_info.get('models') or [])} model(s)")
        hc4.metric("Last Check", f"{health_report.get('elapsed_ms', 0)} ms", "Healthy" if health_report.get("healthy", True) else "Check Log")

        # ---- Transparent "What Actions Were Taken" Log Table ----
        actions_log = health_report.get("actions_taken") or []
        if actions_log:
            status_badges = {
                "ok": "✅ OK",
                "repaired": "🔧 Repaired",
                "warning": "⚠️ Warning",
                "error": "❌ Error",
                "info": "ℹ️ Info",
            }
            st.markdown(f"**3. Actions Taken Log** *(Run at `{str(health_report.get('timestamp', ''))[:19]} UTC`)*")
            st.dataframe(
                [
                    {
                        "Status": status_badges.get(a.get("status", "ok"), a.get("status", "")),
                        "Subsystem / Aspect": a.get("aspect", ""),
                        "Action Taken": a.get("action", ""),
                        "Result / Details": a.get("detail", ""),
                    }
                    for a in actions_log
                ],
                width="stretch",
                hide_index=True,
            )

        if font_info.get("warning"):
            st.info(font_info["warning"])

        dep_rows = [
            {
                "Package / Tool": item.get("name", ""),
                "Category": item.get("kind", ""),
                "Status": item.get("status", ""),
                "Version / Path": item.get("version", ""),
                "Feature": item.get("feature", ""),
            }
            for item in dep_info.get("items", [])
        ]
        if dep_rows:
            with st.expander(f"📋 Detailed Dependency & Tool Registry ({len(dep_rows)} items)", expanded=False):
                st.dataframe(dep_rows, width="stretch", hide_index=True)

        # ---- Selective Allowlisted Python Package Installer ----
        missing_pip = [
            p
            for p in (dep_info.get("missing_required", []) + dep_info.get("missing_optional", []))
            if p in ALLOWLISTED_PIP_PACKAGES
        ]
        if missing_pip:
            sp1, sp2 = st.columns([2.2, 1.4])
            with sp1:
                chosen_install_pkgs = st.multiselect(
                    "Select Missing Allowlisted Packages to Install",
                    options=missing_pip,
                    default=missing_pip,
                    key="gov_selected_pip_pkgs",
                )
            with sp2:
                st.write("")
                if st.button(
                    f"📦 Install Selected ({len(chosen_install_pkgs)})",
                    key="gov_auto_install_deps",
                    disabled=len(chosen_install_pkgs) == 0,
                    width="stretch",
                ):
                    with st.spinner(f"Installing {', '.join(chosen_install_pkgs)}..."):
                        inst_res = healer.auto_install_missing(
                            packages=chosen_install_pkgs,
                            allow_install=True,
                            auth_db=auth_db,
                            actor_user_id=current_user.user_id,
                        )
                    st.session_state["phase14_health_report"] = healer.run_targeted_self_heal(
                        db_path=settings_local.auth_db_path,
                        probe_ollama=True,
                        job_coordinator=job_coord_admin,
                        tenant_id=current_user.tenant_id,
                    )
                    if inst_res.get("installed"):
                        st.success(f"Installed: {', '.join(inst_res['installed'])}")
                    if inst_res.get("failed"):
                        st.warning(f"Failed: {inst_res['failed']}")
                    if inst_res.get("log"):
                        st.code(inst_res["log"], language="text")

        # ---- Automated Tier 2 Layout Engine (Yanfu Isolated Venv + IndicTrans2 OpenAI Bridge) ----
        st.divider()
        st.markdown("##### 📐 Automated Tier 2 Layout Engine — Yanfu & IndicTrans2 Loopback Bridge")
        st.caption(
            "🚫 **Do NOT start while downloading models or for normal conversions.** "
            "Tier 1 Native Formula-Protected Vector Layout Engine is active by default at **0 MB extra RAM**."
        )
        with st.expander("ℹ️ When to Start / Stop This Bridge & Why (Read Before Starting)", expanded=False):
            st.markdown(
                "- **When to START:** Only when you want to export a **Precision Layout PDF** using **Tier 2 (Yanfu / DocTranslater)** in Step 4.\n"
                "- **Normal conversions do NOT need it:** Regular PDF, DOCX, Excel, HTML, Seamless Copy, and Local Ollama AI Correction all work without this bridge.\n"
                "- **When to STOP:** Click **⏹️ Stop Bridge** when you are done exporting — on a CPU VPS, keeping it running holds extra RAM.\n"
                "- **Why `127.0.0.1:8099` does not open in your browser:** For security, the bridge binds strictly to the **server's private loopback** (not public internet). Use **🩺 Test Bridge (Server-Side)** below to verify it."
            )

        _ext_layout = dep_info.get("layout_engines") or detect_external_layout_engines(probe_bridge=False)
        _bridge_rt = get_bridge_runtime_status(probe_health=False)
        _bridge_up = bool(_ext_layout.get("bridge_healthy") or _bridge_rt.get("managed_running"))
        _yanfu_bin = _ext_layout.get("yanfu_bin")
        _tier2_ok = bool(_bridge_up and (_yanfu_bin or _ext_layout.get("doctranslater_bin")))

        # Persisted server-side bridge status banner
        if _bridge_up:
            st.success(
                f"🟢 **IndicTrans2 Bridge is RUNNING** (internal server-only loopback `127.0.0.1:{_bridge_rt.get('port', 8099)}` · "
                f"PID `{os.getpid()}`)"
            )
        else:
            st.info(
                "⚪ **IndicTrans2 Bridge is STOPPED** (0 MB extra RAM used · Tier 1 Native Layout Engine is active by default)."
            )

        ym1, ym2, ym3 = st.columns(3)
        ym1.metric(
            "Yanfu Isolated Binary",
            "✅ Installed" if _yanfu_bin else "⚪ Not Installed",
            "venv_yanfu / PATH" if _yanfu_bin else "Tier 1 Native Active",
        )
        ym2.metric(
            "IndicTrans2 Bridge",
            "🟢 Running" if _bridge_up else "⚪ Stopped",
            f"Internal loopback :{ _bridge_rt.get('port', 8099) } (server-only)",
        )
        ym3.metric(
            "Tier 2 Precision Layout",
            "✅ Ready" if _tier2_ok else "Tier 1 Fallback",
            "Auto-routes in Step 4" if _tier2_ok else "0 extra RAM default",
        )

        yb1, yb2, yb3, yb4 = st.columns(4)
        with yb1:
            if st.button(
                "🚀 Auto-Heal Yanfu + Bridge",
                type="primary",
                key="gov_auto_heal_yanfu",
                width="stretch",
                help="Creates isolated venv_yanfu/, installs yanfu in background, and starts the internal 127.0.0.1:8099 bridge.",
            ):
                bg_res = healer.start_yanfu_auto_heal_background(
                    allow_install=True,
                    start_bridge=True,
                    auth_db=auth_db,
                    actor_user_id=current_user.user_id,
                    tenant_id=current_user.tenant_id,
                )
                if bg_res.get("already_running"):
                    st.session_state["gov_self_heal_notice"] = ("warning", "Yanfu + Bridge self-heal is already running in the background.")
                else:
                    st.session_state["gov_self_heal_notice"] = (
                        "success",
                        "Started automated Yanfu isolated install + IndicTrans2 bridge self-heal in the background. Click 'Test Bridge (Server-Side)' to check progress.",
                    )
                st.rerun()
        with yb2:
            from services.smart_model_selector import probe_infra_capacity as _probe_br_hw
            _br_hw = _probe_br_hw()
            _low_ram_br = float(_br_hw.get("available_ram_gb") or 4.0) < 2.5
            _dl_active_br = any(
                t.get("status") == "running" and "model" in str(t.get("name", "")).lower()
                for t in get_default_thread_registry().list_threads()
            )
            if st.button(
                "🔌 Start Bridge (8099)",
                key="gov_start_bridge_8099",
                disabled=(_bridge_up or _dl_active_br or _low_ram_br),
                help=(
                    "Blocked while model downloads are running or free RAM < 2.5 GB."
                    if (_dl_active_br or _low_ram_br)
                    else "Start internal Tier 2 loopback bridge (only needed for Yanfu external PDF export)."
                ),
                width="stretch",
            ):
                with st.spinner("Starting internal IndicTrans2 bridge on 127.0.0.1:8099..."):
                    br_res = start_bridge_background()
                st.session_state["gov_bridge_last_test"] = br_res
                st.session_state["gov_self_heal_notice"] = (
                    "success" if br_res.get("running") else "warning",
                    br_res.get("detail", "Bridge start attempted."),
                )
                st.rerun()
        with yb3:
            if st.button(
                "⏹️ Stop Bridge",
                key="gov_stop_bridge_8099",
                disabled=(not _bridge_up),
                width="stretch",
            ):
                with st.spinner("Stopping internal IndicTrans2 bridge..."):
                    st_res = stop_bridge_background()
                st.session_state["gov_bridge_last_test"] = st_res
                st.session_state["gov_self_heal_notice"] = ("success", st_res.get("detail", "Bridge stopped."))
                st.rerun()
        with yb4:
            if st.button("🩺 Test Bridge (Server-Side)", key="gov_probe_yanfu_bridge", width="stretch"):
                with st.spinner("Probing internal server loopback /health & Yanfu binary..."):
                    fresh_y = healer.run_targeted_self_heal(
                        db_path=settings_local.auth_db_path,
                        check_directories=False,
                        check_sqlite=False,
                        check_configs=False,
                        check_dependencies=False,
                        probe_ollama=False,
                        check_models_and_abi=False,
                        check_rag_and_tm=False,
                        check_job_locks=False,
                        check_yanfu_tier2=True,
                        auto_start_bridge=False,
                        job_coordinator=job_coord_admin,
                        tenant_id=current_user.tenant_id,
                    )
                st.session_state["phase14_health_report"] = fresh_y
                y_info = fresh_y.get("yanfu_tier2") or {}
                st.session_state["gov_bridge_last_test"] = y_info
                st.session_state["gov_self_heal_notice"] = (
                    "success" if y_info.get("bridge_healthy") else "warning",
                    f"Server-Side Bridge Probe: Bridge={'Healthy ✅' if y_info.get('bridge_healthy') else 'Stopped ⚪'} · "
                    f"Yanfu={'Found ✅' if y_info.get('yanfu_bin') else 'Missing ⚪'} · "
                    f"Tier 2 Ready={'Yes ✅' if y_info.get('tier2_ready') else 'No (Tier 1 active)'}.",
                )
                st.rerun()

        _last_br_test = st.session_state.get("gov_bridge_last_test")
        if isinstance(_last_br_test, dict) and _last_br_test:
            st.caption(f"Last Server-Side Bridge Check: `{_last_br_test}`")

        _y_bg = get_yanfu_auto_heal_state()
        if _y_bg.get("status") not in (None, "idle"):
            if _y_bg.get("running"):
                st.info("⏳ Automated Yanfu isolated install & bridge startup is running in the background...")
            elif _y_bg.get("error"):
                st.error(f"Yanfu auto-heal error: {_y_bg['error']}")
            elif isinstance(_y_bg.get("result"), dict):
                _y_res = _y_bg["result"]
                if _y_res.get("tier2_ready"):
                    st.success(
                        f"✅ Yanfu Tier 2 ready: binary=`{_y_res.get('yanfu_bin')}` · bridge=`{_y_res.get('bridge_url')}/v1`"
                    )
                else:
                    _inst_log = ((_y_res.get("install_result") or {}).get("log") or "").strip()
                    st.warning(
                        f"⚠️ Yanfu auto-heal finished (Tier 1 fallback still active). "
                        f"{_inst_log or 'See Actions Taken Log above.'}"
                    )

        # ---- Phase 21: Dual-Mode Microservice Mesh & Circuit-Breaker Control Panel ----
        st.divider()
        st.markdown("##### 🧩 Foolproof Microservice Mesh & Circuit-Breaker Status")
        _mesh_client_ui = get_default_microservice_client()
        st.caption(
            f"Active Transport Mode: **`{_mesh_client_ui.mode}`** (`LOCALAI_MICROSERVICE_MODE`). "
            "Bounded services communicate over loopback `127.0.0.1` with `X-LocalAI-Internal-Token` HMAC auth and "
            "automatically fall back in-process via the Circuit Breaker if any remote worker is offline."
        )
        _mesh_rows_ui = health_report.get("service_mesh") or _mesh_client_ui.get_mesh_status(probe_http=False)
        st.dataframe(
            [
                {
                    "Service": r["display_name"],
                    "Port": str(r["port"]) if r["port"] else "Internal",
                    "Transport": r["transport"],
                    "Health": r["health_badge"],
                    "Circuit": r["circuit_state"],
                    "Remote OK": r["total_remote_ok"],
                    "Auto-Fallbacks": r["total_fallbacks"],
                    "Owned Modules": r["owned_modules"],
                }
                for r in _mesh_rows_ui
            ],
            width="stretch",
            hide_index=True,
        )
        mc1, mc2 = st.columns([1.4, 2.6])
        with mc1:
            if st.button("🔄 Reset All Circuit Breakers", key="gov_reset_mesh_breakers", width="stretch"):
                _mesh_client_ui.reset_all_breakers()
                st.session_state["gov_self_heal_notice"] = (
                    "success",
                    "Reset all microservice circuit breakers to CLOSED state.",
                )
                st.rerun()
        with mc2:
            st.caption(
                "To run a bounded service in its own OS process: "
                "`./venv/bin/python scripts/run_microservice.py --service grammar_rag --port 8092`"
            )

        # ---- Phase 22: Compute Hardware & Component Library Upgrade Center ----
        st.divider()
        st.markdown("##### ⚡ Compute Hardware & GPU Auto-Scaling Profile")
        _hw_admin = detect_hardware_profile()
        hw1, hw2, hw3, hw4 = st.columns(4)
        hw1.metric("Active Device", _hw_admin["device"].upper(), _hw_admin["dtype_name"].upper())
        hw2.metric("GPU / Accelerator", _hw_admin["gpu_name"] or "CPU Only", f"{_hw_admin['vram_total_gb']:.1f} GB VRAM" if _hw_admin["cuda_available"] else f"{_hw_admin['system_ram_gb']:.1f} GB RAM")
        hw3.metric("Recommended Batch", str(_hw_admin["recommended_batch_size"]), f"Beams: {_hw_admin['recommended_num_beams']}")
        hw4.metric("CPU Cores", str(_hw_admin["cpu_cores"]), "Auto-scales on GPU")

        st.markdown("##### 📦 Component & Library Version Manager (1-Click Download & Upgrade)")
        st.caption(
            "Audits every core, Office (`.docx`/`.xlsx`/`.pptx`), and ML library. Click **Check for Online Updates** "
            "to query PyPI, then select libraries to download & upgrade safely (`shell=False`, allowlisted, ABI-verified)."
        )
        _lib_rows = st.session_state.get("gov_lib_version_rows")
        if _lib_rows is None:
            _lib_rows = healer.check_library_versions(check_pypi_outdated=False)

        st.dataframe(
            [
                {
                    "Library": r["pip_name"],
                    "Category": r["category"],
                    "Installed": r["installed_version"],
                    "Min Recommended": r["min_version"],
                    "Latest": r["latest_version"],
                    "Status": r["badge"],
                    "Purpose": r["purpose"],
                }
                for r in _lib_rows
            ],
            width="stretch",
            hide_index=True,
        )

        lu1, lu2 = st.columns([1.4, 2.6])
        with lu1:
            if st.button("🔍 Check for Online Library Updates", key="gov_check_lib_updates", width="stretch"):
                with st.spinner("Checking PyPI for newer library versions..."):
                    _lib_rows = healer.check_library_versions(check_pypi_outdated=True)
                st.session_state["gov_lib_version_rows"] = _lib_rows
                n_act = sum(1 for r in _lib_rows if r["needs_action"])
                st.session_state["gov_self_heal_notice"] = (
                    "warning" if n_act > 0 else "success",
                    f"Library audit complete: {n_act} library(s) missing or have updates available.",
                )
                st.rerun()
        with lu2:
            include_ml_upg = st.checkbox(
                "Include ML Core (`torch`, `transformers`, `IndicTransToolkit`) — runs ABI check after upgrade",
                value=False,
                key="gov_include_ml_upgrade",
            )

        _upg_candidates = [
            r["pip_name"]
            for r in _lib_rows
            if (include_ml_upg or r["category"] != "ml_core")
        ]
        _default_upg = [
            r["pip_name"]
            for r in _lib_rows
            if r["needs_action"] and (include_ml_upg or r["category"] != "ml_core")
        ]
        up_c1, up_c2 = st.columns([2.3, 1.5])
        with up_c1:
            chosen_upg_pkgs = st.multiselect(
                "Select Libraries to Download & Upgrade",
                options=_upg_candidates,
                default=_default_upg,
                key="gov_selected_upgrade_libs",
            )
        with up_c2:
            st.write("")
            if st.button(
                f"⬆️ Download & Upgrade ({len(chosen_upg_pkgs)})",
                type="primary",
                key="gov_run_lib_upgrade",
                disabled=len(chosen_upg_pkgs) == 0,
                width="stretch",
            ):
                with st.spinner(f"Downloading & upgrading {', '.join(chosen_upg_pkgs)}..."):
                    upg_res = healer.upgrade_allowlisted_packages(
                        chosen_upg_pkgs,
                        allow_upgrade=True,
                        include_ml_core=include_ml_upg,
                        auth_db=auth_db,
                        actor_user_id=current_user.user_id,
                    )
                st.session_state["gov_lib_version_rows"] = healer.check_library_versions(check_pypi_outdated=False)
                st.session_state["gov_self_heal_notice"] = (
                    "success" if not upg_res.get("failed") else "warning",
                    f"Upgraded: {', '.join(upg_res.get('upgraded') or ['none'])}"
                    + (f" · Failed: {len(upg_res['failed'])}" if upg_res.get("failed") else ""),
                )
                if upg_res.get("log"):
                    st.code(upg_res["log"], language="text")
                st.rerun()

        st.divider()
        st.markdown("##### 📦 Translation Models Server Checklist (Disk-Only — Zero RAM Loaded at Boot)")
        model_mgr_admin = _get_model_memory_manager()
        model_rows = get_model_disk_checklist(
            models_root=PROJECT_ROOT / "models",
            probe_ollama=False,
            active_model_id=model_mgr_admin.active_model_id,
        )

        # ---- Top Live Status Metrics Strip ----
        _dl_done_cnt = sum(1 for r in model_rows if r.get("downloaded"))
        _tot_disk_mb = round(sum(float(r.get("disk_size_mb") or 0.0) for r in model_rows), 1)
        _active_ram_id = model_mgr_admin.active_model_id
        _applied_def_id = st.session_state.get("gov_applied_translation_model") or (_active_ram_id or "indictrans2")

        mm1, mm2, mm3, mm4 = st.columns(4)
        mm1.metric("Running in RAM", f"🟢 {_active_ram_id}" if _active_ram_id else "⚪ Idle (0 MB)")
        mm2.metric("Applied Default", f"✅ {_applied_def_id}")
        mm3.metric("Downloaded on Disk", f"{_dl_done_cnt} / {len(model_rows)}")
        mm4.metric("Total Disk Used", f"{_tot_disk_mb} MB")

        # Persistent visual notice (survives st.rerun so success/error never flashes & disappears)
        _m_notice = st.session_state.get("gov_model_action_notice")
        if _m_notice:
            _mn_c1, _mn_c2 = st.columns([4.4, 0.7])
            with _mn_c1:
                _mlvl, _mmsg = _m_notice
                getattr(st, _mlvl if _mlvl in ("success", "warning", "error", "info") else "info")(_mmsg)
            with _mn_c2:
                if st.button("✖️", key="gov_clr_model_notice", width="stretch"):
                    st.session_state.pop("gov_model_action_notice", None)
                    st.rerun()

        st.dataframe(
            [
                {
                    "Model": r["name"],
                    "Applied": "⭐ Active Default" if r["model_id"] == _applied_def_id else "",
                    "License": r["license"],
                    "Disk Status": r["disk_badge"],
                    "Running / RAM Status": r["memory_badge"],
                    "Disk Size (MB)": r["disk_size_mb"],
                    "Notes": r["reason"],
                }
                for r in model_rows
            ],
            width="stretch",
            hide_index=True,
        )

        # ---- Apply Default Model / Unload from RAM Row ----
        _downloaded_ids = [r["model_id"] for r in model_rows if r.get("downloaded")]
        _all_ids = [r["model_id"] for r in model_rows]
        _id_to_name = {r["model_id"]: f"{r['name']} ({r['disk_badge']})" for r in model_rows}
        ap1, ap2, ap3 = st.columns([2.2, 1.4, 1.2])
        with ap1:
            _apply_opts = _downloaded_ids if _downloaded_ids else _all_ids
            _cur_ap_idx = _apply_opts.index(_applied_def_id) if _applied_def_id in _apply_opts else 0
            _pick_apply = st.selectbox(
                "Choose Model to Apply as Active Default",
                options=_apply_opts,
                index=_cur_ap_idx,
                format_func=lambda mid: _id_to_name.get(mid, mid),
                key="gov_pick_apply_model",
            )
        with ap2:
            st.write("")
            if st.button("✅ Apply Selected Model", type="primary", width="stretch", key="gov_apply_model_btn"):
                st.session_state["gov_applied_translation_model"] = _pick_apply
                st.session_state["_pending_selected_translation_model_id"] = _pick_apply
                st.session_state.pop("_preflight_selected_primary_model", None)
                st.session_state.pop("pf_dialog_primary_model", None)
                st.session_state["gov_model_action_notice"] = (
                    "success",
                    f"✅ Model `{_pick_apply}` applied as the active default translation model (synced to sidebar & Book Translation)!",
                )
                st.rerun()
        with ap3:
            st.write("")
            if st.button("🧠 Unload RAM", width="stretch", key="gov_unload_model_btn", disabled=(not _active_ram_id)):
                _prev = model_mgr_admin.active_model_id
                model_mgr_admin.unload_active_model()
                st.session_state["gov_model_action_notice"] = (
                    "info",
                    f"🧠 Unloaded `{_prev}` from RAM (0 MB active). Model stays safely downloaded on disk.",
                )
                st.rerun()

        # ---- Automated Disk-Only Sync (All Commercial-Safe Models, 0 MB RAM) ----
        _missing_dl_cnt = sum(1 for r in model_rows if r["model_id"] in ALLOWLISTED_DOWNLOAD_MODEL_IDS and not r["downloaded"])
        ad1, ad2 = st.columns([2.2, 1.5])
        with ad1:
            st.caption(
                f"💾 **Disk-Only Model Sync (0 MB RAM):** {_missing_dl_cnt} allowlisted model(s) not yet on disk. "
                "Models stay strictly on disk (0 MB RAM) until a task or user loads one."
            )
        with ad2:
            if st.button(
                f"🤖 Auto-Download All Missing ({_missing_dl_cnt}) to Disk",
                type="primary",
                width="stretch",
                disabled=(_missing_dl_cnt == 0),
                key="gov_auto_download_all_disk_btn",
            ):
                _bg_all = download_all_missing_models_background(
                    models_root=PROJECT_ROOT / "models",
                    thread_registry=get_default_thread_registry(),
                )
                if _bg_all.get("started"):
                    st.success(
                        f"⬇️ Started background disk-only download for `{', '.join(_bg_all.get('queued_models', []))}` "
                        "(0 MB loaded into RAM — track progress in Threads & System Monitor)."
                    )
                else:
                    st.info(str(_bg_all.get("message") or "All allowlisted models are already downloaded on disk."))

        # ---- Visual Download with Live Progress Bar ----
        dl_choices = [r["model_id"] for r in model_rows if r["model_id"] in ALLOWLISTED_DOWNLOAD_MODEL_IDS]
        dl_labels = {r["model_id"]: f"{r['name']} ({r['disk_badge']})" for r in model_rows}
        selected_dl_models = st.multiselect(
            "Select Commercial-Safe Models to Download to Server Disk",
            options=dl_choices,
            default=[r["model_id"] for r in model_rows if not r["downloaded"] and r["model_id"] == "indictrans2"],
            format_func=lambda mid: dl_labels.get(mid, mid),
            key="gov_selected_dl_models",
        )
        if st.button(
            "⬇️ Download Selected Models to Server Disk (Disk-Only)",
            key="gov_download_models_btn",
            disabled=(len(selected_dl_models) == 0),
        ):
            _tot_dl = len(selected_dl_models)
            _dl_prog = st.progress(0.0, text=f"Starting download of {_tot_dl} model(s) to server disk...")
            _dl_results: List[Dict[str, Any]] = []
            _ok_cnt = 0
            for _idx_dl, dl_mid in enumerate(selected_dl_models, start=1):
                _dl_prog.progress(
                    (_idx_dl - 0.5) / max(1, _tot_dl),
                    text=f"⬇️ Downloading `{dl_mid}` ({_idx_dl} / {_tot_dl}) to server disk (0 MB loaded in RAM)...",
                )
                _t0_dl = time.monotonic()
                try:
                    dl_res = download_model_to_disk(
                        dl_mid,
                        allow_download=True,
                        direction="all",
                        models_root=PROJECT_ROOT / "models",
                        auth_db=auth_db,
                        actor_user_id=current_user.user_id,
                    )
                    _el_dl = round(time.monotonic() - _t0_dl, 1)
                    _dl_st = str(dl_res.get("status") or "")
                    if _dl_st in ("downloaded_on_disk", "already_downloaded", "downloaded"):
                        _ok_cnt += 1
                        _st_badge = "✅ Downloaded & Ready on Disk"
                    elif _dl_st == "requires_hf_token":
                        _st_badge = "🔑 Requires HF Token / Access"
                    else:
                        _st_badge = f"⚠️ {_dl_st or 'Not Downloaded'}"
                    _dl_results.append({
                        "Model": dl_mid,
                        "Status": _st_badge,
                        "Time (s)": _el_dl,
                        "Details": dl_res.get("message", "Done"),
                    })
                except Exception as dl_exc:
                    _el_dl = round(time.monotonic() - _t0_dl, 1)
                    _dl_results.append({
                        "Model": dl_mid,
                        "Status": "❌ Failed",
                        "Time (s)": _el_dl,
                        "Details": sanitize_error_message(dl_exc),
                    })
                _dl_prog.progress(_idx_dl / max(1, _tot_dl), text=f"Finished `{dl_mid}` ({_idx_dl} / {_tot_dl})")
            st.session_state["gov_last_dl_log"] = _dl_results
            st.session_state["gov_model_action_notice"] = (
                "success" if _ok_cnt == _tot_dl else ("warning" if _ok_cnt > 0 else "error"),
                f"Model download finished: **{_ok_cnt} / {_tot_dl}** downloaded cleanly to server disk (0 MB loaded in RAM).",
            )
            st.rerun()

        _last_dl_log = st.session_state.get("gov_last_dl_log")
        if _last_dl_log:
            st.markdown("**Last Model Download Result:**")
            st.dataframe(_last_dl_log, width="stretch", hide_index=True)

        st.divider()
        st.markdown("##### ☁️ DigitalOcean Cloud Orchestrator & Deployment Automation (Ubuntu OS)")
        st.caption(
            "Harness DigitalOcean Droplets (CPU / NVIDIA GPU), Spaces Backup, Managed PostgreSQL + `pgvector`, "
            "NVMe Block Volumes, Cloud Firewalls, Zero-Downtime Deploy & SSL directly from Admin Governance. "
            "Tokens stay strictly in session RAM and are never written to disk or logs."
        )

        # Consume pending DO key clear or demand-trigger preset BEFORE widgets render (zero StreamlitAPIException)
        if st.session_state.pop("_pending_clear_do_keys", False):
            for _dk in (
                "do_session_api_token",
                "do_session_spaces_key",
                "do_session_spaces_secret",
                "gov_do_api_token_input",
                "gov_do_spaces_key_input",
                "gov_do_spaces_secret_input",
            ):
                st.session_state.pop(_dk, None)
        _pend_do_act = st.session_state.pop("_pending_do_action", None)
        if _pend_do_act in DO_ALLOWED_ACTIONS:
            st.session_state["gov_do_action_select"] = _pend_do_act
        _pend_do_sz = st.session_state.pop("_pending_do_size", None)
        if _pend_do_sz in DO_DROPLET_PRESETS:
            st.session_state["gov_do_size_select"] = _pend_do_sz

        # Demand-driven auto-advisor based on live host metrics
        _os_m = get_os_performance_metrics(storage_path=PROJECT_ROOT / "storage")
        _do_demand = evaluate_cloud_demand_triggers(
            cpu_percent=float(_os_m.get("cpu_percent", 0.0)),
            ram_percent=float(_os_m.get("ram_percent", 0.0)),
            disk_percent=float(_os_m.get("disk_percent", 0.0)),
            disk_free_gb=float(_os_m.get("disk_free_gb", 100.0)),
        )
        if _do_demand["needs_action"]:
            for _t_idx, _trig in enumerate(_do_demand["triggers"]):
                _tc1, _tc2 = st.columns([3.8, 1.2])
                with _tc1:
                    st.warning(
                        f"⚡ **Demand Trigger ({_trig['metric']}):** {_trig['reason']} "
                        f"→ Recommended: `{_trig['recommended_action']}` (`{_trig['recommended_size']}`)"
                    )
                with _tc2:
                    if st.button(
                        "⚡ Load Action",
                        key=f"gov_do_load_trig_{_t_idx}_{_trig['recommended_action']}",
                        width="stretch",
                    ):
                        st.session_state["_pending_do_action"] = _trig["recommended_action"]
                        if _trig["recommended_size"] in DO_DROPLET_PRESETS:
                            st.session_state["_pending_do_size"] = _trig["recommended_size"]
                        st.rerun()
        else:
            st.info(
                f"🟢 **Host Healthy** — Recommended DO Baseline: `{_do_demand['advisor_tier']}` "
                f"({_do_demand['advisor_monthly_cost']})"
            )

        # Session-only DigitalOcean credentials
        _dc1, _dc2, _dc3, _dc4 = st.columns([1.4, 1.2, 1.2, 0.8])
        with _dc1:
            _do_tok = st.text_input(
                "DO API Token (Session-Only)",
                type="password",
                value=st.session_state.get("do_session_api_token", ""),
                key="gov_do_api_token_input",
                help="Passed strictly via ephemeral subprocess env; never persisted to SQLite or disk.",
            )
            st.session_state["do_session_api_token"] = _do_tok
        with _dc2:
            _sp_key = st.text_input(
                "DO Spaces Key (Optional)",
                type="password",
                value=st.session_state.get("do_session_spaces_key", ""),
                key="gov_do_spaces_key_input",
            )
            st.session_state["do_session_spaces_key"] = _sp_key
        with _dc3:
            _sp_sec = st.text_input(
                "DO Spaces Secret (Optional)",
                type="password",
                value=st.session_state.get("do_session_spaces_secret", ""),
                key="gov_do_spaces_secret_input",
            )
            st.session_state["do_session_spaces_secret"] = _sp_sec
        with _dc4:
            st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
            if st.button("🧹 Clear Keys", key="gov_do_clear_keys_btn", width="stretch"):
                st.session_state["_pending_clear_do_keys"] = True
                st.rerun()

        _da1, _da2, _da3 = st.columns([1.6, 1.2, 1.4])
        with _da1:
            _do_action = st.selectbox(
                "DigitalOcean Orchestration Action",
                options=list(DO_ALLOWED_ACTIONS.keys()),
                format_func=lambda k: DO_ALLOWED_ACTIONS[k]["label"],
                key="gov_do_action_select",
            )
        with _da2:
            _do_region = st.selectbox(
                "DO Region",
                options=list(DO_ALLOWED_REGIONS.keys()),
                index=0,
                format_func=lambda r: DO_ALLOWED_REGIONS[r],
                key="gov_do_region_select",
            )
        with _da3:
            _do_size = st.selectbox(
                "Droplet / GPU Preset",
                options=list(DO_DROPLET_PRESETS.keys()),
                index=1,
                format_func=lambda s: f"{DO_DROPLET_PRESETS[s]['label']} (~${DO_DROPLET_PRESETS[s]['monthly_usd']}/mo)",
                key="gov_do_size_select",
            )

        _act_meta = DO_ALLOWED_ACTIONS[_do_action]
        st.caption(f"ℹ️ {_act_meta['description']}")

        _dp1, _dp2, _dp3 = st.columns(3)
        with _dp1:
            _do_droplet_name = st.text_input("Droplet / DB / Volume Name", value="localai-doc-node", key="gov_do_res_name")
        with _dp2:
            _do_droplet_id = st.text_input("Existing Droplet ID (for Resize/Attach)", value="", key="gov_do_droplet_id")
        with _dp3:
            _do_domain = st.text_input("Custom Domain / Bucket", value="localai-doc-backups", key="gov_do_domain_bucket")

        _do_vol_gb = 50
        if _do_action == "provision-volume":
            _do_vol_gb = st.slider("NVMe Volume Size (GB)", min_value=10, max_value=500, value=50, step=10, key="gov_do_vol_gb")

        _ds1, _ds2 = st.columns(2)
        with _ds1:
            _do_dry_run = st.checkbox(
                "🧪 Dry-Run Preview (Safe — No Cloud Billing)",
                value=True,
                key="gov_do_dry_run_chk",
            )
        with _ds2:
            _do_confirm_billable = st.checkbox(
                "💳 Confirm Live Billable DigitalOcean Provisioning",
                value=False,
                disabled=_do_dry_run or (not _act_meta["billable"]),
                key="gov_do_confirm_billable_chk",
            )

        _db1, _db2 = st.columns([2.0, 1.2])
        with _db1:
            if st.button(
                f"☁️ Run `{_do_action}` ({'Dry-Run' if _do_dry_run else 'LIVE'})",
                type="primary",
                key="gov_do_run_action_btn",
                width="stretch",
            ):
                try:
                    _do_res = execute_do_cloud_action(
                        current_user=current_user,
                        action=_do_action,
                        dry_run=_do_dry_run,
                        confirm_billable=_do_confirm_billable,
                        do_api_token=st.session_state.get("do_session_api_token", ""),
                        do_spaces_key=st.session_state.get("do_session_spaces_key", ""),
                        do_spaces_secret=st.session_state.get("do_session_spaces_secret", ""),
                        region=_do_region,
                        size_slug=_do_size,
                        droplet_name=_do_droplet_name,
                        droplet_id=_do_droplet_id,
                        bucket_name=_do_domain,
                        volume_name=_do_droplet_name,
                        volume_gb=_do_vol_gb,
                        db_name=_do_droplet_name,
                        domain_name=_do_domain,
                        auth_db=auth_db,
                    )
                    st.session_state["gov_do_last_result"] = _do_res
                    st.rerun()
                except Exception as _do_exc:
                    st.error(f"❌ DigitalOcean action blocked/failed: {sanitize_error_message(_do_exc)}")
        with _db2:
            if DEFAULT_ORCHESTRATOR_SCRIPT.is_file():
                st.download_button(
                    "⬇️ Download Ubuntu Script",
                    data=DEFAULT_ORCHESTRATOR_SCRIPT.read_bytes(),
                    file_name="do_cloud_orchestrator.sh",
                    mime="text/x-shellscript",
                    key="gov_do_download_script_btn",
                    width="stretch",
                )

        _last_do_res = st.session_state.get("gov_do_last_result")
        if isinstance(_last_do_res, dict):
            if _last_do_res.get("ok"):
                st.success(
                    f"✅ `{_last_do_res['action']}` ({'Dry-Run' if _last_do_res['dry_run'] else 'LIVE'}) "
                    f"succeeded in {_last_do_res['elapsed_ms']} ms"
                )
            else:
                st.error(
                    f"❌ `{_last_do_res['action']}` exited with code {_last_do_res['returncode']}"
                )
            st.code(_last_do_res.get("log") or "(no output)", language="text")

        st.divider()
        from web.do_cloud_automation_ui import render_do_full_cloud_automation_panel
        render_do_full_cloud_automation_panel(
            st,
            current_user=current_user,
            do_api_token=str(
                st.session_state.get("do_session_api_token")
                or st.session_state.get("gov_do_api_token")
                or ""
            ),
        )


@st.cache_resource(show_spinner=False)
def _run_startup_self_heal(storage_root_str: str, db_path_str: str) -> Dict[str, Any]:
    """Runs Phase 14 safe local self-healing once per server boot (cached, idempotent, never raises)."""
    try:
        healer = SelfHealingManager(
            base_dir=PROJECT_ROOT,
            storage_root=Path(storage_root_str) if storage_root_str else (PROJECT_ROOT / "storage"),
            db_path=Path(db_path_str) if db_path_str else None,
        )
        report = healer.run_startup_heal(probe_services=False)
        if os.environ.get("LOCALAI_AUTO_DOWNLOAD_MODELS", "0").strip().lower() in ("1", "true", "yes"):
            try:
                bg_dl = download_all_missing_models_background(
                    models_root=PROJECT_ROOT / "models",
                    thread_registry=get_default_thread_registry(),
                )
                report["background_model_download"] = {
                    "started": bg_dl.get("started", False),
                    "thread_id": bg_dl.get("thread_id"),
                    "queued_models": bg_dl.get("queued_models", []),
                }
            except Exception as _sil_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                _rec_inc("web_app", "_run_startup_self_heal_L10964", _sil_exc, severity="debug")
        return report
    except Exception as exc:
        return {
            "healthy": False,
            "elapsed_ms": 0.0,
            "directories": {"status": "warning"},
            "sqlite": {"status": "warning", "integrity": "skipped", "stale_jobs_healed": 0, "warnings": [sanitize_error_message(exc)]},
            "config_warnings": [],
            "dependencies": {"items": [], "missing_required": [], "missing_optional": [], "all_core_ok": True, "fonts": {}},
        }


def _render_predownload_viewer_and_hitl(
    st: Any,
    *,
    file_bytes: bytes,
    filename: str,
    mime: str,
    target_lang: str,
    key_prefix: str,
    pages: Optional[List[Dict[str, Any]]] = None,
    source_pdf_path: Optional[str] = None,
    exact_pdf_mode: bool = False,
    on_accept_rebuild: Optional[Callable[[List[Dict[str, Any]], Dict[str, Any]], None]] = None,
    save_validated_cb: Optional[Callable[[bytes, str], str]] = None,
    edition_of: Optional[Tuple[str, str, Path]] = None,
) -> None:
    """
    Reusable Pre-Download Output Viewer + Human-in-the-Loop (HITL) Prompt Correction panel.
    Lazily renders 1 page at a time for CPU VPS safety and rebuilds the downloadable file
    in-place when the user accepts an AI prompt correction.
    """
    ext = Path(filename or "output.pdf").suffix.lower() or ".pdf"
    doc_stem = Path(filename or "output").stem
    page_state_key = f"{key_prefix}_viewer_pg"
    zoom_state_key = f"{key_prefix}_viewer_dpi"
    hist_state_key = f"{key_prefix}_hitl_hist"
    pending_state_key = f"{key_prefix}_hitl_pending"

    active_pages = pages if pages is not None else extract_editable_pages_from_bytes(file_bytes, filename)
    if hist_state_key not in st.session_state:
        hist_obj = HitlRevisionHistory(max_revisions=10)
        hist_obj.push(active_pages, label="Initial Output")
        st.session_state[hist_state_key] = hist_obj
    hist_obj: HitlRevisionHistory = st.session_state[hist_state_key]

    cur_pg = int(st.session_state.get(page_state_key, 1))
    cur_dpi = int(st.session_state.get(zoom_state_key, 130))

    from web.viewer_helpers import (
        HITL_QUICK_PRESETS,
        ZOOM_LEVELS,
        build_zoomable_page_viewer_html,
        compute_render_dpi_for_zoom,
        resolve_active_hitl_engine_info,
    )
    if zoom_state_key not in st.session_state or int(st.session_state[zoom_state_key]) not in ZOOM_LEVELS:
        st.session_state[zoom_state_key] = 100
    cur_zoom_pct = int(st.session_state[zoom_state_key])
    cur_dpi = compute_render_dpi_for_zoom(cur_zoom_pct)
    try:
        preview = extract_structured_preview(file_bytes, filename, page_number=cur_pg, dpi=cur_dpi)
    except Exception as prev_exc:
        st.error(f"Could not render preview: {sanitize_error_message(prev_exc)}")
        return

    from services.pagination_state import (
        apply_widget_page_change as _pv_apply_pg,
        step_pagination_state as _pv_step_pg,
        sync_pagination_widget_before_render as _pv_sync_pg,
    )
    total_pgs = max(1, int(preview.get("page_count", 1)))
    _pv_valid_pages = list(range(1, total_pgs + 1))
    _pv_pg_widget_key = f"{key_prefix}_pg_num"
    cur_pg = _pv_sync_pg(
        st.session_state,
        logical_key=page_state_key,
        widget_key=_pv_pg_widget_key,
        valid_pages=_pv_valid_pages,
    )

    # Navigation & Zoom bar (single-source-of-truth callbacks — zero snap-back to Page 1)
    nav1, nav2, nav3, nav4, nav5 = st.columns([0.8, 1.3, 0.8, 1.3, 1.5])
    with nav1:
        st.button(
            "◀ Prev",
            key=f"{key_prefix}_prev",
            disabled=(cur_pg <= 1),
            width="stretch",
            on_click=_pv_step_pg,
            kwargs={
                "session_state": st.session_state,
                "logical_key": page_state_key,
                "widget_key": _pv_pg_widget_key,
                "valid_pages": _pv_valid_pages,
                "delta": -1,
            },
        )
    with nav2:
        st.number_input(
            "Page",
            min_value=1,
            max_value=total_pgs,
            step=1,
            label_visibility="collapsed",
            key=_pv_pg_widget_key,
            on_change=_pv_apply_pg,
            kwargs={
                "session_state": st.session_state,
                "logical_key": page_state_key,
                "widget_key": _pv_pg_widget_key,
                "valid_pages": _pv_valid_pages,
            },
        )
    with nav3:
        st.button(
            "Next ▶",
            key=f"{key_prefix}_next",
            disabled=(cur_pg >= total_pgs),
            width="stretch",
            on_click=_pv_step_pg,
            kwargs={
                "session_state": st.session_state,
                "logical_key": page_state_key,
                "widget_key": _pv_pg_widget_key,
                "valid_pages": _pv_valid_pages,
                "delta": 1,
            },
        )
    with nav4:
        if preview.get("kind") == "pdf":
            _dpi_widget_key = f"{key_prefix}_dpi_sel"
            if _dpi_widget_key not in st.session_state or int(st.session_state[_dpi_widget_key]) not in ZOOM_LEVELS:
                st.session_state[_dpi_widget_key] = cur_zoom_pct if cur_zoom_pct in ZOOM_LEVELS else 100

            def _sync_zoom() -> None:
                st.session_state[zoom_state_key] = int(st.session_state.get(_dpi_widget_key, 100))

            st.selectbox(
                "Zoom",
                options=list(ZOOM_LEVELS),
                format_func=lambda z: f"🔍 {z}%",
                label_visibility="collapsed",
                key=_dpi_widget_key,
                on_change=_sync_zoom,
            )
        else:
            st.caption(f"Page **{cur_pg} / {total_pgs}** · `{preview.get('size_kb', 0)} KB`")
    with nav5:
        show_sbs = False
        if preview.get("kind") == "pdf" and source_pdf_path and Path(str(source_pdf_path)).is_file():
            show_sbs = st.checkbox("🔀 Side-by-Side Original", value=False, key=f"{key_prefix}_sbs")
        else:
            st.caption(f"`{filename}` ({preview.get('size_kb', 0)} KB)")

    # Visual Output Viewer Canvas (True Scrollable Visual Zoom: 75%..200%)
    kind = preview.get("kind")
    if kind == "pdf" and preview.get("png_bytes"):
        if show_sbs and source_pdf_path and Path(str(source_pdf_path)).is_file():
            try:
                orig_view = render_pdf_page_preview_png(
                    Path(str(source_pdf_path)).read_bytes(), page_number=cur_pg, dpi=cur_dpi
                )
                sc1, sc2 = st.columns(2)
                with sc1:
                    if orig_view.get("png_bytes"):
                        st.markdown(
                            build_zoomable_page_viewer_html(
                                orig_view["png_bytes"],
                                zoom_pct=cur_zoom_pct,
                                caption=f"Original — Page {cur_pg}",
                            ),
                            unsafe_allow_html=True,
                        )
                with sc2:
                    st.markdown(
                        build_zoomable_page_viewer_html(
                            preview["png_bytes"],
                            zoom_pct=cur_zoom_pct,
                            caption=f"Final Output — Page {cur_pg} / {total_pgs}",
                        ),
                        unsafe_allow_html=True,
                    )
            except Exception:
                st.markdown(
                    build_zoomable_page_viewer_html(
                        preview["png_bytes"],
                        zoom_pct=cur_zoom_pct,
                        caption=f"Final Output — Page {cur_pg} / {total_pgs}",
                    ),
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                build_zoomable_page_viewer_html(
                    preview["png_bytes"],
                    zoom_pct=cur_zoom_pct,
                    caption=f"Final Output — Page {cur_pg} / {total_pgs}",
                ),
                unsafe_allow_html=True,
            )
    elif kind == "image" and preview.get("png_bytes"):
        st.image(preview["png_bytes"], caption=filename, width="stretch")
    elif kind == "xlsx":
        headers = preview.get("headers") or []
        rows = preview.get("rows") or []
        if headers or rows:
            st.caption(f"📊 Excel Preview ({preview.get('total_rows_previewed', len(rows))} row(s) shown)")
            table_rows = [
                {
                    (headers[i] if i < len(headers) and headers[i] else f"Col {i + 1}"): (r[i] if i < len(r) else "")
                    for i in range(max(len(headers), len(r)))
                }
                for r in rows[:60]
            ]
            st.dataframe(table_rows, width="stretch")
        else:
            st.info("Spreadsheet has no previewable rows.")
    elif kind == "html":
        try:
            render_html_iframe(st, preview.get("html", ""), height=480)
        except Exception:
            st.code(preview.get("text_preview", "")[:4000], language="html")
    else:
        img_cnt = int(preview.get("image_count", 0))
        if img_cnt > 0:
            st.caption(f"🖼️ Embedded pictures preserved: **{img_cnt}** · Page {cur_pg}/{total_pgs}")
        st.text_area(
            "Output Preview",
            value=str(preview.get("text_preview") or ""),
            height=280,
            disabled=True,
            label_visibility="collapsed",
            key=f"{key_prefix}_txt_prev_{cur_pg}",
        )

    # Human-in-the-Loop (HITL) Prompt Correction Loop
    st.markdown("##### 💬 Human-in-the-Loop Validation & AI Prompt Correction")
    _ollama_def = st.session_state.get("ai_corr_model") or "qwen2.5:1.5b-instruct"
    _hitl_eng = resolve_active_hitl_engine_info(preferred_ollama_model=_ollama_def)
    st.caption(
        f"**🤖 Active Validation AI:** {_hitl_eng['badge']} · "
        "Pick a 1-click preset or type an instruction below to let the AI fix this page and preview Before/After diffs."
    )

    # 1-Click Quick-Fix Presets (immediately triggers AI validation — zero typing needed)
    _preset_prompt_triggered = ""
    qp_cols = st.columns(len(HITL_QUICK_PRESETS))
    for _qpc, _qp in zip(qp_cols, HITL_QUICK_PRESETS):
        with _qpc:
            if st.button(_qp["label"], width="stretch", key=f"{key_prefix}_qp_{_qp['id']}"):
                _preset_prompt_triggered = _qp["prompt"]

    hitl_prompt = st.text_area(
        "Tell the AI what to fix before downloading",
        placeholder=(
            "Examples: 'Make the Hindi more formal and literary', "
            "'Keep Maurya Empire consistently translated as मौर्य साम्राज्य', "
            "'Fix awkward sentence flow on this page without changing any dates'..."
        ),
        height=78,
        key=f"{key_prefix}_hitl_prompt",
    )
    hcol1, hcol2, hcol3 = st.columns([1.6, 1.4, 1.2])
    with hcol1:
        scope_choice = st.radio(
            "Correction Scope",
            options=["current_page", "all_pages"],
            horizontal=True,
            format_func=lambda s: f"Current Page ({cur_pg})" if s == "current_page" else f"All Pages ({len(active_pages)})",
            label_visibility="collapsed",
            key=f"{key_prefix}_hitl_scope",
        )
    with hcol2:
        run_hitl = st.button(
            "✨ Apply Prompt & Preview Diff",
            type="primary",
            width="stretch",
            key=f"{key_prefix}_hitl_run",
            help="Runs the active AI model on the selected page(s) and displays a Before/After diff for your approval.",
        )
    with hcol3:
        if hist_obj.can_undo:
            if st.button("⏪ Undo Version", width="stretch", key=f"{key_prefix}_hitl_undo"):
                prev_pages = hist_obj.undo()
                if prev_pages is not None:
                    rebuilt_undo = rebuild_validated_output(
                        prev_pages,
                        output_format=ext.lstrip("."),
                        target_lang=target_lang,
                        doc_stem=doc_stem,
                        source_pdf_path=source_pdf_path,
                        exact_pdf_mode=exact_pdf_mode,
                    )
                    st.session_state.pop(pending_state_key, None)
                    if on_accept_rebuild is not None:
                        on_accept_rebuild(prev_pages, rebuilt_undo)
                    st.rerun()

    _effective_prompt = (_preset_prompt_triggered or (hitl_prompt or "")).strip()
    if run_hitl and not _effective_prompt:
        st.warning("Type an instruction in the box above or click one of the 1-click Quick-Fix buttons to run AI validation.")
    elif (run_hitl or bool(_preset_prompt_triggered)) and _effective_prompt:
        target_pns = [cur_pg] if scope_choice == "current_page" else None
        ollama_model = _hitl_eng.get("model") or _ollama_def
        scope_lbl = f"Page {cur_pg}" if scope_choice == "current_page" else f"All {len(active_pages)} pages"
        try:
            with st.status(f"🤖 Validating {scope_lbl} with {_hitl_eng['badge']}...", expanded=True) as _st_hitl:
                st.write(f"1️⃣ Preparing {scope_lbl} text & locking numbers/dates...")
                st.write(f"2️⃣ Calling `{ollama_model}` with prompt: *\"{_effective_prompt[:90]}\"*...")
                hitl_res = apply_hitl_prompt_correction(
                    active_pages,
                    user_prompt=_effective_prompt,
                    page_numbers=target_pns,
                    target_lang=target_lang,
                    model_name=ollama_model,
                )
                st.write(
                    f"3️⃣ Completed via `{hitl_res.get('engine_used', 'local_ollama')}` · "
                    f"Modified **{hitl_res.get('changed_pages', 0)}** page(s). Building Before/After diff..."
                )
                _st_hitl.update(label="✅ AI Validation & Diff Ready — Review Below", state="complete", expanded=False)
            st.session_state[pending_state_key] = {
                "prompt": _effective_prompt,
                "result": hitl_res,
            }
            st.rerun()
        except Exception as hitl_exc:
            st.error(f"Prompt correction failed: {sanitize_error_message(hitl_exc)}")

    pending = st.session_state.get(pending_state_key)
    if pending:
        hres = pending["result"]
        st.info(
            f"🤖 **Proposed AI Correction** (Engine: `{hres.get('engine_used', 'local_ollama')}` · "
            f"Modified pages: **{hres.get('changed_pages', 0)}**)"
        )
        if hres.get("fallback_reason"):
            st.warning(
                f"Local Ollama fallback notice: `{hres['fallback_reason']}` — "
                "Start Ollama (`ollama serve`) or pull a model for full prompt rewriting."
            )
        for d in (hres.get("diffs") or [])[:5]:
            s_badge = "✅ Safety OK" if d.get("safety_valid") else f"⚠️ Safety Warning: {', '.join(d.get('safety_flags', []))}"
            st.caption(
                f"**Page {d['page_number']}** · Readability: **{d['score_before']} → {d['score_after']}/100** "
                f"(`{d['grade_after']}`) · {s_badge}"
            )
            st.markdown(d["diff_html"], unsafe_allow_html=True)

        ac1, ac2 = st.columns(2)
        with ac1:
            if st.button("✅ Accept & Rebuild Final Output", type="primary", width="stretch", key=f"{key_prefix}_hitl_accept"):
                try:
                    new_pages = hres["proposed_pages"]
                    hist_obj.push(new_pages, label=f"Prompt: {pending['prompt'][:40]}")
                    rebuilt = rebuild_validated_output(
                        new_pages,
                        output_format=ext.lstrip("."),
                        target_lang=target_lang,
                        doc_stem=doc_stem,
                        source_pdf_path=source_pdf_path,
                        exact_pdf_mode=exact_pdf_mode,
                        existing_bytes=file_bytes,
                    )
                    st.session_state.pop(pending_state_key, None)
                    if on_accept_rebuild is not None:
                        on_accept_rebuild(new_pages, rebuilt)
                    st.success("✅ Rebuilt final output with your accepted corrections!")
                    st.rerun()
                except Exception as reb_exc:
                    st.error(f"Rebuild failed: {sanitize_error_message(reb_exc)}")
        with ac2:
            if st.button("↩️ Discard & Try Another Prompt", width="stretch", key=f"{key_prefix}_hitl_discard"):
                st.session_state.pop(pending_state_key, None)
                st.rerun()

    # Revision history + Save Validated + Final Download
    if hist_obj.count > 1:
        st.caption("📜 Versions: " + " → ".join(hist_obj.history_labels()))
    dl1, dl2 = st.columns([1.6, 1.4])
    with dl1:
        st.download_button(
            label=f"⬇️ Download Validated Final Copy ({filename})",
            data=file_bytes,
            file_name=filename,
            mime=mime,
            type="primary",
            on_click="ignore",
            width="stretch",
            key=f"{key_prefix}_dl_validated_{filename}_{hist_obj.count}",
        )
    with dl2:
        if save_validated_cb is not None:
            if st.button(
                "💾 Save Validated Copy to Book Library",
                width="stretch",
                key=f"{key_prefix}_save_val",
                help="Permanently stores this reviewed & AI-corrected copy in your Book Library shelf so it stays available for future downloads and audit history.",
            ):
                try:
                    saved_rel = save_validated_cb(file_bytes, filename)
                    st.success(f"✅ Certified validated copy saved to Book Library (`{saved_rel}`).")
                except Exception as sv_exc:
                    st.error(f"Save failed: {sanitize_error_message(sv_exc)}")
    st.caption(
        "ℹ️ **What these two buttons do:** **Download** saves the file directly to your device; "
        "**Save Validated Copy to Book Library** archives this reviewed version permanently in your Book Library shelf."
    )
    if edition_of is not None:
        from services.edition_ui import render_edition_panel

        tenant_id, book_context, storage_dir = edition_of
        render_edition_panel(
            st,
            file_bytes=file_bytes,
            filename=filename,
            tenant_id=tenant_id,
            book_context=sanitize_stem(book_context),
            language=target_lang,
            storage_dir=storage_dir,
            key=key_prefix,
        )


def _pages_list_has_truncation(pages: Optional[Sequence[Dict[str, Any]]]) -> bool:
    """Returns True if `pages` is empty or any page's translated text fails `looks_truncated`."""
    if not pages:
        return True
    for p in pages:
        if not isinstance(p, dict):
            continue
        tr_txt = str(p.get("translated_text") or p.get("edited_text") or p.get("text") or "")
        sr_txt = str(p.get("original_text") or p.get("source_text") or "")
        if looks_truncated(tr_txt, sr_txt or None):
            return True
    return False


def _iso_timestamp(value: Any) -> float:
    """Seconds since 1970 for an ISO time (UTC when it names no zone), 0.0 when it is missing or unreadable."""
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return 0.0
    return (parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)).timestamp()


def resolve_preferred_job_bundle_or_pages(
    *,
    partial_bundle: Optional[Dict[str, Any]],
    session_bundle: Optional[Dict[str, Any]] = None,
    books_root: Optional[Path] = None,
    book_context: str = "",
    doc_stem: str = "",
    target_lang: str = "hin",
    original_filename: str = "document.pdf",
    job_id: str = "",
    draft_path: str = "",
) -> Optional[Dict[str, Any]]:
    """
    Fix 4: Resolves the cleanest available page bundle for rebuilds & Studio/Library exports.
    Whenever `partial_bundle` (or `session_bundle`) has `is_partial_live=True` or any page failing
    `looks_truncated`, prefers the full saved `*_editable.json` on disk when it exists and passes
    `not _pages_list_has_truncation(...)`. When no copy is complete, prefers the open book, then the saved
    one, then the pages of the job, and always logs a runtime incident warning. Saved books of another document
    are never used, and copies of an earlier translation of this one only when nothing else is left.
    """
    import json as _json_pref

    clean_lang = str(target_lang or "hin").strip().lower() or "hin"
    clean_stem = Path(original_filename or doc_stem or "document").stem or "document"
    clean_ctx = str(book_context or clean_stem).strip() or clean_stem

    has_partial_pages = isinstance(partial_bundle, dict) and bool(partial_bundle.get("pages"))
    partial_is_clean_full = (
        has_partial_pages
        and not bool(partial_bundle.get("is_partial_live"))
        and not _pages_list_has_truncation(partial_bundle.get("pages"))
    )
    if partial_is_clean_full:
        return partial_bundle

    session_matches = (
        isinstance(session_bundle, dict)
        and bool(session_bundle.get("pages"))
        and str(session_bundle.get("original_filename") or "").strip().lower() == str(original_filename or "").strip().lower()
        and str(session_bundle.get("target_lang") or "").strip().lower() == clean_lang
    )
    if (
        session_matches
        and not bool(session_bundle.get("is_partial_live"))
        and not _pages_list_has_truncation(session_bundle.get("pages"))
    ):
        return session_bundle

    # Search disk for full `*_editable.json` (prefer explicit draft_path, then `<books_root>/<ctx>/<lang>/`, then rglob)
    disk_candidates: List[Path] = []
    if draft_path:
        dp = Path(str(draft_path))
        if dp.is_file():
            disk_candidates.append(dp)
    if books_root is not None and Path(books_root).is_dir():
        broot = Path(books_root)
        try:
            exact_lg_dir = resolve_within(broot, sanitize_stem(clean_ctx, default="my_book"), clean_lang)
            if exact_lg_dir.is_dir():
                # The document's own draft first, so that many chapters in one book folder cannot crowd it out.
                own = exact_lg_dir / f"{sanitize_stem(clean_stem, default='document')}_{clean_lang}_editable.json"
                if own.is_file() and own not in disk_candidates:
                    disk_candidates.append(own)
                for p in sorted(exact_lg_dir.glob("*_editable.json"), key=lambda x: x.stat().st_mtime, reverse=True):
                    if p not in disk_candidates:
                        disk_candidates.append(p)
        except Exception as _sil_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("web_app", "resolve_preferred_job_bundle_or_pages_L11480", _sil_exc, severity="debug")
        try:
            safe_st = sanitize_stem(doc_stem or clean_stem, default="doc")
            for pat in (f"*{safe_st}*_{clean_lang}_editable.json", f"*{clean_stem}*_{clean_lang}_editable.json", f"*{clean_stem}*_editable.json"):
                matches = sorted(broot.rglob(pat), key=lambda x: x.stat().st_mtime, reverse=True)
                for p in matches[:3]:
                    if p not in disk_candidates:
                        disk_candidates.append(p)
                if len(disk_candidates) >= 4:
                    break
        except Exception as _sil_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("web_app", "resolve_preferred_job_bundle_or_pages_L11491", _sil_exc, severity="debug")

    wanted_name = str(original_filename or "").strip().lower()
    job_started = _iso_timestamp((partial_bundle or {}).get("started_at"))
    fallback_disk_bundle: Optional[Dict[str, Any]] = None
    saved_is_older_run = False
    for cp in disk_candidates[:5]:
        try:
            loaded = _json_pref.loads(cp.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and loaded.get("pages"):
                loaded_lg = str(loaded.get("target_lang") or clean_lang).strip().lower()
                if loaded_lg and loaded_lg != clean_lang and cp.name.endswith("_editable.json") and f"_{clean_lang}_editable.json" not in cp.name:
                    continue
                is_own_draft = bool(draft_path) and cp == Path(str(draft_path))
                loaded_name = str(loaded.get("original_filename") or "").strip().lower()
                if not is_own_draft and wanted_name and loaded_name and loaded_name != wanted_name:
                    continue
                if fallback_disk_bundle is None:
                    fallback_disk_bundle = loaded
                    saved_is_older_run = not is_own_draft and cp.stat().st_mtime < job_started
                if not _pages_list_has_truncation(loaded["pages"]):
                    return loaded
        except Exception:
            continue

    # No copy is complete. The open book comes first and the saved book second: both hold corrections and approvals,
    # which the pages of the job do not have. A copy is passed over when it lacks a page that another one has, or when
    # it has over a tenth fewer translated pages.
    def _is_raw(bundle: Dict[str, Any]) -> bool:
        return bool(bundle.get("is_partial_live") or bundle.get("from_job_pages"))

    def _translated_pages(bundle: Dict[str, Any]) -> int:
        return sum(1 for p in bundle["pages"] if isinstance(p, dict) and not _pages_list_has_truncation([p]))

    def _page_numbers(bundle: Dict[str, Any]) -> set[str]:
        return {str(p.get("page_number") or i) for i, p in enumerate(bundle["pages"], start=1) if isinstance(p, dict)}

    opened = session_bundle if session_matches else None
    opened_job = str((opened or {}).get("job_id") or "")
    opened_is_other_run = bool(job_id and opened_job and opened_job != job_id)
    by_trust = [
        (opened if opened and not _is_raw(opened) else None, opened_is_other_run),
        (fallback_disk_bundle, saved_is_older_run),
        (opened if opened and _is_raw(opened) else None, opened_is_other_run),
        (partial_bundle if has_partial_pages else None, False),
    ]
    copies = [c for c, is_old in by_trust if c is not None and not is_old] or [c for c, _ in by_trust if c is not None]
    if not copies:
        return None
    all_numbers = set().union(*(_page_numbers(c) for c in copies))
    copies = [c for c in copies if _page_numbers(c) == all_numbers] or copies
    most = max(_translated_pages(c) for c in copies)
    chosen_fallback = next(c for c in copies if _translated_pages(c) >= 0.9 * most)

    from services.runtime_incident_store import record_runtime_incident

    if _is_raw(chosen_fallback):
        operation = "partial_or_truncated_pages_fallback"
        problem = (
            f"Falling back to partial/truncated bundle for job={job_id or clean_stem} ({clean_lang}); "
            "no clean full *_editable.json found on disk."
        )
    else:
        operation = "book_has_untranslated_pages"
        problem = (
            f"The best copy for job={job_id or clean_stem} ({clean_lang}) is the corrected book, "
            f"but {len(chosen_fallback['pages']) - _translated_pages(chosen_fallback)} of its pages are blank or cut."
        )
    record_runtime_incident(
        "web_app",
        operation,
        RuntimeError(problem),
        context=f"job_id={job_id},lang={clean_lang},file={original_filename}",
        severity="warning",
    )
    return chosen_fallback


def _record_pdf_state_in_draft(draft_path: str | Path, pdf_result: Dict[str, Any]) -> None:
    """
    Saves which pages of the new PDF lost text into the book's `*_editable.json`, so that the book counts as
    not ready to publish after a restart too, and as ready again once a complete PDF replaces it.
    """
    import json as _json_state

    path = Path(draft_path) if draft_path else None
    if path is None or not path.is_file():
        return
    try:
        draft = _json_state.loads(path.read_text(encoding="utf-8"))
        pages = draft.get("pages") or []
        before = [(p.get("pdf_problem"), p.get("table_problem")) for p in pages]
        has_problem = mark_pdf_problems(pages, pdf_result)
        if before == [(p.get("pdf_problem"), p.get("table_problem")) for p in pages]:
            return
        draft["step_human_polished"] = not has_problem and not open_page_numbers(pages)
        atomic_write_bytes(path, _json_state.dumps(draft, ensure_ascii=False, indent=2).encode("utf-8"))
    except Exception as exc:
        from services.runtime_incident_store import record_runtime_incident

        record_runtime_incident("web_app", "record_pdf_state_in_draft", exc, severity="warning")


def _load_book_approved_glossary(
    storage_root: Optional[Path],
    tenant_id: str,
    book_context: str,
    source_lang: str,
    target_lang: str,
) -> Dict[str, str]:
    """Safely loads tenant-isolated approved glossary terms from SQLite `TerminologyStore`."""
    clean_tenant = str(tenant_id or "").strip()
    if not clean_tenant:
        return {}
    try:
        from services.terminology_store import TerminologyStore
        db_p = (Path(storage_root) if storage_root is not None else (PROJECT_ROOT / "storage")) / "book_terminology.db"
        if not db_p.is_file():
            return {}
        return TerminologyStore(db_p).export_approved_glossary(
            tenant_id=clean_tenant,
            book_context=str(book_context or "default").strip() or "default",
            source_lang=source_lang,
            target_lang=target_lang,
        )
    except Exception as _g_exc:
        from services.runtime_incident_store import record_runtime_incident as _rec_inc
        _rec_inc("web_app", "_load_book_approved_glossary", _g_exc, severity="debug")
        return {}


def render_job_final_pdf_from_pages(
    job: Dict[str, Any],
    pages: List[Dict[str, Any]],
    *,
    target_lang: str,
    tenant_id: str,
    book_title: str = "",
    translate_images: bool = True,
) -> Dict[str, Any]:
    """
    SINGLE shared door for rebuilding a job's final PDF from its saved translated pages
    (Step 4/5 Outcome Hub + My History -> Bring to Book Library). Resolves the original source
    from EVERY known job key (`input_payload_path` for durable jobs, `source_file_path` for
    recovered history rows, `local_file_path`) so both buttons always produce the same
    layout-identical exact copy instead of silently falling back to a plain re-typeset PDF.
    """
    src_path = ""
    for _k in ("input_payload_path", "source_file_path", "local_file_path"):
        _cand = str(job.get(_k) or "")
        if _cand and Path(_cand).is_file():
            src_path = _cand
            break
    orig_fn = str(job.get("original_filename") or (Path(src_path).name if src_path else "document.pdf"))
    stem = Path(orig_fn).stem or "document"
    src_lang = str(job.get("source_lang") or "eng")
    job_book_ctx = str(job.get("book_context") or stem).strip() or stem
    job_glossary: Dict[str, str] = {}
    if tenant_id:
        try:
            from services.terminology_store import TerminologyStore
            cand_dbs = []
            if src_path:
                _sp = Path(src_path).resolve()
                for _par in _sp.parents:
                    if _par.name == "storage":
                        cand_dbs.append(_par / "book_terminology.db")
                        break
            cand_dbs.append(Path.cwd() / "storage" / "book_terminology.db")
            for _cdb in cand_dbs:
                if _cdb.is_file():
                    job_glossary = TerminologyStore(_cdb).export_approved_glossary(
                        tenant_id=str(tenant_id),
                        book_context=job_book_ctx,
                        source_lang=src_lang,
                        target_lang=target_lang,
                    )
                    break
        except Exception as _jg_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_jg
            _rec_jg("web_app", "render_job_final_pdf_from_pages_glossary", _jg_exc, severity="debug")
    if src_path and Path(orig_fn).suffix.lower() not in (".txt", ".md"):
        return build_universal_exact_copy(
            original_filename=orig_fn,
            original_file_bytes=Path(src_path).read_bytes(),
            source_pdf_path=src_path if Path(src_path).suffix.lower() == ".pdf" else None,
            translated_pages=pages,
            source_lang=src_lang,
            target_lang=target_lang,
            doc_stem=stem,
            tenant_id=tenant_id,
            translate_images=bool(translate_images),
            glossary=job_glossary or None,
            book_context=job_book_ctx,
        )
    return render_structured_document(
        pages,
        output_format="pdf",
        target_lang=target_lang,
        source_lang=src_lang,
        doc_stem=stem,
        book_title=(book_title or stem).replace("_", " "),
        source_pdf_path=src_path or None,
    )


def render_app() -> None:
    """Top-level Streamlit entrypoint protected by the Phase 14 startup self-healer & error boundary."""
    settings = load_server_settings()
    try:
        _run_startup_self_heal(
            str(settings.storage_root) if settings.storage_root else "",
            str(settings.auth_db_path),
        )
    except Exception as _sil_exc:
        from services.runtime_incident_store import record_runtime_incident as _rec_inc
        _rec_inc("web_app", "render_app_L11706", _sil_exc, severity="debug")
    try:
        _render_app_core(settings)
    except Exception as exc:
        # Never swallow Streamlit's own control-flow exceptions (st.rerun / st.stop)
        if type(exc).__name__ in ("RerunException", "StopException", "ScriptControlException"):
            raise
        err_id = f"ERR-{uuid.uuid4().hex[:6].upper()}"
        safe_msg = sanitize_error_message(exc)
        st.error(
            f"**Something went wrong while rendering the page.**\n\n"
            f"- **Error ID:** `{err_id}`\n"
            f"- **Details:** {safe_msg}"
        )
        rc1, rc2 = st.columns(2)
        with rc1:
            if st.button("🔄 Retry", key=f"retry_{err_id}"):
                st.rerun()
        with rc2:
            if st.button("🩺 Run Self-Heal", key=f"heal_{err_id}"):
                _run_startup_self_heal.clear()
                _run_startup_self_heal(
                    str(settings.storage_root) if settings.storage_root else "",
                    str(settings.auth_db_path),
                )
                st.rerun()


def _render_app_core(settings: WebServerSettings) -> None:
    """Renders the Phase 6/7/13/14 Universal Multi-Format, Multi-Language, Proofreading & Cloud Advisor UI."""
    storage_manager = _get_cached_storage_manager(str(settings.storage_root) if settings.storage_root else "")
    auth_db = _get_cached_auth_db(str(settings.auth_db_path))
    thread_registry = _get_cached_thread_registry()
    bg_runner = _get_cached_background_job_runner()
    job_coordinator = _get_cached_job_coordinator()
    gov_settings = auth_db.get_system_settings()
    effective_allow_registration = bool(settings.allow_registration and gov_settings.get("allow_registration", True))
    effective_allow_online_ai = bool(gov_settings.get("allow_online_ai", True))
    effective_pii_redaction = bool(gov_settings.get("enable_pii_redaction", True))

    _klingua_favicon = PROJECT_ROOT / "assets" / "klingua_favicon.png"
    _klingua_icon = _klingua_favicon if _klingua_favicon.is_file() else (PROJECT_ROOT / "assets" / "klingua_app_icon.png")
    st.set_page_config(
        page_title="KLINGUA AI",
        page_icon=str(_klingua_icon) if _klingua_icon.is_file() else "📄",
        layout="wide",
    )
    st.markdown(
        """<style>
        :root {
            --klingua-navy: #0F172A;
            --klingua-blue: #2563EB;
            --klingua-cyan: #06B6D4;
            --klingua-emerald: #10B981;
            --klingua-white: #FFFFFF;
        }
        </style>""",
        unsafe_allow_html=True,
    )

    # Inject singleton browser-side auto-reconnect watchdog (polls /_stcore/health)
    try:
        render_html_iframe(st, build_reconnect_watchdog_html(), height=1)
        if st.session_state.pop("_clear_session_cookie_once", False):
            render_html_iframe(st, build_session_cookie_sync_html(action="clear"), height=1)
    except Exception as _sil_exc:
        from services.runtime_incident_store import record_runtime_incident as _rec_inc
        _rec_inc("web_app", "_render_app_core_L11772", _sil_exc, severity="debug")

    _req_cookies: Dict[str, Any] = {}
    try:
        _ctx_obj = getattr(st, "context", None)
        _raw_ck = getattr(_ctx_obj, "cookies", None) if _ctx_obj is not None else None
        if _raw_ck is not None:
            _req_cookies = dict(_raw_ck)
    except Exception:
        _req_cookies = {}

    session_token, _restored_from_cookie = extract_resumable_session_token(
        st.session_state, _req_cookies
    )
    # Priority 2: HMAC-signed F5 query-param fallback when cookies are absent (e.g. HTTP/reverse proxy)
    _url_resume_ok = url_resume_token_enabled()
    if not _url_resume_ok:
        # Server mode: a token in the URL is a leak (history, Referer, proxy logs). Never accept it; strip it.
        try:
            if st.query_params.get("sid"):
                del st.query_params["sid"]
        except Exception as _sil_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("web_app", "_render_app_core_L11794", _sil_exc, severity="debug")
    if not session_token and _url_resume_ok:
        try:
            _qp_sid = st.query_params.get("sid")
            if _qp_sid:
                _sid_str = _qp_sid[0] if isinstance(_qp_sid, list) else str(_qp_sid)
                _restored_st = verify_f5_resume_token(_sid_str)
                if _restored_st:
                    session_token = _restored_st
                    st.session_state["auth_session_token"] = _restored_st
        except Exception as _sil_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("web_app", "_render_app_core_L11805", _sil_exc, severity="debug")
    current_user: Optional[AuthenticatedUser] = auth_db.verify_session(session_token) if session_token else None
    if is_nyayaflow_dedicated_node():
        try:
            _qp_nf_sso = st.query_params.get("nf_sso")
        except (AttributeError, KeyError, TypeError):
            _qp_nf_sso = None
        if _qp_nf_sso:
            from contextlib import suppress as _suppress_qp
            with _suppress_qp(AttributeError, KeyError, TypeError):
                del st.query_params["nf_sso"]
            _sso_str = _qp_nf_sso[0] if isinstance(_qp_nf_sso, list) else str(_qp_nf_sso)
            _sso_claims = verify_nyayaflow_sso_token(
                _sso_str,
                settings.storage_root or (PROJECT_ROOT / "storage"),
            )
            if _sso_claims is not None:
                try:
                    _sso_user = auth_db.upsert_sso_user(
                        username=str(_sso_claims.get("username") or ""),
                        email=str(_sso_claims.get("email") or ""),
                        full_name=str(_sso_claims.get("full_name") or ""),
                        role=str(_sso_claims.get("role") or "member"),
                        tenant_id=str(_sso_claims.get("tenant_id") or ""),
                    )
                    session_token = auth_db.create_session(_sso_user)
                    current_user = _sso_user
                    st.session_state["auth_session_token"] = session_token
                    st.session_state["active_main_tab"] = "nyayaflow"
                    st.session_state.pop("_nf_sso_error", None)
                    _restored_from_cookie = False
                except AuthError as _sso_exc:
                    if current_user is None:
                        st.session_state["_nf_sso_error"] = str(_sso_exc)
            elif current_user is None:
                st.session_state["_nf_sso_error"] = (
                    "Your NyayaFlow single sign-on link expired or is invalid. "
                    "Please reopen from Klingua Studio or sign in below."
                )
    from services.ai_usage_ledger import (
        register_actor_resolver as _register_ai_actor_resolver,
        set_current_ai_actor as _set_ai_actor,
    )
    _set_ai_actor(current_user)
    # Worker threads only carry a TenantJobContext; let them resolve the owning user so paid AI
    # calls made in background jobs are budget-checked and logged against the right person.
    _register_ai_actor_resolver(auth_db.get_active_user)
    if current_user is not None and session_token and _url_resume_ok:
        try:
            if not st.query_params.get("sid"):
                st.query_params["sid"] = issue_f5_resume_token(session_token)
        except Exception as _sil_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("web_app", "_render_app_core_L11857", _sil_exc, severity="debug")
    if current_user is None:
        try:
            if st.query_params.get("sid"):
                del st.query_params["sid"]
        except Exception as _sil_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("web_app", "_render_app_core_L11863", _sil_exc, severity="debug")
        if session_token:
            st.session_state.pop("auth_session_token", None)
            st.session_state.pop("_synced_cookie_token", None)
            if _restored_from_cookie:
                try:
                    render_html_iframe(st, build_session_cookie_sync_html(action="clear"), height=1)
                except Exception as _sil_exc:
                    from services.runtime_incident_store import record_runtime_incident as _rec_inc
                    _rec_inc("web_app", "_render_app_core_L11871", _sil_exc, severity="debug")
        gate_settings = WebServerSettings(
            execution_mode=settings.execution_mode,
            storage_root=settings.storage_root,
            auth_db_path=settings.auth_db_path,
            allow_registration=effective_allow_registration,
            max_upload_mb=int(gov_settings.get("max_upload_mb", settings.max_upload_mb)),
            ocr_dpi=int(gov_settings.get("ocr_dpi", settings.ocr_dpi)),
            ocr_max_workers=settings.ocr_max_workers,
            default_source_lang=settings.default_source_lang,
            default_target_lang=settings.default_target_lang,
        )
        _nf_sso_err = st.session_state.pop("_nf_sso_error", None)
        if _nf_sso_err:
            st.warning(str(_nf_sso_err))
        _render_auth_gate(auth_db, gate_settings)
        return

    if _restored_from_cookie:
        st.session_state["auth_session_token"] = session_token
        if not st.session_state.get("_reconnect_toast_shown"):
            st.session_state["_reconnect_toast_shown"] = True
            try:
                st.toast("✅ Reconnected to server — your session was restored automatically.")
            except Exception as _sil_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                _rec_inc("web_app", "_render_app_core_L11896", _sil_exc, severity="debug")
    if st.session_state.get("_synced_cookie_token") != session_token:
        try:
            render_html_iframe(
                st,
                build_session_cookie_sync_html(action="set", token=session_token),
                height=1,
            )
            st.session_state["_synced_cookie_token"] = session_token
        except Exception as _sil_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("web_app", "_render_app_core_L11906", _sil_exc, severity="debug")

    password_status = auth_db.password_status(current_user.user_id)
    if password_status["must_change"]:
        # A password set by an administrator opens nothing until its owner has replaced it.
        render_forced_password_change(auth_db=auth_db, session_token=session_token)
        return

    is_admin = (current_user.role or "").strip().lower() == "admin"
    bg_runner.set_access_check(auth_db.require_job_access)
    role_modules = auth_db.modules_for_user(current_user.tenant_id, current_user.user_id)

    _klingua_primary = PROJECT_ROOT / "assets" / "klingua_primary_logo.png"
    _klingua_stacked = PROJECT_ROOT / "assets" / "klingua_stacked_logo.png"
    _klingua_badge = PROJECT_ROOT / "assets" / "klingua_circular_badge.png"
    _klingua_app_icon = PROJECT_ROOT / "assets" / "klingua_app_icon.png"
    if _klingua_primary.is_file():
        _hdr_logo, _hdr_meta = st.columns([0.34, 0.66], vertical_alignment="center")
        with _hdr_logo:
            st.image(str(_klingua_primary), width=290)
        with _hdr_meta:
            st.caption(
                "**Translate. Refine. Reconstruct.** · Sequential Page-Wise Pipeline: "
                "**Parse/OCR → Language Conversion → Grammar Check → Formatting & Alignment → Editing Suggestions → Proofread → Publish** "
                f"· User: `{current_user.username}` · Workspace: `{current_user.tenant_id}`"
            )
    else:
        st.title("📄 KLINGUA AI")
        st.caption(
            "Sequential Page-Wise Pipeline: **Parse/OCR → Language Conversion → Grammar Check → Formatting & Alignment → Editing Suggestions → Proofread → Publish** "
            f"· User: `{current_user.username}` · Workspace: `{current_user.tenant_id}`"
        )
    can_submit_job = _render_coordinator_admission_panel(
        current_user=current_user,
        coordinator=job_coordinator,
        bg_runner=bg_runner,
    )
    # Standardization Rule (One-Job = One-Card):
    # Only render `Live Conversion Workflow` for actual translation jobs (`module != "studio_proofread"`)
    # AND only when the user is on the `translate` tab (other tabs use the compact Cross-Tab Dock;
    # Page Editing Studio renders its own dedicated 7-Gate Rework progress card).
    _cur_nav_for_banner = str(
        st.session_state.get("_pending_main_tab")
        or st.session_state.get("active_main_tab")
        or "translate"
    )
    _active_live_bg = [
        _bj for _bj in bg_runner.list_jobs(current_user.tenant_id, include_page_bodies=False, user_id=current_user.user_id)
        if str(_bj.get("status") or "").lower() in ("running", "queued", "pausing", "resuming")
        and not _is_studio_job(_bj)
    ]
    if _active_live_bg and _cur_nav_for_banner == "translate":
        _render_background_conversion_banner(current_user=current_user, bg_runner=bg_runner)

    # Sidebar: KLINGUA AI brand (Stacked Logo + Circular Badge), Account info, Sign Out, Languages, Mode
    with st.sidebar:
        if _klingua_stacked.is_file():
            st.image(str(_klingua_stacked), width=150)
        elif _klingua_app_icon.is_file():
            st.image(str(_klingua_app_icon), width=88)
        if _klingua_badge.is_file():
            _ub1, _ub2 = st.columns([0.24, 0.76], vertical_alignment="center")
            with _ub1:
                st.image(str(_klingua_badge), width=42)
            with _ub2:
                st.markdown(f"**{md_escape(current_user.full_name)}**")
                st.caption(f"`{current_user.email}` · role: `{current_user.role}`")
        else:
            st.subheader(f"👤 {md_escape(current_user.full_name)}")
            st.caption(f"`{current_user.email}` · role: `{current_user.role}`")
        if st.button("Sign Out", key="sidebar_sign_out_btn"):
            auth_db.revoke_session(session_token)
            st.session_state["_clear_session_cookie_once"] = True
            try:
                if st.query_params.get("sid"):
                    del st.query_params["sid"]
            except Exception as _sil_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                _rec_inc("web_app", "_render_app_core_L11983", _sil_exc, severity="debug")
            for key in (
                "auth_session_token",
                "_synced_cookie_token",
                "online_api_key",
                "processed_bundle",
                "multi_bundle",
                "doc_profile",
                "doc_profile_key",
                "last_export_bundle",
                "last_publish_result",
                "last_export_result",
                "word_active_lang",
                "word_active_page",
            ):
                st.session_state.pop(key, None)
            st.rerun()
        if password_status["has_password"]:
            with st.expander("🔑 Change password", expanded=False):
                render_change_password_form(auth_db=auth_db, session_token=session_token)

        st.divider()
        st.header("Pipeline Settings")

        # Live Admin & Governance Control-Plane Status Strip (Vault AI, Spaces, RAM & Policy)
        try:
            from services.runtime_secrets import get_runtime_secrets_service as _get_rts_sb
            _rts_sb = _get_rts_sb()
            _ai_sub_sb = _rts_sb.get_active_ai_subsystem_summary()
            _do_cfg_sb = _rts_sb.get_do_inference_config()
            _spaces_ok_sb = _rts_sb.get_spaces_client() is not None
            _act_prov_sb = str(_ai_sub_sb.get("active_provider") or "human_only")
            from services.runtime_secrets import engine_label as _engine_label
            _ai_lbl_sb = _engine_label(_act_prov_sb, str(_do_cfg_sb.get("polish_model") or ""))
            _st_lbl_sb = "☁️ DO Spaces" if _spaces_ok_sb else "💾 Local Disk"
            _ram_mid_sb = _get_model_memory_manager().active_model_id
            _live_w_sb = []
            try:
                _live_w_sb = list(bg_runner.list_live_job_ids(current_user.tenant_id))
            except Exception:
                _live_w_sb = []
            if _ram_mid_sb:
                _ram_lbl_sb = f"🧠 `{_ram_mid_sb}`"
            elif _live_w_sb:
                _ram_lbl_sb = f"⚡ Active ({len(_live_w_sb)} job)"
            else:
                _ram_lbl_sb = "💤 0 MB Idle"
            st.caption(
                f"**Admin Control Plane:** {_ai_lbl_sb} · {_st_lbl_sb} · {_ram_lbl_sb}"
            )
        except Exception as _sil_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("web_app", "_render_app_core_L12034", _sil_exc, severity="debug")

        lang_items = get_language_dropdown_items()
        code_to_label = {item["code"]: item["label"] for item in lang_items}
        lang_codes = list(code_to_label.keys())

        _doc_prof_cur = st.session_state.get("doc_profile") or {}
        detected_src = _doc_prof_cur.get("detected_source_lang")
        default_src_code = detected_src if detected_src in lang_codes else settings.default_source_lang
        _src_sync_sig = f"{_doc_prof_cur.get('filename', '')}:{detected_src or ''}"
        if (
            detected_src in lang_codes
            and st.session_state.get("_last_synced_doc_source_sig") != _src_sync_sig
        ):
            st.session_state["sidebar_source_lang"] = detected_src
            st.session_state["_last_synced_doc_source_sig"] = _src_sync_sig
        elif st.session_state.get("sidebar_source_lang") not in lang_codes:
            st.session_state["sidebar_source_lang"] = (
                default_src_code if default_src_code in lang_codes else lang_codes[0]
            )
        default_tgt_list = [settings.default_target_lang] if settings.default_target_lang in lang_codes else [lang_codes[1]]

        source_lang = st.selectbox(
            "Source Language (Auto-Detected)",
            options=lang_codes,
            key="sidebar_source_lang",
            format_func=lambda c: code_to_label[c],
        )
        target_langs = st.multiselect(
            "Target Languages (Select 1 or more)",
            options=lang_codes,
            default=default_tgt_list,
            format_func=lambda c: code_to_label[c],
            help="Converts your document sequentially into every selected language in one run.",
        )

        # ---- Phase 16/17: Auto-Detected Recommendation, Lazy Model Selection & Memory Controls ----
        model_mgr = _get_model_memory_manager()
        primary_tgt_preview = target_langs[0] if target_langs else settings.default_target_lang
        doc_page_hint = int((st.session_state.get("doc_profile") or {}).get("page_count") or 1)
        rec_info = model_mgr.detect_and_recommend(
            source_lang,
            primary_tgt_preview,
            page_count=doc_page_hint,
            allow_online_ai=effective_allow_online_ai,
            probe_ollama=True,
            api_key=st.session_state.get("online_api_key", ""),
        )
        model_catalog = list_available_translation_models(
            source_lang,
            primary_tgt_preview,
            allow_online_ai=effective_allow_online_ai,
            probe_ollama=True,
            api_key=st.session_state.get("online_api_key", ""),
            models_root=PROJECT_ROOT / "models",
            active_model_id=model_mgr.active_model_id,
        )
        catalog_by_id = {m["model_id"]: m for m in model_catalog}
        # Always sort Ready / Downloaded models first so users never accidentally pick an uninstalled model
        model_ids = [m["model_id"] for m in sorted(model_catalog, key=lambda x: (0 if x.get("ready") else 1))]
        ready_model_ids = [mid for mid in model_ids if catalog_by_id[mid].get("ready")]
        rec_mid = rec_info.get("recommended_model_id", model_ids[0])
        if rec_mid not in ready_model_ids and ready_model_ids:
            rec_mid = ready_model_ids[0]
        _pend_sel_mid = st.session_state.pop("_pending_selected_translation_model_id", None)
        if _pend_sel_mid in model_ids:
            st.session_state["selected_translation_model_id"] = _pend_sel_mid
            st.session_state["sidebar_auto_select_model"] = False
            st.session_state.pop("_preflight_selected_primary_model", None)
            st.session_state.pop("pf_dialog_primary_model", None)
        _gov_def_mid = st.session_state.get("gov_applied_translation_model") or gov_settings.get("default_translation_model")
        if _gov_def_mid not in ready_model_ids:
            _gov_def_mid = None
        _eff_def_mid = _gov_def_mid if _gov_def_mid in model_ids else rec_mid

        # Consume safe pending model switch queued by 1-click error CTA or Preflight Dialog
        _pend_mid = st.session_state.pop("_pending_translation_model_id", None)
        if _pend_mid and _pend_mid in model_ids:
            st.session_state["selected_translation_model_id"] = _pend_mid
            st.session_state["sidebar_auto_select_model"] = False
            st.session_state.pop("_preflight_selected_primary_model", None)
            st.session_state.pop("pf_dialog_primary_model", None)

        from services.smart_model_selector import (
            is_ephemeral_h100_configured as _is_ephem_h100_cfg,
            select_optimal_model_for_book_and_infra as _smart_sel_model,
        )
        _smart_pick = _smart_sel_model(
            source_lang=source_lang,
            target_lang=primary_tgt_preview,
            model_catalog=model_catalog,
            doc_profile=st.session_state.get("doc_profile"),
            ephemeral_h100_enabled=_is_ephem_h100_cfg(),
        )
        st.session_state.setdefault("sidebar_auto_select_model", True)
        _auto_sel_on = st.toggle(
            "🤖 Auto-Select Model (Book + Server Capacity)",
            key="sidebar_auto_select_model",
            help="Automatically chooses the safest, highest-quality ready model for your uploaded book and server RAM/CPU/GPU capacity.",
        )
        _smart_mid = _smart_pick["selected_model_id"]
        if _smart_mid not in ready_model_ids and ready_model_ids:
            _smart_mid = ready_model_ids[0]
        _book_sig = (
            f"{source_lang}:{primary_tgt_preview}:"
            f"{(st.session_state.get('doc_profile') or {}).get('filename', '')}:"
            f"{(st.session_state.get('doc_profile') or {}).get('page_count', 0)}"
        )
        if _auto_sel_on and _smart_mid in model_ids:
            if st.session_state.get("_last_smart_model_sig") != _book_sig or st.session_state.get("selected_translation_model_id") != _smart_mid:
                st.session_state["selected_translation_model_id"] = _smart_mid
                st.session_state["_last_smart_model_sig"] = _book_sig
        elif st.session_state.get("selected_translation_model_id") not in model_ids:
            st.session_state["selected_translation_model_id"] = (
                _eff_def_mid if _eff_def_mid in model_ids else model_ids[0]
            )

        selected_translation_model_id = st.selectbox(
            "🤖 Translation Model",
            options=model_ids,
            key="selected_translation_model_id",
            disabled=_auto_sel_on,
            format_func=lambda mid: f"{catalog_by_id[mid]['label']} · {catalog_by_id[mid]['status_badge']}",
            help="Turn off Auto-Select above to manually override the model. Ready models are listed first.",
        )
        selected_model_meta = catalog_by_id.get(selected_translation_model_id, model_catalog[0])
        _is_ready_now = bool(selected_model_meta.get("ready"))
        _in_ram_now = (model_mgr.active_model_id == selected_translation_model_id)
        _is_cloud_sel = selected_translation_model_id in ("do_serverless", "online_ai")
        if not _is_ready_now:
            _ram_state_txt = "⚠️ Not Installed on Disk"
        elif _is_cloud_sel:
            _ram_state_txt = "☁️ Cloud API (0 MB Local RAM)"
        elif _in_ram_now:
            _ram_state_txt = "🧠 Loaded in RAM Now"
        else:
            _ram_state_txt = "💾 Ready on Disk (0 MB RAM until Run)"
        with st.container(border=True):
            st.markdown(
                f"**🎯 Active Model In Effect:** `{selected_model_meta['label']}`\n\n"
                f"{_ram_state_txt} · {'🤖 Auto-Selected' if _auto_sel_on else '👤 Manual Override'}"
            )
            st.caption(_smart_pick["reason"] if (_auto_sel_on and _is_ready_now) else selected_model_meta.get("reason", ""))
        if not _is_ready_now:
            st.warning(f"{selected_model_meta['status_badge']}: {selected_model_meta['reason']}")
            if ready_model_ids:
                _best_r_id = ready_model_ids[0]
                _best_r_lbl = catalog_by_id[_best_r_id]["label"]
                if st.button(
                    f"🔄 Switch to Ready Model ({_best_r_lbl})",
                    type="primary",
                    width="stretch",
                    key="sidebar_switch_ready_model_btn",
                ):
                    st.session_state["_pending_selected_translation_model_id"] = _best_r_id
                    st.session_state.pop("_preflight_selected_primary_model", None)
                    st.session_state.pop("pf_dialog_primary_model", None)
                    st.rerun()
            elif selected_model_meta.get("remediation"):
                st.caption(f"Fix: {selected_model_meta['remediation']}")

        # Phase 24: Human-Quality Mode & Tone / Register Profile
        _q_keys = list(TRANSLATION_QUALITY_MODES.keys())
        _sel_q_mode = st.selectbox(
            "✨ Human-Quality Mode",
            options=_q_keys,
            index=_q_keys.index(st.session_state.get("translation_quality_mode", "balanced_1b"))
            if st.session_state.get("translation_quality_mode") in _q_keys else 1,
            key="translation_quality_mode",
            format_func=lambda k: TRANSLATION_QUALITY_MODES[k]["label"],
            help="Studio 100% Human adds a safety-checked Pass-2 Bilingual LLM Humanizer via local Ollama.",
        )
        _t_keys = list(HUMANIZER_TONE_PROFILES.keys())
        st.selectbox(
            "🎭 Tone / Register",
            options=_t_keys,
            index=_t_keys.index(st.session_state.get("humanizer_tone_profile", "natural_book"))
            if st.session_state.get("humanizer_tone_profile") in _t_keys else 0,
            key="humanizer_tone_profile",
            format_func=lambda k: HUMANIZER_TONE_PROFILES[k]["label"],
            help="Controls literary, formal legal, business, or conversational register during polishing.",
        )
        st.caption(TRANSLATION_QUALITY_MODES[_sel_q_mode]["description"])

        mc_load, mc_unload = st.columns([1.6, 1.0])
        with mc_load:
            if st.button("🧠 Load & Test Model", key="smoke_test_model_btn"):
                if not target_langs or source_lang == primary_tgt_preview:
                    st.warning("Select a target language different from the source language to test.")
                else:
                    try:
                        test_tr = _resolve_selected_translator(
                            selected_translation_model_id,
                            api_key=st.session_state.get("online_api_key", ""),
                        )
                        res_smoke = smoke_test_translator(test_tr, source_lang, primary_tgt_preview)
                        if res_smoke["ok"]:
                            st.success(
                                f"✅ **{res_smoke['engine']}** ({res_smoke['elapsed_ms']} ms)\n\n"
                                f"`{res_smoke['source_text']}` → **{res_smoke['translated_text']}**"
                            )
                        else:
                            st.error(
                                f"❌ **{res_smoke['engine']}** failed verification:\n\n{res_smoke['error']}"
                            )
                    except Exception as smoke_exc:
                        st.error(f"❌ Model load/test failed: {sanitize_error_message(smoke_exc)}")
        with mc_unload:
            if st.button(
                "🧹 Unload",
                key="unload_model_btn",
                disabled=(model_mgr.active_model_id is None),
                help="Unload the active translation model from RAM/VRAM.",
            ):
                model_mgr.unload_active_model()
                st.info("Translation model unloaded from memory.")
                st.rerun()

        if st.button(
            "📖 Run Human-Quality Book AI Test",
            key="book_human_quality_test_btn",
            width="stretch",
            help="Translates a multi-paragraph literary book excerpt (idioms, dialogue, dates) through Pass 1 + Pass 2 Humanizer and grades fluency (0-100).",
        ):
            if not target_langs or source_lang == primary_tgt_preview:
                st.warning("Select a target language different from the source language to run the Book AI Test.")
            else:
                try:
                    bench_tr = _resolve_selected_translator(
                        selected_translation_model_id,
                        api_key=st.session_state.get("online_api_key", ""),
                        quality_mode=str(st.session_state.get("translation_quality_mode", "balanced_1b")),
                    )
                    llm_h = check_local_llm_health(timeout=1.0)
                    h_models = llm_h.get("models") or []
                    h_mod = h_models[0] if h_models else "qwen2.5:3b-instruct"
                    _do_hum_ready = False
                    try:
                        from services.runtime_secrets import get_runtime_secrets_service as _get_rts_bench
                        _do_bcfg = _get_rts_bench().get_do_inference_config()
                        _do_hum_ready = bool(_do_bcfg.get("configured") and _do_bcfg.get("api_key"))
                    except Exception:
                        _do_hum_ready = False
                    use_hum = bool(
                        st.session_state.get("translation_quality_mode") == "studio_human"
                        and (llm_h.get("available") or _do_hum_ready)
                    )
                    b_res = run_human_quality_book_benchmark(
                        bench_tr,
                        source_lang=source_lang,
                        target_lang=primary_tgt_preview,
                        tone_profile=str(st.session_state.get("humanizer_tone_profile", "natural_book")),
                        enable_humanizer=use_hum,
                        humanizer_model=h_mod,
                    )
                    if b_res["passed"]:
                        st.success(f"✅ {b_res['verdict']} ({b_res['elapsed_ms']} ms)")
                    else:
                        st.warning(f"⚠️ {b_res['verdict']} ({b_res['elapsed_ms']} ms)")
                    with st.expander("📖 Book AI Test Output (Pass 1 vs Humanized)", expanded=True):
                        st.markdown(f"**Pass-1 Fluency:** `{b_res['pass1_fluency_score']}/100` · **Final Fluency:** `{b_res['pass2_fluency_score']}/100` · **Numbers Preserved:** `{b_res['numbers_preserved']}`")
                        st.markdown("**Pass-1 Neural Draft:**")
                        st.write(b_res["pass1_draft"])
                        if b_res["used_humanizer"]:
                            st.markdown("**Pass-2 Human-Polished Book Output:**")
                            st.write(b_res["pass2_humanized"])
                except Exception as bench_exc:
                    st.error(f"❌ Book AI Test failed: {sanitize_error_message(bench_exc)}")

        profile_keys = sorted(VALID_DOMAIN_PROFILES)
        _profile_labels = {
            "general": "General Book / Academic",
            "stem": "Science / Chemistry / Math (STEM)",
            "hospitality": "Hospitality / Hotel Management",
        }
        domain_profile = st.selectbox(
            "Book Domain Profile",
            options=profile_keys,
            index=profile_keys.index(DEFAULT_DOMAIN_PROFILE) if DEFAULT_DOMAIN_PROFILE in profile_keys else 0,
            format_func=lambda k: _profile_labels.get(k, k),
        )

        speed_mode_keys = list(SPEED_MODE_CONFIGS.keys())
        default_speed_idx = speed_mode_keys.index("balanced") if "balanced" in speed_mode_keys else 0
        speed_mode = st.selectbox(
            "⚡ Conversion Speed Mode",
            options=speed_mode_keys,
            index=default_speed_idx,
            key="speed_mode",
            format_func=lambda k: SPEED_MODE_CONFIGS.get(k, {}).get("label", str(k)),
            help="Controls deterministic decoding (beam width), digital fast-path routing, and token batching.",
        )
        _sm_cfg = SPEED_MODE_CONFIGS.get(speed_mode) or SPEED_MODE_CONFIGS.get("balanced") or {}
        st.caption(
            f"Deterministic · `num_beams={_sm_cfg.get('num_beams', 2)}` · "
            f"`token_budget={_sm_cfg.get('token_budget', 1536)}` · "
            f"{'Digital Fast Path ON' if _sm_cfg.get('digital_fast_path', True) else 'Full OCR'}"
        )
        enable_fft_cleanup = st.toggle(
            "🌊 Spectral Scan Cleanup (FFT Deskew & Deshadow)",
            value=True,
            key="enable_fft_cleanup",
            help=(
                "Runs fast 2D Fourier deskew, book-spine shadow flattening, and halftone denoising "
                "ONLY on scanned pages / camera photos (0 ms overhead on native digital PDFs)."
            ),
        )

        preferred_output_format = st.selectbox(
            "📤 Preferred Output Format",
            options=["same_as_input", "pdf", "docx", "xlsx", "html", "txt", "md"],
            index=0,
            key="preferred_output_format",
            format_func=lambda f: {
                "same_as_input": "📎 Same as Input (Exact Layout & Pictures)",
                "pdf": "📄 PDF (.pdf — Indented & HarfBuzz Shaped)",
                "docx": "📝 Word Document (.docx — Editable + Pictures)",
                "xlsx": "📊 Excel Workbook (.xlsx — Paragraph Table)",
                "html": "🌐 Web Page (.html — Responsive + Pictures)",
                "txt": "📃 Plain Text (.txt, UTF-8)",
                "md": "🧾 Markdown (.md)",
            }[f],
            help="Choose 'Same as Input' for exact layout/picture cloning, or pick any target format (DOCX, PDF, Excel, HTML, TXT, MD).",
        )

        literary_polish_mode = st.selectbox(
            "🏆 Human-Grade Publishing Quality",
            options=["publisher_transcreation", "smart_flagged", "all_pages", "off"],
            index=0,
            key="literary_polish_mode",
            format_func=lambda m: {
                "publisher_transcreation": "🏆 Publisher Human-Translated (100% Frontier Literary — Best for ChatGPT/Client)",
                "smart_flagged": "🏆 Smart Literary Polish (Auto-Rewrite Flagged Pages <88 — Fast)",
                "all_pages": "✨ Full Book Literary Rewrite (Every Page)",
                "off": "⚡ Fast Draft (OCR Cleanup + Book Bible + Quality Score Only)",
            }[m],
            help="Publisher Human-Translated translates every page with cloud AI, proofreads it, and redoes pages with a stronger model, weakest first, all within a fixed cost limit.",
        )
        if literary_polish_mode in ("publisher_transcreation", "all_pages", "smart_flagged"):
            st.selectbox(
                "✍️ Stronger Model for the Weakest Pages",
                options=list(FRONTIER_LITERARY_MODELS),
                index=0,
                key="sidebar_frontier_literary_model",
                format_func=lambda mid: LITERARY_MODEL_LABELS.get(mid, mid),
                help=(
                    "Publisher Human-Translated uses a low-cost model for every page and this one for the weakest "
                    "pages and then for more pages, as far as the cost limit allows. Studio AI rework uses it too."
                ),
            )
        if literary_polish_mode == "publisher_transcreation":
            st.caption(
                f"AI cost limit: ₹{MAX_INR_PER_400_PAGES:.0f} per 400 pages for each language. "
                "PDF and image books are translated by cloud AI, unless you choose the H100 batch when you start."
            )

        translate_images = st.toggle(
            "🖼️ Translate Text Inside Diagrams & Pictures",
            value=True,
            key="translate_images",
            help=(
                "Runs sparse-text OCR on embedded diagrams, flowcharts, and labeled figures "
                "inside PDF/DOCX/PPTX/XLSX/EPUB/PNG files and re-renders translated labels in-place "
                "while preserving arrows, colors, and pure photos automatically."
            ),
        )

        # Phase 22: Seamless CPU -> GPU Hardware Switcher
        _cur_dev_env = (os.environ.get("LOCALAI_DEVICE") or "auto").strip().lower()
        _dev_opts = ["auto", "cpu", "cuda", "mps"]
        _dev_idx = _dev_opts.index(_cur_dev_env) if _cur_dev_env in _dev_opts else 0
        chosen_compute_device = st.selectbox(
            "⚡ Compute Hardware (CPU / GPU)",
            options=_dev_opts,
            index=_dev_idx,
            key="sidebar_compute_device",
            format_func=lambda d: {
                "auto": "🤖 Auto (Use GPU if present, else CPU)",
                "cpu": "🖥️ CPU Only (VPS Safe · FP32)",
                "cuda": "🚀 NVIDIA CUDA GPU (BF16/FP16 · Fast + Beams=4)",
                "mps": "🍎 Apple Silicon GPU (MPS)",
            }[d],
            help="Automatically scales precision (BF16/FP16), batch size, and beam width (num_beams=4) when switched to a GPU host.",
        )
        os.environ["LOCALAI_DEVICE"] = chosen_compute_device
        _hw_prof_sb = detect_hardware_profile(device_override=chosen_compute_device)
        st.caption(
            f"{_hw_prof_sb['status_badge']} · "
            f"Batch `{_hw_prof_sb['recommended_batch_size']}` · Beams `{_hw_prof_sb['recommended_num_beams']}`"
        )

        st.divider()
        mode_options = ["offline", "online"] if effective_allow_online_ai else ["offline"]
        mode_choice = st.radio(
            "Grammar & Proofreading Mode",
            options=mode_options,
            index=0,
            format_func=lambda m: "Offline (100% Local — Fast & Private)" if m == "offline" else "Online (Optional AI Grammar Polish)",
        )
        if not effective_allow_online_ai:
            st.caption("Online Cloud AI is disabled by your administrator. Offline local processing is active.")

        provider_name = "openai"
        model_name = ""
        redaction_enabled = effective_pii_redaction
        st.caption(
            "🛡️ PII Redaction: **ON** (Admin)" if effective_pii_redaction else "⚪ PII Redaction: **OFF** (Admin)"
        )

        needs_sidebar_online_key = (
            mode_choice == "online"
            or selected_translation_model_id == "online_ai"
            or selected_translation_model_id.startswith("online:")
        ) and effective_allow_online_ai
        if needs_sidebar_online_key:
            st.warning("Online AI sends document text to your chosen provider. Keep PII redaction enabled.")
            provider_name = st.selectbox("AI Provider", options=list(_SERVER_ONLINE_PROVIDERS), index=0)
            model_name = st.text_input("Model Name (optional)", value="", placeholder="e.g. gpt-4o-mini")
            redaction_enabled = st.checkbox("Redact PII before sending", value=effective_pii_redaction)
            st.text_input(
                "Provider API Key",
                type="password",
                key="online_api_key",
                help="Kept strictly in browser session memory; never written to disk, SQLite, or logs.",
            )
            if st.session_state.get("online_api_key"):
                # A callback runs before the key field is drawn again, so it may change the field's value.
                st.button(
                    "Clear API Key from Session",
                    key="sidebar_clear_api_key_btn",
                    on_click=lambda: st.session_state.update(online_api_key=""),
                )
        else:
            st.info("100% Offline mode: Parse/OCR, IndicTrans2 translation, grammar check, alignment, and editing suggestions run locally.")

        # Admin-only quick OS monitor toggle in sidebar (hidden completely from normal users)
        show_sys_monitor = False
        if is_admin:
            st.divider()
            st.header("Admin System Quick View")
            show_sys_monitor = st.toggle("📊 Monitor OS CPU / Memory", value=False, key="show_os_monitor")

    if is_admin and show_sys_monitor:
        with st.container(border=True):
            hdr_c1, hdr_c2 = st.columns([4, 1])
            with hdr_c1:
                st.subheader("📊 Live OS CPU / Memory / Disk Monitor")
            with hdr_c2:
                if st.button("🔄 Refresh", key="refresh_os_metrics"):
                    st.rerun()
            m = get_os_performance_metrics(storage_path=settings.storage_root)
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("CPU Usage", f"{m['cpu_percent']}%", f"{m['cpu_count']} cores · load {m['load_avg_1m']}")
            mc2.metric("System RAM", f"{m['ram_percent']}%", f"{m['ram_used_gb']} / {m['ram_total_gb']} GB")
            mc3.metric("App Memory (RSS)", f"{m['process_rss_mb']} MB", m["os_name"])
            mc4.metric("Disk Free", f"{m['disk_free_gb']} GB", f"{m['disk_percent']}% used")

    nyayaflow_enabled = "nyayaflow" in role_modules and is_module_enabled(
        auth_db,
        NYAYAFLOW_MODULE_KEY,
        tenant_id=current_user.tenant_id,
        default_enabled=True,
    )
    from services.nyayaflow_fleet_controller import is_remote_nyayaflow_bridge_active as _nf_is_separate_server

    nyayaflow_sends = nyayaflow_enabled and not _nf_is_separate_server()
    invoiceflow_enabled = "invoiceflow" in role_modules and is_module_enabled(
        auth_db,
        INVOICEFLOW_MODULE_KEY,
        tenant_id=current_user.tenant_id,
        default_enabled=True,
    )
    ai_corr_studio_enabled = "ai_corr" in role_modules and is_module_enabled(
        auth_db,
        AI_CORRECTION_STUDIO_MODULE_KEY,
        tenant_id=current_user.tenant_id,
        default_enabled=True,
    )

    tab_defs: List[Tuple[str, str]] = [
        ("translate", "📖 Translate & Convert"),
        ("word", "📝 Page Editing Studio"),
    ]
    if ai_corr_studio_enabled:
        tab_defs.append(("ai_corr", "🤖 AI Correction & Editorial Studio"))
    if nyayaflow_enabled:
        tab_defs.append(("nyayaflow", "⚖️ NyayaFlow AI"))
    if invoiceflow_enabled:
        tab_defs.append(("invoiceflow", "🧾 InvoiceFlow AI"))
    tab_defs.extend([
        ("books", "📚 Book Library"),
        ("history", "🕘 My History"),
    ])
    # A tab that is not listed here is never rendered, whatever the URL or session state asks for.
    tab_defs = [(k, lbl) for k, lbl in tab_defs if k in role_modules]
    if is_admin:
        tab_defs.extend([
            ("threads", "🧵 Threads & System Monitor"),
            ("gov", "🛡️ Admin Governance"),
        ])

    if not tab_defs:
        st.info("Your role has no modules available right now. Ask an administrator.")
        return
    valid_tab_keys = [k for k, _ in tab_defs]
    tab_label_map = {k: lbl for k, lbl in tab_defs}
    _url_nav = read_url_nav_filters(st.query_params, valid_tab_keys)
    if (
        "active_main_tab" not in st.session_state
        and "_pending_main_tab" not in st.session_state
        and _url_nav.get("tab") in valid_tab_keys
    ):
        st.session_state["active_main_tab"] = _url_nav["tab"]

    active_main_tab, _nav_notice = consume_pending_tab_navigation(
        st.session_state,
        valid_tab_keys,
        default_tab=(
            "nyayaflow"
            if os.environ.get("LOCALAI_NODE_ROLE") == "nyayaflow_dedicated" and "nyayaflow" in valid_tab_keys
            else "translate"
        ),
    )

    active_main_tab = st.radio(
        "Workspace Navigation",
        options=valid_tab_keys,
        format_func=lambda k: tab_label_map[k],
        horizontal=True,
        key="active_main_tab",
        label_visibility="collapsed",
    )
    write_url_nav_filters(st.query_params, tab=active_main_tab)
    if active_main_tab != "history":
        st.session_state.pop("history_focus_book", None)

    if _nav_notice is not None:
        _n_lvl, _n_msg = _nav_notice
        if _n_lvl == "warning":
            st.warning(_n_msg)
        elif _n_lvl == "info":
            st.info(_n_msg)
        else:
            st.success(_n_msg)

    # Guided Outcome Journey — Single Unified Top Control (Zero Duplicate Banners / Zero 4-vs-5 Step Clashes)
    _durable_store = getattr(bg_runner, "durable_store", None)

    def _dock_pause_job(target_jid: str) -> None:
        paused = bg_runner.pause_job(current_user.tenant_id, target_jid, user_id=current_user.user_id)
        if not paused and _durable_store is not None:
            _durable_store.force_pause_job(
                target_jid,
                user_id=current_user.user_id,
                tenant_id=current_user.tenant_id,
                reason="Paused by user",
            )

    def _dock_stop_job(target_jid: str) -> None:
        _cur_snap = bg_runner.get_job(
            current_user.tenant_id, target_jid, user_id=current_user.user_id, include_page_bodies=False
        )
        if _cur_snap and _cur_snap.get("status") == "stopping":
            bg_runner.force_release_stopping_job(
                current_user.tenant_id, target_jid, user_id=current_user.user_id, model_mgr=model_mgr
            )
        else:
            bg_runner.cancel_job(current_user.tenant_id, target_jid, user_id=current_user.user_id)
        if _durable_store is not None:
            _durable_store.force_stop_job(
                target_jid,
                user_id=current_user.user_id,
                tenant_id=current_user.tenant_id,
                reason="Stopped by user",
            )
        if st.session_state.get("active_journey_job_id") == target_jid:
            st.session_state.pop("active_journey_job_id", None)

    def _start_h100_batch(batch: BookBatch, job_ctx: TenantJobContext) -> str:
        batch.remember_job(job_ctx.job_id)
        return bg_runner.start_job(
            tenant_id=current_user.tenant_id,
            user_id=current_user.user_id,
            job_id=job_ctx.job_id,
            original_filename=batch.books[0].filename,
            source_lang=batch.source_lang,
            target_langs=batch.languages,
            book_context=sanitize_stem(Path(batch.books[0].filename).stem),
            runner_fn=run_h100_book_batch,
            runner_kwargs={
                "batch": batch,
                "ctx": job_ctx,
                "storage_manager": storage_manager,
                "settings": settings,
                "auth_db": auth_db,
                "domain_profile": domain_profile,
                "preferred_output_format": preferred_output_format,
                "translate_images": bool(translate_images),
                "literary_polish_mode": "publisher_transcreation",
                "frontier_literary_model": str(st.session_state.get("sidebar_frontier_literary_model") or ""),
            },
            thread_registry=thread_registry,
            auth_db=auth_db,
            job_coordinator=job_coordinator,
            module="translator",
            job_type=H100_BATCH_JOB_TYPE,
            queue_if_busy=True,
        )

    def _respawn_or_resume_job(target_jid: str, *, fallback_mode: str = "") -> bool:
        """
        Resumes a live paused thread OR spawns a real new background worker from
        persisted input bytes. Never leaves a job in a ghost `RESUMING` state with 0 threads.
        """
        if bg_runner.resume_job(current_user.tenant_id, target_jid, user_id=current_user.user_id):
            st.session_state["active_journey_job_id"] = target_jid
            st.session_state["active_bg_job_id"] = target_jid
            return True
        if _durable_store is None:
            return False
        row = _durable_store.get_job(
            job_id=target_jid,
            user_id=current_user.user_id,
            tenant_id=current_user.tenant_id,
        )
        if row is None:
            return False
        try:
            auth_db.require_job_access(
                current_user.tenant_id, current_user.user_id, str(row.get("module") or "translator")
            )
        except AuthError as err:
            st.warning(sanitize_error_message(err))
            return False
        if str(row.get("job_type") or "") == H100_BATCH_JOB_TYPE:
            ctx_batch = auth_db.mint_verified_context_for_session(session_token)
            batch_again = BookBatch.of_job(h100_batches_root(storage_manager, ctx_batch), target_jid)
            if batch_again is None or bg_runner.has_live_worker(current_user.tenant_id, target_jid):
                return False
            _start_h100_batch(batch_again, ctx_batch.with_job(target_jid))
            st.session_state["active_journey_job_id"] = target_jid
            st.session_state["active_bg_job_id"] = target_jid
            return True
        orig_fn_r = str(row.get("original_filename") or "document.pdf")
        resolved_input_bytes: Optional[bytes] = None
        in_path_raw = str(row.get("input_payload_path") or "").strip()
        if in_path_raw:
            try:
                p_in = Path(in_path_raw).resolve()
                if _durable_store.artifacts_root.resolve() in p_in.parents and p_in.is_file():
                    resolved_input_bytes = p_in.read_bytes()
            except Exception:
                resolved_input_bytes = None

        # Fallback 1: Look up the exact original source book in BookLineageStore (`books/source/`)
        if resolved_input_bytes is None:
            try:
                from services.book_lineage_store import get_book_lineage_store as _get_lin_respawn
                _lin_sbs = _get_lin_respawn().list_source_books(current_user.tenant_id, limit=200)
                _match_sb = next(
                    (
                        sb for sb in _lin_sbs
                        if str(sb.get("original_filename") or "").strip().lower() == orig_fn_r.strip().lower()
                        or Path(str(sb.get("original_filename") or "")).stem.lower() == Path(orig_fn_r).stem.lower()
                    ),
                    None,
                )
                if _match_sb and _match_sb.get("stored_path"):
                    _sp_p = Path(str(_match_sb["stored_path"])).resolve()
                    if _sp_p.is_file():
                        resolved_input_bytes = _sp_p.read_bytes()
            except Exception:
                resolved_input_bytes = None

        # Fallback 2: Look up uploaded file inside tenant storage (`uploads/` or `books/source/`)
        if resolved_input_bytes is None:
            try:
                _ctx_lk = auth_db.mint_verified_context_for_session(session_token)
                _t_root = storage_manager.get_tenant_root(_ctx_lk)
                _stem_lk = Path(orig_fn_r).stem
                for _sub_dir in ("uploads", "books"):
                    _sd = _t_root / _sub_dir
                    if _sd.is_dir():
                        _cands = sorted(
                            (p for p in _sd.rglob(f"*{_stem_lk}*{Path(orig_fn_r).suffix}") if p.is_file()),
                            key=lambda p: p.stat().st_mtime,
                            reverse=True,
                        )
                        if _cands:
                            resolved_input_bytes = _cands[0].read_bytes()
                            break
            except Exception:
                resolved_input_bytes = None

        _respawn_err_detail = ""
        if resolved_input_bytes:
            try:
                ctx_respawn = auth_db.mint_verified_context_for_session(session_token)
                ckpt_r = dict(row.get("checkpoint_data") or {})
                src_l = str(ckpt_r.get("source_lang") or row.get("source_lang") or source_lang or "eng")
                tgt_ls = list(ckpt_r.get("target_langs") or ([row.get("target_lang")] if row.get("target_lang") else target_langs) or ["hin"])
                bk_ctx = str(ckpt_r.get("book_context") or Path(orig_fn_r).stem)
                _safe_max_w = int(st.session_state.get("translate_convert_max_workers") or 2)
                # Hydrate already-completed pages from prior checkpoint / PageQueueStore / disk drafts
                # so Retry From Failed Point skips Pages 1..N and resumes directly at Failed Page N+1!
                _precomp_by_lang: Dict[str, Dict[int, str]] = {}
                _ckpt_pages_map = ckpt_r.get("completed_pages_by_lang")
                if isinstance(_ckpt_pages_map, dict):
                    for _clg, _cmap in _ckpt_pages_map.items():
                        if isinstance(_cmap, dict):
                            _clg_s = str(_clg).strip().lower()
                            _clean_ck_lg: Dict[int, str] = {}
                            for _k, _v in _cmap.items():
                                _v_tr = str(_v.get("translated_text") or "").strip() if isinstance(_v, dict) else str(_v or "").strip()
                                _v_sr = str(_v.get("original_text") or "").strip() if isinstance(_v, dict) else ""
                                _v_tr = without_added_ellipsis(_v_tr, _v_sr)
                                if (
                                    _v_tr
                                    and _text_matches_target_script(_v_tr, _clg_s)
                                    and not looks_truncated(_v_tr, _v_sr or None)
                                ):
                                    _clean_ck_lg[int(_k)] = _v_tr
                            if _clean_ck_lg:
                                _precomp_by_lang[_clg_s] = _clean_ck_lg
                for _lg_p in tgt_ls:
                    _lg_key = str(_lg_p).strip().lower()
                    _lang_map = dict(_precomp_by_lang.get(_lg_key) or {})
                    if not _lang_map:
                        try:
                            _pb = bg_runner.get_partial_editor_bundle(
                                current_user.tenant_id,
                                target_jid,
                                target_lang=_lg_key,
                                user_id=current_user.user_id,
                            )
                            if isinstance(_pb, dict):
                                for _pp in (_pb.get("pages") or []):
                                    _ppn = int(_pp.get("page_number") or 0)
                                    _ptx = str(_pp.get("translated_text") or "").strip()
                                    _psr = str(_pp.get("original_text") or "").strip()
                                    _ptx = without_added_ellipsis(_ptx, _psr)
                                    if (
                                        _ppn > 0
                                        and _ptx
                                        and _text_matches_target_script(_ptx, _lg_key)
                                        and not looks_truncated(_ptx, _psr or None)
                                    ):
                                        _lang_map[_ppn] = _ptx
                        except Exception as _sil_exc:
                            from services.runtime_incident_store import record_runtime_incident as _rec_inc
                            _rec_inc("web_app", "_respawn_or_resume_job_L12777", _sil_exc, severity="debug")
                    if not _lang_map:
                        # Also hydrate completed languages from saved `books/<bk_ctx>/<lg>/*_<lg>_editable.json`
                        try:
                            import json as _json_pre
                            _ctx_pre = auth_db.mint_verified_context_for_session(session_token)
                            _lg_dir_pre = resolve_within(
                                storage_manager.get_tenant_root(_ctx_pre),
                                "books",
                                sanitize_stem(bk_ctx, default="my_book"),
                                _lg_key,
                            )
                            if _lg_dir_pre.is_dir():
                                for _ej_pre in sorted(_lg_dir_pre.glob("*_editable.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:2]:
                                    _dj_pre = _json_pre.loads(_ej_pre.read_text(encoding="utf-8"))
                                    for _pp in ((_dj_pre.get("pages") or []) if isinstance(_dj_pre, dict) else []):
                                        _ppn = int(_pp.get("page_number") or 0)
                                        _ptx = str(_pp.get("translated_text") or "").strip()
                                        _psr = str(_pp.get("original_text") or "").strip()
                                        _ptx = without_added_ellipsis(_ptx, _psr)
                                        if (
                                            _ppn > 0
                                            and _ptx
                                            and _text_matches_target_script(_ptx, _lg_key)
                                            and not looks_truncated(_ptx, _psr or None)
                                        ):
                                            _lang_map[_ppn] = _ptx
                                    if _lang_map:
                                        break
                        except Exception as _sil_exc:
                            from services.runtime_incident_store import record_runtime_incident as _rec_inc
                            _rec_inc("web_app", "_respawn_or_resume_job_L12807", _sil_exc, severity="debug")
                    if not _lang_map and _lg_key == str(tgt_ls[0]).strip().lower():
                        # Fallback: scan PageQueueStore spillover on disk for target_jid directly
                        try:
                            _upper_scan = max(int(row.get("completed_units") or 0), int(row.get("total_units") or 0), 500)
                            for _pn_s in range(1, min(_upper_scan, 2000) + 1):
                                _dp = bg_runner._page_store.load_page(current_user.tenant_id, target_jid, _pn_s)
                                if isinstance(_dp, dict):
                                    _dtx = str(_dp.get("translated_text") or "").strip()
                                    _dsr = str(_dp.get("original_text") or "").strip()
                                    _dtx = without_added_ellipsis(_dtx, _dsr)
                                    if (
                                        _dtx
                                        and _text_matches_target_script(_dtx, _lg_key)
                                        and not looks_truncated(_dtx, _dsr or None)
                                    ):
                                        _lang_map[_pn_s] = _dtx
                        except Exception as _sil_exc:
                            from services.runtime_incident_store import record_runtime_incident as _rec_inc
                            _rec_inc("web_app", "_respawn_or_resume_job_L12825", _sil_exc, severity="debug")
                    if _lang_map:
                        _precomp_by_lang[_lg_key] = _lang_map
                # Resume in-place on the SAME `target_jid` when no live worker is attached,
                # preserving `one-job-one-card` in My History and DurableJobStore!
                _reuse_same_id = not bg_runner.has_live_worker(current_user.tenant_id, target_jid)
                if _reuse_same_id:
                    ctx_respawn = ctx_respawn.with_job(target_jid)
                _resumed_mid = str(
                    ckpt_r.get("selected_model_id")
                    or st.session_state.get("selected_translation_model_id")
                    or "indictrans2"
                )
                _warm_tr_respawn = _resolve_selected_translator(
                    _resumed_mid,
                    api_key=st.session_state.get("online_api_key", ""),
                    custom_model_name=model_name,
                    speed_mode=speed_mode,
                )
                new_id = bg_runner.start_job(
                    tenant_id=current_user.tenant_id,
                    user_id=current_user.user_id,
                    job_id=ctx_respawn.job_id,
                    original_filename=orig_fn_r,
                    source_lang=src_l,
                    target_langs=tgt_ls,
                    book_context=bk_ctx,
                    runner_fn=run_multilang_processing_stages,
                    runner_kwargs={
                        "file_bytes": resolved_input_bytes,
                        "original_filename": orig_fn_r,
                        "source_lang": src_l,
                        "target_langs": tgt_ls,
                        "mode": mode_choice,
                        "domain_profile": domain_profile,
                        "book_context": bk_ctx,
                        "provider_name": "offline_only" if fallback_mode == "human_only" else provider_name,
                        "model_name": model_name,
                        "api_key": st.session_state.get("online_api_key", ""),
                        "redaction_enabled": redaction_enabled,
                        "ctx": ctx_respawn,
                        "storage_manager": storage_manager,
                        "settings": settings,
                        "auth_db": auth_db,
                        "translator": _warm_tr_respawn,
                        "selected_model_id": _resumed_mid,
                        "speed_mode": speed_mode,
                        "max_workers": _safe_max_w,
                        "preferred_output_format": preferred_output_format,
                        "literary_polish_mode": False if fallback_mode in ("human_only", "skip_polish_raw") else literary_polish_mode,
                        "translate_images": False if fallback_mode == "skip_image_text" else bool(translate_images),
                        "precompleted_pages_by_lang": _precomp_by_lang or None,
                    },
                    thread_registry=get_default_thread_registry(),
                    auth_db=auth_db,
                    job_coordinator=get_default_job_coordinator(),
                    module=str(row.get("module") or "translator"),
                    job_type=str(row.get("job_type") or "document_translation"),
                    input_bytes=resolved_input_bytes,
                    total_units=int(row.get("total_units") or 0),
                    selected_model_id=_resumed_mid,
                    queue_if_busy=True,
                )
                if new_id:
                    if new_id != target_jid:
                        _durable_store.force_stop_job(
                            target_jid,
                            user_id=current_user.user_id,
                            tenant_id=current_user.tenant_id,
                            reason=f"Re-launched as live job {new_id[:12]}",
                        )
                    st.session_state["active_journey_job_id"] = new_id
                    st.session_state["active_bg_job_id"] = new_id
                    st.session_state["pipeline_step"] = 2
                    return True
            except Exception as _resp_exc:
                _respawn_err_detail = sanitize_error_message(_resp_exc)
        # Honest fallback: NEVER leave the job frozen in ghost `RESUMING`
        done_u = int(row.get("completed_units") or 0)
        total_u = int(row.get("total_units") or 0)
        fc_honest = dict(row.get("failure_checkpoint") or {})
        fc_honest["failed_page"] = done_u + 1
        fc_honest["total_pages"] = total_u if total_u > 0 else 0
        fc_honest["succeeded_count"] = done_u
        fc_honest["succeeded_summary"] = (
            f"Pages 1–{done_u} ({done_u} pages) are safely saved on disk."
            if done_u > 0
            else "No pages completed before this interruption; source file can be re-selected in Step 1."
        )
        fc_honest["plain_reason"] = (
            f"Could not start recovery worker: {_respawn_err_detail}"
            if _respawn_err_detail
            else "Original upload file was not found in Durable Storage or Book Library for automatic re-launch."
        )
        fc_honest["technical_detail"] = _respawn_err_detail or f"File lookup missed for '{orig_fn_r}'."
        fc_honest["recommended_fix"] = (
            "Re-select the book from Step 1 Book Library (or upload again) to resume cleanly, or click 'Close With Partial Outcome' to keep completed pages."
        )
        _durable_store.update_job_progress(
            target_jid,
            status="ACTION_REQUIRED",
            current_stage_label="Cannot auto-resume — original file not cached (re-select in Step 1)",
            error_details=fc_honest["plain_reason"],
            failure_checkpoint=fc_honest,
            event_type="recovery",
            event_message="Auto-resume blocked: input file not cached on disk; returned to ACTION_REQUIRED.",
            expected_user_id=current_user.user_id,
            expected_tenant_id=current_user.tenant_id,
        )
        return False

    def _dock_resume_paused(target_jid: str) -> None:
        _respawn_or_resume_job(target_jid)

    def _dock_resume_worker(recovery_res: Dict[str, Any]) -> None:
        _r_job = recovery_res.get("job") or {}
        _r_jid = str(_r_job.get("id") or st.session_state.get("active_journey_job_id") or "")
        _r_fb = str(recovery_res.get("fallback_mode") or "")
        if _r_jid:
            _respawn_or_resume_job(_r_jid, fallback_mode=_r_fb)
            st.session_state[f"cross_tab_recovery_drawer_open_{_r_jid}"] = False

    _rec_summary: Dict[str, List[Dict[str, Any]]] = {
        "active_running": [],
        "needs_recovery": [],
        "needs_review": [],
        "outcome_ready": [],
    }
    if _durable_store is not None:
        try:
            _now_rec_ts = time.monotonic()
            _last_rec_ts = float(st.session_state.get("_last_orphan_reconcile_ts") or 0.0)
            if (_now_rec_ts - _last_rec_ts) >= 15.0:
                st.session_state["_last_orphan_reconcile_ts"] = _now_rec_ts
                _live_jids_now = bg_runner.list_live_job_ids(tenant_id=current_user.tenant_id)
                _reconciled_orphans = _durable_store.reconcile_orphaned_active_jobs(
                    live_job_ids=_live_jids_now,
                    user_id=current_user.user_id,
                    tenant_id=current_user.tenant_id,
                    min_stale_seconds=15.0,
                )
            else:
                _reconciled_orphans = []
            for _orph_jid in (_reconciled_orphans or [])[:1]:
                _orph_row = _durable_store.get_job(
                    job_id=_orph_jid,
                    user_id=current_user.user_id,
                    tenant_id=current_user.tenant_id,
                )
                _orph_ck = dict((_orph_row or {}).get("checkpoint_data") or {})
                if int(_orph_ck.get("auto_boot_resumed_count") or 0) < 1:
                    _durable_store.update_job_progress(
                        _orph_jid,
                        checkpoint_data={"auto_boot_resumed_count": 1},
                        event_type="recovery",
                        event_message="Auto-resuming interrupted job after server restart.",
                        expected_user_id=current_user.user_id,
                        expected_tenant_id=current_user.tenant_id,
                    )
                    _respawn_or_resume_job(_orph_jid)
            _rec_summary = _durable_store.get_recovery_and_ready_summary(
                user_id=current_user.user_id,
                tenant_id=current_user.tenant_id,
            )
        except Exception as _sil_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("web_app", "_render_app_core_L12984", _sil_exc, severity="debug")

    _all_attention_jobs: List[Dict[str, Any]] = (
        list(_rec_summary.get("active_running") or [])
        + list(_rec_summary.get("needs_recovery") or [])
        + list(_rec_summary.get("needs_review") or [])
        + list(_rec_summary.get("outcome_ready") or [])
    )

    _focus_job: Optional[Dict[str, Any]] = None
    if _durable_store is not None:
        _focus_jid = str(st.session_state.get("active_journey_job_id") or "").strip()
        if _focus_jid:
            _focus_job = _durable_store.get_job(
                job_id=_focus_jid,
                user_id=current_user.user_id,
                tenant_id=current_user.tenant_id,
            )
        _active_runs_now = list(_rec_summary.get("active_running") or [])
        if _focus_job is not None:
            _fj_st = str(_focus_job.get("status") or "").upper()
            _fj_lbl = str(_focus_job.get("current_stage_label") or "").strip().lower()
            if _fj_st == "STOPPED" and (_fj_lbl.startswith("re-launched as live job") or _active_runs_now):
                _focus_job = None
        if _focus_job is None and _all_attention_jobs:
            _focus_job = _active_runs_now[0] if _active_runs_now else _all_attention_jobs[0]
            st.session_state["active_journey_job_id"] = str(_focus_job["id"])

    # Sync _focus_job with live in-memory bg_runner snapshot so Guided Outcome Journey
    # NEVER lags behind Live Conversion Workflow (eliminates 3% vs 272/272 mismatch!)
    _live_bg_snap_for_focus: Optional[Dict[str, Any]] = None
    if _focus_job is not None:
        try:
            _live_bg_snap_for_focus = bg_runner.get_job(
                current_user.tenant_id,
                str(_focus_job["id"]),
                user_id=current_user.user_id,
                include_page_bodies=False,
            )
            if isinstance(_live_bg_snap_for_focus, dict) and str(_live_bg_snap_for_focus.get("status") or "").lower() in ("running", "pausing", "paused", "resuming", "stopping", "queued"):
                _focus_job = dict(_focus_job)
                _focus_job["progress_percent"] = round(float(_live_bg_snap_for_focus.get("fraction") or 0.0) * 100.0, 2)
                _focus_job["current_stage_label"] = str(_live_bg_snap_for_focus.get("message") or _focus_job.get("current_stage_label") or "")
                _focus_job["completed_units"] = int(_live_bg_snap_for_focus.get("completed_pages_count") or _focus_job.get("completed_units") or 0)
                if int(_live_bg_snap_for_focus.get("book_total_pages") or 0) > 0:
                    _focus_job["total_units"] = int(_live_bg_snap_for_focus["book_total_pages"])
        except Exception as _sil_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("web_app", "_render_app_core_L13031", _sil_exc, severity="debug")

    _top_live_card_already_showing_same_job = bool(
        active_main_tab == "translate"
        and _focus_job is not None
        and not _is_studio_job(_focus_job)  # the live card is for conversions only
        and isinstance(_live_bg_snap_for_focus, dict)
        and str(_live_bg_snap_for_focus.get("status") or "").lower() in ("running", "pausing", "resuming", "stopping", "queued")
        and str(_focus_job.get("status") or "").upper() in ("RUNNING", "PAUSING", "RESUMING", "STOPPING", "QUEUED")
    )

    _journey_hidden = bool(
        _focus_job is not None
        and st.session_state.get("_hide_journey_card_jid") == str(_focus_job.get("id") or "")
    )
    _showing_full_journey = bool(
        _durable_store is not None
        and active_main_tab == "translate"
        and _focus_job is not None
        and not _journey_hidden
        and not _top_live_card_already_showing_same_job
    )

    # Render ONLY ONE top guidance bar:
    #   - On `translate` with an active/attention job -> Full 5-Step Guided Outcome Journey (never duplicated with Dock or old 4-Step bar)
    #   - On other tabs with an active/attention job -> Compact Cross-Tab Job Dock
    #   - When no job needs attention (or user clicked Hide) -> Compact 4-Step Workflow Strip
    if _showing_full_journey and _focus_job is not None:
        _pb_cur = st.session_state.get("processed_bundle") or {}
        _ctx_hub = None
        _sp_hub = None
        try:
            _ctx_hub = auth_db.mint_verified_context_for_session(session_token)
        except Exception:
            _ctx_hub = None
        try:
            from services.runtime_secrets import get_runtime_secrets_service as _get_rts_hub
            _sp_hub = _get_rts_hub().get_spaces_client()
        except Exception:
            _sp_hub = None
        _sel_hub_lg = str(st.session_state.get(f"journey_outcome_lang_{_focus_job['id']}") or "")
        _hub_fp_str = str(
            _focus_job.get("final_output_path")
            or ((_focus_job.get("outcome_artifacts") or {}) if isinstance(_focus_job.get("outcome_artifacts"), dict) else {}).get("final_output_path")
            or _focus_job.get("output_artifact_path")
            or ""
        ).strip()
        _hub_stat: Tuple[int, int] = (0, 0)
        if _hub_fp_str:
            try:
                _hst = Path(_hub_fp_str).stat()
                _hub_stat = (int(_hst.st_mtime_ns), int(_hst.st_size))
            except OSError:
                _hub_stat = (0, 0)
        _hub_cache_key = (
            str(_focus_job.get("id") or ""),
            _sel_hub_lg,
            _hub_fp_str,
            _hub_stat[0],
            _hub_stat[1],
            id(_pb_cur) if isinstance(_pb_cur, dict) and _pb_cur else 0,
        )
        _hub_cached = st.session_state.get("_cached_fresh_hub")
        if isinstance(_hub_cached, tuple) and len(_hub_cached) == 2 and _hub_cached[0] == _hub_cache_key:
            _fresh_hub = _hub_cached[1]
        else:
            _fresh_hub = resolve_job_download_bytes(
                _focus_job,
                processed_bundle=_pb_cur if isinstance(_pb_cur, dict) else None,
                ctx=_ctx_hub,
                storage_manager=storage_manager,
                spaces_client=_sp_hub,
                selected_lang=_sel_hub_lg,
            )
            st.session_state["_cached_fresh_hub"] = (_hub_cache_key, _fresh_hub)
        _focus_worker_live = bool(
            bg_runner.has_live_worker(current_user.tenant_id, str(_focus_job.get("id") or ""))
        )
        def _resolve_pages_for_job(jrec: Dict[str, Any], preferred_lang: str = "") -> Tuple[List[Dict[str, Any]], str, str, str, bool]:
            """Resolves saved translated pages for a job (for a specific language) from memory, bg_runner, or disk `_editable.json`."""
            _rj_id = str(jrec.get("id") or "")
            _rj_fn = str(jrec.get("original_filename") or "document.pdf")
            _rj_stem = Path(_rj_fn).stem or "document"
            _rj_ckpt = dict(jrec.get("checkpoint_data") or {})
            _rj_lang = str(
                preferred_lang
                or jrec.get("target_lang")
                or (_rj_ckpt.get("target_langs") or ["hin"])[0]
                or "hin"
            ).strip().lower()
            _rj_ctx = str(_rj_ckpt.get("book_context") or _rj_stem).strip() or _rj_stem

            _pb_bg = None
            try:
                _pb_bg = bg_runner.get_partial_editor_bundle(
                    current_user.tenant_id, _rj_id, target_lang=_rj_lang, user_id=current_user.user_id
                )
            except Exception:
                _pb_bg = None

            _pb_ss = st.session_state.get("processed_bundle")
            _books_root = None
            if _ctx_hub is not None:
                try:
                    _books_root = resolve_within(storage_manager.get_tenant_root(_ctx_hub), "books")
                except Exception:
                    _books_root = None

            _rel_draft_p = ""
            _rel_m = _rj_ckpt.get("released_languages")
            if isinstance(_rel_m, dict) and isinstance(_rel_m.get(_rj_lang), dict):
                _rel_draft_p = str(_rel_m[_rj_lang].get("draft_path") or "")

            _chosen_b = resolve_preferred_job_bundle_or_pages(
                partial_bundle=_pb_bg if isinstance(_pb_bg, dict) else None,
                session_bundle=_pb_ss if isinstance(_pb_ss, dict) else None,
                books_root=_books_root,
                book_context=_rj_ctx,
                doc_stem=_rj_stem,
                target_lang=_rj_lang,
                original_filename=_rj_fn,
                job_id=_rj_id,
                draft_path=_rel_draft_p,
            )
            if isinstance(_chosen_b, dict) and _chosen_b.get("pages"):
                return (
                    list(_chosen_b["pages"]),
                    str(_chosen_b.get("target_lang") or _rj_lang),
                    str(_chosen_b.get("book_context") or _rj_ctx),
                    str(_chosen_b.get("original_filename") or _rj_fn),
                    bool(_chosen_b.get("is_partial_live") or _chosen_b.get("from_job_pages")),
                )
            return [], _rj_lang, _rj_ctx, _rj_fn, False

        def _hydrate_job_into_studio(jrec: Dict[str, Any], focus_lang: str = "") -> None:
            _rj_ckpt = dict(jrec.get("checkpoint_data") or {})
            _cand_langs: List[str] = []
            for _cl in list(_rj_ckpt.get("target_langs") or []):
                _cs = str(_cl).strip().lower()
                if _cs and _cs not in _cand_langs:
                    _cand_langs.append(_cs)
            for _rl in ((_rj_ckpt.get("released_languages") or {}).keys() if isinstance(_rj_ckpt.get("released_languages"), dict) else []):
                _rs = str(_rl).strip().lower()
                if _rs and _rs not in _cand_langs:
                    _cand_langs.append(_rs)
            _j_tgt = str(focus_lang or jrec.get("target_lang") or "").strip().lower()
            if _j_tgt and _j_tgt not in _cand_langs:
                _cand_langs.insert(0, _j_tgt)
            if not _cand_langs:
                _cand_langs = ["hin"]

            _langs_map: Dict[str, Dict[str, Any]] = {}
            _fn_common = str(jrec.get("original_filename") or "document.pdf")
            for _lg_iter in _cand_langs:
                _pgs_i, _lg_i, _bctx_i, _fn_i, _raw_i = _resolve_pages_for_job(jrec, preferred_lang=_lg_iter)
                if _pgs_i:
                    _fn_common = _fn_i
                    _langs_map[_lg_i] = {
                        "job_id": str(jrec.get("id") or ""),
                        "original_filename": _fn_i,
                        "doc_stem": Path(_fn_i).stem or "document",
                        "book_context": _bctx_i,
                        "source_lang": str(jrec.get("source_lang") or "eng"),
                        "target_lang": _lg_i,
                        "pages": _pgs_i,
                        "from_job_pages": _raw_i,
                        "input_pdf_path": str(jrec.get("input_payload_path") or ""),
                        "origin_route": "Guided Outcome Journey / My History",
                    }
            if not _langs_map:
                return
            _avail_hydrated = list(_langs_map.keys())
            _pick_lg = _j_tgt if _j_tgt in _langs_map else _avail_hydrated[0]
            _hyd_books_root = None
            try:
                _ctx_hyd_b = auth_db.mint_verified_context_for_session(session_token)
                _hyd_books_root = resolve_within(storage_manager.get_tenant_root(_ctx_hyd_b), "books")
            except Exception:
                _hyd_books_root = None
            _norm_hyd_mb = normalize_hydrated_multi_bundle(
                original_filename=_fn_common,
                source_lang=str(jrec.get("source_lang") or "eng"),
                languages=_langs_map,
                book_context=str(_rj_ckpt.get("book_context") or _langs_map[_pick_lg].get("book_context") or ""),
                released_languages=_rj_ckpt.get("released_languages") if isinstance(_rj_ckpt.get("released_languages"), dict) else None,
                books_root=_hyd_books_root,
            )
            st.session_state["processed_bundle"] = _norm_hyd_mb["languages"][_pick_lg]
            st.session_state["multi_bundle"] = _norm_hyd_mb
            st.session_state["word_active_lang"] = _pick_lg
            st.session_state.pop("studio_local_bundle", None)
            st.session_state["_pending_studio_source_mode"] = "conversion"
            st.session_state.pop("word_active_page", None)

        def _generate_and_save_final_outcome(jrec: Dict[str, Any], _skip_polish: bool = True) -> Dict[str, Any]:
            # Fast-path: reuse already-built PDF on disk (prevents 2–6 min synchronous re-render hang on 200+ page books!)
            _rj_ckpt = dict(jrec.get("checkpoint_data") or {})
            _rj_lang = str(
                jrec.get("target_lang")
                or (_rj_ckpt.get("target_langs") or ["hin"])[0]
                or "hin"
            ).strip().lower()
            _rj_fn = str(jrec.get("original_filename") or "document.pdf")
            _rj_bctx = str(_rj_ckpt.get("book_context") or Path(_rj_fn).stem or "my_book").strip() or "my_book"
            _clean_bctx = sanitize_stem(_rj_bctx, default="my_book")
            _existing_candidates: List[Path] = []
            _out_art_p = str(jrec.get("output_artifact_path") or "").strip()
            if _out_art_p:
                _existing_candidates.append(Path(_out_art_p))
            _rel_map = _rj_ckpt.get("released_languages") or {}
            if isinstance(_rel_map, dict):
                _rel_entry = _rel_map.get(_rj_lang) or (next(iter(_rel_map.values()), None) if _rel_map else None)
                if isinstance(_rel_entry, dict) and _rel_entry.get("path"):
                    _existing_candidates.append(Path(str(_rel_entry["path"])))
            if _ctx_hub is not None:
                try:
                    _lang_dir_fast = resolve_within(storage_manager.get_tenant_root(_ctx_hub), "books", _clean_bctx, _rj_lang)
                    if _lang_dir_fast.is_dir():
                        _pdfs_found = sorted(
                            (p for p in _lang_dir_fast.glob("*.pdf") if p.is_file() and p.stat().st_size > 200),
                            key=lambda p: p.stat().st_mtime,
                            reverse=True,
                        )
                        _existing_candidates.extend(_pdfs_found[:2])
                except Exception as _sil_exc:
                    from services.runtime_incident_store import record_runtime_incident as _rec_inc
                    _rec_inc("web_app", "_generate_and_save_final_outcome_L13230", _sil_exc, severity="debug")
            def _attach_wp2_gate_verdict(out_pdf_p: Path, meta: Dict[str, Any]) -> Dict[str, Any]:
                src_pdf_cand = ""
                for _sk in ("input_payload_path", "source_file_path", "local_file_path"):
                    _sv = str(jrec.get(_sk) or "").strip()
                    if _sv and Path(_sv).is_file() and Path(_sv).suffix.lower() == ".pdf":
                        src_pdf_cand = _sv
                        break
                if src_pdf_cand and out_pdf_p.is_file() and out_pdf_p.suffix.lower() == ".pdf":
                    # The checks take minutes on a long book, so they run beside the app; no verdict means not yet cleared.
                    try:
                        from services.gate_jobs import request_check

                        meta["publish_gate_verdict"] = request_check(
                            source_pdf=src_pdf_cand,
                            output_pdf=str(out_pdf_p),
                            target_lang=str(_rj_lang or "hin"),
                            state_dir=out_pdf_p.parent / "gate_checks",
                        )
                    except Exception as _gate_exc:
                        meta["publish_gate_verdict"] = {
                            "can_publish": False,
                            "failing_gates": [],
                            "gate_summaries": [],
                            "banner_message": f"🚫 The publishing checks could not start ({type(_gate_exc).__name__}). Press Approve to try again.",
                        }
                return meta

            for _cand_p in _existing_candidates:
                try:
                    if _cand_p.is_file() and _cand_p.stat().st_size > 200:
                        st.session_state["library_history_revision"] = int(st.session_state.get("library_history_revision") or 0) + 1
                        return _attach_wp2_gate_verdict(
                            _cand_p,
                            {"final_output_path": str(_cand_p), "filename": _cand_p.name, "reused_existing": True},
                        )
                except Exception:
                    continue

            _pgs, _lg, _bctx, _fn, _ = _resolve_pages_for_job(jrec)
            if not _pgs or _ctx_hub is None:
                return {}
            _rendered = render_job_final_pdf_from_pages(
                {**jrec, "original_filename": _fn},
                _pgs,
                target_lang=_lg,
                tenant_id=current_user.tenant_id,
                book_title=_bctx,
                translate_images=bool(st.session_state.get("translate_images", True)),
            )
            _clean_bctx = re.sub(r"[^A-Za-z0-9._-]+", "_", _bctx).strip("._") or "my_book"
            _dest_dir = resolve_within(storage_manager.get_tenant_root(_ctx_hub), "books", _clean_bctx, _lg)
            _dest_dir.mkdir(parents=True, exist_ok=True)
            _dest_path = resolve_within(_dest_dir, _rendered["filename"])
            atomic_write_bytes(_dest_path, _rendered["bytes"])
            mark_pdf_problems(_pgs, _rendered)
            _record_pdf_state_in_draft(_dest_dir / f"{Path(_fn).stem}_{_lg}_editable.json", _rendered)
            if _durable_store is not None and jrec.get("id"):
                try:
                    _durable_store.save_final_artifact(
                        str(jrec["id"]),
                        data=_rendered["bytes"],
                        filename=_rendered["filename"],
                        mime="application/pdf",
                    )
                except Exception as _sil_exc:
                    from services.runtime_incident_store import record_runtime_incident as _rec_inc
                    _rec_inc("web_app", "_generate_and_save_final_outcome_L13296", _sil_exc, severity="debug")
            if _rendered.get("truncation_warning"):
                st.session_state[f"_exact_trunc_warn_{jrec.get('id')}"] = str(_rendered["truncation_warning"])
            st.session_state["library_history_revision"] = int(st.session_state.get("library_history_revision") or 0) + 1
            return _attach_wp2_gate_verdict(
                _dest_path,
                {
                    "final_output_path": str(_dest_path),
                    "filename": _rendered["filename"],
                    "truncated_pages": list(_rendered.get("truncated_pages") or []),
                    "truncation_warning": str(_rendered.get("truncation_warning") or ""),
                },
            )

        _hub_trunc_warn = str(st.session_state.get(f"_exact_trunc_warn_{_focus_job.get('id')}") or "")
        if not _hub_trunc_warn:
            _hub_rel_m = (_focus_job.get("checkpoint_data") or {}).get("released_languages")
            if isinstance(_hub_rel_m, dict):
                for _hr_v in _hub_rel_m.values():
                    if isinstance(_hr_v, dict) and _hr_v.get("truncation_warning"):
                        _hub_trunc_warn = str(_hr_v["truncation_warning"])
                        break
        if _hub_trunc_warn:
            st.warning(_hub_trunc_warn)

        def _reset_active_translation_workspace() -> None:
            _prev_jid = str(_focus_job.get("id") or "") if isinstance(_focus_job, dict) else ""
            if _prev_jid:
                st.session_state["_hide_journey_card_jid"] = _prev_jid
            for _rk in (
                "active_journey_job_id",
                "active_bg_job_id",
                "active_studio_bg_job_id",
                "processed_bundle",
                "multi_bundle",
                "studio_local_bundle",
                "studio_book_ai_result",
                "word_active_page",
            ):
                st.session_state.pop(_rk, None)

        def _send_job_to_nyayaflow(job: Dict[str, Any]) -> bool:
            _ck = job.get("checkpoint_data") or {}
            _path = str(job.get("final_output_path") or _ck.get("final_output_path") or "")
            if not _path:
                st.warning("There is no saved final document for this job yet. Generate it first.")
                return False
            try:
                from nyayaflow.pending_import import queue_saved_file

                queue_saved_file(
                    st.session_state,
                    _path,
                    ctx=auth_db.mint_verified_context_for_session(session_token),
                    storage_manager=storage_manager,
                )
            except Exception as exc:
                st.error(f"Could not send to NyayaFlow: {sanitize_error_message(exc)}")
                return False
            return True

        render_guided_outcome_workspace(
            st,
            job_record=_focus_job,
            durable_store=_durable_store,
            user_id=current_user.user_id,
            tenant_id=current_user.tenant_id,
            nyayaflow_enabled=nyayaflow_sends,
            pdf_bytes=_fresh_hub.get("pdf_bytes"),
            docx_bytes=_fresh_hub.get("docx_bytes"),
            exact_bytes=_fresh_hub.get("exact_bytes"),
            exact_filename=str(_fresh_hub.get("exact_filename") or ""),
            exact_ext=str(_fresh_hub.get("exact_ext") or ""),
            exact_mime=str(_fresh_hub.get("exact_mime") or ""),
            original_image_bytes=_fresh_hub.get("original_image_bytes"),
            on_generate_final_artifacts=_generate_and_save_final_outcome,
            on_open_in_studio=_hydrate_job_into_studio,
            on_start_new_translation=_reset_active_translation_workspace,
            on_send_to_nyayaflow=_send_job_to_nyayaflow,
            on_resume_worker=_dock_resume_worker,
            on_resume_paused_job=_dock_resume_paused,
            on_pause_job=_dock_pause_job,
            on_stop_job=_dock_stop_job,
            attention_jobs=_all_attention_jobs,
            worker_is_live=_focus_worker_live,
            key_prefix="guided_ws",
        )
    elif _durable_store is not None and _all_attention_jobs and active_main_tab != "translate":
        # Avoid duplicating the progress card when Page Editing Studio is already showing its own live 7-Gate Studio card
        _focus_is_studio_on_word = (
            active_main_tab == "word"
            and _focus_job is not None
            and (
                str(_focus_job.get("module") or "") == "studio_proofread"
                or str(_focus_job.get("job_type") or "").startswith("studio_")
            )
            and str(_focus_job.get("status") or "").upper() in ("RUNNING", "QUEUED", "PAUSING", "PAUSED", "RESUMING")
        )
        if not _focus_is_studio_on_word:
            def _job_dock() -> None:
                # A fragment refresh skips the page's own checks.
                # The admin tabs are not role modules and check the admin role when they draw.
                if active_main_tab in MODULE_KEYS and active_main_tab not in auth_db.modules_for_user(
                    current_user.tenant_id, current_user.user_id
                ):
                    try:
                        st.rerun(scope="app")
                    except TypeError:
                        st.rerun()
                _dock_live_ids = bg_runner.list_live_job_ids(tenant_id=current_user.tenant_id)
                render_cross_tab_job_dock(
                    st,
                    durable_store=_durable_store,
                    user_id=current_user.user_id,
                    tenant_id=current_user.tenant_id,
                    active_tab_key=active_main_tab,
                    on_resume_worker=_dock_resume_worker,
                    on_pause_job=_dock_pause_job,
                    on_stop_job=_dock_stop_job,
                    on_resume_paused_job=_dock_resume_paused,
                    live_job_ids=_dock_live_ids,
                )

            # The bar follows the job by itself, without touching what is being typed below it.
            _dock_every = "3s" if bg_runner.list_live_job_ids(tenant_id=current_user.tenant_id) else None
            st.fragment(_job_dock, run_every=_dock_every)()
    else:
        if _journey_hidden and _focus_job is not None:
            _rh1, _rh2 = st.columns([3.2, 1.2])
            with _rh1:
                st.caption(f"🧭 Active job `{_focus_job.get('original_filename', '')}` (`{_focus_job.get('status', '')}`) is minimized.")
            with _rh2:
                if st.button("🧭 Show Job Journey", key="reopen_hidden_journey_btn", width="stretch"):
                    st.session_state.pop("_hide_journey_card_jid", None)
                    st.rerun()
        # Compact 4-Step Workflow Strip (shown only when no 5-Step Journey / Dock is active)
        _wf_state = compute_guided_workflow_state(
            st.session_state,
            active_tab_key=active_main_tab,
            nyayaflow_enabled=nyayaflow_sends,
        )
        with st.container(border=True):
            _step_cols = st.columns([1.15, 1.15, 1.2, 1.15, 1.35])
            for _sc, _s_item in zip(_step_cols[:4], _wf_state["steps"]):
                with _sc:
                    _is_cur = _s_item["current"]
                    _lbl = f"{_s_item['badge']} **{_s_item['short_label']}**" if _is_cur else f"{_s_item['badge']} {_s_item['short_label']}"
                    if st.button(
                        _lbl,
                        key=f"guided_step_btn_{_s_item['tab_key']}",
                        width="stretch",
                        disabled=_is_cur or _s_item["tab_key"] not in valid_tab_keys,
                        help=_s_item["hint"],
                    ):
                        request_tab_navigation(st.session_state, _s_item["tab_key"])
                        st.rerun()
            with _step_cols[4]:
                _nxt = _wf_state["next_step"]
                if _nxt and _nxt["tab_key"] != active_main_tab and _nxt["tab_key"] in valid_tab_keys:
                    if st.button(
                        f"Next: Step {_nxt['step']} →",
                        type="primary",
                        key="guided_next_step_btn",
                        width="stretch",
                        help=_nxt["hint"],
                    ):
                        request_tab_navigation(st.session_state, _nxt["tab_key"])
                        st.rerun()
                else:
                    st.caption(f"Opened book: {_wf_state['completed_count']}/{_wf_state['total_steps']} steps done")

    if is_admin:
        if active_main_tab == "threads":
            _render_threads_and_cloud_advisor_tab(
                current_user=current_user,
                thread_registry=thread_registry,
                settings=settings,
                auth_db=auth_db,
                source_lang=source_lang,
                target_lang=target_langs[0] if target_langs else settings.default_target_lang,
            )
        if active_main_tab == "gov":
            _render_admin_governance_tab(
                current_user=current_user,
                auth_db=auth_db,
            )

    if nyayaflow_enabled and "nyayaflow" in valid_tab_keys:
        if active_main_tab == "nyayaflow":
            from nyayaflow.pending_import import render_pending_import

            _render_with_error_boundary(
                "nyayaflow_import",
                lambda: render_pending_import(
                    current_user=current_user,
                    storage_root=settings.storage_root or (PROJECT_ROOT / "storage"),
                    auth_db=auth_db,
                ),
            )
            from services.nyayaflow_fleet_controller import (
                is_remote_nyayaflow_bridge_active as _is_nf_tab_rem,
                probe_remote_nyayaflow_status as _probe_nf_tab,
            )
            if _is_nf_tab_rem():
                _nf_st_tab = _probe_nf_tab(
                    storage_root=settings.storage_root or (PROJECT_ROOT / "storage"),
                    timeout_seconds=4.0,
                )
                if not _nf_st_tab["online"]:
                    st.warning(_nf_st_tab["offline_banner"])
                else:
                    _nf_sso_tok = issue_nyayaflow_sso_token(
                        current_user,
                        settings.storage_root or (PROJECT_ROOT / "storage"),
                        ttl_seconds=120,
                    )
                    _nf_launch_url = f"/nyayaflow/?nf_sso={_nf_sso_tok}"
                    st.success(
                        f"🟢 **Dedicated NyayaFlow AI Legal Server (`{_nf_st_tab['droplet_name']}` · VPC `{_nf_st_tab['private_ip']}`) is Online!** "
                        "Secured over HTTPS with automatic Single Sign-On."
                    )
                    st.link_button(
                        "⚖️ Open Dedicated NyayaFlow Workspace",
                        _nf_launch_url,
                        type="primary",
                    )
            else:
                from nyayaflow.ui import render_nyayaflow_workspace

                _render_with_error_boundary(
                    "nyayaflow_ai",
                    lambda: render_nyayaflow_workspace(
                        current_user=current_user,
                        storage_root=settings.storage_root or (PROJECT_ROOT / "storage"),
                        converted_bundle=st.session_state.get("multi_bundle") or st.session_state.get("processed_bundle"),
                        auth_db=auth_db,
                    ),
                )

    if invoiceflow_enabled and "invoiceflow" in valid_tab_keys:
        if active_main_tab == "invoiceflow":
            from invoiceflow.ui import render_invoiceflow_tab
            from services.runtime_secrets import get_runtime_secrets_service as _get_rts_invf

            _render_with_error_boundary(
                "invoiceflow_ai",
                lambda: render_invoiceflow_tab(
                    st,
                    current_user=current_user,
                    auth_db=auth_db,
                    runtime_secrets=_get_rts_invf(),
                ),
            )

    if ai_corr_studio_enabled and active_main_tab == "ai_corr":
        _pend_ai_mode = st.session_state.pop("_pending_ai_corr_mode", None)
        if _pend_ai_mode in ("editorial", "quick_rag"):
            st.session_state["ai_corr_workspace_mode"] = _pend_ai_mode
        st.session_state.setdefault("ai_corr_workspace_mode", "editorial")
        _ai_ws_mode = st.radio(
            "Choose AI Workspace Mode",
            options=["editorial", "quick_rag"],
            format_func=lambda m: (
                "✍️ Editorial Book Studio (5-Stage Segments, Glossary, Human Review, QA & EPUB 3)"
                if m == "editorial"
                else "⚡ Quick AI Correction & Offline Book RAG"
            ),
            horizontal=True,
            key="ai_corr_workspace_mode",
            label_visibility="collapsed",
        )
        st.divider()
        if _ai_ws_mode == "editorial":
            from services.editorial_studio_ui import render_editorial_book_studio

            # Pass optional session bundle ONLY as an explicit user-loadable choice (never silently auto-loaded!)
            _ed_bundle = st.session_state.get("processed_bundle")
            if not (_ed_bundle and _ed_bundle.get("pages")):
                _mb = st.session_state.get("multi_bundle")
                if isinstance(_mb, dict) and isinstance(_mb.get("languages"), dict) and _mb["languages"]:
                    _first_lg = next(iter(_mb["languages"].values()), None)
                    if isinstance(_first_lg, dict) and _first_lg.get("pages"):
                        _ed_bundle = _first_lg

            _render_with_error_boundary(
                "editorial_studio",
                lambda: render_editorial_book_studio(
                    current_user=current_user,
                    active_bundle=_ed_bundle,
                    default_target_lang=target_langs[0] if target_langs else settings.default_target_lang,
                    storage_manager=storage_manager,
                    auth_db=auth_db,
                    session_token=session_token,
                ),
            )
        else:
            _render_with_error_boundary(
                "ai_correction",
                lambda: _render_ai_correction_tab(
                    processed_bundle=st.session_state.get("processed_bundle"),
                    multi_bundle=st.session_state.get("multi_bundle"),
                    code_to_label=code_to_label,
                    session_token=session_token,
                    auth_db=auth_db,
                    storage_manager=storage_manager,
                    current_user=current_user,
                ),
            )

    if active_main_tab == "word":
        _render_with_error_boundary(
            "word_studio",
            lambda: _render_word_studio_tab(
                processed_bundle=st.session_state.get("processed_bundle"),
                multi_bundle=st.session_state.get("multi_bundle"),
                code_to_label=code_to_label,
                session_token=session_token,
                auth_db=auth_db,
                storage_manager=storage_manager,
                current_user=current_user,
                bg_runner=bg_runner,
                allow_online_ai=effective_allow_online_ai,
                ai_corr_studio_enabled=ai_corr_studio_enabled,
            ),
        )

    if active_main_tab == "translate":
        multi_bundle = st.session_state.get("multi_bundle")
        last_publish = st.session_state.get("last_publish_result")

        active_step = 1
        if last_publish is not None:
            active_step = 4
        elif multi_bundle is not None:
            any_done = any(
                b.get("proofreading_complete") for b in multi_bundle.get("languages", {}).values()
            )
            active_step = 4 if any_done else 3
        if not _showing_full_journey:
            _render_step_banner(active_step)

        # ---- Step 1: Library-First Upload, Metadata Scan, Duplicate Block & Book Selection ----
        with st.container(border=True):
            st.subheader("Step 1 — Upload or Select Source Book from Library")
            from services.book_lineage_store import get_book_lineage_store as _get_lineage_s1
            from services.book_metadata_scanner import scan_uploaded_book_metadata as _scan_book_meta

            _lineage_s1 = _get_lineage_s1()
            _lib_sources = _lineage_s1.list_source_books(current_user.tenant_id, limit=100)

            _pend_s1_mode = st.session_state.pop("_pending_step1_book_mode", None)
            if _pend_s1_mode in ("upload", "library"):
                st.session_state["step1_book_input_mode"] = _pend_s1_mode

            _step1_mode = st.radio(
                "Choose Book Source",
                options=["upload", "library"],
                format_func=lambda m: (
                    "📤 Upload New Book (Auto-Scans Metadata & Saves to Library)"
                    if m == "upload"
                    else f"📚 Select Existing Source Book from Library ({len(_lib_sources)} saved)"
                ),
                horizontal=True,
                key="step1_book_input_mode",
            )

            class _LibFileProxy:
                def __init__(self, fname: str, payload: Optional[bytes] = None, *, file_path: Optional[Path] = None) -> None:
                    self.name = fname
                    self._payload = payload
                    self._file_path = file_path
                    if payload is not None:
                        self.size = len(payload)
                    elif file_path is not None and file_path.is_file():
                        self.size = int(file_path.stat().st_size)
                    else:
                        self.size = 0

                def getvalue(self) -> bytes:
                    if self._payload is None and self._file_path is not None and self._file_path.is_file():
                        self._payload = self._file_path.read_bytes()
                        self.size = len(self._payload)
                    return self._payload or b""

            uploaded_file = None
            uploaded_files_batch: List[Any] = []
            active_source_book: Optional[Dict[str, Any]] = None
            scanned_book_meta: Optional[Dict[str, Any]] = None
            col_up, col_ctx = st.columns([2, 1])

            if _step1_mode == "library":
                with col_up:
                    _rec_src_path = str(st.session_state.get("_pending_recovery_source_path") or "").strip()
                    if not _lib_sources and _rec_src_path and Path(_rec_src_path).is_file():
                        _rp = Path(_rec_src_path)
                        uploaded_file = _LibFileProxy(_rp.name, _rp.read_bytes())
                        st.success(f"🔄 Loaded preserved source file **`{_rp.name}`** from Durable Job Storage for recovery.")
                    elif not _lib_sources:
                        st.info("No source books in your Library yet. Switch to **📤 Upload New Book** to add your first book.")
                    else:
                        _target_sb_id = str(st.session_state.get("active_source_book_id") or "").strip()
                        _default_sb_idx = 0
                        if _target_sb_id:
                            for _sbi, _sbo in enumerate(_lib_sources):
                                if str(_sbo.get("id") or "") == _target_sb_id:
                                    _default_sb_idx = _sbi
                                    break
                        # Sync selectbox state safely before instantiation when redirected from Library/History
                        if st.session_state.pop("_sync_step1_library_select", False) and _lib_sources:
                            st.session_state["step1_library_source_select"] = _lib_sources[_default_sb_idx]
                        _chosen_src = st.selectbox(
                            "Select Source Book from Your Book Library",
                            options=_lib_sources,
                            index=_default_sb_idx,
                            format_func=lambda sb: (
                                f"📖 {sb['title'] or sb['original_filename']} ({sb['doc_type']}, {sb['page_count']} pg) "
                                f"— Translations: {', '.join(t['target_lang'] for t in sb.get('translations') or []) or 'None yet'}"
                            ),
                            key="step1_library_source_select",
                        )
                        try:
                            _ctx_ls1 = auth_db.mint_verified_context_for_session(session_token)
                            _src_p = storage_manager.verify_path_ownership(_chosen_src["stored_path"], context=_ctx_ls1, require_job=False)
                            if _src_p.is_file():
                                uploaded_file = _LibFileProxy(_chosen_src["original_filename"], file_path=_src_p)
                                active_source_book = _chosen_src
                                st.session_state["active_source_book_id"] = _chosen_src["id"]
                                st.success(
                                    f"📚 Linked to Library Source Book **`{_chosen_src['title']}`** (`{_chosen_src['id']}`) — "
                                    "new translations will be tracked cleanly under this source book."
                                )
                            else:
                                st.warning("Source file missing on disk. Please upload a fresh copy.")
                        except Exception as _ls_exc:
                            st.error(f"Could not load library source book: {sanitize_error_message(_ls_exc)}")
            else:
                with col_up:
                    _up_multi = st.file_uploader(
                        f"Upload 1 or More Books — PDF, DOCX, PPTX, XLSX, HTML, EPUB, or Image (workspace policy: up to {settings.max_upload_mb} MB per file)",
                        type=list(UNIVERSAL_UPLOAD_TYPES),
                        accept_multiple_files=True,
                        **_upload_limit(settings.max_upload_mb),
                    )
                    uploaded_files_batch = list(_up_multi or [])
                    from services.page_limit import split_by_page_limit, upload_page_limit

                    _pg_limit = upload_page_limit()
                    if _pg_limit:
                        uploaded_files_batch, _pg_refused = split_by_page_limit(
                            uploaded_files_batch, _pg_limit, _scan_book_meta
                        )
                        st.caption(f"This server accepts documents of up to {_pg_limit} pages.")
                        for _pg_name, _pg_count in _pg_refused:
                            st.error(
                                f"`{_pg_name}` was not accepted: "
                                + (f"it has {_pg_count} pages and the limit is {_pg_limit}." if _pg_count else "its pages could not be counted.")
                            )
                    uploaded_file = uploaded_files_batch[0] if uploaded_files_batch else None
                if uploaded_file is not None:
                    _scan_key = (uploaded_file.name, int(uploaded_file.size))
                    if st.session_state.get("_step1_scan_key") != _scan_key:
                        _raw_up_b = uploaded_file.getvalue()
                        scanned_book_meta = _scan_book_meta(_raw_up_b, uploaded_file.name)
                        st.session_state["_step1_scan_meta"] = scanned_book_meta
                        _up_pdf_corrupt_reason = ""
                        _blk_up_cached: Dict[str, Any] = {"is_blank": False}
                        if Path(uploaded_file.name).suffix.lower() == ".pdf":
                            try:
                                from services.pdf_splitter import detect_blank_pdf as _det_blank_up
                                _blk_up_cached = _det_blank_up(_raw_up_b)
                                if _blk_up_cached.get("is_blank"):
                                    _up_pdf_corrupt_reason = (
                                        f"Corrupted / Visually Blank PDF ({_blk_up_cached.get('max_ink_pct', 0.0)}% visible ink across "
                                        f"{_blk_up_cached.get('sampled_pages', 0)} sampled pages) — Not fit for translation."
                                    )
                            except Exception as _blk_exc:
                                _up_pdf_corrupt_reason = f"Corrupted / unreadable PDF ({type(_blk_exc).__name__}) — Not fit for translation."
                                _blk_up_cached = {"is_blank": True, "max_ink_pct": 0.0, "sampled_pages": 0}
                        st.session_state["_step1_corrupt_pdf_reason"] = _up_pdf_corrupt_reason
                        st.session_state["_step1_blank_info"] = _blk_up_cached
                        st.session_state["_step1_scan_key"] = _scan_key
                    else:
                        scanned_book_meta = st.session_state.get("_step1_scan_meta")
                        _raw_up_b = None

                    if scanned_book_meta:
                        _up_pdf_corrupt_reason = str(st.session_state.get("_step1_corrupt_pdf_reason") or "")
                        if _up_pdf_corrupt_reason:
                            st.error(f"🚫 **File Rejected — {_up_pdf_corrupt_reason}** This file was NOT saved to Book Library; please upload the original non-blank PDF.")
                        else:
                            _dup_src = _lineage_s1.find_duplicate_source_book(
                                tenant_id=current_user.tenant_id,
                                sha256_hash=scanned_book_meta["sha256_hash"],
                                text_fingerprint=scanned_book_meta.get("text_fingerprint", ""),
                            )
                            if _dup_src is not None:
                                active_source_book = _dup_src
                                st.session_state["active_source_book_id"] = _dup_src["id"]
                                _ex_trns = ", ".join(
                                    f"{t['target_lang']} ({t['status']})" for t in (_dup_src.get("translations") or [])
                                ) or "None yet"
                                st.warning(
                                    f"📚 **Duplicate Upload Prevented:** `{uploaded_file.name}` already exists in your Book Library as "
                                    f"**`{_dup_src['title'] or _dup_src['original_filename']}`** (`{_dup_src['id']}` · Match: `{_dup_src.get('duplicate_match_reason')}`).  \n"
                                    f"Existing translations: `{_ex_trns}`. **Strict lineage active:** reusing your existing Library Source Book without saving a duplicate."
                                )
                            else:
                                try:
                                    _ctx_reg = auth_db.mint_verified_context_for_session(session_token)
                                    _reg_rec, _was_dup = _lineage_s1.register_source_book(
                                        tenant_id=current_user.tenant_id,
                                        user_id=current_user.user_id,
                                        book_context=sanitize_stem(Path(uploaded_file.name).stem),
                                        filename=uploaded_file.name,
                                        file_bytes=_raw_up_b if _raw_up_b is not None else uploaded_file.getvalue(),
                                        ctx=_ctx_reg,
                                        storage_manager=storage_manager,
                                        scanned_meta=scanned_book_meta,
                                    )
                                    active_source_book = _reg_rec
                                    st.session_state["active_source_book_id"] = _reg_rec["id"]
                                    st.success(
                                        f"✅ **Scanned & Saved to Book Library (`source/`):** `{_reg_rec['title']}` "
                                        f"· Author: `{_reg_rec['author'] or 'Unknown'}` · `{_reg_rec['doc_type']}` · "
                                        f"`{_reg_rec['page_count']}` pg · `{_reg_rec['word_count']}` words · "
                                        f"`{_reg_rec['image_count']}` img"
                                        + (f" · ISBN: `{_reg_rec['isbn']}`" if _reg_rec.get("isbn") else "")
                                    )
                                except Exception as _reg_exc:
                                    st.caption(f"Lineage registration skipped: {sanitize_error_message(_reg_exc)}")

            doc_profile: Optional[Dict[str, Any]] = None
            if uploaded_file is not None:
                prof_key = (uploaded_file.name, uploaded_file.size, mode_choice)
                if st.session_state.get("doc_profile_key") != prof_key:
                    doc_profile = analyze_uploaded_document(
                        uploaded_file.getvalue(),
                        uploaded_file.name,
                        mode=mode_choice,
                    )
                    st.session_state["doc_profile"] = doc_profile
                    st.session_state["doc_profile_key"] = prof_key
                    det_src_now = (doc_profile or {}).get("detected_source_lang")
                    if det_src_now in lang_codes and det_src_now != source_lang:
                        st.rerun()
                else:
                    doc_profile = st.session_state.get("doc_profile")

            default_book_name = (
                (doc_profile or {}).get("suggested_book_context")
                or (sanitize_stem(Path(uploaded_file.name).stem) if uploaded_file is not None else "my_book")
            )
            with col_ctx:
                book_context_input = st.text_input(
                    "Book Context / Folder Name",
                    value=default_book_name,
                    help="Used to organize saved outputs under your private `books/<book_context>/<lang>/` library.",
                )

            if uploaded_file is not None and doc_profile is not None:
                size_mb = uploaded_file.size / (1024 * 1024)
                det_src = doc_profile.get("detected_source_lang", source_lang)
                det_conf = doc_profile.get("detected_source_lang_confidence", 0.0)
                est_per_lang = doc_profile.get("estimated_time_per_language") or {}
                n_tgts = max(1, len(target_langs))
                total_est_sec = float(est_per_lang.get("expected_seconds", 5.0)) * n_tgts

                with st.container(border=True):
                    st.markdown("##### 🔍 Auto-Detected Document Profile")
                    pm1, pm2, pm3, pm4 = st.columns(4)
                    pm1.metric("Format", doc_profile["file_format"].upper(), f"Parser: {doc_profile.get('parser_engine', 'builtin')}")
                    pm2.metric(
                        "Pages / Sections",
                        str(doc_profile["page_count"]),
                        f"{doc_profile['digital_pages']} digital · {doc_profile['scanned_pages']} scanned",
                    )
                    pm3.metric(
                        "Detected Source",
                        code_to_label.get(det_src, det_src),
                        f"{int(det_conf * 100)}% confidence",
                    )
                    pm4.metric(
                        f"Est. Time ({n_tgts} lang)",
                        format_duration(total_est_sec),
                        f"{est_per_lang.get('human_range', '~5s')} / lang",
                    )
                    tgt_labels = ", ".join(code_to_label.get(t, t) for t in target_langs) if target_langs else "(select at least 1)"
                    st.caption(
                        f"File: `{uploaded_file.name}` ({size_mb:.2f} MB) · "
                        f"Tables: **{doc_profile['table_count']}** · Images: **{doc_profile['image_count']}** · "
                        f"Targets: **{tgt_labels}** · "
                        f"Output root: `books/{sanitize_stem(book_context_input or default_book_name)}/<lang>/`"
                    )

                # ---- Upload Preflight, Pipeline Settings & Capacity Advisor Pop-Up (@st.dialog) ----
                _batch_for_pf = uploaded_files_batch if uploaded_files_batch else ([uploaded_file] if uploaded_file is not None else [])
                _batch_books_meta: List[Dict[str, Any]] = []
                for _bf_idx, _bf in enumerate(_batch_for_pf):
                    if _bf_idx == 0:
                        _batch_books_meta.append({
                            "filename": _bf.name,
                            "format": doc_profile["file_format"],
                            "pages": int(doc_profile.get("page_count") or 1),
                        })
                    else:
                        try:
                            _bm_extra = _scan_book_meta(_bf.getvalue(), _bf.name)
                            _batch_books_meta.append({
                                "filename": _bf.name,
                                "format": _bm_extra.get("doc_type") or Path(_bf.name).suffix.lstrip("."),
                                "pages": max(1, int(_bm_extra.get("page_count") or 1)),
                            })
                        except Exception:
                            _batch_books_meta.append({"filename": _bf.name, "format": Path(_bf.name).suffix.lstrip("."), "pages": 1})
                _total_batch_pgs = sum(int(b.get("pages") or 1) for b in _batch_books_meta)
                _upload_pf_sig = (
                    "|".join(f"{b['filename']}:{b['pages']}" for b in _batch_books_meta)
                    + f"|{source_lang}|{','.join(target_langs or [])}"
                )
                _pf_col1, _pf_col2 = st.columns([2.3, 1.5])
                with _pf_col1:
                    if st.session_state.get("_preflight_approved_sig") == _upload_pf_sig:
                        _pf_pm = st.session_state.get("_preflight_selected_primary_model") or selected_translation_model_id
                        _pf_fb = st.session_state.get("_preflight_selected_fallback_model") or "auto"
                        _pf_tgts = st.session_state.get("_preflight_target_langs") or target_langs
                        st.success(
                            f"✅ **Preflight Approved:** {len(_batch_books_meta)} book(s) × {len(_pf_tgts or [])} lang(s) · "
                            f"Primary `{_pf_pm}` · Fallback `{_pf_fb}`."
                        )
                    else:
                        st.info(
                            f"📋 **Preflight & Pipeline Settings Ready ({len(_batch_books_meta)} book(s) · {_total_batch_pgs} pg):** "
                            "Configure languages, quality, capacity load, and models in the pop-up before starting."
                        )
                with _pf_col2:
                    if st.button(
                        "⚙️ Open Pipeline Settings & Capacity Pop-Up",
                        type="primary" if st.session_state.get("_preflight_approved_sig") != _upload_pf_sig else "secondary",
                        width="stretch",
                        key="step1_open_preflight_dialog_btn",
                    ):
                        st.session_state["_preflight_modal_open"] = True
                        st.session_state["_preflight_dismissed_sig"] = ""
                        st.rerun()

                _should_open_pf = (
                    bool(st.session_state.get("_preflight_modal_open"))
                    or (
                        st.session_state.get("_preflight_approved_sig") != _upload_pf_sig
                        and st.session_state.get("_preflight_dismissed_sig") != _upload_pf_sig
                        and not st.session_state.get("_preflight_trigger_launch")
                    )
                )
                if _should_open_pf:
                    from services.upload_preflight import build_upload_preflight_plan as _build_pf_plan
                    from services.upload_preflight_ui import show_upload_preflight_dialog as _show_pf_dialog

                    _pf_plan = _build_pf_plan(
                        doc_profile=doc_profile,
                        filename=uploaded_file.name,
                        source_lang=source_lang,
                        target_langs=target_langs or [],
                        mode_choice=mode_choice,
                        preferred_model_id=selected_translation_model_id,
                        allow_online_ai=effective_allow_online_ai,
                        api_key=st.session_state.get("online_api_key", ""),
                        current_user=current_user,
                        models_root=PROJECT_ROOT / "models",
                        model_mgr=model_mgr,
                        scanned_meta=scanned_book_meta,
                        can_submit_job=can_submit_job,
                        active_jobs_count=0 if can_submit_job else 1,
                        num_books=len(_batch_books_meta),
                        total_batch_pages=_total_batch_pgs,
                        probe_ollama=True,
                        probe_bridge=False,
                    )
                    _show_pf_dialog(
                        plan=_pf_plan,
                        upload_sig=_upload_pf_sig,
                        current_user=current_user,
                        code_to_label=code_to_label,
                        model_mgr=model_mgr,
                        batch_books=_batch_books_meta,
                        available_lang_codes=lang_codes,
                        pdf_bytes=uploaded_file.getvalue() if Path(uploaded_file.name).suffix.lower() == ".pdf" else None,
                        choose_engine=uses_cloud_translation(
                            uploaded_file.name, mode=mode_choice, literary_polish_mode=literary_polish_mode
                        ),
                    )

            auto_check_deps = st.checkbox(
                "Auto-verify & install missing Python dependencies before starting",
                value=True,
                help="Ensures all required Python packages are installed before starting Stage 1 (zero network call if already installed).",
            )

            use_chunked_mode = st.toggle(
                "⚡ Process pages in parallel chunks (merge into one unified output)",
                value=False,
                help="Splits PDF pages into contiguous chunks processed across worker threads (with serialized IndicTrans2 ML lock), then merges pages 1..N into one single document.",
                key="use_chunked_parallel_mode",
            )
            chunk_size_val = 10
            chunk_workers_val = 2
            if use_chunked_mode:
                ch1, ch2 = st.columns(2)
                with ch1:
                    chunk_size_val = st.selectbox(
                        "Pages per chunk",
                        options=[5, 10, 20],
                        index=1,
                        key="chunk_size_select",
                    )
                with ch2:
                    chunk_workers_val = st.selectbox(
                        "Worker threads",
                        options=[2, 3, 4],
                        index=0,
                        key="chunk_workers_select",
                    )

            # ---- Phase 16 Pre-Flight Gate: verify model readiness & source != target ----
            preflight_issues: List[str] = []
            if target_langs and source_lang in target_langs:
                preflight_issues.append(
                    f"Source language (`{source_lang}`) matches a selected target language. "
                    "Choose a different target language to translate."
                )
            for _chk_lg in (target_langs or []):
                if _chk_lg == source_lang:
                    continue
                _lg_cat = list_available_translation_models(
                    source_lang,
                    _chk_lg,
                    allow_online_ai=effective_allow_online_ai,
                    probe_ollama=selected_translation_model_id.startswith("ollama:"),
                    api_key=st.session_state.get("online_api_key", ""),
                    models_root=PROJECT_ROOT / "models",
                    active_model_id=model_mgr.active_model_id,
                )
                _lg_meta = next((m for m in _lg_cat if m["model_id"] == selected_translation_model_id), None)
                if _lg_meta is not None and not _lg_meta.get("ready"):
                    preflight_issues.append(
                        f"**{source_lang} → {_chk_lg}** ({_lg_meta['label']}): {_lg_meta['reason']}"
                        + (f" — {_lg_meta['remediation']}" if _lg_meta.get("remediation") else "")
                    )
            preflight_ok = len(preflight_issues) == 0
            if preflight_issues:
                st.error(
                    "⚠️ **Pre-Flight Check Blocked Conversion**\n\n"
                    + "\n".join(f"- {iss}" for iss in preflight_issues)
                )
            else:
                st.caption(
                    f"🤖 Active Translation Model: **{selected_model_meta['label']}** ({selected_model_meta['status_badge']})"
                )

            # Phase 21: VPS-Safe Multithread Worker Cap Control
            _default_workers = compute_safe_worker_count(stage="grammar")
            mw_c1, mw_c2 = st.columns([1.6, 2.4])
            with mw_c1:
                selected_max_workers = st.slider(
                    "⚡ Parallel Worker Threads (OCR, Grammar & Online AI)",
                    min_value=1,
                    max_value=4,
                    value=int(_default_workers),
                    key="translate_convert_max_workers",
                    help="Parallelizes Tesseract OCR, deterministic Grammar/Diff checks, and Online AI I/O with strict 1..N ordering. Local PyTorch IndicTrans2 stays 1-slot to prevent VPS OOM.",
                )
            with mw_c2:
                st.caption(
                    "🛡️ **100% Accuracy + VPS Safety:** Parallel stages reassemble strictly in `1..N` page order, "
                    "enforce `verify_target_script` + `EnhanceSafetyChecker` (numbers/dates/URLs), and keep local IndicTrans2 serialized (1 slot)."
                )

            # Smart PDF Split-and-Process Selector (Save Original + Lossless Slice + Auto-Pick)
            _split_mode_selected = "full"
            _split_selected_pages: List[int] = []
            _split_save_remainder = True
            _split_validation_err = ""
            _up_is_pdf = bool(uploaded_file is not None and Path(uploaded_file.name).suffix.lower() == ".pdf")
            _up_total_pgs = int((doc_profile or {}).get("page_count") or 0)
            if _up_is_pdf and _up_total_pgs > 2:
                with st.container(border=True):
                    st.markdown(f"**✂️ Smart PDF Split-and-Process** (`{_up_total_pgs}` pages detected — original full book is always preserved untouched)")
                    _split_mode_selected = st.radio(
                        "Pages to Process",
                        options=["full", "manual_slice", "auto_sample"],
                        format_func=lambda m: {
                            "full": f"📚 Full Book (all {_up_total_pgs} pages)",
                            "manual_slice": "✂️ Extract Specific Pages (e.g. 45-46 or 12, 87)",
                            "auto_sample": "✨ Auto-Pick 2 Best Sample Pages (Prose + Visual)",
                        }[m],
                        horizontal=True,
                        key="step1_smart_split_mode",
                        label_visibility="collapsed",
                    )
                    if _split_mode_selected == "manual_slice":
                        from services.pdf_splitter import parse_page_selection as _parse_pg_sel, PdfSplitError as _PdfSplitErr
                        sp1, sp2 = st.columns([2.2, 1.8])
                        with sp1:
                            _pg_spec_raw = st.text_input(
                                "Page Numbers / Range",
                                value=st.session_state.get("step1_manual_page_spec", "1-2"),
                                placeholder="e.g. 45-46 or 12, 87",
                                key="step1_manual_page_spec",
                            )
                        with sp2:
                            _split_save_remainder = st.checkbox(
                                "Also save remaining pages as separate PDF part",
                                value=True,
                                key="step1_split_save_rem_manual",
                            )
                        try:
                            _split_selected_pages = _parse_pg_sel(_pg_spec_raw, total_pages=_up_total_pgs)
                            st.caption(
                                f"✅ Will extract **{len(_split_selected_pages)} page(s)**: `{', '.join(str(p) for p in _split_selected_pages[:12])}`"
                                + (f" (+{len(_split_selected_pages) - 12} more)" if len(_split_selected_pages) > 12 else "")
                                + f" · Untouched {_up_total_pgs}-page master stays saved in Book Library."
                            )
                        except _PdfSplitErr as _pse:
                            _split_validation_err = str(_pse)
                            st.error(f"⚠️ {_split_validation_err}")
                    elif _split_mode_selected == "auto_sample":
                        from services.pdf_splitter import (
                            auto_select_sample_pages as _auto_sel_pgs,
                            render_page_thumbnails as _render_pg_thumbs,
                        )
                        _ap_cache_key = (uploaded_file.name, uploaded_file.size)
                        if st.session_state.get("_auto_pick_cache_key") != _ap_cache_key:
                            try:
                                _ap_res = _auto_sel_pgs(uploaded_file.getvalue(), target_count=2)
                                _ap_thumbs = _render_pg_thumbs(uploaded_file.getvalue(), _ap_res["selected_pages"], width_px=260)
                                st.session_state["_auto_pick_cache_key"] = _ap_cache_key
                                st.session_state["_auto_pick_result"] = _ap_res
                                st.session_state["_auto_pick_thumbs"] = _ap_thumbs
                            except Exception as _ap_exc:
                                _split_validation_err = f"Auto-Pick failed: {sanitize_error_message(_ap_exc)}"
                                st.error(_split_validation_err)
                        _ap_res = st.session_state.get("_auto_pick_result") or {}
                        _ap_thumbs = st.session_state.get("_auto_pick_thumbs") or {}
                        _split_selected_pages = list(_ap_res.get("selected_pages") or [])
                        _split_save_remainder = st.checkbox(
                            "Also save remaining pages as separate PDF part",
                            value=True,
                            key="step1_split_save_rem_auto",
                        )
                        if _ap_res.get("picks"):
                            _th_cols = st.columns(len(_ap_res["picks"]))
                            for _ti, _pk in enumerate(_ap_res["picks"]):
                                _pno = int(_pk["page"])
                                with _th_cols[_ti]:
                                    st.markdown(f"**Page {_pno}** — {_pk.get('reason', '')}")
                                    if _pno in _ap_thumbs:
                                        st.image(_ap_thumbs[_pno], caption=f"Original Page {_pno}", width=220)

            _step1_corrupt_block = bool(
                uploaded_file is not None
                and Path(uploaded_file.name).suffix.lower() == ".pdf"
                and str(st.session_state.get("_step1_corrupt_pdf_reason") or "").strip()
            )
            _can_choose_engine = bool(
                uploaded_file is not None and doc_profile is not None and target_langs
                and uses_cloud_translation(uploaded_file.name, mode=mode_choice, literary_polish_mode=literary_polish_mode)
            )
            _engine = ""
            if _can_choose_engine:
                _engine = render_translation_choice(
                    key="translation_engine",
                    book_pages=[len(_split_selected_pages)] if _split_mode_selected != "full" and _split_selected_pages
                    else [int(b["pages"]) for b in _batch_books_meta],
                    languages=target_langs,
                    all_pdf=all(Path(b["filename"]).suffix.lower() == ".pdf" for b in _batch_books_meta),
                )
            # H100 settings gate: block Start when this job needs the GPU and the server cannot provision one.
            def _gpu_issue_for(split_mode: str, split_pages: List[int], chosen_engine: str = "") -> str:
                runs_chunked = use_chunked_mode and len(target_langs or []) == 1 and _up_is_pdf
                if uploaded_file is None or doc_profile is None:
                    return ""
                first_book_pages = (
                    len(split_pages) if split_mode != "full" and split_pages else int(doc_profile.get("page_count") or 1)
                )
                max_pages = max([first_book_pages] + [int(b.get("pages") or 1) for b in _batch_books_meta[1:]])
                from services.gpu_ephemeral_orchestrator import ephemeral_gpu_setup_problem

                if chosen_engine == H100:
                    return ephemeral_gpu_setup_problem(
                        total_pages=max_pages,
                        has_do_token=_has_do_fleet_token,
                        force_gpu=True,
                    )
                if mode_choice != "offline" or runs_chunked or _can_choose_engine:
                    return ""
                return ephemeral_gpu_setup_problem(
                    total_pages=max_pages,
                    has_do_token=_has_do_fleet_token,
                )

            _gpu_setup_issue = _gpu_issue_for(_split_mode_selected, _split_selected_pages, _engine)
            if _gpu_setup_issue:
                st.error(f"⚠️ {_gpu_setup_issue}")

            btn_col1, btn_col2 = st.columns([1.4, 1.4])
            with btn_col1:
                _bg_btn_lbl = (
                    "🚀 Start Conversion (Live Across All Tabs — Recommended)"
                    if can_submit_job
                    else "⏳ Queue Conversion (Auto-Starts When Server Frees Up)"
                )
                run_bg_clicked = st.button(
                    _bg_btn_lbl,
                    type="primary",
                    key="step2_start_bg_conv_btn",
                    disabled=(uploaded_file is None or not target_langs or not preflight_ok or bool(_split_validation_err) or _step1_corrupt_block or bool(_gpu_setup_issue)),
                    help="Runs in Solo Full-Capacity Turbo mode when idle, or enters the FIFO Auto-Queue if another user is running.",
                )
            with btn_col2:
                run_clicked = st.button(
                    "▶ Run Live Foreground Pipeline (Watch Page-by-Page)",
                    key="step2_start_fg_conv_btn",
                    disabled=(
                        uploaded_file is None or not target_langs or not can_submit_job or not preflight_ok
                        or _step1_corrupt_block or _engine == H100 or bool(_gpu_setup_issue)
                    ),
                )
            render_last_batch_report(
                h100_batches_root(storage_manager, auth_db.mint_verified_context_for_session(session_token))
            )

            _preflight_launch_now = bool(st.session_state.pop("_preflight_trigger_launch", False))
            if _preflight_launch_now:
                _pf_popped_mid = str(st.session_state.pop("_preflight_selected_primary_model", "") or "").strip()
                if _pf_popped_mid:
                    selected_translation_model_id = _pf_popped_mid
                _engine = str(st.session_state.pop("_preflight_engine", "") or "")
                if st.session_state.get("_preflight_target_langs"):
                    target_langs = list(st.session_state["_preflight_target_langs"])
                if st.session_state.get("_preflight_max_workers"):
                    selected_max_workers = int(st.session_state["_preflight_max_workers"])
                if st.session_state.get("_preflight_output_format"):
                    preferred_output_format = str(st.session_state["_preflight_output_format"])
                if st.session_state.get("_preflight_split_mode") in ("full", "manual_slice", "auto_sample"):
                    _split_mode_selected = str(st.session_state.pop("_preflight_split_mode"))
                    _split_selected_pages = list(st.session_state.pop("_preflight_split_pages", []) or [])
                    _split_save_remainder = bool(st.session_state.pop("_preflight_split_save_remainder", True))

            # The preflight dialog can change the page selection or engine, so judge the job that is actually about to start.
            _gpu_launch_issue = (
                _gpu_issue_for(_split_mode_selected, _split_selected_pages, _engine)
                if _preflight_launch_now
                else _gpu_setup_issue
            )
            if _gpu_launch_issue and _gpu_launch_issue != _gpu_setup_issue:
                st.error(f"⚠️ {_gpu_launch_issue}")

            if (run_bg_clicked or _preflight_launch_now) and uploaded_file is not None and target_langs and not _gpu_launch_issue:
                api_key_bg = st.session_state.get("online_api_key", "") if (mode_choice == "online" or selected_translation_model_id.startswith("online:")) else ""
                bg_ready = True
                if (mode_choice == "online" or selected_translation_model_id.startswith("online:")) and not api_key_bg.strip():
                    st.error("Please enter your API key in the sidebar before running in Online mode.")
                    bg_ready = False
                elif auto_check_deps:
                    dep_pre_bg = check_runtime_dependencies(source_lang=source_lang, target_lang=target_langs[0])
                    if dep_pre_bg["missing_python_packages"]:
                        with st.spinner(
                            f"Installing missing dependencies: {', '.join(dep_pre_bg['missing_python_packages'])}..."
                        ):
                            inst_out_bg = install_missing_python_dependencies(dep_pre_bg["missing_python_packages"])
                            if not inst_out_bg["success"]:
                                st.error(f"Dependency preflight failed: {inst_out_bg['error']}")
                                st.stop()
                    st.session_state["last_dep_check"] = dep_pre_bg

                if bg_ready and use_chunked_mode and (len(target_langs) > 1 or Path(uploaded_file.name).suffix.lower() != ".pdf"):
                    st.info("Parallel chunked mode applies to single-language PDFs; running standard multi-language background pipeline instead.")

                if not bg_ready:
                    pass
                elif _engine == H100:
                    try:
                        ctx_h100 = auth_db.mint_verified_context_for_session(session_token)
                        _h100_batch = BookBatch.for_books(
                            h100_batches_root(storage_manager, ctx_h100),
                            [(f.name, f.getvalue()) for f in (uploaded_files_batch or [uploaded_file])],
                            source_lang=source_lang,
                            languages=target_langs,
                        )
                        st.session_state["active_journey_job_id"] = _start_h100_batch(_h100_batch, ctx_h100)
                        st.session_state.pop("_hide_journey_card_jid", None)
                        st.rerun()
                    except JobBusyError as busy_err:
                        st.warning(str(busy_err))
                    except Exception as exc:
                        st.error(f"Could not start the H100 batch: {sanitize_error_message(exc)}")
                elif use_chunked_mode and len(target_langs) == 1 and Path(uploaded_file.name).suffix.lower() == ".pdf":
                    try:
                        ctx_chk = auth_db.mint_verified_context_for_session(session_token)
                        warm_trans_chk = _resolve_selected_translator(
                            selected_translation_model_id,
                            api_key=api_key_bg,
                            custom_model_name=model_name,
                            speed_mode=speed_mode,
                        )
                        raw_pdf_bytes = uploaded_file.getvalue()

                        def _chunked_durable_runner(
                            *,
                            event_cb: Any = None,
                            controller: Optional[JobExecutionController] = None,
                            **_: Any,
                        ) -> Dict[str, Any]:
                            if controller is not None and controller.is_cancelled:
                                raise JobCancelledByUser("Chunked job cancelled before start.")
                            res_chk = run_chunked_processing_stages(
                                file_bytes=raw_pdf_bytes,
                                original_filename=uploaded_file.name,
                                source_lang=source_lang,
                                target_lang=target_langs[0],
                                mode=mode_choice,
                                domain_profile=domain_profile,
                                book_context=book_context_input or default_book_name,
                                chunk_size=int(chunk_size_val),
                                chunk_workers=int(chunk_workers_val),
                                provider_name=provider_name,
                                model_name=model_name,
                                api_key=api_key_bg,
                                redaction_enabled=redaction_enabled,
                                ctx=ctx_chk,
                                storage_manager=storage_manager,
                                auth_db=auth_db,
                                translator=warm_trans_chk,
                                coordinator=job_coordinator,
                                thread_registry=thread_registry,
                                ocr_dpi=settings.ocr_dpi,
                            )
                            if controller is not None and controller.is_cancelled:
                                raise JobCancelledByUser("Chunked job cancelled by user.")
                            return res_chk

                        # Quick admission pre-check so UI reports JobBusyError immediately
                        adm_now = job_coordinator.get_server_admission_status(current_user.tenant_id)
                        if not adm_now["can_submit"]:
                            st.warning(adm_now["busy_message"])
                        else:
                            # Phase 2: Route chunked parallel jobs through durable BackgroundJobRunner
                            bg_runner.start_job(
                                tenant_id=current_user.tenant_id,
                                user_id=current_user.user_id,
                                job_id=ctx_chk.job_id,
                                original_filename=uploaded_file.name,
                                source_lang=source_lang,
                                target_langs=target_langs,
                                book_context=book_context_input or default_book_name,
                                runner_fn=_chunked_durable_runner,
                                thread_registry=thread_registry,
                                auth_db=auth_db,
                                job_coordinator=job_coordinator,
                                module="translator",
                                job_type="chunked_document_translation",
                                input_bytes=raw_pdf_bytes,
                            )
                            time.sleep(0.05)
                            st.success(
                                f"⚡ Durable chunked parallel job `{ctx_chk.job_id}` started ({chunk_size_val} pages/chunk, "
                                f"{chunk_workers_val} workers)! Pause/Stop & refresh-safe progress are active above."
                            )
                            st.rerun()
                    except JobBusyError as busy_err:
                        st.warning(str(busy_err))
                    except Exception as exc:
                        st.error(f"Could not start chunked job: {sanitize_error_message(exc)}")
                else:
                    try:
                        ctx_bg = auth_db.mint_verified_context_for_session(session_token)
                        _bg_q_mode = str(st.session_state.get("translation_quality_mode", "balanced_1b"))
                        _bg_tone = str(st.session_state.get("humanizer_tone_profile", "natural_book"))
                        warm_trans_bg = _resolve_selected_translator(
                            selected_translation_model_id,
                            api_key=api_key_bg,
                            custom_model_name=model_name,
                            speed_mode=speed_mode,
                            quality_mode=_bg_q_mode,
                        )
                        raw_bg_bytes = uploaded_file.getvalue()
                        _split_meta_for_job: Optional[Dict[str, Any]] = None
                        _page_num_map_bg: Optional[Dict[int, int]] = None
                        if _up_is_pdf and _split_mode_selected in ("manual_slice", "auto_sample") and _split_selected_pages:
                            from services.pdf_splitter import split_pdf_lossless as _split_pdf_fn
                            _sp_cl_split = None
                            try:
                                from services.runtime_secrets import get_runtime_secrets_service as _get_rts_sp
                                _sp_cl_split = _get_rts_sp().get_spaces_client()
                            except Exception:
                                _sp_cl_split = None
                            _split_meta_for_job = _split_pdf_fn(
                                pdf_bytes=raw_bg_bytes,
                                original_filename=uploaded_file.name,
                                tenant_root=storage_manager.get_tenant_root(ctx_bg),
                                book_id=str(st.session_state.get("active_source_book_id") or sanitize_stem(Path(uploaded_file.name).stem)),
                                job_id=ctx_bg.job_id,
                                selected_pages=_split_selected_pages,
                                save_remainder_part=bool(_split_save_remainder),
                                slice_mode=_split_mode_selected,
                                spaces_client=_sp_cl_split,
                                tenant_id=current_user.tenant_id,
                            )
                            raw_bg_bytes = _split_meta_for_job["slice_bytes"]
                            _page_num_map_bg = dict(_split_meta_for_job["page_number_map"])
                        req_sig = (
                            f"{current_user.user_id}|{uploaded_file.name}|{len(raw_bg_bytes)}|"
                            f"{','.join(target_langs)}|{mode_choice}|{_split_mode_selected}|{int(time.time() // 10)}"
                        )
                        client_req_id = hashlib.sha256(req_sig.encode("utf-8")).hexdigest()[:24]
                        _extra_books_payload = [
                            (bf.name, bf.getvalue(), sanitize_stem(Path(bf.name).stem))
                            for bf in (uploaded_files_batch[1:] if len(uploaded_files_batch) > 1 else [])
                        ]

                        def _run_sequential_batch_books(**kw):
                            if not _extra_books_payload:
                                return run_multilang_processing_stages(**kw)
                            # Commit 3: Lease ONE warm ephemeral H100 across the entire multi-book batch
                            # whenever offline mode + DO PAT + >2-page book are detected, saving (N-1)*~2.5 min boots.
                            from contextlib import nullcontext as _nullctx
                            from services.gpu_ephemeral_orchestrator import (
                                EphemeralGpuLease,
                                missing_ephemeral_gpu_settings,
                                should_bypass_ephemeral_gpu,
                            )

                            _batch_pat = ""
                            _node1_id_b = os.environ.get("LOCALAI_NODE1_DROPLET_ID", "").strip()
                            _needs_shared_gpu = False
                            if str(kw.get("mode") or "offline").strip().lower() == "offline" and _node1_id_b.isdigit():
                                try:
                                    from services.runtime_secrets import get_runtime_secrets_service as _get_rts_b
                                    _pat_val = str((_get_rts_b().vault.get_internal_record("do_personal_access_token") or {}).get("value") or "").strip()
                                    if _pat_val.startswith("dop_v1_"):
                                        _batch_pat = _pat_val
                                except Exception as _pat_exc:
                                    from services.runtime_incident_store import record_runtime_incident as _rec_b
                                    _rec_b("web_app", "batch_gpu_lease_pat", _pat_exc, severity="warning")
                                if _batch_pat:
                                    for _bf_name, _bf_bytes in [(kw["original_filename"], kw["file_bytes"])] + [(n, b) for n, b, _ in _extra_books_payload]:
                                        _pg_est = 3
                                        if Path(_bf_name).suffix.lower() == ".pdf" and _bf_bytes[:8].startswith(b"%PDF-"):
                                            try:
                                                with pymupdf.open(stream=_bf_bytes, filetype="pdf") as _qd:
                                                    _pg_est = len(_qd)
                                            except Exception as _qd_exc:
                                                from services.runtime_incident_store import record_runtime_incident as _rec_b2
                                                _rec_b2("web_app", "batch_gpu_lease_page_probe", _qd_exc, severity="debug")
                                        _byp, _ = should_bypass_ephemeral_gpu(total_pages=_pg_est)
                                        if not _byp and not uses_cloud_translation(
                                            _bf_name,
                                            mode=str(kw.get("mode") or "offline"),
                                            literary_polish_mode=kw.get("literary_polish_mode"),
                                            quality_mode=str(kw.get("quality_mode") or ""),
                                            custom_provider=kw.get("custom_provider"),
                                        ):
                                            _needs_shared_gpu = True
                                            break

                            _missing_gpu = missing_ephemeral_gpu_settings() if (_needs_shared_gpu and _batch_pat) else []
                            if _missing_gpu:
                                raise ValueError(f"GPU setup is incomplete on this server (not set: {', '.join(_missing_gpu)}).")
                            _lease_cm = (
                                EphemeralGpuLease(
                                    ctx=kw["ctx"],
                                    storage_manager=kw["storage_manager"],
                                    repo_root=PROJECT_ROOT,
                                    api_token=_batch_pat,
                                    node1_droplet_id=_node1_id_b,
                                    cancel_check=(kw["controller"].is_cancelled_fn if kw.get("controller") is not None else None),
                                )
                                if (_needs_shared_gpu and _batch_pat)
                                else _nullctx(None)
                            )
                            with _lease_cm as _shared_lease:
                                _kw_first = dict(kw)
                                _kw_first["existing_gpu_lease"] = _shared_lease
                                first_res = run_multilang_processing_stages(**_kw_first)
                                all_results = [first_res]
                                for _b_idx, (ex_name, ex_bytes, ex_ctx) in enumerate(_extra_books_payload, start=2):
                                    ex_kw = dict(kw)
                                    ex_kw["file_bytes"] = ex_bytes
                                    ex_kw["original_filename"] = ex_name
                                    ex_kw["book_context"] = ex_ctx
                                    ex_kw["ctx"] = kw["ctx"].with_job(f"{kw['ctx'].job_id[:44]}_b{_b_idx}")
                                    ex_kw["existing_gpu_lease"] = _shared_lease
                                    all_results.append(run_multilang_processing_stages(**ex_kw))
                                if isinstance(first_res, dict):
                                    first_res["batch_books_completed"] = len(all_results)
                                    if _shared_lease is not None:
                                        first_res["shared_gpu_droplet_id"] = _shared_lease.run_id
                                return first_res

                        bg_job_id = bg_runner.start_job(
                            tenant_id=current_user.tenant_id,
                            user_id=current_user.user_id,
                            job_id=ctx_bg.job_id,
                            original_filename=uploaded_file.name,
                            source_lang=source_lang,
                            target_langs=target_langs,
                            book_context=book_context_input or default_book_name,
                            runner_fn=_run_sequential_batch_books if _extra_books_payload else run_multilang_processing_stages,
                            runner_kwargs={
                                "file_bytes": raw_bg_bytes,
                                "original_filename": uploaded_file.name,
                                "source_lang": source_lang,
                                "target_langs": target_langs,
                                "mode": mode_choice,
                                "domain_profile": domain_profile,
                                "book_context": book_context_input or default_book_name,
                                "provider_name": provider_name,
                                "model_name": model_name,
                                "api_key": api_key_bg,
                                "redaction_enabled": redaction_enabled,
                                "ctx": ctx_bg,
                                "storage_manager": storage_manager,
                                "settings": settings,
                                "auth_db": auth_db,
                                "translator": warm_trans_bg,
                                "speed_mode": speed_mode,
                                "max_workers": int(selected_max_workers),
                                "preferred_output_format": preferred_output_format,
                                "literary_polish_mode": literary_polish_mode,
                                "frontier_literary_model": str(st.session_state.get("sidebar_frontier_literary_model") or DEFAULT_FRONTIER_LITERARY_MODEL),
                                "translate_images": bool(translate_images),
                                "quality_mode": _bg_q_mode,
                                "tone_profile": _bg_tone,
                                "page_number_map": _page_num_map_bg,
                                "selected_model_id": str(selected_translation_model_id or "indictrans2_1b"),
                            },
                            thread_registry=thread_registry,
                            auth_db=auth_db,
                            job_coordinator=job_coordinator,
                            module="translator",
                            job_type="document_translation",
                            client_request_id=client_req_id,
                            input_bytes=raw_bg_bytes,
                            dominant_alignment=str(
                                st.session_state.get("_preflight_dominant_alignment")
                                or (scanned_book_meta or {}).get("dominant_alignment")
                                or "justify"
                            ),
                            enable_core_indic_refinement=bool(
                                st.session_state.get("_preflight_enable_core_indic_refinement", True)
                            ),
                            grammar_model_name=str(
                                st.session_state.get("_preflight_grammar_model_name")
                                or st.session_state.get("studio_local_llm_model")
                                or "qwen2.5:3b-instruct"
                            ),
                            model_mgr=model_mgr,
                            selected_model_id=str(selected_translation_model_id or ""),
                            total_units=int(
                                len(_split_meta_for_job["selected_pages"])
                                if isinstance(_split_meta_for_job, dict) and _split_meta_for_job.get("selected_pages")
                                else (
                                    (scanned_book_meta or {}).get("page_count")
                                    or (st.session_state.get("doc_profile") or {}).get("page_count")
                                    or 0
                                )
                            ),
                            queue_if_busy=True,
                        )
                        if isinstance(_split_meta_for_job, dict) and _durable_store is not None:
                            try:
                                _durable_store.record_split_metadata(
                                    bg_job_id,
                                    master_pdf_path=str(_split_meta_for_job.get("master_pdf_path") or ""),
                                    slice_pdf_path=str(_split_meta_for_job.get("slice_pdf_path") or ""),
                                    remainder_pdf_path=str(_split_meta_for_job.get("remainder_pdf_path") or ""),
                                    selected_pages=list(_split_meta_for_job.get("selected_pages") or []),
                                    page_number_map=dict(_split_meta_for_job.get("page_number_map") or {}),
                                    slice_mode=str(_split_meta_for_job.get("slice_mode") or "full"),
                                )
                            except Exception as _sil_exc:
                                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                                _rec_inc("web_app", "_render_app_core_L14576", _sil_exc, severity="debug")
                        st.session_state["active_journey_job_id"] = bg_job_id
                        st.session_state.pop("_hide_journey_card_jid", None)
                        st.success(
                            f"🚀 Background job `{bg_job_id}` started! You can now switch to **📝 Proofreading Studio** "
                            "to edit any local Book Folder file or inspect completed pages while it runs."
                        )
                        st.rerun()
                    except JobBusyError as busy_err:
                        st.warning(str(busy_err))
                    except Exception as exc:
                        st.error(f"Could not start background job: {sanitize_error_message(exc)}")

        # ---- Step 2: Live Multi-Language 5-Stage Sequential Processing ----
        if run_clicked and uploaded_file is not None and target_langs:
            needs_online_key = (mode_choice == "online" or selected_translation_model_id.startswith("online:"))
            api_key = st.session_state.get("online_api_key", "") if needs_online_key else ""
            if needs_online_key and not api_key.strip():
                st.error("Please enter your API key in the sidebar before running with an Online AI provider.")
            else:
                if auto_check_deps:
                    dep_pre = check_runtime_dependencies(source_lang=source_lang, target_lang=target_langs[0])
                    if dep_pre["missing_python_packages"]:
                        with st.spinner(
                            f"Installing missing dependencies: {', '.join(dep_pre['missing_python_packages'])}..."
                        ):
                            inst_out = install_missing_python_dependencies(dep_pre["missing_python_packages"])
                            if not inst_out["success"]:
                                st.error(f"Dependency preflight failed: {inst_out['error']}")
                                st.stop()
                    st.session_state["last_dep_check"] = dep_pre

                st.session_state.pop("multi_bundle", None)
                st.session_state.pop("processed_bundle", None)
                st.session_state.pop("last_publish_result", None)
                st.session_state.pop("last_export_bundle", None)

                progress_bar = st.progress(0.0, text="Starting 5-stage multi-language pipeline...")
                stage_text_placeholder = st.empty()
                stage_checklist_placeholder = st.empty()
                live_pages: Dict[int, Dict[str, str]] = {}
                started_at = time.monotonic()

                stage_names = {
                    1: "Parse / OCR",
                    2: "Language Conversion",
                    3: "Grammar Check",
                    4: "Formatting & Alignment",
                    5: "Editing Suggestions",
                }

                def _render_stage_checklist(cur_stage: int) -> None:
                    parts = []
                    for s_num, s_label in stage_names.items():
                        if s_num < cur_stage:
                            parts.append(f"✅ **{s_label}**")
                        elif s_num == cur_stage:
                            parts.append(f"🔄 **{s_label}**")
                        else:
                            parts.append(f"⏳ {s_label}")
                    stage_checklist_placeholder.markdown(" &nbsp;→&nbsp; ".join(parts))

                def _render_live_feed(feed_placeholder: Any) -> None:
                    if not live_pages:
                        return
                    recent_nums = sorted(live_pages.keys())[-2:]
                    with feed_placeholder.container():
                        st.markdown("#### Live Page Preview (Original vs. Converted & Proofread)")
                        for p_num in reversed(recent_nums):
                            entry = live_pages[p_num]
                            with st.container(border=True):
                                st.caption(f"Page {p_num}")
                                col_orig, col_trans = st.columns(2)
                                with col_orig:
                                    st.markdown("**Original Text**")
                                    st.text(entry.get("original_text") or "(extracting...)")
                                with col_trans:
                                    st.markdown("**Converted & Aligned Text**")
                                    st.text(entry.get("translated_text") or "(pending conversion...)")

                try:
                    ctx = auth_db.mint_verified_context_for_session(session_token)
                    warm_translator = _resolve_selected_translator(
                        selected_translation_model_id,
                        api_key=st.session_state.get("online_api_key", ""),
                        custom_model_name=model_name,
                        speed_mode=speed_mode,
                    )
                    with st.status(
                        f"Running 5-stage pipeline for {len(target_langs)} language(s)...",
                        expanded=True,
                    ) as status_widget:
                        live_feed_placeholder = st.empty()
                        final_multi: Optional[Dict[str, Any]] = None

                        for ev in stream_multilang_processing_events(
                            poll_interval=0.5,
                            thread_registry=thread_registry,
                            file_bytes=uploaded_file.getvalue(),
                            original_filename=uploaded_file.name,
                            source_lang=source_lang,
                            target_langs=target_langs,
                            mode=mode_choice,
                            domain_profile=domain_profile,
                            book_context=book_context_input,
                            provider_name=provider_name,
                            model_name=model_name,
                            api_key=api_key,
                            redaction_enabled=redaction_enabled,
                            ctx=ctx,
                            storage_manager=storage_manager,
                            settings=settings,
                            auth_db=auth_db,
                            translator=warm_translator,
                            speed_mode=speed_mode,
                            max_workers=int(selected_max_workers),
                            preferred_output_format=preferred_output_format,
                            literary_polish_mode=literary_polish_mode,
                            translate_images=bool(translate_images),
                            quality_mode=str(st.session_state.get("translation_quality_mode", "balanced_1b")),
                            tone_profile=str(st.session_state.get("humanizer_tone_profile", "natural_book")),
                        ):
                            elapsed_s = time.monotonic() - started_at
                            elapsed_lbl = format_duration(elapsed_s)
                            if ev.kind == "progress":
                                if ev.fraction > 0.03 and ev.fraction < 1.0:
                                    est_rem = max(0.0, elapsed_s * (1.0 - ev.fraction) / ev.fraction)
                                    eta_lbl = f" · ETA ~{format_duration(est_rem)} remaining"
                                else:
                                    eta_lbl = ""
                                progress_bar.progress(ev.fraction, text=f"{ev.message}{eta_lbl}")
                                stage_text_placeholder.markdown(f"**{ev.message}** *(Elapsed {elapsed_lbl}{eta_lbl})*")
                                _render_stage_checklist(ev.stage_num)
                                status_widget.update(label=f"{ev.message}{eta_lbl}", state="running")
                                if ev.page_number is not None:
                                    page_entry = live_pages.setdefault(
                                        ev.page_number,
                                        {"original_text": "", "translated_text": ""},
                                    )
                                    if ev.original_text is not None:
                                        page_entry["original_text"] = ev.original_text
                                    if ev.translated_text is not None:
                                        page_entry["translated_text"] = ev.translated_text
                                    # Bounded sliding window (max 20 pages in RAM during live streaming)
                                    if len(live_pages) > 20:
                                        for old_k in sorted(live_pages.keys())[:-20]:
                                            live_pages.pop(old_k, None)
                                    _render_live_feed(live_feed_placeholder)
                            elif ev.kind == "heartbeat":
                                stage_text_placeholder.markdown(f"**{ev.message}** *(working… Elapsed {elapsed_lbl})*")
                            elif ev.kind == "error":
                                status_widget.update(label=f"Failed: {ev.message}", state="error")
                                raise ev.error or RuntimeError(ev.message)
                            elif ev.kind == "done":
                                final_multi = ev.result
                                progress_bar.progress(1.0, text="All 5 stages complete across all target languages!")
                                _render_stage_checklist(6)
                                stage_text_placeholder.success(
                                    f"Completed Parse/OCR, Language Conversion, Grammar Check, Formatting, and Editing Suggestions "
                                    f"for {final_multi['page_count']} page(s) across {len(final_multi['target_langs'])} language(s) "
                                    f"in {elapsed_lbl}."
                                )
                                status_widget.update(
                                    label="Pipeline complete — open Proofreading Studio to review & mark complete",
                                    state="complete",
                                )

                        if final_multi is not None:
                            st.session_state["multi_bundle"] = final_multi
                            first_lg = final_multi["target_langs"][0]
                            st.session_state["processed_bundle"] = final_multi["languages"][first_lg]
                            st.session_state["word_active_lang"] = first_lg
                            st.rerun()
                except (AuthError, ValueError, TenantIsolationError, OCRJobError, TranslationJobError, BookEnhancementJobError) as err:
                    progress_bar.empty()
                    stage_text_placeholder.error(f"Processing failed: {err}")
                except Exception as exc:
                    progress_bar.empty()
                    stage_text_placeholder.error(f"Unexpected error during processing: {exc}")

        # ---- Step 3 & 4: Proofreading Gate + Save & Publish ----
        multi_bundle = st.session_state.get("multi_bundle")
        if multi_bundle is not None and multi_bundle.get("languages"):
            st.divider()
            avail_langs = [
                lg
                for lg in (multi_bundle.get("target_langs") or list(multi_bundle["languages"].keys()))
                if lg in multi_bundle["languages"]
            ] or list(multi_bundle["languages"].keys())
            ready_langs = [
                lg for lg in avail_langs if multi_bundle["languages"][lg].get("proofreading_complete")
            ]

            with st.container(border=True):
                st.subheader("Step 3 — First-Time-Right Certification, Exact Download & Review")
                # 5-Pillar First-Time-Right Publication Scorecard
                try:
                    from services.first_time_right_gate import build_first_time_right_scorecard as _build_ftr_card
                    _ftr_lb = multi_bundle["languages"][avail_langs[0]]
                    _ftr_card = _ftr_lb.get("first_time_right_scorecard")
                    if not isinstance(_ftr_card, dict):
                        _ftr_card = _build_ftr_card(_ftr_lb, target_lang=avail_langs[0])
                        _ftr_lb["first_time_right_scorecard"] = _ftr_card
                    _dp = _ftr_card.get("diagram_parity") or {}
                    _uni_ok = "✅ Verified" if _ftr_card.get("unicode_searchable") else "⚠️ Check"
                    _healed_n = int(_ftr_card.get("auto_healed_pages") or 0)
                    fc1, fc2, fc3, fc4, fc5 = st.columns(5)
                    fc1.metric("🏆 Grade", f"{_ftr_card['overall_grade']} ({_ftr_card['overall_score']}/100)")
                    fc2.metric("✅ Grammar & Fidelity", f"{_ftr_card['grammar_purity_pct']}%", f"{_healed_n} auto-healed" if _healed_n else "1st-pass clean")
                    fc3.metric("📐 Layout & Align", f"{_ftr_card['alignment_match_pct']}%", f"Unicode: {_uni_ok}")
                    fc4.metric("🖼️ Diagrams Intact", str(_dp.get("label") or "Verified"))
                    fc5.metric("✍️ Human Naturalness", f"{_ftr_card['human_naturalness_score']}/100")
                except Exception as _sil_exc:
                    from services.runtime_incident_store import record_runtime_incident as _rec_inc
                    _rec_inc("web_app", "_render_app_core_L14789", _sil_exc, severity="debug")
                # 1-Click Handoff from Document Conversion -> NyayaFlow AI Legal Case Module
                try:
                    from nyayaflow.ui import render_send_to_nyayaflow_widget

                    if nyayaflow_sends:
                        render_send_to_nyayaflow_widget(
                            multi_bundle=multi_bundle,
                            storage_root=settings.storage_root or (PROJECT_ROOT / "storage"),
                            tenant_id=current_user.tenant_id,
                            user_id=current_user.user_id,
                            active_lang=avail_langs[0],
                        )
                except Exception as _sil_exc:
                    from services.runtime_incident_store import record_runtime_incident as _rec_inc
                    _rec_inc("web_app", "_render_app_core_L14803", _sil_exc, severity="debug")
                # Immediate 1-click download of Exact Same-Format Converted Copy (all pictures & layout preserved)
                exact_ready_langs = [
                    lg for lg in avail_langs if multi_bundle["languages"][lg].get("exact_copy_artifact")
                ]
                if exact_ready_langs:
                    for _tw_lg in exact_ready_langs:
                        _tw_art = multi_bundle["languages"][_tw_lg].get("exact_copy_artifact") or {}
                        if _tw_art.get("truncation_warning"):
                            st.warning(f"**{SUPPORTED_LANGUAGES[_tw_lg].name}:** {_tw_art['truncation_warning']}")
                    st.success(
                        "✅ **Exact Same-Format Converted Copy Ready** — All original pictures, layout, and tables "
                        "preserved in your chosen target language (also saved to your Book Library)."
                    )
                    ecols = st.columns(max(1, len(exact_ready_langs)))
                    for ecol, elg in zip(ecols, exact_ready_langs):
                        eart = multi_bundle["languages"][elg]["exact_copy_artifact"]
                        _dl_bytes, _dl_err = _resolve_exact_artifact_bytes(eart)
                        with ecol:
                            if _dl_bytes:
                                _sz_mb = len(_dl_bytes) / (1024.0 * 1024.0)
                                _sz_lbl = f"{_sz_mb:.1f} MB" if _sz_mb >= 1.0 else f"{max(1, len(_dl_bytes) // 1024)} KB"
                                st.download_button(
                                    label=f"⬇️ Download {code_to_label.get(elg, elg)} ({_sz_lbl})",
                                    data=_dl_bytes,
                                    file_name=eart["filename"],
                                    mime=eart["mime"],
                                    type="primary",
                                    on_click="ignore",
                                    key=f"instant_exact_dl_{elg}_{eart['filename']}",
                                    width="stretch",
                                )
                            else:
                                st.button(
                                    f"⚠️ {code_to_label.get(elg, elg)} Unavailable",
                                    disabled=True,
                                    help=_dl_err,
                                    key=f"instant_exact_missing_{elg}_{eart.get('filename', 'file')}",
                                    width="stretch",
                                )
                            diag_txt = ""
                            if int(eart.get("translated_images_count", 0)) > 0:
                                diag_txt = (
                                    f" · Diagrams translated: **{int(eart.get('translated_images_count', 0))}** "
                                    f"({int(eart.get('translated_image_labels_count', 0))} labels)"
                                )
                            st.caption(
                                f"`{eart.get('filename', '')}` · Format: `{eart['format_ext'].upper()}` · "
                                f"Pictures preserved: **{eart.get('preserved_images', 0)}** · "
                                f"Graphic collisions: **{eart.get('collision_count', 0)}**"
                                f"{diag_txt}"
                            )
                    with st.expander("🕵️ Blind Human-Translation Certification Gate (Claude / ChatGPT Audit)", expanded=False):
                        st.caption(
                            "Audits every page against the 6 signals human editors & LLMs use to spot machine translation "
                            "(calques, literal idioms, honorific drift, mechanical rhythm, English leaks, factual numbers) "
                            "and gives you clear next actions to reach publication-grade human quality."
                        )
                        _auth_lg = (
                            exact_ready_langs[0]
                            if len(exact_ready_langs) == 1
                            else st.selectbox(
                                "Language to Audit",
                                options=exact_ready_langs,
                                format_func=lambda lg: code_to_label.get(lg, lg),
                                key="step3_blind_audit_lang_sel",
                            )
                        )
                        _auth_bundle = multi_bundle["languages"][_auth_lg]
                        _auth_key = f"blind_human_cert_{_auth_lg}_{_auth_bundle.get('doc_stem', 'doc')}"
                        ac_b1, ac_b2 = st.columns([1.8, 1.4])
                        with ac_b1:
                            if st.button(
                                f"🕵️ Run Blind Human Audit ({code_to_label.get(_auth_lg, _auth_lg)})",
                                type="primary",
                                width="stretch",
                                key=f"run_blind_cert_btn_{_auth_lg}",
                            ):
                                from services.human_authenticity_gate import (
                                    run_blind_human_authenticity_certification as _run_blind_cert,
                                )
                                with st.spinner(f"Auditing all {len(_auth_bundle.get('pages') or [])} pages of {code_to_label.get(_auth_lg, _auth_lg)}..."):
                                    _cert_res = _run_blind_cert(
                                        _auth_bundle.get("pages") or [],
                                        target_lang=_auth_lg,
                                        tone_profile=str(st.session_state.get("humanizer_tone_profile", "natural_book")),
                                        auto_polish=True,
                                    )
                                _auth_bundle["pages"] = _cert_res["updated_pages"]
                                st.session_state[_auth_key] = _cert_res
                                st.rerun()
                        _last_cert = st.session_state.get(_auth_key)
                        if isinstance(_last_cert, dict):
                            with ac_b2:
                                from services.human_authenticity_gate import (
                                    format_authenticity_certificate_markdown as _fmt_cert_md,
                                )
                                _cert_md = _fmt_cert_md(_last_cert, book_title=str(_auth_bundle.get("doc_stem") or "Translated Book"))
                                st.download_button(
                                    "⬇️ Download Authenticity Certificate (.md)",
                                    data=_cert_md.encode("utf-8"),
                                    file_name=f"{_auth_bundle.get('doc_stem', 'book')}_{_auth_lg}_HUMAN_CERTIFICATE.md",
                                    mime="text/markdown",
                                    on_click="ignore",
                                    width="stretch",
                                    key=f"dl_blind_cert_btn_{_auth_lg}",
                                )
                            _tot_p = int(_last_cert.get("total_pages") or len(_auth_bundle.get("pages") or []))
                            _flagged_list = list(_last_cert.get("flagged_pages") or [])
                            _cert_p = int(_last_cert.get("certified_pages_count", max(0, _tot_p - len(_flagged_list))))
                            _pol_p = int(_last_cert.get("polished_pages") or 0)
                            _ov_sc = int(_last_cert.get("overall_score") or 0)

                            ck1, ck2, ck3, ck4 = st.columns(4)
                            ck1.metric("🏆 Authenticity Score", f"{_ov_sc} / 100")
                            ck2.metric("✅ Human-Grade (≥90)", f"{_cert_p} / {_tot_p}")
                            ck3.metric("🎯 Needs Polish", str(len(_flagged_list)))
                            ck4.metric("✨ Polished This Run", str(_pol_p))

                            if _ov_sc >= 90 and not _flagged_list:
                                st.success(
                                    f"{_last_cert['verdict']} · All **{_tot_p}** pages passed human-translation certification."
                                )
                            else:
                                _sig_map = _last_cert.get("signal_counts") or {}
                                _sig_labels = {
                                    "calque": "Literal MT idioms/calques",
                                    "mt_pattern": "Repetitive MT phrasing",
                                    "english_leak": "Untranslated English words",
                                    "punctuation": "Indic punctuation (`।`)",
                                    "factual_numbers": "Number/date mismatch",
                                    "honorific_drift": "Mixed honorifics",
                                    "rhythm": "Mechanical sentence rhythm",
                                }
                                _reasons_txt = " · ".join(
                                    f"**{_sig_labels.get(sk, sk)}:** {sv} pg"
                                    for sk, sv in sorted(_sig_map.items(), key=lambda kv: kv[1], reverse=True)
                                )
                                _cap_note = (
                                    " Quick inline audit polishes up to 25 pages; use **Page Editing Studio** below to polish all remaining pages in the background."
                                    if _last_cert.get("llm_cap_hit")
                                    else ""
                                )
                                st.warning(
                                    f"**What This Means ({code_to_label.get(_auth_lg, _auth_lg)}):** "
                                    f"**{len(_flagged_list)}** of **{_tot_p}** pages scored below 90/100."
                                    + (f" Top reasons: {_reasons_txt}." if _reasons_txt else "")
                                    + _cap_note
                                )
                                _worst = _last_cert.get("worst_pages") or []
                                if _worst:
                                    with st.expander(f"🔎 Inspect Top {len(_worst)} Lowest-Scoring Pages", expanded=False):
                                        st.dataframe(
                                            [
                                                {
                                                    "Page": wp["page_number"],
                                                    "Score": f"{wp['score']}/100",
                                                    "Primary Issue": wp["top_issue"],
                                                }
                                                for wp in _worst
                                            ],
                                            width="stretch",
                                            hide_index=True,
                                        )

                            # Guided Next Actions
                            st.markdown("**👉 Recommended Next Actions:**")
                            _na_cols = st.columns(3 if _pol_p > 0 else 2)
                            with _na_cols[0]:
                                if st.button(
                                    f"🚀 Polish All {len(_flagged_list) or _tot_p} Pages in Studio (Background)",
                                    type="primary",
                                    width="stretch",
                                    key=f"blind_next_studio_all_{_auth_lg}",
                                ):
                                    st.session_state["processed_bundle"] = _auth_bundle
                                    st.session_state["word_active_lang"] = _auth_lg
                                    if _flagged_list:
                                        st.session_state["word_active_page"] = int(_flagged_list[0])
                                    request_tab_navigation(
                                        st.session_state,
                                        "word",
                                        notice=f"Opened {code_to_label.get(_auth_lg, _auth_lg)} in Page Editing Studio — click 'Run Complete AI Pipeline' to polish all pages in the background.",
                                    )
                                    st.rerun()
                            with _na_cols[1]:
                                _first_fl = int(_flagged_list[0]) if _flagged_list else 1
                                if st.button(
                                    f"📝 Inspect Page {_first_fl} in Studio",
                                    width="stretch",
                                    key=f"blind_next_studio_pg_{_auth_lg}",
                                ):
                                    st.session_state["processed_bundle"] = _auth_bundle
                                    st.session_state["word_active_lang"] = _auth_lg
                                    st.session_state["word_active_page"] = _first_fl
                                    request_tab_navigation(
                                        st.session_state,
                                        "word",
                                        notice=f"Jumped to Page {_first_fl} of {code_to_label.get(_auth_lg, _auth_lg)} for manual/AI review.",
                                    )
                                    st.rerun()
                            if _pol_p > 0 and len(_na_cols) >= 3:
                                with _na_cols[2]:
                                    if st.button(
                                        f"🔄 Rebuild {code_to_label.get(_auth_lg, _auth_lg)} PDF ({_pol_p} polished)",
                                        width="stretch",
                                        key=f"blind_rebuild_pdf_{_auth_lg}",
                                    ):
                                        with st.spinner("Rebuilding downloadable PDF with newly polished pages..."):
                                            _rb_pdf = render_structured_document(
                                                _auth_bundle.get("pages") or [],
                                                output_format="pdf",
                                                target_lang=_auth_lg,
                                                source_lang=str(multi_bundle.get("source_lang") or "eng"),
                                                doc_stem=str(_auth_bundle.get("doc_stem") or "book"),
                                                book_title=str(_auth_bundle.get("book_context") or "book").replace("_", " "),
                                                source_pdf_path=_auth_bundle.get("input_pdf_path"),
                                            )
                                            if isinstance(_rb_pdf, dict) and _rb_pdf.get("bytes"):
                                                _old_art = _auth_bundle.get("exact_copy_artifact") or {}
                                                _old_p = str(_old_art.get("path") or "").strip()
                                                if _old_p:
                                                    try:
                                                        atomic_write_bytes(Path(_old_p), _rb_pdf["bytes"])
                                                    except Exception as _wb_exc:
                                                        st.warning(f"Saved in session, but disk update failed: {sanitize_error_message(_wb_exc)}")
                                                _auth_bundle["exact_copy_artifact"] = {
                                                    **_old_art,
                                                    "bytes": _rb_pdf["bytes"],
                                                    "filename": _old_art.get("filename") or _rb_pdf["filename"],
                                                    "mime": _rb_pdf.get("mime", "application/pdf"),
                                                }
                                        st.success("✅ Downloadable PDF updated with polished pages!")
                                        st.rerun()
                    with st.expander("👁️ Preview & Validate Final Output (Human-in-the-Loop Prompt Correction)", expanded=False):
                        view_lg = (
                            exact_ready_langs[0]
                            if len(exact_ready_langs) == 1
                            else st.selectbox(
                                "Language to Inspect",
                                options=exact_ready_langs,
                                format_func=lambda lg: code_to_label.get(lg, lg),
                                key="step3_hitl_lang_sel",
                            )
                        )
                        _s3_lang_bundle = multi_bundle["languages"][view_lg]
                        _s3_art = _s3_lang_bundle["exact_copy_artifact"]
                        _s3_bytes, _s3_err = _resolve_exact_artifact_bytes(_s3_art)

                        # Live script-purity check (catches stale Hindi-in-Tamil or Mixed Hindi+Tamil PDFs immediately)
                        if _s3_bytes and str(_s3_art.get("format_ext") or "").lower() == ".pdf":
                            _pv_aud_k = f"_s3_script_aud_{view_lg}_{len(_s3_bytes)}"
                            if _pv_aud_k not in st.session_state:
                                from translation.script_guard import audit_pdf_target_script as _aud_pdf_s3
                                st.session_state[_pv_aud_k] = _aud_pdf_s3(_s3_bytes, view_lg)
                            _pv_aud = st.session_state[_pv_aud_k]
                            if isinstance(_pv_aud, dict) and not _pv_aud.get("ok", True):
                                st.error(
                                    f"🚨 **Language Script Mismatch Detected in {code_to_label.get(view_lg, view_lg)} PDF!** "
                                    f"Expected **{_pv_aud.get('expected_script')}**, but sampled pages contain "
                                    f"**{_pv_aud.get('detected_script')}** (pages: {_pv_aud.get('mismatched_pages')}). "
                                    "This was caused by stale cross-language cache entries from an earlier run."
                                )
                                _src_pdf_p = str(_s3_lang_bundle.get("input_pdf_path") or "").strip()
                                if _src_pdf_p and Path(_src_pdf_p).is_file():
                                    if st.button(
                                        f"🔄 Re-Translate {code_to_label.get(view_lg, view_lg)} Cleanly (Purge Stale Cache)",
                                        type="primary",
                                        key=f"step3_retranslate_clean_{view_lg}",
                                    ):
                                        _re_ctx = auth_db.mint_verified_context_for_session(session_token)
                                        _re_bytes = Path(_src_pdf_p).read_bytes()
                                        _re_fn = str(_s3_lang_bundle.get("original_filename") or multi_bundle.get("original_filename") or "document.pdf")
                                        _re_jid = get_default_background_job_runner().start_job(
                                            tenant_id=current_user.tenant_id,
                                            user_id=current_user.user_id,
                                            job_id=_re_ctx.job_id,
                                            original_filename=_re_fn,
                                            source_lang=str(multi_bundle.get("source_lang") or "eng"),
                                            target_langs=[view_lg],
                                            book_context=str(_s3_lang_bundle.get("book_context") or Path(_re_fn).stem),
                                            runner_fn=run_multilang_processing_stages,
                                            runner_kwargs={
                                                "file_bytes": _re_bytes,
                                                "original_filename": _re_fn,
                                                "source_lang": str(multi_bundle.get("source_lang") or "eng"),
                                                "target_langs": [view_lg],
                                                "mode": str(st.session_state.get("mode_choice", "offline")),
                                                "domain_profile": str(st.session_state.get("domain_profile", DEFAULT_DOMAIN_PROFILE)),
                                                "book_context": str(_s3_lang_bundle.get("book_context") or Path(_re_fn).stem),
                                                "ctx": _re_ctx,
                                                "storage_manager": storage_manager,
                                                "settings": settings,
                                                "auth_db": auth_db,
                                                "speed_mode": str(st.session_state.get("speed_mode", "balanced")),
                                                "max_workers": int(st.session_state.get("translate_convert_max_workers") or 2),
                                            },
                                            thread_registry=get_default_thread_registry(),
                                            auth_db=auth_db,
                                            job_coordinator=get_default_job_coordinator(),
                                            input_bytes=_re_bytes,
                                            total_units=int(multi_bundle.get("page_count") or 0),
                                            queue_if_busy=True,
                                        )
                                        if _re_jid:
                                            st.session_state["active_bg_job_id"] = _re_jid
                                            st.session_state["active_journey_job_id"] = _re_jid
                                            st.session_state["pipeline_step"] = 2
                                            st.rerun()

                        def _on_s3_rebuild(updated_pages: List[Dict[str, Any]], rebuilt_art: Dict[str, Any], _lg: str = view_lg) -> None:
                            multi_bundle["languages"][_lg]["pages"] = updated_pages
                            multi_bundle["languages"][_lg]["exact_copy_artifact"] = {
                                **multi_bundle["languages"][_lg]["exact_copy_artifact"],
                                "bytes": rebuilt_art["bytes"],
                                "filename": rebuilt_art["filename"],
                                "mime": rebuilt_art["mime"],
                                "format_ext": rebuilt_art["format_ext"],
                                "preserved_images": int(rebuilt_art.get("preserved_images", 0)),
                            }

                        if _s3_bytes:
                            _render_predownload_viewer_and_hitl(
                                st,
                                file_bytes=_s3_bytes,
                                filename=_s3_art["filename"],
                                mime=_s3_art["mime"],
                                target_lang=view_lg,
                                key_prefix=f"step3_viewer_{view_lg}",
                                pages=_s3_lang_bundle.get("pages"),
                                source_pdf_path=_s3_lang_bundle.get("input_pdf_path"),
                                exact_pdf_mode=(_s3_art.get("format_ext") == ".pdf"),
                                edition_of=(current_user.tenant_id, str(multi_bundle.get("book_context") or multi_bundle.get("doc_stem") or ""), storage_manager.base_dir),
                                on_accept_rebuild=_on_s3_rebuild,
                            )
                        else:
                            st.warning(_s3_err or "Preview file unavailable.")
                    if nyayaflow_sends:
                        with st.expander("📤 Send to NyayaFlow Case (Auto-Route to Legal Stage)", expanded=False):
                            try:
                                from nyayaflow.ingestion_contract import (
                                    build_contract_from_bundle,
                                    ingest_translator_contract,
                                    suggest_target_stage_and_slot,
                                )
                                from nyayaflow.stage_blueprint import STAGE_BLUEPRINTS
                                from services.nyayaflow_fleet_controller import (
                                    is_remote_nyayaflow_bridge_active as _is_s3_nf_rem,
                                    list_remote_nyayaflow_matters as _list_s3_nf_rem,
                                    push_bundle_to_remote_nyayaflow as _push_s3_nf_rem,
                                )

                                _s3_storage_root = settings.storage_root or (PROJECT_ROOT / "storage")
                                _s3_remote = _is_s3_nf_rem()
                                _s3_offline_err = ""
                                if _s3_remote:
                                    _rem_m_res = _list_s3_nf_rem(
                                        tenant_id=current_user.tenant_id,
                                        storage_root=_s3_storage_root,
                                        timeout_seconds=4.0,
                                    )
                                    if _rem_m_res.get("offline"):
                                        _s3_offline_err = str(_rem_m_res.get("error") or "")
                                    _nf_matters = list(_rem_m_res.get("matters") or [])
                                    _nf_db, _nf_rag = None, None
                                else:
                                    from nyayaflow.ui import get_tenant_nyayaflow_services
                                    _nf_db, _nf_rag = get_tenant_nyayaflow_services(
                                        _s3_storage_root,
                                        current_user.tenant_id,
                                    )
                                    _nf_matters = _nf_db.list_matters(current_user.tenant_id)

                                if _s3_offline_err:
                                    st.warning(_s3_offline_err)
                                else:
                                    _push_lg = exact_ready_langs[0]
                                    _push_contract = build_contract_from_bundle(
                                        multi_bundle,
                                        tenant_id=current_user.tenant_id,
                                        target_lang=_push_lg,
                                    )
                                    _sug = suggest_target_stage_and_slot(
                                        filename=_push_contract.original_filename,
                                        text=_push_contract.translated_text or _push_contract.original_text,
                                    )
                                    st.info(f"🤖 **AI Suggested Route:** `{_sug['stage_title']}` → `{_sug['slot_key']}` ({_sug['reason']})")
                                    pc1, pc2 = st.columns(2)
                                    with pc1:
                                        _m_opts = {"__new__": "➕ Quick-Create New Case from Document"}
                                        for _m in _nf_matters:
                                            _m_opts[_m["matter_id"]] = f"{_m['title']} ({_m.get('case_category', '')})"
                                        _chosen_mid = st.selectbox(
                                            "Target NyayaFlow Case",
                                            options=list(_m_opts.keys()),
                                            format_func=lambda k: _m_opts[k],
                                            key="tr_push_nf_mid",
                                        )
                                        _new_m_title = (
                                            st.text_input(
                                                "New Case Title",
                                                value=Path(_push_contract.original_filename).stem.replace("_", " "),
                                                key="tr_push_nf_new_t",
                                            )
                                            if _chosen_mid == "__new__"
                                            else ""
                                        )
                                    with pc2:
                                        _st_idx_sel = st.selectbox(
                                            "Target Stage (Override Optional)",
                                            options=[bp["stage_index"] for bp in STAGE_BLUEPRINTS],
                                            index=int(_sug["stage_index"]),
                                            format_func=lambda i: STAGE_BLUEPRINTS[i]["title"],
                                            key="tr_push_nf_stage",
                                        )
                                        _st_slots = STAGE_BLUEPRINTS[_st_idx_sel]["slots"]
                                        _slot_keys = [s["slot_key"] for s in _st_slots]
                                        _def_s_idx = _slot_keys.index(_sug["slot_key"]) if _sug["slot_key"] in _slot_keys else 0
                                        _slot_sel = st.selectbox(
                                            "Target Document Slot",
                                            options=_slot_keys,
                                            index=_def_s_idx,
                                            format_func=lambda sk: next(s["label"] for s in _st_slots if s["slot_key"] == sk),
                                            key="tr_push_nf_slot",
                                        )
                                    if st.button("✅ Confirm & Ingest into NyayaFlow Case", type="primary", key="tr_push_nf_confirm"):
                                        if _s3_remote:
                                            _rem_ing = _push_s3_nf_rem(
                                                multi_bundle=multi_bundle,
                                                tenant_id=current_user.tenant_id,
                                                user_id=current_user.user_id,
                                                target_lang=_push_lg,
                                                storage_root=_s3_storage_root,
                                                matter_id=_chosen_mid,
                                                new_matter_title=(_new_m_title or _push_contract.original_filename).strip(),
                                                stage_index=int(_st_idx_sel),
                                                slot_key=str(_slot_sel),
                                            )
                                            if not _rem_ing.get("ok"):
                                                st.warning(_rem_ing.get("error") or "Dedicated NyayaFlow Server is offline.")
                                            else:
                                                st.session_state["nf_active_matter_id"] = _rem_ing.get("matter_id", "")
                                                st.success(f"✅ {_rem_ing.get('prompt_review_message')}")
                                        else:
                                            assert _nf_db is not None and _nf_rag is not None
                                            target_mid = _chosen_mid
                                            if target_mid == "__new__":
                                                created_m = _nf_db.create_matter(
                                                    tenant_id=current_user.tenant_id,
                                                    title=(_new_m_title or _push_contract.original_filename).strip(),
                                                    client_name=current_user.full_name or current_user.username,
                                                    opposite_party="Opposite Party",
                                                    case_category="Civil / Commercial Recovery Suit",
                                                    owner_user_id=current_user.user_id,
                                                )
                                                target_mid = created_m["matter_id"]
                                            ing_res = ingest_translator_contract(
                                                _nf_db,
                                                _nf_rag,
                                                auth_db=auth_db,
                                                contract=_push_contract,
                                                matter_id=target_mid,
                                                stage_index=int(_st_idx_sel),
                                                slot_key=str(_slot_sel),
                                                actor_user_id=current_user.user_id,
                                            )
                                            st.session_state["nf_active_matter_id"] = target_mid
                                            st.session_state["nf_guided_stage_idx"] = int(_st_idx_sel)
                                            request_tab_navigation(
                                                st.session_state,
                                                "nyayaflow",
                                                notice=f"✅ {ing_res['prompt_review_message']}",
                                            )
                                            st.rerun()
                            except Exception as _nf_push_exc:
                                st.error(f"Ingestion failed: {sanitize_error_message(_nf_push_exc)}")
                    st.divider()
                _mb_orig_fn = str(
                    multi_bundle.get("original_filename")
                    or (multi_bundle["languages"].get(avail_langs[0]) or {}).get("original_filename")
                    or "document.pdf"
                )
                _mb_page_cnt = int(
                    multi_bundle.get("page_count")
                    or max(
                        (len((multi_bundle["languages"].get(lg) or {}).get("pages") or []) for lg in avail_langs),
                        default=0,
                    )
                )
                st.write(
                    f"**Document:** `{_mb_orig_fn}` · "
                    f"**Pages:** {_mb_page_cnt} · "
                    f"**Proofread:** {len(ready_langs)} / {len(avail_langs)} language(s)"
                )
                p13_summary = format_phase13_telemetry_summary(
                    multi_bundle.get("router_telemetry"),
                    multi_bundle.get("batch_telemetry"),
                    multi_bundle.get("layout_telemetry"),
                    speed_mode=st.session_state.get("speed_mode", "balanced"),
                )
                t_c1, t_c2, t_c3, t_c4 = st.columns(4)
                t_c1.metric("⚡ Routing", p13_summary["routing_label"], p13_summary["speed_mode_label"])
                t_c2.metric("🧠 TM / Dedup Hit Rate", f"{p13_summary['hit_rate_pct']:.1f}%", f"{p13_summary['cache_hits']} cached")
                t_c3.metric("🚀 Throughput", f"{p13_summary['pages_per_min']} pg/min", f"{p13_summary['ms_per_page']} ms/pg")
                t_c4.metric("📐 Graphic Overlap", f"{p13_summary['collision_count']} collisions", "100% deterministic")

                first_pq = (multi_bundle["languages"].get(avail_langs[0]) or {}).get("publishing_quality") if avail_langs else None
                if first_pq:
                    # From the pages, not the saved summary: older books saved a score that ignored failed polish.
                    first_bq = summarize_book_quality((multi_bundle["languages"].get(avail_langs[0]) or {}).get("pages") or [])
                    q_c1, q_c2, q_c3, q_c4 = st.columns(4)
                    q_c1.metric("🏆 Book Quality Score", f"{first_bq['book_score']} / 100", f"{first_bq['polished_pages']} of {first_bq['total_pages']} pages AI-polished", delta_color="off")
                    q_c2.metric("⚠️ Pages Not Ready", str(len(first_bq["open_pages"])), "Review in Studio", delta_color="off")
                    q_c3.metric("🧹 OCR & Dup Repairs", str(int(first_pq.get("ocr_repairs", 0)) + int(first_pq.get("duplicate_lines_removed", 0)) + int(first_pq.get("headers_removed", 0))), "Pre-translation")
                    q_c4.metric("📖 Book Bible Terms", str(first_pq.get("book_bible_terms", 0)), "Locked entities")
                    if first_bq["open_pages"]:
                        st.warning(describe_open_pages(first_bq))
                    _dm_bundle = multi_bundle["languages"].get(avail_langs[0]) or {}
                    _dm_rows = build_defect_map(_dm_bundle.get("pages") or [], _dm_bundle.get("exact_copy_artifact"))
                    if _dm_rows:
                        with st.expander(f"🗺️ Defect map: {len({r['page_number'] for r in _dm_rows})} pages to check"):
                            st.dataframe(_dm_rows, hide_index=True, width="stretch")
                            st.download_button(
                                "Download defect map", defect_map_csv(_dm_rows),
                                file_name="defect_map.csv", mime="text/csv", key="defect_map_btn",
                            )
                    if "ai_cost_inr" in first_pq:
                        st.caption(
                            f"AI cost for this language: ₹{first_pq['ai_cost_inr']:.2f} "
                            f"(limit ₹{first_pq['ai_cost_limit_inr']:.2f}). "
                            + (
                                f"{first_pq['stronger_model_pages']} pages were redone by the stronger model."
                                if "stronger_model_pages" in first_pq
                                else "This includes the book's share of the H100."
                            )
                        )

                # Priority 2: 1-Click Exportable Quality, Alignment & Human Sign-Off Report (.html)
                if avail_langs:
                    _sr_lg = avail_langs[0]
                    _sr_bundle = multi_bundle["languages"].get(_sr_lg) or {}
                    _sr_rep = build_signoff_report_from_lang_bundle(
                        _sr_bundle,
                        book_title=str(multi_bundle.get("original_filename") or "Translated Book"),
                        source_lang=str(multi_bundle.get("source_lang") or "eng"),
                        target_lang=_sr_lg,
                        tone_profile=str(st.session_state.get("humanizer_tone_profile", "natural_book")),
                    )
                    st.download_button(
                        label=f"📋 Download Quality & Human Sign-Off Report ({_sr_lg.upper()}, {_sr_rep['average_fluency_score']}/100)",
                        data=_sr_rep["html_report"].encode("utf-8"),
                        file_name=f"{sanitize_stem(multi_bundle.get('doc_stem', 'book'))}_{_sr_lg}_signoff_report.html",
                        mime="text/html",
                        on_click="ignore",
                        key=f"step3_dl_signoff_report_{_sr_lg}",
                    )
                    _vqa_orig_p = _sr_bundle.get("input_pdf_path")
                    _vqa_art = (multi_bundle.get("exact_artifacts") or {}).get(_sr_lg) or {}
                    if _vqa_orig_p and Path(str(_vqa_orig_p)).is_file() and _vqa_art.get("format_ext") == ".pdf" and _vqa_art.get("bytes"):
                        with st.expander("🖼️ Visual Side-by-Side Page & Picture Label QA (Fast Single-Image Re-Render)", expanded=False):
                            from web.visual_qa_comparator import render_visual_page_and_image_qa_panel

                            def _on_vqa_pdf_upd(new_pdf_b: bytes, _lg_k: str = _sr_lg) -> None:
                                multi_bundle["exact_artifacts"][_lg_k]["bytes"] = new_pdf_b
                                st.session_state["multi_bundle"] = multi_bundle

                            render_visual_page_and_image_qa_panel(
                                st,
                                orig_pdf_bytes=Path(str(_vqa_orig_p)).read_bytes(),
                                trans_pdf_bytes=_vqa_art["bytes"],
                                total_pages=int(multi_bundle.get("page_count") or 1),
                                source_lang=str(multi_bundle.get("source_lang") or "eng"),
                                target_lang=_sr_lg,
                                key_prefix=f"step3_vqa_{_sr_lg}",
                                on_pdf_updated=_on_vqa_pdf_upd,
                                translate_texts_fn=lambda xs: list(xs),
                            )

                pcols = st.columns(max(1, len(avail_langs)))
                for col, lg in zip(pcols, avail_langs):
                    lb = multi_bundle["languages"][lg]
                    is_done = bool(lb.get("proofreading_complete"))
                    sug_count = len(lb.get("suggestions", []))
                    with col:
                        if is_done:
                            st.success(f"✅ **{code_to_label.get(lg, lg)}** — Proofreading Complete")
                        else:
                            st.warning(f"⏳ **{code_to_label.get(lg, lg)}** — {sug_count} suggestion(s)")
                            if st.button(f"Mark {lg.upper()} Complete", key=f"quick_proof_{lg}"):
                                mark_language_proofreading_complete(multi_bundle, lg, complete=True)
                                st.session_state["multi_bundle"] = multi_bundle
                                st.rerun()

                if not ready_langs:
                    st.info(
                        "Step 3: Open **📝 Page Editing Studio** to review editing suggestions, "
                        "adjust page alignment, optionally polish with local/online AI, and click "
                        "**✅ Mark Proofreading Complete** to unlock Step 4 Final Outcome & Publish."
                    )
                    if st.button("📝 Open Step 3: Page Editing Studio →", type="primary", key="step3_open_word_studio_btn"):
                        request_tab_navigation(st.session_state, "word")
                        st.rerun()

            if ready_langs:
                with st.container(border=True):
                    # ---- Guided Next-Step Hand-Off Strip (Translate -> Page Editing / Editorial Studio) ----
                    with st.container(border=True):
                        st.markdown("**Next Step — Proofread & Polish Your Converted Book:**")
                        nh1, nh2 = st.columns(2)
                        with nh1:
                            if st.button(
                                "📝 Open in Page Editing Studio →",
                                width="stretch",
                                key="step3_ready_open_word_btn",
                            ):
                                request_tab_navigation(st.session_state, "word")
                                st.rerun()
                        with nh2:
                            if ai_corr_studio_enabled:
                                if st.button(
                                    "➡️ Send Book to ✍️ Editorial Studio (Glossary, Human Review & EPUB 3)",
                                    width="stretch",
                                    key="step3_handoff_to_editorial_btn",
                                ):
                                    from services.editorial_studio import open_bundle_in_studio
                                    _s3_b = st.session_state.get("processed_bundle")
                                    if not (_s3_b and _s3_b.get("pages")) and isinstance(st.session_state.get("multi_bundle"), dict):
                                        _s3_lgs = st.session_state["multi_bundle"].get("languages") or {}
                                        _s3_b = next(iter(_s3_lgs.values()), None)
                                    if isinstance(_s3_b, dict) and _s3_b.get("pages"):
                                        open_bundle_in_studio(st.session_state, _s3_b)
                                        st.session_state["editorial_origin_route"] = "Translate & Convert (Step 3)"
                                        st.session_state["ed_active_stage"] = "correct"
                                        st.session_state["_pending_ai_corr_mode"] = "editorial"
                                        request_tab_navigation(
                                            st.session_state,
                                            "ai_corr",
                                            notice=f"➡️ Opened '{st.session_state['editorial_book_title']}' in **✍️ Editorial Studio**.",
                                        )
                                        st.rerun()

                    st.subheader("Step 4 — Save & Publish Proofread Documents")
                    col_fmt, col_save = st.columns(2)
                    with col_fmt:
                        chosen_formats = st.multiselect(
                            "Select Output Format(s)",
                            options=[
                                "precision_layout_pdf",
                                "seamless_copy",
                                "pdf",
                                "themed_pdf",
                                "animated_html",
                                "docx",
                                "xlsx",
                                "html",
                                "txt",
                                "md",
                                "zip",
                            ],
                            default=["seamless_copy", "docx", "xlsx", "zip"] if len(ready_langs) > 1 else ["seamless_copy", "docx", "xlsx"],
                            format_func=lambda f: {
                                "precision_layout_pdf": "📐 Precision Layout PDF (Formulas + Images + Columns)",
                                "seamless_copy": "📎 Seamless Copy (Exact Input Format + Page Alignment)",
                                "pdf": "📄 PDF (Layout-Preserved)",
                                "themed_pdf": "✨ Beautiful Themed PDF (Book Theme + Page Transitions)",
                                "animated_html": "🎞️ Animated Interactive Book (.html Flipbook)",
                                "docx": "📝 Word Document (.docx — Indents & Pictures)",
                                "xlsx": "📊 Excel Workbook (.xlsx — Paragraph Table)",
                                "html": "🌐 Web Page (.html — Responsive + Pictures)",
                                "txt": "📃 Plain Text (.txt, UTF-8)",
                                "md": "🧾 Markdown (.md)",
                                "zip": "📦 ZIP Bundle (All Selected Languages)",
                            }[f],
                        )
                        chosen_layout_engine = "auto"
                        if "precision_layout_pdf" in chosen_formats:
                            chosen_layout_engine = st.selectbox(
                                "Precision Layout PDF Engine",
                                options=["auto", "native_formula_math", "yanfu", "doctranslater"],
                                index=0,
                                key="step4_precision_layout_engine",
                                format_func=lambda e: {
                                    "auto": "🤖 Auto (Tier 2 Yanfu/DocTranslater if ready, else Tier 1 Native)",
                                    "native_formula_math": "⚡ Native Formula Math (Tier 1 — 0 extra RAM)",
                                    "yanfu": "📐 Yanfu (Tier 2 — Scanned/Academic PDFs via Bridge)",
                                    "doctranslater": "📐 DocTranslater (Tier 2 — Coordinate PDF via Bridge)",
                                }[e],
                                help="If Yanfu is installed via Self-Heal, Auto or Yanfu automatically starts the 127.0.0.1:8099 IndicTrans2 bridge.",
                            )
                    with col_save:
                        save_local_book = st.checkbox(
                            "Save to my local Book Folder",
                            value=True,
                            help="Stores files under your isolated tenant `books/<book_context>/<target_lang>/` folder.",
                        )
                        final_book_ctx = st.text_input(
                            "Book Folder Name",
                            value=multi_bundle.get("book_context", "my_book"),
                            disabled=(not save_local_book),
                        )
                        if save_local_book:
                            _mb_doc_stem = str(
                                multi_bundle.get("doc_stem")
                                or Path(str(multi_bundle.get("original_filename") or "my_book")).stem
                                or "my_book"
                            )
                            st.caption(
                                f"Local folder: `books/{sanitize_stem(final_book_ctx or _mb_doc_stem)}/<lang>/`"
                            )

                    if st.button(
                        f"🚀 Save & Publish ({len(ready_langs)} Proofread Language(s))",
                        type="primary",
                        disabled=(not chosen_formats),
                        key="step4_publish_btn",
                    ):
                        exp_prog = st.progress(0.0, text="Publishing proofread documents...")
                        try:
                            ctx_pub = auth_db.mint_verified_context_for_session(session_token)
                            pub_out = publish_multilang_documents(
                                multi_bundle,
                                export_formats=chosen_formats,
                                target_langs=ready_langs,
                                save_to_book_folder=save_local_book,
                                book_context=final_book_ctx,
                                layout_engine_preference=chosen_layout_engine,
                                auto_start_bridge=True,
                                ctx=ctx_pub,
                                storage_manager=storage_manager,
                                auth_db=auth_db,
                                progress_cb=lambda c, t, eta: exp_prog.progress(
                                    min(1.0, c / max(1, t)),
                                    text=f"Publishing page {c} of {t}...",
                                ),
                            )
                            exp_prog.progress(1.0, text="Publish complete!")
                            st.session_state["last_publish_result"] = pub_out
                            st.rerun()
                        except Exception as exc:
                            exp_prog.empty()
                            st.error(f"Publish failed: {sanitize_error_message(exc)}")

        # ---- Published Downloads & Warnings ----
        last_publish = st.session_state.get("last_publish_result")
        if last_publish:
            st.divider()
            with st.container(border=True):
                st.subheader("✅ Published & Ready to Download")
                for w in last_publish.get("warnings", []):
                    st.warning(w)
                if last_publish.get("saved_paths"):
                    st.success(
                        f"Saved {len(last_publish['saved_paths'])} file(s) to local book folder "
                        f"`books/{last_publish['book_context']}/<lang>/`."
                    )
                for _pl_lg, _pl_map in (last_publish.get("per_language") or {}).items():
                    _prec_art = _pl_map.get("precision_layout_pdf")
                    if _prec_art:
                        st.info(
                            f"📐 **Precision Layout PDF (`{_pl_lg}`):** "
                            f"engine=`{_prec_art.get('engine_used', 'native_formula_math')}` · "
                            f"preserved images=`{_prec_art.get('preserved_images', 0)}` · "
                            f"preserved formulas=`{_prec_art.get('preserved_formulas', 0)}` · "
                            f"collisions=`{_prec_art.get('collision_count', 0)}`"
                        )
                zip_art = last_publish.get("zip_artifact")
                if zip_art:
                    st.download_button(
                        label=f"📦 Download All Languages ZIP ({zip_art['filename']})",
                        data=zip_art["bytes"],
                        file_name=zip_art["filename"],
                        mime=zip_art["mime"],
                        type="primary",
                        key=f"dl_pub_zip_{zip_art['filename']}",
                    )
                pub_theme = last_publish.get("book_theme")
                if pub_theme:
                    st.caption(
                        f"🎨 **Detected Book Theme:** `{pub_theme.get('theme_name', 'Classic')}` · "
                        f"Accent `{pub_theme.get('accent_hex', '#1E477A')}` · "
                        f"Paper `{pub_theme.get('bg_hex', '#FCF9F3')}` · "
                        f"PDF Transition: `{pub_theme.get('pdf_transition_style', 'Fade')}` ({pub_theme.get('pdf_transition_duration', 0.55)}s)"
                    )
                anim_book = last_publish.get("animated_book_artifact")
                if anim_book:
                    st.download_button(
                        label=f"🎞️ Download Multi-Language Animated Book ({anim_book['filename']})",
                        data=anim_book["bytes"],
                        file_name=anim_book["filename"],
                        mime=anim_book["mime"],
                        key=f"dl_pub_anim_{anim_book['filename']}",
                    )
                    with st.expander("🎞️ Live Interactive Animated Book Preview", expanded=False):
                        try:
                            render_html_iframe(st, anim_book.get("html", ""), height=660)
                        except Exception:
                            st.info("Download the .html file above and open it in any browser for the full 3D animated book.")
                for lg, fmt_map in last_publish.get("per_language", {}).items():
                    st.markdown(f"**{code_to_label.get(lg, lg)}**")
                    if fmt_map:
                        dcols = st.columns(len(fmt_map))
                        for col, (fk, art) in zip(dcols, fmt_map.items()):
                            with col:
                                st.download_button(
                                    label=f"⬇️ {fk.upper()} ({art['filename']})",
                                    data=art["bytes"],
                                    file_name=art["filename"],
                                    mime=art["mime"],
                                    key=f"dl_pub_{lg}_{fk}_{art['filename']}",
                                )

                pub_per_lang = last_publish.get("per_language") or {}
                if pub_per_lang:
                    with st.expander("👁️ Preview & Validate Published Output Before Download (Human-in-the-Loop)", expanded=False):
                        pv_langs = list(pub_per_lang.keys())
                        pv_lg = (
                            pv_langs[0]
                            if len(pv_langs) == 1
                            else st.selectbox(
                                "Published Language",
                                options=pv_langs,
                                format_func=lambda x: code_to_label.get(x, x),
                                key="step4_hitl_lang",
                            )
                        )
                        pv_fmts = list((pub_per_lang.get(pv_lg) or {}).keys())
                        if pv_fmts:
                            pv_fk = st.selectbox(
                                "Published Format to Inspect",
                                options=pv_fmts,
                                format_func=lambda x: x.upper(),
                                key=f"step4_hitl_fmt_{pv_lg}",
                            )
                            pv_art = pub_per_lang[pv_lg][pv_fk]
                            _mb_lang = (multi_bundle.get("languages") or {}).get(pv_lg) if multi_bundle else None

                            def _on_s4_rebuild(
                                updated_pages: List[Dict[str, Any]],
                                rebuilt_art: Dict[str, Any],
                                _lg: str = pv_lg,
                                _fk: str = pv_fk,
                            ) -> None:
                                if multi_bundle and _lg in (multi_bundle.get("languages") or {}):
                                    multi_bundle["languages"][_lg]["pages"] = updated_pages
                                last_publish["per_language"][_lg][_fk] = {
                                    **last_publish["per_language"][_lg][_fk],
                                    "bytes": rebuilt_art["bytes"],
                                    "filename": rebuilt_art["filename"],
                                    "mime": rebuilt_art["mime"],
                                }

                            _render_predownload_viewer_and_hitl(
                                st,
                                file_bytes=pv_art["bytes"],
                                filename=pv_art["filename"],
                                mime=pv_art["mime"],
                                target_lang=pv_lg,
                                key_prefix=f"step4_viewer_{pv_lg}_{pv_fk}",
                                pages=_mb_lang.get("pages") if _mb_lang else None,
                                source_pdf_path=_mb_lang.get("input_pdf_path") if _mb_lang else None,
                                exact_pdf_mode=(pv_fk in ("precision_layout_pdf", "exact_pdf")),
                                edition_of=(current_user.tenant_id, str((multi_bundle or {}).get("book_context") or ""), storage_manager.base_dir),
                                on_accept_rebuild=_on_s4_rebuild,
                            )

    if active_main_tab == "books":
        st.subheader("📚 Book Library — Master Documents & Language Editions")
        st.caption(
            "Your canonical shelf grouped by Source Book. View previews, track every language edition, "
            "add new target languages without re-uploading, and download certified final files."
        )
        try:
            ctx_books = auth_db.mint_verified_context_for_session(session_token)
            grouped_books = list_saved_book_files(ctx_books, storage_manager)
            from services.book_lineage_store import get_book_lineage_store as _get_lin_tab
            _lineage_store = _get_lin_tab()
            _lin_sources = _lineage_store.list_source_books(current_user.tenant_id, limit=150)

            _sp_lib = None
            try:
                from services.runtime_secrets import get_runtime_secrets_service as _get_rts_lib
                _sp_lib = _get_rts_lib().get_spaces_client()
            except Exception:
                _sp_lib = None

            if not grouped_books and not _lin_sources:
                st.info("No books saved yet. Upload your first book in **📖 Translate & Convert** to populate your Book Library.")
                if st.button("📖 Go to Step 1: Translate & Convert →", type="primary", key="books_empty_go_translate"):
                    request_tab_navigation(st.session_state, "translate")
                    st.rerun()
            else:
                # ---- 🆕 Recently Converted Books Spotlight (Sorted Newest First + Clear Timestamps) ----
                from services.book_library_spotlight import build_recent_converted_books_feed as _build_recent_feed
                _recent_feed = _build_recent_feed(grouped_books or {}, limit=10)
                if _recent_feed:
                    with st.container(border=True):
                        st.markdown("#### 🆕 Recently Converted Books (Newest First)")
                        st.caption("Your latest translated deliverables sorted by exact conversion timestamp — download immediately in 1 click.")
                        for _rf_idx, _rf in enumerate(_recent_feed[:6]):
                            _rc1, _rc2, _rc3 = st.columns([2.6, 1.4, 1.1])
                            with _rc1:
                                _new_badge = "🆕 **NEW** · " if _rf["is_new"] else ""
                                st.markdown(
                                    f"{_new_badge}`{_rf['filename']}`  \n"
                                    f"🕒 **{_rf['timestamp_label']}** · `{_rf['format_badge']}` · `{_rf['lang_label']}` · `{_rf['size_kb']} KB`"
                                )
                            with _rc2:
                                st.caption(f"Folder: `{_rf['book_context']}`")
                            with _rc3:
                                try:
                                    _rf_path = Path(_rf["path"])
                                    _rf_sz = _rf_path.stat().st_size if _rf_path.is_file() else 0
                                    _rf_mb = _rf_sz / (1024.0 * 1024.0)
                                    _rf_tok = f"spot|{str(_rf_path)}"
                                    if _rf_sz <= 25 * 1024 * 1024 or st.session_state.get("_spotlight_prep_tok") == _rf_tok:
                                        _rf_bytes = _rf_path.read_bytes()
                                        st.download_button(
                                            f"⬇️ Download ({_rf_mb:.1f} MB)" if _rf_mb >= 1.0 else "⬇️ Download",
                                            data=_rf_bytes,
                                            file_name=_rf["filename"],
                                            mime=_mime_for_path(_rf_path),
                                            type="primary" if _rf_idx == 0 else "secondary",
                                            width="stretch",
                                            key=f"lib_spotlight_dl_{_rf_idx}_{_rf['filename']}",
                                        )
                                    else:
                                        if st.button(
                                            f"📦 Prepare ({_rf_mb:.0f} MB)",
                                            width="stretch",
                                            key=f"lib_spotlight_prep_{_rf_idx}_{_rf['filename']}",
                                        ):
                                            st.session_state["_spotlight_prep_tok"] = _rf_tok
                                            st.rerun()
                                except Exception:
                                    st.caption("Unavailable")

                # 1-Click Delete All Books toolbar (tenant-isolated, moves files to recoverable Trash + clears lineage)
                with st.container(border=True):
                    _da_msg = st.session_state.pop("_book_lib_delete_all_msg", None)
                    if _da_msg:
                        (st.warning if _da_msg[0] == "warning" else st.success)(_da_msg[1])
                    da1, da2 = st.columns([2.4, 1.3])
                    with da1:
                        _confirm_del_all_books = st.checkbox(
                            "Confirm: Delete ALL books & language editions in this workspace",
                            value=False,
                            key="book_lib_confirm_delete_all",
                        )
                    with da2:
                        if st.button(
                            "🗑️ Delete All Books",
                            type="primary" if _confirm_del_all_books else "secondary",
                            width="stretch",
                            disabled=not _confirm_del_all_books,
                            key="book_lib_delete_all_btn",
                        ):
                            _paths_to_del: List[Path] = []
                            _seen_del: set = set()
                            for _bk_node in (grouped_books or {}).values():
                                if isinstance(_bk_node, dict):
                                    for _bucket_k in ("sources", "converted"):
                                        for _item_d in (_bk_node.get(_bucket_k) or []):
                                            _p_raw = str(_item_d.get("path") or "") if isinstance(_item_d, dict) else str(_item_d or "")
                                            if _p_raw and _p_raw not in _seen_del:
                                                _seen_del.add(_p_raw)
                                                _paths_to_del.append(Path(_p_raw))
                                elif isinstance(_bk_node, (list, tuple)):
                                    for _item_d in _bk_node:
                                        _p_raw = str(_item_d.get("path") or "") if isinstance(_item_d, dict) else str(_item_d or "")
                                        if _p_raw and _p_raw not in _seen_del:
                                            _seen_del.add(_p_raw)
                                            _paths_to_del.append(Path(_p_raw))
                            for _sb_del in (_lineage_store.list_source_books(current_user.tenant_id, limit=500) or []):
                                _sp_raw = str(_sb_del.get("stored_path") or "")
                                if _sp_raw and _sp_raw not in _seen_del:
                                    _seen_del.add(_sp_raw)
                                    _paths_to_del.append(Path(_sp_raw))

                            _del_files_cnt = 0
                            _del_errs: List[str] = []
                            for _fp_real in _paths_to_del:
                                if not _fp_real.is_file():
                                    continue
                                try:
                                    soft_delete_book_file(_fp_real, ctx=ctx_books, storage_manager=storage_manager)
                                    _del_files_cnt += 1
                                except Exception as _del_e:
                                    _del_errs.append(f"{_fp_real.name}: {type(_del_e).__name__}")
                            _del_lin_cnt = _lineage_store.delete_all_books_for_tenant(current_user.tenant_id)
                            st.session_state.pop("active_source_book_id", None)
                            st.session_state.pop("_spotlight_prep_tok", None)
                            st.session_state["library_history_revision"] = int(st.session_state.get("library_history_revision") or 0) + 1
                            # Keep the result visible AFTER st.rerun() (previously it was wiped instantly)
                            if _del_errs:
                                st.session_state["_book_lib_delete_all_msg"] = (
                                    "warning",
                                    f"Deleted {_del_files_cnt} file(s), {_del_lin_cnt} catalog record(s). Skipped {len(_del_errs)}: {', '.join(_del_errs[:3])}",
                                )
                            else:
                                st.session_state["_book_lib_delete_all_msg"] = (
                                    "success",
                                    f"🗑️ Deleted all books ({_del_files_cnt} file(s) moved to 7-day recoverable Trash, {_del_lin_cnt} catalog record(s) cleared).",
                                )
                            st.session_state.pop("book_lib_confirm_delete_all", None)
                            st.rerun()

                if grouped_books:
                    dup_scan = detect_duplicate_books(grouped_books)
                    if dup_scan["has_duplicates"]:
                        with st.container(border=True):
                            dc1, dc2 = st.columns([2.6, 1.4])
                            with dc1:
                                st.warning(
                                    f"⚠️ Detected **{dup_scan['duplicate_count']} duplicate book file(s)** "
                                    f"across {len(dup_scan['duplicate_groups'])} group(s) "
                                    f"(`{dup_scan['freed_bytes'] / 1024:.1f} KB` reclaimable). "
                                    "Keep only the newest version and move older copies to recoverable Trash."
                                )
                            with dc2:
                                st.write("")
                                if st.button(
                                    f"🧹 Merge / Remove {dup_scan['duplicate_count']} Duplicate(s)",
                                    type="primary",
                                    width="stretch",
                                    key="book_lib_dedup_btn",
                                ):
                                    dedup_res = deduplicate_book_library(
                                        grouped_books,
                                        ctx=ctx_books,
                                        storage_manager=storage_manager,
                                        soft_delete_fn=soft_delete_book_file,
                                    )
                                    st.session_state["library_history_revision"] = int(st.session_state.get("library_history_revision") or 0) + 1
                                    st.success(
                                        f"🧹 Cleaned {dedup_res['removed_count']} older duplicate file(s) "
                                        f"(`{dedup_res['freed_bytes'] / 1024:.1f} KB` moved to 7-day recoverable Trash). Latest copies preserved!"
                                    )
                                    st.rerun()
                            with st.expander("Inspect detected duplicates (Keep Latest vs Remove Older)", expanded=False):
                                st.dataframe(
                                    [
                                        {
                                            "Reason": g["reason"],
                                            "Keep (Latest)": g["keep"].name,
                                            "Remove (Older Copies)": ", ".join(p.name for p in g["remove"]),
                                            "Reclaimable (KB)": round(g["freed_bytes"] / 1024.0, 1),
                                        }
                                        for g in dup_scan["duplicate_groups"]
                                    ],
                                    width="stretch",
                                    hide_index=True,
                                )

                # Consume pending filter / focus-book handoffs BEFORE widgets instantiate
                _lib_url_f = read_url_nav_filters(st.query_params, valid_tab_keys)
                if st.session_state.pop("_pending_books_reset_filters", False):
                    st.session_state["book_lib_search_q"] = ""
                    st.session_state["book_lib_status_filter"] = "all"
                    st.session_state["book_lib_focus_book"] = ""
                else:
                    if "_pending_books_focus_book" in st.session_state:
                        st.session_state["book_lib_focus_book"] = str(st.session_state.pop("_pending_books_focus_book") or "")
                    elif "book_lib_focus_book" not in st.session_state and _lib_url_f.get("book"):
                        st.session_state["book_lib_focus_book"] = _lib_url_f["book"]
                    if "book_lib_search_q" not in st.session_state and _lib_url_f.get("q"):
                        st.session_state["book_lib_search_q"] = _lib_url_f["q"]
                    if "book_lib_status_filter" not in st.session_state and _lib_url_f.get("status") in ("all", "ready", "review", "converting", "recovery", "source_only"):
                        st.session_state["book_lib_status_filter"] = _lib_url_f["status"]

                _lib_bg_jobs = bg_runner.list_jobs(current_user.tenant_id, include_page_bodies=False, user_id=current_user.user_id)
                _lib_dur_jobs = []
                if _durable_store is not None:
                    try:
                        _lib_dur_jobs = _durable_store.list_jobs_for_user(
                            user_id=current_user.user_id,
                            tenant_id=current_user.tenant_id,
                            limit=80,
                        )
                    except Exception as _ld_exc:
                        from services.runtime_incident_store import record_runtime_incident as _rec_inc_lib
                        _rec_inc_lib("web_app", "book_library.list_jobs_for_user", _ld_exc)
                        _lib_dur_jobs = []
                _lib_hist_jobs = auth_db.list_jobs_for_tenant(current_user.tenant_id, limit=80)

                # Search, Status Filter & View Mode Strip
                lf1, lf2, lf3 = st.columns([2.2, 1.4, 1.4])
                with lf1:
                    _lib_q = st.text_input(
                        "Search Book Library",
                        placeholder="🔍 Search by book title, author, filename, or language...",
                        label_visibility="collapsed",
                        key="book_lib_search_q",
                    )
                with lf2:
                    _lib_status_f = st.selectbox(
                        "Filter by Status",
                        options=["all", "ready", "review", "converting", "recovery", "source_only"],
                        format_func=lambda s: {
                            "all": "All Statuses",
                            "ready": "✅ Final Ready",
                            "review": "📝 Needs Review / Proofread",
                            "converting": "🔄 Converting / Active",
                            "recovery": "⚠️ Needs Recovery",
                            "source_only": "📄 Source Only",
                        }[s],
                        label_visibility="collapsed",
                        key="book_lib_status_filter",
                    )
                with lf3:
                    _lib_view_mode = st.radio(
                        "Library View",
                        options=["tree", "flat"],
                        format_func=lambda m: "🌳 Book Shelf" if m == "tree" else "📋 Flat File List",
                        horizontal=True,
                        key="book_lib_view_mode",
                        label_visibility="collapsed",
                    )

                _lib_focus_book = str(st.session_state.get("book_lib_focus_book") or "").strip()
                write_url_nav_filters(
                    st.query_params,
                    tab="books",
                    q=_lib_q,
                    status=_lib_status_f,
                    book=_lib_focus_book,
                )

                _shelf = build_unified_book_shelf(
                    grouped_books,
                    source_books=_lin_sources,
                    durable_jobs=_lib_dur_jobs,
                    bg_jobs=_lib_bg_jobs,
                    history_jobs=_lib_hist_jobs,
                    nyayaflow_enabled=nyayaflow_sends,
                    spaces_available=_sp_lib is not None,
                    search_query=_lib_q,
                    status_filter=_lib_status_f,
                    focus_book=_lib_focus_book,
                )
                _tsum = _shelf["summary"]
                tm1, tm2, tm3, tm4 = st.columns(4)
                tm1.metric("📚 Source Books", _tsum["total_books"])
                tm2.metric("🌐 Language Editions", _tsum["total_editions"])
                tm3.metric("✅ Final Ready", _tsum["ready_editions"])
                tm4.metric("📝 Needs Review", _tsum["review_editions"])

                if _shelf["has_active_filters"]:
                    _af1, _af2 = st.columns([3.2, 1.0])
                    with _af1:
                        _f_desc = []
                        if _lib_focus_book:
                            _f_desc.append(f"Book: `{_lib_focus_book}`")
                        if _lib_q:
                            _f_desc.append(f"Search: `{_lib_q}`")
                        if _lib_status_f != "all":
                            _f_desc.append(f"Status: `{_lib_status_f}`")
                        st.info(f"🔎 Showing **{len(_shelf['books'])} of {_shelf['all_books_count']}** book(s) — " + " · ".join(_f_desc))
                    with _af2:
                        if st.button("✖ Reset Filters", width="stretch", key="books_reset_filters_btn"):
                            st.session_state["_pending_books_reset_filters"] = True
                            write_url_nav_filters(st.query_params, tab="books", q="", status="all", book="")
                            st.rerun()

                def _render_inline_book_preview(
                    _pv_fpath: Path,
                    _pv_book_name: str,
                    _pv_rel_label: str,
                    _pv_dl_fmt: str,
                    _pv_view_tag: str,
                ) -> None:
                    _tok = f"{str(_pv_fpath)}|{_pv_dl_fmt}"
                    if st.session_state.get("active_book_preview_token") != _tok:
                        return
                    with st.container(border=True):
                        hdr_v1, hdr_v2 = st.columns([4.0, 0.8])
                        with hdr_v1:
                            st.markdown(f"**👁️ Pre-Download Viewer — `{_pv_rel_label}` (`{_pv_dl_fmt.upper()}`)**")
                        with hdr_v2:
                            if st.button("✖ Close", key=f"close_prev_{_pv_view_tag}_{_pv_book_name}_{_pv_rel_label}"):
                                st.session_state.pop("active_book_preview_token", None)
                                st.session_state.pop("active_book_preview_override", None)
                                st.rerun()
                        ov = st.session_state.get("active_book_preview_override")
                        if ov and ov.get("token") == _tok:
                            pv_bytes = ov["bytes"]
                            pv_name = ov["filename"]
                            pv_mime = ov["mime"]
                            pv_pages = ov.get("pages")
                        else:
                            _res_pv = resolve_fresh_download_artifact(
                                _pv_fpath,
                                _pv_dl_fmt,
                                ctx=ctx_books,
                                storage_manager=storage_manager,
                                spaces_client=_sp_lib,
                                book_slug=_pv_book_name,
                            )
                            if not _res_pv.get("ok"):
                                st.error(str(_res_pv.get("error_message") or "Preview could not be loaded."))
                                return
                            pv_bytes = _res_pv["bytes"]
                            pv_name = _res_pv["filename"]
                            pv_mime = _res_pv["mime"]
                            pv_pages = None

                        inferred_lg = (
                            _pv_fpath.parent.name.lower()
                            if _pv_fpath.parent.name.lower() in SUPPORTED_LANGUAGES
                            else "hin"
                        )

                        def _on_lib_rebuild(
                            updated_pages: List[Dict[str, Any]],
                            rebuilt_art: Dict[str, Any],
                            _t: str = _tok,
                        ) -> None:
                            st.session_state["active_book_preview_override"] = {
                                "token": _t,
                                "bytes": rebuilt_art["bytes"],
                                "filename": rebuilt_art["filename"],
                                "mime": rebuilt_art["mime"],
                                "pages": updated_pages,
                            }

                        def _save_lib_validated(
                            val_bytes: bytes,
                            val_name: str,
                            _dir: Path = _pv_fpath.parent,
                        ) -> str:
                            stem_v = sanitize_stem(Path(val_name).stem)
                            ext_v = Path(val_name).suffix or ".pdf"
                            out_name = f"{stem_v}_validated{ext_v}"
                            out_p = resolve_within(_dir, out_name)
                            storage_manager.verify_path_ownership(out_p, context=ctx_books, require_job=False)
                            atomic_write_bytes(out_p, val_bytes)
                            return out_name

                        try:
                            _render_predownload_viewer_and_hitl(
                                st,
                                file_bytes=pv_bytes,
                                filename=pv_name,
                                mime=pv_mime,
                                target_lang=inferred_lg,
                                key_prefix=f"lib_viewer_{_pv_view_tag}_{_pv_book_name}_{_pv_rel_label}_{_pv_dl_fmt}",
                                pages=pv_pages,
                                on_accept_rebuild=_on_lib_rebuild,
                                save_validated_cb=_save_lib_validated,
                                edition_of=(current_user.tenant_id, _pv_book_name, storage_manager.base_dir),
                            )
                        except Exception as pv_exc:
                            st.error(f"Preview failed: {sanitize_error_message(pv_exc)}")

                def _render_edition_row(
                    _bname: str,
                    _c_item: Dict[str, Any],
                    _row_prefix: str,
                    _view_tag: str,
                ) -> None:
                    fpath = Path(_c_item["path"])
                    rel_label = str(_c_item.get("rel_label") or fpath.name)
                    fpath_str = str(fpath)
                    caps = _c_item.get("available_actions") or {}
                    _can_dl = bool(caps.get("can_download_original"))
                    _row_key_base = f"{_view_tag}_{_bname}_{rel_label}"

                    t1, t_fmt, t_prev, t_act, t_tr = st.columns([2.15, 1.0, 0.72, 1.15, 0.78])
                    with t1:
                        st.markdown(
                            f"`{_row_prefix}` **{_c_item['name']}**  \n"
                            f"&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;{_c_item['status']} · Lang: `{_c_item['language']}` · `{_c_item['size_kb']} KB`"
                        )
                    with t_fmt:
                        if _can_dl:
                            dl_fmt = st.selectbox(
                                "Format",
                                options=["original", "pdf", "docx", "xlsx", "html", "txt", "md"],
                                format_func=lambda fmt: {
                                    "original": f"Original ({fpath.suffix.lstrip('.').upper() or 'FILE'})",
                                    "pdf": "📄 PDF",
                                    "docx": "📝 DOCX",
                                    "xlsx": "📊 EXCEL",
                                    "html": "🌐 HTML",
                                    "txt": "📃 TXT",
                                    "md": "🧾 MD",
                                }[fmt],
                                label_visibility="collapsed",
                                key=f"fmt_{_row_key_base}",
                            )
                        else:
                            dl_fmt = "original"
                            st.caption(caps.get("disabled_reason") or "📝 Proofread first")
                    with t_prev:
                        prev_token = f"{fpath_str}|{dl_fmt}"
                        if st.button(
                            "👁️ View",
                            key=f"view_{_row_key_base}",
                            disabled=not bool(caps.get("can_view_preview")),
                            width="stretch",
                        ):
                            st.session_state["active_book_preview_token"] = prev_token
                            st.session_state.pop("active_book_preview_override", None)
                            st.rerun()
                    with t_act:
                        if _can_dl:
                            _f_size_b = fpath.stat().st_size if fpath.is_file() else 0
                            _f_size_mb = _f_size_b / (1024.0 * 1024.0)
                            _size_tag = f" ({_f_size_mb:.1f} MB)" if _f_size_mb >= 1.0 else (f" ({max(1, _f_size_b // 1024)} KB)" if _f_size_b > 0 else "")
                            _prep_cache_file = fpath.parent / ".prepared_exports" / f"{fpath.stem}.{dl_fmt}"
                            _has_disk_prep = (
                                dl_fmt != "original"
                                and fpath.is_file()
                                and _prep_cache_file.is_file()
                                and _prep_cache_file.stat().st_mtime >= fpath.stat().st_mtime
                            )
                            _instant_orig = (dl_fmt == "original" and _f_size_b <= 10 * 1024 * 1024)
                            prep_token = f"{fpath_str}|{dl_fmt}"
                            _exp_st: Dict[str, Any] = {"state": "idle"}
                            if dl_fmt != "original" and not _has_disk_prep:
                                _exp_st = start_or_poll_prepared_export(
                                    fpath,
                                    dl_fmt,
                                    ctx=ctx_books,
                                    storage_manager=storage_manager,
                                    trigger=False,
                                )
                                if _exp_st.get("state") == "ready":
                                    _has_disk_prep = True
                                elif (
                                    _exp_st.get("state") == "idle"
                                    and st.session_state.get("prepared_book_dl_token") == prep_token
                                ):
                                    _exp_st = start_or_poll_prepared_export(
                                        fpath,
                                        dl_fmt,
                                        ctx=ctx_books,
                                        storage_manager=storage_manager,
                                        trigger=True,
                                    )

                            if _instant_orig or _has_disk_prep or (
                                dl_fmt == "original"
                                and st.session_state.get("prepared_book_dl_token") == prep_token
                            ):
                                _dl_res = resolve_fresh_download_artifact(
                                    fpath,
                                    dl_fmt,
                                    ctx=ctx_books,
                                    storage_manager=storage_manager,
                                    spaces_client=_sp_lib,
                                    book_slug=_bname,
                                )
                                if _dl_res.get("ok"):
                                    st.download_button(
                                        label=f"⬇️ {dl_fmt.upper() if dl_fmt != 'original' else 'Download'}{_size_tag}",
                                        data=_dl_res["bytes"],
                                        file_name=_dl_res["filename"],
                                        mime=_dl_res["mime"],
                                        type="primary",
                                        width="stretch",
                                        key=f"dl_{_row_key_base}_{dl_fmt}",
                                    )
                                else:
                                    st.error(str(_dl_res.get("error_message") or "Download failed."))
                            elif dl_fmt != "original" and _exp_st.get("state") == "running":
                                if st.button(
                                    f"⏳ Preparing {dl_fmt.upper()}… ({int(_exp_st.get('elapsed_s', 0))}s) · Refresh",
                                    width="stretch",
                                    key=f"prep_run_{_row_key_base}_{dl_fmt}",
                                ):
                                    st.rerun()
                            elif dl_fmt != "original" and _exp_st.get("state") == "error":
                                st.error(str(_exp_st.get("error_message") or "Export failed."))
                                if st.button(
                                    f"📦 Retry {dl_fmt.upper()}",
                                    width="stretch",
                                    key=f"prep_retry_{_row_key_base}_{dl_fmt}",
                                ):
                                    start_or_poll_prepared_export(
                                        fpath,
                                        dl_fmt,
                                        ctx=ctx_books,
                                        storage_manager=storage_manager,
                                        trigger=True,
                                    )
                                    st.session_state["prepared_book_dl_token"] = prep_token
                                    st.rerun()
                            else:
                                # Large legacy PDF (>10 MB) or uncached cross-format export: offer 1-click Compress or non-blocking Prepare
                                if dl_fmt == "original" and fpath.suffix.lower() == ".pdf" and _f_size_mb > 25.0:
                                    if st.button(
                                        f"🗜️ Shrink & Download ({_f_size_mb:.0f} MB)",
                                        type="primary",
                                        width="stretch",
                                        key=f"shrink_{_row_key_base}",
                                        help="Subsets embedded Noto fonts and deduplicates PDF objects (typically shrinks 270 MB -> ~10 MB) for instant 1-click download.",
                                    ):
                                        from exporters.layout_math import compress_existing_pdf_file as _cmp_pdf
                                        with st.spinner("Compressing PDF (subsetting fonts & deduplicating objects)..."):
                                            _cmp_res = _cmp_pdf(fpath)
                                        if _cmp_res.get("ok"):
                                            st.session_state["prepared_book_dl_token"] = prep_token
                                            st.toast(
                                                f"🗜️ Shrunk PDF from {_cmp_res['before_mb']:.1f} MB → {_cmp_res['after_mb']:.1f} MB!"
                                            )
                                            st.rerun()
                                        else:
                                            st.session_state["prepared_book_dl_token"] = prep_token
                                            st.rerun()
                                elif st.button(
                                    f"📦 Prepare {dl_fmt.upper() if dl_fmt != 'original' else 'Download'}{_size_tag}".strip(),
                                    width="stretch",
                                    key=f"prep_{_row_key_base}_{dl_fmt}",
                                ):
                                    if dl_fmt != "original":
                                        start_or_poll_prepared_export(
                                            fpath,
                                            dl_fmt,
                                            ctx=ctx_books,
                                            storage_manager=storage_manager,
                                            trigger=True,
                                        )
                                    st.session_state["prepared_book_dl_token"] = prep_token
                                    st.rerun()
                        elif caps.get("primary_action") in ("open_live", "open_recovery"):
                            if st.button(
                                caps.get("primary_label") or "🔄 Open Progress →",
                                type="primary",
                                width="stretch",
                                key=f"act_live_{_row_key_base}",
                            ):
                                if caps.get("target_journey_job_id"):
                                    st.session_state["active_journey_job_id"] = caps["target_journey_job_id"]
                                    st.session_state["active_bg_job_id"] = caps["target_journey_job_id"]
                                request_tab_navigation(st.session_state, "translate")
                                st.rerun()
                        else:
                            if st.button(
                                caps.get("primary_label") or "📝 Proofread & Finalize →",
                                type="primary",
                                width="stretch",
                                key=f"tree_next_proof_{_bname}_{rel_label}" if _view_tag == "tree" else f"flat_next_proof_{_bname}_{rel_label}",
                                help=caps.get("disabled_reason") or "Open this exact file in Page Editing Studio to unlock Download.",
                            ):
                                try:
                                    _ld_row = load_local_file_into_editor_bundle(
                                        str(fpath),
                                        ctx=ctx_books,
                                        storage_manager=storage_manager,
                                    )
                                    _ld_row["origin_route"] = f"Book Library ({fpath.name})"
                                    _ld_row["local_file_path"] = str(fpath)
                                    st.session_state["studio_local_bundle"] = _ld_row
                                    st.session_state["_pending_studio_source_mode"] = "local_file"
                                    st.session_state.pop("word_active_page", None)
                                    request_tab_navigation(
                                        st.session_state,
                                        "word",
                                        notice=f"📝 Loaded `{fpath.name}` into **Page Editing Studio** — complete proofreading to unlock Download!",
                                    )
                                    st.rerun()
                                except Exception as _row_exc:
                                    st.error(f"Could not open file in Studio: {sanitize_error_message(_row_exc)}")
                    with t_tr:
                        if st.session_state.get("_pending_delete_book_path") == fpath_str:
                            _cf1, _cf2 = st.columns(2)
                            with _cf1:
                                if st.button("✅", key=f"cf_del_{_row_key_base}", help="Confirm move to 7-day Trash", type="primary"):
                                    delete_book_artifact_atomically(
                                        fpath,
                                        ctx=ctx_books,
                                        storage_manager=storage_manager,
                                        session_state=st.session_state,
                                        lineage_store=_lineage_store,
                                    )
                                    st.success(f"Moved `{fpath.name}` to 7-day recoverable Trash.")
                                    st.rerun()
                            with _cf2:
                                if st.button("✖", key=f"cn_del_{_row_key_base}", help="Cancel delete"):
                                    st.session_state.pop("_pending_delete_book_path", None)
                                    st.rerun()
                        else:
                            if st.button("🗑️", key=f"trash_{_row_key_base}", help="Move to 7-day Trash (asks confirmation)", width="stretch"):
                                st.session_state["_pending_delete_book_path"] = fpath_str
                                st.rerun()

                    # Optional NyayaFlow handoff pill when module is ON & file is ready
                    if caps.get("can_send_to_nyayaflow"):
                        if st.button(
                            "⚖️ Send to NyayaFlow Case",
                            key=f"nyaya_{_row_key_base}",
                        ):
                            try:
                                from nyayaflow.pending_import import queue_saved_file

                                queue_saved_file(
                                    st.session_state, fpath_str, ctx=ctx_books, storage_manager=storage_manager
                                )
                            except Exception as _nf_send_exc:
                                st.error(f"Could not send to NyayaFlow: {sanitize_error_message(_nf_send_exc)}")
                            else:
                                request_tab_navigation(
                                    st.session_state,
                                    "nyayaflow",
                                    notice=f"⚖️ Choose the case for `{fpath.name}` below.",
                                )
                                st.rerun()

                    # Inline Pre-Download Viewer works deterministically in BOTH Shelf/Tree AND Flat views!
                    _render_inline_book_preview(fpath, _bname, rel_label, dl_fmt, _view_tag)

                if not _shelf["books"]:
                    st.warning("No books match your current filter. Click **✖ Reset Filters** above to view all books.")
                elif _lib_view_mode == "tree":
                    for bnode in _shelf["books"]:
                        bname = bnode["book_name"]
                        gate = bnode.get("pipeline_gate") or {}
                        allow_dl_book = bool(gate.get("allow_download", False))
                        _ed_pills = " · ".join(
                            f"`{e['language']}` ({e['status']})" for e in bnode["editions"][:6]
                        ) or "`Source Only`"
                        with st.expander(
                            f"📁 {bnode['title']}  —  {bnode['status']}  ·  {_ed_pills}",
                            expanded=True,
                        ):
                            # Book Header Action Bar: Metadata + Add Target Language + View Run History
                            bh1, bh2, bh3 = st.columns([2.5, 1.25, 1.15])
                            with bh1:
                                _meta_bits = [f"Lang: `{bnode['source_lang']}`", f"`{bnode['doc_type']}`"]
                                if bnode.get("author"):
                                    _meta_bits.append(f"Author: `{bnode['author']}`")
                                if bnode.get("page_count"):
                                    _meta_bits.append(f"`{bnode['page_count']}` pg")
                                if bnode.get("updated_at"):
                                    _meta_bits.append(f"Updated `{bnode['updated_at'][:10]}`")
                                st.caption(" · ".join(_meta_bits))
                            with bh2:
                                if st.button(
                                    "➕ Add Target Language",
                                    key=f"lib_add_lang_{bname}",
                                    width="stretch",
                                    disabled=not bnode["source_available"],
                                    help="Start a new translation edition from this saved source book without re-uploading.",
                                ):
                                    if bnode.get("book_id"):
                                        st.session_state["active_source_book_id"] = bnode["book_id"]
                                        st.session_state["_sync_step1_library_select"] = True
                                    elif bnode.get("source_file_path"):
                                        st.session_state["_pending_recovery_source_path"] = bnode["source_file_path"]
                                    st.session_state["_pending_step1_book_mode"] = "library"
                                    request_tab_navigation(
                                        st.session_state,
                                        "translate",
                                        notice=f"➕ Selected **`{bnode['title']}`** in Step 1 — choose your new target language(s) to start.",
                                    )
                                    st.rerun()
                            with bh3:
                                if st.button(
                                    f"🕘 Run History ({bnode['run_count']})",
                                    key=f"lib_view_hist_{bname}",
                                    width="stretch",
                                    help="Open My History filtered to all runs for this book.",
                                ):
                                    st.session_state["_pending_hist_focus_book"] = bnode["book_slug"]
                                    request_tab_navigation(st.session_state, "history")
                                    st.rerun()

                            st.progress(
                                float(gate.get("stage_index", 1)) / 4.0,
                                text=f"{gate.get('stage_label', '')} — {gate.get('guide_text', '')}",
                            )

                            # Branch 1: Source Documents
                            st.markdown("**├── 📥 Source Document(s)**")
                            if not bnode["sources"]:
                                if bnode.get("source_available"):
                                    st.caption(f"│   └── `{Path(bnode['source_file_path']).name}` · Saved in Lineage Catalog")
                                else:
                                    st.caption("│   └── *(No separate source copy saved in folder — converted outputs stored below)*")
                            else:
                                for s_idx, s_item in enumerate(bnode["sources"]):
                                    s_pref = "│   └──" if s_idx == len(bnode["sources"]) - 1 else "│   ├──"
                                    st.markdown(
                                        f"`{s_pref}` **{s_item['name']}** · `{s_item['format']}` · `{s_item['size_kb']} KB` · {s_item['status']}"
                                    )

                            # Branch 2: Converted & Proofread Editions
                            st.markdown("**└── 📤 Language Editions & Outputs**")
                            if not bnode["editions"]:
                                st.caption("    └── *(No converted edition yet — click **➕ Add Target Language** above to translate)*")
                            else:
                                for c_idx, c_item in enumerate(bnode["editions"]):
                                    c_pref = "    └──" if c_idx == len(bnode["editions"]) - 1 else "    ├──"
                                    _render_edition_row(bname, c_item, c_pref, "tree")
                else:
                    # Flat File List — enforces IDENTICAL capability gates & working preview
                    for bnode in _shelf["books"]:
                        bname = bnode["book_name"]
                        if not bnode["editions"]:
                            continue
                        with st.expander(f"📁 {bnode['title']} ({len(bnode['editions'])} edition file(s))", expanded=True):
                            for c_item in bnode["editions"]:
                                _render_edition_row(bname, c_item, "•", "flat")

            trashed = list_trashed_book_files(ctx_books, storage_manager)
            if trashed:
                st.divider()
                with st.expander(f"♻️ Recently Deleted — 7-Day Recoverable Trash ({len(trashed)})", expanded=False):
                    for item in trashed:
                        tc1, tc2 = st.columns([3.2, 1.2])
                        with tc1:
                            st.write(f"`{item['original_rel_path']}` (Deleted `{item['deleted_at'][:16]}`)")
                        with tc2:
                            if st.button("♻️ Restore", key=f"restore_{item['trash_id']}", width="stretch"):
                                restore_trashed_book_file(item["trash_id"], ctx=ctx_books, storage_manager=storage_manager)
                                st.session_state["library_history_revision"] = int(st.session_state.get("library_history_revision") or 0) + 1
                                st.success(f"Restored `{item['filename']}`!")
                                st.rerun()
        except Exception as exc:
            st.error(f"Could not load Book Library: {sanitize_error_message(exc)}")

    if active_main_tab == "history":
        st.subheader("🕘 My History — Chronological Job & Recovery Ledger")
        st.caption(
            "Complete audit log of every translation, recovery, and review job. Every state provides one clear, "
            "deterministic action that opens the exact step, book, and checkpoint."
        )
        from services.book_lineage_store import get_book_lineage_store as _get_hist_lin
        from services.history_recovery import enrich_history_jobs as _enrich_hist

        raw_jobs = auth_db.list_jobs_for_tenant(current_user.tenant_id, limit=60)
        _h_sources = _get_hist_lin().list_source_books(current_user.tenant_id, limit=150)
        _h_bg_jobs = bg_runner.list_jobs(current_user.tenant_id, include_page_bodies=False, user_id=current_user.user_id)
        _h_dur_jobs = []
        if bg_runner.durable_store is not None:
            try:
                _h_dur_jobs = bg_runner.durable_store.list_jobs_for_user(
                    user_id=current_user.user_id,
                    tenant_id=current_user.tenant_id,
                    limit=80,
                )
            except Exception as _hd_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc_hist
                _rec_inc_hist("web_app", "my_history.list_jobs_for_user", _hd_exc)
                _h_dur_jobs = []

        enriched_jobs = _enrich_hist(
            raw_jobs,
            source_books=_h_sources,
            durable_jobs=_h_dur_jobs,
            bg_jobs=_h_bg_jobs,
            models_root=PROJECT_ROOT / "models",
            nyayaflow_enabled=nyayaflow_sends,
        )

        if not enriched_jobs:
            st.info("No translation jobs recorded yet. Start your first conversion in **📖 Translate & Convert**.")
            if st.button("📖 Go to Step 1: Translate & Convert →", type="primary", key="history_empty_go_translate"):
                request_tab_navigation(st.session_state, "translate")
                st.rerun()
        else:
            # Consume pending History filters / focus-book handoffs BEFORE widgets render.
            # Never resurrect a stale ?book=... URL filter on normal tab open or page refresh.
            _hist_url_f = read_url_nav_filters(st.query_params, valid_tab_keys)
            if st.session_state.pop("_pending_hist_reset_filters", False):
                st.session_state["history_search_q"] = ""
                st.session_state["history_filter_mode"] = "all"
                st.session_state["history_focus_book"] = ""
            else:
                if "_pending_hist_focus_book" in st.session_state:
                    st.session_state["history_focus_book"] = str(st.session_state.pop("_pending_hist_focus_book") or "")
                elif "history_focus_book" not in st.session_state:
                    st.session_state["history_focus_book"] = ""
                if "history_search_q" not in st.session_state and _hist_url_f.get("q"):
                    st.session_state["history_search_q"] = _hist_url_f["q"]
                if "history_filter_mode" not in st.session_state and _hist_url_f.get("status") in ("all", "recovery", "review", "ready", "active"):
                    st.session_state["history_filter_mode"] = _hist_url_f["status"]

            # Exclude superseded STOPPED rows ("Re-launched as live job ...") from active recovery counts
            def _is_superseded_run(_j: Dict[str, Any]) -> bool:
                _st_raw = str(_j.get("raw_status") or _j.get("status") or "").upper()
                _lbl_raw = str(_j.get("current_stage_label") or _j.get("error_message") or "").strip().lower()
                return _st_raw == "STOPPED" and _lbl_raw.startswith("re-launched as live job")

            _tot_j = len(enriched_jobs)
            _ready_j = sum(1 for j in enriched_jobs if j.get("canonical_status") in ("OUTCOME_READY", "CLOSED"))
            _rev_j = sum(1 for j in enriched_jobs if j.get("canonical_status") == "NEEDS_REVIEW")
            _rec_j = sum(
                1 for j in enriched_jobs
                if j.get("canonical_status") == "ACTION_REQUIRED" and not _is_superseded_run(j)
            )
            _act_j = sum(1 for j in enriched_jobs if j.get("canonical_status") in ("RUNNING", "QUEUED", "PAUSED"))

            hk1, hk2, hk3, hk4, hk5 = st.columns(5)
            hk1.metric("Total Runs", str(_tot_j))
            hk2.metric("✅ Outcome Ready", str(_ready_j))
            hk3.metric("📝 Needs Review", str(_rev_j))
            hk4.metric("⚠️ Needs Recovery", str(_rec_j))
            hk5.metric("🔄 Active / Paused", str(_act_j))

            with st.container(border=True):
                dh1, dh2 = st.columns([2.4, 1.3])
                with dh1:
                    _confirm_del_all_hist = st.checkbox(
                        "Confirm: Delete ALL job history & stopped/failed runs in this workspace",
                        value=False,
                        key="history_confirm_delete_all",
                    )
                with dh2:
                    if st.button(
                        "🗑️ Delete All History",
                        width="stretch",
                        disabled=not _confirm_del_all_hist,
                        key="history_delete_all_btn",
                    ):
                        _n_auth = auth_db.clear_jobs_for_tenant(current_user.tenant_id)
                        _n_dur = 0
                        if bg_runner.durable_store is not None:
                            _n_dur = bg_runner.durable_store.clear_jobs_for_user(
                                user_id=current_user.user_id,
                                tenant_id=current_user.tenant_id,
                                include_active=True,
                            )
                        st.session_state.pop("active_journey_job_id", None)
                        st.session_state["library_history_revision"] = int(st.session_state.get("library_history_revision") or 0) + 1
                        st.success(f"🗑️ Cleared all history ({_n_auth} ledger run(s) + {_n_dur} background job(s) removed).")
                        st.rerun()

            hs1, hs2 = st.columns([2.2, 2.8])
            with hs1:
                _h_q = st.text_input(
                    "Search History",
                    placeholder="🔍 Search by job ID, book filename, or language...",
                    label_visibility="collapsed",
                    key="history_search_q",
                )
            with hs2:
                _h_filter = st.radio(
                    "Filter History",
                    options=["all", "recovery", "review", "ready", "active"],
                    format_func=lambda f: {
                        "all": f"All ({_tot_j})",
                        "recovery": f"⚠️ Recovery ({_rec_j})",
                        "review": f"📝 Review ({_rev_j})",
                        "ready": f"✅ Ready ({_ready_j})",
                        "active": f"🔄 Active ({_act_j})",
                    }[f],
                    horizontal=True,
                    label_visibility="collapsed",
                    key="history_filter_mode",
                )

            _h_focus_book = str(st.session_state.get("history_focus_book") or "").strip()
            write_url_nav_filters(
                st.query_params,
                tab="history",
                q=_h_q,
                status=_h_filter,
                book="",
            )

            _hq_low = (_h_q or "").strip().lower()
            _hfb_low = _h_focus_book.lower()
            visible_jobs = []
            for j in enriched_jobs:
                if _is_superseded_run(j):
                    continue
                cst = str(j.get("canonical_status") or "")
                if _h_filter == "recovery" and cst != "ACTION_REQUIRED":
                    continue
                if _h_filter == "review" and cst != "NEEDS_REVIEW":
                    continue
                if _h_filter == "ready" and cst not in ("OUTCOME_READY", "CLOSED"):
                    continue
                if _h_filter == "active" and cst not in ("RUNNING", "QUEUED", "PAUSED"):
                    continue
                if _hfb_low:
                    if _hfb_low != str(j.get("book_slug") or "").lower() and _hfb_low not in str(j.get("original_filename") or "").lower():
                        continue
                if _hq_low:
                    hay = f"{j.get('id', '')} {j.get('original_filename', '')} {j.get('source_lang', '')} {j.get('target_lang', '')} {cst}".lower()
                    if _hq_low not in hay:
                        continue
                visible_jobs.append(j)

            if _hq_low or _h_filter != "all" or _hfb_low:
                hf1, hf2 = st.columns([3.2, 1.0])
                with hf1:
                    _hf_parts = []
                    if _h_focus_book:
                        _hf_parts.append(f"Book: `{_h_focus_book}`")
                    if _h_q:
                        _hf_parts.append(f"Search: `{_h_q}`")
                    if _h_filter != "all":
                        _hf_parts.append(f"Filter: `{_h_filter}`")
                    st.info(f"🔎 Showing **{len(visible_jobs)} of {_tot_j}** run(s) — " + " · ".join(_hf_parts))
                with hf2:
                    if st.button(f"✖ Show All ({_tot_j})", width="stretch", key="history_reset_filters_btn"):
                        st.session_state["_pending_hist_reset_filters"] = True
                        write_url_nav_filters(st.query_params, tab="history", q="", status="all", book="")
                        st.rerun()

            if not visible_jobs:
                st.warning("No history runs match your current filter. Click **✖ Reset Filters** above.")

            for job in visible_jobs:
                jid = str(job["id"])
                cst = str(job.get("canonical_status") or "SOURCE_ONLY")
                caps = job.get("available_actions") or {}
                diag = job["diagnosis"]
                sb = job.get("source_book")
                st_badge = {
                    "OUTCOME_READY": "✅ OUTCOME READY",
                    "CLOSED": "🏁 CLOSED",
                    "NEEDS_REVIEW": "📝 NEEDS REVIEW",
                    "ACTION_REQUIRED": "⚠️ ACTION REQUIRED",
                    "RUNNING": "🔄 RUNNING",
                    "PAUSED": "⏸️ PAUSED",
                    "QUEUED": "⏳ QUEUED",
                }.get(cst, cst)

                with st.container(border=True):
                    hc1, hc2 = st.columns([2.9, 1.5])
                    with hc1:
                        st.markdown(
                            f"**{st_badge}** · **{job['original_filename']}** · "
                            f"`{str(job.get('source_lang', '')).upper()}` → `{str(job.get('target_lang', '')).upper()}` "
                            f"({int(job.get('page_count') or 0)} pg · `{job.get('mode', 'offline')}`)"
                        )
                        _dur_pct = float((job.get("durable_row") or {}).get("progress_percent") or 0.0)
                        _dur_stg = str((job.get("durable_row") or {}).get("current_stage_label") or "")
                        _ckpt_str = f" · `{_dur_pct:.0f}%` {_dur_stg}" if _dur_stg else ""
                        from services.book_library_spotlight import format_iso_timestamp_ist as _fmt_ist_hist
                        st.caption(f"Job `{jid}` · Created `{_fmt_ist_hist(job.get('created_at', ''))}`{_ckpt_str}")

                        if isinstance(sb, dict):
                            _meta_parts = [
                                f"📖 **Source:** `{sb.get('title') or sb.get('original_filename')}`",
                                f"Author: `{sb.get('author') or 'Unknown'}`",
                                f"Format: `{sb.get('doc_type') or 'FILE'}`",
                                f"`{int(sb.get('page_count') or 0)}` pg",
                                f"`{int(sb.get('word_count') or 0):,}` words",
                            ]
                            if sb.get("isbn"):
                                _meta_parts.append(f"ISBN: `{sb['isbn']}`")
                            st.caption(" · ".join(_meta_parts))
                        elif job.get("source_available"):
                            st.caption("📦 Original source file is preserved in Durable Job Storage for instant retrieval.")

                    with hc2:
                        # Deterministic Primary Action per Canonical State
                        _p_act = caps.get("primary_action")
                        if _p_act == "open_live":
                            if st.button(
                                caps.get("primary_label") or "🔄 Open Live Progress →",
                                type="primary",
                                width="stretch",
                                key=f"hist_live_{jid}",
                            ):
                                if caps.get("target_journey_job_id"):
                                    st.session_state["active_journey_job_id"] = caps["target_journey_job_id"]
                                st.session_state["active_bg_job_id"] = jid
                                request_tab_navigation(
                                    st.session_state,
                                    "translate",
                                    notice=f"🔄 Opened live progress for `{job['original_filename']}`.",
                                    notice_level="info",
                                )
                                st.rerun()
                        elif _p_act == "complete_review":
                            if st.button(
                                caps.get("primary_label") or "📝 Complete Review & Sign-Off →",
                                type="primary",
                                width="stretch",
                                key=f"hist_review_{jid}",
                            ):
                                if caps.get("target_journey_job_id"):
                                    st.session_state["active_journey_job_id"] = caps["target_journey_job_id"]
                                _out_p = str(caps.get("proofread_target_path") or "")
                                if _out_p and Path(_out_p).is_file():
                                    try:
                                        _ctx_hr = auth_db.mint_verified_context_for_session(session_token)
                                        _ld_h = load_local_file_into_editor_bundle(
                                            _out_p,
                                            ctx=_ctx_hr,
                                            storage_manager=storage_manager,
                                        )
                                        st.session_state["studio_local_bundle"] = _ld_h
                                        st.session_state["_pending_studio_source_mode"] = "local_file"
                                        st.session_state.pop("word_active_page", None)
                                        request_tab_navigation(
                                            st.session_state,
                                            "word",
                                            notice=f"📝 Loaded `{Path(_out_p).name}` into **Page Editing Studio** for review & sign-off.",
                                        )
                                        st.rerun()
                                    except Exception as _hr_exc:
                                        st.error(f"Could not open in Studio: {sanitize_error_message(_hr_exc)}")
                                elif _durable_store is not None:
                                    # Hydrate ALL converted languages of this job into Page Editing Studio
                                    # (selecting the clicked row's target_lang), or open Step 3 Review & Sign-Off!
                                    _rev_jid = str(caps.get("target_journey_job_id") or jid)
                                    _rev_lg = str(job.get("target_lang") or "hin").strip().lower()
                                    _dur_rev = job.get("durable_row") if isinstance(job.get("durable_row"), dict) else {}
                                    _ck_rev = _dur_rev.get("checkpoint_data") if isinstance(_dur_rev.get("checkpoint_data"), dict) else {}
                                    _all_rev_lgs: List[str] = []
                                    for _cl_r in list(_ck_rev.get("target_langs") or []) + [_rev_lg]:
                                        _cs_r = str(_cl_r).strip().lower()
                                        if _cs_r and _cs_r not in _all_rev_lgs:
                                            _all_rev_lgs.append(_cs_r)
                                    _rev_langs_map: Dict[str, Dict[str, Any]] = {}
                                    for _lg_try in _all_rev_lgs:
                                        _p_try = bg_runner.get_partial_editor_bundle(
                                            current_user.tenant_id,
                                            _rev_jid,
                                            target_lang=_lg_try,
                                            user_id=current_user.user_id,
                                        )
                                        _broot_hr = None
                                        try:
                                            _ctx_hr2 = auth_db.mint_verified_context_for_session(session_token)
                                            _broot_hr = resolve_within(storage_manager.get_tenant_root(_ctx_hr2), "books")
                                        except Exception:
                                            _broot_hr = None
                                        _rel_hr_map = _ck_rev.get("released_languages") if isinstance(_ck_rev.get("released_languages"), dict) else {}
                                        _rel_hr_dp = str((_rel_hr_map.get(_lg_try) or {}).get("draft_path") or "") if isinstance(_rel_hr_map.get(_lg_try), dict) else ""
                                        _picked_hr = resolve_preferred_job_bundle_or_pages(
                                            partial_bundle=_p_try if isinstance(_p_try, dict) else None,
                                            books_root=_broot_hr,
                                            book_context=str(_ck_rev.get("book_context") or job.get("book_slug") or Path(str(job.get("original_filename") or "book")).stem),
                                            doc_stem=Path(str(job.get("original_filename") or "book")).stem,
                                            target_lang=_lg_try,
                                            original_filename=str(job.get("original_filename") or "document.pdf"),
                                            job_id=_rev_jid,
                                            draft_path=_rel_hr_dp,
                                        )
                                        if isinstance(_picked_hr, dict) and _picked_hr.get("pages"):
                                            _rev_langs_map[_lg_try] = _picked_hr
                                    if _rev_langs_map:
                                        _pick_rev_lg = _rev_lg if _rev_lg in _rev_langs_map else next(iter(_rev_langs_map.keys()))
                                        _rev_books_root = None
                                        try:
                                            _ctx_rev_b = auth_db.mint_verified_context_for_session(session_token)
                                            _rev_books_root = resolve_within(storage_manager.get_tenant_root(_ctx_rev_b), "books")
                                        except Exception:
                                            _rev_books_root = None
                                        _norm_rev_mb = normalize_hydrated_multi_bundle(
                                            original_filename=str(job.get("original_filename") or "document.pdf"),
                                            source_lang=str(job.get("source_lang") or "eng"),
                                            languages=_rev_langs_map,
                                            book_context=str(_ck_rev.get("book_context") or job.get("book_slug") or ""),
                                            released_languages=_ck_rev.get("released_languages") if isinstance(_ck_rev.get("released_languages"), dict) else None,
                                            books_root=_rev_books_root,
                                        )
                                        st.session_state["processed_bundle"] = _norm_rev_mb["languages"][_pick_rev_lg]
                                        st.session_state["multi_bundle"] = _norm_rev_mb
                                        st.session_state["word_active_lang"] = _pick_rev_lg
                                        st.session_state.pop("studio_local_bundle", None)
                                        st.session_state["_pending_studio_source_mode"] = "conversion"
                                        st.session_state.pop("word_active_page", None)
                                        request_tab_navigation(
                                            st.session_state,
                                            "word",
                                            notice=f"📝 Opened saved **{_pick_rev_lg.upper()}** ({len(_rev_langs_map)} language edition(s)) for `{job.get('original_filename')}` in **Page Editing Studio**.",
                                        )
                                        st.rerun()
                                    else:
                                        st.session_state["active_journey_job_id"] = _rev_jid
                                        st.session_state.pop("_hide_journey_card_jid", None)
                                        request_tab_navigation(
                                            st.session_state,
                                            "translate",
                                            notice=f"📝 Opened **Step 3: Review & Sign-Off** for `{job.get('original_filename')}`.",
                                            notice_level="info",
                                        )
                                        st.rerun()
                                else:
                                    request_tab_navigation(st.session_state, "translate")
                                    st.rerun()
                        elif _p_act == "view_download":
                            if st.button(
                                caps.get("primary_label") or "📚 View & Download in Library →",
                                type="primary",
                                width="stretch",
                                key=f"hist_goto_lib_{jid}",
                                help="Opens Book Library focused directly on this book.",
                            ):
                                st.session_state["_pending_books_focus_book"] = caps.get("book_slug") or ""
                                request_tab_navigation(st.session_state, "books")
                                st.rerun()
                            _sub_c1, _sub_c2 = st.columns(2)
                            with _sub_c1:
                                if caps.get("can_open_step4_hub"):
                                    if st.button("📦 Step 4 Hub", width="stretch", key=f"hist_step4_{jid}"):
                                        st.session_state["active_journey_job_id"] = caps["target_journey_job_id"]
                                        request_tab_navigation(st.session_state, "translate")
                                        st.rerun()
                            with _sub_c2:
                                _out_p2 = str(caps.get("proofread_target_path") or "")
                                if _out_p2 and Path(_out_p2).is_file():
                                    if st.button("📝 Studio", width="stretch", key=f"hist_studio_{jid}"):
                                        try:
                                            _ctx_hs = auth_db.mint_verified_context_for_session(session_token)
                                            _ld_s = load_local_file_into_editor_bundle(
                                                _out_p2,
                                                ctx=_ctx_hs,
                                                storage_manager=storage_manager,
                                            )
                                            st.session_state["studio_local_bundle"] = _ld_s
                                            st.session_state["_pending_studio_source_mode"] = "local_file"
                                            st.session_state.pop("word_active_page", None)
                                            request_tab_navigation(st.session_state, "word")
                                            st.rerun()
                                        except Exception as _hs_exc:
                                            st.error(f"Could not open in Studio: {sanitize_error_message(_hs_exc)}")
                        if st.button(
                            "📚 Bring to Book Library",
                            width="stretch",
                            key=f"hist_bring_to_lib_{jid}",
                            help="Generates/publishes the latest translated PDF from this job's saved pages directly into Book Library.",
                        ):
                            try:
                                _ctx_bl = auth_db.mint_verified_context_for_session(session_token)
                                _t_lg_bl = str(job.get("target_lang") or "hin")
                                _pb_bl = bg_runner.get_partial_editor_bundle(
                                    current_user.tenant_id, jid, target_lang=_t_lg_bl, user_id=current_user.user_id
                                )
                                _stem_bl = Path(str(job.get("original_filename") or "doc")).stem
                                _broot_bl = resolve_within(storage_manager.get_tenant_root(_ctx_bl), "books")
                                _dur_bl = job.get("durable_row") if isinstance(job.get("durable_row"), dict) else {}
                                _ck_bl = _dur_bl.get("checkpoint_data") if isinstance(_dur_bl.get("checkpoint_data"), dict) else {}
                                _bctx_bl = str(_ck_bl.get("book_context") or job.get("book_slug") or _stem_bl)
                                _rel_bl = (_ck_bl.get("released_languages") or {}).get(_t_lg_bl)
                                _chosen_bl = resolve_preferred_job_bundle_or_pages(
                                    partial_bundle=_pb_bl if isinstance(_pb_bl, dict) else None,
                                    books_root=_broot_bl,
                                    book_context=_bctx_bl,
                                    doc_stem=_stem_bl,
                                    target_lang=_t_lg_bl,
                                    original_filename=str(job.get("original_filename") or "document.pdf"),
                                    job_id=str(jid),
                                    draft_path=str(_rel_bl.get("draft_path") or "") if isinstance(_rel_bl, dict) else "",
                                )
                                _pgs_bl = list((_chosen_bl or {}).get("pages") or [])
                                if _pgs_bl:
                                    _stem_bl = Path(str(job.get("original_filename") or "document")).stem
                                    _rend_bl = render_job_final_pdf_from_pages(
                                        job,
                                        _pgs_bl,
                                        target_lang=_t_lg_bl,
                                        tenant_id=current_user.tenant_id,
                                        book_title=_stem_bl,
                                        translate_images=bool(st.session_state.get("translate_images", True)),
                                    )
                                    _clean_bl = sanitize_stem(_stem_bl, default="my_book")
                                    _dir_bl = resolve_within(storage_manager.get_tenant_root(_ctx_bl), "books", _clean_bl, _t_lg_bl)
                                    _dir_bl.mkdir(parents=True, exist_ok=True)
                                    _out_bl = resolve_within(_dir_bl, _rend_bl["filename"])
                                    atomic_write_bytes(_out_bl, _rend_bl["bytes"])
                                    mark_pdf_problems(_pgs_bl, _rend_bl)
                                    _record_pdf_state_in_draft(_dir_bl / f"{_stem_bl}_{_t_lg_bl}_editable.json", _rend_bl)
                                    if bg_runner.durable_store is not None:
                                        try:
                                            bg_runner.durable_store.save_final_artifact(
                                                jid,
                                                data=_rend_bl["bytes"],
                                                filename=_rend_bl["filename"],
                                                mime="application/pdf",
                                            )
                                        except Exception as _sil_exc:
                                            from services.runtime_incident_store import record_runtime_incident as _rec_inc
                                            _rec_inc("web_app", "_render_app_core_L16873", _sil_exc, severity="debug")
                                    st.session_state["library_history_revision"] = int(st.session_state.get("library_history_revision") or 0) + 1
                                    _bl_trunc_warn = str(_rend_bl.get("truncation_warning") or "")
                                    request_tab_navigation(
                                        st.session_state,
                                        "books",
                                        notice=(
                                            f"📚 Published `{_rend_bl['filename']}` to **Book Library** — {_bl_trunc_warn}"
                                            if _bl_trunc_warn
                                            else f"📚 Published `{_rend_bl['filename']}` to **Book Library → Recently Converted Books**!"
                                        ),
                                        notice_level="warning" if _bl_trunc_warn else "success",
                                    )
                                    st.rerun()
                                else:
                                    st.warning("No translated pages were saved for this run yet — click Recover/Resume to translate it first.")
                            except Exception as _bl_exc:
                                st.error(f"Could not publish to Book Library: {sanitize_error_message(_bl_exc)}")

                    # ---- Failure Diagnostics, Remediation Plan & 1-Click Deterministic Recovery CTAs ----
                    if cst == "ACTION_REQUIRED" or diag.get("needs_recovery"):
                        _pres_n = int(diag.get("preserved_pages_count") or 0)
                        _res_pg = int(diag.get("resume_from_page") or 1)
                        st.error(
                            f"**{diag['headline']}** (`{diag['failed_stage']}` · "
                            f"**{_pres_n} page(s) preserved**, resume point: **Page {_res_pg}**)\n\n"
                            f"{diag['why_it_failed']}"
                        )
                        if diag.get("remediation_steps"):
                            st.markdown("**🩺 Suggested Remediation Plan:**")
                            for _step_i, _step_txt in enumerate(diag["remediation_steps"], start=1):
                                st.markdown(f"{_step_i}. {_step_txt}")

                        cta1, cta2, cta3 = st.columns([1.9, 1.6, 1.3])
                        with cta1:
                            if diag["primary_cta_action"] == "open_admin" and is_admin:
                                if st.button(
                                    diag["primary_cta_label"],
                                    type="primary",
                                    width="stretch",
                                    key=f"hist_cta_admin_only_{jid}",
                                ):
                                    request_tab_navigation(st.session_state, "gov")
                                    st.rerun()
                            else:
                                if st.button(
                                    caps.get("primary_label") or diag["primary_cta_label"] or f"⚠️ Recover & Resume (Pg {_res_pg}) →",
                                    type="primary",
                                    width="stretch",
                                    key=f"hist_cta_retrieve_{jid}",
                                ):
                                    _resume_target_jid = str(caps.get("target_journey_job_id") or jid)
                                    if diag.get("recommended_model_id"):
                                        st.session_state["_pending_translation_model_id"] = diag["recommended_model_id"]
                                    if _respawn_or_resume_job(_resume_target_jid):
                                        request_tab_navigation(
                                            st.session_state,
                                            "translate",
                                            notice=(
                                                f"▶️ Resumed `{job['original_filename']}` in-place from **Page {_res_pg}** "
                                                "(all completed pages & language editions preserved)."
                                            ),
                                            notice_level="success",
                                        )
                                        st.rerun()
                                    if caps.get("target_journey_job_id"):
                                        st.session_state["active_journey_job_id"] = caps["target_journey_job_id"]
                                    if isinstance(sb, dict) and sb.get("id"):
                                        st.session_state["_pending_step1_book_mode"] = "library"
                                        st.session_state["active_source_book_id"] = sb["id"]
                                        st.session_state["_sync_step1_library_select"] = True
                                    elif job.get("source_file_path"):
                                        st.session_state["_pending_step1_book_mode"] = "library"
                                        st.session_state["_pending_recovery_source_path"] = job["source_file_path"]
                                    st.session_state["_preflight_modal_open"] = True
                                    st.session_state["_preflight_dismissed_sig"] = ""
                                    request_tab_navigation(
                                        st.session_state,
                                        "translate",
                                        notice=(
                                            f"🔄 Opened recovery for `{job['original_filename']}` at **Page {_res_pg}**"
                                            + (f" (recommended model: **{diag['recommended_model_label']}**)" if diag.get("recommended_model_label") else "")
                                            + "."
                                        ),
                                    )
                                    st.rerun()
                        with cta2:
                            if _pres_n > 0:
                                if st.button(
                                    f"📝 Open {_pres_n} Preserved Page(s) in Studio →",
                                    width="stretch",
                                    key=f"hist_cta_partial_{jid}",
                                ):
                                    _part_b = bg_runner.get_partial_editor_bundle(
                                        current_user.tenant_id, jid, user_id=current_user.user_id
                                    )
                                    if _part_b:
                                        st.session_state["processed_bundle"] = _part_b
                                        st.session_state.pop("studio_local_bundle", None)
                                        st.session_state["_pending_studio_source_mode"] = "conversion"
                                    request_tab_navigation(
                                        st.session_state,
                                        "word",
                                        notice=f"📝 Opened {_pres_n} preserved page(s) of `{job['original_filename']}` in Page Editing Studio.",
                                    )
                                    st.rerun()
                        with cta3:
                            if is_admin and diag.get("needs_admin_vault"):
                                if st.button(
                                    "🛡️ Admin Vault / Health",
                                    width="stretch",
                                    key=f"hist_cta_gov_{jid}",
                                ):
                                    request_tab_navigation(st.session_state, "gov")
                                    st.rerun()

                    # Per-run Delete button on every History card
                    _del_h_col1, _del_h_col2 = st.columns([4.2, 1.0])
                    with _del_h_col2:
                        if st.button("🗑️ Delete", width="stretch", key=f"hist_del_one_{jid}"):
                            auth_db.delete_job_for_tenant(current_user.tenant_id, jid)
                            if bg_runner.durable_store is not None:
                                bg_runner.durable_store.delete_job(
                                    jid,
                                    user_id=current_user.user_id,
                                    tenant_id=current_user.tenant_id,
                                )
                            if st.session_state.get("active_journey_job_id") == jid:
                                st.session_state.pop("active_journey_job_id", None)
                            st.session_state["library_history_revision"] = int(st.session_state.get("library_history_revision") or 0) + 1
                            st.rerun()


if __name__ == "__main__":
    render_app()
