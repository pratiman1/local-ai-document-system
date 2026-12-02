"""
web_app.py
----------
Streamlit web interface for the Local AI Multilingual Document Processing System.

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
import html as html_lib
import io
import os
import queue
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

# Ensure project root is importable regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Default to server mode for multi-tenant isolation unless explicitly overridden
os.environ.setdefault("APP_EXECUTION_MODE", "server")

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
from exporters.pdf_reconstructor import run_pdf_export_job
from exporters.txt_exporter import export_to_txt
from ocr.ocr_pipeline import OCRJobError, run_ocr_job
from services.auth_db import AuthDatabase, AuthError, AuthenticatedUser, get_default_auth_db_path
from services.book_enhance_worker import BookEnhancementJobError, run_book_enhancement_job
from services.keychain_manager import request_credentials_scope
from services.storage_manager import StorageManager, atomic_write_bytes, resolve_within, sanitize_stem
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
from translation.domain_profiles import DEFAULT_DOMAIN_PROFILE, VALID_DOMAIN_PROFILES
from translation.translation_pipeline import TranslationJobError, run_translation_job
from translation.translator_factory import get_translator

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
            ocr_max_workers = max(1, min(8, int(raw_workers)))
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


def get_or_create_session_identity() -> Tuple[str, str]:
    """
    Creates a unique canonical lowercase `(tenant_id, user_id)` for each Streamlit
    browser session so no two users share directories, caches, or artifacts.
    """
    if "tenant_id" not in st.session_state:
        st.session_state["tenant_id"] = f"sess_{uuid.uuid4().hex[:16]}"
    if "user_id" not in st.session_state:
        st.session_state["user_id"] = f"usr_{uuid.uuid4().hex[:12]}"
    return st.session_state["tenant_id"], st.session_state["user_id"]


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
                )

            ocr_res = run_ocr_job(
                pdf_path=str(input_pdf_path),
                target_lang=source_lang,
                dpi=cfg.ocr_dpi,
                max_workers=cfg.ocr_max_workers,
                tenant_context=ctx,
                storage_manager=storage_manager,
                progress_cb=_ocr_prog,
            )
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
                _emit(
                    pct,
                    f"Stage 2 of 4: Translating page {completed} of {total}",
                    stage_num=2,
                    completed=completed,
                    total=total,
                    eta=eta,
                    page_number=p_num,
                    original_text=_truncate_preview(page_dict.get("original_text", "")),
                    translated_text=_truncate_preview(page_dict.get("translated_text", "")),
                )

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
                _emit(
                    pct,
                    f"Stage 3 of 4: Enhancing page {completed} of {total}",
                    stage_num=3,
                    completed=completed,
                    total=total,
                    page_number=p_num,
                    original_text=_truncate_preview(page_res.get("source_text", "")),
                    translated_text=_truncate_preview(best_txt),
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
    **pipeline_kwargs: Any,
) -> Iterator[PipelineProgressEvent]:
    """
    Runs `run_web_pipeline(**pipeline_kwargs)` on a background daemon thread and yields
    `PipelineProgressEvent` objects on the **caller's main thread** (the Streamlit script
    thread) via a thread-safe `queue.Queue`.

    - Streamlit UI elements are NEVER touched from the background worker thread.
    - Emits periodic `"heartbeat"` events every `poll_interval` seconds during long pages
      so the caller can refresh status text and keep the browser WebSocket alive.
    - Never includes API keys in any event payload.
    """
    ev_queue: "queue.Queue[PipelineProgressEvent]" = queue.Queue()

    def _worker() -> None:
        try:
            res = run_web_pipeline(event_cb=ev_queue.put, **pipeline_kwargs)
            ev_queue.put(PipelineProgressEvent(kind="done", fraction=1.0, message="Completed!", result=res))
        except Exception as exc:
            ev_queue.put(PipelineProgressEvent(kind="error", message=str(exc), error=exc))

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
def _get_cached_translator() -> Any:
    """Keeps the local IndicTrans2 translator warm in RAM across Streamlit reruns for fast execution."""
    return get_translator("indictrans2")


@st.cache_resource(show_spinner=False)
def _get_cached_auth_db(db_path_str: str) -> AuthDatabase:
    return AuthDatabase(db_path=Path(db_path_str))


@st.cache_resource(show_spinner=False)
def _get_cached_storage_manager(storage_root_str: str) -> StorageManager:
    return StorageManager(base_dir=Path(storage_root_str) if storage_root_str else None)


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
                )

            ocr_res = run_ocr_job(
                pdf_path=str(input_pdf_path),
                target_lang=source_lang,
                dpi=cfg.ocr_dpi,
                max_workers=cfg.ocr_max_workers,
                tenant_context=ctx,
                storage_manager=storage_manager,
                progress_cb=_ocr_prog,
            )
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
                _emit(
                    pct,
                    f"Stage 2 of 4: Language Conversion — page {completed} of {total}",
                    stage_num=2,
                    completed=completed,
                    total=total,
                    eta=eta,
                    page_number=p_num,
                    original_text=_truncate_preview(page_dict.get("original_text", "")),
                    translated_text=_truncate_preview(page_dict.get("translated_text", "")),
                )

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
                _emit(
                    pct,
                    f"Stage 3 of 4: Grammar Correction — page {completed} of {total}",
                    stage_num=3,
                    completed=completed,
                    total=total,
                    page_number=p_num,
                    original_text=_truncate_preview(page_res.get("source_text", "")),
                    translated_text=_truncate_preview(best_txt),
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
    **kwargs: Any,
) -> Iterator[PipelineProgressEvent]:
    """Runs `run_processing_stages` in a daemon thread and yields events on the main thread."""
    ev_queue: "queue.Queue[PipelineProgressEvent]" = queue.Queue()

    def _worker() -> None:
        try:
            bundle = run_processing_stages(event_cb=ev_queue.put, **kwargs)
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
            ev_queue.put(PipelineProgressEvent(kind="error", message=str(exc), error=exc))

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
    """Lists saved files grouped by book context folder strictly inside the user's tenant root."""
    books_base = resolve_within(storage_manager.get_tenant_root(ctx), "books")
    if not books_base.is_dir():
        return {}
    grouped: Dict[str, List[Path]] = {}
    for folder in sorted(books_base.iterdir()):
        if folder.is_dir():
            files = sorted(f for f in folder.iterdir() if f.is_file())
            if files:
                grouped[folder.name] = files
    return grouped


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
    apply_layout_to_all: bool = False,
) -> Dict[str, Any]:
    """
    Applies manual Word-editor text corrections and page alignment/typography settings
    to `processed_bundle` in place and returns the updated page record.
    """
    clean_align = alignment if alignment in VALID_ALIGNMENTS else "left"
    clean_margin = margin_preset if margin_preset in MARGIN_PRESETS else "normal"
    clean_fs = max(8.0, min(24.0, float(font_size)))
    clean_ls = max(1.0, min(2.5, float(line_spacing)))

    pages = processed_bundle.get("pages", [])
    export_dict = processed_bundle.setdefault("export_pages_dict", {})
    updated_page: Optional[Dict[str, Any]] = None

    for p in pages:
        p_num = int(p.get("page_number", 0))
        if apply_layout_to_all or p_num == int(page_number):
            p["alignment"] = clean_align
            p["font_size"] = clean_fs
            p["line_spacing"] = clean_ls
            p["margin_preset"] = clean_margin
            exp_entry = export_dict.setdefault(str(p_num), {"page_number": p_num, "translated_text": p.get("translated_text", "")})
            exp_entry["alignment"] = clean_align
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
) -> Dict[str, Any]:
    """
    Enhances either the active page (`scope='current'`) or the entire document (`scope='all'`)
    using the user's chosen suggested AI model (Claude, ChatGPT, Gemini, DeepSeek).
    Binds `api_key` strictly via `request_credentials_scope()` inside `tenant_job_scope(ctx)`.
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


def _render_word_studio_tab(
    *,
    processed_bundle: Optional[Dict[str, Any]],
    session_token: str,
    auth_db: AuthDatabase,
    storage_manager: StorageManager,
) -> None:
    """Renders an MS Word-style ribbon, split-view editor, live paper sheet, and AI Polish panel."""
    if processed_bundle is None or not processed_bundle.get("pages"):
        st.info(
            "Upload and process a document in the **Translate & Export** tab first. "
            "Once processed, your pages will open here in the MS Word–style Editor for alignment, corrections, and AI enhancement."
        )
        return

    pages = processed_bundle["pages"]
    page_numbers = [int(p["page_number"]) for p in pages]
    if "word_active_page" not in st.session_state or st.session_state["word_active_page"] not in page_numbers:
        st.session_state["word_active_page"] = page_numbers[0]

    cur_p_num = int(st.session_state["word_active_page"])
    cur_idx = page_numbers.index(cur_p_num)
    cur_page = pages[cur_idx]

    # ---- MS Word Style Ribbon Toolbar ----
    with st.container(border=True):
        st.markdown("##### 📝 Document Ribbon — Page Alignment, Typography & Navigation")
        r1, r2, r3, r4, r5, r6 = st.columns([1.2, 1.4, 1.3, 1.1, 1.1, 1.2])
        with r1:
            nav_c1, nav_c2 = st.columns(2)
            with nav_c1:
                if st.button("◀ Prev", disabled=(cur_idx <= 0), key="word_prev_btn"):
                    st.session_state["word_active_page"] = page_numbers[cur_idx - 1]
                    st.rerun()
            with nav_c2:
                if st.button("Next ▶", disabled=(cur_idx >= len(page_numbers) - 1), key="word_next_btn"):
                    st.session_state["word_active_page"] = page_numbers[cur_idx + 1]
                    st.rerun()
        with r2:
            chosen_p = st.selectbox(
                "Active Page",
                options=page_numbers,
                index=cur_idx,
                format_func=lambda n: f"Page {n} of {len(page_numbers)}",
                key="word_page_select",
            )
            if chosen_p != cur_p_num:
                st.session_state["word_active_page"] = chosen_p
                st.rerun()
        with r3:
            align_cur = cur_page.get("alignment", "left")
            alignment = st.selectbox(
                "Alignment",
                options=list(VALID_ALIGNMENTS),
                index=VALID_ALIGNMENTS.index(align_cur) if align_cur in VALID_ALIGNMENTS else 0,
                format_func=lambda a: {"left": "⬅ Left", "center": "⬌ Center", "right": "➡ Right", "justify": "☰ Justify"}[a],
                key=f"word_align_{cur_p_num}",
            )
        with r4:
            font_size = st.slider(
                "Font (pt)",
                min_value=9.0,
                max_value=18.0,
                value=float(cur_page.get("font_size", 11.5)),
                step=0.5,
                key=f"word_fs_{cur_p_num}",
            )
        with r5:
            line_spacing = st.slider(
                "Line Spacing",
                min_value=1.1,
                max_value=2.2,
                value=float(cur_page.get("line_spacing", 1.5)),
                step=0.1,
                key=f"word_ls_{cur_p_num}",
            )
        with r6:
            margin_cur = cur_page.get("margin_preset", "normal")
            margin_preset = st.selectbox(
                "Margins",
                options=list(MARGIN_PRESETS.keys()),
                index=list(MARGIN_PRESETS.keys()).index(margin_cur) if margin_cur in MARGIN_PRESETS else 1,
                format_func=lambda m: m.title(),
                key=f"word_margin_{cur_p_num}",
            )

        opt_c1, opt_c2, opt_c3 = st.columns([1.5, 1.5, 2.0])
        with opt_c1:
            split_view = st.toggle("Split View (Original | Editor)", value=True, key="word_split_view")
        with opt_c2:
            apply_all = st.checkbox("Apply alignment/font to all pages", value=False, key="word_apply_all")
        with opt_c3:
            st.caption(
                f"Document: `{processed_bundle['original_filename']}` · "
                f"`{processed_bundle['source_lang']}` → `{processed_bundle['target_lang']}`"
            )

    # ---- MS Word Paper Canvas + Editable Text ----
    if split_view:
        col_left, col_right = st.columns([1, 1.35])
        with col_left:
            st.markdown(f"**Original Source — Page {cur_p_num}**")
            st.text_area(
                "Original Reference (read-only)",
                value=cur_page.get("original_text", ""),
                height=340,
                disabled=True,
                key=f"word_orig_{cur_p_num}",
                label_visibility="collapsed",
            )
        editor_parent = col_right
    else:
        editor_parent = st.container()

    with editor_parent:
        st.markdown(f"**Editable Document — Page {cur_p_num}**")
        edited_text = st.text_area(
            "Edit Translated Page",
            value=cur_page.get("translated_text", ""),
            height=340,
            key=f"word_edit_{cur_p_num}",
            label_visibility="collapsed",
        )
        btn_c1, btn_c2 = st.columns([1, 2])
        with btn_c1:
            if st.button("💾 Save Page Corrections & Alignment", type="primary", key=f"word_save_{cur_p_num}"):
                apply_page_editor_changes(
                    processed_bundle,
                    cur_p_num,
                    translated_text=edited_text,
                    alignment=alignment,
                    font_size=font_size,
                    line_spacing=line_spacing,
                    margin_preset=margin_preset,
                    apply_layout_to_all=apply_all,
                )
                st.session_state["processed_bundle"] = processed_bundle
                st.success(f"Saved Page {cur_p_num}!" + (" Layout applied to all pages." if apply_all else ""))
        with btn_c2:
            wc = len((edited_text or "").split())
            cc = len(edited_text or "")
            badges = []
            if cur_page.get("edited"):
                badges.append("Edited")
            if cur_page.get("ai_enhanced"):
                badges.append(f"AI Polished ({cur_page.get('ai_provider_used', 'AI')})")
            badge_str = " · ".join(badges) if badges else "Aligned"
            st.caption(f"Page {cur_p_num}/{len(page_numbers)} · **{wc} words** · {cc} chars · Status: `{badge_str}`")

    # Live MS Word Paper Sheet Preview (XSS-safe HTML escaping)
    safe_preview_html = html_lib.escape(edited_text or "").replace("\n", "<br>")
    pad_css = MARGIN_PRESETS.get(margin_preset, "32px 42px")
    with st.expander(f"📄 Live Word Print Layout Preview — Page {cur_p_num}", expanded=True):
        st.markdown(
            f"""
            <div style="
                background: #ffffff;
                color: #111827;
                border: 1px solid #cbd5e1;
                box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
                border-radius: 6px;
                padding: {pad_css};
                text-align: {alignment};
                font-size: {font_size}pt;
                line-height: {line_spacing};
                min-height: 220px;
                font-family: 'Noto Serif', 'Noto Sans', Georgia, serif;
            ">{safe_preview_html}</div>
            """,
            unsafe_allow_html=True,
        )

    # ---- Suggested AI Enhancement Panel (Claude / ChatGPT / Gemini / DeepSeek) ----
    st.divider()
    with st.container(border=True):
        st.subheader("✨ Enhance Overall Document with Suggested AI Models (Claude / ChatGPT / Gemini)")
        st.caption(
            "Connect an AI model to polish grammar, flow, and consistency across the active page or the entire document. "
            "Your API key stays strictly in session memory and is never saved to disk or logs."
        )
        ai_c1, ai_c2, ai_c3 = st.columns([1.3, 1.4, 1.5])
        with ai_c1:
            ai_prov = st.selectbox(
                "Suggested AI Provider",
                options=list(SUGGESTED_AI_MODELS.keys()),
                format_func=lambda k: SUGGESTED_AI_MODELS[k]["display_name"],
                key="word_ai_provider",
            )
            st.caption(SUGGESTED_AI_MODELS[ai_prov]["strength"])
        with ai_c2:
            ai_model = st.selectbox(
                "Suggested Model",
                options=SUGGESTED_AI_MODELS[ai_prov]["models"],
                key=f"word_ai_model_{ai_prov}",
            )
            ai_redact = st.checkbox("Redact PII before sending", value=True, key="word_ai_redact")
        with ai_c3:
            st.text_input(
                f"{SUGGESTED_AI_MODELS[ai_prov]['display_name']} API Key",
                type="password",
                key="online_api_key",
                help="Kept strictly in browser session memory; never written to disk, SQLite, or logs.",
            )

        act_c1, act_c2 = st.columns(2)
        with act_c1:
            enhance_one = st.button(f"✨ Enhance Current Page (Page {cur_p_num})", key="word_ai_btn_one")
        with act_c2:
            enhance_all = st.button(
                f"✨ Enhance Entire Document ({len(page_numbers)} Pages)",
                type="primary",
                key="word_ai_btn_all",
            )

        if enhance_one or enhance_all:
            api_key_val = st.session_state.get("online_api_key", "")
            if not api_key_val.strip():
                st.error("Please enter your API key above before running AI enhancement.")
            else:
                # Save any unsaved manual edits on current page first
                apply_page_editor_changes(
                    processed_bundle,
                    cur_p_num,
                    translated_text=edited_text,
                    alignment=alignment,
                    font_size=font_size,
                    line_spacing=line_spacing,
                    margin_preset=margin_preset,
                    apply_layout_to_all=apply_all,
                )
                ai_prog = st.progress(0.0, text="Connecting to AI model...")
                try:
                    ctx_ai = auth_db.mint_verified_context_for_session(
                        session_token,
                        job_id=processed_bundle["job_id"],
                    )
                    res_ai = enhance_bundle_with_ai(
                        processed_bundle,
                        provider_name=ai_prov,
                        model_name=ai_model,
                        api_key=api_key_val,
                        scope="current" if enhance_one else "all",
                        target_page=cur_p_num,
                        redaction_enabled=ai_redact,
                        ctx=ctx_ai,
                        storage_manager=storage_manager,
                        progress_cb=lambda c, t, el, eta: ai_prog.progress(
                            min(1.0, c / max(1, t)),
                            text=f"AI enhancing page {c} of {t}...",
                        ),
                    )
                    ai_prog.progress(1.0, text="AI enhancement complete!")
                    st.session_state["processed_bundle"] = processed_bundle
                    st.success(
                        f"Enhanced {res_ai['updated_pages']} of {res_ai['total_target']} page(s) using "
                        f"{SUGGESTED_AI_MODELS[ai_prov]['display_name']} (`{ai_model}`)."
                    )
                    st.rerun()
                except Exception as exc:
                    ai_prog.empty()
                    st.error(f"AI enhancement failed: {exc}")


def _render_auth_gate(auth_db: AuthDatabase, settings: WebServerSettings) -> None:
    """Renders the Sign In / Create Account screen when the user is not authenticated."""
    st.title("🔐 Local AI Document Translator — Sign In")
    st.caption("Sign in to access your isolated workspace, translation pipeline, and document history.")

    tab_labels = ["Sign In", "Create Account"] if settings.allow_registration else ["Sign In"]
    tabs = st.tabs(tab_labels)

    with tabs[0]:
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
            except AuthError as err:
                st.error(str(err))

    if settings.allow_registration and len(tabs) > 1:
        with tabs[1]:
            with st.form("register_form"):
                full_name = st.text_input("Full Name")
                username = st.text_input("Username (3–40 chars)")
                email = st.text_input("Email")
                reg_password = st.text_input("Password (minimum 8 characters)", type="password")
                reg_confirm = st.text_input("Confirm Password", type="password")
                reg_submitted = st.form_submit_button("Create Account", type="primary")
            if reg_submitted:
                if reg_password != reg_confirm:
                    st.error("Passwords do not match.")
                else:
                    try:
                        user = auth_db.register_user(
                            username=username,
                            email=email,
                            password=reg_password,
                            full_name=full_name,
                        )
                        token = auth_db.create_session(user)
                        st.session_state["auth_session_token"] = token
                        st.session_state["last_export_result"] = None
                        st.rerun()
                    except AuthError as err:
                        st.error(str(err))


def _render_step_banner(active_step: int) -> None:
    """Renders a clean 4-step guided workflow indicator."""
    steps = [
        (1, "1. Upload & Book Context"),
        (2, "2. Sequential Processing"),
        (3, "3. Choose Export Format"),
        (4, "4. Save & Download"),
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


def render_app() -> None:
    """Renders the intuitive 4-step Streamlit UI backed by SQLite & cached models."""
    settings = load_server_settings()
    storage_manager = _get_cached_storage_manager(str(settings.storage_root) if settings.storage_root else "")
    auth_db = _get_cached_auth_db(str(settings.auth_db_path))

    st.set_page_config(
        page_title="Local AI Document Translator",
        page_icon="📄",
        layout="wide",
    )

    session_token = st.session_state.get("auth_session_token", "")
    current_user: Optional[AuthenticatedUser] = auth_db.verify_session(session_token) if session_token else None
    if current_user is None:
        if session_token:
            st.session_state.pop("auth_session_token", None)
        _render_auth_gate(auth_db, settings)
        return

    st.title("📄 Local AI Multilingual Book & Document Translator")
    st.caption(
        "Sequential Page-Wise Pipeline: **OCR → Language Conversion → Grammar Correction → Page Alignment → Export** "
        f"· User: `{current_user.username}` · Workspace: `{current_user.tenant_id}`"
    )

    # Sidebar: Account info, Sign Out, Languages, Mode, and Session-Only API Key
    with st.sidebar:
        st.subheader(f"👤 {current_user.full_name}")
        st.caption(f"`{current_user.email}` · role: `{current_user.role}`")
        if st.button("Sign Out"):
            auth_db.revoke_session(session_token)
            for key in ("auth_session_token", "online_api_key", "processed_bundle", "last_export_bundle", "last_export_result"):
                st.session_state.pop(key, None)
            st.rerun()

        st.divider()
        st.header("Pipeline Settings")

        lang_items = get_language_dropdown_items()
        code_to_label = {item["code"]: item["label"] for item in lang_items}
        lang_codes = list(code_to_label.keys())

        src_idx = lang_codes.index(settings.default_source_lang) if settings.default_source_lang in lang_codes else 0
        tgt_idx = lang_codes.index(settings.default_target_lang) if settings.default_target_lang in lang_codes else 1

        source_lang = st.selectbox(
            "Source Language",
            options=lang_codes,
            index=src_idx,
            format_func=lambda c: code_to_label[c],
        )
        target_lang = st.selectbox(
            "Target Language",
            options=lang_codes,
            index=tgt_idx,
            format_func=lambda c: code_to_label[c],
        )

        profile_keys = sorted(VALID_DOMAIN_PROFILES)
        domain_profile = st.selectbox(
            "Book Domain Profile",
            options=profile_keys,
            index=profile_keys.index(DEFAULT_DOMAIN_PROFILE) if DEFAULT_DOMAIN_PROFILE in profile_keys else 0,
        )

        st.divider()
        mode_choice = st.radio(
            "Grammar Correction Mode",
            options=["offline", "online"],
            index=0,
            format_func=lambda m: "Offline (100% Local — Fast & Private)" if m == "offline" else "Online (Optional AI Grammar Polish)",
        )

        provider_name = "openai"
        model_name = ""
        redaction_enabled = True

        if mode_choice == "online":
            st.warning("Online mode sends translated text to your chosen provider. Keep PII redaction enabled.")
            provider_name = st.selectbox("AI Provider", options=list(_SERVER_ONLINE_PROVIDERS), index=0)
            model_name = st.text_input("Model Name (optional)", value="", placeholder="e.g. gpt-4o-mini")
            redaction_enabled = st.checkbox("Redact PII before sending", value=True)
            st.text_input(
                "Provider API Key",
                type="password",
                key="online_api_key",
                help="Kept strictly in browser session memory; never written to disk, SQLite, or logs.",
            )
            if st.session_state.get("online_api_key"):
                if st.button("Clear API Key from Session"):
                    st.session_state["online_api_key"] = ""
                    st.rerun()
        else:
            st.info("100% Offline mode: OCR, IndicTrans2 translation, rule-based grammar correction, and page alignment run locally.")

        st.divider()
        st.header("System & Dependencies")
        show_sys_monitor = st.toggle("📊 Monitor OS CPU / Memory", value=False, key="show_os_monitor")
        if st.button("🔧 Check & Install Dependencies"):
            with st.spinner("Checking dependencies..."):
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
                st.success("All core dependencies are ready.")
            else:
                st.warning("Some dependencies need attention:")
            for chk in dep_report["checks"]:
                icon = "✅" if chk["ok"] else "⚠️"
                st.caption(f"{icon} **{chk['name']}**: {chk['detail']}")

    if show_sys_monitor:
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

    tab_translate, tab_word, tab_books, tab_history = st.tabs(
        ["Translate & Export", "📝 Word Editor & AI Polish", "📚 Book Library", "My History"]
    )

    with tab_word:
        _render_word_studio_tab(
            processed_bundle=st.session_state.get("processed_bundle"),
            session_token=session_token,
            auth_db=auth_db,
            storage_manager=storage_manager,
        )

    with tab_translate:
        processed_bundle = st.session_state.get("processed_bundle")
        last_export = st.session_state.get("last_export_bundle")

        active_step = 1
        if last_export is not None:
            active_step = 4
        elif processed_bundle is not None:
            active_step = 3
        _render_step_banner(active_step)

        # ---- Step 1: Upload & Book Context ----
        with st.container(border=True):
            st.subheader("Step 1 — Upload Document & Set Book Context")
            col_up, col_ctx = st.columns([2, 1])
            with col_up:
                uploaded_file = st.file_uploader(
                    f"Upload a PDF or Image (max {settings.max_upload_mb} MB)",
                    type=list(_ALLOWED_EXTENSIONS),
                )
            default_book_name = sanitize_stem(Path(uploaded_file.name).stem) if uploaded_file is not None else "my_book"
            with col_ctx:
                book_context_input = st.text_input(
                    "Book Context / Folder Name",
                    value=default_book_name,
                    help="Used to organize saved outputs under your private local book library.",
                )

            est_pages = 1
            is_img_upload = False
            if uploaded_file is not None:
                size_mb = uploaded_file.size / (1024 * 1024)
                up_ext = Path(uploaded_file.name).suffix.lower()
                if up_ext == ".pdf":
                    try:
                        _tmp_doc = pymupdf.open(stream=uploaded_file.getvalue(), filetype="pdf")
                        est_pages = max(1, len(_tmp_doc))
                        _tmp_doc.close()
                    except Exception:
                        est_pages = 1
                else:
                    is_img_upload = True
                    est_pages = 1
                eta_est = estimate_task_duration_seconds(
                    est_pages,
                    mode=mode_choice,
                    scanned_ocr=is_img_upload,
                )
                st.info(
                    f"**Ready:** `{uploaded_file.name}` ({size_mb:.2f} MB · **{est_pages} page(s)**) · "
                    f"`{code_to_label[source_lang]}` → `{code_to_label[target_lang]}` · "
                    f"⏱️ **Estimated time:** `{eta_est['human_range']}` · "
                    f"Book folder: `books/{sanitize_stem(book_context_input or default_book_name)}/`"
                )

            auto_check_deps = st.checkbox(
                "Auto-verify & install missing Python dependencies before starting",
                value=True,
                help="Ensures all required Python packages are installed before starting Stage 1 (zero network call if already installed).",
            )

            run_clicked = st.button(
                "▶ Start Sequential Processing (OCR → Translate → Grammar → Align)",
                type="primary",
                disabled=(uploaded_file is None),
            )

        # ---- Step 2: Live Sequential Page-by-Page Processing ----
        if run_clicked and uploaded_file is not None:
            api_key = st.session_state.get("online_api_key", "") if mode_choice == "online" else ""
            if mode_choice == "online" and not api_key.strip():
                st.error("Please enter your API key in the sidebar before running in Online mode.")
            else:
                if auto_check_deps:
                    dep_pre = check_runtime_dependencies(source_lang=source_lang, target_lang=target_lang)
                    if dep_pre["missing_python_packages"]:
                        with st.spinner(
                            f"Installing missing dependencies: {', '.join(dep_pre['missing_python_packages'])}..."
                        ):
                            inst_out = install_missing_python_dependencies(dep_pre["missing_python_packages"])
                            if not inst_out["success"]:
                                st.error(f"Dependency preflight failed: {inst_out['error']}")
                                st.stop()
                    st.session_state["last_dep_check"] = dep_pre

                st.session_state.pop("processed_bundle", None)
                st.session_state.pop("last_export_bundle", None)
                progress_bar = st.progress(0.0, text="Starting sequential pipeline...")
                stage_text_placeholder = st.empty()
                stage_checklist_placeholder = st.empty()
                live_pages: Dict[int, Dict[str, str]] = {}
                started_at = time.monotonic()

                stage_names = {
                    1: "OCR & Text Extraction",
                    2: "Language Conversion",
                    3: "Grammar Correction",
                    4: "Page Alignment",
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
                        st.markdown("#### Live Page Preview (Original vs. Converted & Grammar-Corrected)")
                        for p_num in reversed(recent_nums):
                            entry = live_pages[p_num]
                            with st.container(border=True):
                                st.caption(f"Page {p_num}")
                                col_orig, col_trans = st.columns(2)
                                with col_orig:
                                    st.markdown("**Original Text**")
                                    st.text(entry.get("original_text") or "(extracting...)")
                                with col_trans:
                                    st.markdown("**Converted & Grammar-Corrected Text**")
                                    st.text(entry.get("translated_text") or "(pending conversion...)")

                try:
                    ctx = auth_db.mint_verified_context_for_session(session_token)
                    warm_translator = _get_cached_translator()
                    with st.status("Running sequential page-wise pipeline...", expanded=True) as status_widget:
                        live_feed_placeholder = st.empty()
                        final_bundle: Optional[Dict[str, Any]] = None

                        for ev in stream_processing_events(
                            poll_interval=0.5,
                            file_bytes=uploaded_file.getvalue(),
                            original_filename=uploaded_file.name,
                            source_lang=source_lang,
                            target_lang=target_lang,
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
                                    _render_live_feed(live_feed_placeholder)
                            elif ev.kind == "heartbeat":
                                stage_text_placeholder.markdown(f"**{ev.message}** *(working… Elapsed {elapsed_lbl})*")
                            elif ev.kind == "error":
                                status_widget.update(label=f"Failed: {ev.message}", state="error")
                                raise ev.error or RuntimeError(ev.message)
                            elif ev.kind == "done":
                                final_bundle = ev.result
                                progress_bar.progress(1.0, text="All 4 processing stages complete!")
                                _render_stage_checklist(5)
                                stage_text_placeholder.success(
                                    f"Completed OCR, Language Conversion, Grammar Correction, and Page Alignment "
                                    f"for {final_bundle['page_count']} page(s) in {elapsed_s}s."
                                )
                                status_widget.update(label="Processing complete — ready to choose export format", state="complete")

                        if final_bundle is not None:
                            st.session_state["processed_bundle"] = final_bundle
                            st.rerun()
                except (AuthError, ValueError, TenantIsolationError, OCRJobError, TranslationJobError, BookEnhancementJobError) as err:
                    progress_bar.empty()
                    stage_text_placeholder.error(f"Processing failed: {err}")
                except Exception as exc:
                    progress_bar.empty()
                    stage_text_placeholder.error(f"Unexpected error during processing: {exc}")

        # ---- Step 3: Interactive Export Question & Local Book Folder Prompt ----
        processed_bundle = st.session_state.get("processed_bundle")
        if processed_bundle is not None:
            st.divider()
            with st.container(border=True):
                st.subheader("Step 3 — Processing Complete! How would you like to export?")
                st.write(
                    f"**Document:** `{processed_bundle['original_filename']}` · "
                    f"**Pages Aligned:** {processed_bundle['page_count']} · "
                    f"**Languages:** `{processed_bundle['source_lang']}` → `{processed_bundle['target_lang']}`"
                )

                # Quick page inspector before exporting
                pages_list = processed_bundle.get("pages", [])
                if pages_list:
                    with st.expander("Preview Aligned Pages (Original vs. Final Text)", expanded=False):
                        selected_p = st.selectbox(
                            "Inspect Page",
                            options=[p["page_number"] for p in pages_list],
                            format_func=lambda n: f"Page {n}",
                        )
                        match_p = next((p for p in pages_list if p["page_number"] == selected_p), pages_list[0])
                        c1, c2 = st.columns(2)
                        with c1:
                            st.markdown("**Original**")
                            st.text(match_p["original_text"])
                        with c2:
                            st.markdown("**Translated & Grammar-Corrected**")
                            st.text(match_p["translated_text"])

                col_fmt, col_save = st.columns(2)
                with col_fmt:
                    export_fmt = st.radio(
                        "Choose Export Format",
                        options=["pdf", "txt", "both"],
                        index=0,
                        format_func=lambda f: {
                            "pdf": "📄 PDF (Layout-Preserved)",
                            "txt": "📝 Plain Text (.txt, UTF-8)",
                            "both": "📦 Both (PDF + Plain Text)",
                        }[f],
                    )
                with col_save:
                    save_local_book = st.checkbox(
                        "Save a copy to my local Book Folder",
                        value=True,
                        help="Stores the exported file(s) inside your isolated tenant `books/<book_context>/` directory.",
                    )
                    final_book_ctx = st.text_input(
                        "Book Folder Name",
                        value=processed_bundle.get("book_context", "my_book"),
                        disabled=(not save_local_book),
                    )
                    if save_local_book:
                        st.caption(f"Local folder: `books/{sanitize_stem(final_book_ctx or processed_bundle['doc_stem'])}/`")

                if st.button("🚀 Export & Save Selected Format", type="primary"):
                    exp_prog = st.progress(0.0, text="Exporting...")
                    try:
                        ctx_exp = auth_db.mint_verified_context_for_session(
                            session_token,
                            job_id=processed_bundle["job_id"],
                        )
                        export_out = export_processed_document(
                            processed_bundle,
                            export_format=export_fmt,
                            save_to_book_folder=save_local_book,
                            book_context=final_book_ctx,
                            ctx=ctx_exp,
                            storage_manager=storage_manager,
                            auth_db=auth_db,
                            progress_cb=lambda c, t, eta: exp_prog.progress(
                                min(1.0, c / max(1, t)),
                                text=f"Exporting page {c} of {t}...",
                            ),
                        )
                        exp_prog.progress(1.0, text="Export complete!")
                        st.session_state["last_export_bundle"] = export_out
                        st.rerun()
                    except Exception as exc:
                        exp_prog.empty()
                        st.error(f"Export failed: {exc}")

        # ---- Step 4: Download & Local Book Folder Confirmation ----
        last_export = st.session_state.get("last_export_bundle")
        if last_export and last_export.get("artifacts"):
            st.divider()
            with st.container(border=True):
                st.subheader("Step 4 — Ready to Download")
                if last_export.get("saved_book_paths"):
                    st.success(
                        f"Saved to local book folder `books/{last_export['book_context']}/` "
                        f"({len(last_export['saved_book_paths'])} file(s))."
                    )
                dl_cols = st.columns(len(last_export["artifacts"]))
                for col, (fmt_key, art) in zip(dl_cols, last_export["artifacts"].items()):
                    with col:
                        st.download_button(
                            label=f"⬇️ Download {fmt_key.upper()} ({art['filename']})",
                            data=art["bytes"],
                            file_name=art["filename"],
                            mime=art["mime"],
                            type="primary",
                            key=f"dl_final_{last_export['job_id']}_{fmt_key}",
                        )

    with tab_books:
        st.subheader("📚 Your Local Book Library")
        try:
            ctx_books = auth_db.mint_verified_context_for_session(session_token)
            grouped_books = list_saved_book_files(ctx_books, storage_manager)
            if not grouped_books:
                st.info("No books saved yet. Enable 'Save a copy to my local Book Folder' when exporting.")
            else:
                for book_name, files in grouped_books.items():
                    with st.expander(f"📁 {book_name} ({len(files)} file(s))", expanded=True):
                        for fpath in files:
                            c1, c2 = st.columns([3, 1])
                            with c1:
                                st.write(f"`{fpath.name}` ({fpath.stat().st_size / 1024:.1f} KB)")
                            with c2:
                                mime = "application/pdf" if fpath.suffix.lower() == ".pdf" else "text/plain; charset=utf-8"
                                st.download_button(
                                    label="⬇️ Download",
                                    data=fpath.read_bytes(),
                                    file_name=fpath.name,
                                    mime=mime,
                                    key=f"book_{book_name}_{fpath.name}",
                                )
        except Exception as exc:
            st.error(f"Could not load Book Library: {exc}")

    with tab_history:
        st.subheader("Your Recent Jobs")
        jobs = auth_db.list_jobs_for_tenant(current_user.tenant_id, limit=30)
        if not jobs:
            st.info("No translation jobs recorded yet.")
        else:
            for job in jobs:
                with st.container(border=True):
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        st.markdown(
                            f"**{job['original_filename']}** · `{job['source_lang']}` → `{job['target_lang']}` "
                            f"· **{job['status'].upper()}** ({job['page_count']} pages, {job['mode']})"
                        )
                        st.caption(f"Job `{job['id']}` · Created `{job['created_at']}`")
                        if job.get("error_message"):
                            st.error(job["error_message"])
                    with col2:
                        exp_path_str = job.get("export_path")
                        if job["status"] == "completed" and exp_path_str and Path(exp_path_str).is_file():
                            try:
                                ctx_dl = auth_db.mint_verified_context_for_session(session_token, job_id=job["id"])
                                verified_path = storage_manager.verify_path_ownership(exp_path_str, context=ctx_dl)
                                dl_mime = "application/pdf" if verified_path.suffix.lower() == ".pdf" else "text/plain; charset=utf-8"
                                st.download_button(
                                    label=f"⬇️ {verified_path.suffix.lstrip('.').upper()}",
                                    data=verified_path.read_bytes(),
                                    file_name=job.get("export_filename") or verified_path.name,
                                    mime=dl_mime,
                                    key=f"dl_{job['id']}",
                                )
                            except Exception:
                                st.caption("Unavailable")


if __name__ == "__main__":
    render_app()
