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
import io
import os
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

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
from ocr.ocr_pipeline import OCRJobError, run_ocr_job
from services.auth_db import AuthDatabase, AuthError, AuthenticatedUser, get_default_auth_db_path
from services.book_enhance_worker import BookEnhancementJobError, run_book_enhancement_job
from services.keychain_manager import request_credentials_scope
from services.storage_manager import StorageManager, atomic_write_bytes, sanitize_stem
from services.tenant_context import (
    TenantIsolationError,
    TenantJobContext,
    create_verified_context_issuer,
    tenant_job_scope,
)
from translation.domain_profiles import DEFAULT_DOMAIN_PROFILE, VALID_DOMAIN_PROFILES
from translation.translation_pipeline import TranslationJobError, run_translation_job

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

    def _report(frac: float, msg: str) -> None:
        if stage_cb is not None:
            stage_cb(max(0.0, min(1.0, float(frac))), msg)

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
            _report(0.02, "Validating and storing uploaded document in isolated workspace...")
            input_pdf_path = prepare_uploaded_pdf(
                file_bytes,
                original_filename,
                ctx=ctx,
                storage_manager=storage_manager,
                max_upload_mb=cfg.max_upload_mb,
            )
            doc_stem = sanitize_stem(Path(original_filename or "document").stem)

            # Stage 1: OCR / Digital Text Extraction (5% -> 25%)
            _report(0.05, "Stage 1/4: Extracting text and running OCR...")

            def _ocr_prog(page_dict: Dict[str, Any], completed: int, total: int, eta: float) -> None:
                pct = 0.05 + 0.20 * (completed / max(1, total))
                _report(pct, f"Stage 1/4 (OCR): Page {completed}/{total} (ETA ~{eta:.0f}s)")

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

            document_id: Optional[str] = None
            if auth_db is not None and ctx.user_id:
                document_id = auth_db.record_document(
                    tenant_id=ctx.tenant_id,
                    user_id=ctx.user_id,
                    original_filename=original_filename or "document.pdf",
                    sha256=hashlib.sha256(file_bytes).hexdigest(),
                    size_bytes=len(file_bytes),
                    page_count=len(ocr_res["pages"]),
                    storage_path=str(input_pdf_path),
                )

            # Stage 2: Offline IndicTrans2 Translation (25% -> 70%)
            _report(0.25, "Stage 2/4: Translating pages locally...")

            def _trans_prog(page_dict: Dict[str, Any], completed: int, total: int, eta: float) -> None:
                pct = 0.25 + 0.45 * (completed / max(1, total))
                _report(pct, f"Stage 2/4 (Translation): Page {completed}/{total} (ETA ~{eta:.0f}s)")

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
            _report(0.70, f"Stage 3/4: Enhancing translated text ({norm_mode} mode)...")

            def _enh_prog(completed: int, total: int, elapsed: float, eta: float) -> None:
                pct = 0.70 + 0.15 * (completed / max(1, total))
                _report(pct, f"Stage 3/4 (Enhancement): Page {completed}/{total}")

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
                        progress_cb=_enh_prog,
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
                    progress_cb=_enh_prog,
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
            _report(0.85, "Stage 4/4: Reconstructing and exporting PDF...")
            export_filename = f"{doc_stem}_{target_lang}.pdf"
            export_pdf_path = storage_manager.allocate_export_path(export_filename, context=ctx)

            def _exp_prog(completed: int, total: int, eta: float) -> None:
                pct = 0.85 + 0.15 * (completed / max(1, total))
                _report(pct, f"Stage 4/4 (PDF Export): Page {completed}/{total}")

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

            _report(1.0, "Completed! Your translated PDF is ready for download.")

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


def render_app() -> None:
    """Renders the authenticated Streamlit UI backed by SQLite."""
    settings = load_server_settings()
    storage_manager = StorageManager(base_dir=settings.storage_root)
    auth_db = AuthDatabase(db_path=settings.auth_db_path)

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

    st.title("📄 Local AI Multilingual Document Translator")
    st.caption(
        "Headless OCR → IndicTrans2 Translation → Enhancement → PDF Export "
        f"(User: `{current_user.username}` | Workspace: `{current_user.tenant_id}` | Mode: `{settings.execution_mode}`)"
    )

    # Sidebar: Account info, Sign Out, Languages, Mode, and Session-Only API Key
    with st.sidebar:
        st.subheader(f"👤 {current_user.full_name}")
        st.caption(f"`{current_user.email}` · role: `{current_user.role}`")
        if st.button("Sign Out"):
            auth_db.revoke_session(session_token)
            for key in ("auth_session_token", "online_api_key", "last_export_result"):
                st.session_state.pop(key, None)
            st.rerun()

        st.divider()
        st.header("Processing Settings")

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
            "Domain Profile",
            options=profile_keys,
            index=profile_keys.index(DEFAULT_DOMAIN_PROFILE) if DEFAULT_DOMAIN_PROFILE in profile_keys else 0,
        )

        st.divider()
        mode_choice = st.radio(
            "Enhancement Mode",
            options=["offline", "online"],
            index=0,
            format_func=lambda m: "Offline (100% Local — No External Requests)" if m == "offline" else "Online (Optional AI Post-Edit)",
        )

        provider_name = "openai"
        model_name = ""
        redaction_enabled = True

        if mode_choice == "online":
            st.warning("Online mode sends translated page text to your selected provider. Enable PII redaction below to mask sensitive tokens.")
            provider_name = st.selectbox("AI Provider", options=list(_SERVER_ONLINE_PROVIDERS), index=0)
            model_name = st.text_input("Model Name (optional)", value="", placeholder="e.g. gpt-4o-mini")
            redaction_enabled = st.checkbox("Redact PII before sending to AI provider", value=True)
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
            st.info("100% Offline mode: OCR, IndicTrans2 translation, rule-based enhancement, and PDF export run locally.")

    tab_translate, tab_history = st.tabs(["Translate & Export", "My History"])

    with tab_translate:
        uploaded_file = st.file_uploader(
            f"Upload a PDF or Image (max {settings.max_upload_mb} MB)",
            type=list(_ALLOWED_EXTENSIONS),
        )

        if uploaded_file is not None:
            size_mb = uploaded_file.size / (1024 * 1024)
            st.write(f"**Selected file:** `{uploaded_file.name}` ({size_mb:.2f} MB)")

        run_clicked = st.button(
            "Run Translation & Export PDF",
            type="primary",
            disabled=(uploaded_file is None),
        )

        if run_clicked and uploaded_file is not None:
            api_key = st.session_state.get("online_api_key", "") if mode_choice == "online" else ""
            if mode_choice == "online" and not api_key.strip():
                st.error("Please enter your API key in the sidebar before running in Online mode.")
            else:
                progress_bar = st.progress(0.0, text="Starting isolated job...")
                status_box = st.empty()

                def _ui_stage_cb(frac: float, message: str) -> None:
                    progress_bar.progress(frac, text=message)
                    status_box.info(message)

                try:
                    ctx = auth_db.mint_verified_context_for_session(session_token)
                    result = run_web_pipeline(
                        file_bytes=uploaded_file.getvalue(),
                        original_filename=uploaded_file.name,
                        source_lang=source_lang,
                        target_lang=target_lang,
                        mode=mode_choice,
                        domain_profile=domain_profile,
                        provider_name=provider_name,
                        model_name=model_name,
                        api_key=api_key,
                        redaction_enabled=redaction_enabled,
                        ctx=ctx,
                        storage_manager=storage_manager,
                        settings=settings,
                        auth_db=auth_db,
                        stage_cb=_ui_stage_cb,
                    )
                    st.session_state["last_export_result"] = result
                    status_box.success(
                        f"Done! Processed {result['page_count']} page(s) "
                        f"({result['direct_pages']} digital, {result['ocr_pages']} OCR)."
                    )
                except (AuthError, ValueError, TenantIsolationError, OCRJobError, TranslationJobError, BookEnhancementJobError) as err:
                    progress_bar.empty()
                    status_box.error(f"Processing failed: {err}")
                except Exception as exc:
                    progress_bar.empty()
                    status_box.error(f"Unexpected error during processing: {exc}")

        last_result = st.session_state.get("last_export_result")
        if last_result and last_result.get("export_pdf_bytes"):
            st.divider()
            st.subheader("Exported PDF Ready")
            st.write(
                f"**Job:** `{last_result['job_id']}` | "
                f"**Pages:** {last_result['page_count']} | "
                f"**Languages:** `{last_result['source_lang']}` → `{last_result['target_lang']}` | "
                f"**Mode:** `{last_result['mode']}`"
            )
            st.download_button(
                label=f"⬇️ Download {last_result['export_filename']}",
                data=last_result["export_pdf_bytes"],
                file_name=last_result["export_filename"],
                mime="application/pdf",
                type="primary",
            )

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
                                st.download_button(
                                    label="⬇️ PDF",
                                    data=verified_path.read_bytes(),
                                    file_name=job.get("export_filename") or verified_path.name,
                                    mime="application/pdf",
                                    key=f"dl_{job['id']}",
                                )
                            except Exception:
                                st.caption("Unavailable")


if __name__ == "__main__":
    render_app()
