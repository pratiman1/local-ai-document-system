"""
services/book_enhance_worker.py
--------------------------------
Background QThread worker orchestrating book-wide enhancement:
1. Supports both Offline (local engines, rule-based) and Online (external AI provider) modes.
2. Implements cooperative Pause, Resume, and Cancel without data loss.
3. Automatically saves recovery checkpoints after each page for crash/restart recovery.
4. Enforces retry limits (max 2 retries) on online rate-limits/timeouts before marking Failed.
5. Performs entity safety checks and visual diff generation on every completed page.
6. Enforces per-page memory clean-up for 8 GB RAM compliance.
7. Logs metadata-only audit entries for all online requests (zero text/keys stored).
"""

import os
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Callable

_SKIP_QT_HEADLESS = (
    os.environ.get("APP_EXECUTION_MODE", "").strip().lower() == "server"
    or os.environ.get("LOCALAI_NODE_ROLE", "").strip().lower() == "ephemeral_gpu_worker"
)
try:
    if _SKIP_QT_HEADLESS:
        raise ImportError("Headless server/worker mode skips PySide6")
    from PySide6.QtCore import QThread, Signal
    from PySide6.QtWidgets import QApplication
    _HAS_PYSIDE6 = True
except ImportError:  # Headless server / worker environments without PySide6
    QThread = object      # type: ignore[misc,assignment]
    Signal = None         # type: ignore[assignment]
    QApplication = None   # type: ignore[misc,assignment]
    _HAS_PYSIDE6 = False

from config.settings import EXPORTS_DIR, is_server_mode
from services.enhance_safety_checker import EnhanceSafetyChecker, parse_page_ranges
from services.offline_enhancer import OfflineEnhancer, free_offline_memory
from services.ai_provider import get_ai_provider, AIProviderError
from services.keychain_manager import get_api_key, get_provider_config
from services.redaction_manager import redact_sensitive_data, restore_sensitive_data
from services.audit_logger import log_ai_request
from services.tenant_context import (
    TenantJobContext,
    TenantIsolationError,
    get_current_tenant_context,
    resolve_tenant_context,
    tenant_job_scope,
)
from services.storage_manager import (
    StorageManager,
    atomic_write_json,
    get_storage_manager,
    path_lock,
    resolve_within,
    sanitize_stem,
)


class BookEnhancementJobError(Exception):
    """Structured error raised by `run_book_enhancement_job` on pre-flight/fatal failures."""
    pass


def _is_fast_test_backoff_mode() -> bool:
    """Preserves fast retry backoff in offscreen/headless test environments."""
    if os.environ.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen":
        return True
    if _HAS_PYSIDE6 and QApplication is not None:
        try:
            if QApplication.platformName() == "offscreen":
                return True
        except Exception:
            pass
    return False


def get_enhancement_recovery_path(
    doc_stem: str = "document",
    *,
    tenant_context: Optional[TenantJobContext] = None,
    storage_manager: Optional[StorageManager] = None,
) -> Path:
    """
    Returns the isolated recovery file path:
    - Server mode / explicit TenantJobContext: strictly inside
      `storage/tenants/<tenant_id>/jobs/<job_id>/checkpoints/<safe_stem>_<job_id>_enhance_recovery.json`.
    - Desktop mode (no tenant context): sanitized path verified inside `EXPORTS_DIR`.
    """
    safe_stem = sanitize_stem(doc_stem or "document")
    ctx = resolve_tenant_context(
        tenant_context,
        require_in_server_mode=True,
        require_job=True,
    )
    if ctx is not None:
        sm = storage_manager or get_storage_manager()
        filename = f"{safe_stem}_{ctx.job_id}_enhance_recovery.json"
        return sm.allocate_checkpoint_path(filename, context=ctx, create=True)

    return resolve_within(EXPORTS_DIR, f"{safe_stem}_enhance_recovery.json")


def save_enhancement_recovery_checkpoint(
    pages_state: Dict[int, Dict[str, Any]],
    completed_count: int,
    *,
    doc_stem: str = "document",
    mode: str = "offline",
    strategy: str = "rule_based",
    provider_name: str = "",
    model_name: str = "",
    total_pages: int = 0,
    tenant_context: Optional[TenantJobContext] = None,
    storage_manager: Optional[StorageManager] = None,
    recovery_path: Optional[Path] = None,
) -> Optional[Path]:
    """Persists intermediate page state atomically to disk. Strictly zero keys or raw prompts saved."""
    try:
        rec_file = recovery_path or get_enhancement_recovery_path(
            doc_stem=doc_stem,
            tenant_context=tenant_context,
            storage_manager=storage_manager,
        )
        rec_file.parent.mkdir(parents=True, exist_ok=True)
        safe_stem = sanitize_stem(doc_stem or "document")
        payload: Dict[str, Any] = {
            "doc_stem": safe_stem,
            "mode": mode,
            "strategy": strategy,
            "provider_name": provider_name,
            "model_name": model_name,
            "total_pages": total_pages,
            "completed_count": completed_count,
            "last_updated": time.time(),
            "pages": {str(p): data for p, data in pages_state.items()},
        }
        ctx = resolve_tenant_context(
            tenant_context,
            require_in_server_mode=True,
            require_job=True,
        )
        if ctx is not None:
            payload["tenant_id"] = ctx.tenant_id
            payload["job_id"] = ctx.job_id
        with path_lock(rec_file):
            atomic_write_json(rec_file, payload, indent=2)
        return rec_file
    except TenantIsolationError:
        raise
    except Exception:
        if is_server_mode():
            raise
        return None


def run_book_enhancement_job(
    pages_data: List[Dict[str, Any]],
    *,
    mode: str = "offline",
    scope: str = "all",
    strategy: str = "rule_based",
    target_pages: Optional[List[int]] = None,
    provider_name: str = "",
    model_name: str = "",
    doc_stem: str = "document",
    source_lang: str = "eng",
    target_lang: str = "hin",
    redaction_enabled: bool = False,
    allow_online_ai: bool = False,
    custom_provider: Optional[Any] = None,
    tenant_context: Optional[TenantJobContext] = None,
    storage_manager: Optional[StorageManager] = None,
    offline_enhancer: Optional[OfflineEnhancer] = None,
    progress_cb: Optional[Callable[[int, int, float, float], None]] = None,
    page_started_cb: Optional[Callable[[int, int], None]] = None,
    page_completed_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    status_cb: Optional[Callable[[str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    pause_check: Optional[Callable[[], bool]] = None,
    sleep_fn: Optional[Callable[[float], None]] = None,
) -> Dict[str, Any]:
    """
    Headless, PySide6-free book enhancement runner reusable by desktop QThread wrappers,
    FastAPI backends, and Celery background workers.

    - Preserves offline/online modes, PII redaction/restoration, retry limits (max 2 retries),
      entity safety checks, metadata-only audit logging, recovery checkpoints, and per-page
      memory cleanup.
    - Enforces `resolve_tenant_context(..., require_in_server_mode=True, require_job=True)`
      and executes strictly inside `tenant_job_scope(ctx)`.
    """
    norm_mode = (mode or "offline").lower().strip()
    norm_scope = (scope or "all").lower().strip()
    norm_strategy = (strategy or "rule_based").lower().strip()
    target_list = list(target_pages or [])
    clean_stem = doc_stem or "document"
    enhancer = offline_enhancer or OfflineEnhancer()
    glossary_terms = list(enhancer.get_glossary(target_lang).keys())
    sleeper = sleep_fn or time.sleep
    effective_ctx = tenant_context if tenant_context is not None else get_current_tenant_context()

    ctx = resolve_tenant_context(
        effective_ctx,
        require_in_server_mode=True,
        require_job=True,
    )

    def _is_cancelled() -> bool:
        return bool(cancel_check and cancel_check())

    def _is_paused() -> bool:
        return bool(pause_check and pause_check())

    def _emit_progress(completed: int, total: int, t_start: float) -> None:
        if progress_cb is None:
            return
        elapsed = time.time() - t_start
        rate = completed / max(0.1, elapsed)
        left = total - completed
        eta = left / max(0.1, rate)
        progress_cb(completed, total, elapsed, eta)

    def _execute() -> Dict[str, Any]:
        t_start = time.time()
        total_doc_pages = len(pages_data)

        # 1. Resolve pages to process based on scope
        pages_to_run: List[int] = []
        if norm_scope == "all":
            pages_to_run = list(range(1, total_doc_pages + 1))
        elif norm_scope == "selected":
            pages_to_run = [p for p in target_list if 1 <= p <= total_doc_pages]
        elif norm_scope == "flagged":
            for p_dict in pages_data:
                p_num = p_dict.get("page_number", 1)
                hint = p_dict.get("quality_hint", "")
                status = p_dict.get("status", "")
                if hint in ("Review suggested", "Failed check") or status == "Failed":
                    pages_to_run.append(p_num)
        elif norm_scope == "current":
            p_curr = target_list[0] if target_list else 1
            pages_to_run = [p_curr]
        else:
            pages_to_run = list(range(1, total_doc_pages + 1))

        if not pages_to_run:
            return {
                "cancelled": False,
                "completed_count": 0,
                "total_target": 0,
                "pages": {},
            }

        total_target = len(pages_to_run)
        completed_count = 0
        pages_state: Dict[int, Dict[str, Any]] = {}

        # 2. Online Mode Pre-flight Check
        provider_obj = None
        if norm_mode == "online":
            if not allow_online_ai:
                raise BookEnhancementJobError(
                    "Online AI enhancement is disabled in Settings. Switch on 'Allow online AI enhancement' first."
                )

            api_key = get_api_key(provider_name) or ""
            cfg = get_provider_config(provider_name)
            base_url = cfg.get("base_url", "")
            effective_model = model_name or cfg.get("model_name", "")

            if custom_provider is not None:
                provider_obj = custom_provider
            else:
                try:
                    provider_obj = get_ai_provider(
                        provider_name,
                        api_key=api_key,
                        model_name=effective_model,
                        base_url=base_url,
                    )
                except Exception as e:
                    raise BookEnhancementJobError(
                        f"Could not initialize AI provider '{provider_name}': {e}"
                    ) from e

        # 3. Main Page-by-Page Loop
        for p_num in pages_to_run:
            if _is_cancelled():
                return {
                    "cancelled": True,
                    "completed_count": completed_count,
                    "total_target": total_target,
                    "pages": pages_state,
                }

            while _is_paused() and not _is_cancelled():
                sleeper(0.1)

            if _is_cancelled():
                return {
                    "cancelled": True,
                    "completed_count": completed_count,
                    "total_target": total_target,
                    "pages": pages_state,
                }

            if page_started_cb is not None:
                page_started_cb(p_num, total_target)

            # Retrieve page data
            page_info = next((p for p in pages_data if p.get("page_number") == p_num), None)
            source_text = ""
            current_text = ""
            is_blank = False
            if page_info:
                source_text = page_info.get("cleaned_text") or page_info.get("text") or ""
                current_text = page_info.get("translated_text") or ""
                is_blank = page_info.get("is_blank", False) or not current_text.strip()

            # Handle blank pages cleanly (Treated as Done, zero network calls, zero warnings)
            if is_blank or not current_text.strip():
                page_res = {
                    "page_number": p_num,
                    "status": "Done",
                    "mode_used": "None (Blank Page)",
                    "quality_hint": "OK",
                    "change_percent": 0.0,
                    "word_diff_html": "<em>Blank or divider page (preserved intact).</em>",
                    "enhanced_translation": "",
                    "current_translation": "",
                    "source_text": source_text,
                    "flags": [],
                    "is_blank": True,
                }
                pages_state[p_num] = page_res
                if page_completed_cb is not None:
                    page_completed_cb(page_res)
                completed_count += 1
                _emit_progress(completed_count, total_target, t_start)
                continue

            # Process Page (Offline or Online)
            enhanced_text = current_text
            mode_label = ""
            error_msg = ""

            if norm_mode == "offline":
                try:
                    enhanced_text, mode_label = enhancer.enhance_page(
                        strategy=norm_strategy,
                        source_text=source_text,
                        current_text=current_text,
                        source_lang=source_lang,
                        target_lang=target_lang,
                    )
                except Exception as e:
                    error_msg = f"Offline enhancement error: {e}"
            else:
                # Online Mode with Redaction, Retries, and Audit Logging
                mode_label = f"Online: {provider_obj.name()} ({provider_obj.model_name})"
                text_to_send = current_text
                placeholder_map = {}

                if redaction_enabled:
                    text_to_send, placeholder_map = redact_sensitive_data(current_text)

                # Retry at most twice on error
                success = False
                last_err = ""
                fast_backoff = _is_fast_test_backoff_mode()
                for attempt in range(3):
                    if _is_cancelled():
                        break
                    try:
                        if status_cb is not None:
                            status_cb(
                                f"Online request in progress with {provider_obj.name()} "
                                f"(Page {p_num} of {total_doc_pages})"
                                + (f" [Retry {attempt}]" if attempt > 0 else "")
                            )

                        raw_result = provider_obj.enhance(
                            text=text_to_send,
                            task="doubtful" if source_text else "grammar",
                            source_lang=source_lang,
                            target_lang=target_lang,
                            user_instructions="Strictly preserve all numbers, dates, proper names, and glossary terms.",
                        )

                        if redaction_enabled and placeholder_map:
                            enhanced_text = restore_sensitive_data(raw_result, placeholder_map)
                        else:
                            enhanced_text = raw_result

                        log_ai_request(
                            provider=provider_obj.name(),
                            model=getattr(provider_obj, "model_name", model_name),
                            char_count=len(text_to_send),
                            page_number=p_num,
                            is_local=getattr(provider_obj, "is_local", False),
                            context=ctx,
                            storage_manager=storage_manager,
                        )
                        success = True
                        break
                    except Exception as e:
                        last_err = str(e)
                        backoff = 0.05 * (attempt + 1) if fast_backoff else 1.0 * (attempt + 1)
                        sleeper(backoff)

                if not success:
                    error_msg = f"Provider error after retries: {last_err}"

            # Run Safety Checks
            if error_msg:
                page_res = {
                    "page_number": p_num,
                    "status": "Failed",
                    "mode_used": mode_label or "Online",
                    "quality_hint": "Failed check",
                    "change_percent": 0.0,
                    "word_diff_html": f'<span style="color: red;">{error_msg}</span>',
                    "enhanced_translation": current_text,
                    "current_translation": current_text,
                    "source_text": source_text,
                    "flags": [error_msg],
                    "is_blank": False,
                }
            else:
                safety = EnhanceSafetyChecker.check_safety(
                    source_text=source_text,
                    current_text=current_text,
                    enhanced_text=enhanced_text,
                    target_lang=target_lang,
                    glossary_terms=glossary_terms,
                )

                status = "Done" if safety["is_valid"] else "Failed"
                page_res = {
                    "page_number": p_num,
                    "status": status,
                    "mode_used": mode_label,
                    "quality_hint": safety["quality_hint"],
                    "change_percent": safety["change_percent"],
                    "word_diff_html": safety["word_diff_html"],
                    "enhanced_translation": enhanced_text,
                    "current_translation": current_text,
                    "source_text": source_text,
                    "flags": safety["flags"],
                    "is_blank": False,
                }

            pages_state[p_num] = page_res
            if page_completed_cb is not None:
                page_completed_cb(page_res)
            completed_count += 1

            # Save recovery checkpoint and emit progress
            save_enhancement_recovery_checkpoint(
                pages_state,
                completed_count,
                doc_stem=clean_stem,
                mode=norm_mode,
                strategy=norm_strategy,
                provider_name=provider_name,
                model_name=model_name,
                total_pages=total_doc_pages,
                tenant_context=ctx,
                storage_manager=storage_manager,
            )
            _emit_progress(completed_count, total_target, t_start)
            free_offline_memory()

        return {
            "cancelled": False,
            "completed_count": completed_count,
            "total_target": total_target,
            "pages": pages_state,
        }

    if ctx is not None:
        with tenant_job_scope(ctx):
            return _execute()
    return _execute()


if _HAS_PYSIDE6:
    class BookEnhanceWorkerThread(QThread):
        """
        Desktop PySide6 QThread compatibility wrapper delegating to `run_book_enhancement_job`.
        """

        page_started = Signal(int, int)                           # current_page_num, total_pages
        page_completed = Signal(dict)                             # page_dict result
        progress_updated = Signal(int, int, float, float)         # completed, total, elapsed_sec, eta_sec
        status_message = Signal(str)                              # user-visible status message
        finished = Signal(dict)                                   # overall summary dict
        cancelled = Signal(dict)                                  # cancellation summary dict
        error = Signal(str)                                       # error message

        def __init__(
            self,
            pages_data: List[Dict[str, Any]],
            mode: str = "offline",               # "offline" or "online"
            scope: str = "all",                  # "all", "flagged", "selected", "current"
            strategy: str = "rule_based",        # "rule_based", "high_quality", "other_engine"
            target_pages: Optional[List[int]] = None,
            provider_name: str = "",
            model_name: str = "",
            doc_stem: str = "document",
            source_lang: str = "eng",
            target_lang: str = "hin",
            redaction_enabled: bool = False,
            allow_online_ai: bool = False,
            custom_provider: Optional[Any] = None,
            tenant_context: Optional[TenantJobContext] = None,
            storage_manager: Optional[StorageManager] = None,
            parent=None,
        ):
            super().__init__(parent)
            self.pages_data = pages_data
            self.mode = mode.lower().strip()
            self.scope = scope.lower().strip()
            self.strategy = strategy.lower().strip()
            self.target_pages = target_pages or []
            self.provider_name = provider_name
            self.model_name = model_name
            self.doc_stem = doc_stem or "document"
            self.source_lang = source_lang
            self.target_lang = target_lang
            self.redaction_enabled = redaction_enabled
            self.allow_online_ai = allow_online_ai
            self.custom_provider = custom_provider
            self.tenant_context: Optional[TenantJobContext] = (
                tenant_context if tenant_context is not None else get_current_tenant_context()
            )
            self.storage_manager: Optional[StorageManager] = storage_manager

            self._is_paused = False
            self._is_cancelled = False
            self.offline_enhancer = OfflineEnhancer()
            self.glossary_terms = list(self.offline_enhancer.get_glossary(target_lang).keys())

        def pause(self):
            """Pauses processing after the current page completes."""
            self._is_paused = True
            self.status_message.emit("Enhancement paused. Click Resume to continue.")

        def resume(self):
            """Resumes paused processing."""
            self._is_paused = False
            self.status_message.emit("Resuming enhancement...")

        def cancel(self):
            """Cooperatively cancels processing and preserves all completed pages."""
            self._is_cancelled = True
            self.status_message.emit("Cancelling enhancement... preserving completed pages.")

        def is_paused(self) -> bool:
            return self._is_paused

        def is_cancelled(self) -> bool:
            return self._is_cancelled

        def get_recovery_file_path(self) -> Path:
            return get_enhancement_recovery_path(
                doc_stem=self.doc_stem,
                tenant_context=self.tenant_context,
                storage_manager=self.storage_manager,
            )

        def _save_recovery_checkpoint(self, pages_state: Dict[int, Dict[str, Any]], completed_count: int):
            save_enhancement_recovery_checkpoint(
                pages_state,
                completed_count,
                doc_stem=self.doc_stem,
                mode=self.mode,
                strategy=self.strategy,
                provider_name=self.provider_name,
                model_name=self.model_name,
                total_pages=len(self.pages_data),
                tenant_context=self.tenant_context,
                storage_manager=self.storage_manager,
            )

        def run(self):
            """Executes the enhancement job by delegating to headless `run_book_enhancement_job`."""
            try:
                result = run_book_enhancement_job(
                    pages_data=self.pages_data,
                    mode=self.mode,
                    scope=self.scope,
                    strategy=self.strategy,
                    target_pages=self.target_pages,
                    provider_name=self.provider_name,
                    model_name=self.model_name,
                    doc_stem=self.doc_stem,
                    source_lang=self.source_lang,
                    target_lang=self.target_lang,
                    redaction_enabled=self.redaction_enabled,
                    allow_online_ai=self.allow_online_ai,
                    custom_provider=self.custom_provider,
                    tenant_context=self.tenant_context,
                    storage_manager=self.storage_manager,
                    offline_enhancer=self.offline_enhancer,
                    progress_cb=self.progress_updated.emit,
                    page_started_cb=self.page_started.emit,
                    page_completed_cb=self.page_completed.emit,
                    status_cb=self.status_message.emit,
                    cancel_check=lambda: self._is_cancelled,
                    pause_check=lambda: self._is_paused,
                    sleep_fn=lambda sec: self.msleep(max(1, int(sec * 1000))),
                )
            except (BookEnhancementJobError, TenantIsolationError) as err:
                self.error.emit(str(err))
                return
            except Exception as err:
                self.error.emit(str(err))
                return

            if result.get("cancelled"):
                self.cancelled.emit(result)
            else:
                self.finished.emit(result)
else:
    class BookEnhanceWorkerThread:  # type: ignore[no-redef]
        """Headless stub raised only if desktop QThread wrapper is instantiated without PySide6."""

        def __init__(self, *args, **kwargs):
            raise RuntimeError(
                "PySide6 is required to instantiate BookEnhanceWorkerThread. "
                "Use `run_book_enhancement_job(...)` in headless server/worker environments."
            )
