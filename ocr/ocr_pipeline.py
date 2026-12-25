"""
ocr/ocr_pipeline.py
-------------------
High-performance, memory-bounded document OCR pipeline.
Coordinates:
1. Smart page handling: digital text extraction vs. scanned page OCR.
2. Parallel streaming rendering with strict bounded memory.
3. Light contrast preprocessing with conditional deep cleanup.
4. Dynamic RAM-aware worker pool sizing.
5. Periodic recovery checkpointing every N pages.
6. Non-blocking QThread worker for responsive UI execution.
"""

import gc
import inspect
import json
import os
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, Callable

from PIL import Image, ImageOps, ImageStat, ImageFilter, ImageEnhance
import pymupdf as fitz
_SKIP_QT_HEADLESS = (
    os.environ.get("APP_EXECUTION_MODE", "").strip().lower() == "server"
    or os.environ.get("LOCALAI_NODE_ROLE", "").strip().lower() == "ephemeral_gpu_worker"
)
try:
    if _SKIP_QT_HEADLESS:
        raise ImportError("Headless server/worker mode skips PySide6")
    from PySide6.QtCore import QThread, Signal
    _HAS_PYSIDE6 = True
except ImportError:  # Headless server / worker environments without PySide6
    QThread = object  # type: ignore[misc,assignment]
    Signal = None     # type: ignore[assignment]
    _HAS_PYSIDE6 = False

from config.settings import (
    OCR_DEFAULT_DPI,
    OCR_MIN_TEXT_CHARS,
    OCR_MAX_WORKERS,
    OCR_RECOVERY_INTERVAL,
    RECOVERY_DIR,
    is_server_mode,
)
from ocr.base_engine import OCREngine
from ocr.engine_factory import get_engine
from ocr.language_mapping import map_app_lang_to_tesseract
from ocr.page_paragraphs import page_text_in_paragraphs


def maybe_upgrade_low_confidence_scan_with_do_vlm(
    page_text: str,
    confidence: float,
    image_b64: str,
    *,
    confidence_threshold: float = 65.0,
    runtime_secrets: Optional[Any] = None,
    transport_fn: Optional[Callable[..., Any]] = None,
) -> Tuple[str, bool]:
    """
    Upgrades low-confidence scanned pages (<65% Tesseract OCR confidence) using
    DigitalOcean Serverless VLM OCR when configured in Admin Vault.
    Returns `(final_text, upgraded_via_vlm)`. Zero overhead when confidence >= threshold or offline.
    """
    if float(confidence) >= float(confidence_threshold) or not (image_b64 or "").strip():
        return page_text, False
    try:
        rts = runtime_secrets
        if rts is None:
            from services.runtime_secrets import get_runtime_secrets_service
            rts = get_runtime_secrets_service()
        res = rts.call_do_vlm_ocr(image_b64, transport_fn=transport_fn)
        if res.get("ok") and str(res.get("text") or "").strip():
            return str(res["text"]).strip(), True
    except Exception:
        pass
    return page_text, False
from services.tenant_context import (
    TenantJobContext,
    TenantIsolationError,
    bind_context_to_callable,
    get_current_tenant_context,
    resolve_tenant_context,
    tenant_job_scope,
)
from services.storage_manager import (
    StorageManager,
    atomic_write_json,
    get_storage_manager,
    path_lock,
)


# ==============================================================================
# 1. SMART PAGE HANDLING & PREPROCESSING
# ==============================================================================

def page_has_selectable_text(page: fitz.Page, min_chars: int = OCR_MIN_TEXT_CHARS) -> Tuple[bool, str]:
    """
    Checks if a PDF page already contains real selectable digital text.

    Returns:
        (True, text) if selectable text meets threshold, skipping OCR.
        (False, "") if page is scanned or image-only.
    """
    try:
        raw_text = page.get_text()
        stripped = raw_text.strip()
        # Count non-whitespace characters to filter out stray artifacts
        char_count = len([c for c in stripped if not c.isspace()])
        if char_count >= min_chars:
            return True, raw_text
    except Exception:
        pass
    return False, ""


def render_page_to_image(page: fitz.Page, dpi: int = OCR_DEFAULT_DPI) -> Image.Image:
    """
    Renders a single PDF page to a high-resolution PIL RGB Image at the specified DPI.
    Immediately releases the underlying PyMuPDF pixmap from memory.
    """
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=matrix, alpha=False)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    del pix
    return img


def is_blank_page(image: Image.Image) -> bool:
    """True when the page has next to no ink, so that reading no text from it is correct."""
    histogram = image.convert("L").histogram()
    return sum(histogram[:160]) <= 0.002 * sum(histogram)


def preprocess_image(image: Image.Image) -> Image.Image:
    """
    Applies light, accuracy-preserving image preprocessing:
    1. Grayscale conversion.
    2. Histogram contrast stretching.
    3. Conditional adaptive cleanup (sharpening + contrast) ONLY for degraded/washed-out pages.
    Never downscales or compresses, preserving maximum OCR character fidelity.
    """
    # 1. Grayscale
    gray = image.convert("L")

    # 2. Light contrast enhancement (clip 1% extremes)
    enhanced = ImageOps.autocontrast(gray, cutoff=1)

    # 3. Assess quality for conditional heavier cleanup
    stat = ImageStat.Stat(enhanced)
    stddev = stat.stddev[0] if stat.stddev else 50.0
    mean_val = stat.mean[0] if stat.mean else 128.0

    # Low contrast / washed out or extreme brightness
    if stddev < 30.0 or mean_val < 45.0 or mean_val > 225.0:
        enhanced = enhanced.filter(ImageFilter.SHARPEN)
        contrast_enhancer = ImageEnhance.Contrast(enhanced)
        enhanced = contrast_enhancer.enhance(1.4)

    return enhanced


def get_optimal_worker_count(configured_max: Optional[int] = None) -> int:
    """
    Dynamically sizes the parallel worker pool based on available system RAM
    and CPU cores (up to 16 workers on >= 16 GB RAM multi-core servers like 20-vCPU H100,
    while capping <= 8 GB RAM machines at 1..4 workers to prevent memory pressure).
    """
    cores = max(1, int(os.cpu_count() or 2))
    avail_gb: Optional[float] = None
    try:
        import psutil
        avail_gb = psutil.virtual_memory().available / (1024 ** 3)
    except Exception:
        avail_gb = None

    if configured_max is None:
        if avail_gb is not None and avail_gb >= 16.0 and cores >= 8:
            cap = min(16, max(4, cores - 2))
        elif avail_gb is not None and avail_gb >= 8.0 and cores >= 6:
            cap = min(8, max(4, cores - 1))
        else:
            cap = OCR_MAX_WORKERS
    else:
        cap = max(1, int(configured_max))

    base_workers = max(1, min(cap, max(1, cores - 1)))
    if avail_gb is not None:
        if avail_gb < 1.5:
            return 1
        if avail_gb < 3.0:
            return min(2, base_workers)
    return base_workers


# ==============================================================================
# 2. SINGLE PAGE PROCESSING WORKER TASK
# ==============================================================================

def _supports_kwarg(fn: Callable[..., Any], kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == kwarg_name:
            return True
    return False


def _recognize_with_context(
    engine: OCREngine,
    image: Image.Image,
    language: str,
    *,
    temp_dir: Optional[Path] = None,
    tenant_context: Optional[TenantJobContext] = None,
    storage_manager: Optional[StorageManager] = None,
    stats: Optional[Dict[str, float]] = None,
) -> Tuple[str, float]:
    """Calls engine OCR method, passing tenant/temp-dir kwargs when supported."""
    if hasattr(engine, "recognize_with_confidence"):
        fn = engine.recognize_with_confidence
        kwargs: Dict[str, Any] = {"language": language}
        if _supports_kwarg(fn, "temp_dir"):
            kwargs["temp_dir"] = temp_dir
        if _supports_kwarg(fn, "tenant_context"):
            kwargs["tenant_context"] = tenant_context
        if _supports_kwarg(fn, "storage_manager"):
            kwargs["storage_manager"] = storage_manager
        if stats is not None and _supports_kwarg(fn, "stats"):
            kwargs["stats"] = stats
        return fn(image, **kwargs)

    fn = engine.recognize
    kwargs = {"language": language}
    if _supports_kwarg(fn, "temp_dir"):
        kwargs["temp_dir"] = temp_dir
    if _supports_kwarg(fn, "tenant_context"):
        kwargs["tenant_context"] = tenant_context
    if _supports_kwarg(fn, "storage_manager"):
        kwargs["storage_manager"] = storage_manager
    return fn(image, **kwargs), 85.0


def process_single_page(
    pdf_path: str,
    page_num: int,       # 1-indexed
    target_lang: str,
    dpi: int = OCR_DEFAULT_DPI,
    min_chars: int = OCR_MIN_TEXT_CHARS,
    engine: Optional[OCREngine] = None,
    *,
    tenant_context: Optional[TenantJobContext] = None,
    storage_manager: Optional[StorageManager] = None,
) -> Dict[str, Any]:
    """
    Self-contained worker function to process one PDF page.
    Opens its own read-only PyMuPDF handle, checks for digital text,
    and falls back to streaming OCR if scanned.

    In server mode, strictly requires a verified TenantJobContext with job_id,
    routes OCR temporary PNGs to the tenant/job `temporary/` directory, and
    never swallows TenantIsolationError.
    """
    ctx = resolve_tenant_context(
        tenant_context,
        require_in_server_mode=True,
        require_job=True,
    )
    if engine is None:
        engine = get_engine("tesseract")

    def _run_page() -> Dict[str, Any]:
        temp_dir: Optional[Path] = None
        if ctx is not None:
            sm = storage_manager or get_storage_manager()
            temp_dir = sm.get_temporary_dir(ctx, create=True)

        doc = None
        try:
            doc = fitz.open(pdf_path)
            page = doc[page_num - 1]

            # 1. Check for real selectable text
            has_text, text = page_has_selectable_text(page, min_chars=min_chars)
            if has_text:
                text = page_text_in_paragraphs(page, text)
                doc.close()
                return {
                    "page_number": page_num,
                    "text": text,
                    "source": "direct",
                    "ocr_confidence": 100.0,
                    "word_count": len(text.split()),
                    "char_count": len(text),
                    "error": None,
                }

            # 2. Scanned / image-only page requires OCR
            if not engine.is_available():
                doc.close()
                inst = engine.get_installation_instructions()
                placeholder = (
                    f"[Page {page_num}: Scanned Image — OCR Engine Not Available]\n\n"
                    f"{inst}"
                )
                return {
                    "page_number": page_num,
                    "text": placeholder,
                    "source": "ocr_unavailable",
                    "word_count": 0,
                    "char_count": 0,
                    "error": "OCR engine not available",
                }

            # 3. Render at specified DPI
            raw_img = render_page_to_image(page, dpi=dpi)
            doc.close()
            doc = None

            actual_target_lang = target_lang
            if target_lang in ("auto", "detect"):
                try:
                    from translation.language_detector import detect_script_from_scanned_page, SCRIPT_TO_DEFAULT_LANG
                    det_script = detect_script_from_scanned_page(raw_img)
                    actual_target_lang = SCRIPT_TO_DEFAULT_LANG.get(det_script, "eng")
                except Exception:
                    actual_target_lang = "eng"

            tess_lang = map_app_lang_to_tesseract(actual_target_lang)
            if not engine.is_language_installed(tess_lang):
                inst = engine.get_installation_instructions(missing_lang=tess_lang)
                placeholder = (
                    f"[Page {page_num}: Scanned Image — Language Pack '{tess_lang}' Not Installed]\n\n"
                    f"{inst}"
                )
                del raw_img
                return {
                    "page_number": page_num,
                    "text": placeholder,
                    "source": "ocr_lang_missing",
                    "word_count": 0,
                    "char_count": 0,
                    "error": f"Language pack '{tess_lang}' not installed",
                }

            prep_img = preprocess_image(raw_img)
            del raw_img

            ocr_conf = 85.0
            ocr_stats: Dict[str, float] = {}
            try:
                ocr_text, ocr_conf = _recognize_with_context(
                    engine,
                    prep_img,
                    tess_lang,
                    temp_dir=temp_dir,
                    tenant_context=ctx,
                    storage_manager=storage_manager,
                    stats=ocr_stats,
                )
            except TenantIsolationError:
                raise
            except Exception as ocr_err:
                ocr_text = f"[OCR Error on page {page_num}: {str(ocr_err)}]"
                ocr_conf = 0.0

            blank_page = not ocr_text.strip() and is_blank_page(prep_img)
            del prep_img
            gc.collect()

            return {
                "page_number": page_num,
                "text": ocr_text,
                "source": "ocr",
                "ocr_confidence": ocr_conf,
                "blank_page": blank_page,
                "unread_share": ocr_stats.get("unread_share", 0.0),
                "word_count": len(ocr_text.split()),
                "char_count": len(ocr_text),
                "error": None,
            }

        except TenantIsolationError:
            if doc:
                try:
                    doc.close()
                except Exception:
                    pass
            raise
        except Exception as e:
            if doc:
                try:
                    doc.close()
                except Exception:
                    pass
            return {
                "page_number": page_num,
                "text": f"[Error reading page {page_num}: {str(e)}]",
                "source": "error",
                "word_count": 0,
                "char_count": 0,
                "error": str(e),
            }

    if ctx is not None and get_current_tenant_context() != ctx:
        with tenant_job_scope(ctx):
            return _run_page()
    return _run_page()


# ==============================================================================
# 3. RECOVERY CHECKPOINT MANAGEMENT
# ==============================================================================

def get_recovery_file_path(
    pdf_path: str,
    *,
    context: Optional[Any] = None,
    storage_manager: Optional[Any] = None,
) -> Path:
    """
    Returns the dedicated recovery JSON checkpoint path for a document.
    In server mode or with explicit TenantJobContext, isolates strictly inside
    `storage/tenants/<tenant_id>/jobs/<job_id>/checkpoints/`.
    """
    from services.tenant_context import resolve_tenant_context
    from services.storage_manager import get_storage_manager, sanitize_stem

    ctx = resolve_tenant_context(context, require_in_server_mode=True, require_job=True)
    stem = Path(pdf_path).stem
    safe_stem = "".join(c for c in stem if c.isalnum() or c in ("-", "_")) or "document"
    if ctx is not None:
        sm = storage_manager or get_storage_manager()
        clean = sanitize_stem(safe_stem)
        return sm.allocate_checkpoint_path(f"recovery_ocr_{clean}_{ctx.job_id}.json", context=ctx, create=True)
    return RECOVERY_DIR / f".recovery_{safe_stem}.json"


def save_recovery_checkpoint(recovery_path: Path, state: Dict[str, Any]):
    """Saves partial results atomically under a per-path lock to prevent loss on crash."""
    try:
        with path_lock(recovery_path):
            atomic_write_json(recovery_path, state, indent=2, default=str)
    except Exception:
        if is_server_mode():
            raise


def remove_recovery_checkpoint(recovery_path: Path):
    """Deletes recovery file upon successful completion."""
    try:
        if recovery_path.is_file():
            recovery_path.unlink()
    except Exception:
        pass


# ==============================================================================
# 4. SYNCHRONOUS PIPELINE RUNNER (FOR BENCHMARKS & TESTS)
# ==============================================================================

def run_ocr_pipeline_sync(
    pdf_path: str,
    target_lang: str = "eng",
    dpi: int = OCR_DEFAULT_DPI,
    max_workers: Optional[int] = None,
    engine: Optional[OCREngine] = None,
    progress_callback: Optional[Callable[[Dict[str, Any], int, int, float], None]] = None,
    *,
    tenant_context: Optional[TenantJobContext] = None,
    storage_manager: Optional[StorageManager] = None,
) -> Dict[str, Any]:
    """
    Executes the OCR pipeline synchronously.
    Used by CLI benchmark tools, server workers, and automated integration test suites.
    Propagates TenantJobContext explicitly into all ThreadPoolExecutor tasks.
    """
    ctx = resolve_tenant_context(
        tenant_context,
        require_in_server_mode=True,
        require_job=True,
    )
    if engine is None:
        engine = get_engine("tesseract")

    def _execute() -> Dict[str, Any]:
        doc = fitz.open(pdf_path)
        total_pages = len(doc)
        doc.close()

        if total_pages == 0:
            return {
                "success": False,
                "page_count": 0,
                "pages": [],
                "full_text": "",
                "is_empty": True,
                "direct_pages": 0,
                "ocr_pages": 0,
                "error": "Document contains 0 pages.",
            }

        workers = max_workers if max_workers is not None else get_optimal_worker_count()
        recovery_path = get_recovery_file_path(
            pdf_path,
            context=ctx,
            storage_manager=storage_manager,
        )

        results_ordered: List[Optional[Dict[str, Any]]] = [None] * total_pages
        completed_count = 0
        direct_count = 0
        ocr_count = 0
        start_time = time.time()

        worker_fn = bind_context_to_callable(
            process_single_page,
            context=ctx,
            require_job=bool(ctx is not None),
        )

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    worker_fn,
                    pdf_path,
                    p_idx + 1,
                    target_lang,
                    dpi,
                    OCR_MIN_TEXT_CHARS,
                    engine,
                    tenant_context=ctx,
                    storage_manager=storage_manager,
                ): p_idx
                for p_idx in range(total_pages)
            }

            try:
                for future in as_completed(futures):
                    p_idx = futures[future]
                    page_data = future.result()
                    results_ordered[p_idx] = page_data
                    completed_count += 1

                    if page_data.get("source") == "direct":
                        direct_count += 1
                    else:
                        ocr_count += 1

                    elapsed = time.time() - start_time
                    avg_per_page = elapsed / completed_count
                    eta_seconds = (total_pages - completed_count) * avg_per_page

                    if progress_callback:
                        progress_callback(page_data, completed_count, total_pages, eta_seconds)

                    # Checkpoint every N pages
                    if completed_count % OCR_RECOVERY_INTERVAL == 0:
                        valid_pages = [p for p in results_ordered if p is not None]
                        save_recovery_checkpoint(recovery_path, {
                            "pdf_path": Path(pdf_path).name if is_server_mode() else pdf_path,
                            "total_pages": total_pages,
                            "completed_count": completed_count,
                            "pages": valid_pages,
                        })
            except Exception:
                for fut in futures:
                    fut.cancel()
                remove_recovery_checkpoint(recovery_path)
                raise

        # Cleanup recovery checkpoint on full success
        remove_recovery_checkpoint(recovery_path)

        valid_pages = [p for p in results_ordered if p is not None]
        full_text = "\n\n--- Page Break ---\n\n".join(p.get("text", "") for p in valid_pages)

        return {
            "success": True,
            "page_count": total_pages,
            "pages": valid_pages,
            "full_text": full_text,
            "is_empty": not bool(full_text.strip()),
            "direct_pages": direct_count,
            "ocr_pages": ocr_count,
            "elapsed_seconds": time.time() - start_time,
            "error": None,
        }

    if ctx is not None:
        with tenant_job_scope(ctx):
            return _execute()
    return _execute()


# ==============================================================================
# 5. ASYNCHRONOUS QTHREAD WORKER (FOR DESKTOP UI & SERVER-SAFE EXECUTION)
# ==============================================================================

class OCRJobError(Exception):
    """Structured error raised by `run_ocr_job` with optional user instructions."""

    def __init__(self, message: str, instructions: str = ""):
        super().__init__(message)
        self.message = message
        self.instructions = instructions


def run_ocr_job(
    pdf_path: str,
    *,
    target_lang: str = "eng",
    dpi: int = OCR_DEFAULT_DPI,
    max_workers: Optional[int] = None,
    engine: Optional[OCREngine] = None,
    tenant_context: Optional[TenantJobContext] = None,
    storage_manager: Optional[StorageManager] = None,
    progress_cb: Optional[Callable[[Dict[str, Any], int, int, float], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    pause_wait: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """
    Headless, PySide6-free document OCR runner reusable by desktop QThread wrappers,
    FastAPI backends, and Celery background workers.

    - Preserves page ordering, streaming bounded-memory ThreadPoolExecutor window,
      periodic recovery checkpointing, and guaranteed recovery checkpoint cleanup.
    - Enforces `resolve_tenant_context(..., require_in_server_mode=True, require_job=True)`
      and propagates `TenantJobContext` to every thread pool task via `bind_context_to_callable`.
    - Calls `progress_cb(page_dict, completed_count, total_pages, eta_seconds)` after each page.
    - Checks `cancel_check()` cooperatively; returns partial results with `was_cancelled=True`.
    """
    worker_count = max_workers or get_optimal_worker_count()
    ocr_engine = engine or get_engine("tesseract")
    effective_ctx = tenant_context if tenant_context is not None else get_current_tenant_context()

    ctx = resolve_tenant_context(
        effective_ctx,
        require_in_server_mode=True,
        require_job=True,
    )

    def _is_cancelled() -> bool:
        return bool(cancel_check and cancel_check())

    def _execute() -> Dict[str, Any]:
        try:
            doc = fitz.open(pdf_path)
            total_pages = len(doc)
            doc.close()
        except Exception as e:
            raise OCRJobError(f"Failed to open PDF document:\n{str(e)}", "") from e

        if total_pages == 0:
            return {
                "success": False,
                "page_count": 0,
                "pages": [],
                "full_text": "",
                "is_empty": True,
                "direct_pages": 0,
                "ocr_pages": 0,
                "was_cancelled": False,
                "error": "The document contains 0 pages.",
            }

        recovery_path = get_recovery_file_path(
            pdf_path,
            context=ctx,
            storage_manager=storage_manager,
        )
        worker_fn = bind_context_to_callable(
            process_single_page,
            context=ctx,
            require_job=bool(ctx is not None),
        )

        results_ordered: List[Optional[Dict[str, Any]]] = [None] * total_pages
        completed_count = 0
        direct_count = 0
        ocr_count = 0
        start_time = time.time()

        try:
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                # Submit tasks in a streaming window to keep memory strictly bounded
                # Max tasks in flight = worker_count * 2
                future_to_page: Dict[Any, int] = {}
                page_cursor = 0
                window_size = worker_count * 2

                # Seed the window
                while page_cursor < total_pages and len(future_to_page) < window_size:
                    fut = executor.submit(
                        worker_fn,
                        pdf_path,
                        page_cursor + 1,
                        target_lang,
                        dpi,
                        OCR_MIN_TEXT_CHARS,
                        ocr_engine,
                        tenant_context=ctx,
                        storage_manager=storage_manager,
                    )
                    future_to_page[fut] = page_cursor
                    page_cursor += 1

                while future_to_page:
                    if pause_wait is not None and not pause_wait():
                        for fut in list(future_to_page.keys()):
                            fut.cancel()
                        break
                    if _is_cancelled():
                        # Drain completed tasks and stop submitting new ones
                        for fut in list(future_to_page.keys()):
                            if fut.done():
                                p_idx = future_to_page.pop(fut)
                                try:
                                    res = fut.result()
                                    results_ordered[p_idx] = res
                                except TenantIsolationError:
                                    raise
                                except Exception:
                                    pass
                            else:
                                fut.cancel()
                        break

                    # Wait for the next completed future
                    for fut in as_completed(list(future_to_page.keys())):
                        p_idx = future_to_page.pop(fut)
                        try:
                            page_data = fut.result()
                        except TenantIsolationError:
                            for pending_fut in list(future_to_page.keys()):
                                pending_fut.cancel()
                            raise

                        results_ordered[p_idx] = page_data
                        completed_count += 1

                        if page_data.get("source") == "direct":
                            direct_count += 1
                        else:
                            ocr_count += 1

                        elapsed = time.time() - start_time
                        avg_per_page = elapsed / completed_count
                        eta_seconds = (total_pages - completed_count) * avg_per_page

                        if progress_cb is not None:
                            progress_cb(page_data, completed_count, total_pages, eta_seconds)

                        # Periodic recovery checkpoint
                        if completed_count % OCR_RECOVERY_INTERVAL == 0:
                            valid_pages = [p for p in results_ordered if p is not None]
                            try:
                                save_recovery_checkpoint(recovery_path, {
                                    "pdf_path": Path(pdf_path).name if is_server_mode() else pdf_path,
                                    "total_pages": total_pages,
                                    "completed_count": completed_count,
                                    "pages": valid_pages,
                                })
                            except Exception as ckpt_err:
                                for pending_fut in list(future_to_page.keys()):
                                    pending_fut.cancel()
                                raise OCRJobError(str(ckpt_err), "") from ckpt_err

                        # Refill the sliding window if not cancelled
                        if not _is_cancelled() and page_cursor < total_pages:
                            new_fut = executor.submit(
                                worker_fn,
                                pdf_path,
                                page_cursor + 1,
                                target_lang,
                                dpi,
                                OCR_MIN_TEXT_CHARS,
                                ocr_engine,
                                tenant_context=ctx,
                                storage_manager=storage_manager,
                            )
                            future_to_page[new_fut] = page_cursor
                            page_cursor += 1

                        # Break inner loop to re-evaluate cancellation and active tasks
                        break
        finally:
            # Always clean up active document's recovery checkpoint on finish, cancel, or error
            remove_recovery_checkpoint(recovery_path)

        valid_pages = [p for p in results_ordered if p is not None]
        full_text = "\n\n--- Page Break ---\n\n".join(p.get("text", "") for p in valid_pages)
        cancelled_now = _is_cancelled()

        return {
            "success": True,
            "page_count": total_pages,
            "completed_count": len(valid_pages),
            "pages": valid_pages,
            "full_text": full_text,
            "is_empty": not bool(full_text.strip()),
            "direct_pages": direct_count,
            "ocr_pages": ocr_count,
            "elapsed_seconds": time.time() - start_time,
            "was_cancelled": cancelled_now,
            "error": None,
        }

    if ctx is not None:
        with tenant_job_scope(ctx):
            return _execute()
    return _execute()


if _HAS_PYSIDE6:
    class OCRWorkerThread(QThread):
        """
        Desktop PySide6 QThread compatibility wrapper delegating to `run_ocr_job`.
        Preserves all Qt signals, cancellation behavior, and TenantJobContext propagation.
        """

        page_completed = Signal(dict, int, int, float)  # (page_dict, completed_count, total_pages, eta_sec)
        pipeline_finished = Signal(dict)                # full_result
        pipeline_cancelled = Signal(dict)               # partial_result
        pipeline_error = Signal(str, str)               # (error_message, instructions)

        def __init__(
            self,
            pdf_path: str,
            target_lang: str = "eng",
            dpi: int = OCR_DEFAULT_DPI,
            max_workers: Optional[int] = None,
            engine: Optional[OCREngine] = None,
            tenant_context: Optional[TenantJobContext] = None,
            storage_manager: Optional[StorageManager] = None,
            parent=None,
        ):
            super().__init__(parent)
            self.pdf_path = pdf_path
            self.target_lang = target_lang
            self.dpi = dpi
            self.max_workers = max_workers or get_optimal_worker_count()
            self.engine = engine or get_engine("tesseract")
            self.tenant_context: Optional[TenantJobContext] = (
                tenant_context if tenant_context is not None else get_current_tenant_context()
            )
            self.storage_manager: Optional[StorageManager] = storage_manager
            self._is_cancelled = threading.Event()

        def cancel(self):
            """Signals the worker to cancel processing and finalize partial results."""
            self._is_cancelled.set()

        def is_cancelled(self) -> bool:
            return self._is_cancelled.is_set()

        def run(self):
            """Thread entry point: delegates to headless `run_ocr_job`."""
            try:
                result_payload = run_ocr_job(
                    pdf_path=self.pdf_path,
                    target_lang=self.target_lang,
                    dpi=self.dpi,
                    max_workers=self.max_workers,
                    engine=self.engine,
                    tenant_context=self.tenant_context,
                    storage_manager=self.storage_manager,
                    progress_cb=self.page_completed.emit,
                    cancel_check=self._is_cancelled.is_set,
                )
            except OCRJobError as job_err:
                self.pipeline_error.emit(job_err.message, job_err.instructions)
                return
            except TenantIsolationError as sec_err:
                self.pipeline_error.emit(str(sec_err), "")
                return
            except Exception as err:
                self.pipeline_error.emit(str(err), "")
                return

            if result_payload.get("was_cancelled"):
                self.pipeline_cancelled.emit(result_payload)
            else:
                self.pipeline_finished.emit(result_payload)
else:
    class OCRWorkerThread:  # type: ignore[no-redef]
        """Headless stub raised only if desktop QThread wrapper is instantiated without PySide6."""

        def __init__(self, *args, **kwargs):
            raise RuntimeError(
                "PySide6 is required to instantiate OCRWorkerThread. "
                "Use `run_ocr_job(...)` in headless server/worker environments."
            )
