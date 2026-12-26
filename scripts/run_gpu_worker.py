#!/usr/bin/env python3
"""
scripts/run_gpu_worker.py
-------------------------
Commit C: Headless Ephemeral H100 GPU Book Translation Worker (`LOCALAI_NODE_ROLE=ephemeral_gpu_worker`).

Hard Architectural & Isolation Invariants:
  1. Zero UI / Web / Legal Coupling:
     - NEVER imports `streamlit`, `PySide6`, `ui`, `nyayaflow`, or `web_app`.
  2. Complete Ephemeral Scratch Isolation (`/tmp/klingua_job_<job_id>/`):
     - NEVER reads or writes the snapshot's stale `/root/local-ai-document-system/storage/`.
     - Starts with a brand-new empty SQLite WAL `worker_tm.db` seeded ONLY with
       `is_human_locked = 1` entries passed in `in/human_locked_tm_seed.json`.
  3. Live Heartbeat, Checkpoints & Cryptographic Handoff Manifest:
     - Atomically updates `progress.json` (`os.replace`) with stage, page count, fraction,
       and live `nvidia-smi` GPU% / VRAM MiB on every progress event.
     - Persists incremental `checkpoints/pages_<lang>.json` for 90s emergency SCP rescue.
     - Writes deliverables, full `<doc_stem>_<lang>_editable.json`, `new_tm_pairs.json`,
       `gpu_stage_telemetry.json`, and SHA-256 `handoff_manifest.json` into `out/`.
"""

from __future__ import annotations

import argparse
import contextvars
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

WORKER_ROOT = Path(__file__).resolve().parents[1]
if str(WORKER_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKER_ROOT))

# Configure conservative verified GPU/CPU worker defaults before importing ML/PDF modules
os.environ.setdefault("LOCALAI_NODE_ROLE", "ephemeral_gpu_worker")
os.environ.setdefault("APP_EXECUTION_MODE", "server")
os.environ.setdefault("LOCALAI_DEVICE", "cuda")
os.environ.setdefault("LOCALAI_PDF_WORKERS", "10")
os.environ.setdefault("LOCALAI_CT2_MAX_BATCH_TOKENS", "8192")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import pymupdf
from PIL import Image

from config.languages import SUPPORTED_LANGUAGES
from config.settings import SUPPORTED_DOCUMENT_TYPES, SUPPORTED_IMAGE_TYPES
from exporters.format_writers import SUPPORTED_OUTPUT_FORMATS, render_structured_document
from exporters.seamless_copy_exporter import align_pages_to_source_geometry
from exporters.universal_exact_exporter import build_universal_exact_copy
from extractors.universal_parser import parse_document_to_pages, synthesize_reference_pdf_from_pages
from ocr.ocr_pipeline import run_ocr_job
from services.book_enhance_worker import run_book_enhancement_job
from services.book_quality_state import mark_ocr_problems
from services.gpu_stage_profiler import GpuStageProfiler, record_profiler_counter
from services.human_authenticity_gate import _split_audit_sentences, audit_page_sentence_parity
from services.humanizer_engine import polish_editorial_blocks_batch
from services.language_grammar_checker import inspect_and_fix_page_grammar
from services.pipeline_controller import (
    JobCancelledByUser,
    JobExecutionController,
    compute_safe_worker_count,
    run_parallel_page_stage,
)
from services.proofreading_suggester import generate_offline_suggestions
from services.publishing_pipeline import (
    clean_ocr_and_deduplicate_pages,
    extract_book_bible_entities,
    format_book_bible_prompt_block,
    run_literary_copy_editor_pass,
)
from services.storage_manager import StorageManager, atomic_write_bytes, resolve_within, sanitize_stem
from services.tenant_context import TenantJobContext, create_verified_context_issuer, tenant_job_scope
from services.translation_models import build_translator_for_selection

_WORKER_CTX_ISSUER = create_verified_context_issuer("ephemeral_gpu_worker")
from translation.batch_optimizer import (
    SPEED_MODE_CONFIGS,
    TranslationMemoryCache,
    compute_tm_key,
    normalize_segment_text,
)
from translation.book_glossary import unify_terms
from translation.consistency_memory import ConsistencyMemory, build_two_track_book_glossary_lock
from translation.quality_checker import looks_truncated
from translation.script_guard import is_target_script_clean
from translation.page_joins import page_text_from_units, source_without_headers
from translation.translation_pipeline import run_translation_job
from translation.translator_factory import get_translator


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sample_nvidia_smi() -> Dict[str, Any]:
    """Best-effort fast (<80ms) `nvidia-smi` GPU% and VRAM sample."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,utilization.memory,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            shell=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 5:
                return {
                    "gpu_available": True,
                    "gpu_name": parts[0],
                    "gpu_util_pct": float(parts[1]),
                    "mem_util_pct": float(parts[2]),
                    "gpu_mem_used_mb": float(parts[3]),
                    "gpu_mem_total_mb": float(parts[4]),
                }
    except (OSError, ValueError, subprocess.SubprocessError):
        return {
            "gpu_available": False,
            "gpu_name": "",
            "gpu_util_pct": 0.0,
            "mem_util_pct": 0.0,
            "gpu_mem_used_mb": 0.0,
            "gpu_mem_total_mb": 0.0,
        }
    return {
        "gpu_available": False,
        "gpu_name": "",
        "gpu_util_pct": 0.0,
        "mem_util_pct": 0.0,
        "gpu_mem_used_mb": 0.0,
        "gpu_mem_total_mb": 0.0,
    }


def _probe_ollama_ps() -> str:
    try:
        proc = subprocess.run(
            ["ollama", "ps"],
            capture_output=True,
            text=True,
            timeout=4.0,
            shell=False,
        )
        return (proc.stdout or "").strip()
    except Exception:
        return ""


def _atomic_write_json(target: Path, payload: Dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    atomic_write_bytes(target, raw)


def _prepare_worker_input_pdf(
    file_bytes: bytes,
    original_filename: str,
    *,
    ctx: TenantJobContext,
    storage_manager: StorageManager,
    max_upload_mb: int = 350,
) -> Path:
    if not file_bytes:
        raise ValueError("Worker input file is empty.")
    if len(file_bytes) > max_upload_mb * 1024 * 1024:
        raise ValueError(f"Worker input exceeds {max_upload_mb} MB cap.")
    ext = Path(original_filename or "document.pdf").suffix.lower()
    if ext not in SUPPORTED_DOCUMENT_TYPES and ext not in SUPPORTED_IMAGE_TYPES:
        raise ValueError(f"Unsupported worker input extension: {ext!r}")
    stem = sanitize_stem(Path(original_filename or "document").stem)
    if ext == ".pdf":
        if not file_bytes[:8].startswith(b"%PDF-"):
            raise ValueError("Invalid PDF header.")
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
        try:
            if doc.is_encrypted:
                raise ValueError("Encrypted PDFs are not supported.")
            if len(doc) == 0:
                raise ValueError("PDF contains 0 pages.")
        finally:
            doc.close()
        dst = storage_manager.allocate_upload_path(f"{stem}.pdf", context=ctx)
        atomic_write_bytes(dst, file_bytes)
        return dst

    # Raster image -> single-page PDF
    img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PDF", resolution=300.0)
    dst = storage_manager.allocate_upload_path(f"{stem}.pdf", context=ctx)
    atomic_write_bytes(dst, buf.getvalue())
    return dst


def _resolve_effective_worker_model_id(
    selected_model_id: str,
    *,
    source_lang: str,
    target_langs: Sequence[str],
    models_root: Path,
) -> str:
    """
    Auto-prefers `indictrans2_1b_ct2` (FP16 Tensor Cores on CUDA) when the user picked
    `indictrans2_1b`/`indictrans2` and matching CT2 weights exist on disk.
    Never overrides explicit non-IndicTrans2 model choices (e.g. `sarvam_translate`).
    """
    clean_sel = str(selected_model_id or "indictrans2_1b").strip().lower()
    if clean_sel not in ("indictrans2_1b", "indictrans2"):
        return clean_sel
    if os.environ.get("LOCALAI_DISABLE_CT2_AUTO_PREFER", "0").strip() == "1":
        return clean_sel
    src_l = (source_lang or "eng").strip().lower()
    tgt_list = [(t or "").strip().lower() for t in (target_langs or ())]
    if src_l == "eng" and all(t != "eng" for t in tgt_list):
        req_dir = "en-indic"
    elif src_l != "eng" and tgt_list and all(t == "eng" for t in tgt_list):
        req_dir = "indic-en"
    else:
        req_dir = "indic-indic"
    ct2_bin = Path(models_root) / "indictrans2-ct2" / req_dir / "model.bin"
    if ct2_bin.is_file():
        return "indictrans2_1b_ct2"
    return clean_sel


def _repair_missing_lines_on_page(
    page_dict: Dict[str, Any],
    *,
    translator: Any,
    source_lang: str,
    target_lang: str,
) -> int:
    """
    Stage-2 Zero-Missing-Line Verifier & 1-by-1 Auto-Retry:
      1. Retries any translatable unit whose translation is empty or truncated.
      2. Runs Gale-Church DP `audit_page_sentence_parity` and retries any `1:0`
         dropped source sentence individually (1 sentence = 1 call), splicing it
         back into place. Marks `missing_line_warning=True` only if a drop persists.
    Returns count of repaired units/sentences.
    """
    repaired = 0
    orig_txt = str(page_dict.get("original_text") or page_dict.get("cleaned_text") or page_dict.get("text") or "").strip()
    trans_txt = str(page_dict.get("translated_text") or "").strip()
    if not orig_txt:
        return 0

    raw_units = page_dict.get("units")
    if isinstance(raw_units, list) and raw_units:
        raw_units = [u for u in raw_units if isinstance(u, dict)]
        orig_txt = source_without_headers(orig_txt, raw_units)
        unit_changed = False
        for u in raw_units:
            u_s = str(u.get("english_text") or u.get("text") or "").strip()
            u_t = str(u.get("translated_text") or "").strip()
            if u_s and len(u_s.split()) >= 2 and u.get("is_translatable", True):
                if not u_t or looks_truncated(u_t, u_s):
                    try:
                        out_u = translator.translate(u_s, source_lang, target_lang)
                        cand_u = str(getattr(out_u, "translated_text", out_u) or "").strip()
                        if cand_u and not looks_truncated(cand_u, u_s):
                            u["translated_text"] = cand_u
                            unit_changed = True
                            repaired += 1
                    except Exception as _u_exc:
                        from services.runtime_incident_store import record_runtime_incident as _rec_inc
                        _rec_inc("scripts.run_gpu_worker", "stage2_unit_retry", _u_exc, severity="warning")
        if unit_changed:
            trans_txt = page_text_from_units(raw_units)
            page_dict["translated_text"] = trans_txt

    parity = audit_page_sentence_parity(orig_txt, trans_txt, target_lang=target_lang)
    dropped = list(parity.get("dropped_source_indices") or [])
    if dropped:
        src_sents = _split_audit_sentences(orig_txt)
        tgt_sents = _split_audit_sentences(trans_txt)
        rescued_items: List[Tuple[int, str]] = []
        for d_idx in dropped:
            if 1 <= d_idx <= len(src_sents):
                s_one = src_sents[d_idx - 1].strip()
                if not s_one:
                    continue
                try:
                    out_s = translator.translate(s_one, source_lang, target_lang)
                    cand_s = str(getattr(out_s, "translated_text", out_s) or "").strip()
                    if cand_s and cand_s not in trans_txt:
                        rescued_items.append((d_idx, cand_s))
                except Exception as _s_exc:
                    from services.runtime_incident_store import record_runtime_incident as _rec_inc
                    _rec_inc("scripts.run_gpu_worker", "stage2_sentence_parity_retry", _s_exc, severity="warning")
        if rescued_items:
            merged_sents = list(tgt_sents)
            offset = 0
            for d_idx, cand_s in sorted(rescued_items, key=lambda kv: kv[0]):
                ins_pos = min(len(merged_sents), max(0, (d_idx - 1) + offset))
                merged_sents.insert(ins_pos, cand_s)
                offset += 1
                repaired += 1
            trans_txt = " ".join(merged_sents).strip()
            page_dict["translated_text"] = trans_txt
            parity = audit_page_sentence_parity(orig_txt, trans_txt, target_lang=target_lang)

    remaining_drops = list(parity.get("dropped_source_indices") or [])
    if remaining_drops:
        page_dict["missing_line_warning"] = True
        page_dict["dropped_source_indices"] = remaining_drops
    else:
        page_dict.pop("missing_line_warning", None)
        page_dict.pop("dropped_source_indices", None)
    return repaired


def execute_headless_gpu_job(job_dir: Path) -> Dict[str, Any]:
    """Executes a full 5-stage multi-language book translation burst inside `job_dir`."""
    job_dir = Path(job_dir).resolve()
    in_dir = job_dir / "in"
    out_dir = job_dir / "out"
    chk_dir = job_dir / "checkpoints"
    ephem_storage_root = job_dir / "storage"
    progress_path = job_dir / "progress.json"
    cancel_flag = job_dir / "CANCEL"

    out_dir.mkdir(parents=True, exist_ok=True)
    chk_dir.mkdir(parents=True, exist_ok=True)
    ephem_storage_root.mkdir(parents=True, exist_ok=True)

    spec_path = in_dir / "job_spec.json"
    if not spec_path.is_file():
        raise FileNotFoundError(f"Missing job_spec.json at {spec_path}")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))

    job_id = str(spec["job_id"])
    tenant_id = str(spec["tenant_id"])
    user_id = str(spec.get("user_id") or "system")
    original_filename = str(spec.get("original_filename") or "document.pdf")
    input_rel = str(spec.get("input_filename") or "source_input.pdf")
    input_path = resolve_within(in_dir, Path(input_rel).name)
    file_bytes = input_path.read_bytes()

    source_lang = str(spec.get("source_lang") or "eng")
    target_langs = [str(t) for t in (spec.get("target_langs") or ["hin"]) if str(t) in SUPPORTED_LANGUAGES]
    if not target_langs:
        raise ValueError("No valid target_langs in job_spec.json")

    domain_profile = str(spec.get("domain_profile") or "general")
    book_context = str(spec.get("book_context") or sanitize_stem(Path(original_filename).stem))
    clean_book_ctx = sanitize_stem(book_context, default="my_book")
    doc_stem = sanitize_stem(Path(original_filename).stem, default="document")
    speed_mode = str(spec.get("speed_mode") or "balanced")
    quality_mode = str(spec.get("quality_mode") or "balanced_1b")
    tone_profile = str(spec.get("tone_profile") or "natural_book")
    literary_polish_mode = str(spec.get("literary_polish_mode") or "auto")
    preferred_output_format = str(spec.get("preferred_output_format") or "same_as_input")
    translate_images = bool(spec.get("translate_images", True))
    selected_model_id = str(spec.get("selected_model_id") or "indictrans2_1b")
    page_number_map = spec.get("page_number_map") if isinstance(spec.get("page_number_map"), dict) else {}

    term_variants: Dict[str, Dict[str, str]] = spec.get("term_variants") or {}

    # Optional benchmark tuning overrides from job_spec
    if spec.get("pdf_workers"):
        os.environ["LOCALAI_PDF_WORKERS"] = str(int(spec["pdf_workers"]))
    if spec.get("ct2_max_batch_tokens"):
        os.environ["LOCALAI_CT2_MAX_BATCH_TOKENS"] = str(int(spec["ct2_max_batch_tokens"]))
    if spec.get("num_beams"):
        os.environ["LOCALAI_INDICTRANS_NUM_BEAMS"] = str(int(spec["num_beams"]))

    approved_glossary_by_lang: Dict[str, Dict[str, str]] = {}
    _raw_ag = spec.get("approved_glossary_by_lang")
    if isinstance(_raw_ag, dict):
        for _lg_k, _lg_map in _raw_ag.items():
            if isinstance(_lg_map, dict):
                approved_glossary_by_lang[str(_lg_k).strip().lower()] = {
                    str(k).strip(): str(v).strip()
                    for k, v in _lg_map.items()
                    if str(k or "").strip() and str(v or "").strip()
                }

    # Fresh empty worker TM in `/tmp/klingua_job_<id>/worker_tm.db` — NEVER reads snapshot storage/!
    worker_tm_path = job_dir / "worker_tm.db"
    if worker_tm_path.exists():
        worker_tm_path.unlink()
    os.environ["LOCALAI_TM_DB_PATH"] = str(worker_tm_path)
    worker_tm = TranslationMemoryCache(db_path=worker_tm_path)

    seed_path = in_dir / "human_locked_tm_seed.json"
    seeded_locked_count = 0
    if seed_path.is_file():
        seed_entries = json.loads(seed_path.read_text(encoding="utf-8"))
        if isinstance(seed_entries, list) and seed_entries:
            seeded_locked_count = worker_tm.import_human_locked_entries(seed_entries)

    storage_manager = StorageManager(base_dir=ephem_storage_root)
    ctx = _WORKER_CTX_ISSUER.issue(tenant_id=tenant_id, user_id=user_id, job_id=job_id)
    controller = JobExecutionController()

    peak_gpu = {"util": 0.0, "mem_mb": 0.0, "last_sample_mono": 0.0, "cached": _sample_nvidia_smi()}
    prog_lock = threading.Lock()

    def _check_cancelled() -> None:
        if cancel_flag.exists():
            controller.request_cancel()
            raise JobCancelledByUser("Cancelled by Node 1 controller flag.")

    def _update_progress(
        frac: float,
        msg: str,
        *,
        stage_num: int,
        completed: int = 0,
        total: int = 0,
        status: str = "running",
        error: str = "",
    ) -> None:
        now_m = time.monotonic()
        with prog_lock:
            if now_m - peak_gpu["last_sample_mono"] >= 2.0 or status != "running":
                snap = _sample_nvidia_smi()
                peak_gpu["cached"] = snap
                peak_gpu["last_sample_mono"] = now_m
                peak_gpu["util"] = max(peak_gpu["util"], float(snap.get("gpu_util_pct") or 0.0))
                peak_gpu["mem_mb"] = max(peak_gpu["mem_mb"], float(snap.get("gpu_mem_used_mb") or 0.0))
            else:
                snap = peak_gpu["cached"]

            _atomic_write_json(
                progress_path,
                {
                    "job_id": job_id,
                    "tenant_id": tenant_id,
                    "status": status,
                    "fraction": round(max(0.0, min(1.0, float(frac))), 4),
                    "stage_num": int(stage_num),
                    "stage_total": 5,
                    "completed_pages": int(completed),
                    "total_pages": int(total),
                    "message": str(msg),
                    "heartbeat_utc": _utc_now(),
                    "heartbeat_monotonic": round(now_m, 3),
                    "gpu_util_pct": snap.get("gpu_util_pct", 0.0),
                    "gpu_mem_used_mb": snap.get("gpu_mem_used_mb", 0.0),
                    "gpu_mem_total_mb": snap.get("gpu_mem_total_mb", 0.0),
                    "peak_gpu_util_pct": peak_gpu["util"],
                    "peak_gpu_mem_mb": peak_gpu["mem_mb"],
                    "error": error,
                },
            )

    t0 = time.perf_counter()
    _update_progress(0.01, "Initializing H100 CUDA worker & clean ephemeral TM...", stage_num=1)

    cfg_speed = SPEED_MODE_CONFIGS.get(speed_mode) or SPEED_MODE_CONFIGS["balanced"]
    ocr_dpi = int(cfg_speed.get("ocr_dpi", 200))
    pdf_workers = max(2, int(os.environ.get("LOCALAI_PDF_WORKERS", "10")))
    safe_workers = compute_safe_worker_count(pdf_workers)

    effective_model_id = _resolve_effective_worker_model_id(
        selected_model_id,
        source_lang=source_lang,
        target_langs=target_langs,
        models_root=WORKER_ROOT / "models",
    )
    translator = None
    try:
        translator = build_translator_for_selection(
            effective_model_id,
            models_root=WORKER_ROOT / "models",
        )
        if hasattr(translator, "configure_decoding"):
            translator.configure_decoding(num_beams=int(os.environ.get("LOCALAI_INDICTRANS_NUM_BEAMS", "4")))
    except Exception as _tr_init_exc:
        if not effective_model_id.startswith("indictrans2"):
            # An explicitly chosen model must not be swapped for another one without the user knowing.
            raise RuntimeError(f"The selected translation model {effective_model_id!r} did not load: {_tr_init_exc}") from _tr_init_exc
        print(f"WARN: build_translator_for_selection({effective_model_id!r}) fallback: {_tr_init_exc}", file=sys.stderr)
        effective_model_id = "indictrans2"
        translator = get_translator("indictrans2")

    ollama_ps_boot = _probe_ollama_ps()
    new_machine_tm_pairs: List[Dict[str, str]] = []
    manifest_files: List[Dict[str, Any]] = []
    languages_summary: Dict[str, Any] = {}

    with tenant_job_scope(ctx), GpuStageProfiler(job_id=job_id) as stage_profiler:
        # ---- Stage 1: Parse / OCR ----
        stage_profiler.set_counter("model_load_seconds", int(round(time.perf_counter() - t0)))
        stage_profiler.switch_stage("ocr")
        _check_cancelled()
        ext = Path(original_filename).suffix.lower()
        total_langs = len(target_langs)
        first_lang_name = SUPPORTED_LANGUAGES[target_langs[0]].name

        if ext in (".pdf", ".png", ".jpg", ".jpeg"):
            input_pdf_path = _prepare_worker_input_pdf(
                file_bytes,
                original_filename,
                ctx=ctx,
                storage_manager=storage_manager,
            )

            def _ocr_cb(pg: Dict[str, Any], comp: int, tot: int, _eta: float) -> None:
                _check_cancelled()
                _update_progress(
                    0.02 + 0.14 * (comp / max(1, tot)),
                    f"H100 Worker — Stage 1/5: Parse / OCR page {comp} of {tot}",
                    stage_num=1,
                    completed=comp,
                    total=tot,
                )

            ocr_res = run_ocr_job(
                pdf_path=str(input_pdf_path),
                target_lang=source_lang,
                dpi=ocr_dpi,
                max_workers=pdf_workers,
                tenant_context=ctx,
                storage_manager=storage_manager,
                progress_cb=_ocr_cb,
                cancel_check=lambda: cancel_flag.exists(),
            )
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
            ref_pdf = storage_manager.allocate_upload_path(f"{doc_stem}.pdf", context=ctx)
            input_pdf_path = synthesize_reference_pdf_from_pages(extracted_pages, ref_pdf)

        ocr_clean_res = clean_ocr_and_deduplicate_pages(extracted_pages)
        extracted_pages = ocr_clean_res["pages"]
        from services.front_matter_guard import (
            postclean_front_matter_translation,
            preclean_front_matter_source,
        )
        for _idx_fm, _pg_fm in enumerate(extracted_pages, start=1):
            _pn_fm = int(_pg_fm.get("page_number", _idx_fm))
            _raw_fm = str(_pg_fm.get("cleaned_text") or _pg_fm.get("text") or "")
            _cln_fm = preclean_front_matter_source(_raw_fm, page_number=_pn_fm)
            if _cln_fm != _raw_fm:
                if "cleaned_text" in _pg_fm:
                    _pg_fm["cleaned_text"] = _cln_fm
                else:
                    _pg_fm["text"] = _cln_fm
        book_bible_entities = extract_book_bible_entities(extracted_pages, min_freq=2, max_terms=40)
        book_bible_block = format_book_bible_prompt_block(book_bible_entities)
        total_pages = len(extracted_pages)
        lang_span = 0.84 / max(1, total_langs)
        _manifest_lock = threading.Lock()
        _stage5_futures: List[Any] = []
        from concurrent.futures import ThreadPoolExecutor
        _cpu_overlap_pool = ThreadPoolExecutor(
            max_workers=2 if total_langs >= 2 else 1,
            thread_name_prefix="h100-cpu-overlap",
        )
        _eff_worker_polish_mode = (
            "off"
            if str(literary_polish_mode or "").strip().lower() == "publisher_transcreation"
            else literary_polish_mode
        )
        stage_profiler.set_counter(
            "cpu_render_overlap_enabled",
            1 if total_langs >= 2 else 0,
        )
        stage_profiler.set_counter(
            "host_cpu_count",
            int(os.cpu_count() or 1),
        )

        for lang_idx, tgt_lang in enumerate(target_langs, start=1):
            _check_cancelled()
            lang_name = SUPPORTED_LANGUAGES[tgt_lang].name
            lang_base = 0.16 + (lang_idx - 1) * lang_span
            lang_job_id = job_id if total_langs == 1 else f"{job_id[:48]}_{tgt_lang}"
            lang_ctx = ctx.with_job(lang_job_id)

            with tenant_job_scope(lang_ctx):
                # ---- Stage 2: Batched CUDA NMT ----
                stage_profiler.switch_stage("translate")
                pages_copy = [dict(p) for p in extracted_pages]
                cached_by_pnum: Dict[int, Dict[str, Any]] = {}
                uncached_pages: List[Dict[str, Any]] = []
                seen_key_to_first_pnum: Dict[str, int] = {}
                dup_pnum_to_key: Dict[int, str] = {}
                pnum_to_tm_key: Dict[int, str] = {}

                for p_idx_c, pg_item in enumerate(pages_copy, start=1):
                    pn_c = int(pg_item.get("page_number", p_idx_c))
                    src_raw = str(pg_item.get("cleaned_text") or pg_item.get("text") or "").strip()
                    if not src_raw:
                        cached_by_pnum[pn_c] = {**pg_item, "page_number": pn_c, "original_text": "", "translated_text": ""}
                        continue
                    t_key = compute_tm_key(
                        tenant_id=tenant_id,
                        source_lang=source_lang,
                        target_lang=tgt_lang,
                        domain=domain_profile,
                        text=normalize_segment_text(src_raw),
                    )
                    pnum_to_tm_key[pn_c] = t_key
                    hit_txt = worker_tm.get_validated(t_key, src_raw)
                    if hit_txt is not None and is_target_script_clean(hit_txt, tgt_lang, max_foreign_ratio=0.15):
                        cached_by_pnum[pn_c] = {
                            **pg_item,
                            "page_number": pn_c,
                            "original_text": src_raw,
                            "translated_text": hit_txt,
                        }
                        continue
                    if t_key in seen_key_to_first_pnum:
                        dup_pnum_to_key[pn_c] = t_key
                    else:
                        seen_key_to_first_pnum[t_key] = pn_c
                        uncached_pages.append(pg_item)

                inferred_by_pnum: Dict[int, Dict[str, Any]] = {}
                if uncached_pages:
                    def _tr_cb(pg_d: Dict[str, Any], comp: int, tot: int, _eta: float) -> None:
                        _check_cancelled()
                        done_all = min(total_pages, len(cached_by_pnum) + comp)
                        _update_progress(
                            lang_base + lang_span * (0.50 * (done_all / max(1, total_pages))),
                            f"H100 CUDA — {lang_name} Stage 2/5: Translated page {done_all} of {total_pages}",
                            stage_num=2,
                            completed=done_all,
                            total=total_pages,
                        )
                        if comp % 5 == 0 or comp == tot:
                            _atomic_write_json(
                                chk_dir / f"stage2_{tgt_lang}.json",
                                {"target_lang": tgt_lang, "completed": done_all, "total": total_pages, "updated_utc": _utc_now()},
                            )

                    _lang_approved_gloss = dict(approved_glossary_by_lang.get(str(tgt_lang).strip().lower()) or {})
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
                        progress_cb=_tr_cb,
                        cancel_check=lambda: cancel_flag.exists(),
                        extra_glossary=_lang_approved_gloss or None,
                        book_context=clean_book_ctx,
                    )
                    batch_tm_add: List[Tuple[str, str]] = []
                    for tp in trans_res.get("translated_pages", []):
                        pn_t = int(tp.get("page_number", 0))
                        inferred_by_pnum[pn_t] = tp
                        tk = pnum_to_tm_key.get(pn_t)
                        tr_val = str(tp.get("translated_text") or "").strip()
                        src_val_t = str(tp.get("original_text") or tp.get("text") or "").strip()
                        if (
                            tk
                            and tr_val
                            and is_target_script_clean(tr_val, tgt_lang, max_foreign_ratio=0.15)
                            and not looks_truncated(tr_val, src_val_t or None)
                        ):
                            batch_tm_add.append((tk, tr_val))
                            new_machine_tm_pairs.append({"tm_key": tk, "tenant_id": tenant_id, "translated_text": tr_val})
                    if batch_tm_add:
                        worker_tm.put_many(tenant_id, batch_tm_add, is_human_locked=False)
                    # Finished pages are kept for the next run; a stopped book must not go on to the repairs below.
                    _check_cancelled()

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
                        dedup_txt = worker_tm.get_validated(_dup_tk, src_raw) or str(
                            (inferred_by_pnum.get(_dup_first_pn or 0) or {}).get("translated_text") or ""
                        )
                        tp_final = {**pg_item, "page_number": pn_r, "original_text": src_raw, "translated_text": dedup_txt}
                    else:
                        tp_final = {
                            **pg_item,
                            "page_number": pn_r,
                            "original_text": str(pg_item.get("cleaned_text") or pg_item.get("text") or ""),
                            "translated_text": "",
                        }
                    if page_number_map:
                        _orig_bk_pg = page_number_map.get(pn_r, page_number_map.get(str(pn_r), pn_r))
                        tp_final = {**tp_final, "original_book_page": int(_orig_bk_pg)}
                    translated_pages.append(tp_final)

                for tp_term in translated_pages:
                    tp_term["translated_text"] = unify_terms(
                        str(tp_term.get("translated_text") or ""), term_variants.get(tgt_lang, {})
                    )

                # Stage-2 Zero-Missing-Line Verifier & 1-by-1 Auto-Retry + preserve units in-memory for Stage 5
                units_by_page: Dict[int, List[Dict[str, Any]]] = {}
                stage2_repairs_total = 0
                for tp_chk in translated_pages:
                    pn_chk = int(tp_chk.get("page_number", 0))
                    stage2_repairs_total += _repair_missing_lines_on_page(
                        tp_chk,
                        translator=translator,
                        source_lang=source_lang,
                        target_lang=tgt_lang,
                    )
                    raw_u_list = tp_chk.get("units")
                    if isinstance(raw_u_list, list) and raw_u_list:
                        units_by_page[pn_chk] = list(raw_u_list)
                if stage2_repairs_total > 0:
                    record_profiler_counter("stage2_missing_line_repairs", stage2_repairs_total)

                # ---- Stage 3: Grammar & Humanizer Polish ----
                stage_profiler.switch_stage("polish")
                _check_cancelled()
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
                    cancel_check=lambda: cancel_flag.exists(),
                )
                enhanced_by_page = enh_res.get("pages", {})

                if quality_mode == "studio_human":
                    from concurrent.futures import ThreadPoolExecutor as _TPE
                    from services.local_ai_formatter import resolve_ollama_parallel_workers

                    sh_jobs = []
                    for idx_h, p_h in enumerate(translated_pages, start=1):
                        pn_h = int(p_h.get("page_number", idx_h))
                        e_pg = enhanced_by_page.get(pn_h) or {}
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
                                "is_human_locked": False,
                            }
                            for bi, dp in enumerate(d_paras)
                        ]
                        sh_jobs.append((p_h, e_pg, blk_in))

                    if sh_jobs:
                        sh_w = max(1, min(len(sh_jobs), resolve_ollama_parallel_workers()))
                        with _TPE(max_workers=sh_w, thread_name_prefix="h100-ollama") as pool:
                            futs = [
                                pool.submit(
                                    polish_editorial_blocks_batch,
                                    jb[2],
                                    source_lang=source_lang,
                                    target_lang=tgt_lang,
                                    tone_profile=tone_profile,
                                    batch_size=8,
                                )
                                for jb in sh_jobs
                            ]
                            for (p_h, e_pg, _), fut in zip(sh_jobs, futs):
                                _check_cancelled()
                                b_res = fut.result()
                                if b_res.get("ai_polished_count", 0) > 0:
                                    merged = "\n\n".join(b["polished_text"] for b in b_res["blocks"])
                                    p_h["translated_text"] = merged
                                    if isinstance(e_pg, dict) and e_pg:
                                        e_pg["enhanced_translation"] = merged

                gram_items = []
                for idx_g, p_g in enumerate(translated_pages, start=1):
                    pn_g = int(p_g.get("page_number", idx_g))
                    enh_pg = enhanced_by_page.get(pn_g) or {}
                    raw_g = (
                        enh_pg.get("enhanced_translation")
                        if enh_pg.get("status") == "Done" and enh_pg.get("enhanced_translation")
                        else p_g.get("translated_text", "")
                    )
                    orig_g = p_g.get("original_text") or enh_pg.get("source_text") or ""
                    gram_items.append({"page_number": pn_g, "raw_text": raw_g, "original_text": orig_g})

                gram_results, _ = run_parallel_page_stage(
                    gram_items,
                    lambda it: {
                        "page_number": it["page_number"],
                        "grammar_report": inspect_and_fix_page_grammar(
                            str(it["raw_text"]),
                            target_lang=tgt_lang,
                            source_text=str(it["original_text"]),
                        ),
                    },
                    max_workers=safe_workers,
                    stage="grammar",
                    controller=controller,
                )
                grammar_by_page = {int(r["page_number"]): r["grammar_report"] for r in gram_results}
                _update_progress(
                    lang_base + lang_span * 0.74,
                    f"H100 Worker — {lang_name} Stage 3/5: Grammar verified ({total_pages} pages)",
                    stage_num=3,
                    completed=total_pages,
                    total=total_pages,
                )

                # Build Pass-0 Two-Track canonical target-script entity lock (fixes intra-page spelling drift)
                def _glossary_translate_fn(terms_in: List[str], _tr=translator, _src=source_lang, _tgt=tgt_lang) -> List[str]:
                    if hasattr(_tr, "translate_batch"):
                        outs_g = _tr.translate_batch(terms_in, source=_src, target=_tgt, max_length=128)
                        return [str(getattr(o, "translated_text", o)) for o in outs_g]
                    return [str(_tr.translate(t, _src, _tgt).translated_text) for t in terms_in]

                _lang_approved_gloss = dict(approved_glossary_by_lang.get(str(tgt_lang).strip().lower()) or {})
                _lang_glossary_lock = build_two_track_book_glossary_lock(
                    extracted_pages,
                    source_lang=source_lang,
                    target_lang=tgt_lang,
                    translate_terms_fn=_glossary_translate_fn,
                    user_overrides=(spec.get("approved_terms") or {}).get(tgt_lang) or _lang_approved_gloss or None,
                    max_entities=40,
                )
                _effective_lang_gloss = dict(_lang_glossary_lock.get("track2_entities") or {})
                _effective_lang_gloss.update(_lang_approved_gloss)
                _lang_entity_mem = ConsistencyMemory(
                    source_lang=source_lang,
                    target_lang=tgt_lang,
                    domain_profile=domain_profile,
                    entity_locks=_lang_glossary_lock.get("track2_entities") or {},
                )

                # ---- Stage 4: Formatting & Geometry Alignment ----
                aligned_pages: List[Dict[str, Any]] = []
                src_doc = pymupdf.open(str(input_pdf_path))
                try:
                    src_cnt = len(src_doc)
                    for idx_a, p_a in enumerate(translated_pages, start=1):
                        p_num = int(p_a.get("page_number", idx_a))
                        enh_p = enhanced_by_page.get(p_num) or {}
                        final_raw = (
                            enh_p.get("enhanced_translation")
                            if enh_p.get("status") == "Done" and enh_p.get("enhanced_translation")
                            else p_a.get("translated_text", "")
                        )
                        orig_text = p_a.get("original_text") or enh_p.get("source_text") or ""
                        gram_res = grammar_by_page.get(p_num) or inspect_and_fix_page_grammar(
                            final_raw, target_lang=tgt_lang, source_text=orig_text
                        )
                        final_text = _lang_entity_mem.enforce_consistency(orig_text, gram_res["corrected_text"], page_number=p_num)
                        final_text = postclean_front_matter_translation(
                            orig_text, final_text, target_lang=tgt_lang, page_number=p_num
                        )
                        if re.search(r"\b(?:contd|continued)\s*(?:\.\.\.|…)", orig_text, re.IGNORECASE) and tgt_lang == "tel":
                            final_text = re.sub(r"అయినప్పటికీ\s*(?:\.\.\.|…)", "కొనసాగింపు...", final_text)
                        w_pt, h_pt = 595.0, 842.0
                        if 1 <= p_num <= src_cnt:
                            rect = src_doc[p_num - 1].rect
                            w_pt, h_pt = round(float(rect.width), 1), round(float(rect.height), 1)
                        page_entry: Dict[str, Any] = {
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
                        }
                        if page_number_map:
                            page_entry["original_book_page"] = int(
                                page_number_map.get(p_num, page_number_map.get(str(p_num), p_num))
                            )
                        if p_a.get("needs_manual_review"):
                            page_entry["needs_manual_review"] = True
                            page_entry["manual_review_reason"] = str(p_a.get("manual_review_reason") or "")
                        if p_a.get("missing_line_warning"):
                            page_entry["missing_line_warning"] = True
                            page_entry["dropped_source_indices"] = list(p_a.get("dropped_source_indices") or [])
                        aligned_pages.append(page_entry)
                finally:
                    src_doc.close()

                mark_ocr_problems(aligned_pages, extracted_pages)

                try:
                    aligned_pages = align_pages_to_source_geometry(
                        str(input_pdf_path), aligned_pages, target_lang=tgt_lang
                    )["pages"]
                except Exception as _geo_exc:
                    print(f"WARN: align_pages_to_source_geometry fallback: {_geo_exc}", file=sys.stderr)

                pub_qual = run_literary_copy_editor_pass(
                    aligned_pages,
                    source_lang=source_lang,
                    target_lang=tgt_lang,
                    mode=_eff_worker_polish_mode,
                    domain_profile=domain_profile,
                    book_bible_block=book_bible_block,
                )
                aligned_pages = pub_qual["pages"]
                # Page text leaves running headers out, so a later rebuild of the PDF needs them separately.
                for p_h in aligned_pages:
                    headers = {
                        str(u.get("english_text") or "").strip(): str(u.get("translated_text") or "").strip()
                        for u in units_by_page.get(int(p_h["page_number"]), [])
                        if isinstance(u, dict) and u.get("block_type") == "header" and u.get("translated_text")
                    }
                    if headers:
                        p_h["running_headers"] = headers

                all_suggestions: List[Dict[str, Any]] = []
                for p_s in aligned_pages:
                    all_suggestions.extend(
                        generate_offline_suggestions(
                            int(p_s["page_number"]),
                            str(p_s["original_text"]),
                            str(p_s["translated_text"]),
                            target_lang=tgt_lang,
                        )
                    )

                # Save full checkpoint & Studio editable JSON
                draft_json_name = f"{doc_stem}_{tgt_lang}_editable.json"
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
                    "suggestions": all_suggestions,
                    "publishing_quality": {
                        "average_readability_score": pub_qual["average_readability_score"],
                        "text_readability_score": pub_qual["text_readability_score"],
                        "polished_pages": pub_qual["polished_pages"],
                        "flagged_pages": pub_qual["flagged_pages"],
                        "ocr_repairs": ocr_clean_res["ocr_repairs"],
                        "duplicate_lines_removed": ocr_clean_res["duplicate_lines_removed"],
                        "headers_removed": ocr_clean_res["headers_removed"],
                        "book_bible_terms": len(book_bible_entities),
                    },
                    "book_bible_entities": book_bible_entities,
                    "page_number_map": page_number_map,
                }
                _atomic_write_json(chk_dir / f"pages_{tgt_lang}.json", draft_payload)
                draft_out_path = out_dir / draft_json_name
                _atomic_write_json(draft_out_path, draft_payload)
                draft_bytes = draft_out_path.read_bytes()
                manifest_files.append({
                    "kind": "editable_json",
                    "target_lang": tgt_lang,
                    "filename": draft_json_name,
                    "size_bytes": len(draft_bytes),
                    "sha256": hashlib.sha256(draft_bytes).hexdigest(),
                })

                # Seed Stage 2/4 unit AND paragraph pairs into worker_tm so Exact Same-Format Copy gets ~95-99% hits
                seed_pairs: Dict[str, str] = {}
                for _pn_u, _ulist in units_by_page.items():
                    for _u_it in _ulist:
                        if not isinstance(_u_it, dict):
                            continue
                        _u_s = str(_u_it.get("english_text") or _u_it.get("text") or "").strip()
                        _u_t = str(_u_it.get("translated_text") or _u_it.get("hindi_text") or "").strip()
                        if (
                            _u_s
                            and _u_t
                            and is_target_script_clean(_u_t, tgt_lang, max_foreign_ratio=0.15)
                            and not looks_truncated(_u_t, _u_s)
                        ):
                            _k_u = compute_tm_key(
                                tenant_id=tenant_id,
                                source_lang=source_lang,
                                target_lang=tgt_lang,
                                domain=domain_profile,
                                text=normalize_segment_text(_u_s),
                            )
                            seed_pairs[_k_u] = _u_t
                            new_machine_tm_pairs.append({"tm_key": _k_u, "tenant_id": tenant_id, "translated_text": _u_t})
                for sp in aligned_pages:
                    so_full = str(sp.get("original_text") or "").strip()
                    st_full = str(sp.get("translated_text") or "").strip()
                    if not so_full or not st_full or looks_truncated(st_full, so_full):
                        continue
                    s_paras = [x.strip() for x in so_full.split("\n") if x.strip()]
                    t_paras = [x.strip() for x in st_full.split("\n") if x.strip()]
                    if len(s_paras) == len(t_paras):
                        for s_p, t_p in zip(s_paras, t_paras):
                            if is_target_script_clean(t_p, tgt_lang, max_foreign_ratio=0.15) and not looks_truncated(t_p, s_p):
                                k_p = compute_tm_key(
                                    tenant_id=tenant_id,
                                    source_lang=source_lang,
                                    target_lang=tgt_lang,
                                    domain=domain_profile,
                                    text=normalize_segment_text(s_p),
                                )
                                seed_pairs[k_p] = t_p
                                new_machine_tm_pairs.append({"tm_key": k_p, "tenant_id": tenant_id, "translated_text": t_p})
                if seed_pairs:
                    worker_tm.put_many(tenant_id, list(seed_pairs.items()), is_human_locked=False)

                # ---- Stage 5: Exact-Layout Deliverable Reconstruction ----
                # For multi-language runs, overlap Language k's CPU Stage-5 render on the 20-vCPU pool
                # while the H100 immediately begins GPU Stage-2 neural translation for Language k+1.
                def _run_stage5_build(
                    _tgt_lang: str = tgt_lang,
                    _lang_name: str = lang_name,
                    _lang_base: float = lang_base,
                    _lang_span: float = lang_span,
                    _aligned_pages: List[Dict[str, Any]] = aligned_pages,
                    _units_by_page: Dict[int, List[Dict[str, Any]]] = dict(units_by_page),
                    _draft_json_name: str = draft_json_name,
                    _ocr_cnt: int = ocr_pages_count,
                    _dir_cnt: int = direct_pages_count,
                ) -> None:
                    if total_langs < 2:
                        stage_profiler.switch_stage("pdf_build")
                    else:
                        stage_profiler.increment_counter("stage5_overlapped_langs", 1)
                    _check_cancelled()
                    _update_progress(
                        _lang_base + _lang_span * 0.90,
                        f"H100 Worker — {_lang_name} Stage 5/5: Building exact-layout deliverable...",
                        stage_num=5,
                        completed=total_pages,
                        total=total_pages,
                    )

                    def _batch_cb_exact(texts_in: List[str], _tr=translator, _src=source_lang, _tgt=_tgt_lang) -> List[str]:
                        _check_cancelled()
                        if hasattr(_tr, "translate_batch"):
                            outs = _tr.translate_batch(texts_in, source=_src, target=_tgt, max_length=512)
                            return [str(getattr(o, "translated_text", o)) for o in outs]
                        return [str(_tr.translate(t, _src, _tgt).translated_text) for t in texts_in]

                    setattr(
                        _batch_cb_exact,
                        "_is_ct2_cuda",
                        bool(
                            getattr(translator, "_ct2_translator", None) is not None
                            and getattr(translator, "_device", None) == "cuda"
                        ),
                    )

                    pref_fmt = preferred_output_format.strip().lower()
                    in_ext_norm = ext.lstrip(".").lower()
                    want_alt = (
                        pref_fmt in SUPPORTED_OUTPUT_FORMATS
                        and pref_fmt != "same_as_input"
                        and pref_fmt != in_ext_norm
                        and not (in_ext_norm in ("jpg", "jpeg", "png") and pref_fmt == "pdf")
                    )
                    if want_alt:
                        exact_res = render_structured_document(
                            _aligned_pages,
                            output_format=pref_fmt,
                            target_lang=_tgt_lang,
                            doc_stem=doc_stem,
                            book_title=clean_book_ctx.replace("_", " "),
                            source_pdf_path=str(input_pdf_path),
                        )
                    else:
                        exact_copy_pages = [
                            {**p, "units": _units_by_page.get(int(p["page_number"]), [])}
                            for p in _aligned_pages
                        ]
                        exact_deadline = time.monotonic() + (180.0 + 4.0 * float(max(1, len(_aligned_pages))))
                        _ex_gloss_map = dict(approved_glossary_by_lang.get(str(_tgt_lang).strip().lower()) or {})
                        exact_res = build_universal_exact_copy(
                            original_filename=original_filename,
                            original_file_bytes=file_bytes,
                            source_pdf_path=str(input_pdf_path),
                            translate_texts_fn=_batch_cb_exact,
                            translated_pages=exact_copy_pages,
                            term_variants=term_variants.get(_tgt_lang),
                            source_lang=source_lang,
                            target_lang=_tgt_lang,
                            doc_stem=doc_stem,
                            domain=domain_profile,
                            tenant_id=tenant_id,
                            tm_cache=worker_tm,
                            translate_images=translate_images,
                            progress_cb=lambda sf, sm: _update_progress(
                                min(0.99, _lang_base + _lang_span * (0.90 + 0.09 * max(0.0, min(1.0, float(sf))))),
                                f"H100 Worker — {_lang_name}: {sm}",
                                stage_num=5,
                                completed=total_pages,
                                total=total_pages,
                            ),
                            cancel_check=lambda: cancel_flag.exists(),
                            deadline_monotonic=exact_deadline,
                            glossary=_ex_gloss_map or None,
                            book_context=clean_book_ctx,
                        )

                    deliv_name = sanitize_stem(Path(exact_res["filename"]).stem) + Path(exact_res["filename"]).suffix.lower()
                    deliv_path = out_dir / deliv_name
                    deliv_bytes = bytes(exact_res["bytes"])
                    atomic_write_bytes(deliv_path, deliv_bytes)

                    with _manifest_lock:
                        manifest_files.append({
                            "kind": "deliverable",
                            "target_lang": _tgt_lang,
                            "filename": deliv_name,
                            "mime": exact_res.get("mime", "application/pdf"),
                            "format_ext": exact_res.get("format_ext", ".pdf"),
                            "size_bytes": len(deliv_bytes),
                            "sha256": hashlib.sha256(deliv_bytes).hexdigest(),
                            "preserved_images": int(exact_res.get("preserved_images", 0)),
                            "translated_images_count": int(exact_res.get("translated_images_count", 0)),
                            "translated_image_labels_count": int(exact_res.get("translated_image_labels_count", 0)),
                            "truncated_pages": list(exact_res.get("truncated_pages") or []),
                            "missing_text_pages": list(exact_res.get("missing_text_pages") or []),
                            "very_small_type_pages": list(exact_res.get("very_small_type_pages") or []),
                            "table_mismatch_pages": list(exact_res.get("table_mismatch_pages") or []),
                            "truncation_warning": str(exact_res.get("truncation_warning") or ""),
                        })
                        languages_summary[_tgt_lang] = {
                            "target_lang": _tgt_lang,
                            "deliverable_filename": deliv_name,
                            "editable_json_filename": _draft_json_name,
                            "page_count": len(_aligned_pages),
                            "ocr_pages": _ocr_cnt,
                            "direct_pages": _dir_cnt,
                            "truncated_pages": list(exact_res.get("truncated_pages") or []),
                        }

                if total_langs >= 2:
                    _stage5_futures.append(
                        _cpu_overlap_pool.submit(contextvars.copy_context().run, _run_stage5_build)
                    )
                else:
                    _run_stage5_build()

        try:
            for _s5_fut in _stage5_futures:
                _s5_fut.result()
        finally:
            _cpu_overlap_pool.shutdown(wait=True)

        gpu_stage_telemetry = stage_profiler.stop()

    # Write machine TM pairs + GPU telemetry + handoff_manifest.json
    tm_out_path = out_dir / "new_tm_pairs.json"
    _atomic_write_json(tm_out_path, {"entries": new_machine_tm_pairs})
    tm_bytes = tm_out_path.read_bytes()
    manifest_files.append({
        "kind": "tm_pairs",
        "target_lang": "",
        "filename": "new_tm_pairs.json",
        "size_bytes": len(tm_bytes),
        "sha256": hashlib.sha256(tm_bytes).hexdigest(),
    })

    telem_out_path = out_dir / "gpu_stage_telemetry.json"
    _atomic_write_json(telem_out_path, gpu_stage_telemetry)
    telem_bytes = telem_out_path.read_bytes()
    manifest_files.append({
        "kind": "telemetry",
        "target_lang": "",
        "filename": "gpu_stage_telemetry.json",
        "size_bytes": len(telem_bytes),
        "sha256": hashlib.sha256(telem_bytes).hexdigest(),
    })

    tuning_benchmark: Dict[str, Any] = {}
    if bool(spec.get("run_tuning_microbench", False)):
        bench_sents = [
            str(p.get("cleaned_text") or p.get("text") or "").strip().split(".")[0].strip() + "."
            for p in extracted_pages
            if len(str(p.get("cleaned_text") or p.get("text") or "").strip()) > 30
        ][:16]
        while len(bench_sents) < 16:
            bench_sents.append("India and Central Asia share deep historical, cultural, and strategic ties across centuries.")
        beam_results: Dict[str, Any] = {}
        for bm in (2, 4):
            os.environ["LOCALAI_INDICTRANS_NUM_BEAMS"] = str(bm)
            if hasattr(translator, "configure_decoding"):
                translator.configure_decoding(num_beams=bm)
            tb0 = time.perf_counter()
            if hasattr(translator, "translate_batch"):
                b_outs = translator.translate_batch(bench_sents, source=source_lang, target=target_langs[0], max_length=256)
                out_txts = [str(getattr(o, "translated_text", o)) for o in b_outs]
            else:
                out_txts = [str(translator.translate(s, source_lang, target_langs[0]).translated_text) for s in bench_sents]
            dt_b = round(time.perf_counter() - tb0, 3)
            smi_b = _sample_nvidia_smi()
            peak_gpu["util"] = max(peak_gpu["util"], float(smi_b.get("gpu_util_pct") or 0.0))
            peak_gpu["mem_mb"] = max(peak_gpu["mem_mb"], float(smi_b.get("gpu_mem_used_mb") or 0.0))
            beam_results[f"beam_{bm}"] = {
                "sentences": len(bench_sents),
                "elapsed_seconds": dt_b,
                "sentences_per_sec": round(len(bench_sents) / max(0.001, dt_b), 2),
                "gpu_util_pct": smi_b.get("gpu_util_pct", 0.0),
                "gpu_mem_used_mb": smi_b.get("gpu_mem_used_mb", 0.0),
                "sample_hi_words": sum(len(x.split()) for x in out_txts),
            }
        os.environ["LOCALAI_INDICTRANS_NUM_BEAMS"] = str(int(spec.get("num_beams") or 4))
        if hasattr(translator, "configure_decoding"):
            translator.configure_decoding(num_beams=int(spec.get("num_beams") or 4))

        cpu_worker_results: Dict[str, Any] = {}
        for cw in (10, 12, 16):
            tc0 = time.perf_counter()
            r_ocr = run_ocr_job(
                pdf_path=str(input_pdf_path),
                target_lang=source_lang,
                dpi=ocr_dpi,
                max_workers=cw,
                tenant_context=ctx,
                storage_manager=storage_manager,
            )
            dt_c = round(time.perf_counter() - tc0, 3)
            pg_cnt_c = len(r_ocr.get("pages") or [])
            cpu_worker_results[f"workers_{cw}"] = {
                "pages": pg_cnt_c,
                "elapsed_seconds": dt_c,
                "pages_per_sec": round(pg_cnt_c / max(0.001, dt_c), 2),
            }
        tuning_benchmark = {"beam_comparison": beam_results, "cpu_workers_comparison": cpu_worker_results}

    elapsed_s = round(time.perf_counter() - t0, 2)
    manifest = {
        "schema_version": 1,
        "job_id": job_id,
        "tenant_id": tenant_id,
        "user_id": user_id,
        "original_filename": original_filename,
        "doc_stem": doc_stem,
        "book_context": clean_book_ctx,
        "source_lang": source_lang,
        "target_langs": target_langs,
        "selected_model_id": selected_model_id,
        "effective_model_id": effective_model_id,
        "page_count": total_pages,
        "ocr_pages": ocr_pages_count,
        "direct_pages": direct_pages_count,
        "seeded_human_locked_tm_count": seeded_locked_count,
        "exported_machine_tm_count": len(new_machine_tm_pairs),
        "elapsed_seconds": elapsed_s,
        "peak_gpu_util_pct": peak_gpu["util"],
        "peak_gpu_mem_mb": peak_gpu["mem_mb"],
        "ollama_ps_boot": ollama_ps_boot,
        "ollama_ps_end": _probe_ollama_ps(),
        "tuning": {
            "pdf_workers": int(os.environ.get("LOCALAI_PDF_WORKERS", "10")),
            "ct2_max_batch_tokens": int(os.environ.get("LOCALAI_CT2_MAX_BATCH_TOKENS", "8192")),
            "num_beams": int(os.environ.get("LOCALAI_INDICTRANS_NUM_BEAMS", "4")),
        },
        "tuning_benchmark": tuning_benchmark,
        "languages": languages_summary,
        "files": manifest_files,
        "completed_at_utc": _utc_now(),
    }
    _atomic_write_json(out_dir / "handoff_manifest.json", manifest)
    _update_progress(
        1.0,
        f"H100 Worker complete in {elapsed_s}s — handoff_manifest.json ready",
        stage_num=5,
        completed=total_pages,
        total=total_pages,
        status="completed",
    )
    return manifest


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Headless Ephemeral H100 GPU Translation Worker")
    parser.add_argument("--job-dir", type=Path, required=True, help="Isolated /tmp/klingua_job_<id> directory")
    parser.add_argument("--self-check-imports", action="store_true", help="Verify headless imports and exit 0")
    args = parser.parse_args(argv)

    if args.self_check_imports:
        forbidden = [m for m in ("streamlit", "PySide6", "ui", "nyayaflow", "web_app") if m in sys.modules]
        if forbidden:
            print(f"FORBIDDEN_IMPORTS_DETECTED: {forbidden}", file=sys.stderr)
            return 2
        print("HEADLESS_IMPORTS_CLEAN")
        return 0

    job_dir = Path(args.job_dir).resolve()
    progress_path = job_dir / "progress.json"
    try:
        execute_headless_gpu_job(job_dir)
        return 0
    except Exception as exc:
        try:
            _atomic_write_json(
                progress_path,
                {
                    "status": "failed",
                    "fraction": 0.0,
                    "stage_num": 0,
                    "stage_total": 5,
                    "completed_pages": 0,
                    "total_pages": 0,
                    "message": f"Worker failed: {type(exc).__name__}: {exc}",
                    "heartbeat_utc": _utc_now(),
                    "heartbeat_monotonic": round(time.monotonic(), 3),
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )
        except OSError as _pw_exc:
            print(f"WARN: progress.json write failed: {_pw_exc}", file=sys.stderr)
        print(f"WORKER_FATAL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
