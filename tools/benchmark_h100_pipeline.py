"""
tools/benchmark_h100_pipeline.py
--------------------------------
Reproducible headless 5-stage book translation benchmark runner for H100 GPU
profiling (Phases 0 -> 6).

Executes the exact production `run_multilang_processing_stages(...)` pipeline
with an isolated fresh SQLite Translation Memory cache per run so stage timings
and `nvidia-smi` GPU utilization reflect real cold-cache compute across:
  - `ocr`
  - `translate`
  - `retries`
  - `polish`
  - `pdf_build`

Zero PySide6 and zero `ui/` imports. Never deletes existing server jobs, DBs,
or baseline files.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _slice_pdf_pages(src_pdf: Path, pages_spec: str, out_slice_pdf: Path) -> List[int]:
    """Losslessly extracts 1-indexed pages (e.g. `1-20` or `6,40,44`) into `out_slice_pdf`."""
    import pymupdf

    from services.pdf_splitter import parse_page_selection

    with pymupdf.open(str(src_pdf)) as doc:
        total = len(doc)
        selected: List[int] = list(parse_page_selection(pages_spec, total_pages=total))
        out_doc = pymupdf.open()
        try:
            for p_num in selected:
                out_doc.insert_pdf(doc, from_page=p_num - 1, to_page=p_num - 1)
            out_slice_pdf.parent.mkdir(parents=True, exist_ok=True)
            out_doc.save(str(out_slice_pdf), garbage=3, deflate=True)
        finally:
            out_doc.close()
    return selected


def run_benchmark(
    *,
    pdf_path: Path,
    slice_out: Optional[Path],
    pages_spec: str,
    source_lang: str,
    target_lang: str,
    model_id_override: str,
    literary_polish_mode: str,
    quality_mode: str,
    speed_mode: str,
    translate_images: bool,
    out_json: Path,
    out_pdf: Optional[Path],
) -> Dict[str, Any]:
    import pymupdf

    import web_app
    from services.auth_db import AuthDatabase
    from services.smart_model_selector import select_optimal_model_for_book_and_infra
    from services.storage_manager import StorageManager
    from services.translation_models import list_available_translation_models
    from translation.batch_optimizer import TranslationMemoryCache

    if not pdf_path.is_file():
        raise FileNotFoundError(f"Input PDF not found: {pdf_path}")

    active_pdf = pdf_path
    selected_pages: List[int] = []
    if pages_spec.strip():
        target_slice = slice_out or (out_json.parent / f"bench_slice_{pages_spec.replace(',', '_').replace('-', 'to')}.pdf")
        if target_slice.is_file() and slice_out is not None:
            with pymupdf.open(str(target_slice)) as d_chk:
                selected_pages = list(range(1, len(d_chk) + 1))
        else:
            selected_pages = _slice_pdf_pages(pdf_path, pages_spec, target_slice)
        active_pdf = target_slice
    else:
        with pymupdf.open(str(active_pdf)) as d_full:
            selected_pages = list(range(1, len(d_full) + 1))

    pdf_bytes = active_pdf.read_bytes()
    page_count = len(selected_pages)

    # Resolve model using exact production auto-selector unless explicitly overridden
    catalog = list_available_translation_models(
        source_lang,
        target_lang,
        allow_online_ai=False,
        probe_ollama=False,
        models_root=REPO_ROOT / "models",
    )
    smart_pick = select_optimal_model_for_book_and_infra(
        source_lang=source_lang,
        target_lang=target_lang,
        model_catalog=catalog,
        doc_profile={"page_count": page_count, "filename": active_pdf.name},
    )
    effective_model_id = model_id_override.strip() or str(smart_pick["selected_model_id"])
    import time as _time_mod

    translator = web_app._resolve_selected_translator(
        effective_model_id,
        speed_mode=speed_mode,
        quality_mode=quality_mode,
    )
    # Pre-warm weights + CUDA kernel compilation outside the job timer (matching production
    # Streamlit's warm ModelMemoryManager) and record cold load seconds separately.
    _t_warm0 = _time_mod.perf_counter()
    try:
        if hasattr(translator, "translate_batch"):
            translator.translate_batch(["Hello."], source=source_lang, target=target_lang, max_length=64)
        else:
            translator.translate("Hello.", source_lang, target_lang)
    except Exception as _warm_exc:
        from services.runtime_incident_store import record_runtime_incident as _rec_inc
        _rec_inc("tools.benchmark_h100_pipeline", "warmup", _warm_exc, severity="debug")
    cold_warmup_s = round(_time_mod.perf_counter() - _t_warm0, 3)

    # Run inside an isolated temporary storage workspace & fresh TM cache so we never
    # touch live tenant databases or get inflated cache hits from prior runs.
    with tempfile.TemporaryDirectory(prefix="klingua_h100_bench_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        sm = StorageManager(base_dir=tmp_root / "storage")
        auth_db = AuthDatabase(tmp_root / "auth.db")
        bench_user = auth_db.register_user(
            username="h100_bench",
            email="bench@example.com",
            password=f"Bench-{uuid.uuid4().hex[:12]}!Aa1",
            full_name="H100 Benchmark Runner",
        )
        tok = auth_db.create_session(bench_user)
        ctx = auth_db.mint_verified_context_for_session(tok)
        fresh_tm = TranslationMemoryCache(db_path=tmp_root / "fresh_tm.db")

        res = web_app.run_multilang_processing_stages(
            file_bytes=pdf_bytes,
            original_filename=active_pdf.name,
            source_lang=source_lang,
            target_langs=[target_lang],
            mode="offline",
            book_context=active_pdf.stem,
            ctx=ctx,
            storage_manager=sm,
            translator=translator,
            speed_mode=speed_mode,
            tm_cache=fresh_tm,
            literary_polish_mode=literary_polish_mode,
            translate_images=translate_images,
            quality_mode=quality_mode,
        )

        lang_bundle = (res.get("languages") or {}).get(target_lang) or {}
        exact_art = lang_bundle.get("exact_copy_artifact") or {}
        saved_pdf_bytes = exact_art.get("bytes") or b""
        saved_out_pdf = ""
        if out_pdf is not None and saved_pdf_bytes:
            out_pdf.parent.mkdir(parents=True, exist_ok=True)
            out_pdf.write_bytes(saved_pdf_bytes)
            saved_out_pdf = str(out_pdf)

        _resolved_dev = getattr(translator, "_device", None) or getattr(translator, "_device_str", None) or "unknown"
        if getattr(translator, "_ct2_translator", None) is not None:
            _resolved_backend = "ctranslate2"
        elif getattr(translator, "_model", None) is not None:
            _resolved_backend = "hf_transformers"
        else:
            _resolved_backend = getattr(translator, "_active_backend", "unknown")

        telemetry = res.get("gpu_stage_telemetry") or {}
        report = {
            "input_pdf": str(active_pdf),
            "page_count": res.get("page_count", page_count),
            "ocr_pages": res.get("ocr_pages", 0),
            "direct_pages": res.get("direct_pages", 0),
            "source_lang": source_lang,
            "target_lang": target_lang,
            "smart_selector_pick": smart_pick,
            "effective_model_id": effective_model_id,
            "cold_warmup_seconds": cold_warmup_s,
            "translator_engine": translator.get_name() if hasattr(translator, "get_name") else str(type(translator)),
            "translator_device": str(_resolved_dev),
            "translator_backend": str(_resolved_backend),
            "translator_batch_size": getattr(translator, "_batch_size", None),
            "translator_num_beams": getattr(translator, "_num_beams", None),
            "literary_polish_mode": literary_polish_mode,
            "quality_mode": quality_mode,
            "speed_mode": speed_mode,
            "publishing_quality": lang_bundle.get("publishing_quality") or {},
            "output_pdf": saved_out_pdf,
            "output_pdf_size_bytes": len(saved_pdf_bytes),
            "router_telemetry": res.get("router_telemetry") or {},
            "batch_telemetry": res.get("batch_telemetry") or {},
            "gpu_stage_telemetry": telemetry,
        }

        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        audit_txt = sm.get_audit_dir(context=ctx, create=False) / "gpu_stage_profile.txt"
        if audit_txt.is_file():
            print(audit_txt.read_text(encoding="utf-8"))
        print(
            f"Model={effective_model_id} (backend={report['translator_backend']}, "
            f"device={report['translator_device']}, batch_size={report['translator_batch_size']}, "
            f"beams={report['translator_num_beams']}) · Pages={report['page_count']} · "
            f"Saved JSON={out_json}"
        )
        return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark Klingua AI 5-stage pipeline & GPU stage utilization.")
    ap.add_argument("--pdf", required=True, help="Path to source English PDF.")
    ap.add_argument("--pages", default="", help="Optional 1-indexed page slice, e.g. '1-20' or '6,40,44,118,180,201'.")
    ap.add_argument("--slice-out", default="", help="Optional reusable path for the sliced input PDF.")
    ap.add_argument("--source-lang", default="eng")
    ap.add_argument("--target-lang", default="hin")
    ap.add_argument("--model-id", default="", help="Optional model_id override (empty = production auto-select).")
    ap.add_argument("--literary-polish-mode", default="smart_flagged")
    ap.add_argument("--quality-mode", default="balanced_1b")
    ap.add_argument("--speed-mode", default="balanced")
    ap.add_argument("--translate-images", action="store_true")
    ap.add_argument("--out-json", required=True, help="Output benchmark telemetry JSON path.")
    ap.add_argument("--out-pdf", default="", help="Optional path to save the rendered output PDF.")
    args = ap.parse_args()

    run_benchmark(
        pdf_path=Path(args.pdf),
        slice_out=Path(args.slice_out) if args.slice_out else None,
        pages_spec=args.pages,
        source_lang=args.source_lang,
        target_lang=args.target_lang,
        model_id_override=args.model_id,
        literary_polish_mode=args.literary_polish_mode,
        quality_mode=args.quality_mode,
        speed_mode=args.speed_mode,
        translate_images=bool(args.translate_images),
        out_json=Path(args.out_json),
        out_pdf=Path(args.out_pdf) if args.out_pdf else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
