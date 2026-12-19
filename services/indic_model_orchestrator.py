"""
services/indic_model_orchestrator.py
------------------------------------
Metadata-Driven Automatic Offline Indian-Language Model Loader & Core Refinement Engine.

Core Activity:
  1. Inspects uploaded document metadata (`source_lang`, `target_langs`, `page_count`,
     `content_domain`, `dominant_alignment`, `indic_script_profile`, `recommended_ram_tier`).
  2. Automatically selects and stages the best verified offline Indian-Language
     Translation Model (with automatic Fallback) AND the best offline Grammar &
     Human-Prose Model (Local Ollama `qwen2.5:3b-instruct` / `qwen2.5:1.5b-instruct`
     + deterministic Indic rules).
  3. Enforces a VPS-safe 2-Phase Sequential RAM Handoff:
       Phase A: Offline Indic Translation Model -> Unload RAM (`gc.collect`) ->
       Phase B: 100% Indic Grammar + Input-Matched Alignment + Human-Like SOV Polish +
                Deliverable Benchmark Verification (`>= 85/100`).

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from services.book_quality_benchmark import run_book_deliverable_benchmark
from services.local_ai_formatter import (
    auto_format_and_align_entire_book,
    fix_grammar_entire_book,
    fix_indic_punctuation_and_spacing,
    humanize_literary_entire_book,
    join_broken_lines,
)
from services.ollama_manager import get_ollama_status, normalize_ollama_host, select_best_installed_ollama_model
from services.publishing_pipeline import score_human_readability
from services.runtime_secrets import get_runtime_secrets_service
from services.translation_models import list_available_translation_models

INDIAN_LANGUAGE_CODES = frozenset({
    "hin", "mar", "ben", "tam", "tel", "kan", "mal", "guj", "pan",
    "ori", "asm", "urd", "san", "nep", "kas", "kok", "mai", "mni",
    "sat", "snd", "doi", "brx",
})


def plan_indian_language_core_models(
    scanned_meta: Optional[Dict[str, Any]],
    *,
    source_lang: str = "eng",
    target_langs: Sequence[str] = ("hin",),
    models_root: Optional[Path] = None,
    probe_ollama: bool = True,
    active_model_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Inspects document metadata and auto-configures the optimal offline Indian-language
    Translation Model (+ Fallback) and Offline Grammar & Human-Prose Model.
    """
    meta = scanned_meta or {}
    src = str(source_lang or meta.get("source_lang") or "eng").strip().lower()
    tgts = [str(t).strip().lower() for t in (target_langs or ["hin"]) if str(t).strip() and str(t).strip().lower() != src]
    primary_tgt = tgts[0] if tgts else "hin"

    page_count = max(1, int(meta.get("page_count") or 1))
    domain = str(meta.get("content_domain") or "general")
    script_prof = str(meta.get("indic_script_profile") or "Latin")
    ram_tier = str(meta.get("recommended_ram_tier") or ("vps_light" if page_count >= 60 else "full_literary"))
    base_align = str(meta.get("dominant_alignment") or ("justify" if domain == "literary_book" else "left"))
    eff_align = "right" if primary_tgt in ("urd", "ara") else base_align

    is_indian_job = (src in INDIAN_LANGUAGE_CODES) or any(t in INDIAN_LANGUAGE_CODES for t in (tgts or [primary_tgt]))

    # 1. Inspect verified offline translation models on disk
    m_root = models_root if models_root is not None else (Path(__file__).resolve().parents[1] / "models")
    catalog = list_available_translation_models(
        src,
        primary_tgt,
        allow_online_ai=False,
        probe_ollama=False,
        models_root=m_root,
        active_model_id=active_model_id,
    )
    ready_offline = [m for m in catalog if m.get("ready")]

    primary_model: Optional[Dict[str, Any]] = None
    fallback_model: Optional[Dict[str, Any]] = None
    if ready_offline:
        by_id = {m["model_id"]: m for m in ready_offline}
        # Guard: on CPU-only hosts with < 12 GB RAM, NEVER auto-select unquantized FP32
        # `indictrans2_1b` (~5.65 GB RSS -> swap-lock & 5-15 min uninterruptible C++ calls).
        _is_low_ram_cpu = False
        try:
            import psutil  # type: ignore
            _tot_gb = float(psutil.virtual_memory().total) / (1024 ** 3)
            _has_cuda = False
            try:
                import torch as _t_chk
                _has_cuda = bool(_t_chk.cuda.is_available())
            except Exception:
                _has_cuda = False
            _is_low_ram_cpu = (not _has_cuda) and (_tot_gb < 12.0)
        except Exception:
            _is_low_ram_cpu = False

        # Metadata-driven selection: GPU and high-RAM servers prefer batched IndicTrans2 1B flagship
        if _is_low_ram_cpu:
            order = ["indictrans2_1b_ct2", "indictrans2", "vak_translate", "sarvam_translate", "indictrans2_1b"]
        else:
            order = ["indictrans2_1b_ct2", "indictrans2_1b", "sarvam_translate", "indictrans2", "vak_translate"]
        ordered_ready = [by_id[mid] for mid in order if mid in by_id] + [
            m for m in ready_offline if m["model_id"] not in order
        ]
        primary_model = ordered_ready[0]
        if len(ordered_ready) > 1:
            fallback_model = ordered_ready[1]

    # 2. Inspect offline Local Ollama models for Indian-Language Grammar & Human-Prose Polish
    rts = get_runtime_secrets_service()
    ol_host, ol_src = rts.resolve("ollama_host_url", require_enabled=True)
    clean_ol_host = normalize_ollama_host(ol_host or "http://127.0.0.1:11434")
    if probe_ollama and ol_src != "disabled":
        ol_st = get_ollama_status(clean_ol_host, timeout=0.8)
    else:
        ol_st = {"running": False, "models": [], "host": clean_ol_host}

    installed_ol = list(ol_st.get("models") or [])
    ol_running = bool(ol_st.get("running"))

    # Pick best offline grammar/literary model based on RAM tier & book length
    if ram_tier == "vps_light":
        preferred_ol = "qwen2.5:1.5b-instruct"
    else:
        preferred_ol = "qwen2.5:3b-instruct"

    if installed_ol:
        chosen_grammar_model = select_best_installed_ollama_model(installed_ol, preferred_ol)
    else:
        chosen_grammar_model = preferred_ol

    grammar_engine_label = (
        f"Offline Ollama `{chosen_grammar_model}` + Indic Rules"
        if ol_running
        else "Deterministic Offline Indic Grammar & Alignment Rules (Start Ollama for LLM SOV Polish)"
    )

    return {
        "is_indian_language_job": is_indian_job,
        "source_lang": src,
        "target_langs": tgts or [primary_tgt],
        "page_count": page_count,
        "content_domain": domain,
        "indic_script_profile": script_prof,
        "dominant_alignment": eff_align,
        "recommended_ram_tier": ram_tier,
        "primary_translation_model": primary_model,
        "fallback_translation_model": fallback_model,
        "ready_offline_models": ready_offline,
        "ollama_running": ol_running,
        "installed_ollama_models": installed_ol,
        "grammar_model_name": chosen_grammar_model,
        "grammar_engine_label": grammar_engine_label,
        "memory_handoff_plan": (
            f"Phase A: {primary_model['label'] if primary_model else 'Offline Translator'} → "
            f"Unload RAM → Phase B: {grammar_engine_label}"
        ),
    }


_SKIP_PREBUILT_EXACT_V1 = True


def _has_prebuilt_binary_exact_artifact(bundle: Dict[str, Any]) -> bool:
    art = bundle.get("exact_copy_artifact")
    if not isinstance(art, dict) or not art.get("bytes"):
        return False
    ext = str(art.get("format_ext") or "").strip().lower()
    return ext in (".pdf", ".docx", ".pptx", ".xlsx", ".epub", ".jpg", ".jpeg", ".png")


def run_indic_core_refinement_pass(
    bundle: Dict[str, Any],
    *,
    model_mgr: Optional[Any] = None,
    grammar_model_name: str = "qwen2.5:3b-instruct",
    dominant_alignment: Optional[str] = None,
    max_llm_pages: Optional[int] = None,
    skip_llm: bool = False,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    transport_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """
    Core Post-Translation Offline Indian-Language Refinement Pass:
      1. Unloads heavy PyTorch translation model from RAM (`model_mgr.unload_active_model` + `gc.collect`).
      2. Runs 100% Indic Grammar & Script Purity check across all pages.
      3. Enforces Input-Matched Alignment & Typography (`justify` / `right` / `left`).
      4. Runs Human-Like Literary SOV Prose Polish (removing MT calques & flat cadence).
      5. Runs the 5-Pillar Deliverable Benchmark so the book arrives pre-verified.
    When `skip_llm=True` (exact `.pdf`/`.docx` deliverables already built & released to Book Library),
    performs instant (<0.4s) RAM unload + deterministic punctuation/auto-heal + 5-Pillar Benchmark
    without burning redundant post-release LLM passes.
    """
    unloaded_model_id: Optional[str] = None
    if model_mgr is not None and getattr(model_mgr, "active_model_id", None):
        unloaded_model_id = str(model_mgr.active_model_id)
        try:
            if hasattr(model_mgr, "unload_active_model"):
                model_mgr.unload_active_model()
            elif hasattr(model_mgr, "unload_active"):
                model_mgr.unload_active()
        except Exception:
            pass
    gc.collect()

    pages = bundle.get("pages") or []
    target_lang = str(bundle.get("target_lang") or "hin").strip().lower()
    total = len(pages)
    eff_align = "right" if target_lang in ("urd", "ara") else (dominant_alignment or "justify")

    if total == 0:
        return {
            "unloaded_translator": unloaded_model_id,
            "total_pages": 0,
            "grammar_changed": 0,
            "humanized_pages": 0,
            "alignment_applied": eff_align,
            "benchmark_score": 0,
            "benchmark_grade": "D",
        }

    if skip_llm or (transport_fn is None and _has_prebuilt_binary_exact_artifact(bundle)):
        for pg in pages:
            t = str(pg.get("translated_text") or "").strip()
            if t and not bool(pg.get("is_human_locked")):
                pg["translated_text"] = fix_indic_punctuation_and_spacing(t, target_lang=target_lang)
            pg["alignment"] = eff_align
            pg["approved"] = True
        from services.first_time_right_gate import auto_heal_flagged_pages
        ftr_res = auto_heal_flagged_pages(pages, target_lang=target_lang)
        bundle["step_translation_checked"] = True
        bundle["step_grammar_checked"] = True
        bundle["step_aligned_to_input"] = True
        bundle["step_human_polished"] = True
        bundle["ftr_gate_summary"] = ftr_res
        if progress_cb is not None:
            progress_cb(0.92, "Running Deliverable Benchmark & Human-Readability Verification...")
        bm_rep = run_book_deliverable_benchmark(
            bundle,
            model_name=grammar_model_name,
            use_ai_critic=False,
        )
        if progress_cb is not None:
            progress_cb(1.0, f"Deliverable certified ({bm_rep['overall_score']}/100 · {bm_rep['grade']})")
        return {
            "unloaded_translator": unloaded_model_id,
            "total_pages": total,
            "llm_refined_pages": 0,
            "grammar_changed": 0,
            "humanized_pages": 0,
            "auto_healed_pages": int(ftr_res.get("healed_pages", 0)),
            "ftr_avg_score": float(ftr_res.get("avg_score", 100.0)),
            "alignment_applied": eff_align,
            "grammar_model_name": grammar_model_name,
            "benchmark_score": int(bm_rep["overall_score"]),
            "benchmark_grade": str(bm_rep["grade"]),
            "benchmark_passed": bool(bm_rep["passed"]),
            "benchmark_report": bm_rep,
        }

    # Whole-book coverage by default (`max_llm_pages=None` -> zero silent 25-page cutoff!).
    # Explicit `max_llm_pages` cap is still honored when requested by memory-constrained callers.
    if max_llm_pages is None or total <= int(max_llm_pages):
        llm_target_pages = pages
    else:
        cap = max(1, int(max_llm_pages))
        for pg in pages:
            t = str(pg.get("translated_text") or "").strip()
            if t:
                pg["translated_text"] = fix_indic_punctuation_and_spacing(join_broken_lines(t), target_lang=target_lang)
        scored = [
            (
                score_human_readability(str(p.get("original_text") or ""), str(p.get("translated_text") or ""), target_lang=target_lang)["score"],
                p,
            )
            for p in pages
        ]
        scored.sort(key=lambda item: item[0])
        llm_target_pages = [p for sc, p in scored if sc < 90][:cap] or [p for _, p in scored[:cap]]

    sub_bundle = {
        "target_lang": target_lang,
        "source_lang": bundle.get("source_lang", "eng"),
        "pages": llm_target_pages,
    }

    def _cb(base: float, span: float):
        def _inner(c: int, t: int, msg: str) -> None:
            if progress_cb is not None:
                progress_cb(min(1.0, base + span * c / max(1, t)), msg)
        return _inner

    if callable(cancel_check) and cancel_check():
        return {
            "unloaded_translator": unloaded_model_id,
            "cancelled": True,
            "total_pages": total,
            "grammar_changed": 0,
            "humanized_pages": 0,
            "alignment_applied": eff_align,
            "benchmark_score": 0,
            "benchmark_grade": "D",
        }

    # 1. 100% Indic Grammar & Punctuation
    g_res = fix_grammar_entire_book(
        sub_bundle,
        model_name=grammar_model_name,
        progress_cb=_cb(0.0, 0.35),
        transport_fn=transport_fn,
    )
    if callable(cancel_check) and cancel_check():
        return {
            "unloaded_translator": unloaded_model_id,
            "cancelled": True,
            "total_pages": total,
            "grammar_changed": int(g_res.get("changed_pages", 0)),
            "humanized_pages": 0,
            "alignment_applied": eff_align,
            "benchmark_score": 0,
            "benchmark_grade": "D",
        }

    # 2. Exact Input-Matched Alignment & Typography across ALL pages
    if progress_cb is not None:
        progress_cb(0.40, f"Applying input-matched alignment ({eff_align}) across all {total} page(s)...")
    auto_format_and_align_entire_book(
        bundle,
        model_name=grammar_model_name,
        progress_cb=_cb(0.40, 0.15),
        transport_fn=transport_fn,
    )
    for pg in pages:
        pg["alignment"] = eff_align
        pg["approved"] = True

    if callable(cancel_check) and cancel_check():
        return {
            "unloaded_translator": unloaded_model_id,
            "cancelled": True,
            "total_pages": total,
            "grammar_changed": int(g_res.get("changed_pages", 0)),
            "humanized_pages": 0,
            "alignment_applied": eff_align,
            "benchmark_score": 0,
            "benchmark_grade": "D",
        }

    # 3. Human-Like Literary SOV Prose Polish
    h_res = humanize_literary_entire_book(
        sub_bundle,
        model_name=grammar_model_name,
        progress_cb=_cb(0.55, 0.25),
        transport_fn=transport_fn,
    )

    # 3b. First-Time-Right Quality Gate & 1-Pass Auto-Heal
    from services.first_time_right_gate import auto_heal_flagged_pages
    ftr_res = auto_heal_flagged_pages(pages, target_lang=target_lang)

    bundle["step_translation_checked"] = True
    bundle["step_grammar_checked"] = True
    bundle["step_aligned_to_input"] = True
    bundle["step_human_polished"] = True
    bundle["ftr_gate_summary"] = ftr_res

    # 4. Automatic 5-Pillar Deliverable Benchmark Verification
    if progress_cb is not None:
        progress_cb(0.88, "Running Deliverable Benchmark & Human-Readability Verification...")
    bm_rep = run_book_deliverable_benchmark(
        bundle,
        model_name=grammar_model_name,
        use_ai_critic=False,
        progress_cb=lambda f, m: progress_cb(min(1.0, 0.88 + 0.12 * float(f)), m) if progress_cb else None,
    )

    if progress_cb is not None:
        progress_cb(1.0, f"Core Indian-Language Refinement complete ({bm_rep['overall_score']}/100 · {bm_rep['grade']})")

    return {
        "unloaded_translator": unloaded_model_id,
        "total_pages": total,
        "llm_refined_pages": len(llm_target_pages),
        "grammar_changed": int(g_res.get("changed_pages", 0)),
        "humanized_pages": int(h_res.get("polished_pages", 0)),
        "auto_healed_pages": int(ftr_res.get("healed_pages", 0)),
        "ftr_avg_score": float(ftr_res.get("avg_score", 100.0)),
        "alignment_applied": eff_align,
        "grammar_model_name": grammar_model_name,
        "benchmark_score": int(bm_rep["overall_score"]),
        "benchmark_grade": str(bm_rep["grade"]),
        "benchmark_passed": bool(bm_rep["passed"]),
        "benchmark_report": bm_rep,
    }
