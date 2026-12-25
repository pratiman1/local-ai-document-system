"""
services/smart_model_selector.py
--------------------------------
Content-Aware + Infrastructure-Capacity-Aware Translation Model Selector.

Inspects:
  1. Live server infrastructure capacity (Available RAM GB, Total RAM GB, CPU cores,
     CUDA/MPS GPU presence, GPU VRAM GB, and Admin Vault DO Serverless readiness).
  2. Uploaded book profile (source -> target language pair, page count, scanned ratio,
     diagram/image density, and content domain: literary / legal / technical / general).
  3. Hard OOM safety ceiling (`est_ram_gb <= available_ram_gb * 0.70`, or GPU VRAM fit)
     so a 4-8 GB CPU VPS NEVER auto-selects an 8-10 GB model that would crash the server.

Produces a clear user-facing explanation & notification banner telling the user
EXACTLY which model is in effect, why it was chosen, and which heavy models were
safely skipped for the current server's RAM/CPU/GPU capacity.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence

from services.gpu_ephemeral_orchestrator import SMALL_JOB_CPU_BYPASS_MAX_PAGES, get_node_role
from services.translation_models import MODEL_CATALOG


def is_ephemeral_h100_configured() -> bool:
    """Returns True when this Node-1 controller is configured to burst multi-page offline jobs to ephemeral H100."""
    env_flag = os.environ.get("LOCALAI_EPHEMERAL_GPU_ENABLED", "true").strip().lower()
    if env_flag not in ("1", "true", "yes", "on"):
        return False
    if os.environ.get("LOCALAI_DISABLE_EPHEMERAL_GPU", "0").strip() == "1":
        return False
    if get_node_role() == "ephemeral_gpu_worker":
        return False
    node1_id = os.environ.get("LOCALAI_NODE1_DROPLET_ID", "").strip()
    if not node1_id.isdigit():
        return False
    try:
        from services.runtime_secrets import get_runtime_secrets_service

        rec = get_runtime_secrets_service().vault.get_internal_record("do_personal_access_token") or {}
        pat = str(rec.get("value") or "").strip()
        enabled = rec.get("enabled", True) is not False
        return bool(enabled and pat.startswith("dop_v1_"))
    except Exception as exc:
        from services.runtime_incident_store import record_runtime_incident

        record_runtime_incident("services.smart_model_selector", "probe_ephemeral_h100_vault", exc, severity="debug")
        return False


def probe_infra_capacity(*, ephemeral_h100_enabled: bool = False) -> Dict[str, Any]:
    """Probes live RAM, CPU, and GPU capacity safely (zero network, zero model loading)."""
    total_ram_gb = 8.0
    avail_ram_gb = 4.0
    cpu_cores = os.cpu_count() or 2
    gpu_available = False
    gpu_kind = "cpu"
    gpu_vram_gb = 0.0

    try:
        import psutil
        vm = psutil.virtual_memory()
        total_ram_gb = round(vm.total / (1024.0 ** 3), 2)
        avail_ram_gb = round(vm.available / (1024.0 ** 3), 2)
    except Exception:
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                mi = {}
                for ln in fh:
                    if ":" in ln:
                        k, v = ln.split(":", 1)
                        mi[k.strip()] = int(v.strip().split()[0])
                if "MemTotal" in mi:
                    total_ram_gb = round(mi["MemTotal"] / (1024.0 ** 2), 2)
                if "MemAvailable" in mi:
                    avail_ram_gb = round(mi["MemAvailable"] / (1024.0 ** 2), 2)
        except Exception:
            pass

    try:
        from services.hardware_accelerator import detect_hardware_profile
        hp = detect_hardware_profile()
        dev = str(hp.get("device") or hp.get("resolved_device") or "cpu").lower()
        if dev in ("cuda", "mps"):
            gpu_available = True
            gpu_kind = dev
            gpu_vram_gb = float(
                hp.get("vram_total_gb")
                or hp.get("vram_gb")
                or (total_ram_gb * 0.6 if dev == "mps" else 16.0)
            )
    except Exception:
        pass

    if ephemeral_h100_enabled and not gpu_available:
        gpu_available = True
        gpu_kind = "ephemeral_h100"
        gpu_vram_gb = 80.0

    return {
        "total_ram_gb": total_ram_gb,
        "available_ram_gb": avail_ram_gb,
        "cpu_cores": cpu_cores,
        "gpu_available": gpu_available,
        "gpu_kind": gpu_kind,
        "gpu_vram_gb": round(gpu_vram_gb, 2),
        "ephemeral_h100_virtual": bool(ephemeral_h100_enabled),
    }


def classify_book_content(doc_profile: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Classifies the uploaded book's content profile from lightweight metadata."""
    prof = doc_profile or {}
    pages = max(1, int(prof.get("page_count") or 1))
    scanned_ratio = float(prof.get("scanned_ratio") or 0.0)
    image_count = int(prof.get("image_count") or 0)
    domain = str(prof.get("domain_profile") or prof.get("content_type") or "").strip().lower()
    sample_txt = str(prof.get("sample_text") or "").lower()

    if not domain:
        if any(k in sample_txt for k in ("section ", "article ", "petitioner", "respondent", "court", "act, 19", "bns", "ipc")):
            domain = "legal_statute"
        elif any(k in sample_txt for k in ("theorem", "equation", "algorithm", "figure ", "table ", "fig.")):
            domain = "technical_formula"
        elif pages >= 15:
            domain = "literary_book"
        else:
            domain = "general"

    return {
        "page_count": pages,
        "scanned_ratio": round(scanned_ratio, 2),
        "image_count": image_count,
        "domain": domain,
        "is_long_book": pages >= 15,
        "is_heavy_visual": image_count >= 5 or scanned_ratio >= 0.5,
    }


def select_optimal_model_for_book_and_infra(
    *,
    source_lang: str,
    target_lang: str,
    model_catalog: Sequence[Dict[str, Any]],
    doc_profile: Optional[Dict[str, Any]] = None,
    infra: Optional[Dict[str, Any]] = None,
    ram_safety_ratio: float = 0.70,
    ephemeral_h100_enabled: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Selects the single best ready translation model given:
      - Book content profile (language pair, pages, domain)
      - Live server infra capacity (RAM / CPU / GPU)
      - Hard OOM safety ceiling (`est_ram_gb <= available_ram_gb * ram_safety_ratio`)
    Returns:
      {
        "selected_model_id": str,
        "selected_label": str,
        "reason": str,
        "notification_text": str,
        "skipped_for_ram": List[str],
        "book_summary": Dict,
        "infra": Dict,
      }
    """
    book = classify_book_content(doc_profile)
    eff_ephem = is_ephemeral_h100_configured() if ephemeral_h100_enabled is None else bool(ephemeral_h100_enabled)
    # Small jobs (<= DEFAULT_SMALL_JOB_BYPASS_MAX_PAGES when page_count was explicitly provided) run locally on Node 1 CPU
    explicit_pages = doc_profile is not None and doc_profile.get("page_count") is not None
    will_burst_h100 = eff_ephem and (not explicit_pages or book["page_count"] > SMALL_JOB_CPU_BYPASS_MAX_PAGES)
    if infra is not None:
        hw = dict(infra)
        if will_burst_h100 and not hw.get("gpu_available"):
            hw["gpu_available"] = True
            hw["gpu_kind"] = "ephemeral_h100"
            hw["gpu_vram_gb"] = 80.0
            hw["ephemeral_h100_virtual"] = True
    else:
        hw = probe_infra_capacity(ephemeral_h100_enabled=will_burst_h100)
    avail_gb = float(hw.get("available_ram_gb") or 4.0)
    gpu_ok = bool(hw.get("gpu_available"))
    gpu_vram = float(hw.get("gpu_vram_gb") or 0.0)
    max_safe_ram = avail_gb * float(ram_safety_ratio)

    by_id = {str(m["model_id"]): m for m in model_catalog}
    ready_ids = [str(m["model_id"]) for m in model_catalog if m.get("ready")]

    skipped_for_ram: List[str] = []
    safe_ready: List[str] = []
    for mid in ready_ids:
        est_ram = float(MODEL_CATALOG.get(mid, {}).get("est_ram_gb", 1.0))
        if est_ram == 0.0:
            safe_ready.append(mid)
            continue
        if gpu_ok and gpu_vram >= est_ram:
            safe_ready.append(mid)
        elif est_ram <= max_safe_ram:
            safe_ready.append(mid)
        else:
            skipped_for_ram.append(mid)

    # Priority order adapts cleanly to GPU vs CPU VPS and long-form book vs fast draft
    if gpu_ok and gpu_vram >= 10.0:
        priority = [
            "indictrans2_1b_ct2",
            "indictrans2_1b",
            "sarvam_translate",
            "do_serverless",
            "indictrans2",
            "vak_translate",
            "tiny_aya_ollama",
            "online_ai",
        ]
    else:
        # CPU-only VPS: prioritize zero-RAM DO Serverless (if Admin configured) or low-RAM INT8 / 200M IndicTrans2
        if book["is_long_book"] or book["domain"] in ("literary_book", "legal_statute"):
            priority = ["do_serverless", "indictrans2_1b_ct2", "indictrans2", "tiny_aya_ollama", "sarvam_translate", "indictrans2_1b", "vak_translate", "online_ai"]
        else:
            priority = ["indictrans2_1b_ct2", "indictrans2", "do_serverless", "tiny_aya_ollama", "sarvam_translate", "indictrans2_1b", "vak_translate", "online_ai"]

    chosen_id = next((mid for mid in priority if mid in safe_ready), None)
    if chosen_id is None:
        # Fallback: pick lightest ready model (even if tight RAM) or default `indictrans2`
        if ready_ids:
            chosen_id = min(ready_ids, key=lambda m: float(MODEL_CATALOG.get(m, {}).get("est_ram_gb", 99.0)))
        else:
            chosen_id = str(model_catalog[0]["model_id"]) if model_catalog else "indictrans2"

    chosen_meta = by_id.get(chosen_id) or {}
    chosen_label = str(chosen_meta.get("label") or MODEL_CATALOG.get(chosen_id, {}).get("name") or chosen_id)
    est_ram_chosen = float(MODEL_CATALOG.get(chosen_id, {}).get("est_ram_gb", 0.0))

    hw_desc = (
        f"{str(hw.get('gpu_kind', 'GPU')).upper()} ({gpu_vram:.1f} GB VRAM)"
        if gpu_ok
        else f"CPU-only ({avail_gb:.1f} GB free / {hw.get('total_ram_gb', 0):.1f} GB total RAM)"
    )
    pair_desc = f"{source_lang.upper()} → {target_lang.upper()}"
    reason = (
        f"Matched {book['page_count']}-page `{book['domain']}` book ({pair_desc}) on {hw_desc} "
        f"(est. runtime RAM: {est_ram_chosen:.1f} GB)."
    )
    if skipped_for_ram:
        skipped_names = ", ".join(skipped_for_ram)
        reason += f" Skipped heavier model(s) (`{skipped_names}`) to prevent OOM."

    notification_text = f"🤖 Auto-Selected **{chosen_label}** — {reason}"
    return {
        "selected_model_id": chosen_id,
        "selected_label": chosen_label,
        "est_ram_gb": est_ram_chosen,
        "reason": reason,
        "notification_text": notification_text,
        "skipped_for_ram": skipped_for_ram,
        "book_summary": book,
        "infra": hw,
    }
