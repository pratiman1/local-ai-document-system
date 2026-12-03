"""
services/cloud_advisor.py
-------------------------
Phase 7: Deterministic, Load-Based Cloud Infrastructure Sizing Advisor for DigitalOcean.

Estimates peak RAM, vCPU, OCR/ML worker concurrency, 30-day storage, turnaround time,
bottleneck warnings, and recommended DigitalOcean deployment tier based on user workload.

100% pure-Python — zero PySide6, zero `ui/`, and zero network/cloud API calls.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List


def recommend_cloud_infra(
    *,
    concurrent_users: int = 3,
    avg_pages_per_doc: int = 20,
    docs_per_day: int = 15,
    scanned_ocr_percent: int = 30,
    target_languages_per_job: int = 1,
    use_docling_parser: bool = False,
    use_online_ai_polish: bool = False,
) -> Dict[str, Any]:
    """
    Computes a deterministic DigitalOcean infrastructure sizing recommendation
    for the Local AI Document System workload.
    """
    users = max(1, min(200, int(concurrent_users)))
    pages_doc = max(1, min(500, int(avg_pages_per_doc)))
    daily_docs = max(1, min(10000, int(docs_per_day)))
    ocr_pct = max(0, min(100, int(scanned_ocr_percent)))
    langs_per_job = max(1, min(10, int(target_languages_per_job)))
    docling_on = bool(use_docling_parser)
    online_ai_on = bool(use_online_ai_polish)

    daily_pages = daily_docs * pages_doc
    daily_translation_pages = daily_pages * langs_per_job
    daily_ocr_pages = int(round(daily_pages * (ocr_pct / 100.0)))

    # Worker concurrency sizing
    if users <= 5 and daily_translation_pages <= 600:
        ml_workers = 1
    elif users <= 20 and daily_translation_pages <= 4000:
        ml_workers = 1 if (users <= 10 and daily_translation_pages <= 2000) else 2
    else:
        ml_workers = max(2, min(8, math.ceil(users / 10)))

    ocr_weight = 0.4 + 0.6 * (ocr_pct / 100.0)
    ocr_workers = max(1, min(16, math.ceil(users * ocr_weight)))

    # Peak RAM breakdown (GB)
    ml_ram_gb = ml_workers * 3.5
    docling_ram_gb = (1.5 * min(2, max(1, math.ceil(users / 15)))) if docling_on else 0.0
    ocr_pdf_ram_gb = 0.5 + 0.25 * min(ocr_workers, 8)
    os_overhead_gb = 1.5 if (users <= 5 and daily_translation_pages <= 600) else 2.5
    peak_ram_gb = round(ml_ram_gb + docling_ram_gb + ocr_pdf_ram_gb + os_overhead_gb, 1)

    # 30-day storage sizing (GB): raw uploads + per-language exports + 1.5x safety headroom
    mb_per_page_total = 0.35 + (0.25 * langs_per_job)
    thirty_day_gb = (daily_pages * mb_per_page_total * 30.0) / 1024.0
    recommended_storage_gb = max(25, int(math.ceil(thirty_day_gb * 1.5)))

    # Estimated single-document turnaround (seconds)
    ocr_sec = (pages_doc * (ocr_pct / 100.0) * 1.2) / max(1, min(4, ocr_workers))
    trans_sec = pages_doc * langs_per_job * 0.8
    ai_sec = (pages_doc * langs_per_job * 0.9) if online_ai_on else 0.0
    export_sec = pages_doc * langs_per_job * 0.15
    est_turnaround_sec = round(max(2.0, ocr_sec + trans_sec + ai_sec + export_sec), 1)

    warnings: List[str] = []
    tips: List[str] = []

    # Tier determination (strictly monotonic with workload & peak RAM)
    is_tier_1 = (
        users <= 5
        and daily_translation_pages <= 600
        and pages_doc <= 80
        and peak_ram_gb <= 9.0
    )
    is_tier_2 = (
        not is_tier_1
        and users <= 25
        and daily_translation_pages <= 5000
        and peak_ram_gb <= 16.0
    )

    if is_tier_1:
        tier_level = 1
        tier_name = "Tier 1 — Dev / Small Team"
        recommended_vcpus = 4
        droplet_spec = "1× DigitalOcean Droplet (4 vCPU / 8 GB RAM / 160 GB NVMe) + Spaces"
        architecture = (
            "Single Droplet + Streamlit Hybrid Threads (serialized INDICTRANS2_LOCK) "
            "+ SQLite + DigitalOcean Spaces"
        )
        monthly_cost = "$48 – $65 / mo"
        if docling_on:
            warnings.append(
                "OOM Risk on 8 GB RAM: Running Docling (~1.5 GB) alongside local IndicTrans2 (~3.5 GB) "
                "plus OCR/OS overhead can exceed 8 GB under spikes. Upgrade to 16 GB RAM or disable Docling."
            )
        if ocr_pct >= 70 and pages_doc >= 50:
            warnings.append(
                "Heavy scanned OCR workload on 4 vCPUs may slow concurrent users; cap LOCALAI_OCR_MAX_WORKERS=2."
            )
        tips.append("Keep local IndicTrans2 serialized via INDICTRANS2_LOCK so concurrent users never race on RAM.")
        tips.append("Enable periodic SQLite backups to DigitalOcean Spaces.")
    elif is_tier_2:
        tier_level = 2
        tier_name = "Tier 2 — Growing Multi-User"
        recommended_vcpus = 8
        droplet_spec = "1× DigitalOcean Droplet (8 vCPU / 16 GB RAM / 320 GB NVMe) + Spaces"
        architecture = (
            "Docker Compose + FastAPI + PostgreSQL + Redis + Celery "
            "(dedicated `io_pdf_ocr` + `ml_indictrans2` solo queue) + DigitalOcean Spaces"
        )
        monthly_cost = "$96 – $150 / mo"
        if docling_on and ml_workers >= 2:
            warnings.append(
                "High RAM pressure: 2× IndicTrans2 workers + Docling approaches 16 GB RAM. "
                "Keep `ml_indictrans2` Celery queue at `--concurrency=1` per 8 GB dedicated to ML."
            )
        if pages_doc >= 150:
            warnings.append(
                "Long books (150+ pages) should run asynchronously via Celery workers with checkpoint resume."
            )
        tips.append("Split Celery queues into `io_pdf_ocr` (concurrency 2–4) and `ml_indictrans2` (concurrency 1–2).")
        tips.append("Offload uploaded inputs and published books to DigitalOcean Spaces with 30-day lifecycle rules.")
    else:
        tier_level = 3
        tier_name = "Tier 3 — High Load / Heavy Books"
        recommended_vcpus = max(16, ml_workers * 4 + ocr_workers)
        droplet_spec = (
            "API/OCR Node (8 vCPU / 16 GB RAM) + Dedicated ML Pool "
            f"({max(16, ml_workers * 4)} vCPU / {max(32, int(math.ceil(peak_ram_gb / 8.0) * 8))} GB RAM or 1× GPU Droplet) "
            "+ Managed PostgreSQL + Managed Redis + Spaces"
        )
        architecture = (
            "Separated FastAPI + OCR/PDF Worker Node + Dedicated IndicTrans2 ML Worker Pool (CPU/GPU) "
            "+ Managed PostgreSQL + Managed Redis + DigitalOcean Spaces"
        )
        monthly_cost = "$280 – $650+ / mo"
        if users >= 50:
            warnings.append(
                "High concurrency (50+ users): Consider a DigitalOcean GPU Droplet for 5–10× faster IndicTrans2 batch throughput."
            )
        if docling_on:
            warnings.append(
                "Isolate Docling parsing onto the OCR/API node so ML worker RAM remains 100% reserved for IndicTrans2."
            )
        tips.append("Autoscale the `io_pdf_ocr` worker pool independently from the `ml_indictrans2` pool.")
        tips.append("Use Managed PostgreSQL with PgBouncer connection pooling and Managed Redis for Celery broker/progress.")

    if online_ai_on:
        tips.append(
            "Online AI Polish is I/O-bound: keep `LOCALAI_ONLINE_AI_WORKERS=2` (or up to 4 on Tier 2/3) "
            "to respect provider rate limits while staying responsive."
        )
    if langs_per_job >= 4:
        warnings.append(
            f"Multi-language fan-out ({langs_per_job} targets/job): Stage 1 OCR/Parse is reused once, "
            "but IndicTrans2 compute scales linearly with target languages."
        )

    return {
        "tier_level": tier_level,
        "tier_name": tier_name,
        "architecture": architecture,
        "droplet_spec": droplet_spec,
        "estimated_monthly_usd_range": monthly_cost,
        "recommended_vcpus": recommended_vcpus,
        "recommended_ocr_workers": ocr_workers,
        "recommended_ml_workers": ml_workers,
        "peak_ram_gb": peak_ram_gb,
        "recommended_storage_gb": recommended_storage_gb,
        "daily_pages": daily_pages,
        "daily_translation_pages": daily_translation_pages,
        "daily_ocr_pages": daily_ocr_pages,
        "estimated_doc_turnaround_seconds": est_turnaround_sec,
        "bottleneck_warnings": warnings,
        "optimization_tips": tips,
    }
