"""
tests/test_phase7_h100_saturation.py
------------------------------------
Regression tests for Phase 7 (20-vCPU + H100 Saturation & Zero Double-Translation):
1. Stage-2/3 unit pre-seeding eliminates Stage-4 redundant region re-translation (`0` GPU calls).
2. Multi-core `ProcessPoolExecutor` PDF reconstruction preserves TOC, metadata, and exact Unicode parity.
3. Parallel diagram OCR + 1 single pooled GPU batch + parallel inpainting across multiple diagrams.
4. Multi-worker concurrent Step 3 Blind Human Audit preserving `is_human_locked` & ContextVars.
5. Dynamic CUDA OOM circuit breaker (auto-halves batch/token budget on HF & CTranslate2 without crashing).
6. Live H100 GPU% / VRAM / Watts telemetry in `probe_live_infra_metrics` & Ollama-only `keep_alive: -1`.
"""

from __future__ import annotations

import io
import os
import threading
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple
from unittest.mock import patch

import pymupdf
from PIL import Image, ImageDraw

from exporters.layout_math import reconstruct_pdf_deterministic
from exporters.universal_exact_exporter import (
    _translate_embedded_pdf_images_detailed,
    export_exact_pdf_copy,
)
from services.elastic_resource_scheduler import probe_live_infra_metrics
from services.human_authenticity_gate import run_blind_human_authenticity_certification
from translation.batch_optimizer import TranslationMemoryCache
from translation.indictrans2_translator import IndicTrans2Translator


def _make_multipage_pdf(n_pages: int = 6) -> bytes:
    doc = pymupdf.open()
    try:
        for i in range(1, n_pages + 1):
            p = doc.new_page(width=595, height=842)
            p.insert_text((72, 90), f"Chapter {i}: Genetic Regulation", fontsize=14)
            p.insert_text(
                (72, 140),
                f"Page {i} discusses cellular pathways and molecular stability.",
                fontsize=11,
            )
        doc.set_metadata({"title": "Phase 7 Multi-Core Test Book", "author": "Klingua AI"})
        doc.set_toc([[1, f"Chapter {i}", i] for i in range(1, n_pages + 1)])
        return doc.tobytes()
    finally:
        doc.close()


def test_stage2_units_eliminate_stage4_region_retranslation(tmp_path) -> None:
    pdf_bytes = _make_multipage_pdf(n_pages=3)
    tm_cache = TranslationMemoryCache(tmp_path / "tm_stage4.db")

    translated_pages = []
    for i in range(1, 4):
        h_hi = f"अध्याय {i}: आनुवंशिक विनियमन"
        b_hi = f"पृष्ठ {i} कोशिकीय मार्गों और आणविक स्थिरता पर चर्चा करता है।"
        translated_pages.append({
            "page_number": i,
            "original_text": f"Chapter {i}: Genetic Regulation\nPage {i} discusses cellular pathways and molecular stability.",
            "translated_text": f"{h_hi}\n\n{b_hi}",
            "units": [
                {
                    "english_text": f"Chapter {i}: Genetic Regulation",
                    "translated_text": h_hi,
                },
                {
                    "english_text": f"Page {i} discusses cellular pathways and molecular stability.",
                    "translated_text": b_hi,
                },
            ],
        })

    gpu_calls: List[List[str]] = []

    def _spy_translate(batch: List[str]) -> List[str]:
        gpu_calls.append(list(batch))
        return [f"अनुवादित: {t}" for t in batch]

    res = export_exact_pdf_copy(
        pdf_bytes,
        translate_texts_fn=_spy_translate,
        translated_pages=translated_pages,
        source_lang="eng",
        target_lang="hin",
        tenant_id="ten_phase7",
        tm_cache=tm_cache,
    )
    assert res["page_count"] == 3
    # Stage-2 units cover every page body region; only PDF bookmark TOC titles (`Chapter N`) may be translated.
    flattened_calls = [s for batch in gpu_calls for s in batch]
    body_retranslated = [
        s for s in flattened_calls
        if "Genetic Regulation" in s or "cellular pathways" in s or "molecular stability" in s
    ]
    assert body_retranslated == [], f"Expected 0 Stage-4 body region calls when Stage-2 units exist, got {body_retranslated}"
    with pymupdf.open(stream=res["bytes"], filetype="pdf") as out_doc:
        p1_txt = out_doc[0].get_text("text")
        assert "आनुवंशिक" in p1_txt or "कोशिकीय" in p1_txt


def test_parallel_pdf_reconstruction_matches_serial_and_preserves_toc(monkeypatch) -> None:
    pdf_bytes = _make_multipage_pdf(n_pages=6)
    page_layouts = []
    region_map: Dict[str, str] = {}
    for i in range(1, 7):
        r1 = f"p{i}_h"
        r2 = f"p{i}_b"
        page_layouts.append({
            "page_number": i,
            "width": 595.0,
            "height": 842.0,
            "graphics": [],
            "text_regions": [
                {"region_id": r1, "bbox": [70, 75, 480, 110], "text": f"Chapter {i}: Genetic Regulation", "font_size": 14.0, "bold": True},
                {"region_id": r2, "bbox": [70, 125, 510, 210], "text": f"Page {i} discusses cellular pathways.", "font_size": 11.0, "bold": False},
            ],
        })
        region_map[r1] = f"अध्याय {i}: आनुवंशिक विनियमन"
        region_map[r2] = f"पृष्ठ {i} कोशिकीय मार्गों और आणविक स्थिरता का विश्लेषण करता है।"

    monkeypatch.setenv("LOCALAI_PARALLEL_PDF_MIN_PAGES", "99")
    rec_serial = reconstruct_pdf_deterministic(pdf_bytes, page_layouts, region_map, target_lang="hin")
    assert rec_serial["telemetry"]["parallel_workers_used"] == 1

    monkeypatch.setenv("LOCALAI_PARALLEL_PDF_MIN_PAGES", "2")
    monkeypatch.setenv("LOCALAI_PARALLEL_PDF_WORKERS", "3")
    rec_parallel = reconstruct_pdf_deterministic(pdf_bytes, page_layouts, region_map, target_lang="hin")
    assert rec_parallel["page_count"] == 6
    assert rec_parallel["telemetry"]["parallel_workers_used"] >= 2

    with pymupdf.open(stream=rec_serial["pdf_bytes"], filetype="pdf") as s_doc, pymupdf.open(
        stream=rec_parallel["pdf_bytes"], filetype="pdf"
    ) as p_doc:
        assert len(p_doc) == 6
        assert len(p_doc.get_toc()) == 6
        assert (p_doc.metadata or {}).get("title") == "Phase 7 Multi-Core Test Book"
        for idx in range(6):
            assert s_doc[idx].get_text("text").strip() == p_doc[idx].get_text("text").strip()


def test_parallel_diagram_translation_pools_labels_into_one_gpu_batch() -> None:
    doc = pymupdf.open()
    try:
        colors = [(235, 244, 255), (240, 253, 244), (254, 249, 195)]
        for i in range(3):
            img = Image.new("RGB", (320, 140), colors[i])
            d = ImageDraw.Draw(img)
            d.rectangle([20, 30, 290, 105], outline=(30, 41, 59), width=2)
            d.text((45, 55), f"Diagram Label {i + 1}", fill=(15, 23, 42))
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            page = doc.new_page(width=595, height=842)
            page.insert_image(pymupdf.Rect(80, 120, 400, 260), stream=buf.getvalue())
        pdf_bytes = doc.tobytes()
    finally:
        doc.close()

    counter_lock = threading.Lock()
    ocr_thread_ids: set = set()
    label_seq = {"n": 0}

    def _mock_ocr_boxes(_pil_img: Image.Image, _src_lang: str) -> List[Dict[str, Any]]:
        with counter_lock:
            label_seq["n"] += 1
            idx_n = label_seq["n"]
            ocr_thread_ids.add(threading.get_ident())
        time.sleep(0.03)
        return [
            {"text": "Signal", "x0": 45.0, "y0": 50.0, "x1": 120.0, "y1": 78.0, "conf": 93.0, "block_num": 1, "par_num": 1, "line_num": 1},
            {"text": f"Stage{idx_n}", "x0": 126.0, "y0": 50.0, "x1": 220.0, "y1": 78.0, "conf": 93.0, "block_num": 1, "par_num": 1, "line_num": 1},
        ]

    gpu_batches: List[List[str]] = []

    def _pooled_gpu_translate(texts: List[str]) -> List[str]:
        gpu_batches.append(list(texts))
        return [f"संकेत चरण {i + 1}" for i, _ in enumerate(texts)]

    out_pdf, img_cnt, lbl_cnt, pages_set = _translate_embedded_pdf_images_detailed(
        pdf_bytes,
        translate_texts_fn=_pooled_gpu_translate,
        source_lang="eng",
        target_lang="hin",
        domain="general",
        tenant_id="ten_diag",
        tm_cache=None,
        ocr_boxes_fn=_mock_ocr_boxes,
    )
    assert img_cnt == 3
    assert lbl_cnt == 3
    assert pages_set == {1, 2, 3}
    assert len(gpu_batches) == 1, f"Expected 1 single pooled GPU batch across 3 diagrams, got {gpu_batches}"
    assert len(gpu_batches[0]) == 3
    assert len(out_pdf) > 100


def test_step3_blind_audit_runs_llm_workers_in_parallel_and_preserves_locks(monkeypatch) -> None:
    monkeypatch.setenv("LOCALAI_OLLAMA_PARALLEL", "6")
    pages = []
    for i in range(1, 7):
        pages.append({
            "page_number": i,
            "original_text": f"Page {i} has 42 scientists studying system stability in the region.",
            # Intentional English leaks so score < 90 even after deterministic anti-calque cleanup
            "translated_text": f"पृष्ठ {i} में 42 scientists इस region में system stability का अध्ययन करते हैं।",
            "is_human_locked": (i == 3),
        })

    seen_threads: set = set()
    t_lock = threading.Lock()

    def _concurrent_llm(_sys_p: str, user_p: str) -> str:
        with t_lock:
            seen_threads.add(threading.get_ident())
        time.sleep(0.05)
        # Extract page digit from prompt to preserve factual numbers
        for n in range(1, 7):
            if f"पृष्ठ {n} " in user_p:
                return f"पृष्ठ {n} में 42 वैज्ञानिक इस क्षेत्र में प्रणाली की स्थिरता का गहन अध्ययन करते हैं।"
        return "इस पृष्ठ में 42 वैज्ञानिक प्रणाली की स्थिरता का अध्ययन करते हैं।"

    res = run_blind_human_authenticity_certification(
        pages,
        target_lang="hin",
        auto_polish=True,
        target_score=90,
        max_llm_pages=10,
        llm_fn=_concurrent_llm,
    )
    assert len(seen_threads) >= 2, f"Expected concurrent LLM worker threads, saw {seen_threads}"
    # Human-locked page 3 must remain strictly untouched
    assert "scientists" in res["updated_pages"][2]["translated_text"]
    # Unlocked pages must be polished into clean Hindi
    assert "वैज्ञानिक" in res["updated_pages"][0]["translated_text"]
    assert res["polished_pages"] >= 4


def test_cuda_oom_circuit_breaker_recovers_ct2_and_hf_batches() -> None:
    tr = IndicTrans2Translator.__new__(IndicTrans2Translator)
    tr._device = "cuda"
    tr._batch_size = 8
    tr._num_beams = 4
    tr._infer_lock = threading.RLock()
    tr._ip = SimpleNamespace(
        preprocess_batch=lambda items, src_lang, tgt_lang: list(items),
        postprocess_batch=lambda items, lang: list(items),
    )

    class _FakeTok:
        src_decoder = {1: "▁hello", 2: "▁world"}
        unk_token = "<unk>"

        def __call__(self, item: Any, **kwargs: Any) -> Any:
            if isinstance(item, list):
                import torch
                return {"input_ids": torch.ones((len(item), 3), dtype=torch.long)}
            return {"input_ids": [1, 2]}

        def convert_tokens_to_string(self, toks: List[str]) -> str:
            return " ".join(toks).replace("▁", "").strip()

        def batch_decode(self, outputs: Any, skip_special_tokens: bool = True) -> List[str]:
            return ["नमस्ते दुनिया" for _ in range(len(outputs))]

    class _FakeCT2:
        def __init__(self) -> None:
            self.calls = 0

        def translate_batch(self, tok_slice: List[List[str]], **kw: Any) -> List[Any]:
            self.calls += 1
            if len(tok_slice) > 2:
                raise RuntimeError("CUDA failed with error out of memory")
            return [SimpleNamespace(hypotheses=[["▁नमस्ते", "▁दुनिया"]]) for _ in tok_slice]

    tr._tokenizer = _FakeTok()
    tr._ct2_translator = _FakeCT2()
    tr._model = None

    with patch.object(tr, "is_direction_installed", return_value=True), patch.object(
        tr, "_load_model_for_direction", return_value=None
    ):
        inputs = [f"Sentence number {i} for OOM circuit breaker." for i in range(6)]
        outs = tr.translate_batch(inputs, source="eng", target="hin")
        assert len(outs) == 6
        assert all("नमस्ते" in o.translated_text for o in outs)
        assert tr._ct2_translator.calls >= 4


def test_live_h100_gpu_telemetry_and_ollama_only_keep_alive(tmp_path, monkeypatch) -> None:
    # Provider-routing test, not attribution: allow a paid call with no signed-in user in server mode.
    monkeypatch.setenv("LOCALAI_ALLOW_UNATTRIBUTED_AI", "1")
    fake_hp = {
        "device": "cuda",
        "cuda_available": True,
        "gpu_name": "NVIDIA H100 80GB HBM3",
        "vram_total_gb": 80.0,
        "recommended_batch_size": 128,
    }
    fake_smi = {
        "gpu_util_pct": 87.5,
        "mem_util_pct": 42.0,
        "vram_used_mib": 18432.0,
        "power_w": 312.0,
    }
    with patch("services.hardware_accelerator.detect_hardware_profile", return_value=fake_hp), patch(
        "services.gpu_stage_profiler._default_query_nvidia_smi", return_value=fake_smi
    ):
        m = probe_live_infra_metrics()
        assert m["cuda_available"] is True
        assert m["gpu_name"] == "NVIDIA H100 80GB HBM3"
        assert m["gpu_util_pct"] == 87.5
        assert m["vram_used_gb"] == 18.0
        assert m["vram_total_gb"] == 80.0
        assert m["gpu_power_w"] == 312.0

    # Verify `keep_alive: -1` is sent ONLY on local Ollama payloads, never on cloud OpenAI/DO
    from services.admin_vault import AdminCredentialVault
    from services.runtime_secrets import RuntimeSecretsService

    vault = AdminCredentialVault(
        db_path=tmp_path / "vault_ka.db",
        master_key_path=tmp_path / "vault.master.key",
    )
    actor = SimpleNamespace(user_id="admin1", username="admin", role="admin", tenant_id="default")
    rts = RuntimeSecretsService(vault=vault)
    rts.save_credential(actor, key_name="ollama_host_url", value="http://127.0.0.1:11434", is_enabled=True)
    rts.save_credential(actor, key_name="openai_api_key", value="sk-test-openai-key-123456", is_enabled=True)

    captured_payloads: Dict[str, Dict[str, Any]] = {}

    def _fake_transport(url: str, _headers: Dict[str, str], payload: Dict[str, Any]) -> str:
        if "11434" in url:
            captured_payloads["ollama"] = dict(payload)
            return ""  # Force fallback to openai so we inspect both payloads in one call!
        captured_payloads["openai"] = dict(payload)
        return "Polished output"

    res = rts.call_active_ai_polisher(
        system_prompt="Sys",
        user_prompt="Usr",
        prefer_do_inference=False,
        transport_fn=_fake_transport,
    )
    assert res["provider"] == "openai"
    assert captured_payloads["ollama"].get("keep_alive") == -1
    assert "keep_alive" not in captured_payloads["openai"]


def test_asia_kolkata_ist_timestamp_formatting(monkeypatch) -> None:
    from services.book_library_spotlight import format_human_timestamp, format_iso_timestamp_ist

    monkeypatch.setenv("LOCALAI_DISPLAY_TZ", "Asia/Kolkata")
    # 07:25:31 UTC == 12:55 PM IST (+05:30)
    out = format_iso_timestamp_ist("2026-12-19T07:25:31+00:00")
    assert "19 Dec 2026" in out
    assert "12:55 PM" in out
    assert "IST" in out

    # Unix epoch 1797665131 -> 2026-12-19 07:25:31 UTC -> 12:55 PM IST
    ts_res = format_human_timestamp(1797665131.0, now_ts=1797665191.0)
    assert "12:55 PM" in ts_res["date_time"]
    assert "IST" in ts_res["date_time"]


def test_post_release_exact_docx_skips_redundant_llm_and_do_picker_skips_embeddings(tmp_path) -> None:
    from services.admin_vault import AdminCredentialVault
    from services.background_job_runner import BackgroundJobRunner
    from services.durable_job_store import DurableJobStore
    from services.indic_model_orchestrator import run_indic_core_refinement_pass
    from services.runtime_secrets import RuntimeSecretsService

    # 1. `skip_llm=True` on already-released exact .docx/.pdf unloads RAM & certifies in <0.5s with 0 LLM calls
    class _SpyMgr:
        active_model_id = "indictrans2"
        unloaded = False

        def unload_active_model(self) -> None:
            self.unloaded = True
            self.active_model_id = None

    llm_calls = []

    def _forbidden_llm(_payload: Any) -> str:
        llm_calls.append(1)
        return "should never be called"

    exact_bundle = {
        "target_lang": "tel",
        "source_lang": "eng",
        "pages": [
            {
                "page_number": 1,
                "original_text": "Biographical Encyclopaedia of Social Workers.",
                "translated_text": "సామాజిక కార్యకర్తల జీవిత చరిత్ర విజ్ఞాన సర్వస్వం.",
            }
        ],
        "exact_copy_artifact": {
            "filename": "book_tel.docx",
            "bytes": b"PK\x03\x04fake-docx-bytes",
            "mime": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "format_ext": ".docx",
            "preserved_original_format": True,
        },
    }
    mgr = _SpyMgr()
    r_out = run_indic_core_refinement_pass(
        exact_bundle,
        model_mgr=mgr,
        skip_llm=True,
        transport_fn=_forbidden_llm,
    )
    assert mgr.unloaded is True
    assert len(llm_calls) == 0
    assert r_out["llm_refined_pages"] == 0
    assert exact_bundle["step_human_polished"] is True

    # Verify BackgroundJobRunner monotonic progress (99.5% never drops back to 85-96%) and immediate completion
    d_store = DurableJobStore(db_path=tmp_path / "dur.db", artifacts_root=tmp_path / "dur_arts")
    runner = BackgroundJobRunner(store_dir=tmp_path / "pq", durable_store=d_store)
    observed_fractions: List[float] = []

    def _fake_runner_fn(event_cb: Any, **_kw: Any) -> Dict[str, Any]:
        from web_app import PipelineProgressEvent

        event_cb(
            PipelineProgressEvent(
                kind="progress",
                fraction=0.995,
                message="Telugu book released to Book Library (0.6 MB)",
                stage_num=5,
                completed_pages=1,
                total_pages=1,
            )
        )
        return {"languages": {"tel": dict(exact_bundle)}}

    jid = runner.start_job(
        tenant_id="ten_docx_fast",
        user_id="usr_1",
        original_filename="Social_Workers.docx",
        source_lang="eng",
        target_langs=["tel"],
        runner_fn=_fake_runner_fn,
        runner_kwargs={},
        enable_core_indic_refinement=True,
    )
    for _ in range(60):
        st = runner.get_job("ten_docx_fast", jid, user_id="usr_1")
        assert st is not None
        observed_fractions.append(float(st["fraction"]))
        if st["status"] in ("completed", "failed"):
            break
        time.sleep(0.03)
    final_st = runner.get_job("ten_docx_fast", jid, user_id="usr_1")
    assert final_st is not None and final_st["status"] == "completed"
    assert all(f >= 0.995 or f == 0.0 for f in observed_fractions)

    # 2. DO Serverless Inference model picker must skip `all-mini-lm-l6-v2` / `bge-m3` / `qwen3-embedding`
    vault = AdminCredentialVault(
        db_path=tmp_path / "vault_do.db",
        master_key_path=tmp_path / "vault_do.key",
    )
    actor = SimpleNamespace(user_id="admin1", username="admin", role="admin", tenant_id="default")
    rts = RuntimeSecretsService(vault=vault)
    rts.save_credential(actor, key_name="do_model_access_key", value="do-test-key", is_enabled=True)
    # Simulate stale embedding model previously saved as polish_model
    rts.save_credential(actor, key_name="do_polish_model", value="all-mini-lm-l6-v2", is_enabled=True)
    do_models_alpha = [
        "all-mini-lm-l6-v2",
        "bge-m3",
        "qwen3-embedding-0.6b",
        "qwen3-tts-voicedesign",
        "qwen3.8-max",
        "stable-diffusion-3.5-large",
    ]
    import json as _json

    tres = rts.test_do_inference_connection(
        actor,
        transport_fn=lambda _u, _h: (200, _json.dumps({"data": [{"id": m} for m in do_models_alpha]})),
    )
    assert tres["ok"] is True
    cfg = rts.get_do_inference_config()
    assert cfg["polish_model"] == "qwen3.8-max"
    assert cfg["legal_model"] == "qwen3.8-max"


def test_studio_smart_skip_clean_pages_and_hydrated_5_of_5_status(tmp_path) -> None:
    from services.local_ai_formatter import (
        compute_book_quality_scorecard,
        run_complete_book_ai_pipeline,
    )
    from web_app import normalize_hydrated_multi_bundle

    # 1. Build 10 pages: 8 clean publication-grade Hindi pages (>=92) + 2 defective pages with English leaks
    pages = []
    for i in range(1, 11):
        if i in (3, 7):
            pages.append({
                "page_number": i,
                "original_text": f"In {1950 + i}, 14 social workers established village schools across the district.",
                "translated_text": f"वर्ष {1950 + i} में यह ध्यान दिया जाना चाहिए कि 14 social workers ने district में village schools खोले।",
            })
        else:
            pages.append({
                "page_number": i,
                "original_text": f"In {1950 + i}, fourteen scholars established rural schools across the region.",
                "translated_text": f"वर्ष {1950 + i} में चौदह विद्वानों ने पूरे क्षेत्र में ग्रामीण विद्यालय स्थापित किए। इस पहल से शिक्षा का व्यापक प्रसार हुआ।",
            })

    bundle = {"source_lang": "eng", "target_lang": "hin", "pages": pages}
    llm_calls: List[str] = []
    progress_events: List[Tuple[float, str]] = []
    c_lock = threading.Lock()

    def _mock_llm(req: Dict[str, Any]) -> str:
        msg = req["messages"][-1]["content"]
        with c_lock:
            llm_calls.append(msg)
        for yr in (1953, 1957):
            if str(yr) in msg:
                return f"वर्ष {yr} में 14 सामाजिक कार्यकर्ताओं ने ज़िले भर में ग्रामीण विद्यालय स्थापित किए।"
        return msg

    res = run_complete_book_ai_pipeline(
        bundle,
        unified_single_pass=True,
        skip_clean_pages=True,
        clean_score_threshold=92.0,
        progress_cb=lambda f, m: progress_events.append((float(f), str(m))),
        transport_fn=_mock_llm,
    )
    # Only the 2 defective pages should invoke the LLM (80% GPU savings on 10 pages!)
    assert len(llm_calls) == 2, f"Expected only 2 flagged pages sent to LLM, got {len(llm_calls)}"
    assert res["step1_translation"]["llm_pages"] == 2
    assert any(0.05 < f < 0.76 for f, _ in progress_events), f"Expected live intermediate progress events, got {progress_events}"
    assert "सामाजिक कार्यकर्ताओं" in bundle["pages"][2]["translated_text"]

    # 2. Hydrated completed book with exact_copy_artifact must open at 5/5 (never falsely '1/5 Locked')
    exact_docx = tmp_path / "hin" / "book_hin.docx"
    exact_docx.parent.mkdir(parents=True, exist_ok=True)
    exact_docx.write_bytes(b"PK\x03\x04valid-docx")
    hyd = normalize_hydrated_multi_bundle(
        original_filename="Social_Workers.docx",
        source_lang="eng",
        languages={
            "hin": {
                "pages": [{"page_number": 1, "original_text": "Hello", "translated_text": "नमस्ते।"}],
                "exact_copy_artifact": {
                    "path": str(exact_docx),
                    "filename": "book_hin.docx",
                    "mime": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    "format_ext": ".docx",
                },
            }
        },
    )
    sc = compute_book_quality_scorecard(hyd["languages"]["hin"])
    assert all(sc["steps_done"].values()), f"Expected all 5 steps marked done for saved deliverable, got {sc}"
    assert sc["next_step_key"] == "done"



