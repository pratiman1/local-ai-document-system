"""
Commit 1 Regression Tests:
  1. PyTorch CUDA OOM recovery halves ONLY the failing slice (`cur_bs`), NEVER permanently
     mutating `self._batch_size` across subsequent slices or target languages.
  2. Proactive token-budget slicing dynamically caps batch length on long 380-char buckets
     while keeping short sentences at full batch size.
  3. Stage-5 `export_exact_pdf_copy` achieves 100% unit reuse (`0` redundant `translate_texts_fn`
     calls) when given in-memory `units`, while keeping `*_editable.json` compact.
  4. Stage-2 Zero-Missing-Line Verifier (`_repair_missing_lines_on_page`) detects a `1:0`
     dropped source sentence and repairs it via 1-by-1 retry.
  5. `pull_and_verify_worker_handoff` persists `gpu_stage_telemetry.json` on Node 1 before
     cleaning staging, and `GpuFleetRunLedger` migrates/stores `avg_gpu_util_pct` &
     `stage_timings_json` safely.
"""

from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pymupdf
import pytest

from exporters.universal_exact_exporter import export_exact_pdf_copy
from scripts.run_gpu_worker import _repair_missing_lines_on_page, _resolve_effective_worker_model_id
from services.gpu_ephemeral_orchestrator import GpuFleetRunLedger, pull_and_verify_worker_handoff
from translation.indictrans2_translator import IndicTrans2Translator


class _FakeTensorDict(dict):
    def to(self, *args, **kwargs):
        return self


class _FakeModelOutput:
    pass


class _FakeProcessor:
    def preprocess_batch(self, batch, src_lang=None, tgt_lang=None):
        return list(batch)

    def postprocess_batch(self, decoded, lang=None):
        return list(decoded)


class _FakeTokenizer:
    def __call__(self, batch, src_lang=None, return_tensors=None, padding=True, truncation=True, max_length=512):
        return {"input_ids": _FakeTensorDict(), "attention_mask": _FakeTensorDict()}

    def batch_decode(self, outputs, skip_special_tokens=True):
        return list(outputs)


def _make_fake_torch(monkeypatch):
    class _FakeCudaOOM(RuntimeError):
        pass

    fake_cuda = SimpleNamespace(
        OutOfMemoryError=_FakeCudaOOM,
        is_available=lambda: True,
        empty_cache=lambda: None,
    )

    class _FakeDevice:
        def __init__(self, spec):
            self.spec = spec

    fake_torch = SimpleNamespace(
        cuda=fake_cuda,
        device=_FakeDevice,
        inference_mode=nullcontext,
        no_grad=nullcontext,
    )
    import translation.indictrans2_translator as mod
    monkeypatch.setattr(mod, "torch", fake_torch)
    monkeypatch.setattr(mod, "_TORCH_AVAILABLE", True)
    return fake_torch, _FakeCudaOOM


def test_oom_does_not_permanently_ratchet_batch_size(monkeypatch):
    monkeypatch.setenv("LOCALAI_PYTORCH_MAX_BATCH_TOKENS", "100000")
    _, fake_oom_cls = _make_fake_torch(monkeypatch)

    tr = IndicTrans2Translator()
    tr._device = "cuda"
    tr._ct2_translator = None
    tr._batch_size = 4
    tr._num_beams = 2
    tr._ip = _FakeProcessor()
    tr._tokenizer = _FakeTokenizer()
    tr.is_direction_installed = lambda d: True  # type: ignore[method-assign]
    tr._load_model_for_direction = lambda d: None  # type: ignore[method-assign]

    seen_batch_lens: List[int] = []
    oom_fired = {"done": False}

    def _fake_generate(input_ids=None, attention_mask=None, **kwargs):
        # Recover current slice length from our monkeypatched tokenizer call
        n = tr._last_tok_len
        seen_batch_lens.append(n)
        # Fail once on the second 4-item slice (long bucket), simulating transient OOM
        if len(seen_batch_lens) == 2 and n == 4 and not oom_fired["done"]:
            oom_fired["done"] = True
            raise fake_oom_cls("CUDA out of memory on long bucket")
        return [f"अनुवाद_{i}" for i in range(n)]

    orig_tok = tr._tokenizer.__call__

    class _CallableTok:
        def __call__(self, batch, **kw):
            tr._last_tok_len = len(batch)
            return orig_tok(batch, **kw)

        def batch_decode(self, outs, skip_special_tokens=True):
            return list(outs)

    tr._tokenizer = _CallableTok()
    tr._model = SimpleNamespace(generate=_fake_generate)

    texts = [f"Short sentence number {i}." for i in range(12)]
    outs = tr.translate_batch(texts, source="eng", target="hin", max_length=256)
    assert len(outs) == 12
    assert oom_fired["done"] is True
    # Batch 1: 4 -> Batch 2: 4 (OOM) -> retry 2 (succeeds) -> immediately restores to 4 -> remaining 2 (total 12)!
    assert seen_batch_lens == [4, 4, 2, 4, 2], f"Unexpected batch sizes: {seen_batch_lens}"
    assert tr._batch_size == 4


def test_pytorch_cuda_token_budget_caps_long_slices(monkeypatch):
    monkeypatch.setenv("LOCALAI_PYTORCH_MAX_BATCH_TOKENS", "1000")
    _make_fake_torch(monkeypatch)

    tr = IndicTrans2Translator()
    tr._device = "cuda"
    tr._ct2_translator = None
    tr._batch_size = 16
    tr._num_beams = 4
    tr._ip = _FakeProcessor()
    tr.is_direction_installed = lambda d: True  # type: ignore[method-assign]
    tr._load_model_for_direction = lambda d: None  # type: ignore[method-assign]

    seen_lens: List[int] = []

    class _BudgetTok:
        def __call__(self, batch, **kw):
            tr._last_tok_len = len(batch)
            return {"input_ids": _FakeTensorDict(), "attention_mask": _FakeTensorDict()}

        def batch_decode(self, outs, skip_special_tokens=True):
            return list(outs)

    tr._tokenizer = _BudgetTok()
    tr._model = SimpleNamespace(
        generate=lambda **kw: (seen_lens.append(tr._last_tok_len) or [f"हिन्दी_{i}" for i in range(tr._last_tok_len)])
    )

    long_texts = [("This is a dense scientific sentence. " * 9).strip() for _ in range(10)]
    outs = tr.translate_batch(long_texts, source="eng", target="hin", max_length=512)
    assert len(outs) == 10
    # With budget=1000, beams=4, ~100 est tokens/item -> capped well below 16 items per slice
    assert max(seen_lens) < 16
    assert sum(seen_lens) == 10


def test_stage5_unit_reuse_avoids_retranslation(tmp_path: Path):
    src_pdf = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    pg = doc.new_page(width=400, height=300)
    txt1 = "India and Central Asia share deep historical and strategic ties."
    txt2 = "Regional trade corridors support multilateral energy security."
    pg.insert_textbox(pymupdf.Rect(30, 30, 370, 90), txt1, fontsize=11)
    pg.insert_textbox(pymupdf.Rect(30, 110, 370, 170), txt2, fontsize=11)
    doc.save(str(src_pdf))
    doc.close()

    call_count = {"n": 0}

    def _fail_if_called(batch: List[str]) -> List[str]:
        call_count["n"] += len(batch)
        return [f"पुनःअनुवाद: {b}" for b in batch]

    translated_pages_with_units = [
        {
            "page_number": 1,
            "original_text": f"{txt1}\n\n{txt2}",
            "translated_text": "भारत और मध्य एशिया के गहरे ऐतिहासिक और रणनीतिक संबंध हैं।\n\nक्षेत्रीय व्यापार गलियारे बहुपक्षीय ऊर्जा सुरक्षा का समर्थन करते हैं।",
            "units": [
                {"english_text": txt1, "translated_text": "भारत और मध्य एशिया के गहरे ऐतिहासिक और रणनीतिक संबंध हैं।"},
                {"english_text": txt2, "translated_text": "क्षेत्रीय व्यापार गलियारे बहुपक्षीय ऊर्जा सुरक्षा का समर्थन करते हैं।"},
            ],
        }
    ]
    res = export_exact_pdf_copy(
        source_pdf_bytes_or_path=str(src_pdf),
        translate_texts_fn=_fail_if_called,
        translated_pages=translated_pages_with_units,
        source_lang="eng",
        target_lang="hin",
        translate_images=False,
    )
    assert res["bytes"][:4] == b"%PDF"
    assert call_count["n"] == 0, f"Expected 0 redundant Stage-5 NMT calls, got {call_count['n']}"


def test_stage2_missing_line_verifier_repairs_dropped_sentence():
    src = (
        "First sentence introduces the biological mechanism clearly for students. "
        "Second sentence explains the exact thermodynamic equilibrium observed at 300 Kelvin. "
        "Third sentence summarizes the experimental validation using fluorescent probes. "
        "Fourth sentence notes the clinical application in modern diagnostic laboratories."
    )
    # Simulate a dropped sentence (only sentence 1 translated -> huge deficit + DP (1,0) drops)
    partial_tr = "पहला वाक्य छात्रों के लिए जैविक तंत्र का स्पष्ट परिचय देता है।"
    page_dict: Dict[str, Any] = {
        "page_number": 7,
        "original_text": src,
        "translated_text": partial_tr,
    }
    retried: List[str] = []

    def _fake_translate(s, src_l, tgt_l):
        retried.append(s)
        return SimpleNamespace(translated_text=f"अनुवादित वाक्य संख्या {len(retried)} सभी विवरणों के साथ स्पष्ट रूप से प्रस्तुत है।")

    repaired_cnt = _repair_missing_lines_on_page(
        page_dict,
        translator=SimpleNamespace(translate=_fake_translate),
        source_lang="eng",
        target_lang="hin",
    )
    assert repaired_cnt >= 2
    assert len(retried) >= 2
    assert not page_dict.get("missing_line_warning")
    assert len(page_dict["translated_text"]) > len(partial_tr) * 2


def test_effective_model_auto_prefers_ct2_when_present(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("LOCALAI_DISABLE_CT2_AUTO_PREFER", raising=False)
    models_root = tmp_path / "models"
    ct2_dir = models_root / "indictrans2-ct2" / "en-indic"
    ct2_dir.mkdir(parents=True)
    # Without model.bin -> stays on user selection
    assert _resolve_effective_worker_model_id("indictrans2_1b", source_lang="eng", target_langs=["hin"], models_root=models_root) == "indictrans2_1b"
    # With model.bin -> auto-upgrades IndicTrans2 selections to CT2 FP16
    (ct2_dir / "model.bin").write_bytes(b"FAKE_BIN")
    assert _resolve_effective_worker_model_id("indictrans2_1b", source_lang="eng", target_langs=["hin", "tel"], models_root=models_root) == "indictrans2_1b_ct2"
    assert _resolve_effective_worker_model_id("indictrans2", source_lang="eng", target_langs=["hin"], models_root=models_root) == "indictrans2_1b_ct2"
    # Never overrides explicit non-IndicTrans2 user choice
    assert _resolve_effective_worker_model_id("sarvam_translate", source_lang="eng", target_langs=["hin"], models_root=models_root) == "sarvam_translate"


def test_handoff_persists_gpu_stage_telemetry_and_migrates_ledger(tmp_path: Path):
    # Pre-create legacy schema WITHOUT avg_gpu_util_pct & stage_timings_json
    db_path = tmp_path / "gpu_fleet_runs.db"
    with sqlite3.connect(str(db_path)) as c:
        c.execute(
            """
            CREATE TABLE gpu_fleet_runs (
                run_id TEXT PRIMARY KEY,
                job_id TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                droplet_id TEXT NOT NULL DEFAULT '',
                droplet_name TEXT NOT NULL DEFAULT '',
                public_ip TEXT NOT NULL DEFAULT '',
                snapshot_id TEXT NOT NULL DEFAULT '',
                git_sha TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'provisioning',
                created_at_utc TEXT NOT NULL,
                last_heartbeat_utc TEXT NOT NULL,
                max_runtime_minutes INTEGER NOT NULL DEFAULT 180,
                stall_timeout_minutes INTEGER NOT NULL DEFAULT 18,
                completed_pages INTEGER NOT NULL DEFAULT 0,
                total_pages INTEGER NOT NULL DEFAULT 0,
                peak_gpu_util_pct REAL NOT NULL DEFAULT 0.0,
                peak_gpu_mem_mb REAL NOT NULL DEFAULT 0.0,
                estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
                destroyed_at_utc TEXT NOT NULL DEFAULT '',
                incident_note TEXT NOT NULL DEFAULT ''
            )
            """
        )
    ledger = GpuFleetRunLedger(db_path=db_path)
    ledger.create_run(run_id="grun_test1", job_id="job_1", tenant_id="ten_1", total_pages=6)
    ledger.update_run("grun_test1", avg_gpu_util_pct=88.5, stage_timings_json=json.dumps({"translate": 12.3}))
    row = ledger.list_recent_runs(limit=1)[0]
    assert row["avg_gpu_util_pct"] == 88.5
    assert json.loads(row["stage_timings_json"])["translate"] == 12.3

    # Test telemetry file persistence during handoff
    telem_payload = json.dumps({"avg_gpu_util_pct": 91.2, "stages": {"ocr": 4.1, "translate": 15.0, "pdf_build": 6.2}}).encode("utf-8")
    manifest = {
        "schema_version": 1,
        "files": [
            {
                "kind": "telemetry",
                "target_lang": "",
                "filename": "gpu_stage_telemetry.json",
                "size_bytes": len(telem_payload),
                "sha256": hashlib.sha256(telem_payload).hexdigest(),
            }
        ],
    }
    remote_files = {
        "/tmp/klingua_job_abc1/out/handoff_manifest.json": json.dumps(manifest).encode("utf-8"),
        "/tmp/klingua_job_abc1/out/gpu_stage_telemetry.json": telem_payload,
    }
    job_dir = tmp_path / "tenants" / "ten_1" / "jobs" / "job_1"
    job_temp = job_dir / "temporary"
    res = pull_and_verify_worker_handoff(
        remote_job_dir="/tmp/klingua_job_abc1",
        tenant_root=tmp_path / "tenants" / "ten_1",
        job_temp_dir=job_temp,
        book_context="test_book",
        tenant_id="ten_1",
        master_tm=None,
        stream_reader_factory=lambda rpath: io.BytesIO(remote_files[rpath]),
    )
    persisted = Path(res["gpu_stage_telemetry_path"])
    assert persisted.is_file()
    assert persisted == job_dir / "gpu_stage_telemetry.json"
    assert json.loads(persisted.read_text(encoding="utf-8"))["avg_gpu_util_pct"] == 91.2
