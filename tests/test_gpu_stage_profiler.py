"""
tests/test_gpu_stage_profiler.py
--------------------------------
Unit tests for Phase 0 per-stage wall-clock & `nvidia-smi` GPU telemetry profiler.
Verifies:
  1. `parse_nvidia_smi_csv_line` handles normal & `[N/A]` fields safely.
  2. `switch_stage` + nested `active_profiler_stage("retries")` compute non-overlapping
     exclusive stage durations while attributing GPU samples to the active stage.
  3. `write_to_job_log` writes `gpu_stage_profile.json` and `gpu_stage_profile.txt`
     into the tenant job's `StorageManager` audit folder cleanly.
"""

from __future__ import annotations

import json
from pathlib import Path

from services.gpu_stage_profiler import (
    GpuStageProfiler,
    active_profiler_stage,
    parse_nvidia_smi_csv_line,
    record_profiler_counter,
)
from services.storage_manager import StorageManager
from services.tenant_context import TenantJobContext


def test_parse_nvidia_smi_csv_line_normal_and_na():
    parsed = parse_nvidia_smi_csv_line(" 94 , 41 , 15320 , 312.5 ")
    assert parsed == {
        "gpu_util_pct": 94.0,
        "mem_util_pct": 41.0,
        "vram_used_mib": 15320.0,
        "power_w": 312.5,
    }
    parsed_na = parse_nvidia_smi_csv_line("12, 5, 518, [N/A]")
    assert parsed_na == {
        "gpu_util_pct": 12.0,
        "mem_util_pct": 5.0,
        "vram_used_mib": 518.0,
        "power_w": 0.0,
    }
    assert parse_nvidia_smi_csv_line("") is None
    assert parse_nvidia_smi_csv_line("malformed") is None


def test_nested_retries_stage_deducts_exclusive_time_and_tracks_counters(tmp_path: Path):
    fake_now = [100.0]

    def _clock() -> float:
        return fake_now[0]

    readings = [
        {"gpu_util_pct": 2.0, "mem_util_pct": 1.0, "vram_used_mib": 518.0, "power_w": 74.0},
        {"gpu_util_pct": 68.0, "mem_util_pct": 25.0, "vram_used_mib": 4200.0, "power_w": 260.0},
        {"gpu_util_pct": 15.0, "mem_util_pct": 8.0, "vram_used_mib": 4250.0, "power_w": 130.0},
        {"gpu_util_pct": 92.0, "mem_util_pct": 48.0, "vram_used_mib": 16200.0, "power_w": 390.0},
    ]
    r_idx = [0]

    def _sampler():
        item = readings[min(r_idx[0], len(readings) - 1)]
        r_idx[0] += 1
        return dict(item)

    prof = GpuStageProfiler(
        job_id="job_test_prof_1",
        sample_interval_s=10.0,  # disable background race during deterministic clock steps
        smi_sampler_fn=_sampler,
        clock_fn=_clock,
    )
    prof.start()
    prof.switch_stage("ocr")
    fake_now[0] += 3.0
    prof._collect_one_sample()

    prof.switch_stage("translate")
    fake_now[0] += 10.0
    prof._collect_one_sample()
    record_profiler_counter("stage2_primary_gpu_calls", 5)

    # Nested retry inside translate should NOT double-count into translate's exclusive wall_seconds
    with active_profiler_stage("retries"):
        record_profiler_counter("retry_gpu_calls", 2)
        fake_now[0] += 4.0
        prof._collect_one_sample()

    fake_now[0] += 6.0  # more translate time -> total exclusive translate = 16.0s, inclusive = 20.0s

    prof.switch_stage("polish")
    fake_now[0] += 8.0
    prof._collect_one_sample()

    prof.switch_stage("pdf_build")
    fake_now[0] += 5.0
    with active_profiler_stage("retries"):
        record_profiler_counter("retry_gpu_calls", 1)
        fake_now[0] += 2.0

    rep = prof.stop()
    assert rep["total_wall_seconds"] == 38.0
    assert rep["stages"]["ocr"]["wall_seconds"] == 3.0
    assert rep["stages"]["translate"]["wall_seconds"] == 16.0
    assert rep["stages"]["translate"]["inclusive_seconds"] == 20.0
    assert rep["stages"]["retries"]["wall_seconds"] == 6.0
    assert rep["stages"]["polish"]["wall_seconds"] == 8.0
    assert rep["stages"]["pdf_build"]["wall_seconds"] == 5.0
    assert rep["stages"]["pdf_build"]["inclusive_seconds"] == 7.0
    assert rep["counters"]["stage2_primary_gpu_calls"] == 5
    assert rep["counters"]["retry_gpu_calls"] == 3

    # Verify job log persistence via StorageManager with verified AuthDatabase context
    from services.auth_db import AuthDatabase

    sm = StorageManager(base_dir=tmp_path / "storage")
    adb = AuthDatabase(tmp_path / "auth.db")
    u = adb.register_user(
        username="prof_u",
        email="prof@example.com",
        password="StrongPass123!Aa",
        full_name="Prof User",
    )
    ctx = adb.mint_verified_context_for_session(adb.create_session(u)).with_job("job_test_prof_1")
    out_json = prof.write_to_job_log(storage_manager=sm, ctx=ctx)
    assert out_json is not None and out_json.is_file()
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["job_id"] == "job_test_prof_1"
    txt_file = out_json.parent / "gpu_stage_profile.txt"
    assert txt_file.is_file()
    assert "GPU & Stage Telemetry" in txt_file.read_text(encoding="utf-8")


def test_benchmark_slice_pdf_pages_lossless(tmp_path: Path):
    import pymupdf

    from tools.benchmark_h100_pipeline import _slice_pdf_pages

    src = tmp_path / "src5.pdf"
    doc = pymupdf.open()
    for i in range(1, 6):
        pg = doc.new_page()
        pg.insert_text((72, 72), f"Page {i} genetic analysis content")
    doc.save(str(src))
    doc.close()

    out_slice = tmp_path / "slice2.pdf"
    sel = _slice_pdf_pages(src, "2-4", out_slice)
    assert sel == [2, 3, 4]
    with pymupdf.open(str(out_slice)) as d_out:
        assert len(d_out) == 3
        assert "Page 2" in d_out[0].get_text()


def test_run_benchmark_end_to_end_with_verified_auth_context(tmp_path: Path, monkeypatch):
    import pymupdf

    import web_app
    from tools.benchmark_h100_pipeline import run_benchmark
    from translation.base_translator import TranslationOutput, Translator

    class _StubTranslator(Translator):
        _device_str = "cpu"
        _active_backend = "stub"
        _batch_size = 4
        _num_beams = 2

        def get_name(self) -> str:
            return "stub"

        def is_available(self) -> bool:
            return True

        def is_pair_supported(self, source: str, target: str) -> bool:
            return True

        def supported_pairs(self):
            return [("eng", "hin")]

        def get_installation_instructions(self, pair=None) -> str:
            return ""

        def translate(self, text: str, source: str, target: str, **kwargs) -> TranslationOutput:
            return TranslationOutput(
                translated_text=f"कोशिका आनुवंशिक विश्लेषण {text}",
                source_language=source,
                target_language=target,
            )

        def translate_batch(self, texts, source: str, target: str, **kwargs):
            return [self.translate(t, source, target) for t in texts]

    monkeypatch.setenv("LOCALAI_EXECUTION_MODE", "server")
    monkeypatch.setattr(web_app, "_resolve_selected_translator", lambda *a, **kw: _StubTranslator())

    src_pdf = tmp_path / "mini.pdf"
    doc = pymupdf.open()
    for i in range(1, 3):
        pg = doc.new_page()
        pg.insert_text((72, 72), f"Chapter {i}. Genetic analysis studies chromosomes and cells.")
    doc.save(str(src_pdf))
    doc.close()

    out_json = tmp_path / "bench_out.json"
    out_pdf = tmp_path / "bench_out.pdf"
    rep = run_benchmark(
        pdf_path=src_pdf,
        slice_out=tmp_path / "slice.pdf",
        pages_spec="1-2",
        source_lang="eng",
        target_lang="hin",
        model_id_override="indictrans2",
        literary_polish_mode="off",
        quality_mode="balanced_1b",
        speed_mode="balanced",
        translate_images=False,
        out_json=out_json,
        out_pdf=out_pdf,
    )
    assert out_json.is_file()
    assert out_pdf.is_file()
    assert rep["page_count"] == 2
    assert "stages" in rep["gpu_stage_telemetry"]
    assert set(rep["gpu_stage_telemetry"]["stages"].keys()) >= {
        "ocr",
        "translate",
        "retries",
        "polish",
        "pdf_build",
    }


def test_phase2_multipage_window_batching_reduces_calls_and_matches_output(tmp_path: Path, monkeypatch):
    from services.auth_db import AuthDatabase
    from translation.base_translator import TranslationOutput, Translator
    from translation.translation_pipeline import resolve_pipeline_batch_size, run_translation_job

    class _RecordingTranslator(Translator):
        def __init__(self, bs: int) -> None:
            self._batch_size = bs
            self.batch_call_sizes = []

        def get_name(self) -> str:
            return "rec_stub"

        def is_available(self) -> bool:
            return True

        def is_pair_supported(self, source: str, target: str) -> bool:
            return True

        def supported_pairs(self):
            return [("eng", "hin")]

        def get_installation_instructions(self, pair=None) -> str:
            return ""

        def translate(self, text: str, source: str, target: str, **kwargs) -> TranslationOutput:
            import re as _re
            placeholders = " ".join(_re.findall(r"⟦#\d+#⟧|__TERM_\d+__", text or ""))
            return TranslationOutput(
                translated_text=f"कोशिका आनुवंशिक अनुक्रम विश्लेषण प्रयोग सारांश {placeholders}".strip() + "।",
                source_language=source,
                target_language=target,
            )

        def translate_batch(self, texts, source: str, target: str, **kwargs):
            self.batch_call_sizes.append(len(texts))
            return [self.translate(t, source, target) for t in texts]

    def _make_pages():
        return [
            {
                "page_number": p,
                "text": f"Section {p}. Chromosomes carry DNA across cells. Page {p} summary.",
                "units": [
                    {
                        "unit_id": f"p{p}_u0",
                        "block_type": "heading",
                        "english_text": f"Section {p} Overview",
                        "is_translatable": True,
                    },
                    {
                        "unit_id": f"p{p}_u1",
                        "block_type": "paragraph",
                        "english_text": f"Chromosomes carry DNA across dividing cells in experiment {p}.",
                        "is_translatable": True,
                    },
                ],
            }
            for p in range(1, 13)
        ]

    adb = AuthDatabase(tmp_path / "auth_p2.db")
    u = adb.register_user(
        username="p2_u",
        email="p2@example.com",
        password="StrongPass123!Aa",
        full_name="Phase2 User",
    )
    ctx_a = adb.mint_verified_context_for_session(adb.create_session(u)).with_job("job_p2_old")
    ctx_b = adb.mint_verified_context_for_session(adb.create_session(u)).with_job("job_p2_new")

    # 1. Old serial 1-page / batch_size=4 baseline
    monkeypatch.setenv("LOCALAI_INDICTRANS_BATCH_SIZE", "4")
    monkeypatch.setenv("LOCALAI_TRANSLATION_PAGE_WINDOW", "1")
    tr_old = _RecordingTranslator(bs=4)
    res_old = run_translation_job(
        _make_pages(),
        "eng",
        "hin",
        translator=tr_old,
        resume_from_recovery=False,
        tenant_context=ctx_a,
        storage_manager=StorageManager(base_dir=tmp_path / "st_old"),
    )

    # 2. Phase 2 20-page window + batch_size=64
    monkeypatch.setenv("LOCALAI_INDICTRANS_BATCH_SIZE", "64")
    monkeypatch.setenv("LOCALAI_TRANSLATION_PAGE_WINDOW", "20")
    tr_new = _RecordingTranslator(bs=64)
    assert resolve_pipeline_batch_size(tr_new) == 64
    res_new = run_translation_job(
        _make_pages(),
        "eng",
        "hin",
        translator=tr_new,
        resume_from_recovery=False,
        tenant_context=ctx_b,
        storage_manager=StorageManager(base_dir=tmp_path / "st_new"),
    )

    # 12 pages * 2 units -> ONE single window GPU batch call (with masked "Section N" dedup!) instead of 12+ calls!
    assert len(tr_old.batch_call_sizes) >= 12
    assert len(tr_new.batch_call_sizes) == 1
    assert tr_new.batch_call_sizes[0] >= 12
    assert [p["translated_text"] for p in res_new["translated_pages"]] == [
        p["translated_text"] for p in res_old["translated_pages"]
    ]


def test_exact_exporter_text_by_page_never_overwrites_last_translated_region():
    import pymupdf

    from exporters.universal_exact_exporter import export_exact_pdf_copy

    doc = pymupdf.open()
    pg = doc.new_page(width=595, height=842)
    pg.insert_textbox(pymupdf.Rect(50, 50, 500, 120), "Chapter 4. Recombinant DNA Technology")
    pg.insert_textbox(pymupdf.Rect(50, 700, 500, 760), "Index 271")
    pdf_bytes = doc.tobytes()
    doc.close()

    # Pass a multi-paragraph `translated_pages` (`len(paras) > len(regs)`) alongside live `translate_texts_fn`:
    # previously `region_map[last_id]` was overwritten with all trailing `paras`, duplicating DNA!
    res = export_exact_pdf_copy(
        pdf_bytes,
        translate_texts_fn=lambda batch: [
            "अध्याय 4. पुनः संयोजक DNA प्रौद्योगिकी" if "DNA" in t else "सूचकांक 271"
            for t in batch
        ],
        translated_pages=[
            {
                "page_number": 1,
                "translated_text": "पैरा 1 DNA\n\nपैरा 2 DNA\n\nपैरा 3 अतिरिक्त DNA\n\nपैरा 4 सूचकांक 271",
            }
        ],
        source_lang="eng",
        target_lang="hin",
        translate_images=False,
    )
    with pymupdf.open(stream=res["bytes"], filetype="pdf") as out_doc:
        txt = out_doc[0].get_text("text")
    # PR #73 preserves every translated paragraph (never drops trailing paragraphs) without overwriting earlier ones.
    assert "पैरा 1 DNA" in txt
    assert "पैरा 2 DNA" in txt
    assert "पैरा 3 अतिरिक्त DNA" in txt
    assert "पैरा 4 सूचकांक 271" in txt


def test_hindi_rules_repairs_1b_halant_and_base_analogue_spellings():
    from translation.hindi_rules import apply_pre_editor_hindi_rules

    src = "Analogs such as 3-MI, 6-MI, 6-MAP, pyrrolo-dC bind tRNA and mRNA."
    hi_in = "जैसे 3-MI, 6-एम, 6. एम। ए। पि., पायरोलो-dC टी। आर्। एन। ए। और एम। आर्। एन। ए। से जुड़ते हैं।"
    repaired = apply_pre_editor_hindi_rules(src, hi_in, 40, target_lang="hin", domain_profile="general")
    assert "6-MI" in repaired
    assert "6-MAP" in repaired
    assert "pyrrolo-dC" in repaired
    assert "tRNA" in repaired
    assert "mRNA" in repaired
    assert "पायरोलो" not in repaired
    assert "आर्।" not in repaired


def test_phase3_batched_retries_consolidate_to_one_call_per_category():
    from exporters.universal_exact_exporter import _translate_unique_texts

    calls = []

    def _fake_batch_fn(batch):
        calls.append(list(batch))
        call_no = len(calls)
        outs = []
        for s in batch:
            if call_no == 1:
                # Primary pass: trigger placeholder corruption on items with ⟦#, truncation on "Long study",
                # and leftover English words ("Therefore", "solution") on "Normal item"
                if "⟦#" in s:
                    outs.append("कोशिका विश्लेषण ID1> # टूटा")
                elif "Long study" in s:
                    outs.append("छोटा...")
                else:
                    outs.append("Therefore यह कोशिका solution का विश्लेषण है।")
            elif s in ("Therefore", "solution"):
                outs.append("इसलिए" if s == "Therefore" else "विलयन")
            else:
                outs.append("यह कोशिका जीवविज्ञान में आनुवंशिक अनुक्रम और अणुओं का पूर्ण सटीक हिन्दी अनुवाद है।")
        return outs

    inputs = [
        f"Experiment {i} measures 75% yield in ATP synthesis." for i in range(1, 5)
    ] + [
        f"Long study {i} examines chromosome dynamics across dividing eukaryotic tissues in detail." for i in range(1, 5)
    ] + [
        f"Normal item {i} describes cellular metabolism." for i in range(1, 5)
    ]

    out = _translate_unique_texts(
        inputs,
        _fake_batch_fn,
        source_lang="eng",
        target_lang="hin",
        batch_size=64,
    )
    assert len(out) == 12
    # 1 primary + 1 batched placeholder retry + 1 unmasked placeholder fallback + 1 batched completeness retry + 1 deduplicated leftover-English call = 5 calls (NOT 13+)
    assert len(calls) == 5
    assert all("ID1>" not in r for r in out)
    assert all(not r.endswith("...") for r in out)
    assert all("Therefore" not in r and "solution" not in r for r in out)


def test_phase4_ct2_cuda_token_batching_and_single_translate_path(tmp_path: Path):
    from types import SimpleNamespace

    from translation.indictrans2_translator import IndicTrans2Translator

    en_dir = tmp_path / "en-indic"
    en_dir.mkdir(parents=True)
    (en_dir / "model.bin").write_bytes(b"fake_ct2_fp16")
    (en_dir / "config.json").write_text("{}", encoding="utf-8")

    tr = IndicTrans2Translator(models_root=tmp_path)
    captured = []

    class _FakeCT2Cuda:
        def translate_batch(self, source_tokens, **kwargs):
            captured.append((source_tokens, dict(kwargs)))
            return [SimpleNamespace(hypotheses=[["<s>", "▁कोशिका", "▁विश्लेषण", "।", "</s>"]]) for _ in source_tokens]

    class _FakeIndicTok:
        unk_token = "<unk>"
        src_decoder = {0: "<s>", 1: "<pad>", 2: "</s>", 10: "eng_Latn", 11: "hin_Deva", 12: "▁Cell"}
        switched_input = 0

        def _switch_to_input_mode(self):
            self.switched_input += 1

        def __call__(self, text, src_lang="", truncation=True, max_length=512):
            return {"input_ids": [10, 11, 12, 2]}

        def convert_tokens_to_string(self, toks):
            return "".join(toks).replace("▁", " ").strip()

    class _FakeIP:
        def preprocess_batch(self, texts, src_lang, tgt_lang):
            return list(texts)

        def postprocess_batch(self, texts, lang):
            return list(texts)

    tr._current_direction = "en-indic"
    tr._device = "cuda"
    tr._ct2_translator = _FakeCT2Cuda()
    tr._tokenizer = _FakeIndicTok()
    tr._ip = _FakeIP()
    tr._model = None  # Pure CT2 directory has no PyTorch _model loaded!
    tr.configure_decoding(num_beams=4, batch_size=64)

    # 1. Batch of 120 sentences on CUDA CT2 runs in ONE 8192-token C++ batch call (not split at 64!)
    outs = tr.translate_batch(["Cell study."] * 120, source="eng", target="hin")
    assert len(outs) == 120
    assert len(captured) == 1
    toks_in, kw = captured[0]
    assert toks_in[0] == ["eng_Latn", "hin_Deva", "▁Cell", "</s>"]
    assert kw["batch_type"] == "tokens"
    assert kw["max_batch_size"] == 8192
    assert "callback" not in kw
    assert outs[0].translated_text == "कोशिका विश्लेषण।"

    # 2. Single-sentence `translate()` ALSO routes through CT2 cleanly when `self._model is None`
    single_out = tr.translate("Cell study.", source="eng", target="hin")
    assert single_out.translated_text == "कोशिका विश्लेषण।"


def test_phase4_ct2_converter_preserves_ct2_config_and_skips_unpopulated_dirs(tmp_path: Path):
    from tools.convert_indictrans2_ct2 import convert_all_directions, copy_tokenizer_and_config_assets

    src_dir = tmp_path / "src_hf" / "en-indic"
    src_dir.mkdir(parents=True)
    (src_dir / "config.json").write_text('{"model_type": "IndicTrans", "prefix": null}', encoding="utf-8")
    (src_dir / "tokenizer_config.json").write_text('{"tokenizer_class": "IndicTransTokenizer"}', encoding="utf-8")
    (src_dir / "model.safetensors").write_bytes(b"huge_weights")

    dst_dir = tmp_path / "dst_ct2" / "en-indic"
    dst_dir.mkdir(parents=True)
    ct2_cfg = '{"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>", "decoder_start_token": "</s>"}'
    (dst_dir / "config.json").write_text(ct2_cfg, encoding="utf-8")
    (dst_dir / "model.bin").write_bytes(b"ct2_weights")

    copy_tokenizer_and_config_assets(src_dir, dst_dir)

    # Top-level config.json MUST remain CTranslate2's config.json, while hf_tokenizer/ holds HF's config.json
    assert (dst_dir / "config.json").read_text(encoding="utf-8") == ct2_cfg
    assert '"model_type": "IndicTrans"' in (dst_dir / "hf_tokenizer" / "config.json").read_text(encoding="utf-8")
    assert (dst_dir / "tokenizer_config.json").is_file()
    assert not (dst_dir / "model.safetensors").exists()

    # Unpopulated sibling folders (like indic-en with only README.md) are skipped cleanly
    empty_sibling = tmp_path / "src_hf" / "indic-en"
    empty_sibling.mkdir(parents=True)
    (empty_sibling / "README.md").write_text("placeholder", encoding="utf-8")
    reps = convert_all_directions(
        source_root=tmp_path / "src_hf",
        output_root=tmp_path / "dst_ct2",
        directions=("indic-en",),
    )
    assert reps == []


def test_phase4_ct2_unmasked_retry_parity_repairs():
    from translation.hindi_rules import apply_pre_editor_hindi_rules
    from translation.indictrans2_translator import IndicTrans2Translator

    en_src = (
        "Also the oxo-homologue of tC called tCO (both commercially available), "
        "1,3-diaza-2-oxophenoxazine, has a quantum yield of 0.2 in double-stranded systems. "
        "However, it is somewhat sensitive to surrounding bases in single-strands (quantum yields of 0.14–0.41)."
    )
    # 1. With pack_sentences=False, the two sentences stay whole and separate so (0.14-0.41) is never dropped
    sents = IndicTrans2Translator.split_long_paragraph_at_sentences(
        en_src, max_chars=360, pack_sentences=False
    )
    assert len(sents) == 2
    assert "0.14–0.41" in sents[1]

    # 2. Both short-i and long-ii Devanagari spellings of tC and tCO restore cleanly with spaces preserved
    hi_raw = "इसके अलावा टी. सी. का ऑक्सो-होमोलॉग जिसे टी. सि. ओ. कहा जाता है, TC में उपयोगी है।"
    hi_fixed = apply_pre_editor_hindi_rules(en_src, hi_raw, target_lang="hin", domain_profile="general")
    assert "tC का" in hi_fixed
    assert "tCO कहा" in hi_fixed
    assert "tC में" in hi_fixed
    assert apply_pre_editor_hindi_rules("vi", "vi", target_lang="hin", domain_profile="general") == "VI"
    assert apply_pre_editor_hindi_rules("Contents vi", "सामग्री vi", target_lang="hin", domain_profile="general") == "सामग्री VI"


def test_phase5_overlapped_window_pipeline_preserves_order_and_overlaps_cpu_gpu(tmp_path: Path, monkeypatch):
    import threading
    import time as _time

    from services.auth_db import AuthDatabase
    from translation.base_translator import TranslationOutput, Translator
    from translation.translation_pipeline import run_translation_job

    class _OverlappedStubTranslator(Translator):
        def __init__(self) -> None:
            self._batch_size = 64
            self.gpu_threads = set()
            self.batch_calls = 0

        def get_name(self) -> str:
            return "phase5_gpu_stub"

        def is_available(self) -> bool:
            return True

        def is_pair_supported(self, source: str, target: str) -> bool:
            return True

        def supported_pairs(self):
            return [("eng", "hin")]

        def get_installation_instructions(self, pair=None) -> str:
            return ""

        def translate(self, text: str, source: str, target: str, **kwargs) -> TranslationOutput:
            import re as _re
            placeholders = " ".join(_re.findall(r"⟦#\d+#⟧|__TERM_\d+__", text or ""))
            return TranslationOutput(
                translated_text=f"कोशिका आनुवंशिक अनुक्रम विश्लेषण प्रयोग सारांश {placeholders}".strip() + "।",
                source_language=source,
                target_language=target,
            )

        def translate_batch(self, texts, source: str, target: str, **kwargs):
            self.gpu_threads.add(threading.current_thread().name)
            self.batch_calls += 1
            _time.sleep(0.01)
            return [self.translate(t, source, target) for t in texts]

    pages_25 = [
        {
            "page_number": p,
            "text": f"Chapter {p}. Chromosomes carry DNA across dividing cells in sample {p}.",
            "units": [
                {
                    "unit_id": f"p{p}_u0",
                    "block_type": "paragraph",
                    "english_text": f"Chromosomes carry DNA across dividing cells in sample {p}.",
                    "is_translatable": True,
                }
            ],
        }
        for p in range(1, 26)
    ]

    adb = AuthDatabase(tmp_path / "auth_p5.db")
    u = adb.register_user(
        username="p5_u",
        email="p5@example.com",
        password="StrongPass123!Aa",
        full_name="Phase5 User",
    )
    ctx_ov = adb.mint_verified_context_for_session(adb.create_session(u)).with_job("job_p5_ov")
    ctx_inline = adb.mint_verified_context_for_session(adb.create_session(u)).with_job("job_p5_in")

    # 1. Multi-window overlapped execution (3 windows of 10 pages = 25 pages)
    monkeypatch.setenv("LOCALAI_INDICTRANS_BATCH_SIZE", "64")
    monkeypatch.setenv("LOCALAI_TRANSLATION_PAGE_WINDOW", "10")
    tr_ov = _OverlappedStubTranslator()
    with GpuStageProfiler(job_id="job_p5_ov", smi_sampler_fn=lambda: None) as prof:
        prof.switch_stage("translate")
        res_ov = run_translation_job(
            [dict(p) for p in pages_25],
            "eng",
            "hin",
            translator=tr_ov,
            resume_from_recovery=False,
            tenant_context=ctx_ov,
            storage_manager=StorageManager(base_dir=tmp_path / "st_ov"),
        )
        rep = prof.stop()

    # 2. Single-window inline reference (window=30 > 25 pages)
    monkeypatch.setenv("LOCALAI_TRANSLATION_PAGE_WINDOW", "30")
    tr_in = _OverlappedStubTranslator()
    res_in = run_translation_job(
        [dict(p) for p in pages_25],
        "eng",
        "hin",
        translator=tr_in,
        resume_from_recovery=False,
        tenant_context=ctx_inline,
        storage_manager=StorageManager(base_dir=tmp_path / "st_in"),
    )

    assert "phase5-gpu-window-worker" in tr_ov.gpu_threads
    assert rep["counters"].get("stage2_primary_gpu_calls") == 3
    assert [p["page_number"] for p in res_ov["translated_pages"]] == list(range(1, 26))
    assert [p["translated_text"] for p in res_ov["translated_pages"]] == [
        p["translated_text"] for p in res_in["translated_pages"]
    ]


def test_phase5_20vcpu_worker_scaling_and_multiprocess_unit_builder(tmp_path: Path):
    import pymupdf

    from extractors.block_preparer import (
        build_document_translation_units,
        build_document_translation_units_from_path,
    )
    from services.pipeline_controller import compute_safe_worker_count

    # 20-vCPU / 200 GB H100 scales to 16 workers, while 8 GB VPS stays capped at 6
    assert compute_safe_worker_count(16, stage="ocr", cpu_count=20, available_ram_mb=200000.0) == 16
    assert compute_safe_worker_count(16, stage="grammar", cpu_count=8, available_ram_mb=8000.0) == 6

    pdf_fp = tmp_path / "book_26p.pdf"
    doc = pymupdf.open()
    for p in range(1, 27):
        pg = doc.new_page(width=595, height=842)
        pg.insert_textbox(
            pymupdf.Rect(50, 80, 540, 220),
            f"Section {p}. Genetic recombination analysis continues across chromosomes.",
        )
    doc.save(str(pdf_fp))
    expected = build_document_translation_units(doc)
    doc.close()

    actual = build_document_translation_units_from_path(str(pdf_fp), max_workers=3)
    assert actual["total_pages"] == 26
    assert actual["pages"] == expected["pages"]


def test_phase6_parallel_ollama_polish_8_workers_speedup_and_safety(monkeypatch):
    import threading
    import time as _time

    from services.local_ai_formatter import humanize_literary_entire_book, resolve_ollama_parallel_workers
    from services.publishing_pipeline import run_literary_copy_editor_pass

    monkeypatch.setenv("LOCALAI_OLLAMA_PARALLEL", "8")
    assert resolve_ollama_parallel_workers() == 8

    active_now = 0
    peak_concurrent = 0
    lck = threading.Lock()

    def _simulated_ollama_transport(payload):
        nonlocal active_now, peak_concurrent
        with lck:
            active_now += 1
            if active_now > peak_concurrent:
                peak_concurrent = active_now
        try:
            _time.sleep(0.05)
            usr = payload["messages"][-1]["content"]
            target_body = usr.split("<draft_translation>")[-1] if "<draft_translation>" in usr else usr.split("<page_to_polish>")[-1]
            # Simulate number corruption on page 5 so safety guard rejection is verified under concurrency
            if "प्रयोग 5 में" in target_body:
                return "कोशिका आनुवंशिक अनुक्रम विश्लेषण प्रयोग 999 में सफल रहा।"
            import re as _re
            m = _re.search(r"प्रयोग (\d+) में", target_body)
            n_str = m.group(1) if m else "1"
            return f"कोशिका आनुवंशिक अनुक्रम विश्लेषण प्रयोग {n_str} में पूर्णतः सफल एवं प्रमाणित रहा।"
        finally:
            with lck:
                active_now -= 1

    def _make_pages():
        pgs = []
        for p in range(1, 17):
            pgs.append({
                "page_number": p,
                "original_text": f"Chromosome genetic sequence analysis succeeded in experiment {p}.",
                "translated_text": f"कोशिका आनुवंशिक अनुक्रम विश्लेषण प्रयोग {p} में सफल रहा।",
                "is_human_locked": (p == 3),
            })
        return pgs

    # 1. Serial 1-worker baseline
    t0_s = _time.perf_counter()
    res_serial = run_literary_copy_editor_pass(
        _make_pages(),
        target_lang="hin",
        mode="all_pages",
        transport_fn=_simulated_ollama_transport,
        max_workers=1,
    )
    dt_serial = _time.perf_counter() - t0_s

    # 2. Phase 6 8-worker concurrent execution
    peak_concurrent = 0
    t0_p = _time.perf_counter()
    res_parallel = run_literary_copy_editor_pass(
        _make_pages(),
        target_lang="hin",
        mode="all_pages",
        transport_fn=_simulated_ollama_transport,
        max_workers=8,
    )
    dt_parallel = _time.perf_counter() - t0_p

    assert peak_concurrent >= 4
    assert dt_serial >= dt_parallel * 3.2
    # Page 3 (is_human_locked=True) MUST stay untouched; Page 5 (number 5 -> 999) MUST be safety-rejected
    assert res_parallel["pages"][2]["translated_text"] == "कोशिका आनुवंशिक अनुक्रम विश्लेषण प्रयोग 3 में सफल रहा।"
    assert not res_parallel["pages"][2].get("literary_polished")
    assert res_parallel["pages"][4]["translated_text"] == "कोशिका आनुवंशिक अनुक्रम विश्लेषण प्रयोग 5 में सफल रहा।"
    assert res_parallel["safety_rejected"] == 1
    assert [p["translated_text"] for p in res_parallel["pages"]] == [
        p["translated_text"] for p in res_serial["pages"]
    ]

    # 3. Also verify local_ai_formatter.humanize_literary_entire_book preserves order & human lock
    bundle = {"target_lang": "hin", "pages": _make_pages()}
    h_rep = humanize_literary_entire_book(bundle, transport_fn=_simulated_ollama_transport)
    assert h_rep["total_pages"] == 16
    assert bundle["pages"][2]["translated_text"] == "कोशिका आनुवंशिक अनुक्रम विश्लेषण प्रयोग 3 में सफल रहा।"
    assert "पूर्णतः सफल" in bundle["pages"][0]["translated_text"]










