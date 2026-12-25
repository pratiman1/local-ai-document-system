from __future__ import annotations

from pathlib import Path

from services.front_matter_guard import (
    postclean_front_matter_translation,
    preclean_front_matter_source,
    strip_llm_preamble,
)
from services.gpu_stage_profiler import GpuStageProfiler
from services.humanizer_engine import TRANSLATION_QUALITY_MODES
from services.publishing_pipeline import (
    DEFAULT_FRONTIER_LITERARY_MODEL,
    FRONTIER_LITERARY_MODELS,
    build_publisher_transcreation_prompt,
    run_literary_copy_editor_pass,
)
from services.runtime_secrets import RuntimeSecretsService


def test_front_matter_guard_repairs_dropcaps_toc_imprint_and_preambles() -> None:
    src_p4 = (
        "Mansarovar\n20\n, Jaipur - 3020\n"
        "Distributor By\nK\nI\nP\nEYA NTERNATIONAL\nRESS LLP\n"
        "First published in India, 20 5 2\n"
        "ISBN: 978-93-91973-21-6 (3 Vol. Set)"
    )
    cleaned_src = preclean_front_matter_source(src_p4, page_number=4)
    assert "KEYA INTERNATIONAL PRESS LLP" in cleaned_src
    assert "2025" in cleaned_src
    assert "Jaipur - 302020" in cleaned_src

    bad_hi = (
        "यहाँ अंतिम प्रकाशन-स्तरीय हिंदी अनुवाद प्रस्तुत है:\n---\n"
        "हमसे मिलें: www.ishikapublishinghouse.com\n"
        "वितरक के आई पी द्वारा EYA NTERNATIONAL RESS LLP\n"
        "ISBN: 978-93-91973-21-6 (3 वोल। सेट)\n"
        "भारत में प्रथम प्रकाशन, 20 5 2\nVOLUME"
    )
    fixed_hi = postclean_front_matter_translation(src_p4, bad_hi, target_lang="hin", page_number=4)
    assert "यहाँ अंतिम" not in fixed_hi
    assert "वेबसाइट: www.ishikapublishinghouse.com" in fixed_hi
    assert "KEYA INTERNATIONAL PRESS LLP" in fixed_hi
    assert "(3 खंडों का सेट)" in fixed_hi
    assert "2025" in fixed_hi
    assert "VOLUME" not in fixed_hi

    # TOC single-letter heading repair: `9. मैं` -> `9. I`, `10. जे।` -> `10. J`
    src_toc = (
        "9. I ................................................................ 384\n"
        "10. J ................................................................ 396"
    )
    bad_toc = "9. मैं\n10. जे।\n"
    fixed_toc = postclean_front_matter_translation(src_toc, bad_toc, target_lang="hin", page_number=7)
    assert "9. I" in fixed_toc and "9. मैं" not in fixed_toc
    assert "10. J" in fixed_toc and "10. जे।" not in fixed_toc

    # Telugu volume set & drop-cap
    fixed_te = postclean_front_matter_translation(
        "ISBN (2 Vols. Set)\nK\nI\nP\nEYA NTERNATIONAL\nRESS LLP",
        "ISBN (2 వాల్యూమ్స్ సెట్)\nK\nI\nP\nEYA NTERNATIONAL\nRESS LLP",
        target_lang="tel",
        page_number=4,
    )
    assert "(2 సంపుటాల సెట్)" in fixed_te
    assert "KEYA INTERNATIONAL PRESS LLP" in fixed_te

    # Urdu RTL punctuation untouched
    ur_txt = "یہ ایک مستند کتاب ہے، جسے 2025 میں شائع کیا گیا۔"
    assert postclean_front_matter_translation(ur_txt, ur_txt, target_lang="urd", page_number=4) == ur_txt

    # Preamble strip helper
    assert strip_llm_preamble("Here is the Hindi translation:\n---\nनमस्ते दुनिया।") == "नमस्ते दुनिया।"


def test_publisher_transcreation_polishes_all_unlocked_and_allows_sentence_merge() -> None:
    assert DEFAULT_FRONTIER_LITERARY_MODEL == "openai-gpt-6.1-terra"
    assert "anthropic-claude-4.6-sonnet" in FRONTIER_LITERARY_MODELS

    prompt = build_publisher_transcreation_prompt("hin", source_lang="eng")
    assert "A`..`Z" in prompt or "`A`..`Z`" in prompt
    assert "अधिक" in prompt

    # 2 English sentences merged cleanly into 1 fluent Hindi sentence (must NOT falsely revert!)
    seen_temps = []

    def _fake_frontier(payload):
        seen_temps.append(payload.get("temperature"))
        if "Human locked" in payload["messages"][1]["content"]:
            raise AssertionError("Must never polish human-locked page")
        if "1995" in payload["messages"][1]["content"]:
            return (
                "यहाँ अंतिम अनुवाद है:\n---\n"
                "साल 1995 में आधुनिक सामाजिक कार्यकर्ताओं ने कई क्षेत्रों में सक्रिय भूमिका निभाई और "
                "समस्याओं को समझने का एक गहरा नज़रिया अपनाया।"
            )
        return "यह 2001 में प्रकाशित पुस्तक की संक्षिप्त व्याख्या है।"

    pages = [
        {
            "page_number": 12,
            "original_text": (
                "In 1995, modern social workers helped across many fields. "
                "They also adopted a holistic approach to understanding social problems."
            ),
            "translated_text": (
                "1995 में आधुनिक सामाजिक कार्यकर्ताओं ने कई क्षेत्रों में मदद की। "
                "उन्होंने सामाजिक समस्याओं को समझने के लिए एक समग्र दृष्टिकोण भी अपनाया।"
            ),
        },
        {
            "page_number": 13,
            "original_text": "Human locked source.",
            "translated_text": "मानव संपादित लॉक पाठ।",
            "is_human_locked": True,
        },
    ]
    res = run_literary_copy_editor_pass(
        pages,
        source_lang="eng",
        target_lang="hin",
        mode="publisher_transcreation",
        model_name="qwen3.8-max",
        transport_fn=_fake_frontier,
    )
    assert res["polished_pages"] == 1
    assert res["safety_rejected"] == 0
    assert seen_temps == [0.0]
    assert "यहाँ अंतिम अनुवाद" not in res["pages"][0]["translated_text"]
    assert "1995" in res["pages"][0]["translated_text"]
    assert res["pages"][1]["translated_text"] == "मानव संपादित लॉक पाठ।"

    # Still rejects number corruption (`1995` -> `1999`)
    res_bad = run_literary_copy_editor_pass(
        [pages[0]],
        source_lang="eng",
        target_lang="hin",
        mode="publisher_transcreation",
        model_name="qwen3.8-max",
        transport_fn=lambda _p: "साल 1999 में सामाजिक कार्यकर्ताओं ने कई क्षेत्रों में मदद की और समग्र दृष्टिकोण अपनाया।",
    )
    assert res_bad["safety_rejected"] == 1
    assert res_bad["pages"][0]["needs_manual_review"] is True
    assert "1995" in res_bad["pages"][0]["translated_text"]


def test_gpu_stage_profiler_records_cpu_and_gpu_telemetry() -> None:
    prof = GpuStageProfiler(
        job_id="test_cpu_gpu",
        sample_interval_s=0.05,
        smi_sampler_fn=lambda: {
            "gpu_util_pct": 92.0,
            "mem_util_pct": 70.0,
            "vram_used_mib": 64000.0,
            "power_w": 520.0,
        },
    )
    prof.start()
    prof.set_counter("cpu_render_overlap_enabled", 1)
    prof.set_counter("host_cpu_count", 20)
    with prof.stage("translate"):
        pass
    rep = prof.stop()
    ov = rep["overall_gpu"]
    assert rep["counters"]["cpu_render_overlap_enabled"] == 1
    assert rep["counters"]["host_cpu_count"] == 20
    assert ov["sample_count"] >= 1
    assert ov["gpu_util_peak_pct"] == 92.0
    assert "cpu_util_avg_pct" in ov
    assert "cpu_util_peak_pct" in ov
    assert ov["cpu_count"] >= 1


def test_model_priority_and_web_app_ui_wiring() -> None:
    assert "publisher_human" in TRANSLATION_QUALITY_MODES
    picked = RuntimeSecretsService._pick_best_do_model([
        "llama3.3-70b-instruct",
        "anthropic-claude-4.6-sonnet",
        "qwen3.8-max",
    ])
    assert picked == "qwen3.8-max"

    web_src = Path("web_app.py").read_text(encoding="utf-8")
    assert '"publisher_transcreation"' in web_src
    assert '"sidebar_frontier_literary_model"' in web_src
    assert "options=list(FRONTIER_LITERARY_MODELS)" in web_src
    assert {"openai-gpt-6.2-sol", "qwen3.8-max", "anthropic-claude-4.6-sonnet"} <= set(FRONTIER_LITERARY_MODELS)
    # Anti-regression: single final-PDF rebuild door invariant
    assert web_src.count("build_universal_exact_copy(") == 2


def test_publisher_transcreation_accepts_restored_source_numbers_and_rejects_hallucinated() -> None:
    src_p4 = (
        "Published by Ishika Publishing House, 125 Mansarovar, Jaipur - 302020. "
        "Phone: 0141. First published in India, 20 5 2."
    )
    broken_draft = (
        "इशिका पब्लिशिंग हाउस द्वारा प्रकाशित, मानसरोवर, जयपुर। "
        "भारत में प्रथम प्रकाशन, 20 5 2।"
    )
    restored_hi = (
        "इशिका पब्लिशिंग हाउस, 125 मानसरोवर, जयपुर - 302020 द्वारा प्रकाशित। "
        "फोन: 0141। भारत में प्रथम प्रकाशन, 2025।"
    )
    res_ok = run_literary_copy_editor_pass(
        [{"page_number": 4, "original_text": src_p4, "translated_text": broken_draft}],
        source_lang="eng",
        target_lang="hin",
        mode="publisher_transcreation",
        model_name="qwen3.8-max",
        transport_fn=lambda _p: restored_hi,
    )
    assert res_ok["polished_pages"] == 1
    assert res_ok["safety_rejected"] == 0
    for num in ("125", "302020", "0141", "2025"):
        assert num in res_ok["pages"][0]["translated_text"]

    # Dropped source number (missing 2025) must still be rejected
    res_drop = run_literary_copy_editor_pass(
        [{"page_number": 4, "original_text": src_p4, "translated_text": broken_draft}],
        source_lang="eng",
        target_lang="hin",
        mode="publisher_transcreation",
        model_name="qwen3.8-max",
        transport_fn=lambda _p: (
            "इशिका पब्लिशिंग हाउस, 125 मानसरोवर, जयपुर - 302020 द्वारा प्रकाशित। फोन: 0141।"
        ),
    )
    assert res_drop["safety_rejected"] == 1

    # >2 hallucinated numbers must still be rejected
    res_hall = run_literary_copy_editor_pass(
        [{"page_number": 4, "original_text": src_p4, "translated_text": broken_draft}],
        source_lang="eng",
        target_lang="hin",
        mode="publisher_transcreation",
        model_name="qwen3.8-max",
        transport_fn=lambda _p: restored_hi + " कोड 1999, 2099, 8888।",
    )
    assert res_hall["safety_rejected"] == 1


def test_publisher_transcreation_postcleans_fallback_front_matter() -> None:
    pages = [
        {
            "page_number": 7,
            "original_text": (
                "9. I .......... 384\n"
                "ISBN: 978-93-91973-21-6 (3 Vol. Set)"
            ),
            "translated_text": (
                "9. मैं\n"
                "ISBN: 978-93-91973-21-6 (3 वोल। सेट)"
            ),
        },
        {
            "page_number": 8,
            "original_text": "9. I .......... 384",
            "translated_text": "9. मैं",
            "is_human_locked": True,
        },
    ]
    res = run_literary_copy_editor_pass(
        pages,
        source_lang="eng",
        target_lang="hin",
        mode="publisher_transcreation",
        model_name="qwen3.8-max",
        transport_fn=lambda _p: "",
    )
    assert res["polished_pages"] == 0
    assert "9. I" in res["pages"][0]["translated_text"]
    assert "9. मैं" not in res["pages"][0]["translated_text"]
    assert "(3 खंडों का सेट)" in res["pages"][0]["translated_text"]
    assert "(3 वोल। सेट)" not in res["pages"][0]["translated_text"]
    # Human-locked page must remain untouched
    assert res["pages"][1]["translated_text"] == "9. मैं"


def test_meta_note_stripping_website_vol1_and_folio_safety_guard() -> None:
    # 1. `=>` meta-commentary preamble line must be stripped
    noisy = (
        "Contents => विषय-सूची; Preface => प्रस्तावना; index letters A/B/C kept as Latin\n"
        "---\n"
        "विषय-सूची"
    )
    assert strip_llm_preamble(noisy) == "विषय-सूची"

    # 2. `हमें देखें:` -> `वेबसाइट:`, `वोल. 1` -> `खंड 1`
    fixed_fm = postclean_front_matter_translation(
        "Visit us: www.example.com\nVolume 1",
        "हमें देखें: www.example.com\nवोल. 1",
        target_lang="hin",
        page_number=4,
    )
    assert "वेबसाइट: www.example.com" in fixed_fm
    assert "हमें देखें:" not in fixed_fm
    assert "खंड 1" in fixed_fm
    assert "वोल. 1" not in fixed_fm

    # 3. Bare leading folio line (`2\n`) must not cause false rejection when real years match
    src_folio = "2\nShe worked as a lobbyist from 1934 until her death in 1939."
    draft_folio = "3\nवह 1934 से 1939 में अपनी मृत्यु तक लॉबिस्ट के रूप में कार्यरत रहीं।"
    ok_hi = "वह 1934 से लेकर 1939 में अपने निधन तक एक लॉबिस्ट के रूप में सक्रिय रहीं।"
    res_ok = run_literary_copy_editor_pass(
        [{"page_number": 14, "original_text": src_folio, "translated_text": draft_folio}],
        source_lang="eng",
        target_lang="hin",
        mode="publisher_transcreation",
        model_name="qwen3.8-max",
        transport_fn=lambda _p: ok_hi,
    )
    assert res_ok["polished_pages"] == 1
    assert res_ok["safety_rejected"] == 0

    # Still rejects if a real year (1939) is dropped
    res_bad = run_literary_copy_editor_pass(
        [{"page_number": 14, "original_text": src_folio, "translated_text": draft_folio}],
        source_lang="eng",
        target_lang="hin",
        mode="publisher_transcreation",
        model_name="qwen3.8-max",
        transport_fn=lambda _p: "वह 1934 से एक लॉबिस्ट के रूप में सक्रिय रहीं।",
    )
    assert res_bad["safety_rejected"] == 1


def test_local_hf_translator_reads_dict_hardware_profile_cuda_and_bf16(monkeypatch, tmp_path: Path) -> None:
    import contextlib
    import sys
    import types
    from services.translation_models import LocalHFTranslator

    model_dir = tmp_path / "sarvam-translate"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")

    recorded = {}

    class _FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def is_bf16_supported() -> bool:
            return True

    fake_torch = types.SimpleNamespace(
        float32="fp32",
        float16="fp16",
        bfloat16="bf16",
        cuda=_FakeCuda(),
        inference_mode=contextlib.nullcontext,
    )

    class _FakeTok:
        padding_side = "right"
        pad_token_id = None
        eos_token_id = 2
        eos_token = "</s>"
        pad_token = None

    class _FakeCausalModel:
        def to(self, dev):
            recorded["device"] = dev
            return self

        def eval(self):
            recorded["eval"] = True
            return self

    class _FakeAutoTok:
        @staticmethod
        def from_pretrained(path, local_files_only=True):
            return _FakeTok()

    class _FakeSeq2Seq:
        @staticmethod
        def from_pretrained(path, **kwargs):
            raise RuntimeError("not seq2seq")

    class _FakeCausal:
        @staticmethod
        def from_pretrained(path, **kwargs):
            recorded["torch_dtype"] = kwargs.get("torch_dtype")
            return _FakeCausalModel()

    fake_tf = types.SimpleNamespace(
        AutoTokenizer=_FakeAutoTok,
        AutoModelForSeq2SeqLM=_FakeSeq2Seq,
        AutoModelForCausalLM=_FakeCausal,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setattr(
        "services.hardware_accelerator.detect_hardware_profile",
        lambda: {"device": "cuda", "bf16_supported": True},
    )

    tr = LocalHFTranslator(
        model_id="sarvam_translate",
        display_name="Sarvam-Translate",
        model_dir=model_dir,
    )
    tr._ensure_loaded()
    assert tr._device == "cuda"
    assert recorded["device"] == "cuda"
    assert recorded["torch_dtype"] == "bf16"
    assert tr._is_causal_lm is True
    assert tr._tokenizer.padding_side == "left"
    assert tr._tokenizer.pad_token == "</s>"


def test_local_hf_translator_cuda_translate_batch_uses_single_batched_generate(monkeypatch, tmp_path: Path) -> None:
    import contextlib
    import sys
    import types
    from services.translation_models import LocalHFTranslator

    model_dir = tmp_path / "sarvam-translate"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")

    fake_torch = types.SimpleNamespace(inference_mode=contextlib.nullcontext)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    calls = {"generate": 0}

    class _FakeTensor:
        def __init__(self, rows):
            self.rows = rows
            self.shape = (len(rows), len(rows[0]) if rows else 0)

        def to(self, dev):
            return self

    class _FakeBatchTok:
        pad_token_id = 0

        def __call__(self, prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024):
            return {"input_ids": _FakeTensor([[1, 2, 3] for _ in prompts])}

        def batch_decode(self, rows, skip_special_tokens=True):
            assert all(len(r) == 2 for r in rows)
            return [f"HI_{r[0]}_{r[1]}" for r in rows]

    class _FakeBatchModel:
        def generate(self, **kwargs):
            calls["generate"] += 1
            n = kwargs["input_ids"].shape[0]
            return [[1, 2, 3, 10 + i, 20 + i] for i in range(n)]

    tr = LocalHFTranslator(
        model_id="sarvam_translate",
        display_name="Sarvam-Translate",
        model_dir=model_dir,
    )
    tr._tokenizer = _FakeBatchTok()
    tr._model = _FakeBatchModel()
    tr._device = "cuda"
    tr._is_causal_lm = True

    outs = tr.translate_batch(["One", "", "Two", "Three", "Four"], source="eng", target="hin", batch_size=4)
    assert calls["generate"] == 1
    assert outs[1].translated_text == ""
    assert [o.translated_text for o in (outs[0], outs[2], outs[3], outs[4])] == [
        "HI_10_20",
        "HI_11_21",
        "HI_12_22",
        "HI_13_23",
    ]
