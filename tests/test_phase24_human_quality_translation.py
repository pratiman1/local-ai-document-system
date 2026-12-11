"""
tests/test_phase24_human_quality_translation.py
---------------------------------------------
Phase 24 100% offline verification for:
1. LocalHFTranslator (Sarvam-Translate / Vāķ Translate) chat-template formatting & prompt-token slicing (zero echo).
2. IndicTrans2Translator CTranslate2 INT8 fast path with beam_size=4 & no_repeat_ngram_size=3.
3. 2-Pass Bilingual LLM Humanizer (tone profiles, rolling context, XSS-safe diff, SSRF guard, EnhanceSafetyChecker auto-revert).
4. Fluency quality gate (`score_translation_fluency`) & consistency glossary extractor.
5. Commercial-safe model catalog (`indictrans2_1b`, `indictrans2_1b_ct2`), disk-only downloader, CLI `--humanizer-models`,
   `self_healer` `ctranslate2`/`accelerate` allowlist, and AST zero-PySide6/ui guard.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import scripts.download_models as dl_cli
from services.humanizer_engine import (
    HUMANIZER_TONE_PROFILES,
    TRANSLATION_QUALITY_MODES,
    extract_consistency_glossary_candidates,
    humanize_translation_page,
    humanize_translation_paragraph,
)
from services.self_healer import UPGRADE_ALLOWLISTED_PACKAGES
from services.translation_models import (
    ALLOWLISTED_DOWNLOAD_MODEL_IDS,
    HUMANIZER_OLLAMA_MODELS,
    MODEL_CATALOG,
    LocalHFTranslator,
    ModelMemoryManager,
    download_model_to_disk,
)
from translation.indictrans2_translator import IndicTrans2Translator
from translation.script_guard import score_translation_fluency


# ---------------------------------------------------------------------------
# 1. LocalHFTranslator CausalLM Chat Template & Zero Prompt Echo
# ---------------------------------------------------------------------------

def test_01_local_hf_translator_slices_prompt_tokens_and_uses_chat_template(tmp_path: Path) -> None:
    model_dir = tmp_path / "sarvam-translate"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")

    tr = LocalHFTranslator("sarvam_translate", model_dir, "Sarvam-Translate")

    chat_calls: List[Any] = []

    class _FakeTensor:
        def __init__(self, seq: List[int]) -> None:
            self._seq = seq
            self.shape = (1, len(seq))

        def to(self, _dev: str) -> "_FakeTensor":
            return self

    class _FakeTokenizer:
        def apply_chat_template(self, messages: Any, tokenize: bool = False, add_generation_prompt: bool = True) -> str:
            chat_calls.append(messages)
            return "<|system|>Translate<|user|>Good morning, friend.<|assistant|>"

        def __call__(self, prompt: str, return_tensors: str = "pt", truncation: bool = True, max_length: int = 1024) -> Dict[str, Any]:
            return {"input_ids": _FakeTensor([101, 102, 103, 104])}

        def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
            # Verify ONLY generated tokens (after index 4) were passed to decode!
            assert list(token_ids) == [201, 202, 203]
            return "सुप्रभात, मित्र।"

    class _FakeCausalModel:
        def generate(self, **kwargs: Any) -> List[List[int]]:
            # Prompt tokens [101..104] + generated tokens [201..203]
            return [[101, 102, 103, 104, 201, 202, 203]]

    tr._tokenizer = _FakeTokenizer()
    tr._model = _FakeCausalModel()
    tr._is_causal_lm = True
    tr._device = "cpu"

    out = tr.translate("Good morning, friend.", source="eng", target="hin")
    assert len(chat_calls) == 1
    assert out.translated_text == "सुप्रभात, मित्र।"
    assert "Good morning" not in out.translated_text


# ---------------------------------------------------------------------------
# 2. IndicTrans2Translator CTranslate2 INT8 Fast Path
# ---------------------------------------------------------------------------

def test_02_indictrans2_ct2_int8_fast_path_beam4(tmp_path: Path) -> None:
    en_dir = tmp_path / "en-indic"
    en_dir.mkdir(parents=True)
    (en_dir / "model.bin").write_bytes(b"fake_ct2_int8")
    (en_dir / "config.json").write_text("{}", encoding="utf-8")

    tr = IndicTrans2Translator(models_root=tmp_path)
    assert tr.is_ct2_direction("en-indic") is True
    assert tr.is_direction_installed("en-indic") is True

    captured_kwargs: Dict[str, Any] = {}

    class _FakeCT2:
        def translate_batch(self, source_tokens: List[List[str]], **kwargs: Any) -> List[Any]:
            captured_kwargs.update(kwargs)
            return [SimpleNamespace(hypotheses=[["▁नमस्ते", "▁दुनिया", "।"]]) for _ in source_tokens]

    class _FakeTok:
        def __call__(self, text: str, src_lang: str = "", truncation: bool = True, max_length: int = 256) -> Dict[str, Any]:
            return {"input_ids": [1, 2, 3]}

        def convert_ids_to_tokens(self, ids: List[int]) -> List[str]:
            return ["▁Hello", "▁world", "."]

        def convert_tokens_to_string(self, toks: List[str]) -> str:
            return "".join(toks).replace("▁", " ").strip()

    class _FakeIP:
        def preprocess_batch(self, texts: List[str], src_lang: str, tgt_lang: str) -> List[str]:
            return list(texts)

        def postprocess_batch(self, texts: List[str], lang: str) -> List[str]:
            return list(texts)

    tr._current_direction = "en-indic"
    tr._ct2_translator = _FakeCT2()
    tr._tokenizer = _FakeTok()
    tr._ip = _FakeIP()
    tr.configure_decoding(num_beams=4, batch_size=2)

    outs = tr.translate_batch(["Hello world."], source="eng", target="hin")
    assert len(outs) == 1
    assert outs[0].translated_text == "नमस्ते दुनिया।"
    assert captured_kwargs.get("beam_size") == 4
    assert captured_kwargs.get("no_repeat_ngram_size") == 3


# ---------------------------------------------------------------------------
# 3. 2-Pass Bilingual Humanizer + Safety Auto-Revert + SSRF Guard
# ---------------------------------------------------------------------------

def test_03_bilingual_humanizer_polishes_and_auto_reverts_unsafe_edits() -> None:
    # A. Clean editorial polish with mocked loopback Ollama
    def _good_ollama(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout: float) -> Dict[str, Any]:
        assert url.startswith("http://127.0.0.1:11434")
        return {
            "choices": [
                {
                    "message": {
                        "content": "अध्याय 5 में श्री शर्मा ने 2024 के समझौते की विस्तृत समीक्षा की।"
                    }
                }
            ]
        }

    res = humanize_translation_page(
        source_text="In Chapter 5, Mr. Sharma reviewed the 2024 agreement in detail.",
        draft_translation="अध्याय 5 में, श्री शर्मा ने 2024 का समझौता विस्तार में देखा।",
        source_lang="eng",
        target_lang="hin",
        tone_profile="natural_book",
        base_url="http://127.0.0.1:11434/v1",
        http_post_fn=_good_ollama,
    )
    assert res["used_llm"] is True
    assert res["paragraphs_polished"] == 1
    assert res["reverted_paragraphs"] == 0
    assert "विस्तृत समीक्षा" in res["humanized_text"]
    assert "<ins" in res["diff_html"]

    # B. Hallucinated number alteration MUST auto-revert to faithful Pass-1 draft
    def _bad_number_ollama(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout: float) -> Dict[str, Any]:
        return {
            "choices": [
                {
                    "message": {
                        "content": "अध्याय 9 में श्री शर्मा ने 1999 के समझौते की समीक्षा की।"
                    }
                }
            ]
        }

    draft = "अध्याय 5 में, श्री शर्मा ने 2024 का समझौता विस्तार में देखा।"
    res_bad = humanize_translation_paragraph(
        source_text="In Chapter 5, Mr. Sharma reviewed the 2024 agreement in detail.",
        draft_translation=draft,
        source_lang="eng",
        target_lang="hin",
        base_url="http://127.0.0.1:11434/v1",
        http_post_fn=_bad_number_ollama,
    )
    assert res_bad["reverted"] is True
    assert res_bad["text"] == draft

    # C. Non-localhost URL must be blocked by SSRF guard
    with pytest.raises(ValueError, match="SSRF"):
        humanize_translation_paragraph(
            source_text="Hello world test sentence.",
            draft_translation="नमस्ते दुनिया परीक्षण वाक्य है।",
            base_url="http://evil.example.com:11434/v1",
            http_post_fn=_good_ollama,
        )


# ---------------------------------------------------------------------------
# 4. Fluency Quality Gate & Consistency Glossary Extractor
# ---------------------------------------------------------------------------

def test_04_fluency_gate_flags_bleed_through_and_stutter_and_extracts_entities() -> None:
    good = score_translation_fluency(
        "The Supreme Court delivered a landmark judgment today.",
        "सर्वोच्च न्यायालय ने आज एक ऐतिहासिक निर्णय सुनाया।",
        "eng",
        "hin",
    )
    assert good["score"] >= 90
    assert good["needs_retry"] is False

    bleed = score_translation_fluency(
        "The respondent filed a detailed affidavit in the High Court.",
        "respondent ने High Court में detailed affidavit दाखिल किया।",
        "eng",
        "hin",
    )
    assert bleed["needs_retry"] is True
    assert any("latin_bleed_through" in i for i in bleed["issues"])

    stutter = score_translation_fluency(
        "This is a long sentence about the court order.",
        "यह आदेश है यह आदेश है यह आदेश है यह आदेश है।",
        "eng",
        "hin",
    )
    assert stutter["needs_retry"] is True
    assert any("ngram_repetition" in i for i in stutter["issues"])

    terms = extract_consistency_glossary_candidates(
        [
            {"page_number": 1, "text": "Mr. Sharma met Justice Verma under Section 420."},
            {"page_number": 2, "text": "Later, Mr. Sharma submitted Section 420 records to Justice Verma."},
        ],
        min_occurrences=2,
    )
    assert "Mr. Sharma" in terms
    assert "Justice Verma" in terms
    assert "Section 420" in terms


# ---------------------------------------------------------------------------
# 5. Catalog, Disk-Only CT2 Downloader, CLI Humanizer Pull & Headless Guard
# ---------------------------------------------------------------------------

def test_05_catalog_ct2_disk_only_download_cli_and_headless_guard(tmp_path: Path) -> None:
    assert "indictrans2_1b" in MODEL_CATALOG
    assert "indictrans2_1b_ct2" in MODEL_CATALOG
    assert "indictrans2_1b_ct2" in ALLOWLISTED_DOWNLOAD_MODEL_IDS
    assert "qwen2.5:3b-instruct" in HUMANIZER_OLLAMA_MODELS
    assert "ctranslate2" in UPGRADE_ALLOWLISTED_PACKAGES
    assert "accelerate" in UPGRADE_ALLOWLISTED_PACKAGES
    assert set(TRANSLATION_QUALITY_MODES.keys()) == {"fast_draft", "balanced_1b", "studio_human"}
    assert "natural_book" in HUMANIZER_TONE_PROFILES and "formal_legal" in HUMANIZER_TONE_PROFILES

    # Disk-only CT2 download with mocked HF + CT2 converter never loads RAM
    mgr = ModelMemoryManager(models_root=tmp_path)
    assert mgr.active_model_id is None

    def _fake_hf(repo: str, dst: Path) -> Path:
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "config.json").write_text("{}", encoding="utf-8")
        return dst

    def _fake_ct2(src_dir: Path, dst_dir: Path, quant: str) -> Path:
        assert quant == "int8"
        dst_dir.mkdir(parents=True, exist_ok=True)
        (dst_dir / "model.bin").write_bytes(b"ct2_int8_weights")
        (dst_dir / "config.json").write_text("{}", encoding="utf-8")
        return dst_dir

    dl_res = download_model_to_disk(
        "indictrans2_1b_ct2",
        allow_download=True,
        direction="en-indic",
        models_root=tmp_path,
        hf_downloader=_fake_hf,
        ct2_converter=_fake_ct2,
    )
    assert dl_res["status"] == "downloaded_on_disk"
    assert (tmp_path / "indictrans2-ct2" / "en-indic" / "model.bin").is_file()
    assert mgr.active_model_id is None  # Still 0 MB loaded into RAM!

    # CLI --humanizer-models pull with mocked subprocess
    pulled_cmds: List[List[str]] = []

    def _fake_subproc(cmd: List[str], **kwargs: Any) -> Any:
        pulled_cmds.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout="pulled", stderr="")

    rc = dl_cli.main(["--humanizer-models", "qwen2.5:3b-instruct"], subprocess_runner=_fake_subproc)
    assert rc == 0
    assert pulled_cmds == [["ollama", "pull", "qwen2.5:3b-instruct"]]

    # Headless AST guard: zero PySide6 or ui/* imports in Phase 24 modules
    for rel in (
        "services/humanizer_engine.py",
        "services/translation_models.py",
        "translation/script_guard.py",
        "translation/indictrans2_translator.py",
        "scripts/download_models.py",
    ):
        tree = ast.parse((_REPO_ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("PySide6", "ui.")), f"Forbidden import {alias.name} in {rel}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith(("PySide6", "ui.")), f"Forbidden import {mod} in {rel}"


# ---------------------------------------------------------------------------
# 6. End-to-End Human-Quality Book AI Benchmark & CLI
# ---------------------------------------------------------------------------

def test_06_human_quality_book_benchmark_and_cli(capsys: pytest.CaptureFixture[str]) -> None:
    import scripts.run_human_quality_book_test as book_cli
    from services.humanizer_engine import run_human_quality_book_benchmark
    from translation.base_translator import TranslationOutput

    class _MockBookTranslator:
        def __init__(self) -> None:
            self.beams = 2

        def get_name(self) -> str:
            return "IndicTrans2-1B-CT2-Mock"

        def configure_decoding(self, *, num_beams: int = 2, batch_size: int = 2) -> None:
            self.beams = num_beams

        def translate_batch(self, texts: List[str], source: str, target: str) -> List[TranslationOutput]:
            samples = [
                "अध्याय 1: मानसून का पत्र",
                "जुलाई 1947 में श्री शर्मा दिल्ली में अपने शांत अध्ययन कक्ष की पीतल की खिड़की के पास खड़े होकर एक ऐसा पत्र पढ़ रहे थे जिसे आने में 14 दिन लगे थे।",
                "\"आखिरकार, सच्चाई कभी धुंधली नहीं होती,\" उन्होंने 2024 की बही को पुरानी पारिवारिक डायरी के पास रखते हुए धीमे से कहा।",
            ]
            return [
                TranslationOutput(
                    translated_text=samples[i % len(samples)],
                    source_language=source,
                    target_language=target,
                )
                for i in range(len(texts))
            ]

    def _mock_humanizer_ollama(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout: float) -> Dict[str, Any]:
        # Extract the draft paragraph and polish one phrase while preserving all numbers
        user_msg = payload["messages"][-1]["content"]
        if "1947" in user_msg:
            polished = "जुलाई 1947 की एक शाम श्री शर्मा दिल्ली में अपने शांत अध्ययन कक्ष की पीतल की खिड़की के पास खड़े वह पत्र पढ़ रहे थे जिसे पहुँचने में 14 दिन लगे थे।"
        elif "2024" in user_msg:
            polished = "\"अंततः सत्य कभी धूमिल नहीं होता,\" उन्होंने 2024 की बही को पुरानी पारिवारिक डायरी के पास सँभालकर रखते हुए धीमे स्वर में कहा।"
        else:
            polished = "अध्याय 1: मानसून की चिट्ठी"
        return {"choices": [{"message": {"content": polished}}]}

    tr = _MockBookTranslator()
    rep = run_human_quality_book_benchmark(
        tr,
        source_lang="eng",
        target_lang="hin",
        tone_profile="natural_book",
        enable_humanizer=True,
        ollama_base_url="http://127.0.0.1:11434/v1",
        http_post_fn=_mock_humanizer_ollama,
    )
    assert rep["passed"] is True
    assert rep["used_humanizer"] is True
    assert rep["script_ok"] is True
    assert rep["numbers_preserved"] is True
    assert rep["pass2_fluency_score"] >= 85
    assert "Studio 2-Pass Human Book Quality" in rep["verdict"]

    # CLI exit code 0 and num_beams bumped to 4
    rc = book_cli.main(
        ["--model", "indictrans2_1b_ct2", "--target", "hin", "--tone", "natural_book"],
        translator_override=tr,
        http_post_fn=_mock_humanizer_ollama,
    )
    assert rc == 0
    assert tr.beams == 4
    captured = capsys.readouterr()
    assert "HUMAN-QUALITY BOOK AI TEST" in captured.out
    assert "PASS 2 — HUMANIZED BOOK OUTPUT" in captured.out

