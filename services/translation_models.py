"""
services/translation_models.py
------------------------------
Phase 16/17: Commercial-Safe Open-Weight Translation Model Catalog, Disk-Only Server
Downloader, and Strict Lazy Load-on-Decision `ModelMemoryManager`.

Guarantees:
- ZERO models are loaded into RAM/VRAM at startup or during download.
- Only commercial-safe open-weight presets (`indictrans2`, `sarvam_translate`,
  `vak_translate`, `tiny_aya_ollama`, plus optional Admin-enabled `online_ai`).
  Meta NLLB-200 (CC BY-NC 4.0) is intentionally excluded.
- Strict allowlist enforcement on downloads; never uses `shell=True`; opt-in only.
- Single-active-model memory manager unloads any previous heavy model (`gc.collect()`
  + CUDA/MPS cache clear) before loading a newly confirmed model.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from services.safe_http import urlopen_no_redirect
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from config.languages import SUPPORTED_LANGUAGES
from services.keychain_manager import request_credentials_scope
from translation.base_translator import TranslationError, TranslationOutput, Translator
from translation.script_guard import verify_target_script
from translation.translator_factory import get_translator

_DEFAULT_MODELS_ROOT = Path(__file__).resolve().parents[1] / "models"
logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_MODELS: tuple[str, ...] = (
    "tiny-aya:3.35b",
    "qwen2.5:3b-instruct",
    "gemma3:4b",
    "qwen2.5:7b-instruct",
    "gemma2:9b",
)

HUMANIZER_OLLAMA_MODELS: Dict[str, Dict[str, str]] = {
    "qwen2.5:3b-instruct": {
        "label": "Qwen 2.5 3B Instruct (Best for 4-8 GB CPU VPS)",
        "tier": "cpu_vps",
        "ram_gb": "~2.2 GB",
    },
    "gemma3:4b": {
        "label": "Gemma 3 4B (High Literary Indic Fluency — 8-16 GB RAM)",
        "tier": "balanced",
        "ram_gb": "~3.3 GB",
    },
    "qwen2.5:7b-instruct": {
        "label": "Qwen 2.5 7B Instruct (Studio Literary Quality — 16 GB+ RAM / GPU)",
        "tier": "studio_gpu",
        "ram_gb": "~5.2 GB",
    },
}

ONLINE_TRANSLATOR_PROVIDERS: Dict[str, Dict[str, str]] = {
    "openai": {
        "label": "Online AI — OpenAI",
        "default_model": "gpt-4o-mini",
        "endpoint": "https://api.openai.com/v1/chat/completions",
    },
    "gemini": {
        "label": "Online AI — Google Gemini",
        "default_model": "gemini-2.0-flash",
        "endpoint": "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
    },
    "anthropic": {
        "label": "Online AI — Anthropic Claude",
        "default_model": "claude-3-5-haiku-latest",
        "endpoint": "https://api.anthropic.com/v1/messages",
    },
    "deepseek": {
        "label": "Online AI — DeepSeek",
        "default_model": "deepseek-chat",
        "endpoint": "https://api.deepseek.com/v1/chat/completions",
    },
}

# Commercial-safe open-weight catalog ONLY (Meta NLLB-200 CC BY-NC 4.0 excluded)
MODEL_CATALOG: Dict[str, Dict[str, Any]] = {
    "indictrans2": {
        "model_id": "indictrans2",
        "name": "IndicTrans2 200M (AI4Bharat Fast Draft)",
        "engine_type": "indictrans2",
        "license": "MIT",
        "description": "Lightweight distilled Indian-language neural translator (22 Indic languages).",
        "local_subdir": "indictrans2",
        "hf_repos": {
            "en-indic": "ai4bharat/indictrans2-en-indic-dist-200M",
            "indic-en": "ai4bharat/indictrans2-indic-en-dist-200M",
            "indic-indic": "ai4bharat/indictrans2-indic-indic-dist-320M",
        },
        "min_disk_mb": 1500,
        "est_ram_gb": 0.8,
        "recommended_for": "Fast low-RAM draft translation across 22 Indian languages.",
    },
    "indictrans2_1b": {
        "model_id": "indictrans2_1b",
        "name": "IndicTrans2 1B Flagship (AI4Bharat High Accuracy)",
        "engine_type": "indictrans2",
        "license": "MIT",
        "description": "Full 1B-parameter IndicTrans2 flagship for superior idioms, grammar & literary flow.",
        "local_subdir": "indictrans2-1b",
        "hf_repos": {
            "en-indic": "ai4bharat/indictrans2-en-indic-1B",
            "indic-en": "ai4bharat/indictrans2-indic-en-1B",
            "indic-indic": "ai4bharat/indictrans2-indic-indic-1B",
        },
        "min_disk_mb": 4500,
        "est_ram_gb": 4.5,
        "recommended_for": "16 GB+ RAM or GPU servers needing flagship 1B human-like Indian translation.",
    },
    "indictrans2_1b_ct2": {
        "model_id": "indictrans2_1b_ct2",
        "name": "IndicTrans2 1B INT8 (CTranslate2 CPU-Fast)",
        "engine_type": "indictrans2_ct2",
        "license": "MIT",
        "description": "INT8-quantized 1B flagship via CTranslate2 — 3x faster & ~1.2 GB RAM on CPU VPS.",
        "local_subdir": "indictrans2-ct2",
        "hf_repos": {
            "en-indic": "ai4bharat/indictrans2-en-indic-1B",
            "indic-en": "ai4bharat/indictrans2-indic-en-1B",
            "indic-indic": "ai4bharat/indictrans2-indic-indic-1B",
        },
        "min_disk_mb": 2500,
        "est_ram_gb": 1.4,
        "recommended_for": "Best human-quality upgrade for CPU-only VPS (4-8 GB RAM) with 4-beam search.",
    },
    "sarvam_translate": {
        "model_id": "sarvam_translate",
        "name": "Sarvam-Translate",
        "engine_type": "hf_local",
        "license": "Apache-2.0",
        "description": "High-quality long-form & structured book translation across 22 Indian languages.",
        "local_subdir": "sarvam-translate",
        "hf_repos": {"default": "sarvamai/sarvam-translate"},
        "min_disk_mb": 4500,
        "est_ram_gb": 9.0,
        "recommended_for": "Long-form books & structured documents across 22 Indian languages.",
    },
    "vak_translate": {
        "model_id": "vak_translate",
        "name": "Vāķ Translate (Shunya Labs)",
        "engine_type": "hf_local",
        "license": "Apache-2.0",
        "description": "Maximum Indian language coverage — 55 Indian languages & 2,970 language pairs.",
        "local_subdir": "vak-translate",
        "hf_repos": {"default": "shunyalabs/vak-translate"},
        "min_disk_mb": 3500,
        "est_ram_gb": 5.0,
        "recommended_for": "Extended 55-language Indian & regional pair coverage.",
    },
    "tiny_aya_ollama": {
        "model_id": "tiny_aya_ollama",
        "name": "Tiny Aya (Cohere 3.35B via Ollama)",
        "engine_type": "ollama",
        "license": "Apache-2.0 / Commercial-Safe",
        "description": "Lightweight offline Ollama model for South Asian languages (Hindi, Bengali, Tamil, Telugu, etc.).",
        "local_subdir": None,
        "ollama_tag": "tiny-aya:3.35b",
        "min_disk_mb": 2500,
        "est_ram_gb": 3.2,
        "recommended_for": "Lightweight offline Ollama servers with modest RAM/VRAM.",
    },
    "do_serverless": {
        "model_id": "do_serverless",
        "name": "DigitalOcean Serverless Inference (Admin Vault)",
        "engine_type": "do_serverless",
        "license": "Cloud API (Admin Encrypted Vault)",
        "description": "Zero-RAM cloud translation & polishing powered by the DigitalOcean Model Access Key configured in Admin & Governance.",
        "local_subdir": None,
        "min_disk_mb": 0,
        "est_ram_gb": 0.0,
        "recommended_for": "High-speed GPU-backed translation & polishing when configured by Admin in Access Keys Vault.",
    },
    "online_ai": {
        "model_id": "online_ai",
        "name": "Online Cloud AI Translator",
        "engine_type": "online",
        "license": "Cloud API (Session Key Only)",
        "description": "Optional cloud translation via OpenAI, Gemini, Anthropic, or DeepSeek (Admin-gated).",
        "local_subdir": None,
        "min_disk_mb": 0,
        "est_ram_gb": 0.0,
        "recommended_for": "Optional cloud fallback when Admin enables Online AI.",
    },
}

ALLOWLISTED_DOWNLOAD_MODEL_IDS: frozenset[str] = frozenset(
    k for k, v in MODEL_CATALOG.items() if v["engine_type"] in ("indictrans2", "indictrans2_ct2", "hf_local", "ollama")
)

_LOCALHOST_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _lang_display_name(code: str) -> str:
    clean = (code or "").strip().lower()
    if clean in SUPPORTED_LANGUAGES:
        return SUPPORTED_LANGUAGES[clean].name
    return clean.upper() or "Target Language"


def _required_indictrans2_direction(source_lang: str, target_lang: str) -> str:
    src = (source_lang or "eng").strip().lower()
    tgt = (target_lang or "hin").strip().lower()
    if src == "eng" and tgt != "eng":
        return "en-indic"
    if src != "eng" and tgt == "eng":
        return "indic-en"
    return "indic-indic"


def _validate_localhost_url(url: str) -> str:
    parsed = urllib.parse.urlparse((url or "").strip())
    if parsed.scheme not in ("http", "https"):
        raise TranslationError("Ollama URL must use http:// or https://.")
    if (parsed.hostname or "").lower() not in _LOCALHOST_HOSTS:
        raise TranslationError(
            f"Blocked non-localhost Ollama host '{parsed.hostname}'. Only localhost/127.0.0.1 is permitted."
        )
    return f"{parsed.scheme}://{parsed.netloc}"


def _dir_size_mb(path: Path) -> float:
    if not path.exists() or not path.is_dir():
        return 0.0
    total = 0
    try:
        for p in path.rglob("*"):
            if p.is_file():
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
    except OSError:
        return 0.0
    return round(total / (1024.0 * 1024.0), 1)


_OLLAMA_MODELS_CACHE_LOCK = threading.Lock()
_OLLAMA_MODELS_CACHE: Dict[Tuple[str, int], Tuple[float, bool, List[str]]] = {}
_OLLAMA_MODELS_CACHE_TTL_SEC = 15.0


def invalidate_ollama_models_cache() -> None:
    """Clears cached Ollama model list probes immediately."""
    with _OLLAMA_MODELS_CACHE_LOCK:
        _OLLAMA_MODELS_CACHE.clear()


def _probe_ollama_models(
    base_url: str = "http://127.0.0.1:11434",
    timeout: float = 1.0,
    *,
    use_cache: bool = True,
) -> tuple[bool, List[str]]:
    try:
        safe_base = _validate_localhost_url(base_url)
    except Exception:
        return False, []
    cache_key = (safe_base, id(urlopen_no_redirect))
    if use_cache:
        now_m = time.monotonic()
        with _OLLAMA_MODELS_CACHE_LOCK:
            hit = _OLLAMA_MODELS_CACHE.get(cache_key)
            if hit is not None and (now_m - hit[0]) < _OLLAMA_MODELS_CACHE_TTL_SEC:
                return hit[1], list(hit[2])
    try:
        req = urllib.request.Request(f"{safe_base}/api/tags", method="GET")
        with urlopen_no_redirect(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        models = [
            str(m.get("name", "")).strip()
            for m in payload.get("models", [])
            if str(m.get("name", "")).strip()
        ]
        result = (True, models)
    except Exception:
        result = (False, [])
    if use_cache:
        with _OLLAMA_MODELS_CACHE_LOCK:
            _OLLAMA_MODELS_CACHE[cache_key] = (time.monotonic(), result[0], list(result[1]))
    return result[0], list(result[1])


def _check_indictrans2_disk(
    source_lang: str,
    target_lang: str,
    *,
    models_root: Optional[Path] = None,
    subdir: str = "indictrans2",
    require_ct2: bool = False,
) -> Dict[str, Any]:
    direction = _required_indictrans2_direction(source_lang, target_lang)
    base = Path(models_root) if models_root is not None else _DEFAULT_MODELS_ROOT
    root = base / subdir

    req_mods = [("transformers", "transformers"), ("IndicTransToolkit", "IndicTransToolkit")]
    if require_ct2:
        req_mods.append(("ctranslate2", "ctranslate2"))
    else:
        req_mods.insert(0, ("torch", "torch"))

    missing_pkgs = [
        pkg
        for pkg, mod in req_mods
        if importlib.util.find_spec(mod) is None
    ]

    installed_dirs: List[str] = []
    for d in ("en-indic", "indic-en", "indic-indic"):
        d_path = root / d
        if d_path.is_dir():
            files = [p.name.lower() for p in d_path.iterdir() if p.is_file()]
            if require_ct2:
                if (d_path / "model.bin").is_file() or any(f.endswith(".bin") for f in files):
                    installed_dirs.append(d)
            else:
                has_weights = any(
                    f.endswith((".safetensors", ".bin", ".pt", ".onnx")) for f in files
                )
                has_meta = any(
                    "tokenizer" in f or "spm" in f or "vocab" in f or "config.json" in f or "metadata.json" in f
                    for f in files
                )
                if has_weights and has_meta:
                    installed_dirs.append(d)

    has_direction_weights = direction in installed_dirs
    downloaded = has_direction_weights and (len(missing_pkgs) == 0)
    size_mb = _dir_size_mb(root)

    if downloaded:
        disk_status = "downloaded_on_disk"
        reason = f"Weights on disk for `{direction}` ({', '.join(installed_dirs)})."
        remediation = ""
    elif missing_pkgs:
        disk_status = "not_downloaded"
        reason = f"Missing Python package(s): {', '.join(missing_pkgs)}."
        remediation = f"pip install {' '.join(missing_pkgs)}"
    else:
        disk_status = "not_downloaded"
        reason = f"Weights for `{direction}` not downloaded in `{root / direction}`."
        remediation = f"Use Admin Governance → Model Checklist to download `{direction}` to disk."

    return {
        "direction": direction,
        "installed_directions": installed_dirs,
        "missing_packages": missing_pkgs,
        "disk_status": disk_status,
        "downloaded": downloaded,
        "disk_size_mb": size_mb,
        "reason": reason,
        "remediation": remediation,
    }


def _check_hf_local_disk(subdir: str, *, models_root: Optional[Path] = None) -> Dict[str, Any]:
    base = Path(models_root) if models_root is not None else _DEFAULT_MODELS_ROOT
    target = base / subdir
    has_files = target.is_dir() and any(target.iterdir())
    missing_pkgs = [
        pkg for pkg, mod in (("torch", "torch"), ("transformers", "transformers"))
        if importlib.util.find_spec(mod) is None
    ]
    downloaded = has_files and (len(missing_pkgs) == 0)
    size_mb = _dir_size_mb(target)
    if downloaded:
        return {
            "disk_status": "downloaded_on_disk",
            "downloaded": True,
            "disk_size_mb": size_mb,
            "reason": f"Weights downloaded on disk at `{target}` ({size_mb} MB).",
            "remediation": "",
        }
    if has_files and missing_pkgs:
        return {
            "disk_status": "not_downloaded",
            "downloaded": False,
            "disk_size_mb": size_mb,
            "reason": f"Weights on disk, but missing Python package(s): {', '.join(missing_pkgs)}.",
            "remediation": f"pip install {' '.join(missing_pkgs)}",
        }
    return {
        "disk_status": "not_downloaded",
        "downloaded": False,
        "disk_size_mb": 0.0,
        "reason": f"Not downloaded yet (`{target}`).",
        "remediation": "Download to server disk from Admin Governance → Model Checklist.",
    }


# ---------------------------------------------------------------------------
# Translators (Lazy — only instantiated when user confirms load!)
# ---------------------------------------------------------------------------

class LocalHFTranslator(Translator):
    """
    Lazy local HuggingFace translator for commercial-safe open-weight models
    (`sarvam_translate`, `vak_translate`) loaded strictly from local disk (`models/<subdir>`).
    """

    def __init__(self, model_id: str, model_dir: Path, display_name: str) -> None:
        self.model_id = model_id
        self.model_dir = Path(model_dir)
        self.display_name = display_name
        self._tokenizer: Any = None
        self._model: Any = None
        self._is_causal_lm: bool = False
        self._device: str = "cpu"

    def get_name(self) -> str:
        return self.display_name

    def is_available(self) -> bool:
        return self.model_dir.is_dir() and any(self.model_dir.iterdir())

    def is_pair_supported(self, source: str, target: str) -> bool:
        return bool(source and target and source != target)

    def supported_pairs(self) -> List[tuple[str, str]]:
        codes = list(SUPPORTED_LANGUAGES.keys())
        return [(s, t) for s in codes for t in codes if s != t]

    def get_installation_instructions(self, source: str = "", target: str = "") -> str:
        return f"Download `{self.display_name}` weights to `{self.model_dir}` via Admin Governance → Model Checklist."

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        if not self.is_available():
            raise TranslationError(
                f"{self.display_name} weights are not downloaded at `{self.model_dir}`. "
                f"{self.get_installation_instructions()}"
            )
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

            # Detect optimal hardware device/dtype automatically (CPU / MPS / CUDA)
            device = "cpu"
            torch_dtype = torch.float32
            try:
                from services.hardware_accelerator import detect_hardware_profile
                hw = detect_hardware_profile()
                hw_dev = (
                    str(hw.get("device") or "").strip().lower()
                    if isinstance(hw, dict)
                    else str(getattr(hw, "device_type", "cpu")).strip().lower()
                )
                if hw_dev == "cuda":
                    device = "cuda"
                    bf16_ok = (
                        bool(hw.get("bf16_supported"))
                        if isinstance(hw, dict)
                        else bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
                    )
                    torch_dtype = torch.bfloat16 if bf16_ok else torch.float16
                elif hw_dev == "mps":
                    device = "mps"
                    torch_dtype = torch.float16
            except Exception as hw_exc:
                from services.runtime_incident_store import record_runtime_incident
                record_runtime_incident("services.translation_models", "hf_local_hw_detect", hw_exc, severity="warning")
                if getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
                    device = "cuda"
                    torch_dtype = torch.bfloat16 if getattr(torch.cuda, "is_bf16_supported", lambda: False)() else torch.float16

            load_kwargs: Dict[str, Any] = {"local_files_only": True, "torch_dtype": torch_dtype}
            if importlib.util.find_spec("accelerate") is not None:
                load_kwargs["low_cpu_mem_usage"] = True

            self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
            try:
                self._model = AutoModelForSeq2SeqLM.from_pretrained(str(self.model_dir), **load_kwargs)
                self._is_causal_lm = False
            except Exception:
                self._model = AutoModelForCausalLM.from_pretrained(str(self.model_dir), **load_kwargs)
                self._is_causal_lm = True

            if self._is_causal_lm and self._tokenizer is not None:
                self._tokenizer.padding_side = "left"
                if (
                    getattr(self._tokenizer, "pad_token_id", None) is None
                    and getattr(self._tokenizer, "eos_token_id", None) is not None
                ):
                    self._tokenizer.pad_token = self._tokenizer.eos_token

            if hasattr(self._model, "to"):
                try:
                    self._model = self._model.to(device)
                except Exception as move_exc:
                    from services.runtime_incident_store import record_runtime_incident
                    record_runtime_incident("services.translation_models", f"hf_local_move_{device}", move_exc, severity="error")
                    if device == "cuda" and os.environ.get("LOCALAI_NODE_ROLE", "").strip().lower() == "ephemeral_gpu_worker":
                        raise TranslationError(
                            f"Refusing silent CPU fallback on ephemeral GPU worker for {self.display_name}: {move_exc}"
                        ) from move_exc
                    device = "cpu"
            if hasattr(self._model, "eval"):
                self._model.eval()
            self._device = device
            logger.info("Loaded %s on device=%s dtype=%s causal=%s", self.display_name, self._device, torch_dtype, self._is_causal_lm)
        except Exception as exc:
            raise TranslationError(f"Failed to load {self.display_name} from `{self.model_dir}`: {exc}") from exc

    def _build_prompt(self, clean: str, source: str, target: str) -> str:
        tgt_name = _lang_display_name(target)
        src_name = _lang_display_name(source)
        if self._is_causal_lm and hasattr(self._tokenizer, "apply_chat_template"):
            # Sarvam-Translate (Gemma-3-4B-IT) & Vāķ Translate official instruction format
            messages = [
                {
                    "role": "system",
                    "content": (
                        f"Translate the text below from {src_name} to {tgt_name} in natural, fluent native script. "
                        "Preserve all numbers, names, and meaning. Output ONLY the translation."
                    ),
                },
                {"role": "user", "content": clean},
            ]
            try:
                return str(
                    self._tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
            except Exception:
                pass
        return f"Translate from {src_name} to {tgt_name}:\n{clean}\nTranslation:"

    def translate(self, text: str, source: str, target: str, **kwargs: Any) -> TranslationOutput:
        clean = (text or "").strip()
        if not clean:
            return TranslationOutput(translated_text="", source_language=source, target_language=target)
        self._ensure_loaded()
        prompt = self._build_prompt(clean, source, target)
        try:
            inputs = self._tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
            if self._device != "cpu" and isinstance(inputs, dict):
                inputs = {k: (v.to(self._device) if hasattr(v, "to") else v) for k, v in inputs.items()}

            input_ids = inputs.get("input_ids") if isinstance(inputs, dict) else getattr(inputs, "input_ids", None)
            input_len = int(input_ids.shape[1]) if (input_ids is not None and hasattr(input_ids, "shape") and len(input_ids.shape) >= 2) else 0

            import torch

            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": max(64, min(1024, int(kwargs.get("max_new_tokens", 512)))),
                "do_sample": False,
                "repetition_penalty": 1.08,
            }
            pad_id = getattr(self._tokenizer, "pad_token_id", None)
            if pad_id is not None:
                gen_kwargs["pad_token_id"] = pad_id
            with torch.inference_mode():
                out_ids = self._model.generate(**inputs, **gen_kwargs)
            first_seq = out_ids[0]
            # CRITICAL (Phase 24): For CausalLM (Sarvam-Translate / Vāķ), slice off prompt tokens so source is never echoed!
            if self._is_causal_lm and input_len > 0 and len(first_seq) > input_len:
                gen_tokens = first_seq[input_len:]
            else:
                gen_tokens = first_seq
            decoded = str(self._tokenizer.decode(gen_tokens, skip_special_tokens=True)).strip()
        except Exception as exc:
            raise TranslationError(f"{self.display_name} inference failed: {exc}") from exc
        if not decoded:
            raise TranslationError(f"{self.display_name} returned empty output.")
        return TranslationOutput(translated_text=decoded, source_language=source, target_language=target)

    def translate_batch(
        self,
        texts: Sequence[str],
        source: str,
        target: str,
        **kwargs: Any,
    ) -> List[TranslationOutput]:
        raw_texts = list(texts)
        results: List[Optional[TranslationOutput]] = [None] * len(raw_texts)
        non_empty: List[tuple[int, str]] = []
        for idx, t in enumerate(raw_texts):
            clean = (t or "").strip()
            if not clean:
                results[idx] = TranslationOutput(translated_text="", source_language=source, target_language=target)
            else:
                non_empty.append((idx, clean))
        if not non_empty:
            return [r for r in results if r is not None]

        self._ensure_loaded()
        if len(non_empty) <= 1 or self._device != "cuda":
            for idx, clean in non_empty:
                results[idx] = self.translate(clean, source=source, target=target, **kwargs)
            return [r if r is not None else TranslationOutput(translated_text="", source_language=source, target_language=target) for r in results]

        import torch

        batch_size = max(1, min(32, int(kwargs.get("batch_size") or 16)))
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max(64, min(1024, int(kwargs.get("max_new_tokens", 512)))),
            "do_sample": False,
            "repetition_penalty": 1.08,
        }
        pad_id = getattr(self._tokenizer, "pad_token_id", None)
        if pad_id is not None:
            gen_kwargs["pad_token_id"] = pad_id

        for start in range(0, len(non_empty), batch_size):
            chunk = non_empty[start:start + batch_size]
            prompts = [self._build_prompt(txt, source, target) for _i, txt in chunk]
            try:
                inputs = self._tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024)
                if isinstance(inputs, dict):
                    inputs = {k: (v.to(self._device) if hasattr(v, "to") else v) for k, v in inputs.items()}
                input_ids = inputs.get("input_ids") if isinstance(inputs, dict) else getattr(inputs, "input_ids", None)
                padded_input_len = (
                    int(input_ids.shape[1])
                    if (input_ids is not None and hasattr(input_ids, "shape") and len(input_ids.shape) >= 2)
                    else 0
                )
                with torch.inference_mode():
                    out_ids = self._model.generate(**inputs, **gen_kwargs)
                if self._is_causal_lm and padded_input_len > 0:
                    gen_rows = [seq[padded_input_len:] if len(seq) > padded_input_len else seq for seq in out_ids]
                else:
                    gen_rows = list(out_ids)
                decoded_rows = self._tokenizer.batch_decode(gen_rows, skip_special_tokens=True)
                for (orig_idx, orig_txt), dec in zip(chunk, decoded_rows):
                    clean_dec = str(dec or "").strip()
                    if not clean_dec:
                        results[orig_idx] = self.translate(orig_txt, source=source, target=target, **kwargs)
                    else:
                        results[orig_idx] = TranslationOutput(
                            translated_text=clean_dec,
                            source_language=source,
                            target_language=target,
                        )
            except Exception as batch_exc:
                from services.runtime_incident_store import record_runtime_incident
                record_runtime_incident("services.translation_models", "hf_local_translate_batch", batch_exc, severity="warning")
                for orig_idx, orig_txt in chunk:
                    results[orig_idx] = self.translate(orig_txt, source=source, target=target, **kwargs)

        return [
            r if r is not None else TranslationOutput(translated_text="", source_language=source, target_language=target)
            for r in results
        ]

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None


class DOServerlessTranslator(Translator):
    """Cloud translator powered by DigitalOcean Serverless Inference from the Admin Credential Vault."""

    def __init__(
        self,
        *,
        api_key: str = "",
        base_url: str = "https://inference.do-ai.run/v1",
        model_name: str = "",
        timeout: float = 60.0,
        http_post_fn: Optional[Callable[[str, Dict[str, Any], Dict[str, str], float], Dict[str, Any]]] = None,
    ) -> None:
        self._explicit_key = (api_key or "").strip()
        self._explicit_base = (base_url or "https://inference.do-ai.run/v1").strip().rstrip("/")
        self._explicit_model = (model_name or "").strip()
        self.timeout = float(timeout)
        self._http_post = http_post_fn or self._default_post

    def _resolve_runtime(self) -> Tuple[str, str, str]:
        if self._explicit_key:
            return self._explicit_key, self._explicit_base, (self._explicit_model or "llama3.3-70b-instruct")
        from services.runtime_secrets import get_runtime_secrets_service
        cfg = get_runtime_secrets_service().get_do_inference_config()
        key = str(cfg.get("api_key") or "").strip()
        base = str(cfg.get("base_url") or self._explicit_base).strip().rstrip("/")
        model = self._explicit_model or str(cfg.get("model") or "llama3.3-70b-instruct").strip()
        return key, base, model

    def get_name(self) -> str:
        _, _, mod = self._resolve_runtime()
        return f"DO Serverless ({mod})"

    def is_available(self) -> bool:
        key, _, _ = self._resolve_runtime()
        return bool(key)

    def is_pair_supported(self, source: str, target: str) -> bool:
        return bool(source and target and source != target)

    def supported_pairs(self) -> List[tuple[str, str]]:
        codes = list(SUPPORTED_LANGUAGES.keys())
        return [(s, t) for s in codes for t in codes if s != t]

    def get_installation_instructions(self, source: str = "", target: str = "") -> str:
        return "Configure & enable DigitalOcean Serverless Inference in Admin & Governance → Cloud & AI Access Keys."

    def _default_post(
        self,
        url: str,
        payload: Dict[str, Any],
        headers: Dict[str, str],
        timeout: float,
    ) -> Dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urlopen_no_redirect(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))

    def translate(self, text: str, source: str, target: str, **kwargs: Any) -> TranslationOutput:
        clean = (text or "").strip()
        if not clean:
            return TranslationOutput(translated_text="", source_language=source, target_language=target)
        key, base, model = self._resolve_runtime()
        if not key:
            raise TranslationError(
                "DigitalOcean Serverless Inference is not configured. "
                "Add your Model Access Key in Admin & Governance → Cloud & AI Access Keys."
            )
        src_name = _lang_display_name(source)
        tgt_name = _lang_display_name(target)
        payload = {
            "model": model,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        f"You are an expert literary and technical translator from {src_name} to {tgt_name}. "
                        f"Translate faithfully into natural {tgt_name} in its native script. "
                        "Preserve all numbers, dates, and formatting. Output ONLY the translation."
                    ),
                },
                {"role": "user", "content": clean},
            ],
        }
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        try:
            resp = self._http_post(f"{base}/chat/completions", payload, headers, self.timeout)
            choices = resp.get("choices") or []
            out_txt = str((choices[0].get("message") or {}).get("content") or "").strip() if choices else ""
        except Exception as exc:
            raise TranslationError(f"DigitalOcean Serverless Inference failed: {exc}") from exc
        if not out_txt:
            raise TranslationError("DigitalOcean Serverless Inference returned empty output.")
        return TranslationOutput(translated_text=out_txt, source_language=source, target_language=target)

    def translate_batch(
        self,
        texts: Sequence[str],
        source: str,
        target: str,
        **kwargs: Any,
    ) -> List[TranslationOutput]:
        return [self.translate(t, source=source, target=target, **kwargs) for t in texts]


class OllamaTranslator(Translator):
    """Offline local LLM translator powered by a localhost Ollama server (e.g. Tiny Aya 3.35B)."""

    def __init__(
        self,
        model_name: str = "tiny-aya:3.35b",
        *,
        base_url: str = "http://127.0.0.1:11434",
        timeout: float = 60.0,
        http_post_fn: Optional[Callable[[str, Dict[str, Any], Dict[str, str], float], Dict[str, Any]]] = None,
    ) -> None:
        self.model_name = (model_name or "tiny-aya:3.35b").strip()
        self.base_url = _validate_localhost_url(base_url)
        self.timeout = float(timeout)
        self._http_post = http_post_fn or self._default_post

    def get_name(self) -> str:
        return f"Ollama ({self.model_name})"

    def is_available(self) -> bool:
        return True

    def is_pair_supported(self, source: str, target: str) -> bool:
        return bool(source and target and source != target)

    def supported_pairs(self) -> List[tuple[str, str]]:
        codes = list(SUPPORTED_LANGUAGES.keys())
        return [(s, t) for s in codes for t in codes if s != t]

    def get_installation_instructions(self, source: str = "", target: str = "") -> str:
        return f"Start Ollama (`ollama serve`) and pull `{self.model_name}` (`ollama pull {self.model_name}`)."

    def _default_post(
        self,
        url: str,
        payload: Dict[str, Any],
        headers: Dict[str, str],
        timeout: float,
    ) -> Dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urlopen_no_redirect(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))

    def translate(self, text: str, source: str, target: str, **kwargs: Any) -> TranslationOutput:
        clean = (text or "").strip()
        if not clean:
            return TranslationOutput(translated_text="", source_language=source, target_language=target)

        src_name = _lang_display_name(source)
        tgt_name = _lang_display_name(target)
        sys_prompt = (
            f"You are a faithful document translator. Translate the user's text from {src_name} "
            f"into {tgt_name} in native script. Output ONLY the translated text with no explanations, "
            "no markdown fences, and no commentary."
        )
        payload = {
            "model": self.model_name,
            "stream": False,
            "options": {"temperature": 0.0, "seed": 42},
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": clean},
            ],
        }
        try:
            data = self._http_post(
                f"{self.base_url}/api/chat",
                payload,
                {"Content-Type": "application/json"},
                self.timeout,
            )
            msg = data.get("message") if isinstance(data, dict) else None
            out = str((msg or {}).get("content") or data.get("response") or "").strip()
        except Exception as exc:
            raise TranslationError(f"Ollama ({self.model_name}) translation failed: {exc}") from exc

        if not out:
            raise TranslationError(f"Ollama ({self.model_name}) returned empty translation output.")
        return TranslationOutput(translated_text=out, source_language=source, target_language=target)

    def translate_batch(
        self,
        texts: Sequence[str],
        source: str,
        target: str,
        **kwargs: Any,
    ) -> List[TranslationOutput]:
        return [self.translate(t, source=source, target=target, **kwargs) for t in texts]


class OnlineAITranslator(Translator):
    """Optional cloud AI translator using a session-only API key via `request_credentials_scope()`."""

    def __init__(
        self,
        provider: str,
        *,
        api_key: str,
        model_name: str = "",
        timeout: float = 45.0,
        http_post_fn: Optional[Callable[[str, Dict[str, Any], Dict[str, str], float], Dict[str, Any]]] = None,
    ) -> None:
        prov = (provider or "openai").strip().lower()
        if prov not in ONLINE_TRANSLATOR_PROVIDERS:
            raise TranslationError(f"Unsupported online AI translation provider: '{prov}'.")
        if not (api_key or "").strip():
            raise TranslationError(f"API key is required for Online AI provider '{prov}'.")
        self.provider = prov
        self._api_key = api_key.strip()
        self.model_name = (model_name or ONLINE_TRANSLATOR_PROVIDERS[prov]["default_model"]).strip()
        self.timeout = float(timeout)
        self._http_post = http_post_fn or self._default_post

    def get_name(self) -> str:
        return f"Online AI ({self.provider}:{self.model_name})"

    def is_available(self) -> bool:
        return bool(self._api_key)

    def is_pair_supported(self, source: str, target: str) -> bool:
        return bool(source and target and source != target)

    def supported_pairs(self) -> List[tuple[str, str]]:
        codes = list(SUPPORTED_LANGUAGES.keys())
        return [(s, t) for s in codes for t in codes if s != t]

    def get_installation_instructions(self, source: str = "", target: str = "") -> str:
        return f"Provide a valid session API key for {self.provider} in the sidebar."

    def _default_post(
        self,
        url: str,
        payload: Dict[str, Any],
        headers: Dict[str, str],
        timeout: float,
    ) -> Dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urlopen_no_redirect(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))

    def translate(self, text: str, source: str, target: str, **kwargs: Any) -> TranslationOutput:
        clean = (text or "").strip()
        if not clean:
            return TranslationOutput(translated_text="", source_language=source, target_language=target)

        src_name = _lang_display_name(source)
        tgt_name = _lang_display_name(target)
        sys_prompt = (
            f"Translate faithfully from {src_name} into {tgt_name} in native script. "
            "Output ONLY the translated text with no extra notes or formatting."
        )

        with request_credentials_scope({self.provider: self._api_key}):
            try:
                if self.provider in ("openai", "deepseek"):
                    url = ONLINE_TRANSLATOR_PROVIDERS[self.provider]["endpoint"]
                    headers = {
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {self._api_key}",
                    }
                    payload = {
                        "model": self.model_name,
                        "temperature": 0.0,
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": clean},
                        ],
                    }
                    data = self._http_post(url, payload, headers, self.timeout)
                    out = str(data["choices"][0]["message"]["content"]).strip()
                elif self.provider == "anthropic":
                    url = ONLINE_TRANSLATOR_PROVIDERS["anthropic"]["endpoint"]
                    headers = {
                        "Content-Type": "application/json",
                        "x-api-key": self._api_key,
                        "anthropic-version": "2023-06-01",
                    }
                    payload = {
                        "model": self.model_name,
                        "max_tokens": 1024,
                        "temperature": 0.0,
                        "system": sys_prompt,
                        "messages": [{"role": "user", "content": clean}],
                    }
                    data = self._http_post(url, payload, headers, self.timeout)
                    out = str(data["content"][0]["text"]).strip()
                else:
                    url = ONLINE_TRANSLATOR_PROVIDERS["gemini"]["endpoint"].format(model=self.model_name)
                    url = f"{url}?key={urllib.parse.quote(self._api_key, safe='')}"
                    headers = {"Content-Type": "application/json"}
                    payload = {
                        "contents": [{"parts": [{"text": f"{sys_prompt}\n\n{clean}"}]}],
                        "generationConfig": {"temperature": 0.0},
                    }
                    data = self._http_post(url, payload, headers, self.timeout)
                    out = str(data["candidates"][0]["content"]["parts"][0]["text"]).strip()
            except Exception as exc:
                raise TranslationError(f"Online AI ({self.provider}) translation failed: {exc}") from exc

        if not out:
            raise TranslationError(f"Online AI ({self.provider}) returned empty output.")
        return TranslationOutput(translated_text=out, source_language=source, target_language=target)

    def translate_batch(
        self,
        texts: Sequence[str],
        source: str,
        target: str,
        **kwargs: Any,
    ) -> List[TranslationOutput]:
        return [self.translate(t, source=source, target=target, **kwargs) for t in texts]


# ---------------------------------------------------------------------------
# Disk-Only Server Model Downloader (Never Loads Weights into RAM!)
# ---------------------------------------------------------------------------

def download_model_to_disk(
    model_id: str,
    *,
    allow_download: bool = False,
    direction: str = "en-indic",
    models_root: Optional[Path] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
    auth_db: Optional[Any] = None,
    actor_user_id: Optional[str] = None,
    hf_downloader: Optional[Callable[[str, Path], Path]] = None,
    subprocess_runner: Optional[Callable[..., Any]] = None,
    ct2_converter: Optional[Callable[[Path, Path, str], Path]] = None,
) -> Dict[str, Any]:
    """
    Downloads an allowlisted model's weights to server disk ONLY — NEVER loads weights
    into RAM/VRAM. Raises `ValueError` for any model_id outside `ALLOWLISTED_DOWNLOAD_MODEL_IDS`.
    """
    mid = (model_id or "").strip()
    if mid not in ALLOWLISTED_DOWNLOAD_MODEL_IDS:
        raise ValueError(
            f"Model '{mid}' is not in the commercial-safe allowlisted catalog "
            f"({sorted(ALLOWLISTED_DOWNLOAD_MODEL_IDS)})."
        )

    spec = MODEL_CATALOG[mid]

    # `direction="all"`: IndicTrans2 needs THREE separate weight folders (en-indic, indic-en,
    # indic-indic). Downloading only `en-indic` made the model look "downloaded" while Indian->English
    # and Indian->Indian jobs were blocked as "Not Installed". Fetch every direction in one call.
    if direction == "all" and isinstance(spec.get("hf_repos"), dict) and "en-indic" in spec["hf_repos"]:
        per_dir: List[Dict[str, Any]] = []
        for _dir in ("en-indic", "indic-en", "indic-indic"):
            if _dir not in spec["hf_repos"]:
                continue
            per_dir.append(
                download_model_to_disk(
                    mid,
                    allow_download=allow_download,
                    direction=_dir,
                    models_root=models_root,
                    progress_cb=progress_cb,
                    auth_db=auth_db,
                    actor_user_id=actor_user_id,
                    hf_downloader=hf_downloader,
                    subprocess_runner=subprocess_runner,
                    ct2_converter=ct2_converter,
                )
            )
        _ok = ("downloaded_on_disk", "already_downloaded", "downloaded")
        _bad = [r for r in per_dir if str(r.get("status") or "") not in _ok]
        _agg = dict(_bad[0] if _bad else per_dir[-1])
        _agg["directions"] = {d: str(r.get("status") or "") for d, r in zip(("en-indic", "indic-en", "indic-indic"), per_dir)}
        _agg["message"] = " · ".join(f"{d}: {s}" for d, s in _agg["directions"].items())
        return _agg
    env_allow = os.environ.get("LOCALAI_AUTO_DOWNLOAD_MODELS", "0").strip().lower() in ("1", "true", "yes")
    if not (allow_download or env_allow):
        return {
            "model_id": mid,
            "status": "skipped",
            "allowed": False,
            "message": "Download disabled (set LOCALAI_AUTO_DOWNLOAD_MODELS=1 or use Admin Governance button).",
        }

    base = Path(models_root) if models_root is not None else _DEFAULT_MODELS_ROOT
    base.mkdir(parents=True, exist_ok=True)

    # Free disk space check before downloading
    min_mb = int(spec.get("min_disk_mb", 1000))
    usage = shutil.disk_usage(str(base))
    free_mb = usage.free / (1024.0 * 1024.0)
    if free_mb < min_mb:
        raise RuntimeError(
            f"Insufficient disk space to download {spec['name']}: "
            f"{free_mb:.0f} MB free, at least {min_mb} MB required."
        )

    if progress_cb:
        progress_cb(f"Downloading {spec['name']} to disk (0 MB loaded into RAM)...")

    downloaded_path = ""
    if spec["engine_type"] == "ollama":
        tag = str(spec.get("ollama_tag", "tiny-aya:3.35b"))
        runner = subprocess_runner if subprocess_runner is not None else subprocess.run
        run_kw: Dict[str, Any] = {"capture_output": True, "text": True, "timeout": 600, "check": False}
        if subprocess_runner is None:
            ol_env = dict(os.environ)
            if not (ol_env.get("HOME") or "").strip():
                try:
                    import pwd as _pwd
                    ol_env["HOME"] = _pwd.getpwuid(os.getuid()).pw_dir
                except Exception:
                    ol_env["HOME"] = "/root" if (hasattr(os, "geteuid") and os.geteuid() == 0) else str(Path.home())
            run_kw["env"] = ol_env
        proc = runner(["ollama", "pull", tag], **run_kw)
        rc = getattr(proc, "returncode", 1)
        if rc != 0:
            raw_err = (getattr(proc, "stderr", "") or getattr(proc, "stdout", "") or f"exit {rc}")
            clean_err = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", raw_err)
            err_lines = [ln.strip() for ln in clean_err.splitlines() if ln.strip() and not ln.strip().startswith("pulling manifest")]
            err = (err_lines[-1] if err_lines else clean_err.strip()[-240:])[:300]
            if "file does not exist" in err.lower() or "manifest" in err.lower():
                err = (
                    f"{err} — Note: '{tag}' is not on the public Ollama registry. "
                    "Use an official model like `qwen2.5:1.5b-instruct` or `qwen2.5:3b-instruct` in Card 3 (Local Ollama)."
                )
            raise RuntimeError(f"Ollama pull failed for '{tag}': {err}")
        downloaded_path = f"ollama://{tag}"
    else:
        hf_repos: Dict[str, str] = spec.get("hf_repos", {})
        is_ct2 = spec["engine_type"] == "indictrans2_ct2"
        if mid in ("indictrans2", "indictrans2_1b", "indictrans2_1b_ct2"):
            eff_dir = direction if direction in hf_repos else "en-indic"
            repo_id = hf_repos.get(eff_dir) or hf_repos["en-indic"]
            target_dir = base / spec["local_subdir"] / eff_dir
        else:
            repo_id = hf_repos["default"]
            target_dir = base / spec["local_subdir"]
        target_dir.mkdir(parents=True, exist_ok=True)
        download_dir = (base / "_ct2_staging" / target_dir.name) if is_ct2 else target_dir
        download_dir.mkdir(parents=True, exist_ok=True)

        if hf_downloader is not None:
            try:
                hf_downloader(repo_id, download_dir)
            except Exception as exc:
                err_low = str(exc).lower()
                if "401" in err_low or "403" in err_low or "gated" in err_low or "unauthorized" in err_low:
                    return {
                        "model_id": mid,
                        "status": "requires_hf_token",
                        "allowed": True,
                        "path": "",
                        "message": f"Requires HF_TOKEN — set `HF_TOKEN` environment variable for gated repo `{repo_id}`.",
                    }
                raise
        else:
            try:
                from huggingface_hub import snapshot_download
                hf_token = None
                try:
                    from services.runtime_secrets import get_runtime_secrets_service
                    v_tok, _ = get_runtime_secrets_service().resolve("huggingface_token", require_enabled=True)
                    if v_tok:
                        hf_token = v_tok.strip()
                except Exception:
                    pass
                if not hf_token:
                    hf_token = (os.environ.get("HF_TOKEN") or "").strip() or None
                snapshot_download(repo_id=repo_id, local_dir=str(download_dir), token=hf_token)
            except Exception as exc:
                err_low = str(exc).lower()
                if "401" in err_low or "403" in err_low or "gated" in err_low or "unauthorized" in err_low:
                    return {
                        "model_id": mid,
                        "status": "requires_hf_token",
                        "allowed": True,
                        "path": "",
                        "message": (
                            f"Requires HF_TOKEN — paste your Hugging Face Token in Admin → 🔑 Cloud & AI Access Keys (Card 5) "
                            f"and accept access on `{repo_id}`."
                        ),
                    }
                raise RuntimeError(
                    f"HuggingFace download failed for `{repo_id}` -> `{download_dir}`: {exc}"
                ) from exc

        if is_ct2:
            if progress_cb:
                progress_cb(f"Quantizing {spec['name']} to CTranslate2 INT8 on disk...")
            if ct2_converter is not None:
                ct2_converter(download_dir, target_dir, "int8")
            elif hf_downloader is not None:
                # Offline mocked downloader without an explicit converter: mirror mocked files + marker
                for f in download_dir.iterdir():
                    if f.is_file():
                        shutil.copy2(f, target_dir / f.name)
                if not (target_dir / "model.bin").exists():
                    (target_dir / "model.bin").write_bytes(b"mock_ct2_int8")
                shutil.rmtree(download_dir, ignore_errors=True)
            else:
                try:
                    import ctranslate2
                    from services.hardware_accelerator import detect_hardware_profile
                    from tools.convert_indictrans2_ct2 import (
                        copy_tokenizer_and_config_assets,
                        register_indictrans_ct2_loader,
                    )

                    register_indictrans_ct2_loader()
                    _is_cuda_dl = detect_hardware_profile().get("device") == "cuda"
                    _ct2_quant = "float16" if _is_cuda_dl else "int8"
                    converter = ctranslate2.converters.TransformersConverter(
                        str(download_dir),
                        load_as_float16=_is_cuda_dl,
                        low_cpu_mem_usage=True,
                        trust_remote_code=True,
                    )
                    converter.convert(
                        output_dir=str(target_dir),
                        quantization=_ct2_quant,
                        force=True,
                    )
                    copy_tokenizer_and_config_assets(download_dir, target_dir)
                except Exception as exc:
                    raise RuntimeError(
                        f"CTranslate2 {_ct2_quant if '_ct2_quant' in locals() else 'INT8/FP16'} conversion failed for `{repo_id}` -> `{target_dir}`: {exc}"
                    ) from exc
                finally:
                    shutil.rmtree(download_dir, ignore_errors=True)
        downloaded_path = str(target_dir)

    if auth_db is not None and hasattr(auth_db, "log_event"):
        try:
            auth_db.log_event(
                tenant_id="system",
                user_id=actor_user_id or "admin",
                event_type="admin.model_download",
                outcome="success",
                details={"model_id": mid, "path": downloaded_path},
            )
        except Exception:
            pass

    return {
        "model_id": mid,
        "status": "downloaded_on_disk",
        "allowed": True,
        "path": downloaded_path,
        "message": f"Downloaded {spec['name']} to disk (`{downloaded_path}`). Not loaded into RAM.",
    }


def download_all_missing_models_background(
    *,
    models_root: Optional[Path] = None,
    model_ids: Optional[Sequence[str]] = None,
    thread_registry: Optional[Any] = None,
    auth_db: Optional[Any] = None,
    actor_user_id: str = "system",
    hf_downloader: Optional[Callable[[str, Path], Path]] = None,
    subprocess_runner: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """
    Non-blocking background daemon downloader for all missing allowlisted models (disk-only).
    Registers progress/errors in `ThreadMonitorRegistry` when provided and never blocks boot.
    Continues cleanly past gated repos (`requires_hf_token`) or individual failures.
    """
    base = Path(models_root) if models_root is not None else _DEFAULT_MODELS_ROOT
    checklist = get_model_disk_checklist(models_root=base, probe_ollama=False)
    if model_ids is not None:
        queued = [str(m).strip() for m in model_ids if str(m).strip()]
        for m in queued:
            if m not in ALLOWLISTED_DOWNLOAD_MODEL_IDS:
                raise ValueError(f"Model '{m}' is not in the commercial-safe allowlisted catalog.")
    else:
        queued = [
            row["model_id"]
            for row in checklist
            if (not row["downloaded"]) and row["model_id"] in ALLOWLISTED_DOWNLOAD_MODEL_IDS
        ]

    if not queued:
        return {"started": False, "thread_id": None, "queued_models": [], "results": [], "thread": None}

    rec_id: Optional[str] = None
    if thread_registry is not None and hasattr(thread_registry, "register_thread"):
        try:
            rec_id = thread_registry.register_thread(
                job_id=f"model_dl_{int(time.time())}",
                tenant_id="system",
                task_type="model_download",
                user_id=actor_user_id,
                stage=f"Queued: {', '.join(queued)}",
                status="running",
                thread_name="localai-model-downloader",
            )
        except Exception:
            rec_id = None

    results: List[Dict[str, Any]] = []

    def _worker() -> None:
        failures: List[str] = []
        total = len(queued)
        for idx, mid in enumerate(queued, start=1):
            if thread_registry is not None and rec_id is not None and hasattr(thread_registry, "update_thread"):
                try:
                    thread_registry.update_thread(
                        rec_id,
                        stage=f"Downloading {mid} ({idx}/{total}) to disk...",
                        progress=round((idx - 1) / float(max(1, total)), 2),
                    )
                except Exception:
                    pass
            try:
                if mid == "tiny_aya_ollama" and subprocess_runner is None and shutil.which("ollama") is None:
                    results.append({
                        "model_id": mid,
                        "status": "skipped",
                        "message": "Ollama CLI not installed on server; skipped tiny_aya_ollama.",
                    })
                    continue
                res = download_model_to_disk(
                    mid,
                    allow_download=True,
                    direction="all",
                    models_root=base,
                    auth_db=auth_db,
                    actor_user_id=actor_user_id,
                    hf_downloader=hf_downloader,
                    subprocess_runner=subprocess_runner,
                )
                results.append(res)
                if res.get("status") == "requires_hf_token":
                    failures.append(f"{mid}: Requires HF_TOKEN")
            except Exception as exc:
                results.append({"model_id": mid, "status": "failed", "message": str(exc)})
                failures.append(f"{mid}: {exc}")

        if thread_registry is not None and rec_id is not None:
            try:
                if failures and all(r.get("status") != "downloaded_on_disk" for r in results):
                    thread_registry.fail_thread(rec_id, RuntimeError("; ".join(failures)), auth_db=auth_db)
                else:
                    summary_stage = (
                        f"Completed ({len(results)} checked"
                        + (f"; notes: {'; '.join(failures)}" if failures else "")
                        + ")"
                    )
                    thread_registry.complete_thread(rec_id, stage=summary_stage[:240], auth_db=auth_db)
            except Exception:
                pass

    t = threading.Thread(target=_worker, name="localai-model-downloader", daemon=True)
    t.start()
    return {
        "started": True,
        "thread_id": rec_id,
        "queued_models": queued,
        "results": results,
        "thread": t,
    }


def get_model_disk_checklist(
    *,
    source_lang: str = "eng",
    target_lang: str = "hin",
    models_root: Optional[Path] = None,
    probe_ollama: bool = False,
    active_model_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Pure disk/metadata checklist of all commercial-safe translation models (never loads weights).
    Used by both `SelfHealingManager` and the Admin Governance UI.
    """
    rows: List[Dict[str, Any]] = []
    for it_id, it_subdir, req_ct2 in (
        ("indictrans2", "indictrans2", False),
        ("indictrans2_1b_ct2", "indictrans2-ct2", True),
        ("indictrans2_1b", "indictrans2-1b", False),
    ):
        it_chk = _check_indictrans2_disk(
            source_lang,
            target_lang,
            models_root=models_root,
            subdir=it_subdir,
            require_ct2=req_ct2,
        )
        rows.append({
            "model_id": it_id,
            "name": MODEL_CATALOG[it_id]["name"],
            "license": MODEL_CATALOG[it_id]["license"],
            "disk_status": it_chk["disk_status"],
            "disk_badge": "💾 Downloaded" if it_chk["downloaded"] else "⬇️ Not Downloaded",
            "memory_status": "loaded_in_memory" if active_model_id == it_id else "unloaded",
            "memory_badge": "🧠 Loaded" if active_model_id == it_id else "💤 On Disk Only",
            "disk_size_mb": it_chk["disk_size_mb"],
            "reason": it_chk["reason"],
            "remediation": it_chk["remediation"],
            "downloaded": it_chk["downloaded"],
            "direction": it_chk["direction"],
            "installed_directions": it_chk["installed_directions"],
        })

    for hf_id in ("sarvam_translate", "vak_translate"):
        spec = MODEL_CATALOG[hf_id]
        hf_chk = _check_hf_local_disk(spec["local_subdir"], models_root=models_root)
        rows.append({
            "model_id": hf_id,
            "name": spec["name"],
            "license": spec["license"],
            "disk_status": hf_chk["disk_status"],
            "disk_badge": "💾 Downloaded" if hf_chk["downloaded"] else "⬇️ Not Downloaded",
            "memory_status": "loaded_in_memory" if active_model_id == hf_id else "unloaded",
            "memory_badge": "🧠 Loaded" if active_model_id == hf_id else "💤 On Disk Only",
            "disk_size_mb": hf_chk["disk_size_mb"],
            "reason": hf_chk["reason"],
            "remediation": hf_chk["remediation"],
            "downloaded": hf_chk["downloaded"],
        })

    # Tiny Aya (Ollama)
    aya_spec = MODEL_CATALOG["tiny_aya_ollama"]
    aya_tag = aya_spec["ollama_tag"]
    ollama_up, ollama_tags = _probe_ollama_models(timeout=1.0) if probe_ollama else (False, [])
    aya_present = ollama_up and any(t.startswith(aya_tag.split(":")[0]) for t in ollama_tags)
    rows.append({
        "model_id": "tiny_aya_ollama",
        "name": aya_spec["name"],
        "license": aya_spec["license"],
        "disk_status": "downloaded_on_disk" if aya_present else ("service_offline" if not ollama_up else "not_downloaded"),
        "disk_badge": "💾 Downloaded" if aya_present else "⬇️ Not Downloaded",
        "memory_status": "loaded_in_memory" if active_model_id == "tiny_aya_ollama" else "unloaded",
        "memory_badge": "🧠 Loaded" if active_model_id == "tiny_aya_ollama" else "💤 On Disk Only",
        "disk_size_mb": 0.0,
        "reason": (
            f"Ollama running with `{aya_tag}`."
            if aya_present
            else f"Run `ollama serve` and `ollama pull {aya_tag}`."
        ),
        "remediation": "" if aya_present else f"ollama pull {aya_tag}",
        "downloaded": aya_present,
    })

    return rows


# ---------------------------------------------------------------------------
# Strict Lazy Single-Active-Model Memory Manager
# ---------------------------------------------------------------------------

class ModelMemoryManager:
    """
    Enforces strict lazy loading and single-active-model memory hygiene:
    - Boots with `active_model_id = None` and `active_translator = None` (0 MB loaded).
    - `detect_and_recommend()` inspects disk/metadata ONLY (never loads weights).
    - `load_model_into_memory()` unloads any previously loaded model BEFORE loading the new one.
    """

    def __init__(self, *, models_root: Optional[Path] = None) -> None:
        self.models_root = Path(models_root) if models_root is not None else _DEFAULT_MODELS_ROOT
        self._lock = threading.Lock()
        self.active_model_id: Optional[str] = None
        self.active_translator: Optional[Translator] = None
        self.last_used_mono = time.monotonic()

    def get_memory_status(self) -> Dict[str, Any]:
        return {
            "active_model_id": self.active_model_id,
            "active_engine_name": self.active_translator.get_name() if self.active_translator is not None else None,
            "loaded": self.active_translator is not None,
        }

    def detect_and_recommend(
        self,
        source_lang: str,
        target_lang: str,
        *,
        page_count: int = 1,
        allow_online_ai: bool = False,
        probe_ollama: bool = False,
        api_key: str = "",
    ) -> Dict[str, Any]:
        """
        Pure disk & metadata check — NEVER loads weights into RAM.
        Returns per-model disk/memory status + system recommendation.
        """
        checklist = get_model_disk_checklist(
            source_lang=source_lang,
            target_lang=target_lang,
            models_root=self.models_root,
            probe_ollama=probe_ollama,
            active_model_id=self.active_model_id,
        )
        if allow_online_ai:
            # Surface DigitalOcean Serverless Inference directly from Admin Encrypted Vault
            do_configured = False
            do_model_name = ""
            try:
                from services.runtime_secrets import get_runtime_secrets_service
                do_cfg = get_runtime_secrets_service().get_do_inference_config()
                do_configured = bool(do_cfg.get("configured") and do_cfg.get("api_key"))
                do_model_name = str(do_cfg.get("model") or "llama3.3-70b-instruct")
            except Exception:
                do_configured = False
            checklist.append({
                "model_id": "do_serverless",
                "name": MODEL_CATALOG["do_serverless"]["name"],
                "license": MODEL_CATALOG["do_serverless"]["license"],
                "disk_status": "ready_api" if do_configured else "needs_api_key",
                "disk_badge": f"✅ Ready (Vault · {do_model_name})" if do_configured else "🔑 Configure in Admin Vault",
                "memory_status": "loaded_in_memory" if self.active_model_id == "do_serverless" else "unloaded",
                "memory_badge": "☁️ DO Cloud API",
                "disk_size_mb": 0.0,
                "reason": (
                    f"Connected to DigitalOcean Serverless Inference (`{do_model_name}`) via Admin Vault."
                    if do_configured
                    else "Not configured in Admin & Governance → Cloud & AI Access Keys."
                ),
                "remediation": "" if do_configured else "Paste your DigitalOcean Model Access Key in Admin & Governance.",
                "downloaded": do_configured,
            })

            has_key = bool((api_key or "").strip())
            checklist.append({
                "model_id": "online_ai",
                "name": MODEL_CATALOG["online_ai"]["name"],
                "license": MODEL_CATALOG["online_ai"]["license"],
                "disk_status": "ready_api" if has_key else "needs_api_key",
                "disk_badge": "✅ Ready (API Key)" if has_key else "🔑 Needs API Key",
                "memory_status": "loaded_in_memory" if self.active_model_id == "online_ai" else "unloaded",
                "memory_badge": "🧠 Loaded" if self.active_model_id == "online_ai" else "☁️ Cloud API",
                "disk_size_mb": 0.0,
                "reason": "Session API key configured." if has_key else "Enter session API key in sidebar.",
                "remediation": "" if has_key else "Provide session API key in sidebar.",
                "downloaded": has_key,
            })

        by_id = {m["model_id"]: m for m in checklist}
        # Recommendation heuristic (prefers fast batched IndicTrans2 1B flagship first)
        if by_id.get("indictrans2_1b_ct2", {}).get("downloaded"):
            rec_id = "indictrans2_1b_ct2"
            rec_reason = "IndicTrans2 1B (CTranslate2) is downloaded — flagship 1B quality at maximum speed."
        elif by_id.get("indictrans2_1b", {}).get("downloaded"):
            rec_id = "indictrans2_1b"
            rec_reason = f"IndicTrans2 1B Flagship ({by_id['indictrans2_1b'].get('direction', 'en-indic')}) is downloaded on disk."
        elif page_count >= 15 and by_id.get("sarvam_translate", {}).get("downloaded"):
            rec_id = "sarvam_translate"
            rec_reason = f"Sarvam-Translate is downloaded on disk and ideal for long-form {page_count}-page books."
        elif by_id.get("indictrans2", {}).get("downloaded"):
            rec_id = "indictrans2"
            rec_reason = f"IndicTrans2 200M ({by_id['indictrans2'].get('direction', 'en-indic')}) is downloaded on disk — fast specialized default."
        elif by_id.get("sarvam_translate", {}).get("downloaded"):
            rec_id = "sarvam_translate"
            rec_reason = "Sarvam-Translate is downloaded on disk and ready to load."
        elif by_id.get("vak_translate", {}).get("downloaded"):
            rec_id = "vak_translate"
            rec_reason = "Vāķ Translate is downloaded on disk and ready to load."
        elif by_id.get("tiny_aya_ollama", {}).get("downloaded"):
            rec_id = "tiny_aya_ollama"
            rec_reason = "Tiny Aya (Cohere 3.35B) is active on local Ollama."
        elif allow_online_ai and by_id.get("online_ai", {}).get("downloaded"):
            rec_id = "online_ai"
            rec_reason = "Online Cloud AI is ready with your session API key."
        else:
            rec_id = "indictrans2"
            rec_reason = (
                "No local model weights downloaded yet. Download IndicTrans2 (or Sarvam-Translate / Vāķ Translate) "
                "to disk in Admin Governance → Model Checklist."
            )

        return {
            "models": checklist,
            "recommended_model_id": rec_id,
            "recommendation_reason": rec_reason,
            "active_model_id": self.active_model_id,
        }

    def unload_active_model(self) -> Dict[str, Any]:
        """Unloads the currently active model from RAM/VRAM and runs garbage collection."""
        with self._lock:
            prev_id = self.active_model_id
            if self.active_translator is not None:
                if hasattr(self.active_translator, "unload"):
                    try:
                        self.active_translator.unload()
                    except Exception:
                        pass
                self.active_translator = None
            self.active_model_id = None
            gc.collect()
            try:
                import sys as _sys
                torch = _sys.modules.get("torch")
                if torch is not None:
                    if hasattr(torch, "cuda") and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    elif (
                        hasattr(torch, "backends")
                        and hasattr(torch.backends, "mps")
                        and torch.backends.mps.is_available()
                        and hasattr(torch, "mps")
                        and hasattr(torch.mps, "current_allocated_memory")
                        and torch.mps.current_allocated_memory() > 0
                    ):
                        torch.mps.empty_cache()
            except Exception:
                pass
            return {"unloaded_model_id": prev_id, "active_model_id": None}

    unload_active = unload_active_model

    def load_model_into_memory(
        self,
        model_id: str,
        *,
        ollama_tag: str = "",
        api_key: str = "",
        provider: str = "openai",
        custom_model: str = "",
        ollama_base_url: str = "http://127.0.0.1:11434",
        http_post_fn: Optional[Callable[..., Any]] = None,
        translator_factory: Optional[Callable[[str], Translator]] = None,
    ) -> Translator:
        """
        Loads ONLY the confirmed `model_id` into memory.
        Automatically unloads any previously loaded model first to prevent OOM.
        """
        mid = (model_id or "indictrans2").strip()
        self.last_used_mono = time.monotonic()
        if self.active_model_id == mid and self.active_translator is not None:
            return self.active_translator

        if self.active_model_id is not None and self.active_model_id != mid:
            self.unload_active_model()

        with self._lock:
            if translator_factory is not None:
                tr = translator_factory(mid)
            else:
                tr = build_translator_for_selection(
                    mid,
                    api_key=api_key,
                    provider=provider,
                    custom_model_name=custom_model or ollama_tag,
                    ollama_base_url=ollama_base_url,
                    models_root=self.models_root,
                    http_post_fn=http_post_fn,
                )
            self.active_model_id = mid
            self.active_translator = tr
            return tr


# ---------------------------------------------------------------------------
# Backwards-Compatible Catalog / Builder / Smoke Test Helpers
# ---------------------------------------------------------------------------

def list_available_translation_models(
    source_lang: str,
    target_lang: str,
    *,
    allow_online_ai: bool = False,
    probe_ollama: bool = False,
    ollama_base_url: str = "http://127.0.0.1:11434",
    api_key: str = "",
    models_root: Optional[Path] = None,
    active_model_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Returns structured model catalog with disk + memory status badges."""
    mgr = ModelMemoryManager(models_root=models_root)
    mgr.active_model_id = active_model_id
    rec = mgr.detect_and_recommend(
        source_lang,
        target_lang,
        allow_online_ai=allow_online_ai,
        probe_ollama=probe_ollama,
        api_key=api_key,
    )
    out: List[Dict[str, Any]] = []
    for m in rec["models"]:
        mid = m["model_id"]
        is_loaded = (active_model_id == mid)
        if is_loaded:
            badge = "🧠 Loaded"
        elif m["downloaded"]:
            badge = "💾 Downloaded (Ready to Load)" if mid != "online_ai" else "✅ Ready"
        else:
            badge = m["disk_badge"]
        out.append({
            **m,
            "label": m["name"],
            "ready": bool(m["downloaded"]),
            "status_badge": badge,
        })
    return out


def build_translator_for_selection(
    model_id: str,
    *,
    api_key: str = "",
    provider: str = "openai",
    custom_model_name: str = "",
    ollama_base_url: str = "http://127.0.0.1:11434",
    models_root: Optional[Path] = None,
    http_post_fn: Optional[Callable[[str, Dict[str, Any], Dict[str, str], float], Dict[str, Any]]] = None,
) -> Translator:
    """Instantiates the concrete `Translator` matching a catalog `model_id`."""
    mid = (model_id or "indictrans2").strip()
    base = Path(models_root) if models_root is not None else _DEFAULT_MODELS_ROOT

    if mid == "indictrans2" or mid.startswith("indictrans2:"):
        from translation.indictrans2_translator import IndicTrans2Translator
        return IndicTrans2Translator(models_root=base / "indictrans2")
    if mid in ("indictrans2_1b", "indictrans2_1b_ct2"):
        from translation.indictrans2_translator import IndicTrans2Translator
        spec = MODEL_CATALOG[mid]
        tr = IndicTrans2Translator(
            models_root=base / spec["local_subdir"],
            fallback_models_root=base / "indictrans2",
        )
        if "LOCALAI_INDICTRANS_NUM_BEAMS" not in os.environ:
            tr.configure_decoding(num_beams=4)
        return tr
    if mid in ("sarvam_translate", "vak_translate"):
        spec = MODEL_CATALOG[mid]
        return LocalHFTranslator(mid, base / spec["local_subdir"], spec["name"])
    if mid == "tiny_aya_ollama":
        tag = custom_model_name.strip() or MODEL_CATALOG["tiny_aya_ollama"]["ollama_tag"]
        return OllamaTranslator(model_name=tag, base_url=ollama_base_url, http_post_fn=http_post_fn)
    if mid.startswith("ollama:"):
        m_name = custom_model_name.strip() or mid.split(":", 1)[1].strip() or "tiny-aya:3.35b"
        return OllamaTranslator(model_name=m_name, base_url=ollama_base_url, http_post_fn=http_post_fn)
    if mid == "do_serverless":
        return DOServerlessTranslator(
            api_key=api_key,
            model_name=custom_model_name.strip(),
            http_post_fn=http_post_fn,
        )
    if mid == "online_ai":
        return OnlineAITranslator(
            provider=provider or "openai",
            api_key=api_key,
            model_name=custom_model_name.strip(),
            http_post_fn=http_post_fn,
        )
    if mid.startswith("online:"):
        prov = mid.split(":", 1)[1].strip().lower()
        return OnlineAITranslator(
            provider=prov,
            api_key=api_key,
            model_name=custom_model_name.strip(),
            http_post_fn=http_post_fn,
        )
    raise TranslationError(f"Unknown translation model selection: '{mid}'.")


def smoke_test_translator(
    translator: Translator,
    source_lang: str,
    target_lang: str,
    *,
    sample_text: str = "Hello, welcome to our hotel.",
) -> Dict[str, Any]:
    """
    Runs a 1-sentence live smoke test on `translator` and validates the output with
    `verify_target_script(...)` so users can verify a model works in 1 click.
    """
    t0 = time.perf_counter()
    engine_name = translator.get_name() if hasattr(translator, "get_name") else type(translator).__name__
    try:
        out = translator.translate(sample_text, source=source_lang, target=target_lang)
        translated_text = (out.translated_text if hasattr(out, "translated_text") else str(out)).strip()
    except Exception as exc:
        return {
            "ok": False,
            "engine": engine_name,
            "source_text": sample_text,
            "translated_text": "",
            "script_check": {"ok": False, "reason": str(exc)},
            "error": str(exc),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    chk = verify_target_script(sample_text, translated_text, source_lang, target_lang)
    return {
        "ok": bool(chk["ok"]),
        "engine": engine_name,
        "source_text": sample_text,
        "translated_text": translated_text,
        "script_check": chk,
        "error": "" if chk["ok"] else chk["reason"],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
