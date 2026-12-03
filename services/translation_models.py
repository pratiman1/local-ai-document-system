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
import os
import shutil
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from config.languages import SUPPORTED_LANGUAGES
from services.keychain_manager import request_credentials_scope
from translation.base_translator import TranslationError, TranslationOutput, Translator
from translation.script_guard import verify_target_script
from translation.translator_factory import get_translator

_DEFAULT_MODELS_ROOT = Path(__file__).resolve().parents[1] / "models"

DEFAULT_OLLAMA_MODELS: tuple[str, ...] = (
    "tiny-aya:3.35b",
    "qwen2.5:7b",
    "gemma2:9b",
)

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
        "name": "IndicTrans2 (AI4Bharat)",
        "engine_type": "indictrans2",
        "license": "MIT",
        "description": "Proven specialized Indian-language neural translator (22 Indic languages).",
        "local_subdir": "indictrans2",
        "hf_repos": {
            "en-indic": "ai4bharat/indictrans2-en-indic-dist-200M",
            "indic-en": "ai4bharat/indictrans2-indic-en-dist-200M",
            "indic-indic": "ai4bharat/indictrans2-indic-indic-dist-320M",
        },
        "min_disk_mb": 1500,
        "recommended_for": "Fast specialized Indian-language document translation (default).",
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
        "recommended_for": "Lightweight offline Ollama servers with modest RAM/VRAM.",
    },
    "online_ai": {
        "model_id": "online_ai",
        "name": "Online Cloud AI Translator",
        "engine_type": "online",
        "license": "Cloud API (Session Key Only)",
        "description": "Optional cloud translation via OpenAI, Gemini, Anthropic, or DeepSeek (Admin-gated).",
        "local_subdir": None,
        "min_disk_mb": 0,
        "recommended_for": "Optional cloud fallback when Admin enables Online AI.",
    },
}

ALLOWLISTED_DOWNLOAD_MODEL_IDS: frozenset[str] = frozenset(
    k for k, v in MODEL_CATALOG.items() if v["engine_type"] in ("indictrans2", "hf_local", "ollama")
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


def _probe_ollama_models(base_url: str = "http://127.0.0.1:11434", timeout: float = 1.0) -> tuple[bool, List[str]]:
    try:
        safe_base = _validate_localhost_url(base_url)
        req = urllib.request.Request(f"{safe_base}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        models = [
            str(m.get("name", "")).strip()
            for m in payload.get("models", [])
            if str(m.get("name", "")).strip()
        ]
        return True, models
    except Exception:
        return False, []


def _check_indictrans2_disk(
    source_lang: str,
    target_lang: str,
    *,
    models_root: Optional[Path] = None,
) -> Dict[str, Any]:
    direction = _required_indictrans2_direction(source_lang, target_lang)
    base = Path(models_root) if models_root is not None else _DEFAULT_MODELS_ROOT
    root = base / "indictrans2"

    missing_pkgs = [
        pkg
        for pkg, mod in (("torch", "torch"), ("transformers", "transformers"), ("IndicTransToolkit", "IndicTransToolkit"))
        if importlib.util.find_spec(mod) is None
    ]

    installed_dirs: List[str] = []
    for d in ("en-indic", "indic-en", "indic-indic"):
        d_path = root / d
        if d_path.is_dir() and any(d_path.iterdir()):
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
            from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
            try:
                self._model = AutoModelForSeq2SeqLM.from_pretrained(str(self.model_dir), local_files_only=True)
            except Exception:
                self._model = AutoModelForCausalLM.from_pretrained(str(self.model_dir), local_files_only=True)
        except Exception as exc:
            raise TranslationError(f"Failed to load {self.display_name} from `{self.model_dir}`: {exc}") from exc

    def translate(self, text: str, source: str, target: str, **kwargs: Any) -> TranslationOutput:
        clean = (text or "").strip()
        if not clean:
            return TranslationOutput(translated_text="", source_language=source, target_language=target)
        self._ensure_loaded()
        tgt_name = _lang_display_name(target)
        prompt = f"Translate into {tgt_name}:\n{clean}"
        try:
            inputs = self._tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
            out_ids = self._model.generate(**inputs, max_new_tokens=512, do_sample=False)
            decoded = self._tokenizer.decode(out_ids[0], skip_special_tokens=True).strip()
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
        return [self.translate(t, source=source, target=target, **kwargs) for t in texts]

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None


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
        with urllib.request.urlopen(req, timeout=timeout) as resp:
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
        with urllib.request.urlopen(req, timeout=timeout) as resp:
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
        proc = runner(["ollama", "pull", tag], capture_output=True, text=True, timeout=600, check=False)
        rc = getattr(proc, "returncode", 1)
        if rc != 0:
            err = (getattr(proc, "stderr", "") or getattr(proc, "stdout", "") or f"exit {rc}").strip()[:300]
            raise RuntimeError(f"Ollama pull failed for '{tag}': {err}")
        downloaded_path = f"ollama://{tag}"
    else:
        hf_repos: Dict[str, str] = spec.get("hf_repos", {})
        if mid == "indictrans2":
            repo_id = hf_repos.get(direction) or hf_repos["en-indic"]
            target_dir = base / spec["local_subdir"] / (direction if direction in hf_repos else "en-indic")
        else:
            repo_id = hf_repos["default"]
            target_dir = base / spec["local_subdir"]
        target_dir.mkdir(parents=True, exist_ok=True)

        if hf_downloader is not None:
            try:
                hf_downloader(repo_id, target_dir)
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
                hf_token = (os.environ.get("HF_TOKEN") or "").strip() or None
                snapshot_download(repo_id=repo_id, local_dir=str(target_dir), token=hf_token)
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
                raise RuntimeError(
                    f"HuggingFace download failed for `{repo_id}` -> `{target_dir}`: {exc}"
                ) from exc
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
    it2 = _check_indictrans2_disk(source_lang, target_lang, models_root=models_root)
    rows.append({
        "model_id": "indictrans2",
        "name": MODEL_CATALOG["indictrans2"]["name"],
        "license": MODEL_CATALOG["indictrans2"]["license"],
        "disk_status": it2["disk_status"],
        "disk_badge": "💾 Downloaded" if it2["downloaded"] else "⬇️ Not Downloaded",
        "memory_status": "loaded_in_memory" if active_model_id == "indictrans2" else "unloaded",
        "memory_badge": "🧠 Loaded" if active_model_id == "indictrans2" else "💤 On Disk Only",
        "disk_size_mb": it2["disk_size_mb"],
        "reason": it2["reason"],
        "remediation": it2["remediation"],
        "downloaded": it2["downloaded"],
        "direction": it2["direction"],
        "installed_directions": it2["installed_directions"],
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
        # Recommendation heuristic (prefers downloaded commercial-safe models)
        if page_count >= 15 and by_id.get("sarvam_translate", {}).get("downloaded"):
            rec_id = "sarvam_translate"
            rec_reason = f"Sarvam-Translate is downloaded on disk and ideal for long-form {page_count}-page books."
        elif by_id.get("indictrans2", {}).get("downloaded"):
            rec_id = "indictrans2"
            rec_reason = f"IndicTrans2 ({by_id['indictrans2'].get('direction', 'en-indic')}) is downloaded on disk — fast specialized default."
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
        return get_translator("indictrans2")
    if mid in ("sarvam_translate", "vak_translate"):
        spec = MODEL_CATALOG[mid]
        return LocalHFTranslator(mid, base / spec["local_subdir"], spec["name"])
    if mid == "tiny_aya_ollama":
        tag = custom_model_name.strip() or MODEL_CATALOG["tiny_aya_ollama"]["ollama_tag"]
        return OllamaTranslator(model_name=tag, base_url=ollama_base_url, http_post_fn=http_post_fn)
    if mid.startswith("ollama:"):
        m_name = custom_model_name.strip() or mid.split(":", 1)[1].strip() or "tiny-aya:3.35b"
        return OllamaTranslator(model_name=m_name, base_url=ollama_base_url, http_post_fn=http_post_fn)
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
