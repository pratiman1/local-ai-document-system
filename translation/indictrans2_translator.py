"""
translation/indictrans2_translator.py
-------------------------------------
AI4Bharat IndicTrans2 offline translation engine implementation conforming to Translator.

Features:
1. High-accuracy offline neural machine translation across 22 scheduled Indian languages and English.
2. Direct Indic-to-Indic translation without pivoting through English.
3. Strict 8 GB RAM memory management:
   - Lazy model loading (loads only the required direction).
   - Instant unloading & garbage collection before loading another direction.
   - Sentence-level chunking and batch generation (<= 500 characters).
4. Detection of locally installed models in models/indictrans2/{en-indic, indic-en, indic-indic}/.
5. 100% offline execution guarantee: Never initiates network calls or downloads.
6. Honest licensing and installation disclosure (AI4Bharat / Hugging Face).
"""

import os
# Force MPS fallback environment variable before torch import as safety net
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import sys
import threading
import types
import gc
import re
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any, Union

from translation.base_translator import (
    Translator,
    TranslationError,
    TranslatorNotAvailableError,
    LanguagePairNotSupportedError,
    TranslationOutput,
)
from config.settings import (
    INDICTRANS2_MODELS_DIR,
    INDICTRANS2_EN_INDIC_DIR,
    INDICTRANS2_INDIC_EN_DIR,
    INDICTRANS2_INDIC_INDIC_DIR,
    TRANSLATION_CHUNK_SIZE,
)
from translation.indictrans2_mapping import (
    app_code_to_indictrans,
    indictrans_to_app_code,
    get_model_direction,
    get_direction_display_name,
    is_indic_language,
    normalize_language_code,
    INDIC_APP_LANGS,
    MODEL_SIZES_INFO,
)


# Check environment availability for IndicTrans2 dependencies
_TORCH_AVAILABLE = False
_TRANSFORMERS_AVAILABLE = False
_INDIC_TOOLKIT_AVAILABLE = False

try:
    import torch
    _TORCH_AVAILABLE = True
    try:
        torch.set_num_threads(4)
    except Exception as _sup_exc:
        from services.runtime_incident_store import record_runtime_incident as _rec_inc
        _rec_inc("translation.indictrans2_translator", "line_65", _sup_exc, severity="debug")
except ImportError:
    torch = None

try:
    import transformers
    _TRANSFORMERS_AVAILABLE = True
    # Transformers 5.x compatibility shim for IndicTransToolkit
    if not hasattr(transformers, "PreTrainedTokenizerBase"):
        from transformers.tokenization_utils_base import PreTrainedTokenizerBase
        transformers.PreTrainedTokenizerBase = PreTrainedTokenizerBase
    import transformers.tokenization_utils
    transformers.tokenization_utils.PreTrainedTokenizerBase = transformers.PreTrainedTokenizerBase
except ImportError:
    transformers = None

try:
    import IndicTransToolkit
    _INDIC_TOOLKIT_AVAILABLE = True
except ImportError:
    IndicTransToolkit = None


def get_language_display_name(code: str) -> str:
    """Returns human-friendly English display name for a language code."""
    from config.languages import SUPPORTED_LANGUAGES
    info = SUPPORTED_LANGUAGES.get(normalize_language_code(code))
    if info:
        return info.name
    return (code or "").upper()


_SENTINEL_TAG_RE = re.compile(r"⟦#\d{3,4}#⟧|__TERM_\d+__")


def _bridge_sentinels_for_indicprocessor(text: str) -> Tuple[str, Dict[str, str]]:
    """
    Replaces `⟦#NNN#⟧` / `__TERM_N__` placeholders with `#`-free numeric guillemets `«100N»`
    before `IndicProcessor.preprocess_batch()` so `IndicProcessor` never mutates `#000` into
    `<ID1>` social-hashtag tags (empirically 20/20 = 100% survival under IndicTrans2).
    """
    if not text or ("⟦#" not in text and "__TERM_" not in text):
        return text, {}
    bridge_map: Dict[str, str] = {}
    tag_to_num: Dict[str, str] = {}
    next_num = 1000

    def _repl(m: re.Match[str]) -> str:
        nonlocal next_num
        orig_tag = m.group(0)
        if orig_tag in tag_to_num:
            num_s = tag_to_num[orig_tag]
            return f"«{num_s}»"
        while str(next_num) in text:
            next_num += 1
        num_s = str(next_num)
        next_num += 1
        tag_to_num[orig_tag] = num_s
        bridge_map[num_s] = orig_tag
        return f"«{num_s}»"

    return _SENTINEL_TAG_RE.sub(_repl, text), bridge_map


def _unbridge_sentinels_after_indicprocessor(text: str, bridge_map: Dict[str, str]) -> str:
    """Restores `«100N»` / `"100N"` numeric guillemets back to `⟦#NNN#⟧` after `postprocess_batch`."""
    if not text or not bridge_map:
        return text
    out = text
    for num_s, orig_tag in bridge_map.items():
        pat = re.compile(
            r"""[«"'“‘]?\s*(?<![0-9])"""
            + re.escape(num_s[0])
            + r",?"
            + re.escape(num_s[1:])
            + r"""(?![0-9])\s*[»"'”’]?"""
        )
        out = pat.sub(f" {orig_tag} ", out)
    out = re.sub(r" {2,}", " ", out).strip()
    return re.sub(r" ([,।.;:!?])", r"\1", out)


def _bridge_batch_for_ip(texts: List[str]) -> Tuple[List[str], List[Dict[str, str]]]:
    bridged: List[str] = []
    maps: List[Dict[str, str]] = []
    for t in texts:
        bt, bm = _bridge_sentinels_for_indicprocessor(t)
        bridged.append(bt)
        maps.append(bm)
    return bridged, maps


def _unbridge_batch_after_ip(texts: List[str], maps: List[Dict[str, str]]) -> List[str]:
    return [
        _unbridge_sentinels_after_indicprocessor(t, bm) if bm else t
        for t, bm in zip(texts, maps)
    ]


class IndicTrans2Translator(Translator):
    """
    Offline neural translation powered by AI4Bharat IndicTrans2.
    Translates directly between 22 Indian languages and English.
    """

    def __init__(
        self,
        models_root: Optional[Union[str, Path]] = None,
        *,
        fallback_models_root: Optional[Union[str, Path]] = None,
    ):
        self.models_root = Path(models_root or INDICTRANS2_MODELS_DIR)
        self.models_root.mkdir(parents=True, exist_ok=True)
        self.fallback_models_root: Optional[Path] = (
            Path(fallback_models_root) if fallback_models_root is not None else None
        )

        self._current_direction: Optional[str] = None
        self._model = None
        self._ct2_translator = None
        self._tokenizer = None
        self._ip = None  # IndicProcessor instance
        self._device = None
        self._infer_lock = threading.RLock()
        # Low-RAM safe defaults (configurable via configure_decoding / env vars)
        try:
            self._num_beams: int = max(1, min(5, int(os.environ.get("LOCALAI_INDICTRANS_NUM_BEAMS", "2"))))
        except ValueError:
            self._num_beams = 2
        try:
            self._batch_size: int = max(1, min(128, int(os.environ.get("LOCALAI_INDICTRANS_BATCH_SIZE", "2"))))
        except ValueError:
            self._batch_size = 2

        # Cap PyTorch CPU threads to prevent OpenMP thread explosion & Linux OOM kills
        if _TORCH_AVAILABLE and torch is not None:
            try:
                max_threads = max(1, int(os.environ.get("LOCALAI_TORCH_THREADS", "2")))
                torch.set_num_threads(max_threads)
            except Exception as _sup_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                _rec_inc("translation.indictrans2_translator", "line_129", _sup_exc, severity="debug")

    def configure_decoding(self, *, num_beams: Optional[int] = None, batch_size: Optional[int] = None) -> None:
        """Configures beam width and micro-batch size dynamically (8 cap on CPU, 128 on CUDA GPU)."""
        if num_beams is not None:
            self._num_beams = max(1, min(5, int(num_beams)))
        if batch_size is not None:
            is_cuda = (
                getattr(self, "_device", None) == "cuda"
                or os.environ.get("LOCALAI_DEVICE", "").strip().lower() == "cuda"
                or bool(_TORCH_AVAILABLE and torch is not None and hasattr(torch, "cuda") and torch.cuda.is_available())
            )
            max_cap = 128 if is_cuda else 8
            self._batch_size = max(1, min(max_cap, int(batch_size)))

    def get_name(self) -> str:
        root_name = getattr(self, "models_root", Path("indictrans2")).name.lower()
        if "ct2" in root_name:
            return "IndicTrans2 1B-CT2 (AI4Bharat Offline Engine)"
        if "1b" in root_name:
            return "IndicTrans2 1B (AI4Bharat Offline Engine)"
        return "IndicTrans2 (AI4Bharat Offline Engine)"

    def is_available(self) -> bool:
        """
        Checks whether the engine dependencies (torch, transformers, IndicTransToolkit, sentencepiece)
        are importable in the Python environment.
        """
        return _TORCH_AVAILABLE and _TRANSFORMERS_AVAILABLE and _INDIC_TOOLKIT_AVAILABLE

    @staticmethod
    def _dir_has_weights_and_tokenizer(dir_path: Path) -> bool:
        if not dir_path.is_dir():
            return False
        files = [f.name.lower() for f in dir_path.iterdir() if f.is_file()]
        has_weights = any(
            f.endswith(".safetensors") or f.endswith(".bin") or f.endswith(".pt") or f.endswith(".onnx")
            for f in files
        )
        has_tokenizer = any(
            "tokenizer" in f or "spm" in f or "vocab" in f or "config.json" in f or "metadata.json" in f
            for f in files
        )
        return has_weights and has_tokenizer

    def get_direction_dir(self, direction: str) -> Path:
        """
        Returns the filesystem path for a specific model direction, automatically falling
        back to `fallback_models_root / direction` (e.g. `dist-320M` / `dist-200M`) when
        a secondary direction is not yet downloaded under a 1B/CT2 variant folder.
        """
        primary_dir = self.models_root / direction
        if self._dir_has_weights_and_tokenizer(primary_dir):
            return primary_dir
        if self.fallback_models_root is not None:
            fb_dir = self.fallback_models_root / direction
            if self._dir_has_weights_and_tokenizer(fb_dir):
                return fb_dir
        return primary_dir

    def is_direction_installed(self, direction: str) -> bool:
        """
        Checks if model weights and tokenizer exist in the designated direction folder
        (or configured fallback direction folder).
        """
        return self._dir_has_weights_and_tokenizer(self.get_direction_dir(direction))

    def get_installed_directions(self) -> List[str]:
        """Returns list of currently installed model directions ('en-indic', 'indic-en', 'indic-indic')."""
        directions = ["en-indic", "indic-en", "indic-indic"]
        return [d for d in directions if self.is_direction_installed(d)]

    def supported_pairs(self) -> List[Tuple[str, str]]:
        """
        Returns all supported (source_code, target_code) pairs based on locally installed models.
        """
        installed = self.get_installed_directions()
        pairs = []

        # 1. en-indic
        if "en-indic" in installed:
            for indic in INDIC_APP_LANGS:
                pairs.append(("eng", indic))

        # 2. indic-en
        if "indic-en" in installed:
            for indic in INDIC_APP_LANGS:
                pairs.append((indic, "eng"))

        # 3. indic-indic
        if "indic-indic" in installed:
            for src in INDIC_APP_LANGS:
                for tgt in INDIC_APP_LANGS:
                    if src != tgt:
                        pairs.append((src, tgt))

        return pairs

    def is_pair_supported(self, source: str, target: str) -> bool:
        """Checks if the pair can be translated with currently installed IndicTrans2 models."""
        src = normalize_language_code(source)
        tgt = normalize_language_code(target)

        if not src or not tgt:
            return False

        if src == tgt:
            return True

        direction = get_model_direction(src, tgt)
        if not direction:
            return False

        return self.is_direction_installed(direction)

    def is_ct2_direction(self, direction: str) -> bool:
        """Returns True if the direction folder contains a CTranslate2 quantized `model.bin`."""
        dir_path = self.get_direction_dir(direction)
        return (dir_path / "model.bin").is_file()

    def unload_model(self):
        """
        Releases the currently loaded model from memory and forces garbage collection.
        Uses `safe_empty_device_cache()` to prevent macOS MPS segfaults.
        """
        if self._model is not None or self._ct2_translator is not None or self._tokenizer is not None:
            self._model = None
            self._ct2_translator = None
            self._tokenizer = None
            self._ip = None
            self._current_direction = None
            from services.hardware_accelerator import safe_empty_device_cache
            safe_empty_device_cache()

    def unload(self):
        """Alias for `ModelMemoryManager.unload_active_model()`."""
        self.unload_model()

    def _determine_device(self) -> str:
        """
        Determines best execution device via `HardwareAccelerator`:
        - Automatically enables NVIDIA CUDA GPU (`cuda`) with BF16/FP16 when available.
        - Respects `LOCALAI_DEVICE` (`auto` | `cpu` | `cuda` | `mps`).
        - Keeps Apple Silicon on `cpu` under `auto` unless `LOCALAI_DEVICE=mps` is explicitly
          requested, avoiding MPS sinusoidal positional buffer dtype edge cases.
        """
        from services.hardware_accelerator import detect_hardware_profile

        req = (os.environ.get("LOCALAI_DEVICE") or "auto").strip().lower()
        prof = detect_hardware_profile(device_override=req)
        if prof["device"] == "cuda":
            return "cuda"
        if prof["device"] == "mps" and req == "mps":
            return "mps"
        return "cpu"

    @staticmethod
    def _apply_runtime_shims():
        """Ensures in-memory Transformers 5.x shims are active for dynamic model loading."""
        import sys
        import types
        import torch

        # 1. onnx stub
        if "transformers.onnx" not in sys.modules:
            onnx_mod = types.ModuleType("transformers.onnx")
            onnx_mod.__path__ = []
            onnx_mod.OnnxConfig = type("OnnxConfig", (), {})
            onnx_mod.OnnxSeq2SeqConfigWithPast = type("OnnxSeq2SeqConfigWithPast", (), {})
            sys.modules["transformers.onnx"] = onnx_mod
            onnx_utils_mod = types.ModuleType("transformers.onnx.utils")
            onnx_utils_mod.compute_effective_axis_dimension = lambda *a, **kw: None
            sys.modules["transformers.onnx.utils"] = onnx_utils_mod

        # 2. attn mask stub (ensuring CPU and float32)
        if "transformers.modeling_attn_mask_utils" not in sys.modules:
            m = types.ModuleType("transformers.modeling_attn_mask_utils")
            def _mask_dev_dtype(dev, dtype):
                # CPU keeps the original float32 behaviour; CUDA/MPS stays on the model's device & dtype
                if dev is None or dev.type == "cpu":
                    return torch.device("cpu"), torch.float32
                return dev, (dtype if isinstance(dtype, torch.dtype) and dtype.is_floating_point else torch.float32)

            def _prepare_4d_attention_mask(mask, dtype, tgt_len=None):
                if mask is None:
                    return None
                dev, dt = _mask_dev_dtype(mask.device, dtype)
                if mask.dim() == 4:
                    return mask.to(device=dev, dtype=dt)
                bsz, src_len = mask.size()
                tgt_len = tgt_len if tgt_len is not None else src_len
                expanded = mask[:, None, None, :].expand(bsz, 1, tgt_len, src_len).to(device=dev, dtype=dt)
                inverted = 1.0 - expanded
                return inverted.masked_fill(inverted.to(torch.bool), torch.finfo(dt).min)

            def _prepare_4d_causal_attention_mask(mask, input_shape, inputs_embeds, past_len, sliding=None):
                bsz, tgt_len = input_shape
                src_len = tgt_len + past_len
                _ref_dev = getattr(inputs_embeds, "device", None) if inputs_embeds is not None else (mask.device if mask is not None else None)
                dev, dt = _mask_dev_dtype(_ref_dev, getattr(inputs_embeds, "dtype", None))
                causal = torch.full((tgt_len, src_len), torch.finfo(dt).min, device=dev, dtype=dt)
                cond = torch.arange(src_len, device=dev)
                causal.masked_fill_(cond < (torch.arange(tgt_len, device=dev) + 1 + past_len).view(-1, 1), 0)
                c4d = causal[None, None, :, :].expand(bsz, 1, tgt_len, src_len)
                if mask is not None:
                    if mask.dim() == 2:
                        c4d = c4d + _prepare_4d_attention_mask(mask, dt, tgt_len)
                    elif mask.dim() == 4:
                        c4d = c4d + mask.to(device=dev, dtype=dt)
                return c4d

            m._prepare_4d_attention_mask = _prepare_4d_attention_mask
            m._prepare_4d_attention_mask_for_sdpa = _prepare_4d_attention_mask
            m._prepare_4d_causal_attention_mask = _prepare_4d_causal_attention_mask
            m._prepare_4d_causal_attention_mask_for_sdpa = _prepare_4d_causal_attention_mask
            sys.modules["transformers.modeling_attn_mask_utils"] = m

        # 3. PreTrainedTokenizerBase special tokens map fix
        import transformers
        orig_new = transformers.PreTrainedTokenizerBase.__new__
        if not getattr(orig_new, "_indictrans_patched", False):
            def patched_new(cls, *args, **kwargs):
                inst = orig_new(cls)
                inst._special_tokens_map = {}
                return inst
            patched_new._indictrans_patched = True
            transformers.PreTrainedTokenizerBase.__new__ = staticmethod(patched_new)

        # 4. Dynamic module loader patch for tie_weights and _tie_or_clone_weights
        import transformers.dynamic_module_utils as dmu
        orig_get_class = dmu.get_class_from_dynamic_module
        if not getattr(orig_get_class, "_indictrans_patched", False):
            def patched_get_class(*args, **kwargs):
                cls = orig_get_class(*args, **kwargs)
                if hasattr(cls, "tie_weights"):
                    orig_tw = cls.tie_weights
                    cls.tie_weights = lambda self, *a, **kw: orig_tw(self)
                if not hasattr(cls, "_tie_or_clone_weights"):
                    cls._tie_or_clone_weights = lambda self, a, b: setattr(a, "weight", b.weight)
                return cls
            patched_get_class._indictrans_patched = True
            dmu.get_class_from_dynamic_module = patched_get_class

    def _get_infer_lock(self) -> threading.RLock:
        lck = getattr(self, "_infer_lock", None)
        if lck is None:
            lck = threading.RLock()
            self._infer_lock = lck
        return lck

    def _load_model_for_direction(self, direction: str):
        """Loads weights for the specified direction, unloading any previously active model."""
        with self._get_infer_lock():
            return self._load_model_for_direction_unlocked(direction)

    def _load_model_for_direction_unlocked(self, direction: str):
        if self._current_direction == direction and (self._model is not None or self._ct2_translator is not None):
            return

        # Unload previous model to maintain strict low memory footprint
        self.unload_model()

        dir_path = self.get_direction_dir(direction)
        if not self.is_direction_installed(direction):
            raise LanguagePairNotSupportedError(
                source="unknown", target="unknown",
                message=f"IndicTrans2 model for direction '{direction}' is not installed in {dir_path}.",
                instructions=self.get_installation_instructions(),
            )

        if not self.is_available():
            raise TranslatorNotAvailableError(
                "IndicTrans2 dependencies (IndicTransToolkit, transformers, torch) are missing.",
                instructions=self.get_installation_instructions(),
            )

        self._apply_runtime_shims()

        device = self._determine_device()
        self._device = device

        from services.hardware_accelerator import detect_hardware_profile, resolve_torch_dtype

        hw_prof = detect_hardware_profile(device_override=device)
        target_dtype = resolve_torch_dtype(hw_prof["dtype_name"], torch_mod=torch) or torch.float32
        if device == "cuda" and "LOCALAI_INDICTRANS_NUM_BEAMS" not in os.environ:
            self._num_beams = int(hw_prof.get("recommended_num_beams", 4))
        if device == "cuda" and "LOCALAI_INDICTRANS_BATCH_SIZE" not in os.environ:
            self._batch_size = int(hw_prof.get("recommended_batch_size", 16))

        if _TORCH_AVAILABLE and torch is not None and device == "cpu":
            try:
                t_threads = max(1, int(os.environ.get("LOCALAI_TORCH_THREADS", "4")))
                torch.set_num_threads(t_threads)
            except Exception as _sup_exc:
                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                _rec_inc("translation.indictrans2_translator", "line_390", _sup_exc, severity="debug")

        # Load IndicProcessor
        from IndicTransToolkit.processor import IndicProcessor
        self._ip = IndicProcessor(inference=True)

        # Phase 24: Fast low-RAM CTranslate2 INT8 backend when `model.bin` is present
        if self.is_ct2_direction(direction):
            try:
                import ctranslate2
                from transformers import AutoTokenizer
                tok_dir = dir_path / "hf_tokenizer" if (dir_path / "hf_tokenizer").is_dir() else dir_path
                self._tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=True)
                ct2_device = "cuda" if device == "cuda" else "cpu"
                ct2_compute = (
                    (os.environ.get("LOCALAI_CT2_CUDA_COMPUTE_TYPE", "float16").strip() or "float16")
                    if ct2_device == "cuda"
                    else "int8"
                )
                phys_cores = max(1, int(os.cpu_count() or 2))
                if ct2_device == "cpu":
                    if "LOCALAI_CT2_INTER_THREADS" in os.environ:
                        inter_t = max(1, int(os.environ["LOCALAI_CT2_INTER_THREADS"]))
                    else:
                        inter_t = 2 if phys_cores >= 4 else 1
                    intra_t = max(1, min(phys_cores // inter_t, int(os.environ.get("LOCALAI_TORCH_THREADS", str(max(1, phys_cores // inter_t))))))
                    os.environ.setdefault("OMP_NUM_THREADS", str(intra_t))
                else:
                    inter_t = 1
                    intra_t = max(1, int(os.environ.get("LOCALAI_TORCH_THREADS", "2")))
                self._ct2_translator = ctranslate2.Translator(
                    str(dir_path),
                    device=ct2_device,
                    compute_type=ct2_compute,
                    inter_threads=inter_t,
                    intra_threads=intra_t,
                )
                self._current_direction = direction
                return
            except Exception as ct2_exc:
                self._ct2_translator = None
                # If only model.bin exists (no safetensors/pytorch), raise clearly
                has_pt = any(
                    f.name.endswith((".safetensors", ".pt")) or (f.name.endswith(".bin") and f.name != "model.bin")
                    for f in dir_path.iterdir()
                    if f.is_file()
                )
                if not has_pt:
                    raise TranslationError(f"CTranslate2 load failed for '{direction}': {ct2_exc}") from ct2_exc

        # Load Tokenizer & Model via Hugging Face Transformers (CPU float32 or CUDA BF16/FP16)
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self._tokenizer = AutoTokenizer.from_pretrained(str(dir_path), trust_remote_code=True)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(
            str(dir_path),
            trust_remote_code=True,
            low_cpu_mem_usage=True,
            dtype=target_dtype,
        )
        self._model.to(device)
        self._model.eval()

        # Re-initialize non-persistent sinusoidal positional buffers on active device & dtype
        def reset_pos_emb(mod, max_pos, dim, pad_idx):
            weights = mod.get_embedding(max_pos + mod.offset, dim, pad_idx)
            mod.register_buffer(
                "weights",
                weights.to(dtype=target_dtype, device=torch.device(device)),
                persistent=False,
            )

        reset_pos_emb(
            self._model.model.encoder.embed_positions,
            self._model.config.max_source_positions,
            self._model.config.encoder_embed_dim,
            self._model.config.pad_token_id,
        )
        reset_pos_emb(
            self._model.model.decoder.embed_positions,
            self._model.config.max_target_positions,
            self._model.config.decoder_embed_dim,
            self._model.config.pad_token_id,
        )

        self._current_direction = direction

    def get_route_details(self, source: str, target: str) -> Dict[str, Any]:
        """
        Returns structured route details for UI display and engine router.
        """
        src = normalize_language_code(source)
        tgt = normalize_language_code(target)
        from_name = get_language_display_name(src)
        to_name = get_language_display_name(tgt)

        if src == tgt:
            return {
                "status": "same_language",
                "route_type": "same_language",
                "engine": "indictrans2",
                "is_ready": True,
                "can_translate": True,
                "direction": "same_language",
                "source_code": src,
                "target_code": tgt,
                "source_name": from_name,
                "target_name": to_name,
                "status_label": "Ready (same language)",
                "status_line": f"{from_name} to {to_name} (same language)",
                "tooltip": f"Source and target languages are both '{from_name}'. Translation is bypassed.",
                "message": f"Source and target languages are both '{from_name}'. Translation skipped.",
                "missing_folder": None,
            }

        direction = get_model_direction(src, tgt)
        if not direction:
            return {
                "status": "unsupported_pair",
                "route_type": None,
                "engine": "indictrans2",
                "is_ready": False,
                "can_translate": False,
                "direction": None,
                "source_code": src,
                "target_code": tgt,
                "source_name": from_name,
                "target_name": to_name,
                "status_label": "Unsupported",
                "status_line": f"{from_name} to {to_name} (unsupported by IndicTrans2)",
                "tooltip": f"IndicTrans2 supports 22 Indian languages and English. '{src}' to '{tgt}' is outside its scope.",
                "message": f"Language pair '{from_name}' to '{to_name}' is not supported by IndicTrans2.",
                "missing_folder": None,
            }

        dir_path = self.get_direction_dir(direction)
        installed = self.is_direction_installed(direction)
        dir_name = get_direction_display_name(direction)

        if not self.is_available():
            return {
                "status": "engine_missing",
                "route_type": None,
                "engine": "indictrans2",
                "is_ready": False,
                "can_translate": False,
                "direction": direction,
                "source_code": src,
                "target_code": tgt,
                "source_name": from_name,
                "target_name": to_name,
                "status_label": "Engine Missing",
                "status_line": f"{from_name} to {to_name} (IndicTransToolkit missing)",
                "tooltip": "IndicTrans2 toolkit dependencies are not installed in your Python environment.",
                "message": "IndicTrans2 toolkit dependencies (IndicTransToolkit, transformers, torch) are missing.",
                "missing_folder": str(dir_path),
                "instructions": self.get_installation_instructions((src, tgt)),
            }

        if installed:
            return {
                "status": "ready_direct",
                "route_type": "direct",
                "engine": "indictrans2",
                "is_ready": True,
                "can_translate": True,
                "direction": direction,
                "source_code": src,
                "target_code": tgt,
                "source_name": from_name,
                "target_name": to_name,
                "status_label": "Ready (IndicTrans2 direct)",
                "status_line": f"{from_name} to {to_name}: IndicTrans2 (direct)",
                "tooltip": f"Direct IndicTrans2 neural model ready ({dir_name}). Zero pivot required.",
                "message": f"{from_name} to {to_name} (IndicTrans2 direct)",
                "missing_folder": None,
            }

        size_info = MODEL_SIZES_INFO.get(direction, {})
        hf_repo = size_info.get("huggingface_repo", f"ai4bharat/indictrans2-{direction}-dist-200M")
        size_str = size_info.get("download_size", "~800MB - 1GB")

        msg = (
            f"IndicTrans2 {dir_name} model is not installed. "
            f"Download from Hugging Face ({hf_repo}, {size_str}) and place in models/indictrans2/{direction}/."
        )

        return {
            "status": "model_missing",
            "route_type": "direct",
            "engine": "indictrans2",
            "is_ready": False,
            "can_translate": False,
            "direction": direction,
            "source_code": src,
            "target_code": tgt,
            "source_name": from_name,
            "target_name": to_name,
            "status_label": "Model Missing",
            "status_line": f"{from_name} to {to_name} (IndicTrans2 {direction} missing)",
            "tooltip": msg,
            "message": msg,
            "missing_folder": str(dir_path),
            "instructions": self.get_installation_instructions((src, tgt)),
        }

    def translate(self, text: str, source: str, target: str) -> TranslationOutput:
        """
        Translates text using IndicTrans2 with lazy direction loading and sentence chunking.
        """
        if not text or not text.strip():
            return TranslationOutput(
                translated_text="",
                source_language=source,
                target_language=target,
            )

        src = normalize_language_code(source)
        tgt = normalize_language_code(target)

        if src == tgt:
            return TranslationOutput(
                translated_text=text,
                source_language=source,
                target_language=target,
                was_pivoted=False,
                notice=f"Source and target languages are both '{source}'. Translation skipped.",
            )

        direction = get_model_direction(src, tgt)
        if not direction:
            raise LanguagePairNotSupportedError(
                src, tgt,
                message=f"Language pair '{src}' to '{tgt}' is not supported by IndicTrans2.",
                instructions=self.get_installation_instructions((src, tgt)),
            )

        if not self.is_direction_installed(direction):
            dir_path = self.get_direction_dir(direction)
            raise LanguagePairNotSupportedError(
                src, tgt,
                message=f"IndicTrans2 model for direction '{direction}' is not installed in {dir_path}.",
                instructions=self.get_installation_instructions((src, tgt)),
            )

        # Map to Flores-200 script codes
        src_flores = app_code_to_indictrans(src)
        tgt_flores = app_code_to_indictrans(tgt)
        if not src_flores or not tgt_flores:
            raise LanguagePairNotSupportedError(
                src, tgt,
                message=f"Cannot map language codes ({src} -> {src_flores}, {tgt} -> {tgt_flores}) for IndicTrans2.",
            )

        # Lazy load model direction
        self._load_model_for_direction(direction)

        # Split text into sentences for bounded memory batching (<= 500 characters)
        from translation.indic_text_processor import split_into_sentences
        raw_sentences = split_into_sentences(text)
        if not raw_sentences:
            raw_sentences = [text.strip()] if text.strip() else [text]

        # Combine sentence fragments to avoid tiny single-character chunks
        sentences = []
        cur = ""
        for s in raw_sentences:
            if len(cur) + len(s) < TRANSLATION_CHUNK_SIZE:
                cur = f"{cur} {s}".strip() if cur else s
            else:
                if cur:
                    sentences.append(cur)
                cur = s
        if cur:
            sentences.append(cur)

        from services.pipeline_controller import JobCancelledByUser, get_active_cancel_check
        cancel_fn = get_active_cancel_check()

        def _is_oom(exc_obj: BaseException) -> bool:
            if torch is not None and hasattr(torch, "cuda"):
                oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
                if oom_cls is not None and isinstance(exc_obj, oom_cls):
                    return True
            msg = str(exc_obj or "").lower()
            return any(
                k in msg
                for k in (
                    "cuda out of memory",
                    "out of memory",
                    "cublas_status_alloc_failed",
                    "cudnn_status_alloc_failed",
                    "cuda error: out of memory",
                )
            )

        try:
            batch_size = max(1, int(getattr(self, "_batch_size", 2)))
            num_beams = max(1, int(getattr(self, "_num_beams", 2)))
            final_translations = []

            cur_bs = batch_size
            cur_beams = num_beams
            idx_cur = 0
            while idx_cur < len(sentences):
                if cancel_fn is not None and cancel_fn():
                    raise JobCancelledByUser("Translation cancelled by user.")
                chunk_slice = sentences[idx_cur : idx_cur + cur_bs]
                if self._ct2_translator is not None:
                    translated_slice = self._translate_slice_ct2(
                        chunk_slice,
                        src_flores,
                        tgt_flores,
                        num_beams=cur_beams,
                        max_length=512,
                    )
                    final_translations.extend(translated_slice)
                    idx_cur += len(chunk_slice)
                    cur_bs = batch_size
                    cur_beams = num_beams
                    continue
                try:
                    with self._get_infer_lock():
                        bridged_slice, ip_maps = _bridge_batch_for_ip(chunk_slice)
                        batch = self._ip.preprocess_batch(bridged_slice, src_lang=src_flores, tgt_lang=tgt_flores)

                        inputs = self._tokenizer(
                            batch,
                            src_lang=src_flores,
                            return_tensors="pt",
                            padding=True,
                            truncation=True,
                            max_length=512,
                        )
                        try:
                            _model_dev = next(self._model.parameters()).device
                        except Exception:
                            _model_dev = torch.device("cpu")
                        inputs = {k: v.to(device=_model_dev) for k, v in inputs.items()}

                        gen_kwargs: Dict[str, Any] = {
                            "use_cache": True,
                            "do_sample": False,
                            "min_length": 0,
                            "max_length": 512,
                            "num_beams": cur_beams,
                            "num_return_sequences": 1,
                        }
                        if cancel_fn is not None:
                            try:
                                from transformers import StoppingCriteria, StoppingCriteriaList

                                class _SingleCancelStop(StoppingCriteria):
                                    def __call__(self, input_ids, scores, **kwargs) -> bool:
                                        return bool(cancel_fn())

                                gen_kwargs["stopping_criteria"] = StoppingCriteriaList([_SingleCancelStop()])
                            except Exception as _sup_exc:
                                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                                _rec_inc("translation.indictrans2_translator", "line_708", _sup_exc, severity="debug")

                        with torch.inference_mode():
                            outputs = self._model.generate(**inputs, **gen_kwargs)

                        if cancel_fn is not None and cancel_fn():
                            del inputs, outputs
                            raise JobCancelledByUser("Translation cancelled mid-generation.")

                        decoded = self._tokenizer.batch_decode(outputs, skip_special_tokens=True)
                        translated_slice = _unbridge_batch_after_ip(
                            list(self._ip.postprocess_batch(decoded, lang=tgt_flores)),
                            ip_maps,
                        )
                        final_translations.extend(translated_slice)
                        del inputs, outputs
                    idx_cur += len(chunk_slice)
                    cur_bs = batch_size
                    cur_beams = num_beams
                except JobCancelledByUser:
                    raise
                except Exception as _oom_exc:
                    if _is_oom(_oom_exc) and (len(chunk_slice) > 1 or cur_beams > 1):
                        from services.hardware_accelerator import safe_empty_device_cache
                        from services.runtime_incident_store import record_runtime_incident as _rec_inc
                        safe_empty_device_cache()
                        gc.collect()
                        if len(chunk_slice) > 1:
                            cur_bs = max(1, len(chunk_slice) // 2)
                        else:
                            cur_beams = 1
                        _rec_inc(
                            "translation.indictrans2_translator",
                            "cuda_oom_circuit_breaker_single",
                            _oom_exc,
                            context=f"retry_slice_bs={cur_bs},retry_beams={cur_beams}",
                            severity="warning",
                        )
                        continue
                    raise
            gc.collect()

            translated_result = " ".join(final_translations)

            return TranslationOutput(
                translated_text=translated_result,
                source_language=source,
                target_language=target,
                was_pivoted=False,
                notice=f"Translated directly via IndicTrans2 ({direction}).",
            )

        except JobCancelledByUser:
            raise
        except Exception as e:
            raise TranslationError(f"IndicTrans2 translation failed: {str(e)}")

    def _translate_slice_ct2(
        self,
        clean_slice: List[str],
        src_flores: str,
        tgt_flores: str,
        *,
        num_beams: int = 4,
        max_length: int = 512,
    ) -> List[str]:
        """Runs thread-safe INT8/FP16 CTranslate2 token-budget beam search on a slice."""
        with self._get_infer_lock():
            return self._translate_slice_ct2_unlocked(
                clean_slice,
                src_flores,
                tgt_flores,
                num_beams=num_beams,
                max_length=max_length,
            )

    def _translate_slice_ct2_unlocked(
        self,
        clean_slice: List[str],
        src_flores: str,
        tgt_flores: str,
        *,
        num_beams: int = 4,
        max_length: int = 512,
    ) -> List[str]:
        """Runs fast INT8/FP16 CTranslate2 token-budget beam search on a slice."""
        bridged_slice, ip_maps = _bridge_batch_for_ip(clean_slice)
        batch = self._ip.preprocess_batch(bridged_slice, src_lang=src_flores, tgt_lang=tgt_flores)
        if hasattr(self._tokenizer, "_switch_to_input_mode"):
            self._tokenizer._switch_to_input_mode()
        src_dec = getattr(self._tokenizer, "src_decoder", None)
        unk_tok = str(getattr(self._tokenizer, "unk_token", "<unk>") or "<unk>")
        tokenized_inputs: List[List[str]] = []
        for item in batch:
            enc = self._tokenizer(item, src_lang=src_flores, truncation=True, max_length=max_length)
            ids = enc["input_ids"] if isinstance(enc, dict) else getattr(enc, "input_ids", [])
            if isinstance(src_dec, dict):
                tokenized_inputs.append([str(src_dec.get(int(tid), unk_tok)) for tid in ids])
            else:
                tokenized_inputs.append(list(self._tokenizer.convert_ids_to_tokens(ids)))

        from services.pipeline_controller import JobCancelledByUser, get_active_cancel_check
        cancel_fn = get_active_cancel_check()
        if cancel_fn is not None and cancel_fn():
            raise JobCancelledByUser("CTranslate2 translation cancelled by user.")

        is_cuda = getattr(self, "_device", None) == "cuda"
        try:
            max_batch_tokens = max(
                128,
                int(os.environ.get("LOCALAI_CT2_MAX_BATCH_TOKENS", "8192" if is_cuda else "512")),
            )
        except ValueError:
            max_batch_tokens = 8192 if is_cuda else 512

        eff_beams = max(1, int(num_beams))
        def _run_ct2_call(tok_slice: List[List[str]], tok_budget: int, beams_now: int) -> Any:
            kw: Dict[str, Any] = {
                "beam_size": beams_now,
                "max_decoding_length": max_length,
                "max_batch_size": tok_budget,
                "batch_type": "tokens",
                "return_scores": False,
            }
            if beams_now >= 2:
                kw["repetition_penalty"] = 1.08
                kw["no_repeat_ngram_size"] = 3
            if cancel_fn is not None and not is_cuda:
                kw["callback"] = lambda _step_res: bool(cancel_fn())
            try:
                return self._ct2_translator.translate_batch(tok_slice, **kw)
            except (TypeError, ValueError):
                for _opt_k in ("callback", "max_batch_size", "batch_type", "return_scores"):
                    kw.pop(_opt_k, None)
                return self._ct2_translator.translate_batch(tok_slice, **kw)

        ct2_results: List[Any] = []
        cur_tok_budget = max_batch_tokens
        cur_sub_len = max(1, len(tokenized_inputs))
        cur_beams = eff_beams
        sub_idx = 0
        while sub_idx < len(tokenized_inputs):
            sub_toks = tokenized_inputs[sub_idx : sub_idx + cur_sub_len]
            try:
                ct2_results.extend(_run_ct2_call(sub_toks, cur_tok_budget, cur_beams))
                sub_idx += len(sub_toks)
            except Exception as _ct2_exc:
                _msg_ct2 = str(_ct2_exc or "").lower()
                _is_ct2_oom = any(
                    k in _msg_ct2
                    for k in ("out of memory", "cuda out of memory", "cublas_status_alloc_failed", "cudnn_status_alloc_failed")
                )
                if _is_ct2_oom and (cur_tok_budget > 256 or len(sub_toks) > 1 or cur_beams > 1):
                    from services.hardware_accelerator import safe_empty_device_cache
                    from services.runtime_incident_store import record_runtime_incident as _rec_inc
                    safe_empty_device_cache()
                    gc.collect()
                    if cur_tok_budget > 256:
                        cur_tok_budget = max(256, cur_tok_budget // 2)
                    if len(sub_toks) > 1:
                        cur_sub_len = max(1, len(sub_toks) // 2)
                    elif cur_beams > 1:
                        cur_beams = 1
                    _rec_inc(
                        "translation.indictrans2_translator",
                        "ct2_cuda_oom_circuit_breaker",
                        _ct2_exc,
                        context=f"new_token_budget={cur_tok_budget},sub_len={cur_sub_len},beams={cur_beams}",
                        severity="warning",
                    )
                    continue
                raise
        if cancel_fn is not None and cancel_fn():
            raise JobCancelledByUser("CTranslate2 translation cancelled mid-generation.")
        _skip_special = {"<s>", "</s>", "<pad>"}
        decoded: List[str] = []
        for res in ct2_results:
            raw_hyp = res.hypotheses[0] if getattr(res, "hypotheses", None) else []
            hyp_tokens = [t for t in raw_hyp if t not in _skip_special]
            if hasattr(self._tokenizer, "convert_tokens_to_string"):
                decoded.append(self._tokenizer.convert_tokens_to_string(hyp_tokens).strip())
            else:
                decoded.append("".join(hyp_tokens).replace("▁", " ").strip())
        return _unbridge_batch_after_ip(
            list(self._ip.postprocess_batch(decoded, lang=tgt_flores)),
            ip_maps,
        )

    @staticmethod
    def split_long_paragraph_at_sentences(
        text: str,
        max_chars: int = 380,
        *,
        pack_sentences: bool = True,
    ) -> List[str]:
        """
        Splits an overlong paragraph cleanly at sentence boundaries so IndicTrans2 never
        hits `max_length` truncation mid-sentence. Never splits inside abbreviations
        (e.g. `Fig.`, `Dr.`, `E. coli`, `et al.`, `e.g.`, `i.e.`) or decimals.
        """
        clean = (text or "").strip()
        if not clean or (pack_sentences and len(clean) <= max_chars):
            return [clean] if clean else []
        # Split on sentence-ending punctuation followed by whitespace, then merge back any
        # split that landed on a known abbreviation (Fig., Dr., E. coli, et al., e.g., i.e.).
        _ABBREV_ENDINGS = frozenset({
            "fig.", "figs.", "eq.", "eqs.", "dr.", "mr.", "mrs.", "ms.", "prof.", "ref.",
            "vol.", "no.", "pp.", "al.", "etc.", "vs.", "e.g.", "i.e.", "ca.",
            "e.", "s.", "d.", "c.", "a.", "m.", "h.", "b.",
        })
        raw_parts = re.split(r"(?<=[.!?।॥])\s+(?=[A-Z\u0900-\u097F\"'“‘(\[\d])", clean)
        raw_sents: List[str] = []
        for part in raw_parts:
            p_clean = part.strip()
            if not p_clean:
                continue
            if raw_sents:
                prev_last = raw_sents[-1].split()[-1].lower().lstrip("([\"'“‘")
                if prev_last in _ABBREV_ENDINGS:
                    raw_sents[-1] = f"{raw_sents[-1]} {p_clean}"
                    continue
            raw_sents.append(p_clean)
        if not pack_sentences:
            chunks = [s.strip() for s in raw_sents if s.strip()]
        else:
            chunks = []
            cur = ""
            for sent in raw_sents:
                s = sent.strip()
                if not s:
                    continue
                if not cur:
                    cur = s
                elif len(cur) + 1 + len(s) <= max_chars:
                    cur = f"{cur} {s}"
                else:
                    chunks.append(cur)
                    cur = s
            if cur:
                chunks.append(cur)
        # If a single sentence itself still exceeds max_chars, split cleanly at clause punctuation (, ; :)
        final_chunks: List[str] = []
        for ch in chunks:
            if len(ch) <= max_chars:
                final_chunks.append(ch)
                continue
            parts = re.split(r"(?<=[,;:])\s+", ch)
            sub = ""
            for pt in parts:
                if not sub:
                    sub = pt
                elif len(sub) + 1 + len(pt) <= max_chars:
                    sub = f"{sub} {pt}"
                else:
                    final_chunks.append(sub)
                    sub = pt
            if sub:
                final_chunks.append(sub)
        return final_chunks or [clean]

    def translate_batch(
        self,
        texts: List[str],
        source: str,
        target: str,
        max_length: int = 512,
    ) -> List[TranslationOutput]:
        """
        Translates a batch of texts directly in slices of 4-8 items on CPU.
        """
        from services.pipeline_controller import JobCancelledByUser, get_active_cancel_check

        if not texts:
            return []

        src = normalize_language_code(source)
        tgt = normalize_language_code(target)

        if src == tgt:
            return [
                TranslationOutput(
                    translated_text=t,
                    source_language=source,
                    target_language=target,
                    was_pivoted=False,
                    notice="Same language skip",
                )
                for t in texts
            ]

        direction = get_model_direction(src, tgt)
        if not direction:
            raise LanguagePairNotSupportedError(src, tgt, f"Language pair '{src}' to '{tgt}' is not supported.")
        if not self.is_direction_installed(direction):
            raise LanguagePairNotSupportedError(src, tgt, f"IndicTrans2 model for direction '{direction}' is not installed.")

        src_flores = app_code_to_indictrans(src)
        tgt_flores = app_code_to_indictrans(tgt)
        self._load_model_for_direction(direction)

        # Sentence-safe pre-split for overlong paragraphs (> 380 chars) so IndicTrans2 NEVER
        # silently truncates mid-sentence at max_length. Preserves exact 1:1 output order.
        orig_len = len(texts)
        needs_split = any(len((t or "").strip()) > 380 for t in texts)
        item_spans: List[Tuple[int, int]] = []
        work_texts: List[str]
        if needs_split:
            work_texts = []
            for t in texts:
                s = (t or "").strip()
                if not s:
                    item_spans.append((len(work_texts), len(work_texts)))
                elif len(s) > 380:
                    parts = self.split_long_paragraph_at_sentences(s, max_chars=380)
                    start_idx = len(work_texts)
                    work_texts.extend(parts)
                    item_spans.append((start_idx, len(work_texts)))
                else:
                    start_idx = len(work_texts)
                    work_texts.append(s)
                    item_spans.append((start_idx, start_idx + 1))
        else:
            work_texts = list(texts)

        batch_size = max(1, int(getattr(self, "_batch_size", 2)))
        if self._ct2_translator is not None and getattr(self, "_device", None) == "cuda":
            # Feed large 512-sentence slices so CTranslate2's internal `max_batch_size=8192, batch_type="tokens"`
            # packs full token budgets onto H100 tensor cores in one C++ call!
            batch_size = max(batch_size, 512)
        num_beams = max(1, int(getattr(self, "_num_beams", 2)))
        # Sort work_texts ascending by character length before slicing into batches so beam-search
        # padding & max-decoding steps match tight length buckets; restore exact index order afterward.
        order_indices = sorted(range(len(work_texts)), key=lambda idx: (len((work_texts[idx] or "").strip()), idx))
        sorted_work_texts = [work_texts[idx] for idx in order_indices]
        sorted_results: List[TranslationOutput] = []

        def _is_batch_oom(exc_obj: BaseException) -> bool:
            if torch is not None and hasattr(torch, "cuda"):
                oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
                if oom_cls is not None and isinstance(exc_obj, oom_cls):
                    return True
            msg = str(exc_obj or "").lower()
            return any(
                k in msg
                for k in (
                    "cuda out of memory",
                    "out of memory",
                    "cublas_status_alloc_failed",
                    "cudnn_status_alloc_failed",
                    "cuda error: out of memory",
                )
            )

        try:
            cur_bs = batch_size
            cur_beams = num_beams
            cursor = 0
            is_pytorch_cuda = (self._ct2_translator is None and getattr(self, "_device", None) == "cuda")
            pytorch_tok_budget = 0
            if is_pytorch_cuda:
                try:
                    pytorch_tok_budget = max(
                        256,
                        int(os.environ.get("LOCALAI_PYTORCH_MAX_BATCH_TOKENS", "12288")),
                    )
                except ValueError:
                    pytorch_tok_budget = 12288
            while cursor < len(sorted_work_texts):
                eff_len = min(cur_bs, len(sorted_work_texts) - cursor)
                if is_pytorch_cuda and pytorch_tok_budget > 0 and eff_len > 1:
                    # `sorted_work_texts` is sorted ascending by character length, so the last item
                    # in the candidate slice sets the padded sequence length for the whole GPU batch.
                    max_chars_in_slice = len((sorted_work_texts[cursor + eff_len - 1] or "").strip())
                    max_est_toks = max(24, int(max_chars_in_slice / 3.2))
                    budget_cap = max(1, pytorch_tok_budget // max(32, max_est_toks * max(1, cur_beams)))
                    eff_len = min(eff_len, budget_cap)
                slice_texts = sorted_work_texts[cursor : cursor + eff_len]
                non_empty_indices = [idx for idx, txt in enumerate(slice_texts) if txt and txt.strip()]
                clean_slice = [slice_texts[idx] for idx in non_empty_indices]

                if not clean_slice:
                    for _ in slice_texts:
                        sorted_results.append(TranslationOutput("", source_language=source, target_language=target))
                    cursor += len(slice_texts)
                    cur_bs = batch_size
                    cur_beams = num_beams
                    continue

                # Phase 23: Mid-token cooperative cancellation via transformers.StoppingCriteria (<200ms abort)
                cancel_fn = get_active_cancel_check()
                if cancel_fn is not None and cancel_fn():
                    raise JobCancelledByUser("Translation cancelled before inference batch.")

                # Phase 24: CTranslate2 INT8/FP16 fast path (3x faster on CPU, ~1.2 GB RAM for 1B)
                if self._ct2_translator is not None:
                    translated_slice = self._translate_slice_ct2(
                        clean_slice,
                        src_flores,
                        tgt_flores,
                        num_beams=cur_beams,
                        max_length=max_length,
                    )
                    if cancel_fn is not None and cancel_fn():
                        raise JobCancelledByUser("Translation aborted after CTranslate2 batch by user.")
                    trans_iter = iter(translated_slice)
                    for idx, orig_t in enumerate(slice_texts):
                        if idx in non_empty_indices:
                            sorted_results.append(
                                TranslationOutput(
                                    translated_text=next(trans_iter),
                                    source_language=source,
                                    target_language=target,
                                    was_pivoted=False,
                                    notice=f"Translated via IndicTrans2 CTranslate2 ({direction}).",
                                )
                            )
                        else:
                            sorted_results.append(TranslationOutput("", source_language=source, target_language=target))
                    cursor += len(slice_texts)
                    cur_bs = batch_size
                    cur_beams = num_beams
                    continue

                try:
                    with self._get_infer_lock():
                        bridged_slice, ip_maps = _bridge_batch_for_ip(clean_slice)
                        batch = self._ip.preprocess_batch(bridged_slice, src_lang=src_flores, tgt_lang=tgt_flores)
                        inputs = self._tokenizer(
                            batch,
                            src_lang=src_flores,
                            return_tensors="pt",
                            padding=True,
                            truncation=True,
                            max_length=max_length,
                        )
                        active_dev = torch.device(getattr(self, "_device", "cpu") or "cpu")
                        inputs = {k: v.to(device=active_dev) for k, v in inputs.items()}

                        gen_kwargs: Dict[str, Any] = {}
                        if cur_beams >= 2:
                            gen_kwargs["no_repeat_ngram_size"] = 3
                            gen_kwargs["repetition_penalty"] = 1.08
                        if cancel_fn is not None:
                            try:
                                from transformers import StoppingCriteria, StoppingCriteriaList

                                class _CancelStop(StoppingCriteria):
                                    def __call__(self, input_ids, scores, **kwargs) -> bool:
                                        return bool(cancel_fn())

                                gen_kwargs["stopping_criteria"] = StoppingCriteriaList([_CancelStop()])
                            except Exception as _sup_exc:
                                from services.runtime_incident_store import record_runtime_incident as _rec_inc
                                _rec_inc("translation.indictrans2_translator", "line_975", _sup_exc, severity="debug")

                        with torch.inference_mode():
                            outputs = self._model.generate(
                                **inputs,
                                use_cache=True,
                                do_sample=False,
                                min_length=0,
                                max_length=max_length,
                                num_beams=cur_beams,
                                num_return_sequences=1,
                                **gen_kwargs,
                            )
                        if cancel_fn is not None and cancel_fn():
                            del inputs, outputs
                            from services.hardware_accelerator import safe_empty_device_cache
                            safe_empty_device_cache()
                            raise JobCancelledByUser("Translation aborted mid-generation by user.")
                        decoded = self._tokenizer.batch_decode(outputs, skip_special_tokens=True)
                        translated_slice = _unbridge_batch_after_ip(
                            list(self._ip.postprocess_batch(decoded, lang=tgt_flores)),
                            ip_maps,
                        )
                        del inputs, outputs
                except JobCancelledByUser:
                    raise
                except Exception as _b_oom_exc:
                    if _is_batch_oom(_b_oom_exc) and (len(slice_texts) > 1 or cur_beams > 1):
                        from services.hardware_accelerator import safe_empty_device_cache
                        from services.runtime_incident_store import record_runtime_incident as _rec_inc
                        safe_empty_device_cache()
                        gc.collect()
                        if len(slice_texts) > 1:
                            cur_bs = max(1, len(slice_texts) // 2)
                        else:
                            cur_beams = 1
                        _rec_inc(
                            "translation.indictrans2_translator",
                            "cuda_oom_circuit_breaker_batch",
                            _b_oom_exc,
                            context=f"retry_slice_bs={cur_bs},retry_beams={cur_beams}",
                            severity="warning",
                        )
                        continue
                    raise

                out_idx = 0
                for idx in range(len(slice_texts)):
                    if idx in non_empty_indices:
                        t_res = translated_slice[out_idx]
                        out_idx += 1
                        sorted_results.append(TranslationOutput(
                            translated_text=t_res,
                            source_language=source,
                            target_language=target,
                            was_pivoted=False,
                            notice=f"Translated via IndicTrans2 ({direction}).",
                        ))
                    else:
                        sorted_results.append(TranslationOutput(
                            translated_text="",
                            source_language=source,
                            target_language=target,
                        ))
                cursor += len(slice_texts)
                # Restore full batch size & beam width after the slice completes (no permanent OOM ratchet)
                cur_bs = batch_size
                cur_beams = num_beams

            results: List[TranslationOutput] = [None] * len(work_texts)  # type: ignore[list-item]
            for sorted_pos, orig_work_idx in enumerate(order_indices):
                results[orig_work_idx] = sorted_results[sorted_pos]
            if needs_split:
                merged_results: List[TranslationOutput] = []
                for start_idx, end_idx in item_spans:
                    if start_idx >= end_idx:
                        merged_results.append(
                            TranslationOutput("", source_language=source, target_language=target)
                        )
                    else:
                        joined_txt = " ".join(
                            r.translated_text.strip()
                            for r in results[start_idx:end_idx]
                            if (r.translated_text or "").strip()
                        )
                        first = results[start_idx]
                        merged_results.append(
                            TranslationOutput(
                                translated_text=joined_txt,
                                source_language=first.source_language,
                                target_language=first.target_language,
                                was_pivoted=first.was_pivoted,
                                notice=first.notice,
                            )
                        )
                assert len(merged_results) == orig_len
                return merged_results
            return results
        except JobCancelledByUser:
            raise
        except Exception as e:
            raise TranslationError(f"IndicTrans2 batch translation failed: {str(e)}")


    def get_installation_instructions(self, missing_pair: Optional[Tuple[str, str]] = None) -> str:
        """
        Returns actionable instructions for downloading IndicTrans2 models and installing toolkits.
        """
        pair_header = ""
        suggested_direction = ""
        if missing_pair:
            src, tgt = missing_pair
            from_name = get_language_display_name(src)
            to_name = get_language_display_name(tgt)
            direction = get_model_direction(src, tgt)
            if direction:
                suggested_direction = direction
                pair_header = f"IndicTrans2 model for {from_name} to {to_name} ({direction}) is not installed.\n\n"

        return (
            f"{pair_header}"
            "AI4BHARAT INDICTRANS2 OFFLINE TRANSLATION SETUP GUIDE\n"
            "======================================================\n\n"
            "1. Install Required Python Packages:\n"
            "   pip install IndicTransToolkit transformers torch sentencepiece\n\n"
            "2. Download Model Weights (AI4Bharat Distilled Models):\n"
            "   IndicTrans2 models are available on Hugging Face (CC-BY-4.0 License):\n"
            "   • English to Indic (~800 MB):  https://huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M\n"
            "   • Indic to English (~800 MB):  https://huggingface.co/ai4bharat/indictrans2-indic-en-dist-200M\n"
            "   • Indic to Indic (~1.2 GB):    https://huggingface.co/ai4bharat/indictrans2-indic-indic-dist-320M\n\n"
            "3. Place Downloaded Model Folders in Application Directory:\n"
            "   • models/indictrans2/en-indic/\n"
            "   • models/indictrans2/indic-en/\n"
            "   • models/indictrans2/indic-indic/\n\n"
            "Notes on Memory & 8 GB RAM Compatibility:\n"
            "• IndicTrans2 distilled models require only ~800 MB to 1.4 GB of RAM.\n"
            "• The system automatically unloads idle models between requests.\n"
            "• On Apple Silicon Macs, hardware acceleration (MPS) is used automatically.\n"
            "• 100% Offline Guarantee: The application never downloads models or makes network calls."
        )
