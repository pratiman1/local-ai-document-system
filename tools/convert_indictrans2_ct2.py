"""
tools/convert_indictrans2_ct2.py
--------------------------------
Converts local HuggingFace `IndicTransForConditionalGeneration` (IndicTrans2 1B / 200M)
checkpoints (`en-indic`, `indic-en`, `indic-indic`) into CTranslate2 (`model.bin`) format
with separate source (`dict.SRC.json`, 32,322) and target (`dict.TGT.json`, 122,672)
vocabularies and copies all required `IndicTransTokenizer` files alongside `model.bin`.

Default quantization:
  - `float16` on NVIDIA CUDA GPUs (H100 / A100 / L4)
  - `int8` when `--quantization int8` is requested for CPU-only VPS

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DIRECTIONS: Tuple[str, ...] = ("en-indic", "indic-en", "indic-indic")


def register_indictrans_ct2_loader() -> None:
    """
    Idempotently applies Transformers 5.x runtime shims and registers `IndicTransConfig`
    with `ctranslate2.converters.transformers` so `TransformersConverter(..., trust_remote_code=True)`
    converts AI4Bharat IndicTrans2 encoder-decoder checkpoints cleanly with separate SRC and TGT vocabularies.
    """
    from ctranslate2.converters import transformers as ct2_tf
    from translation.indictrans2_translator import IndicTrans2Translator

    IndicTrans2Translator._apply_runtime_shims()
    if "IndicTransConfig" in ct2_tf._MODEL_LOADERS:
        return

    @ct2_tf.register_loader("IndicTransConfig")
    class IndicTransCT2Loader(ct2_tf.BartLoader):
        @property
        def architecture_name(self) -> str:
            # Resolved via `getattr(transformers, architecture_name)` inside TransformersConverter._load
            return "AutoModelForSeq2SeqLM"

        def get_model_spec(self, model: Any) -> Any:
            model.config.normalize_before = bool(
                getattr(model.config, "encoder_normalize_before", True)
            )
            model.config.normalize_embedding = bool(
                getattr(model.config, "layernorm_embedding", False)
            )
            return super().get_model_spec(model)

        def set_position_encodings(self, spec: Any, module: Any) -> None:
            offset = int(getattr(module, "offset", 2))
            min_rows = 1024 + offset
            if hasattr(module, "make_weights") and int(module.weights.shape[0]) < min_rows:
                module.make_weights(
                    min_rows,
                    int(module.embedding_dim),
                    getattr(module, "padding_idx", None),
                )
            spec.encodings = module.weights[offset:]

        def set_common_layers(self, spec: Any, module: Any) -> None:
            import math

            if not hasattr(module, "embed_scale"):
                d_mod = getattr(module.config, "d_model", getattr(module.config, "encoder_embed_dim", 1024))
                embed_scale = math.sqrt(d_mod) if getattr(module.config, "scale_embedding", True) else 1.0
            else:
                embed_scale = module.embed_scale
            spec.scale_embeddings = embed_scale
            self.set_position_encodings(spec.position_encodings, module.embed_positions)
            self.set_embeddings(
                spec.embeddings[0] if isinstance(spec.embeddings, list) else spec.embeddings,
                module.embed_tokens,
            )
            if getattr(module, "layer_norm", None) is not None:
                self.set_layer_norm(spec.layer_norm, module.layer_norm)
            if getattr(module, "layernorm_embedding", None) is not None:
                self.set_layer_norm(spec.layernorm_embedding, module.layernorm_embedding)

        def get_vocabulary(self, model: Any, tokenizer: Any) -> Tuple[List[str], List[str]]:
            src_size = int(getattr(model.config, "encoder_vocab_size", len(tokenizer.src_decoder)))
            tgt_size = int(getattr(model.config, "decoder_vocab_size", len(tokenizer.tgt_decoder)))
            src_tokens = [
                str(tokenizer.src_decoder.get(i, f"<src_extra_{i}>"))
                for i in range(src_size)
            ]
            tgt_tokens = [
                str(tokenizer.tgt_decoder.get(i, f"<tgt_extra_{i}>"))
                for i in range(tgt_size)
            ]
            return src_tokens, tgt_tokens

        def set_vocabulary(self, spec: Any, tokens: Any) -> None:
            src_tokens, tgt_tokens = tokens
            spec.register_source_vocabulary(src_tokens)
            spec.register_target_vocabulary(tgt_tokens)

        def set_config(self, config: Any, model: Any, tokenizer: Any) -> None:
            config.bos_token = str(getattr(tokenizer, "bos_token", None) or "<s>")
            config.eos_token = str(getattr(tokenizer, "eos_token", None) or "</s>")
            config.unk_token = str(getattr(tokenizer, "unk_token", None) or "<unk>")
            dec_start_id = int(getattr(model.config, "decoder_start_token_id", 2))
            config.decoder_start_token = str(
                tokenizer.tgt_decoder.get(dec_start_id)
                or getattr(tokenizer, "eos_token", None)
                or "</s>"
            )


_CT2_PROTECTED_TOPLEVEL_FILES = frozenset({
    "model.bin",
    "config.json",
    "source_vocabulary.json",
    "target_vocabulary.json",
    "shared_vocabulary.json",
    "vocabulary.json",
    "vocabulary.txt",
})


def copy_tokenizer_and_config_assets(src_dir: Path, dst_dir: Path) -> List[str]:
    """
    Copies HuggingFace tokenizer, SPM, vocab, and remote-code config files into
    `dst_dir / "hf_tokenizer"` (for `AutoTokenizer.from_pretrained`) and mirrors
    non-conflicting tokenizer metadata to `dst_dir` without touching CTranslate2's
    own `config.json` or vocabulary files.
    """
    copied: List[str] = []
    dst_dir.mkdir(parents=True, exist_ok=True)
    hf_tok_dir = dst_dir / "hf_tokenizer"
    hf_tok_dir.mkdir(parents=True, exist_ok=True)
    for f in sorted(src_dir.iterdir()):
        if not f.is_file():
            continue
        low = f.name.lower()
        # Skip multi-GB PyTorch/safetensors weights; keep everything needed by AutoTokenizer
        if low.endswith((".safetensors", ".pt")) or low == "pytorch_model.bin":
            continue
        if (
            "tokenizer" in low
            or "spm" in low
            or "vocab" in low
            or "dict." in low
            or low.startswith("model.src")
            or low.startswith("model.tgt")
            or low.endswith((".json", ".model", ".py", ".txt"))
        ):
            shutil.copy2(f, hf_tok_dir / f.name)
            if low not in _CT2_PROTECTED_TOPLEVEL_FILES:
                shutil.copy2(f, dst_dir / f.name)
            copied.append(f.name)
    return copied


def convert_direction(
    src_dir: Path,
    dst_dir: Path,
    *,
    quantization: str = "float16",
    force: bool = True,
) -> Dict[str, Any]:
    import ctranslate2

    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source model directory not found: {src_dir}")

    register_indictrans_ct2_loader()
    t0 = time.perf_counter()

    # Apply the same PreTrainedTokenizerBase shim used by IndicTrans2Translator for transformers 5.x
    import transformers
    import transformers.tokenization_utils as _tu

    if not hasattr(_tu, "PreTrainedTokenizerBase") and hasattr(transformers, "PreTrainedTokenizerBase"):
        setattr(_tu, "PreTrainedTokenizerBase", transformers.PreTrainedTokenizerBase)

    dst_dir.mkdir(parents=True, exist_ok=True)
    converter = ctranslate2.converters.TransformersConverter(
        str(src_dir),
        load_as_float16=(quantization == "float16"),
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    converter.convert(
        output_dir=str(dst_dir),
        quantization=quantization,
        force=force,
    )
    copied = copy_tokenizer_and_config_assets(src_dir, dst_dir)
    model_bin = dst_dir / "model.bin"
    if not model_bin.is_file() or model_bin.stat().st_size <= 0:
        raise RuntimeError(f"CTranslate2 conversion did not produce a valid model.bin in {dst_dir}")

    elapsed = round(time.perf_counter() - t0, 2)
    size_mb = round(model_bin.stat().st_size / (1024.0 * 1024.0), 1)
    return {
        "source_dir": str(src_dir),
        "output_dir": str(dst_dir),
        "quantization": quantization,
        "model_bin_mb": size_mb,
        "copied_assets": copied,
        "elapsed_seconds": elapsed,
    }


def convert_all_directions(
    *,
    source_root: Path,
    output_root: Path,
    directions: Sequence[str] = DIRECTIONS,
    quantization: str = "float16",
) -> List[Dict[str, Any]]:
    reports: List[Dict[str, Any]] = []
    for d in directions:
        s_dir = source_root / d
        if not (s_dir / "config.json").is_file():
            print(f"[CT2] Skipping {d}: no config.json in {s_dir}", flush=True)
            continue
        o_dir = output_root / d
        print(f"[CT2] Converting {d}: {s_dir} -> {o_dir} ({quantization}) ...", flush=True)
        rep = convert_direction(s_dir, o_dir, quantization=quantization, force=True)
        print(
            f"[CT2] Done {d} in {rep['elapsed_seconds']}s -> model.bin = {rep['model_bin_mb']} MB",
            flush=True,
        )
        reports.append(rep)
    return reports


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert IndicTrans2 1B HF weights to CTranslate2.")
    ap.add_argument("--source-root", default=str(REPO_ROOT / "models" / "indictrans2-1b"))
    ap.add_argument("--output-root", default=str(REPO_ROOT / "models" / "indictrans2-ct2"))
    ap.add_argument("--directions", default="en-indic,indic-en,indic-indic")
    ap.add_argument("--quantization", default="float16", choices=("float16", "int8", "int8_float16", "float32"))
    args = ap.parse_args()

    dirs = [d.strip() for d in args.directions.split(",") if d.strip()]
    convert_all_directions(
        source_root=Path(args.source_root),
        output_root=Path(args.output_root),
        directions=dirs,
        quantization=args.quantization,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
