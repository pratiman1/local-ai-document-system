"""
translation/fast_batch_scheduler.py
-----------------------------------
Phase B (Pillar 2): Google-Translate-Style Length-Sorted Token-Budget Micro-Batcher.

Features:
  1. Skips `is_human_locked == True` units verbatim (never touches human-locked text).
  2. Applies `mask_non_translatable_tokens()` BEFORE SQLite WAL Translation Memory (TM)
     lookup so repetitive structural lines (`Page 1`, `Page 2`, `Chapter 1`, `Chapter 2`)
     hit the TM cache in ~0 ms.
  3. Pools uncached units across the active page window & target languages sharing the
     same warm model family, sorts ascending by estimated subword token length, and packs
     tight token-budget batches (`max_batch_tokens=512` CPU / `4096` GPU/DO Cloud).
  4. Restores exact `(page_number, target_lang, block_id)` order deterministically and
     reports exact padding-token reduction telemetry (`padding_reduction_pct`).

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from translation.token_masker import (
    mask_non_translatable_tokens,
    unmask_non_translatable_tokens,
    verify_mask_survival,
)
from translation.batch_optimizer import (
    TranslationMemoryCache,
    compute_tm_key,
    normalize_segment_text,
)


def estimate_subword_tokens(text: str) -> int:
    """Fast deterministic subword token length estimator (~1.35 subwords per whitespace word)."""
    clean = (text or "").strip()
    if not clean:
        return 0
    words = clean.split()
    return max(1, int(round(len(words) * 1.35)) + (len(clean) // 40))


def compute_default_max_batch_tokens(*, is_gpu_or_cloud: bool = False) -> int:
    """Returns safe token-budget ceiling: 512 on 8 GB CPU VPS, 4096 on GPU/DO Cloud."""
    env_val = os.environ.get("LOCALAI_MAX_BATCH_TOKENS")
    if env_val:
        try:
            return max(64, int(env_val))
        except ValueError as _sup_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("translation.fast_batch_scheduler", "line_52", _sup_exc, severity="debug")
    return 4096 if is_gpu_or_cloud else 512


def _compute_padding_tokens(batches: Sequence[Sequence[int]]) -> int:
    """Calculates total wasted `<pad>` tokens across a sequence of token-length batches."""
    wasted = 0
    for b in batches:
        if not b:
            continue
        mx = max(b)
        wasted += sum(mx - ln for ln in b)
    return wasted


def pack_length_sorted_token_batches(
    indexed_lengths: Sequence[Tuple[int, int]],
    *,
    max_batch_tokens: int = 512,
    max_items_per_batch: int = 32,
) -> List[List[int]]:
    """
    Sorts `(original_idx, token_len)` ascending by `token_len` and packs into tight
    token-budget micro-batches so `len(batch) * max_len_in_batch <= max_batch_tokens`.
    Returns list of batches containing `original_idx` values.
    """
    if not indexed_lengths:
        return []
    budget = max(32, int(max_batch_tokens))
    cap_items = max(1, int(max_items_per_batch))
    sorted_pairs = sorted(indexed_lengths, key=lambda pair: (pair[1], pair[0]))

    batches: List[List[int]] = []
    cur_batch: List[int] = []
    cur_max = 0
    for orig_idx, tlen in sorted_pairs:
        eff_len = max(1, int(tlen))
        cand_max = max(cur_max, eff_len)
        cand_cost = cand_max * (len(cur_batch) + 1)
        if cur_batch and (cand_cost > budget or len(cur_batch) >= cap_items):
            batches.append(cur_batch)
            cur_batch = [orig_idx]
            cur_max = eff_len
        else:
            cur_batch.append(orig_idx)
            cur_max = cand_max
    if cur_batch:
        batches.append(cur_batch)
    return batches


def schedule_and_translate_units(
    units: Sequence[Dict[str, Any]],
    translate_batch_fn: Callable[[List[str], str, str], List[str]],
    *,
    source_lang: str = "eng",
    domain: str = "general",
    tenant_id: str = "default",
    tm_cache: Optional[TranslationMemoryCache] = None,
    max_batch_tokens: int = 512,
    max_items_per_batch: int = 32,
    naive_batch_size: int = 8,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """
    Translates a list of unit dicts:
      `{"page_number": int, "target_lang": str, "block_id": str, "text": str, "is_human_locked": bool}`
    Returns:
      - `results`: list of dicts in EXACT input order with `translated_text`, `from_tm`, `human_locked`
      - `tm_hits`, `locked_skipped`, `translated_count`, `batches_executed`
      - `naive_pad_tokens`, `bucketed_pad_tokens`, `padding_reduction_pct`
    """
    n = len(units)
    if n == 0:
        return {
            "results": [],
            "tm_hits": 0,
            "locked_skipped": 0,
            "translated_count": 0,
            "batches_executed": 0,
            "naive_pad_tokens": 0,
            "bucketed_pad_tokens": 0,
            "padding_reduction_pct": 0.0,
        }

    out_results: List[Optional[Dict[str, Any]]] = [None] * n
    tm_hits = 0
    locked_skipped = 0

    # Group uncached unique masked strings by target_lang
    # key: (target_lang, tm_key) -> {"masked_text": str, "token_len": int, "slots": [(idx, token_map)]}
    by_lang_unique: Dict[str, Dict[str, Dict[str, Any]]] = {}
    naive_lengths_all: List[int] = []

    for idx, unit in enumerate(units):
        raw_text = str(unit.get("text") or "")
        tgt_lang = str(unit.get("target_lang") or "hin").strip().lower()
        is_locked = bool(unit.get("is_human_locked", False))
        base_meta = {
            "page_number": int(unit.get("page_number", 1)),
            "target_lang": tgt_lang,
            "block_id": str(unit.get("block_id") or f"blk_{idx}"),
        }

        if is_locked or not raw_text.strip():
            if is_locked:
                locked_skipped += 1
            out_results[idx] = {
                **base_meta,
                "translated_text": str(unit.get("translated_text") or raw_text) if is_locked else raw_text,
                "from_tm": False,
                "human_locked": is_locked,
            }
            continue

        # Mask BEFORE TM lookup so "Page 1" and "Page 2" share the exact same masked TM key!
        masked_text, tmap = mask_non_translatable_tokens(raw_text)
        norm_masked = normalize_segment_text(masked_text)
        t_key = compute_tm_key(
            tenant_id=tenant_id,
            source_lang=source_lang,
            target_lang=tgt_lang,
            domain=domain,
            text=norm_masked,
        )
        if tm_cache is not None:
            cached = tm_cache.get(t_key)
            if cached is not None:
                restored = unmask_non_translatable_tokens(cached, tmap)
                out_results[idx] = {
                    **base_meta,
                    "translated_text": restored,
                    "from_tm": True,
                    "human_locked": False,
                }
                tm_hits += 1
                continue

        tlen = estimate_subword_tokens(norm_masked)
        naive_lengths_all.append(tlen)
        lang_map = by_lang_unique.setdefault(tgt_lang, {})
        if t_key in lang_map:
            lang_map[t_key]["slots"].append((idx, tmap, base_meta))
        else:
            lang_map[t_key] = {
                "tm_key": t_key,
                "masked_text": norm_masked,
                "token_len": tlen,
                "slots": [(idx, tmap, base_meta)],
            }

    # Compute naive unbucketed padding baseline (fixed sequential batches of `naive_batch_size`)
    step_naive = max(1, int(naive_batch_size))
    naive_batches = [
        naive_lengths_all[i : i + step_naive]
        for i in range(0, len(naive_lengths_all), step_naive)
    ]
    naive_pad_tokens = _compute_padding_tokens(naive_batches)

    bucketed_length_batches: List[List[int]] = []
    batches_executed = 0
    translated_count = 0
    tm_write_pairs: List[Tuple[str, str]] = []

    for tgt_lang, lang_map in by_lang_unique.items():
        entries = list(lang_map.values())
        indexed_lens = [(i, int(ent["token_len"])) for i, ent in enumerate(entries)]
        packed_idx_batches = pack_length_sorted_token_batches(
            indexed_lens,
            max_batch_tokens=max_batch_tokens,
            max_items_per_batch=max_items_per_batch,
        )
        for idx_batch in packed_idx_batches:
            if callable(cancel_check) and cancel_check():
                raise InterruptedError("Fast batch translation cancelled by user.")
            bucketed_length_batches.append([int(entries[i]["token_len"]) for i in idx_batch])
            src_batch = [entries[i]["masked_text"] for i in idx_batch]
            out_batch = translate_batch_fn(src_batch, source_lang, tgt_lang)
            if len(out_batch) != len(src_batch):
                raise RuntimeError(
                    f"FastBatchScheduler: translator returned {len(out_batch)} outputs for {len(src_batch)} inputs."
                )
            batches_executed += 1
            for entry_idx, raw_tr in zip(idx_batch, out_batch):
                ent = entries[entry_idx]
                tr_masked = str(raw_tr or "")
                tm_write_pairs.append((ent["tm_key"], tr_masked))
                for orig_idx, tmap, base_meta in ent["slots"]:
                    restored = unmask_non_translatable_tokens(tr_masked, tmap)
                    surv = verify_mask_survival(restored, tmap)
                    if not surv["all_survived"] and tmap:
                        # Append any dropped immutable token safely rather than losing factual data
                        for miss in surv["missing_tokens"]:
                            if miss not in restored:
                                restored = f"{restored} {miss}".strip()
                    out_results[orig_idx] = {
                        **base_meta,
                        "translated_text": restored,
                        "from_tm": False,
                        "human_locked": False,
                    }
                    translated_count += 1

    if tm_cache is not None and tm_write_pairs:
        try:
            tm_cache.put_many(tenant_id, tm_write_pairs)
        except Exception as _sup_exc:
            from services.runtime_incident_store import record_runtime_incident as _rec_inc
            _rec_inc("translation.fast_batch_scheduler", "line_259", _sup_exc, severity="debug")

    bucketed_pad_tokens = _compute_padding_tokens(bucketed_length_batches)
    if naive_pad_tokens > 0:
        pad_red_pct = round(max(0.0, (naive_pad_tokens - bucketed_pad_tokens) / float(naive_pad_tokens) * 100.0), 1)
    else:
        pad_red_pct = 0.0

    return {
        "results": [r for r in out_results if r is not None],
        "tm_hits": tm_hits,
        "locked_skipped": locked_skipped,
        "translated_count": translated_count,
        "batches_executed": batches_executed,
        "naive_pad_tokens": naive_pad_tokens,
        "bucketed_pad_tokens": bucketed_pad_tokens,
        "padding_reduction_pct": pad_red_pct,
    }
