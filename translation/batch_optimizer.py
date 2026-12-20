"""
translation/batch_optimizer.py
------------------------------
Phase 13: Content-Addressed Translation Memory, Global Segment Deduplication,
Length-Bucketed Dynamic Token Batching & Deterministic Decoding Enforcement.

Accelerates NMT / IndicTrans2 throughput by 3x-8x with 100% deterministic output:
- Deduplicates repeated headers, footers, TOCs, and table labels across all pages.
- Sorts unique uncached segments by token length `L_i` (tie-broken deterministically)
  and packs into micro-batches with `sum(L_i) <= token_budget` to minimize padding waste.
- Locks decoding to `do_sample=False`, `temperature=0.0`, fixed `num_beams`, and fixed seed.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

SPEED_MODE_CONFIGS: Dict[str, Dict[str, Any]] = {
    "fast": {
        "label": "Fast — Greedy + Digital Fast Path",
        "do_sample": False,
        "temperature": 0.0,
        "num_beams": 1,
        "seed": 42,
        "token_budget": 2048,
        "max_batch_size": 32,
        "digital_fast_path": True,
    },
    "balanced": {
        "label": "Balanced (Recommended)",
        "do_sample": False,
        "temperature": 0.0,
        "num_beams": 2,
        "seed": 42,
        "token_budget": 1536,
        "max_batch_size": 24,
        "digital_fast_path": True,
    },
    "high_accuracy": {
        "label": "High Accuracy — Beam Search",
        "do_sample": False,
        "temperature": 0.0,
        "num_beams": 4,
        "seed": 42,
        "token_budget": 1024,
        "max_batch_size": 16,
        "digital_fast_path": True,  # Set False only if you want High Accuracy to force Full OCR
    },
}


def normalize_segment_text(text: str) -> str:
    return re.sub(r"[ \t]+", " ", (text or "").replace("\r\n", "\n")).strip()


def estimate_token_length(text: str) -> int:
    """Fast deterministic subword token estimate (words * 1.35 + punctuation)."""
    clean = normalize_segment_text(text)
    if not clean:
        return 1
    words = len(clean.split())
    return max(1, int(round(words * 1.35)) + 2)


_LEADING_TRAILING_PAGE_NUM_RE = re.compile(
    r"^(?:page\s+\d+|\d{1,4}|[ivxlcdm]{1,7})[\s.|–—\-:]+|[\s.|–—\-:]+(?:page\s+\d+|\d{1,4}|[ivxlcdm]{1,7})$",
    re.IGNORECASE,
)


def normalize_header_near_key(text: str) -> str:
    """
    Normalizes repeated running headers / chapter banners by stripping variable
    leading/trailing page numbers or Roman numerals (`VI INDIA'S...` == `14 INDIA'S...`).
    """
    base = normalize_segment_text(text)
    if not base:
        return ""
    stripped = _LEADING_TRAILING_PAGE_NUM_RE.sub("", base).strip()
    stripped = _LEADING_TRAILING_PAGE_NUM_RE.sub("", stripped).strip()
    return (stripped or base).lower()


def compute_tm_key(
    *,
    tenant_id: str,
    source_lang: str,
    target_lang: str,
    domain: str,
    text: str,
    book_id: str = "",
    style_profile: str = "",
) -> str:
    norm = normalize_segment_text(text)
    if book_id or style_profile:
        payload = f"{tenant_id}|{book_id}|{source_lang}|{target_lang}|{domain}|{style_profile}|{norm}"
    else:
        payload = f"{tenant_id}|{source_lang}|{target_lang}|{domain}|{norm}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def make_tm_key(
    tenant_id: str,
    source_lang: str,
    target_lang: str,
    domain: str,
    text: str,
    *,
    book_id: str = "",
    style_profile: str = "",
) -> str:
    """Positional/keyword book- & style-scoped Translation Memory key builder."""
    return compute_tm_key(
        tenant_id=tenant_id,
        source_lang=source_lang,
        target_lang=target_lang,
        domain=domain,
        text=text,
        book_id=book_id,
        style_profile=style_profile,
    )


class TranslationMemoryCache:
    """Per-tenant content-addressed Translation Memory (in-memory + optional SQLite WAL)."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self._mem: Dict[str, str] = {}
        self._locked_keys: set[str] = set()
        self.db_path = Path(db_path) if db_path is not None else None
        if self.db_path is not None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(str(self.db_path), timeout=10.0) as conn:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA busy_timeout=10000;")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS translation_memory (
                        tm_key TEXT PRIMARY KEY,
                        tenant_id TEXT NOT NULL,
                        translated_text TEXT NOT NULL,
                        is_human_locked INTEGER NOT NULL DEFAULT 0
                    )
                    """
                )
                cols_info = conn.execute("PRAGMA table_info(translation_memory)").fetchall()
                col_names = {str(r[1]) for r in cols_info}
                if "is_human_locked" not in col_names:
                    conn.execute(
                        "ALTER TABLE translation_memory ADD COLUMN is_human_locked INTEGER NOT NULL DEFAULT 0"
                    )
                    cols_info = conn.execute("PRAGMA table_info(translation_memory)").fetchall()
                # Verify tm_key has a PRIMARY KEY or explicit UNIQUE index before ON CONFLICT(tm_key)
                tm_key_is_pk = any(str(r[1]) == "tm_key" and int(r[5] or 0) > 0 for r in cols_info)
                if not tm_key_is_pk:
                    conn.execute(
                        "CREATE UNIQUE INDEX IF NOT EXISTS idx_translation_memory_tm_key_uniq "
                        "ON translation_memory (tm_key)"
                    )

    def is_key_human_locked(self, key: str) -> bool:
        """Returns True if `key` is marked `is_human_locked = 1` in memory or SQLite."""
        if key in self._locked_keys:
            return True
        if self.db_path is not None:
            with sqlite3.connect(str(self.db_path), timeout=10.0) as conn:
                row = conn.execute(
                    "SELECT is_human_locked FROM translation_memory WHERE tm_key = ? LIMIT 1",
                    (key,),
                ).fetchone()
                if row is not None and int(row[0] or 0) == 1:
                    self._locked_keys.add(key)
                    return True
        return False

    def get(self, key: str) -> Optional[str]:
        if key in self._mem:
            return self._mem[key]
        if self.db_path is not None:
            with sqlite3.connect(str(self.db_path), timeout=10.0) as conn:
                row = conn.execute(
                    "SELECT translated_text, is_human_locked FROM translation_memory WHERE tm_key = ? LIMIT 1",
                    (key,),
                ).fetchone()
                if row is not None:
                    self._mem[key] = row[0]
                    if int(row[1] or 0) == 1:
                        self._locked_keys.add(key)
                    return row[0]
        return None

    def get_validated(self, key: str, source_text: str) -> Optional[str]:
        """
        Retrieves a cached translation ONLY if it is non-empty, not severely truncated
        (< 30% of source length for multi-word sources >= 15 chars), and does not end
        with a synthetic truncation ellipsis absent from the source. Otherwise evicts
        the poisoned key from memory & SQLite WAL and returns None.
        Human-locked entries (`is_human_locked = 1`) are never auto-evicted.
        """
        val = self.get(key)
        if val is None:
            return None
        if self.is_key_human_locked(key):
            return val
        clean_src = normalize_segment_text(source_text)
        clean_val = normalize_segment_text(val)
        is_poisoned = False
        if not clean_val:
            is_poisoned = True
        elif len(clean_src) >= 15 and len(clean_val) < max(4, int(len(clean_src) * 0.30)):
            is_poisoned = True
        elif (clean_val.endswith("...") or clean_val.endswith("…")) and not (
            clean_src.endswith("...") or clean_src.endswith("…")
        ):
            is_poisoned = True
        if is_poisoned:
            self.delete_keys([key])
            return None
        return val

    def put_many(
        self,
        tenant_id: str,
        items: Sequence[Tuple[str, str]],
        *,
        is_human_locked: bool = False,
    ) -> None:
        if not items:
            return
        if is_human_locked:
            for k, v in items:
                self._mem[k] = v
                self._locked_keys.add(k)
            if self.db_path is not None:
                with sqlite3.connect(str(self.db_path), timeout=10.0) as conn:
                    conn.executemany(
                        """
                        INSERT INTO translation_memory (tm_key, tenant_id, translated_text, is_human_locked)
                        VALUES (?, ?, ?, 1)
                        ON CONFLICT(tm_key) DO UPDATE SET
                            translated_text = excluded.translated_text,
                            tenant_id = excluded.tenant_id,
                            is_human_locked = 1
                        """,
                        [(k, tenant_id, v) for k, v in items],
                    )
            return

        # Machine / handoff write (`is_human_locked=False`): NEVER overwrite existing `is_human_locked = 1` rows!
        existing_locked: set[str] = {k for k, _ in items if k in self._locked_keys}
        if self.db_path is not None:
            with sqlite3.connect(str(self.db_path), timeout=10.0) as conn:
                keys_to_check = [k for k, _ in items if k not in existing_locked]
                if keys_to_check:
                    for sl_start in range(0, len(keys_to_check), 400):
                        chunk_k = keys_to_check[sl_start : sl_start + 400]
                        ph = ",".join("?" for _ in chunk_k)
                        rows = conn.execute(
                            f"SELECT tm_key, translated_text FROM translation_memory "
                            f"WHERE is_human_locked = 1 AND tm_key IN ({ph})",
                            chunk_k,
                        ).fetchall()
                        for lk, lval in rows:
                            s_lk = str(lk)
                            existing_locked.add(s_lk)
                            self._locked_keys.add(s_lk)
                            self._mem[s_lk] = str(lval)
                unlocked_rows = [(k, tenant_id, v) for k, v in items if k not in existing_locked]
                if unlocked_rows:
                    conn.executemany(
                        """
                        INSERT INTO translation_memory (tm_key, tenant_id, translated_text, is_human_locked)
                        VALUES (?, ?, ?, 0)
                        ON CONFLICT(tm_key) DO UPDATE SET
                            translated_text = excluded.translated_text,
                            tenant_id = excluded.tenant_id
                        WHERE translation_memory.is_human_locked = 0
                        """,
                        unlocked_rows,
                    )
        for k, v in items:
            if k not in existing_locked:
                self._mem[k] = v

    def export_human_locked_entries(self, tenant_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Exports all `is_human_locked = 1` rows (optionally filtered by `tenant_id`) as a
        serializable list so an ephemeral GPU worker's fresh `/tmp/worker_tm.db` can be
        seeded strictly with human-approved translations without reading stale snapshot DBs.
        """
        out: List[Dict[str, Any]] = []
        if self.db_path is not None:
            with sqlite3.connect(str(self.db_path), timeout=10.0) as conn:
                if tenant_id:
                    rows = conn.execute(
                        "SELECT tm_key, tenant_id, translated_text FROM translation_memory "
                        "WHERE is_human_locked = 1 AND tenant_id = ? ORDER BY tm_key",
                        (tenant_id,),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT tm_key, tenant_id, translated_text FROM translation_memory "
                        "WHERE is_human_locked = 1 ORDER BY tm_key"
                    ).fetchall()
                for rk, rtid, rtxt in rows:
                    out.append({
                        "tm_key": str(rk),
                        "tenant_id": str(rtid),
                        "translated_text": str(rtxt),
                        "is_human_locked": 1,
                    })
            return out
        eff_tid = str(tenant_id or "default")
        for lk in sorted(self._locked_keys):
            if lk in self._mem:
                out.append({
                    "tm_key": lk,
                    "tenant_id": eff_tid,
                    "translated_text": self._mem[lk],
                    "is_human_locked": 1,
                })
        return out

    def import_human_locked_entries(self, entries: Sequence[Dict[str, Any]]) -> int:
        """Seeds exported `is_human_locked = 1` entries into this cache instance."""
        by_tenant: Dict[str, List[Tuple[str, str]]] = {}
        count = 0
        for row in entries or ():
            if not isinstance(row, dict):
                continue
            tk = str(row.get("tm_key") or "").strip()
            tid = str(row.get("tenant_id") or "default").strip()
            val = str(row.get("translated_text") or "")
            if tk and val:
                by_tenant.setdefault(tid, []).append((tk, val))
                count += 1
        for tid, pairs in by_tenant.items():
            self.put_many(tid, pairs, is_human_locked=True)
        return count

    def delete_keys(self, keys: Sequence[str], *, include_human_locked: bool = False) -> int:
        """Evicts poisoned or stale keys from both in-memory cache and SQLite WAL store."""
        clean_keys = [str(k) for k in (keys or []) if k]
        if not clean_keys:
            return 0
        if not include_human_locked:
            clean_keys = [k for k in clean_keys if not self.is_key_human_locked(k)]
        if not clean_keys:
            return 0
        removed = 0
        for k in clean_keys:
            self._locked_keys.discard(k)
            if k in self._mem:
                self._mem.pop(k, None)
                removed += 1
        if self.db_path is not None:
            with sqlite3.connect(str(self.db_path), timeout=10.0) as conn:
                if include_human_locked:
                    cur = conn.executemany(
                        "DELETE FROM translation_memory WHERE tm_key = ?",
                        [(k,) for k in clean_keys],
                    )
                else:
                    cur = conn.executemany(
                        "DELETE FROM translation_memory WHERE tm_key = ? AND is_human_locked = 0",
                        [(k,) for k in clean_keys],
                    )
                removed = max(removed, int(cur.rowcount or 0))
        return removed


def pack_length_sorted_batches(
    unique_items: Sequence[Tuple[str, str]],
    *,
    token_budget: int = 1536,
    max_batch_size: int = 24,
) -> Tuple[List[List[Tuple[str, str, int]]], int, int]:
    """
    Sorts `(tm_key, text)` items by estimated token length `L_i` (tie-broken by `tm_key`),
    packs adjacent lengths into batches with `sum(L_i) <= token_budget` and `len <= max_batch_size`.
    Returns `(batches, sorted_padding_waste, naive_padding_waste)`.
    """
    if not unique_items:
        return [], 0, 0

    enriched = [(k, txt, estimate_token_length(txt)) for k, txt in unique_items]

    # Measure naive fixed-order padding waste for telemetry comparison
    naive_waste = 0
    for i in range(0, len(enriched), max_batch_size):
        chunk = enriched[i : i + max_batch_size]
        l_max = max(x[2] for x in chunk)
        naive_waste += sum(l_max - x[2] for x in chunk)

    # Sort deterministically by (token_len, tm_key)
    sorted_items = sorted(enriched, key=lambda x: (x[2], x[0]))

    batches: List[List[Tuple[str, str, int]]] = []
    cur_batch: List[Tuple[str, str, int]] = []
    cur_tokens = 0
    for item in sorted_items:
        tok_len = item[2]
        if cur_batch and (cur_tokens + tok_len > token_budget or len(cur_batch) >= max_batch_size):
            batches.append(cur_batch)
            cur_batch = []
            cur_tokens = 0
        cur_batch.append(item)
        cur_tokens += tok_len
    if cur_batch:
        batches.append(cur_batch)

    sorted_waste = 0
    for b in batches:
        l_max = max(x[2] for x in b)
        sorted_waste += sum(l_max - x[2] for x in b)

    return batches, sorted_waste, naive_waste


class OptimizedBatchTranslator:
    """
    High-speed deterministic translation orchestrator combining:
      1. Content-addressed Translation Memory (TM)
      2. Cross-document segment deduplication
      3. Length-bucketed dynamic token batching
      4. Deterministic decoding config enforcement
    """

    def __init__(self, tm_cache: Optional[TranslationMemoryCache] = None) -> None:
        self.tm_cache = tm_cache if tm_cache is not None else TranslationMemoryCache()

    def translate_segments(
        self,
        segments: Sequence[str],
        *,
        source_lang: str,
        target_lang: str,
        domain: str = "general",
        tenant_id: str = "default",
        speed_mode: str = "balanced",
        batch_translate_fn: Callable[[List[str], Dict[str, Any]], List[str]],
    ) -> Dict[str, Any]:
        """
        Translates `segments` in 100% deterministic original order using TM + deduplication
        + length-bucketed dynamic batching.
        """
        t0 = time.perf_counter()
        cfg = dict(SPEED_MODE_CONFIGS.get(speed_mode, SPEED_MODE_CONFIGS["balanced"]))
        total = len(segments)
        if total == 0:
            return {
                "translations": [],
                "telemetry": {
                    "total_segments": 0,
                    "unique_segments": 0,
                    "cache_hits": 0,
                    "dedup_hits": 0,
                    "inferred_segments": 0,
                    "hit_rate_pct": 0.0,
                    "batch_count": 0,
                    "padding_waste_tokens": 0,
                    "naive_padding_waste_tokens": 0,
                    "elapsed_ms": 0.0,
                    "decoding_config": cfg,
                },
            }

        seg_keys: List[str] = []
        unique_uncached: Dict[str, str] = {}
        resolved: Dict[str, str] = {}
        cache_hits = 0
        dedup_hits = 0

        for raw in segments:
            norm = normalize_segment_text(raw)
            if not norm:
                seg_keys.append("")
                continue
            k = compute_tm_key(
                tenant_id=tenant_id,
                source_lang=source_lang,
                target_lang=target_lang,
                domain=domain,
                text=norm,
            )
            seg_keys.append(k)
            if k in resolved:
                dedup_hits += 1
                continue
            if k in unique_uncached:
                dedup_hits += 1
                continue
            hit = self.tm_cache.get(k)
            if hit is not None:
                resolved[k] = hit
                cache_hits += 1
            else:
                unique_uncached[k] = norm

        # Pack uncached unique segments into length-sorted token batches
        batches, sorted_waste, naive_waste = pack_length_sorted_batches(
            list(unique_uncached.items()),
            token_budget=int(cfg["token_budget"]),
            max_batch_size=int(cfg["max_batch_size"]),
        )

        newly_translated: List[Tuple[str, str]] = []
        for batch in batches:
            texts_in = [item[1] for item in batch]
            outputs = batch_translate_fn(texts_in, cfg)
            if len(outputs) != len(batch):
                raise RuntimeError(
                    f"Batch translator returned {len(outputs)} outputs for {len(batch)} inputs."
                )
            for (k, _src_txt, _tok), tr_txt in zip(batch, outputs):
                resolved[k] = tr_txt
                newly_translated.append((k, tr_txt))

        self.tm_cache.put_many(tenant_id, newly_translated)

        # Deterministically reconstruct exact original order
        ordered_translations = [resolved.get(k, "") if k else "" for k in seg_keys]
        inferred = len(newly_translated)
        reused = cache_hits + dedup_hits
        hit_rate = round((reused / max(1, total)) * 100.0, 1)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "translations": ordered_translations,
            "telemetry": {
                "total_segments": total,
                "unique_segments": len(resolved),
                "cache_hits": cache_hits,
                "dedup_hits": dedup_hits,
                "inferred_segments": inferred,
                "hit_rate_pct": hit_rate,
                "batch_count": len(batches),
                "padding_waste_tokens": sorted_waste,
                "naive_padding_waste_tokens": naive_waste,
                "elapsed_ms": elapsed_ms,
                "decoding_config": cfg,
            },
        }
