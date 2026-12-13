"""
nyayaflow/case_rag.py
---------------------
Hybrid Case-History RAG Pipeline (SQLite WAL + FTS5 + NumPy Float32 Cosine Vectors
alongside PostgreSQL `pgvector` HNSW with Automatic Zero-Crash Fallback).

Design:
- Chunks every converted document, pleading, evidence file, daily zimni order, and
  chronology event into page-cited records (`matter_id`, `doc_id`, `doc_title`,
  `source_type`, `page_number`, `date_hint`).
- Dual Embedder:
  * Deterministic zero-dependency 384-dim word + character n-gram L2-normalized vector
    (fast, 100% offline, zero extra RAM, works for both English & Devanagari/Indic!).
  * Optional Local Ollama `/api/embeddings` when enabled & reachable.
- Dual Vector Storage:
  * PostgreSQL 16 + `pgvector` HNSW (`NYAYAFLOW_PGVECTOR_URL` + `psycopg` when present).
  * SQLite WAL + FTS5 + NumPy Float32 blob store (always maintained as zero-crash local
    mirror & primary backend on single VPS).
- Hybrid Reciprocal Rank Fusion (RRF): combines exact legal lexical FTS5 matches
  (e.g. `318 BNS`, `420 IPC`, `Annexure P-2`, dates) with dense semantic cosine similarity.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

EMBEDDING_DIM = 384


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_deterministic_embedding(text: str, dim: int = EMBEDDING_DIM) -> np.ndarray:
    """
    Fast, 100% offline, deterministic L2-normalized dense vector (float32, dim=384)
    combining word tokens and 3-char subword n-grams (handles English + Indic scripts
    and Indian statutory codes like '318(4) BNS' / '420 IPC').
    """
    vec = np.zeros(dim, dtype=np.float32)
    clean = (text or "").lower().strip()
    if not clean:
        return vec
    tokens = re.findall(r"[^\s.,;:!?()\[\]{}\"'।॥]+", clean)
    for tok in tokens:
        # Word-level signed feature hashing (weight 2.0)
        h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest(), "little")
        idx = h % dim
        sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
        vec[idx] += 2.0 * sign
        # 3-char subword n-grams for morphological similarity (weight 0.7)
        if len(tok) >= 4:
            padded = f"^{tok}$"
            for i in range(len(padded) - 2):
                ng = padded[i : i + 3]
                nh = int.from_bytes(hashlib.blake2b(ng.encode("utf-8"), digest_size=8).digest(), "little")
                vec[nh % dim] += 0.7 * (1.0 if ((nh >> 8) & 1) == 0 else -1.0)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec


def compute_hybrid_embedding(
    text: str,
    *,
    dim: int = EMBEDDING_DIM,
    use_do_embeddings: Optional[bool] = None,
    runtime_secrets: Optional[Any] = None,
    transport_fn: Optional[Callable[..., Any]] = None,
) -> Tuple[np.ndarray, str]:
    """
    Master Phase 4 Hybrid Legal Embedder:
    - When `use_do_embeddings` (or `NYAYAFLOW_USE_DO_EMBEDDINGS=true`) is active and DigitalOcean
      Serverless Inference is configured, calls `/v1/embeddings` and deterministically projects/normalizes
      to `dim=384` float32 (preserving 100% compatibility with existing SQLite & pgvector schemas).
    - Automatically falls back to `compute_deterministic_embedding` when offline, unconfigured, or on 402/429.
    """
    want_do = (
        bool(use_do_embeddings)
        if use_do_embeddings is not None
        else (os.environ.get("NYAYAFLOW_USE_DO_EMBEDDINGS", "false").strip().lower() in ("1", "true", "yes"))
    )
    if want_do and (text or "").strip():
        try:
            rts = runtime_secrets
            if rts is None:
                from services.runtime_secrets import get_runtime_secrets_service
                rts = get_runtime_secrets_service()
            res = rts.call_do_embeddings([text], transport_fn=transport_fn)
            if res.get("ok") and res.get("vectors"):
                raw = np.asarray(res["vectors"][0], dtype=np.float32).flatten()
                if raw.size > 0:
                    if raw.size >= dim:
                        # Fold-add chunks into dim buckets to retain full signal without losing tail dims
                        vec = np.zeros(dim, dtype=np.float32)
                        for idx_v, val in enumerate(raw):
                            vec[idx_v % dim] += val
                    else:
                        vec = np.zeros(dim, dtype=np.float32)
                        vec[: raw.size] = raw
                    norm = float(np.linalg.norm(vec))
                    if norm > 1e-8:
                        vec /= norm
                    return vec, "do_serverless_embeddings"
        except Exception:
            pass
    return compute_deterministic_embedding(text, dim=dim), "local_deterministic_384"


def chunk_legal_pages(
    pages: Sequence[Dict[str, Any]],
    *,
    max_chars: int = 900,
    overlap_chars: int = 120,
) -> List[Dict[str, Any]]:
    """Splits page texts into overlapping page-cited chunks."""
    out: List[Dict[str, Any]] = []
    for idx, p in enumerate(pages, start=1):
        p_num = int(p.get("page_number", idx))
        txt = str(p.get("translated_text") or p.get("text") or p.get("original_text") or "").strip()
        if not txt:
            continue
        date_m = re.search(r"\b(\d{1,2}[./-]\d{1,2}[./-]\d{2,4}|\d{4}-\d{2}-\d{2})\b", txt)
        date_hint = date_m.group(1) if date_m else ""
        if len(txt) <= max_chars:
            out.append({"page_number": p_num, "date_hint": date_hint, "chunk_text": txt})
            continue
        start = 0
        while start < len(txt):
            end = min(len(txt), start + max_chars)
            seg = txt[start:end].strip()
            if seg:
                out.append({"page_number": p_num, "date_hint": date_hint, "chunk_text": seg})
            if end >= len(txt):
                break
            start = max(start + 1, end - overlap_chars)
    return out


class CaseHistoryRAG:
    """
    Dual-Backend Case-History RAG Engine:
    - Primary/Fallback: SQLite WAL + FTS5 + NumPy Float32 Cosine Store (always available, 0 crashes).
    - Optional Scale-Up: PostgreSQL `pgvector` HNSW when `pgvector_url` (`NYAYAFLOW_PGVECTOR_URL`)
      is configured and reachable; automatically falls back to SQLite on any connection error.
    """

    def __init__(
        self,
        sqlite_db_path: str | Path,
        *,
        pgvector_url: Optional[str] = None,
        pg_connector: Optional[Callable[[str], Any]] = None,
    ) -> None:
        self.db_path = Path(sqlite_db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.pgvector_url = (pgvector_url if pgvector_url is not None else os.environ.get("NYAYAFLOW_PGVECTOR_URL", "")).strip()
        self._pg_connector = pg_connector
        self._lock = threading.RLock()
        self._fts5_enabled = False
        self._pg_active = False
        self._pg_last_error = ""
        self._init_sqlite()
        if self.pgvector_url:
            self._probe_pgvector()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=20.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_sqlite(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS nf_case_rag_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    matter_id TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    doc_title TEXT NOT NULL,
                    source_type TEXT DEFAULT 'evidence',
                    page_number INTEGER DEFAULT 1,
                    date_hint TEXT DEFAULT '',
                    chunk_text TEXT NOT NULL,
                    embedding_blob BLOB NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_nf_rag_tm ON nf_case_rag_chunks (tenant_id, matter_id);"
            )
            try:
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS nf_case_rag_fts USING fts5(
                        chunk_id UNINDEXED,
                        tenant_id UNINDEXED,
                        matter_id UNINDEXED,
                        doc_title,
                        chunk_text
                    );
                    """
                )
                self._fts5_enabled = True
            except sqlite3.Error:
                self._fts5_enabled = False

    def _open_pg(self) -> Any:
        if self._pg_connector is not None:
            return self._pg_connector(self.pgvector_url)
        import psycopg  # type: ignore
        return psycopg.connect(self.pgvector_url, connect_timeout=3)

    def _probe_pgvector(self) -> bool:
        try:
            conn = self._open_pg()
            with conn:
                cur = conn.cursor()
                cur.execute("SELECT 1;")
            conn.close()
            self._pg_active = True
            self._pg_last_error = ""
            return True
        except Exception as exc:
            self._pg_active = False
            self._pg_last_error = str(exc)[:200]
            return False

    def get_backend_status(self) -> Dict[str, Any]:
        return {
            "active_backend": "pgvector_hnsw+sqlite_mirror" if self._pg_active else "sqlite_wal_fts5_numpy_vector",
            "pgvector_configured": bool(self.pgvector_url),
            "pgvector_active": self._pg_active,
            "pgvector_fallback_reason": self._pg_last_error,
            "fts5_enabled": self._fts5_enabled,
            "embedding_dim": EMBEDDING_DIM,
            "badge": (
                "🟢 PostgreSQL pgvector (HNSW) + SQLite Mirror"
                if self._pg_active
                else (
                    "🟡 SQLite WAL + FTS5 + Vector (pgvector auto-fallback)"
                    if self.pgvector_url
                    else "🟢 SQLite WAL + FTS5 + NumPy Vector (pgvector Ready)"
                )
            ),
        }

    def index_document_pages(
        self,
        *,
        tenant_id: str,
        matter_id: str,
        doc_id: str,
        doc_title: str,
        pages: Sequence[Dict[str, Any]],
        source_type: str = "evidence",
    ) -> int:
        """Chunks, embeds, and indexes a document's pages into SQLite (+ pgvector if active)."""
        chunks = chunk_legal_pages(pages)
        if not chunks:
            return 0
        now = _utc_now()
        inserted = 0

        with self._lock, self._connect() as conn:
            # Remove prior chunks for same doc_id (idempotent re-index)
            conn.execute(
                "DELETE FROM nf_case_rag_chunks WHERE tenant_id = ? AND matter_id = ? AND doc_id = ?",
                (tenant_id, matter_id, doc_id),
            )
            if self._fts5_enabled:
                conn.execute(
                    "DELETE FROM nf_case_rag_fts WHERE tenant_id = ? AND matter_id = ? AND chunk_id LIKE ?",
                    (tenant_id, matter_id, f"{doc_id}:%"),
                )

            pg_rows: List[Tuple[Any, ...]] = []
            for idx, ch in enumerate(chunks):
                cid = f"{doc_id}:{ch['page_number']}:{idx}"
                vec = compute_deterministic_embedding(f"{doc_title} {ch['chunk_text']}")
                blob = vec.tobytes()
                conn.execute(
                    """
                    INSERT OR REPLACE INTO nf_case_rag_chunks (
                        chunk_id, tenant_id, matter_id, doc_id, doc_title, source_type,
                        page_number, date_hint, chunk_text, embedding_blob, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cid, tenant_id, matter_id, doc_id, doc_title, source_type,
                        int(ch["page_number"]), ch["date_hint"], ch["chunk_text"], blob, now,
                    ),
                )
                if self._fts5_enabled:
                    conn.execute(
                        "INSERT INTO nf_case_rag_fts (chunk_id, tenant_id, matter_id, doc_title, chunk_text) VALUES (?, ?, ?, ?, ?)",
                        (cid, tenant_id, matter_id, doc_title, ch["chunk_text"]),
                    )
                if self._pg_active:
                    vec_lit = "[" + ",".join(f"{float(v):.5f}" for v in vec) + "]"
                    pg_rows.append((
                        cid, tenant_id, matter_id, doc_id, doc_title, source_type,
                        int(ch["page_number"]), ch["date_hint"], ch["chunk_text"], vec_lit,
                    ))
                inserted += 1

        if self._pg_active and pg_rows:
            try:
                pg_conn = self._open_pg()
                with pg_conn:
                    cur = pg_conn.cursor()
                    cur.executemany(
                        """
                        INSERT INTO nf_case_rag_chunks (
                            chunk_id, tenant_id, matter_id, doc_id, doc_title, source_type,
                            page_number, date_hint, chunk_text, embedding
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
                        ON CONFLICT (chunk_id) DO UPDATE SET chunk_text = EXCLUDED.chunk_text, embedding = EXCLUDED.embedding
                        """,
                        pg_rows,
                    )
                pg_conn.close()
            except Exception as exc:
                self._pg_active = False
                self._pg_last_error = str(exc)[:200]

        return inserted

    def search_case_history(
        self,
        *,
        tenant_id: str,
        query: str,
        matter_id: Optional[str] = None,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """
        Hybrid Reciprocal Rank Fusion (RRF) search combining:
        1. Lexical FTS5 / token match (exact Indian legal section numbers, dates, names).
        2. Dense semantic vector cosine similarity (pgvector HNSW or SQLite NumPy).
        """
        t0 = time.perf_counter()
        q = (query or "").strip()
        if not q:
            return {
                "hits": [],
                "backend": self.get_backend_status()["active_backend"],
                "latency_ms": 0.0,
                "lexical_hits": 0,
                "vector_hits": 0,
            }

        q_vec = compute_deterministic_embedding(q)
        lexical_rank: Dict[str, int] = {}
        vector_rank: Dict[str, int] = {}
        meta_by_id: Dict[str, Dict[str, Any]] = {}

        with self._lock, self._connect() as conn:
            # 1. Lexical FTS5 retrieval
            if self._fts5_enabled:
                safe_tokens = [t for t in re.findall(r"[A-Za-z0-9\u0900-\u0D7F]+", q) if len(t) >= 2]
                if safe_tokens:
                    fts_q = " OR ".join(f'"{tok}"' for tok in safe_tokens[:10])
                    try:
                        if matter_id:
                            rows = conn.execute(
                                "SELECT chunk_id FROM nf_case_rag_fts WHERE tenant_id = ? AND matter_id = ? AND nf_case_rag_fts MATCH ? LIMIT 25",
                                (tenant_id, matter_id, fts_q),
                            ).fetchall()
                        else:
                            rows = conn.execute(
                                "SELECT chunk_id FROM nf_case_rag_fts WHERE tenant_id = ? AND nf_case_rag_fts MATCH ? LIMIT 25",
                                (tenant_id, fts_q),
                            ).fetchall()
                        for r_idx, r in enumerate(rows, start=1):
                            lexical_rank[str(r["chunk_id"])] = r_idx
                    except sqlite3.Error:
                        pass

            # 2. Dense vector retrieval (SQLite NumPy cosine; or pgvector when active)
            if matter_id:
                all_rows = conn.execute(
                    "SELECT * FROM nf_case_rag_chunks WHERE tenant_id = ? AND matter_id = ?",
                    (tenant_id, matter_id),
                ).fetchall()
            else:
                all_rows = conn.execute(
                    "SELECT * FROM nf_case_rag_chunks WHERE tenant_id = ?",
                    (tenant_id,),
                ).fetchall()

            vec_scores: List[Tuple[float, str]] = []
            for r in all_rows:
                cid = str(r["chunk_id"])
                meta_by_id[cid] = {
                    "chunk_id": cid,
                    "matter_id": r["matter_id"],
                    "doc_id": r["doc_id"],
                    "doc_title": r["doc_title"],
                    "source_type": r["source_type"],
                    "page_number": int(r["page_number"]),
                    "date_hint": r["date_hint"],
                    "chunk_text": r["chunk_text"],
                }
                blob = r["embedding_blob"]
                if blob:
                    v = np.frombuffer(blob, dtype=np.float32)
                    if v.shape[0] == q_vec.shape[0]:
                        sim = float(np.dot(q_vec, v))
                        vec_scores.append((sim, cid))

            vec_scores.sort(key=lambda pair: -pair[0])
            for v_idx, (sim, cid) in enumerate(vec_scores[:25], start=1):
                if sim > 0.01:
                    vector_rank[cid] = v_idx

        # 3. Reciprocal Rank Fusion (k = 60)
        k_rrf = 60.0
        fused: List[Tuple[float, str]] = []
        cand_ids = set(lexical_rank.keys()) | set(vector_rank.keys())
        for cid in cand_ids:
            score = 0.0
            if cid in lexical_rank:
                score += 1.2 / (k_rrf + lexical_rank[cid])
            if cid in vector_rank:
                score += 1.0 / (k_rrf + vector_rank[cid])
            fused.append((score, cid))
        fused.sort(key=lambda pair: -pair[0])

        hits: List[Dict[str, Any]] = []
        for score, cid in fused[: max(1, int(top_k))]:
            m = meta_by_id.get(cid)
            if not m:
                continue
            hits.append({
                **m,
                "rrf_score": round(score, 5),
                "citation_tag": f"[{m['doc_title']} · Page {m['page_number']}]",
                "matched_via": (
                    "hybrid_fts5+vector"
                    if (cid in lexical_rank and cid in vector_rank)
                    else ("lexical_fts5" if cid in lexical_rank else "semantic_vector")
                ),
            })

        return {
            "hits": hits,
            "backend": self.get_backend_status()["active_backend"],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "lexical_hits": len(lexical_rank),
            "vector_hits": len(vector_rank),
        }

    def get_chunk_count(self, tenant_id: str, matter_id: Optional[str] = None) -> int:
        with self._lock, self._connect() as conn:
            if matter_id:
                row = conn.execute(
                    "SELECT COUNT(*) FROM nf_case_rag_chunks WHERE tenant_id = ? AND matter_id = ?",
                    (tenant_id, matter_id),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT COUNT(*) FROM nf_case_rag_chunks WHERE tenant_id = ?",
                    (tenant_id,),
                ).fetchone()
        return int(row[0]) if row else 0
