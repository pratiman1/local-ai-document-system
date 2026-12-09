"""
services/page_queue_store.py
----------------------------
Memory-Managed Disk-Backed Page Queue & Bounded LRU Page Loader.

Prevents RAM bloat during long-book background processing and live page viewing on
modest CPU-only VPS instances:
  - Spills each completed page's full text + grammar HTML diff to an atomic JSON file
    under `<base_dir>/<tenant_id>/<job_id>/page_0001.json`.
  - Maintains a thread-safe, bounded `OrderedDict` LRU cache (`max_cached_pages=8`)
    so opening pages on-demand never accumulates hundreds of pages in RAM.
  - Provides deterministic helpers `is_page_sequence_complete(...)` (controls when a
    page's live `👁️ View` button unlocks) and `paginate_page_numbers(...)` (15-row
    windowed UI rendering).

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import copy
import gc
import json
import os
import re
import shutil
import tempfile
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_.\-]+")


def _safe_segment(raw: str, fallback: str = "default") -> str:
    clean = _SAFE_ID_RE.sub("_", str(raw or "").strip()).strip("._-")
    return (clean[:80] if clean else fallback)


def is_page_sequence_complete(
    page_state: Optional[Dict[str, Any]],
    completed_page_numbers: Set[int] | Sequence[int],
    page_number: int,
) -> bool:
    """
    Returns True ONLY when `page_number` has completed its processing sequence and is
    ready to open in the live viewer (unlocking the per-page `👁️ View` button).
    """
    pn = int(page_number)
    ready_set = completed_page_numbers if isinstance(completed_page_numbers, set) else set(int(x) for x in completed_page_numbers)
    if pn not in ready_set:
        return False
    if not page_state:
        return True
    ss = page_state.get("stage_status") or {}
    if not ss:
        return True
    # Must not have any stage still actively running, and at least Parse(1) + Translate(2) done
    statuses = {int(k): str(v).lower() for k, v in ss.items() if str(k).isdigit()}
    if any(st == "running" for st in statuses.values()):
        return False
    if statuses.get(2) == "done":
        # If Stage 4 (Format/Align) was recorded, require it to be done too
        if 4 in statuses and statuses[4] != "done":
            return False
        return True
    return False


def paginate_page_numbers(
    all_page_numbers: Sequence[int],
    *,
    window_index: int = 0,
    page_size: int = 15,
) -> Tuple[List[int], int, int]:
    """
    Slices a potentially large page list into a fixed-size UI window (default 15 rows)
    so 2-second live polls never render hundreds of Streamlit buttons at once.
    Returns `(visible_pages, safe_window_index, total_windows)`.
    """
    ordered = sorted(int(x) for x in all_page_numbers)
    if not ordered:
        return [], 0, 1
    size = max(1, int(page_size))
    total_windows = max(1, (len(ordered) + size - 1) // size)
    safe_idx = max(0, min(total_windows - 1, int(window_index)))
    start = safe_idx * size
    return ordered[start : start + size], safe_idx, total_windows


class PageQueueStore:
    """
    Thread-safe, tenant-isolated disk spillover store + bounded LRU cache for live job pages.
    """

    def __init__(
        self,
        *,
        base_dir: Optional[Path] = None,
        max_cached_pages: int = 8,
    ) -> None:
        if base_dir is None:
            base_dir = Path(tempfile.gettempdir()) / "localai_page_queue"
        self._base_dir = Path(base_dir)
        self._base_dir.mkdir(parents=True, exist_ok=True)
        self._max_cached = max(2, int(max_cached_pages))
        self._lock = threading.Lock()
        self._lru: "OrderedDict[Tuple[str, str, int], Dict[str, Any]]" = OrderedDict()
        self._ready_pages: Dict[Tuple[str, str], Set[int]] = {}

    def _job_dir(self, tenant_id: str, job_id: str) -> Path:
        t_seg = _safe_segment(tenant_id, "tenant")
        j_seg = _safe_segment(job_id, "job")
        target = (self._base_dir / t_seg / j_seg).resolve()
        base_res = self._base_dir.resolve()
        if base_res not in target.parents and target != base_res:
            raise ValueError("Invalid tenant/job path segment.")
        return target

    def _page_path(self, tenant_id: str, job_id: str, page_number: int) -> Path:
        jdir = self._job_dir(tenant_id, job_id)
        return jdir / f"page_{max(0, int(page_number)):05d}.json"

    def save_page(
        self,
        tenant_id: str,
        job_id: str,
        page_number: int,
        page_payload: Dict[str, Any],
    ) -> None:
        """Atomically spills a page payload to disk and updates the bounded LRU cache."""
        pn = int(page_number)
        jdir = self._job_dir(tenant_id, job_id)
        jdir.mkdir(parents=True, exist_ok=True)
        p_path = self._page_path(tenant_id, job_id, pn)
        tmp_path = jdir / f".page_{pn:05d}.{os.getpid()}.{threading.get_ident()}.tmp"

        payload_copy = copy.deepcopy(page_payload)
        encoded = json.dumps(payload_copy, ensure_ascii=False, default=str).encode("utf-8")
        try:
            tmp_path.write_bytes(encoded)
            os.replace(tmp_path, p_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

        key = (str(tenant_id), str(job_id), pn)
        with self._lock:
            self._ready_pages.setdefault((str(tenant_id), str(job_id)), set()).add(pn)
            self._lru[key] = payload_copy
            self._lru.move_to_end(key)
            while len(self._lru) > self._max_cached:
                self._lru.popitem(last=False)

    def load_page(
        self,
        tenant_id: str,
        job_id: str,
        page_number: int,
    ) -> Optional[Dict[str, Any]]:
        """Loads ONLY the single requested page from LRU cache or disk (tenant-isolated)."""
        pn = int(page_number)
        key = (str(tenant_id), str(job_id), pn)
        with self._lock:
            if key in self._lru:
                self._lru.move_to_end(key)
                return copy.deepcopy(self._lru[key])

        p_path = self._page_path(tenant_id, job_id, pn)
        if not p_path.is_file():
            return None
        try:
            loaded = json.loads(p_path.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                return None
        except Exception:
            return None

        with self._lock:
            self._lru[key] = loaded
            self._lru.move_to_end(key)
            while len(self._lru) > self._max_cached:
                self._lru.popitem(last=False)
            return copy.deepcopy(loaded)

    def list_ready_page_numbers(self, tenant_id: str, job_id: str) -> List[int]:
        """Returns sorted ready page numbers without reading page bodies into RAM."""
        with self._lock:
            cached_set = self._ready_pages.get((str(tenant_id), str(job_id)))
            if cached_set:
                return sorted(cached_set)
        jdir = self._job_dir(tenant_id, job_id)
        if not jdir.is_dir():
            return []
        nums: List[int] = []
        for p in jdir.glob("page_*.json"):
            m = re.fullmatch(r"page_(\d+)\.json", p.name)
            if m:
                nums.append(int(m.group(1)))
        return sorted(nums)

    @property
    def cached_page_count(self) -> int:
        with self._lock:
            return len(self._lru)

    def save_job_manifest(
        self,
        tenant_id: str,
        job_id: str,
        manifest: Dict[str, Any],
    ) -> None:
        """Atomically persists a lightweight ~1 KB job progress manifest so jobs survive restarts."""
        jdir = self._job_dir(tenant_id, job_id)
        jdir.mkdir(parents=True, exist_ok=True)
        m_path = jdir / "job_manifest.json"
        tmp_path = jdir / f".manifest.{os.getpid()}.{threading.get_ident()}.tmp"
        encoded = json.dumps(manifest, ensure_ascii=False, default=str).encode("utf-8")
        try:
            tmp_path.write_bytes(encoded)
            os.replace(tmp_path, m_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def load_job_manifest(self, tenant_id: str, job_id: str) -> Optional[Dict[str, Any]]:
        """Loads a single persisted job manifest for `(tenant_id, job_id)` if present."""
        m_path = self._job_dir(tenant_id, job_id) / "job_manifest.json"
        if not m_path.is_file():
            return None
        try:
            obj = json.loads(m_path.read_text(encoding="utf-8"))
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None

    def list_persisted_manifests(self, tenant_id: str, *, limit: int = 10) -> List[Dict[str, Any]]:
        """Lists persisted job manifests for `tenant_id` newest-first."""
        t_dir = (self._base_dir / _safe_segment(tenant_id, "tenant")).resolve()
        base_res = self._base_dir.resolve()
        if base_res not in t_dir.parents and t_dir != base_res:
            return []
        if not t_dir.is_dir():
            return []
        found: List[Tuple[float, Dict[str, Any]]] = []
        for jdir in t_dir.iterdir():
            if not jdir.is_dir():
                continue
            m_path = jdir / "job_manifest.json"
            if not m_path.is_file():
                continue
            try:
                mtime = m_path.stat().st_mtime
                obj = json.loads(m_path.read_text(encoding="utf-8"))
                if isinstance(obj, dict) and str(obj.get("tenant_id") or "") == str(tenant_id):
                    found.append((mtime, obj))
            except Exception:
                continue
        found.sort(key=lambda x: x[0], reverse=True)
        return [item[1] for item in found[: max(1, int(limit))]]

    def evict_job(self, tenant_id: str, job_id: str, *, delete_files: bool = False) -> None:
        """Evicts a job's pages from the LRU cache (and optionally deletes spillover files)."""
        t_str, j_str = str(tenant_id), str(job_id)
        with self._lock:
            drop_keys = [k for k in self._lru.keys() if k[0] == t_str and k[1] == j_str]
            for k in drop_keys:
                self._lru.pop(k, None)
            if delete_files:
                self._ready_pages.pop((t_str, j_str), None)
        if delete_files:
            try:
                jdir = self._job_dir(t_str, j_str)
                if jdir.is_dir():
                    shutil.rmtree(jdir, ignore_errors=True)
            except Exception:
                pass
        gc.collect()
