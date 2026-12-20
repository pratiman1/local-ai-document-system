#!/usr/bin/env python3
"""
scripts/purge_truncated_tm.py
-----------------------------
Fix 7: One-time (and repeatable) audit & cleanup tool for legacy 1,200-char preview-truncated
Translation Memory rows and PageQueueStore spillover files.

Behavior:
  - Default mode (`--dry-run`): read-only scan; prints per-tenant Translation Memory stats and
    lists any PageQueueStore `page_*.json` files that look truncated. Modifies nothing.
  - Apply mode (`--apply`): before modifying any SQLite database, creates a WAL-consistent
    timestamped backup (`<db>.bak_<YYYYMMDDTHHMMSSZ>`) via `sqlite3.Connection.backup(...)`,
    then deletes `translation_memory` entries failing `looks_truncated` and checkpoints WAL.
  - PageQueueStore `page_*.json` files are ALWAYS report-only and are NEVER deleted automatically.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from translation.quality_checker import looks_truncated


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _discover_tm_databases(storage_root: Path) -> List[Path]:
    if not storage_root.is_dir():
        return []
    found: List[Path] = []
    seen: set[Path] = set()
    for pat in ("tenants/*/cache/translation_memory*.db", "**/translation_memory*.db"):
        for p in sorted(storage_root.glob(pat)):
            if not p.is_file() or ".bak_" in p.name or p.name.endswith(("-wal", "-shm")):
                continue
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                found.append(p)
    return found


def _backup_sqlite_wal_safe(src_db: Path, stamp: str) -> Path:
    backup_path = src_db.with_name(f"{src_db.name}.bak_{stamp}")
    with sqlite3.connect(str(src_db), timeout=15.0) as src_conn:
        with sqlite3.connect(str(backup_path), timeout=15.0) as dst_conn:
            src_conn.backup(dst_conn)
    if not backup_path.is_file() or backup_path.stat().st_size == 0:
        raise RuntimeError(f"Failed to verify SQLite backup at {backup_path}")
    return backup_path


def _scan_page_queue_dirs(queue_dirs: Sequence[Path]) -> List[Dict[str, Any]]:
    flagged_pages: List[Dict[str, Any]] = []
    seen_files: set[Path] = set()
    for q_root in queue_dirs:
        if not q_root.is_dir():
            continue
        for p_file in sorted(q_root.rglob("page_*.json")):
            rp = p_file.resolve()
            if rp in seen_files or not p_file.is_file():
                continue
            seen_files.add(rp)
            try:
                payload = json.loads(p_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(payload, dict):
                continue
            orig_txt = str(payload.get("original_text") or "").strip()
            tran_txt = str(payload.get("translated_text") or "").strip()
            tran_cut = bool(tran_txt and looks_truncated(tran_txt, orig_txt or None))
            orig_cut = bool(orig_txt and looks_truncated(orig_txt, None))
            if tran_cut or orig_cut:
                parts = p_file.parts
                tenant_id = parts[-3] if len(parts) >= 3 else "unknown"
                job_id = parts[-2] if len(parts) >= 2 else "unknown"
                flagged_pages.append({
                    "tenant_id": tenant_id,
                    "job_id": job_id,
                    "page_number": int(payload.get("page_number") or 0),
                    "path": str(p_file),
                    "translated_truncated": tran_cut,
                    "original_truncated": orig_cut,
                    "translated_len": len(tran_txt),
                    "original_len": len(orig_txt),
                })
    return flagged_pages


def purge_truncated_tm_and_scan_pages(
    storage_root: Path,
    *,
    apply: bool = False,
    page_queue_dirs: Optional[Sequence[Path]] = None,
    include_system_tmp_queue: bool = True,
) -> Dict[str, Any]:
    """
    Scans (and with `apply=True`, backs up & cleans) all tenant `translation_memory.db` files
    under `storage_root`, plus scans `PageQueueStore` JSON page files (report-only).
    """
    stamp = _utc_stamp()
    tm_dbs = _discover_tm_databases(storage_root)
    per_tenant_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: {"checked": 0, "matched": 0, "removed": 0})
    db_reports: List[Dict[str, Any]] = []
    total_checked = 0
    total_matched = 0
    total_removed = 0

    for db_p in tm_dbs:
        with sqlite3.connect(str(db_p), timeout=15.0) as conn:
            tbl = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='translation_memory'"
            ).fetchone()
            if tbl is None:
                continue
            cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(translation_memory)").fetchall()}
            if "is_human_locked" in cols:
                rows = conn.execute(
                    "SELECT tm_key, tenant_id, translated_text FROM translation_memory "
                    "WHERE COALESCE(is_human_locked, 0) = 0 ORDER BY tenant_id, tm_key"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT tm_key, tenant_id, translated_text FROM translation_memory ORDER BY tenant_id, tm_key"
                ).fetchall()

        bad_keys: List[Tuple[str, str]] = []
        db_checked = 0
        for tm_key, tenant_id, tr_text in rows:
            t_id = str(tenant_id or "default")
            db_checked += 1
            total_checked += 1
            per_tenant_stats[t_id]["checked"] += 1
            if looks_truncated(str(tr_text or ""), None):
                bad_keys.append((str(tm_key), t_id))
                per_tenant_stats[t_id]["matched"] += 1
                total_matched += 1

        backup_created: Optional[str] = None
        db_removed = 0
        if apply and bad_keys:
            bkp = _backup_sqlite_wal_safe(db_p, stamp)
            backup_created = str(bkp)
            with sqlite3.connect(str(db_p), timeout=15.0) as wconn:
                wconn.executemany(
                    "DELETE FROM translation_memory WHERE tm_key = ? AND tenant_id = ?",
                    bad_keys,
                )
                wconn.commit()
                try:
                    wconn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                except sqlite3.Error:
                    pass
            db_removed = len(bad_keys)
            total_removed += db_removed
            for _k, t_id in bad_keys:
                per_tenant_stats[t_id]["removed"] += 1

        db_reports.append({
            "db_path": str(db_p),
            "checked": db_checked,
            "matched": len(bad_keys),
            "removed": db_removed,
            "backup_path": backup_created,
        })

    q_dirs: List[Path] = (
        list(page_queue_dirs)
        if page_queue_dirs is not None
        else [storage_root / "page_queue"]
    )
    if page_queue_dirs is None and include_system_tmp_queue:
        q_dirs.append(Path(tempfile.gettempdir()) / "localai_page_queue")

    truncated_page_files = _scan_page_queue_dirs(q_dirs)

    return {
        "mode": "apply" if apply else "dry-run",
        "storage_root": str(storage_root),
        "databases_scanned": len(db_reports),
        "total_checked": total_checked,
        "total_matched": total_matched,
        "total_removed": total_removed,
        "per_tenant": {k: dict(v) for k, v in sorted(per_tenant_stats.items())},
        "databases": db_reports,
        "truncated_page_queue_files": truncated_page_files,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Scan and purge 1,200-char preview-truncated Translation Memory rows (default: --dry-run)."
    )
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--dry-run", action="store_true", help="Report only; make zero changes (default).")
    mode_grp.add_argument("--apply", action="store_true", help="Backup SQLite DBs first, then delete truncated TM rows.")
    parser.add_argument(
        "--storage-root",
        type=Path,
        default=None,
        help="Path to storage/ directory (defaults to server settings storage_root or ./storage).",
    )
    parser.add_argument(
        "--no-tmp-queue",
        action="store_true",
        help="Skip scanning /tmp/localai_page_queue in addition to <storage_root>/page_queue.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    storage_root = args.storage_root
    if storage_root is None:
        import os

        env_sr = os.environ.get("LOCALAI_STORAGE_ROOT", "").strip()
        storage_root = Path(env_sr) if env_sr else (REPO_ROOT / "storage")

    summary = purge_truncated_tm_and_scan_pages(
        Path(storage_root),
        apply=bool(args.apply),
        include_system_tmp_queue=not bool(args.no_tmp_queue),
    )

    print(f"=== purge_truncated_tm.py ({summary['mode'].upper()}) ===")
    print(f"Storage root       : {summary['storage_root']}")
    print(f"TM DBs scanned     : {summary['databases_scanned']}")
    print(f"TM entries checked : {summary['total_checked']}")
    print(f"TM truncated found : {summary['total_matched']}")
    print(f"TM entries removed : {summary['total_removed']}")
    if summary["per_tenant"]:
        print("\nPer-tenant Translation Memory summary:")
        for t_id, st in summary["per_tenant"].items():
            print(
                f"  - tenant={t_id}: checked={st['checked']}, "
                f"matched={st['matched']}, removed={st['removed']}"
            )
    for dbr in summary["databases"]:
        if dbr["backup_path"]:
            print(f"  [BACKUP] {dbr['db_path']} -> {dbr['backup_path']}")

    p_files = summary["truncated_page_queue_files"]
    print(f"\nPageQueueStore truncated page files found (report-only, NOT deleted): {len(p_files)}")
    for pf in p_files:
        print(
            f"  - tenant={pf['tenant_id']} job={pf['job_id']} page={pf['page_number']} "
            f"(orig_len={pf['original_len']}, trans_len={pf['translated_len']}): {pf['path']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
