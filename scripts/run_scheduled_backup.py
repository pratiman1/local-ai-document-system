#!/usr/bin/env python3
"""
scripts/run_scheduled_backup.py
-------------------------------
Automated daily backup runner invoked by `localai-backup.timer`.
Resolves DigitalOcean Spaces credentials dynamically from the encrypted
`AdminCredentialVault` (`RuntimeSecretsService`) — zero plaintext keys in systemd/cron!
Also creates a local timestamped SQLite `.backup` snapshot if Spaces is not configured yet.
"""

from __future__ import annotations

import shutil
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.do_cloud_controller import execute_do_cloud_action
from services.runtime_incident_store import record_runtime_incident
from services.runtime_secrets import get_runtime_secrets_service


def run_automated_backup(
    *,
    storage_root: Optional[Path] = None,
    runtime_secrets: Optional[Any] = None,
    subprocess_runner: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    eff_storage = Path(storage_root) if storage_root is not None else (PROJECT_ROOT / "storage")
    backup_dir = eff_storage / "local_backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    # 1. Always take consistent local SQLite backups of the app, NyayaFlow, glossaries and edition details
    snapped: list[str] = []
    for db_name in ("localai_app.db", "nyayaflow.db", "book_terminology.db", "book_editions.db"):
        src_db = eff_storage / db_name
        if src_db.is_file():
            dst_db = backup_dir / f"{src_db.stem}_{ts}.db"
            src_conn = sqlite3.connect(str(src_db), timeout=5.0)
            dst_conn = sqlite3.connect(str(dst_db), timeout=5.0)
            try:
                src_conn.backup(dst_conn)
                snapped.append(str(dst_db))
            finally:
                dst_conn.close()
                src_conn.close()

    # Keep only the 7 most recent local snapshots per DB to bound disk usage
    for db_stem in ("localai_app", "nyayaflow", "book_terminology", "book_editions"):
        old_files = sorted(backup_dir.glob(f"{db_stem}_*.db"), reverse=True)[7:]
        for old_f in old_files:
            try:
                old_f.unlink()
            except OSError:
                pass

    # 2. If DigitalOcean Spaces is configured in the encrypted vault, sync offsite too
    rts = runtime_secrets if runtime_secrets is not None else get_runtime_secrets_service()
    creds = rts.get_do_cloud_credentials()
    spaces_synced = False
    spaces_log = "DigitalOcean Spaces not configured in Admin Vault; local snapshot saved."

    if creds.get("do_spaces_key") and creds.get("do_spaces_secret"):
        sys_admin = SimpleNamespace(user_id="systemd_backup", tenant_id="system", role="admin", username="systemd")
        res = execute_do_cloud_action(
            current_user=sys_admin,
            action="backup-spaces",
            dry_run=False,
            do_spaces_key=creds["do_spaces_key"],
            do_spaces_secret=creds["do_spaces_secret"],
            region=creds.get("do_spaces_region") or "blr1",
            bucket_name=creds.get("do_spaces_bucket") or "localai-doc-backups",
            subprocess_runner=subprocess_runner,
            timeout=3600,  # the first copy of the whole library is far longer than the 300 s default
        )
        spaces_synced = bool(res.get("ok"))
        spaces_log = str(res.get("log") or "")

    return {
        "ok": True,
        "timestamp_utc": ts,
        "local_snapshots": snapped,
        "spaces_synced": spaces_synced,
        "spaces_log": spaces_log,
    }


def main() -> int:
    """Fails unless a copy left the server: a backup that dies with the server is not a backup."""
    out = run_automated_backup()
    print(f"[BACKUP] {out['timestamp_utc']} | local={len(out['local_snapshots'])} | spaces_synced={out['spaces_synced']}")
    if out["spaces_log"]:
        print(out["spaces_log"])
    if not out["spaces_synced"]:
        print("[BACKUP] FAILED: no copy was stored outside this server.")
        record_runtime_incident(
            "scripts.run_scheduled_backup",
            "main",
            "No backup copy was stored outside this server. Check the DigitalOcean Spaces keys and bucket in Admin Vault.",
            severity="error",
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
