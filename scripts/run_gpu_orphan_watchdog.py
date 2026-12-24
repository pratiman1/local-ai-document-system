#!/usr/bin/env python3
"""
scripts/run_gpu_orphan_watchdog.py
----------------------------------
Commit C: Standalone OS-Level Ephemeral GPU Orphan & Stall Watchdog
(Executed every 5 minutes by `localai-gpu-watchdog.timer`, independent of Streamlit).

Safety Invariants:
  1. Single-Instance File Lock (`fcntl.flock` on `/tmp/klingua_gpu_watchdog.lock`).
  2. 10-Minute Boot Grace Window (`BOOT_GRACE_SECONDS = 600` on DO `created_at`) so newly
     booting droplets are never destroyed prematurely, while orphaned tagged droplets
     older than 10 minutes with no active SQLite row ARE swept cleanly.
     A server whose app fell silent for 6 minutes during start-up is destroyed without waiting for that window.
  3. Enforces heartbeat stall (`stall_timeout_minutes`, default 18m) and hard wall-clock
     (`max_runtime_minutes`, default 180m) ceilings from `storage/gpu_fleet_runs.db`.
  4. Always destroys exclusively via 4-check `destroy_droplet_verified()` (which fails closed
     if `node1_droplet_id` is empty and treats HTTP 404 as idempotent success).

100% pure-Python — zero PySide6, zero `ui/`, zero `streamlit` imports.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

from services.do_api_client import DEFAULT_NODE1_PUBLIC_IP, DigitalOceanAPIClient
from services.gpu_ephemeral_orchestrator import (
    H100_HOURLY_USD_ESTIMATE,
    GpuFleetRunLedger,
    parse_iso_utc,
)
from services.runtime_incident_store import record_runtime_incident
from services.runtime_secrets import RuntimeSecretsService

BOOT_GRACE_SECONDS = 600  # 10-minute grace window from DO `created_at`
DROPLET_LIST_PAGE_SIZE = 50  # `per_page` in DigitalOceanAPIClient.list_ephemeral_gpu_droplets
# While a server starts, the app reports every few seconds. Six silent minutes mean that the app is gone.
STARTING_RUN_STATUSES = frozenset({"provisioning", "booting_ssh"})
STARTING_SILENCE_SECONDS = 360
ACTIVE_RUN_STATUSES = frozenset({"provisioning", "booting_ssh", "running", "handoff"})


def evaluate_droplet_for_watchdog_sweep(
    droplet: Dict[str, Any],
    *,
    ledger_row: Optional[Dict[str, Any]],
    now_utc: datetime,
    boot_grace_seconds: int = BOOT_GRACE_SECONDS,
    default_stall_minutes: int = 18,
    default_max_runtime_minutes: int = 180,
) -> Dict[str, Any]:
    """
    Pure deterministic decision helper returning `{"should_destroy": bool, "reason": str, "age_seconds": float}`.
    """
    created_dt = parse_iso_utc(str(droplet.get("created_at") or ""))
    if created_dt is None:
        return {"should_destroy": False, "reason": "missing_created_at", "age_seconds": 0.0}

    age_s = max(0.0, (now_utc - created_dt).total_seconds())
    if ledger_row is not None and str(ledger_row.get("status") or "").strip().lower() in STARTING_RUN_STATUSES:
        last_sign = parse_iso_utc(str(ledger_row.get("last_heartbeat_utc") or "")) or created_dt
        silent_s = (now_utc - last_sign).total_seconds()
        if silent_s > STARTING_SILENCE_SECONDS:
            return {
                "should_destroy": True,
                "reason": f"app_gone_while_starting_{int(silent_s)}s",
                "age_seconds": round(age_s, 1),
            }
    if age_s < float(boot_grace_seconds):
        return {"should_destroy": False, "reason": "within_10m_boot_grace", "age_seconds": round(age_s, 1)}

    if ledger_row is None:
        return {
            "should_destroy": True,
            "reason": f"orphan_no_sqlite_ledger_row_age_{int(age_s)}s",
            "age_seconds": round(age_s, 1),
        }

    status = str(ledger_row.get("status") or "").strip().lower()
    if status not in ACTIVE_RUN_STATUSES:
        return {
            "should_destroy": True,
            "reason": f"orphan_terminal_ledger_status_{status}_age_{int(age_s)}s",
            "age_seconds": round(age_s, 1),
        }

    max_run_m = max(10, int(ledger_row.get("max_runtime_minutes") or default_max_runtime_minutes))
    if age_s > float(max_run_m * 60):
        return {
            "should_destroy": True,
            "reason": f"hard_wall_clock_exceeded_{max_run_m}m",
            "age_seconds": round(age_s, 1),
        }

    stall_m = max(5, int(ledger_row.get("stall_timeout_minutes") or default_stall_minutes))
    hb_dt = parse_iso_utc(str(ledger_row.get("last_heartbeat_utc") or "")) or created_dt
    hb_idle_s = max(0.0, (now_utc - hb_dt).total_seconds())
    if hb_idle_s > float(stall_m * 60):
        return {
            "should_destroy": True,
            "reason": f"heartbeat_stalled_{int(hb_idle_s)}s_gt_{stall_m}m",
            "age_seconds": round(age_s, 1),
        }

    return {"should_destroy": False, "reason": "healthy_active_run", "age_seconds": round(age_s, 1)}


def close_runs_without_server(
    ledger: GpuFleetRunLedger,
    *,
    live_droplet_ids: Set[str],
    now_utc: datetime,
    boot_grace_seconds: int = BOOT_GRACE_SECONDS,
    dry_run: bool = False,
) -> List[str]:
    """
    Closes ledger rows whose server no longer exists, for example after the app was killed mid-run.
    A row counts as abandoned only after its own stall limit, so a server that is still being created is safe.
    """
    closed: List[str] = []
    for row in ledger.list_open_runs():
        if str(row.get("droplet_id") or "") in live_droplet_ids:
            continue
        last_seen = parse_iso_utc(str(row.get("last_heartbeat_utc") or row.get("created_at_utc") or ""))
        quiet_limit_s = max(float(boot_grace_seconds), float(row.get("stall_timeout_minutes") or 18) * 60.0)
        if last_seen is None or (now_utc - last_seen).total_seconds() <= quiet_limit_s:
            continue
        closed.append(str(row["run_id"]))
        if not dry_run:
            ledger.update_run(
                str(row["run_id"]),
                status="closed_server_gone",
                incident_note=f"watchdog: server no longer exists (was {row.get('status')})",
            )
    return closed


def run_watchdog_sweep(
    *,
    client: DigitalOceanAPIClient,
    ledger: GpuFleetRunLedger,
    node1_droplet_id: Any,
    node1_ip: str = DEFAULT_NODE1_PUBLIC_IP,
    nyayaflow_droplet_id: Any = "",
    nyayaflow_server_host: str = "",
    boot_grace_seconds: int = BOOT_GRACE_SECONDS,
    dry_run: bool = False,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    admin = type("WatchdogAdmin", (), {"user_id": "systemd_watchdog", "username": "watchdog", "role": "admin", "tenant_id": "system"})()
    eff_now = now_utc or datetime.now(timezone.utc)
    tagged_droplets = client.list_ephemeral_gpu_droplets(current_user=admin)

    inspected: List[Dict[str, Any]] = []
    destroyed_ids: List[str] = []

    for d in tagged_droplets:
        d_id = str(d.get("id") or "")
        d_name = str(d.get("name") or "")
        row = ledger.get_run_by_droplet_id(d_id)
        decision = evaluate_droplet_for_watchdog_sweep(
            d,
            ledger_row=row,
            now_utc=eff_now,
            boot_grace_seconds=boot_grace_seconds,
        )
        rec_info: Dict[str, Any] = {
            "droplet_id": d_id,
            "name": d_name,
            "age_seconds": decision["age_seconds"],
            "should_destroy": decision["should_destroy"],
            "reason": decision["reason"],
        }
        if decision["should_destroy"]:
            del_res = client.destroy_droplet_verified(
                current_user=admin,
                droplet_id=d_id,
                node1_droplet_id=node1_droplet_id,
                node1_ip=node1_ip,
                nyayaflow_droplet_id=nyayaflow_droplet_id,
                nyayaflow_server_host=nyayaflow_server_host,
                dry_run=dry_run,
            )
            rec_info["destroy_result"] = del_res
            if not dry_run:
                destroyed_ids.append(d_id)
                if row is not None:
                    ledger.update_run(
                        str(row["run_id"]),
                        status="watchdog_destroyed",
                        estimated_cost_usd=round(decision["age_seconds"] / 3600.0 * H100_HOURLY_USD_ESTIMATE, 4),
                        destroyed_at_utc=eff_now.isoformat(),
                        incident_note=f"watchdog:{decision['reason']}",
                    )
                record_runtime_incident(
                    "run_gpu_orphan_watchdog",
                    "run_watchdog_sweep",
                    RuntimeError(f"Watchdog destroyed ephemeral GPU droplet {d_id} ({d_name}): {decision['reason']}"),
                    severity="warning",
                )
        inspected.append(rec_info)

    # A full page may hide further servers, so "not listed" would not prove that one is gone.
    closed_run_ids: List[str] = []
    if len(tagged_droplets) < DROPLET_LIST_PAGE_SIZE:
        closed_run_ids = close_runs_without_server(
            ledger,
            live_droplet_ids={str(d.get("id") or "") for d in tagged_droplets},
            now_utc=eff_now,
            boot_grace_seconds=boot_grace_seconds,
            dry_run=dry_run,
        )

    return {
        "ok": True,
        "dry_run": dry_run,
        "checked_at_utc": eff_now.isoformat(),
        "tagged_droplets_found": len(tagged_droplets),
        "destroyed_count": len(destroyed_ids),
        "destroyed_ids": destroyed_ids,
        "closed_run_ids": closed_run_ids,
        "inspected": inspected,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="5-minute Ephemeral GPU Orphan & Stall Watchdog")
    parser.add_argument("--dry-run", action="store_true", help="Evaluate without issuing DELETE")
    parser.add_argument("--lock-file", default="/tmp/klingua_gpu_watchdog.lock")
    parser.add_argument("--storage-root", type=Path, default=None)
    args = parser.parse_args(argv)

    lock_fh = open(args.lock_file, "w", encoding="utf-8")
    if fcntl is not None:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(json.dumps({"ok": True, "skipped": "another_watchdog_instance_running"}))
            return 0

    try:
        storage_root = Path(args.storage_root) if args.storage_root else (REPO_ROOT / "storage")
        rts = RuntimeSecretsService()
        pat = ((rts.vault.get_internal_record("do_personal_access_token") or {}).get("value") or "").strip()
        if not pat:
            print(json.dumps({"ok": False, "skipped": "no_do_personal_access_token_configured"}))
            return 0

        node1_id = os.environ.get("LOCALAI_NODE1_DROPLET_ID", "").strip()
        if not node1_id.isdigit():
            # Fail closed AND loud: without the protected id the sweep must not delete anything, and a
            # non-zero exit makes systemd show the unit as failed instead of silently doing nothing.
            print(json.dumps({"ok": False, "error": "LOCALAI_NODE1_DROPLET_ID_not_set_or_not_numeric",
                              "hint": "create /etc/localai/fleet.env from scripts/fleet.env.example"}))
            return 2
        node1_ip = os.environ.get("LOCALAI_NODE1_PUBLIC_IP", DEFAULT_NODE1_PUBLIC_IP).strip()
        nyaya_id = os.environ.get("LOCALAI_NYAYAFLOW_DROPLET_ID", "").strip()
        nyaya_host = os.environ.get("LOCALAI_NYAYAFLOW_HOST", "").strip()

        client = DigitalOceanAPIClient(api_token=pat)
        ledger = GpuFleetRunLedger(db_path=storage_root / "gpu_fleet_runs.db")
        summary = run_watchdog_sweep(
            client=client,
            ledger=ledger,
            node1_droplet_id=node1_id,
            node1_ip=node1_ip,
            nyayaflow_droplet_id=nyaya_id,
            nyayaflow_server_host=nyaya_host,
            dry_run=bool(args.dry_run),
        )
        print(json.dumps(summary))
        return 0
    finally:
        if fcntl is not None:
            try:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            except OSError as _unl_exc:
                sys.stderr.write(f"unlock warning: {_unl_exc}\n")
        lock_fh.close()


if __name__ == "__main__":
    raise SystemExit(main())
