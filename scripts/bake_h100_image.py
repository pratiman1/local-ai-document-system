#!/usr/bin/env python3
"""
scripts/bake_h100_image.py
--------------------------
Makes a new H100 server image that already holds the translation model and the software that serves it,
so a book no longer waits for them to be installed and downloaded on every rented server.

It rents one H100 from the present image (paid), installs and downloads, saves the result as a new image
and destroys the server. The present image is not changed or deleted, so it stays as the way back.

    python scripts/bake_h100_image.py --name <new image name>                      # shows what would happen
    python scripts/bake_h100_image.py --name <new image name> --rent --max-usd 15

It needs the settings the app has (/etc/localai/fleet.env and the storage folder). Afterwards set
LOCALAI_H100_SNAPSHOT_NAME to the new name.
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.batch_book_run import _do_token, rent_h100
from services.do_api_client import DigitalOceanAPIClient
from services.fleet_code_deployer import build_remote_python_exec_arg
from services.gpu_ephemeral_orchestrator import H100_HOURLY_USD_ESTIMATE
from services.hosted_translation_model import (
    PROBE_COMMAND,
    STEP_NAMES,
    parse_probe,
    remote_start_script,
)
from services.storage_manager import StorageManager
from services.tenant_context import create_verified_context_issuer, tenant_job_scope

_PREPARE_TIMEOUT_S = 60 * 60
_SNAPSHOT_TIMEOUT_S = 3 * 60 * 60


def say(text: str) -> None:
    print(time.strftime("%H:%M:%S"), text, flush=True)


def prepare_server(lease: Any) -> None:
    """Installs the model software and downloads the model on the rented server."""

    def ssh(command: str, timeout: float = 60) -> Any:
        import subprocess

        return subprocess.run(lease.ssh_base + [command], capture_output=True, text=True, timeout=timeout, shell=False)

    started = ssh(build_remote_python_exec_arg(remote_start_script(serve=False)))
    if started.returncode != 0:
        raise RuntimeError(f"Preparing could not be started: {started.stderr[-300:]}")
    deadline = time.monotonic() + _PREPARE_TIMEOUT_S
    while time.monotonic() < deadline:
        lease.run_ledger.update_run(lease.run_id, touch_heartbeat=True)
        found = parse_probe(ssh(PROBE_COMMAND).stdout)
        step = str(found.get("step") or "")
        if step == "prepared":
            say(f"{STEP_NAMES[step]}: {found.get('model_disk_gb', '?')} GB. Step times in seconds: {found['step_seconds']}")
            ssh("sync")
            return
        if step:
            say(f"{STEP_NAMES.get(step, step)}: {found['step_seconds'][step]} s, {found.get('model_disk_gb', 0)} GB on disk")
        # The marker is written last, so a process that ended without it has failed.
        alive = ssh("kill -0 $(cat /opt/hosted-model/serve.pid) && echo ALIVE")
        if alive.returncode not in (0, 255) and parse_probe(ssh(PROBE_COMMAND).stdout).get("step") != "prepared":
            raise RuntimeError(f"Preparing failed: {ssh('tail -c 800 /opt/hosted-model/serve.log').stdout.strip()}")
        time.sleep(30)
    raise RuntimeError("Preparing did not finish within an hour.")


def save_image(lease: Any, name: str) -> int:
    done = threading.Event()

    def heartbeat() -> None:
        # The watchdog destroys a server that gives no sign of life.
        while not done.wait(30):
            with suppress(Exception):
                lease.run_ledger.update_run(lease.run_id, touch_heartbeat=True)

    threading.Thread(target=heartbeat, daemon=True).start()
    try:
        say("Saving the new image. This can take a long time; leave this window open.")
        return lease.client.snapshot_nyayaflow_droplet(
            current_user=lease.admin_actor,
            droplet_id=lease.droplet_id,
            name=name,
            poll_seconds=30.0,
            timeout_seconds=_SNAPSHOT_TIMEOUT_S,
        )
    finally:
        done.set()


def name_is_taken(name: str) -> bool:
    admin = SimpleNamespace(user_id="bake", username="bake", role="admin", tenant_id="batch")
    try:
        DigitalOceanAPIClient(api_token=_do_token()).resolve_snapshot_by_name(current_user=admin, exact_name=name)
    except LookupError:
        return False
    return True


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Make an H100 image that already holds the translation model.")
    parser.add_argument("--name", required=True, help="Name of the new image; must not be in use")
    parser.add_argument("--rent", action="store_true", help="Really rent an H100 (paid)")
    parser.add_argument("--max-usd", type=float, default=15.0, help="Sets how long the server may live (default: 15)")
    args = parser.parse_args(argv)

    if not args.rent:
        say(f"Would rent one H100 (about ${H100_HOURLY_USD_ESTIMATE} an hour), put the model on it and save")
        say(f"it as the image {args.name!r}. Nothing was spent. Add --rent to start.")
        return 0
    if name_is_taken(args.name):
        say(f"An image named {args.name!r} already exists. Choose another name.")
        return 1

    raw_root = os.environ.get("LOCALAI_STORAGE_ROOT", "").strip()
    storage = StorageManager(base_dir=Path(raw_root) if raw_root else None)
    ctx = create_verified_context_issuer("batch_books").issue(tenant_id="batch", user_id="batch", job_id="bake_h100")
    with tenant_job_scope(ctx):
        with rent_h100(ctx, storage, repo_root=PROJECT_ROOT, max_usd=args.max_usd, pages=0) as lease:
            prepare_server(lease)
            image_id = save_image(lease, args.name)
    say(f"Done. Image {args.name!r} (id {image_id}) is saved and the server is destroyed.")
    say(f"Now set LOCALAI_H100_SNAPSHOT_NAME to {args.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
