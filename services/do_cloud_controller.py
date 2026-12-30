"""
services/do_cloud_controller.py
-------------------------------
Phase 26: Admin-Only DigitalOcean Cloud Automation & Demand Trigger Controller.

Wraps `scripts/do_cloud_orchestrator.sh` with:
- Strict Admin RBAC enforcement (`require_admin`).
- Strict allowlists for actions, DigitalOcean regions, droplet/GPU slugs, and regex-validated names.
- Zero `shell=True` (always passes explicit list arguments to `subprocess.run`).
- Dry-Run ON by default + explicit `confirm_billable=True` guard before live billable cloud provisioning.
- Ephemeral secret injection (`DO_API_TOKEN`, `DO_SPACES_KEY`, `DO_SPACES_SECRET`) with automatic
  redaction (`***REDACTED***`) in every output log and SQLite `audit_logs` entry.
- Demand-driven cloud trigger evaluator combining live OS metrics with `services/cloud_advisor.py`.

100% pure-Python — zero PySide6 and zero `ui/` imports.
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from services.auth_db import require_admin
from services.cloud_advisor import recommend_cloud_infra

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ORCHESTRATOR_SCRIPT = PROJECT_ROOT / "scripts" / "do_cloud_orchestrator.sh"

DO_ALLOWED_ACTIONS: Dict[str, Dict[str, Any]] = {
    "status": {
        "label": "📡 Live DO Resource Status",
        "billable": False,
        "requires_token": True,
        "description": "Lists active Droplets, NVMe Volumes, Managed PostgreSQL clusters, and Cloud Firewalls.",
    },
    "bootstrap": {
        "label": "🧰 Ubuntu Host Bootstrap (doctl + Swap + UFW)",
        "billable": False,
        "requires_token": False,
        "description": "Installs doctl, s3cmd, Nginx, Certbot, 4 GB swap, and baseline UFW firewall rules.",
    },
    "deploy-app": {
        "label": "🚀 Zero-Downtime App Deploy (+ Auto-Rollback)",
        "billable": False,
        "requires_token": False,
        "description": "Pulls latest git branch, restarts localai-streamlit, verifies 127.0.0.1:8501 health, and rolls back on error.",
    },
    "provision-droplet": {
        "label": "🖥️ Provision New CPU / GPU Droplet",
        "billable": True,
        "requires_token": True,
        "description": "Creates a new DigitalOcean Ubuntu CPU or NVIDIA GPU Droplet tagged for this platform.",
    },
    "resize-droplet": {
        "label": "📈 Resize Existing Droplet (Scale Up / Down)",
        "billable": True,
        "requires_token": True,
        "description": "Gracefully stops Streamlit, resizes the Droplet CPU/RAM vertically, and powers it back on.",
    },
    "provision-spaces": {
        "label": "🪣 Provision DigitalOcean Spaces Bucket",
        "billable": True,
        "requires_token": False,
        "description": "Creates/verifies an S3-compatible DigitalOcean Spaces bucket for documents & models.",
    },
    "backup-spaces": {
        "label": "💾 Backup SQLite DB to DO Spaces",
        "billable": False,
        "requires_token": False,
        "description": "Takes a consistent SQLite `.backup` snapshot and uploads it to DigitalOcean Spaces.",
    },
    "provision-pgvector": {
        "label": "🐘 Provision Managed PostgreSQL + pgvector",
        "billable": True,
        "requires_token": True,
        "description": "Provisions a Managed PostgreSQL 16 cluster to power NyayaFlow AI Hybrid pgvector RAG.",
    },
    "provision-volume": {
        "label": "💽 Provision NVMe Block Storage Volume",
        "billable": True,
        "requires_token": True,
        "description": "Creates an ext4 NVMe Block Storage volume for 1B/Sarvam models & tenant libraries.",
    },
    "provision-firewall": {
        "label": "🛡️ Apply DigitalOcean Cloud Firewall",
        "billable": False,
        "requires_token": True,
        "description": "Allows only 22/80/443 from the internet (8501 stays closed) while keeping Ollama (11434) and IndicTrans Bridge (8099) strictly loopback.",
    },
    "configure-ssl": {
        "label": "🔒 Configure Nginx + Let's Encrypt HTTPS",
        "billable": False,
        "requires_token": False,
        "description": "Configures Nginx WebSocket proxy and automatic Let's Encrypt TLS certificate for your domain.",
    },
}

DO_ALLOWED_REGIONS: Dict[str, str] = {
    "blr1": "blr1 — Bengaluru, India (Recommended for India)",
    "sgp1": "sgp1 — Singapore",
    "nyc2": "nyc2 — New York 2 (H100 GPU Fleet)",
    "nyc3": "nyc3 — New York 3",
    "tor1": "tor1 — Toronto 1 (GPU Fleet)",
    "sfo3": "sfo3 — San Francisco 3",
    "lon1": "lon1 — London 1",
    "fra1": "fra1 — Frankfurt 1",
    "ams3": "ams3 — Amsterdam 3",
}

VALID_NODE_ROLES: Tuple[str, ...] = (
    "controller_studio_hub",
    "ephemeral_gpu_worker",
    "nyayaflow_dedicated",
)


def get_node_role(env_override: Optional[str] = None) -> str:
    """Returns canonical fleet node role (`controller_studio_hub`, `ephemeral_gpu_worker`, `nyayaflow_dedicated`, or `''`)."""
    raw = (env_override if env_override is not None else os.environ.get("LOCALAI_NODE_ROLE", "")).strip().lower()
    return raw if raw in VALID_NODE_ROLES else ""

DO_DROPLET_PRESETS: Dict[str, Dict[str, Any]] = {
    "s-2vcpu-2gb-amd": {"label": "2 vCPU / 2 GB AMD (Dedicated NyayaFlow Legal Node)", "monthly_usd": 14, "gpu": False},
    "s-2vcpu-4gb": {"label": "2 vCPU / 4 GB RAM (Dev / Light)", "monthly_usd": 24, "gpu": False},
    "s-4vcpu-8gb": {"label": "4 vCPU / 8 GB RAM (CPU VPS — CT2 INT8 1B)", "monthly_usd": 48, "gpu": False},
    "s-8vcpu-16gb": {"label": "8 vCPU / 16 GB RAM (Multi-User + Qwen/Gemma)", "monthly_usd": 96, "gpu": False},
    "c-8": {"label": "8 Dedicated CPU / 16 GB RAM (High-Speed OCR)", "monthly_usd": 168, "gpu": False},
    "gpu-rtx4000adax1-20gb": {"label": "NVIDIA RTX 4000 Ada 20GB GPU (Sarvam 4B + 1B)", "monthly_usd": 547, "gpu": True},
    "gpu-h100x1-80gb": {"label": "NVIDIA H100 80GB GPU (Studio Book Fleet)", "monthly_usd": 2400, "gpu": True},
    "gpu-h200x1-141gb": {"label": "NVIDIA H200 141GB GPU (book batch trial)", "monthly_usd": 3004, "gpu": True},
}

_SAFE_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{1,62}$")
_SAFE_ID_RE = re.compile(r"^[0-9]{1,20}$")
_SAFE_DOMAIN_RE = re.compile(r"^(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)+[a-zA-Z]{2,24}$")
_SAFE_BRANCH_RE = re.compile(r"^[a-zA-Z0-9._/-]{1,80}$")


def scrub_cloud_secrets(text: str, secrets: Sequence[str] = ()) -> str:
    """Masks any session DigitalOcean tokens/keys before returning logs or writing audit entries."""
    out = str(text or "")
    for sec in secrets:
        clean = (sec or "").strip()
        if len(clean) >= 6:
            out = out.replace(clean, "***REDACTED***")
    # Also redact any standard DO token prefixes (`dop_v1_...`, `doo_v1_...`)
    out = re.sub(r"\bdo[po]_v1_[A-Za-z0-9_\-]{12,}\b", "***REDACTED_DO_TOKEN***", out)
    return out


def evaluate_cloud_demand_triggers(
    *,
    cpu_percent: float = 0.0,
    ram_percent: float = 0.0,
    disk_percent: float = 0.0,
    disk_free_gb: float = 100.0,
    concurrent_users: int = 3,
    nyayaflow_docs_count: int = 0,
    gpu_requested: bool = False,
) -> Dict[str, Any]:
    """
    Evaluates live server telemetry + Cloud Advisor sizing to recommend on-demand
    DigitalOcean cloud scaling actions before bottlenecks impact users.
    """
    triggers: List[Dict[str, Any]] = []
    if ram_percent >= 82.0:
        triggers.append({
            "severity": "high",
            "metric": f"RAM at {ram_percent:.1f}%",
            "recommended_action": "resize-droplet",
            "recommended_size": "s-8vcpu-16gb",
            "reason": "High memory pressure risks ML/OCR OOM kills; scale Droplet to 16 GB RAM.",
        })
    if disk_percent >= 78.0 or disk_free_gb < 15.0:
        triggers.append({
            "severity": "high",
            "metric": f"Disk {disk_percent:.1f}% used ({disk_free_gb:.1f} GB free)",
            "recommended_action": "provision-volume",
            "recommended_size": "100 GB NVMe",
            "reason": "Low free disk space for 1B/Sarvam weights and tenant books; attach NVMe Volume & backup to Spaces.",
        })
    if gpu_requested or cpu_percent >= 85.0:
        triggers.append({
            "severity": "medium",
            "metric": f"CPU at {cpu_percent:.1f}%" + (" (GPU requested)" if gpu_requested else ""),
            "recommended_action": "provision-droplet",
            "recommended_size": "gpu-rtx4000adax1-20gb",
            "reason": "Sustained heavy CPU inference; provision an NVIDIA GPU Droplet for 10x faster human-quality translation.",
        })
    if nyayaflow_docs_count >= 500:
        triggers.append({
            "severity": "medium",
            "metric": f"{nyayaflow_docs_count} NyayaFlow RAG documents",
            "recommended_action": "provision-pgvector",
            "recommended_size": "db-s-1vcpu-2gb",
            "reason": "Large legal case archive benefits from DigitalOcean Managed PostgreSQL + pgvector.",
        })

    advisor = recommend_cloud_infra(concurrent_users=max(1, int(concurrent_users)))
    return {
        "needs_action": len(triggers) > 0,
        "triggers": triggers,
        "advisor_tier": advisor.get("tier_name", ""),
        "advisor_droplet_spec": advisor.get("droplet_spec", ""),
        "advisor_monthly_cost": advisor.get("monthly_cost", ""),
    }


def build_do_orchestrator_command(
    action: str,
    *,
    dry_run: bool = True,
    region: str = "blr1",
    size_slug: str = "s-4vcpu-8gb",
    droplet_name: str = "localai-doc-node",
    droplet_id: str = "",
    bucket_name: str = "localai-doc-backups",
    volume_name: str = "localai-nvme-vol",
    volume_gb: int = 50,
    db_name: str = "localai-nyayaflow-pg",
    domain_name: str = "",
    git_branch: str = "pdf-export-fix_2",
    script_path: Optional[Path] = None,
) -> List[str]:
    """Validates all inputs against strict allowlists and returns a safe `shell=False` argv list."""
    act = (action or "").strip().lower()
    if act not in DO_ALLOWED_ACTIONS:
        raise ValueError(f"Action '{action}' is not in DO_ALLOWED_ACTIONS ({sorted(DO_ALLOWED_ACTIONS.keys())}).")

    reg = (region or "blr1").strip().lower()
    if reg not in DO_ALLOWED_REGIONS:
        raise ValueError(f"Region '{region}' is not in DO_ALLOWED_REGIONS ({sorted(DO_ALLOWED_REGIONS.keys())}).")

    slug = (size_slug or "s-4vcpu-8gb").strip().lower()
    if slug not in DO_DROPLET_PRESETS:
        raise ValueError(f"Droplet size '{size_slug}' is not in DO_DROPLET_PRESETS.")

    sc_path = Path(script_path) if script_path is not None else DEFAULT_ORCHESTRATOR_SCRIPT
    argv: List[str] = ["bash", str(sc_path), act, "--region", reg]
    if dry_run:
        argv.append("--dry-run")

    if act == "provision-droplet":
        if not _SAFE_NAME_RE.fullmatch(droplet_name or ""):
            raise ValueError("Invalid droplet name (use 2-63 alphanumeric, dot, dash, or underscore characters).")
        argv.extend(["--name", droplet_name, "--size", slug])
    elif act == "resize-droplet":
        if not _SAFE_ID_RE.fullmatch(droplet_id or ""):
            raise ValueError("Invalid droplet_id (must be a numeric DigitalOcean Droplet ID).")
        argv.extend(["--droplet-id", droplet_id, "--size", slug])
    elif act in ("provision-spaces", "backup-spaces"):
        if not _SAFE_NAME_RE.fullmatch(bucket_name or ""):
            raise ValueError("Invalid Spaces bucket name.")
        argv.extend(["--bucket", bucket_name])
    elif act == "provision-volume":
        if not _SAFE_NAME_RE.fullmatch(volume_name or ""):
            raise ValueError("Invalid volume name.")
        v_gb = int(volume_gb)
        if v_gb < 10 or v_gb > 1000:
            raise ValueError("Volume size must be between 10 and 1000 GB.")
        argv.extend(["--volume-name", volume_name, "--volume-gb", str(v_gb)])
        if droplet_id:
            if not _SAFE_ID_RE.fullmatch(droplet_id):
                raise ValueError("Invalid droplet_id.")
            argv.extend(["--droplet-id", droplet_id])
    elif act == "provision-pgvector":
        if not _SAFE_NAME_RE.fullmatch(db_name or ""):
            raise ValueError("Invalid PostgreSQL cluster name.")
        argv.extend(["--db-name", db_name])
    elif act == "deploy-app":
        if not _SAFE_BRANCH_RE.fullmatch(git_branch or ""):
            raise ValueError("Invalid git branch name.")
        argv.extend(["--branch", git_branch])
    elif act == "configure-ssl":
        if not _SAFE_DOMAIN_RE.fullmatch(domain_name or ""):
            raise ValueError("Invalid domain name (e.g. docs.example.com).")
        argv.extend(["--domain", domain_name])

    return argv


def execute_do_cloud_action(
    *,
    current_user: Any,
    action: str,
    dry_run: bool = True,
    confirm_billable: bool = False,
    do_api_token: str = "",
    do_spaces_key: str = "",
    do_spaces_secret: str = "",
    region: str = "blr1",
    size_slug: str = "s-4vcpu-8gb",
    droplet_name: str = "localai-doc-node",
    droplet_id: str = "",
    bucket_name: str = "localai-doc-backups",
    volume_name: str = "localai-nvme-vol",
    volume_gb: int = 50,
    db_name: str = "localai-nyayaflow-pg",
    domain_name: str = "",
    git_branch: str = "pdf-export-fix_2",
    auth_db: Optional[Any] = None,
    script_path: Optional[Path] = None,
    subprocess_runner: Optional[Callable[..., Any]] = None,
    timeout: int = 300,
) -> Dict[str, Any]:
    """
    Executes an allowlisted DigitalOcean orchestration action under strict Admin RBAC,
    billable confirmation guard, `shell=False`, ephemeral env credentials, and log scrubbing.
    """
    require_admin(current_user)

    act_spec = DO_ALLOWED_ACTIONS.get((action or "").strip().lower())
    if act_spec is None:
        raise ValueError(f"Unsupported DigitalOcean action: '{action}'.")

    if (not dry_run) and act_spec["billable"] and (not confirm_billable):
        raise ValueError(
            f"Safety Guard: Live billable action '{action}' requires explicit Admin confirmation (`confirm_billable=True`)."
        )

    # Phase 1: Dynamically resolve DO/Spaces credentials from encrypted RuntimeSecretsService vault when omitted
    eff_do_token = (do_api_token or "").strip()
    eff_sp_key = (do_spaces_key or "").strip()
    eff_sp_sec = (do_spaces_secret or "").strip()
    if not (eff_do_token and eff_sp_key and eff_sp_sec):
        try:
            from services.runtime_secrets import get_runtime_secrets_service
            vault_creds = get_runtime_secrets_service().get_do_cloud_credentials()
            eff_do_token = eff_do_token or vault_creds.get("do_api_token", "")
            eff_sp_key = eff_sp_key or vault_creds.get("do_spaces_key", "")
            eff_sp_sec = eff_sp_sec or vault_creds.get("do_spaces_secret", "")
        except Exception:
            pass

    if (not dry_run) and act_spec["requires_token"] and not eff_do_token:
        raise ValueError(f"DO_API_TOKEN (in Admin Vault or session) is required to run live action '{action}'.")

    argv = build_do_orchestrator_command(
        action,
        dry_run=dry_run,
        region=region,
        size_slug=size_slug,
        droplet_name=droplet_name,
        droplet_id=droplet_id,
        bucket_name=bucket_name,
        volume_name=volume_name,
        volume_gb=volume_gb,
        db_name=db_name,
        domain_name=domain_name,
        git_branch=git_branch,
        script_path=script_path,
    )

    import shutil
    import tempfile

    child_env = dict(os.environ)
    ephemeral_cfg_dir = tempfile.mkdtemp(prefix="localai_doctl_cfg_")
    child_env["HOME"] = child_env.get("HOME") or ephemeral_cfg_dir
    child_env["XDG_CONFIG_HOME"] = ephemeral_cfg_dir
    if eff_do_token:
        child_env["DO_API_TOKEN"] = eff_do_token
    if eff_sp_key:
        child_env["DO_SPACES_KEY"] = eff_sp_key
    if eff_sp_sec:
        child_env["DO_SPACES_SECRET"] = eff_sp_sec

    secrets_to_scrub = [eff_do_token, eff_sp_key, eff_sp_sec]
    runner = subprocess_runner if subprocess_runner is not None else subprocess.run

    t0 = time.perf_counter()
    try:
        proc = runner(
            argv,
            capture_output=True,
            text=True,
            timeout=max(10, int(timeout)),
            check=False,
            env=child_env,
            shell=False,
        )
    finally:
        shutil.rmtree(ephemeral_cfg_dir, ignore_errors=True)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    rc = int(getattr(proc, "returncode", 1))
    raw_out = (getattr(proc, "stdout", "") or "") + ("\n" + getattr(proc, "stderr", "") if getattr(proc, "stderr", "") else "")
    safe_log = scrub_cloud_secrets(raw_out.strip(), secrets_to_scrub)

    if auth_db is not None and hasattr(auth_db, "log_event"):
        try:
            auth_db.log_event(
                tenant_id=getattr(current_user, "tenant_id", "system"),
                user_id=getattr(current_user, "user_id", "admin"),
                event_type="admin.do_cloud_action",
                outcome="success" if rc == 0 else "failure",
                details={
                    "action": action,
                    "dry_run": bool(dry_run),
                    "region": region,
                    "size_slug": size_slug,
                    "returncode": rc,
                    "elapsed_ms": elapsed_ms,
                },
            )
        except Exception:
            pass

    return {
        "ok": rc == 0,
        "action": action,
        "dry_run": bool(dry_run),
        "returncode": rc,
        "command_preview": " ".join(argv),
        "log": safe_log,
        "elapsed_ms": elapsed_ms,
    }
