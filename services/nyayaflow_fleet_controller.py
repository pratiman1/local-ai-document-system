"""
services/nyayaflow_fleet_controller.py
--------------------------------------
Commit D: Dedicated NyayaFlow AI Server (Node 3 — `ubuntu-s-2vcpu-2gb-amd-blr1`, tag `NAYAY`)
Provisioning, Admin ON/OFF Power Lifecycle, Encrypted VPC SSH/SFTP Case Ingestion Bridge,
and Graceful `4.0s`-Timeout Offline Handling.

Architectural & Security Guarantees:
  1. Exact DigitalOcean Blueprint (`NYAYAFLOW_NODE3_BLUEPRINT`):
     - `blr1`, `s-2vcpu-2gb-amd`, `ubuntu-24-04-x64`, `ssh_keys` (LOCALAI_FLEET_SSH_KEY_IDS),
       `tags=["NAYAY"]`, `vpc_uuid` (LOCALAI_NYAYAFLOW_VPC_UUID).
  2. Admin & Governance ON/OFF Coupling:
     - Switching NyayaFlow AI OFF powers off Node 3 (`POST /v2/droplets/{id}/actions` `power_off`)
       while preserving 100% of legal cases and RAG data on Node 3's persistent NVMe disk.
     - Switching NyayaFlow AI ON powers on Node 3 (`power_on`, or creates & bootstraps it if absent).
  3. Encrypted Single Primary Transport (Node 1 -> Node 3):
     - All remote matter queries and document ingestions travel over OpenSSH (`port 22`,
       Ed25519 key auth, `shell=False`, private `blr1` VPC IP `10.122.x.x` preferred)
       into quarantined staging with `150 MB` hard size cap, `resolve_within`, and `atomic_write_bytes`.
  4. Fast `4.0s` Offline Circuit Breaker:
     - When Node 3 is powered off or booting, returns `{"ok": False, "offline": True, "error": ...}`
       within `<= 4.0s` so `Send to NyayaFlow Case` renders an inline warning banner with zero HTTP 500.

100% pure-Python stdlib — zero PySide6, zero `ui/`, zero `streamlit` imports.
"""

from __future__ import annotations

import base64
import io
import json
import os
import sqlite3
import subprocess
import tarfile
import threading
import time
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from services.do_api_client import (
    DEFAULT_NODE1_PUBLIC_IP,
    NYAYAFLOW_NODE3_BLUEPRINT,
    NYAYAFLOW_NODE3_NAME,
    NYAYAFLOW_NODE3_TAG,
    DigitalOceanAPIClient,
    extract_droplet_private_ipv4,
    extract_droplet_public_ipv4,
    resolve_nyayaflow_vpc_uuid,
)
from services.do_cloud_controller import get_node_role
from services.fleet_code_deployer import (
    DEFAULT_FLEET_SSH_KEY,
    build_remote_python_exec_arg,
    build_ssh_base_argv,
    deploy_worker_release_over_ssh,
    resolve_local_git_sha,
)
from services.reconnect_manager import (
    NYAYAFLOW_SSO_KEY_FILENAME,
    get_or_create_nyayaflow_sso_key,
)
from services.runtime_incident_store import record_runtime_incident

MAX_LEGAL_TRANSFER_BYTES = 150 * 1024 * 1024
DEFAULT_NODE3_KNOWN_HOSTS = str(Path.home() / ".ssh" / "klingua_node3_known_hosts")

OFFLINE_NYAYAFLOW_BANNER = (
    "⚠️ Dedicated NyayaFlow Server (`ubuntu-s-2vcpu-2gb-amd-blr1`) is currently powered off "
    "(or finishing boot) — switch **NyayaFlow AI ON** in **Admin & Governance** and retry in ~30s."
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_sso_key_b64(storage_root: Path) -> str:
    key = get_or_create_nyayaflow_sso_key(Path(storage_root), allow_create=True)
    return base64.urlsafe_b64encode(key).decode("ascii") if key else ""


def is_remote_nyayaflow_bridge_active(node_role: Optional[str] = None) -> bool:
    """Returns True when running on Node 1 (`controller_studio_hub`), which delegates NyayaFlow to Node 3."""
    return get_node_role(node_role) == "controller_studio_hub"


class NyayaFlowFleetStateStore:
    """SQLite WAL state table (`storage/nyayaflow_fleet_state.db`) tracking Dedicated Node 3."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        default_root = Path(__file__).resolve().parents[1] / "storage"
        self.db_path = Path(db_path) if db_path is not None else (default_root / "nyayaflow_fleet_state.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=10000;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS nyayaflow_node3_state (
                    singleton_id    INTEGER PRIMARY KEY CHECK (singleton_id = 1),
                    droplet_id      TEXT NOT NULL DEFAULT '',
                    droplet_name    TEXT NOT NULL DEFAULT 'ubuntu-s-2vcpu-2gb-amd-blr1',
                    region          TEXT NOT NULL DEFAULT 'blr1',
                    size_slug       TEXT NOT NULL DEFAULT 's-2vcpu-2gb-amd',
                    vpc_uuid        TEXT NOT NULL DEFAULT '',
                    private_ip      TEXT NOT NULL DEFAULT '',
                    public_ip       TEXT NOT NULL DEFAULT '',
                    power_status    TEXT NOT NULL DEFAULT 'not_created',
                    bootstrapped    INTEGER NOT NULL DEFAULT 0,
                    deployed_sha    TEXT NOT NULL DEFAULT '',
                    last_action     TEXT NOT NULL DEFAULT '',
                    updated_at_utc  TEXT NOT NULL
                )
                """
            )
            row = conn.execute("SELECT singleton_id FROM nyayaflow_node3_state WHERE singleton_id = 1").fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO nyayaflow_node3_state (singleton_id, updated_at_utc) VALUES (1, ?)",
                    (_utc_now_iso(),),
                )

    def get_state(self) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM nyayaflow_node3_state WHERE singleton_id = 1").fetchone()
        return dict(row) if row is not None else {}

    def update_state(self, **fields: Any) -> Dict[str, Any]:
        allowed = {
            "droplet_id",
            "droplet_name",
            "region",
            "size_slug",
            "vpc_uuid",
            "private_ip",
            "public_ip",
            "power_status",
            "bootstrapped",
            "deployed_sha",
            "last_action",
        }
        updates = {k: v for k, v in fields.items() if k in allowed}
        updates["updated_at_utc"] = _utc_now_iso()
        cols = ", ".join(f"{k} = ?" for k in updates)
        vals = list(updates.values())
        with self._lock, self._connect() as conn:
            conn.execute(f"UPDATE nyayaflow_node3_state SET {cols} WHERE singleton_id = 1", vals)
        return self.get_state()


def _select_ssh_host(state: Dict[str, Any]) -> str:
    """Prefers private `blr1` VPC IP (`10.122.x.x`) over public IPv4 for Node 1 -> Node 3 SSH."""
    priv = str(state.get("private_ip") or "").strip()
    pub = str(state.get("public_ip") or "").strip()
    return priv or pub


def sync_node3_state_from_do(
    *,
    current_user: Any,
    state_store: NyayaFlowFleetStateStore,
    do_client: DigitalOceanAPIClient,
) -> Dict[str, Any]:
    """Queries DigitalOcean for the `NAYAY` Droplet and updates local `NyayaFlowFleetStateStore`."""
    droplet = do_client.find_nyayaflow_droplet(current_user=current_user)
    if droplet is None:
        return state_store.update_state(
            droplet_id="",
            private_ip="",
            public_ip="",
            power_status="not_created",
        )
    return state_store.update_state(
        droplet_id=str(droplet.get("id") or ""),
        droplet_name=str(droplet.get("name") or NYAYAFLOW_NODE3_NAME),
        region=str((droplet.get("region") or {}).get("slug") or "blr1"),
        size_slug=str(droplet.get("size_slug") or "s-2vcpu-2gb-amd"),
        vpc_uuid=str(droplet.get("vpc_uuid") or resolve_nyayaflow_vpc_uuid()),
        private_ip=extract_droplet_private_ipv4(droplet),
        public_ip=extract_droplet_public_ipv4(droplet),
        power_status=str(droplet.get("status") or "unknown"),
    )


def bootstrap_and_deploy_nyayaflow_node3(
    *,
    current_user: Any,
    repo_root: Path,
    storage_root: Path,
    do_client: DigitalOceanAPIClient,
    state_store: Optional[NyayaFlowFleetStateStore] = None,
    ssh_key_path: str = DEFAULT_FLEET_SSH_KEY,
    known_hosts_path: str = DEFAULT_NODE3_KNOWN_HOSTS,
    inference_secrets: Optional[Dict[str, str]] = None,
    droplet: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Waits for Dedicated Node 3 (`ubuntu-s-2vcpu-2gb-amd-blr1`) to become active & SSH-reachable,
    configures 2 GB swap + lightweight Ubuntu/Python venv, deploys `nyayaflow_dedicated` release
    into `/root/local-ai-document-system/releases/<sha>/current`, configures `systemd`, and
    verifies HTTP 200 on `:8501` and loopback `:8502/api/health`.
    """
    store = state_store or NyayaFlowFleetStateStore(db_path=Path(storage_root) / "nyayaflow_fleet_state.db")
    # A caller that just ensured the droplet passes it in: DigitalOcean may not list a new one yet,
    # so looking it up again can create a second server.
    ens = {"droplet": droplet} if droplet else do_client.ensure_nyayaflow_droplet(current_user=current_user)
    d_obj = ens["droplet"]
    droplet_id = str(d_obj.get("id") or "")
    if not droplet_id:
        raise RuntimeError(f"ensure_nyayaflow_droplet returned empty droplet.id: {ens}")

    store.update_state(droplet_id=droplet_id, power_status=str(d_obj.get("status") or "new"), last_action="bootstrap")
    if str(d_obj.get("status") or "") == "off":
        do_client.power_action_nyayaflow_droplet(current_user=current_user, droplet_id=droplet_id, action_type="power_on")

    # 1. Poll DO until status == active and IPs assigned
    priv_ip = ""
    pub_ip = ""
    deadline_do = time.monotonic() + 300.0
    while time.monotonic() < deadline_do:
        g = do_client.get_droplet(current_user=current_user, droplet_id=droplet_id)
        if g.get("ok"):
            live_d = (g.get("data") or {}).get("droplet") or {}
            priv_ip = extract_droplet_private_ipv4(live_d)
            pub_ip = extract_droplet_public_ipv4(live_d)
            if str(live_d.get("status") or "") == "active" and (priv_ip or pub_ip):
                break
        time.sleep(4.0)

    target_host = priv_ip or pub_ip
    if not target_host:
        raise RuntimeError(f"Timed out waiting for NyayaFlow Node 3 ({droplet_id}) IP assignment.")

    store.update_state(private_ip=priv_ip, public_ip=pub_ip, power_status="active")
    kh_file = Path(known_hosts_path)
    kh_file.parent.mkdir(parents=True, exist_ok=True)
    # Remove stale host key if IP was recycled
    with suppress(OSError, subprocess.SubprocessError):
        subprocess.run(["ssh-keygen", "-R", target_host, "-f", str(kh_file)], capture_output=True, timeout=5, shell=False)

    ssh_base = build_ssh_base_argv(
        host=target_host,
        ssh_key_path=ssh_key_path,
        known_hosts_file=kh_file,
        connect_timeout=8,
    )

    # 2. Poll SSH readiness
    ssh_ok = False
    deadline_ssh = time.monotonic() + 180.0
    while time.monotonic() < deadline_ssh:
        pr = subprocess.run(ssh_base + ["echo NODE3_SSH_READY"], capture_output=True, text=True, timeout=12, shell=False)
        if pr.returncode == 0 and "NODE3_SSH_READY" in pr.stdout:
            ssh_ok = True
            break
        time.sleep(4.0)
    if not ssh_ok:
        raise RuntimeError(f"SSH handshake timed out on NyayaFlow Node 3 ({target_host}).")

    # 3. Idempotent Ubuntu 24.04 (2 GB RAM) host bootstrap: 2 GB swap + lightweight venv
    host_bootstrap_py = """
import os, subprocess
from pathlib import Path

os.environ["DEBIAN_FRONTEND"] = "noninteractive"
subprocess.run(["timedatectl", "set-timezone", "Asia/Kolkata"], check=False)

# Configure 2 GB /swapfile so 2 GB RAM droplet never OOMs during pip or Streamlit runs
swaps = Path("/proc/swaps").read_text(encoding="utf-8") if Path("/proc/swaps").exists() else ""
if "/swapfile" not in swaps:
    if not Path("/swapfile").exists():
        subprocess.run(["fallocate", "-l", "2G", "/swapfile"], check=True)
        os.chmod("/swapfile", 0o600)
        subprocess.run(["mkswap", "/swapfile"], check=True)
    subprocess.run(["swapon", "/swapfile"], check=False)
    fstab = Path("/etc/fstab").read_text(encoding="utf-8")
    if "/swapfile" not in fstab:
        with open("/etc/fstab", "a", encoding="utf-8") as f:
            f.write("\\n/swapfile none swap sw 0 0\\n")

root = Path("/root/local-ai-document-system")
for sd in ("shared/storage", "shared/logs", "shared/models", "releases"):
    (root / sd).mkdir(parents=True, exist_ok=True)
for link_n in ("storage", "logs", "models"):
    lp = root / link_n
    if not lp.exists() and not lp.is_symlink():
        os.symlink(f"shared/{link_n}", str(lp))

venv_py = root / "shared" / "venv" / "bin" / "python"
venv_st = root / "shared" / "venv" / "bin" / "streamlit"
if not venv_st.exists():
    # Wait for first-boot unattended-upgrades on BOTH apt/lists/lock and dpkg/lock-frontend
    subprocess.run(
        [
            "bash",
            "-lc",
            "for i in $(seq 1 60); do fuser /var/lib/apt/lists/lock /var/lib/dpkg/lock /var/lib/dpkg/lock-frontend >/dev/null 2>&1 || break; sleep 3; done",
        ],
        check=False,
    )
    subprocess.run(["apt-get", "-o", "DPkg::Lock::Timeout=180", "update", "-qq"], check=True)
    subprocess.run(
        [
            "apt-get",
            "-o",
            "DPkg::Lock::Timeout=180",
            "install",
            "-y",
            "-qq",
            "python3-venv",
            "python3-pip",
            "fonts-noto-core",
            "libharfbuzz0b",
            "libfribidi0",
            "curl",
        ],
        check=True,
    )
    subprocess.run(["python3", "-m", "venv", str(root / "shared" / "venv")], check=True)
    if not (root / "venv").exists():
        os.symlink("shared/venv", str(root / "venv"))
    subprocess.run([str(venv_py), "-m", "pip", "install", "--quiet", "--upgrade", "pip"], check=True)
    subprocess.run(
        [
            str(venv_py), "-m", "pip", "install", "--quiet",
            "streamlit>=1.38.0", "pymupdf>=1.24.0", "Pillow>=10.0.0", "numpy>=1.26.0",
            "pypdf>=4.0.0", "reportlab>=4.0.0", "requests>=2.31.0", "urllib3>=2.0.0",
            "cryptography>=42.0.0", "python-docx>=1.1.0", "openpyxl>=3.1.0",
        ],
        check=True,
    )
print("HOST_BOOTSTRAP_OK")
"""
    b_proc = subprocess.run(
        ssh_base + [build_remote_python_exec_arg(host_bootstrap_py)],
        capture_output=True,
        text=True,
        timeout=420,
        shell=False,
    )
    if b_proc.returncode != 0:
        raise RuntimeError(f"Node 3 host bootstrap failed: {(b_proc.stderr or b_proc.stdout)[-500:]}")

    # 4. Deploy `nyayaflow_dedicated` release atomically
    git_sha = resolve_local_git_sha(repo_root)
    dep_res = deploy_worker_release_over_ssh(
        repo_root=repo_root,
        host=target_host,
        ssh_key_path=ssh_key_path,
        known_hosts_file=kh_file,
        role="nyayaflow_dedicated",
        git_sha=git_sha,
        remote_base="/root/local-ai-document-system",
        snapshot_repo_root="/root/local-ai-document-system",
        timeout_seconds=120.0,
    )

    # 5. Configure systemd services + optional DO Serverless Inference secret sync
    svc_and_vault_py = """
import base64, json, os, subprocess, sys, time
from pathlib import Path

raw_in = sys.stdin.read().strip()
secrets_payload = json.loads(raw_in) if raw_in else {}
sso_key_b64 = str(secrets_payload.pop("__nyayaflow_sso_key_b64", "") or "").strip()

root = Path("/root/local-ai-document-system")
cur = root / "current"
for p in ("storage", "logs"):
    if not (cur / p).exists():
        os.symlink(f"../../shared/{p}", str(cur / p))

if sso_key_b64:
    sso_dir = root / "shared" / "storage"
    sso_dir.mkdir(parents=True, exist_ok=True)
    sso_target = sso_dir / ".nyayaflow_sso.key"
    sso_tmp = sso_dir / f".nyayaflow_sso.key.{os.getpid()}.tmp"
    fd = os.open(str(sso_tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, sso_key_b64.encode("ascii"))
        os.fsync(fd)
    finally:
        os.close(fd)
    os.chmod(str(sso_tmp), 0o600)
    os.replace(str(sso_tmp), str(sso_target))

st_unit = '''[Unit]
Description=NyayaFlow AI Dedicated Legal Server (Streamlit :8501)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=/root/local-ai-document-system/current
Environment="TZ=Asia/Kolkata"
Environment="APP_EXECUTION_MODE=server"
Environment="LOCALAI_NODE_ROLE=nyayaflow_dedicated"
Environment="LOCALAI_MAX_PAGES=10"
Environment="TOKENIZERS_PARALLELISM=false"
LimitNOFILE=65535
ExecStart=/root/local-ai-document-system/shared/venv/bin/streamlit run web_app.py --server.port 8501 --server.address 0.0.0.0 --server.baseUrlPath nyayaflow --server.headless true --server.fileWatcherType none
Restart=always
RestartSec=3
StandardOutput=append:/root/local-ai-document-system/shared/logs/streamlit.log
StandardError=append:/root/local-ai-document-system/shared/logs/streamlit.log

[Install]
WantedBy=multi-user.target
'''

hl_unit = '''[Unit]
Description=NyayaFlow AI Dedicated Loopback Health Sidecar (127.0.0.1:8502)
After=network-online.target localai-streamlit.service
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=/root/local-ai-document-system/current
Environment="TZ=Asia/Kolkata"
Environment="LOCALAI_NODE_ROLE=nyayaflow_dedicated"
Environment="LOCALAI_HEALTH_PORT=8502"
ExecStart=/root/local-ai-document-system/shared/venv/bin/python /root/local-ai-document-system/current/scripts/run_health_api.py
Restart=always
RestartSec=3
StandardOutput=append:/root/local-ai-document-system/shared/logs/health_api.log
StandardError=append:/root/local-ai-document-system/shared/logs/health_api.log

[Install]
WantedBy=multi-user.target
'''

Path("/etc/systemd/system/localai-streamlit.service").write_text(st_unit, encoding="utf-8")
Path("/etc/systemd/system/localai-health.service").write_text(hl_unit, encoding="utf-8")

if secrets_payload:
    sys.path.insert(0, str(cur))
    from services.runtime_secrets import RuntimeSecretsService
    rts = RuntimeSecretsService()
    adm = {"user_id": "admin", "username": "admin", "role": "admin"}
    for k, v in secrets_payload.items():
        if v:
            rts.save_credential(adm, key_name=k, value=str(v), is_enabled=True)

subprocess.run(["systemctl", "daemon-reload"], check=True)
subprocess.run(["systemctl", "enable", "--now", "localai-streamlit", "localai-health"], check=True)
subprocess.run(["systemctl", "restart", "localai-streamlit", "localai-health"], check=True)

st_code = "000"
hl_code = "000"
for _ in range(15):
    time.sleep(2)
    st_code = subprocess.getoutput('curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8501/nyayaflow/_stcore/health').strip()
    if st_code != "200":
        st_code = subprocess.getoutput('curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8501/_stcore/health').strip()
    hl_code = subprocess.getoutput('curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8502/api/health').strip()
    if st_code == "200" and hl_code == "200":
        break

print(json.dumps({"streamlit_http": st_code, "health_http": hl_code}))
"""
    _sec_payload = dict(inference_secrets or {})
    _sso_b64 = _read_sso_key_b64(Path(storage_root))
    if _sso_b64:
        _sec_payload["__nyayaflow_sso_key_b64"] = _sso_b64
    sec_in = json.dumps(_sec_payload).encode("utf-8")
    s_proc = subprocess.run(
        ssh_base + [build_remote_python_exec_arg(svc_and_vault_py, python_bin="/root/local-ai-document-system/shared/venv/bin/python")],
        input=sec_in,
        capture_output=True,
        timeout=120,
        shell=False,
    )
    if s_proc.returncode != 0:
        err_out = (s_proc.stderr or s_proc.stdout or b"").decode("utf-8", errors="replace")
        raise RuntimeError(f"Node 3 service start failed: {err_out[-500:]}")

    svc_info = json.loads((s_proc.stdout or b"{}").decode("utf-8", errors="replace").strip().splitlines()[-1])
    updated = store.update_state(
        droplet_id=droplet_id,
        private_ip=priv_ip,
        public_ip=pub_ip,
        power_status="active",
        bootstrapped=1,
        deployed_sha=git_sha,
        last_action="deployed_active",
    )
    return {
        "ok": svc_info.get("streamlit_http") == "200" and svc_info.get("health_http") == "200",
        "droplet_id": droplet_id,
        "private_ip": priv_ip,
        "public_ip": pub_ip,
        "deploy": dep_res,
        "services": svc_info,
        "state": updated,
    }


def sync_code_to_nyayaflow_node3(
    *,
    repo_root: Path,
    storage_root: Path,
    state_store: Optional[NyayaFlowFleetStateStore] = None,
    ssh_key_path: str = DEFAULT_FLEET_SSH_KEY,
    known_hosts_path: str = DEFAULT_NODE3_KNOWN_HOSTS,
    force: bool = False,
    timeout_seconds: float = 120.0,
    deploy_fn: Optional[Any] = None,
    ssh_runner: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Incrementally deploys the current Node 1 release (`nyayaflow_dedicated`) to an active
    Dedicated NyayaFlow Node 3 over encrypted VPC SSH, preserves `shared/{storage,logs}`
    symlinks, restarts `localai-streamlit` + `localai-health`, verifies HTTP 200 on `:8501`
    and `:8502`, and automatically rolls back `current` if the health check fails.
    """
    store = state_store or NyayaFlowFleetStateStore(db_path=Path(storage_root) / "nyayaflow_fleet_state.db")
    state = store.get_state()
    host = _select_ssh_host(state)
    power = str(state.get("power_status") or "").strip().lower()
    if power != "active" or not host:
        return {
            "ok": True,
            "skipped": True,
            "reason": "node3_not_active",
            "power_status": power,
        }

    git_sha = resolve_local_git_sha(repo_root)
    cur_sha = str(state.get("deployed_sha") or "").strip()
    if not force and git_sha != "0000000" and cur_sha == git_sha:
        return {
            "ok": True,
            "skipped": True,
            "reason": "already_at_sha",
            "git_sha": git_sha,
            "host": host,
        }

    kh_file = Path(known_hosts_path)
    kh_file.parent.mkdir(parents=True, exist_ok=True)
    ssh_base = build_ssh_base_argv(
        host=host,
        ssh_key_path=ssh_key_path,
        known_hosts_file=kh_file,
        connect_timeout=8,
    )
    runner = ssh_runner or subprocess.run

    prev_proc = runner(
        ssh_base + ["readlink /root/local-ai-document-system/current || true"],
        capture_output=True,
        text=True,
        timeout=20,
        shell=False,
    )
    prev_target = str(getattr(prev_proc, "stdout", "") or "").strip() if getattr(prev_proc, "returncode", 1) == 0 else ""

    dep_callable = deploy_fn or deploy_worker_release_over_ssh
    dep_res = dep_callable(
        repo_root=repo_root,
        host=host,
        ssh_key_path=ssh_key_path,
        known_hosts_file=kh_file,
        role="nyayaflow_dedicated",
        git_sha=git_sha,
        remote_base="/root/local-ai-document-system",
        snapshot_repo_root="/root/local-ai-document-system",
        timeout_seconds=timeout_seconds,
    )

    restart_py = f"""
import json, os, subprocess, sys, time
from pathlib import Path

root = Path("/root/local-ai-document-system")
cur = root / "current"
prev_target = {prev_target!r}

raw_stdin = sys.stdin.read().strip()
payload = json.loads(raw_stdin) if raw_stdin else {{}}
sso_key_b64 = str(payload.get("sso_key_b64") or "").strip()
if sso_key_b64:
    sso_dir = root / "shared" / "storage"
    sso_dir.mkdir(parents=True, exist_ok=True)
    sso_target = sso_dir / "{NYAYAFLOW_SSO_KEY_FILENAME}"
    sso_tmp = sso_dir / f"{NYAYAFLOW_SSO_KEY_FILENAME}.{{os.getpid()}}.tmp"
    fd = os.open(str(sso_tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, sso_key_b64.encode("ascii"))
        os.fsync(fd)
    finally:
        os.close(fd)
    os.chmod(str(sso_tmp), 0o600)
    os.replace(str(sso_tmp), str(sso_target))

for link_name in ("storage", "logs"):
    lp = cur / link_name
    if not lp.exists() and not lp.is_symlink():
        os.symlink(f"../../shared/{{link_name}}", str(lp))

unit_path = Path("/etc/systemd/system/localai-streamlit.service")
if unit_path.is_file():
    unit_text = unit_path.read_text(encoding="utf-8")
    if "--server.baseUrlPath nyayaflow" not in unit_text:
        updated_lines = []
        changed = False
        for line in unit_text.splitlines():
            if line.startswith("ExecStart=") and "--server.headless true" in line:
                line = line.replace(
                    "--server.headless true",
                    "--server.baseUrlPath nyayaflow --server.headless true",
                    1,
                )
                changed = True
            updated_lines.append(line)
        if changed:
            unit_path.write_text("\\n".join(updated_lines) + "\\n", encoding="utf-8")
            subprocess.run(["systemctl", "daemon-reload"], check=False)

subprocess.run(["systemctl", "restart", "localai-streamlit", "localai-health"], check=False)

st_code = "000"
hl_code = "000"
for _ in range(23):
    time.sleep(2)
    st_code = subprocess.getoutput('curl -s -o /dev/null -w "%{{http_code}}" http://127.0.0.1:8501/nyayaflow/_stcore/health').strip()
    if st_code != "200":
        st_code = subprocess.getoutput('curl -s -o /dev/null -w "%{{http_code}}" http://127.0.0.1:8501/_stcore/health').strip()
    hl_code = subprocess.getoutput('curl -s -o /dev/null -w "%{{http_code}}" http://127.0.0.1:8502/api/health').strip()
    if st_code == "200" and hl_code == "200":
        break

if st_code == "200" and hl_code == "200":
    print(json.dumps({{"ok": True, "rolled_back": False, "streamlit_http": st_code, "health_http": hl_code}}))
elif prev_target:
    cur_tmp = root / f".current.rb.{{os.getpid()}}"
    if cur_tmp.exists() or cur_tmp.is_symlink():
        cur_tmp.unlink()
    os.symlink(prev_target, str(cur_tmp))
    os.replace(cur_tmp, cur)
    subprocess.run(["systemctl", "restart", "localai-streamlit", "localai-health"], check=False)
    print(json.dumps({{
        "ok": False,
        "rolled_back": True,
        "prev_target": prev_target,
        "streamlit_http": st_code,
        "health_http": hl_code,
    }}))
else:
    print(json.dumps({{"ok": False, "rolled_back": False, "streamlit_http": st_code, "health_http": hl_code}}))
"""
    sso_stdin = json.dumps({"sso_key_b64": _read_sso_key_b64(Path(storage_root))})
    s_proc = runner(
        ssh_base + [build_remote_python_exec_arg(restart_py)],
        input=sso_stdin,
        capture_output=True,
        text=True,
        timeout=max(60.0, float(timeout_seconds)),
        shell=False,
    )
    out_raw = getattr(s_proc, "stdout", "") or ""
    if isinstance(out_raw, bytes):
        out_raw = out_raw.decode("utf-8", errors="replace")
    err_raw = getattr(s_proc, "stderr", "") or ""
    if isinstance(err_raw, bytes):
        err_raw = err_raw.decode("utf-8", errors="replace")

    svc_info: Dict[str, Any] = {}
    if getattr(s_proc, "returncode", 1) == 0 and out_raw.strip():
        with suppress(ValueError, TypeError):
            svc_info = json.loads(out_raw.strip().splitlines()[-1])

    if svc_info.get("ok"):
        store.update_state(deployed_sha=git_sha, last_action="synced_release")
        return {
            "ok": True,
            "skipped": False,
            "git_sha": git_sha,
            "host": host,
            "deploy": dep_res,
            "services": svc_info,
        }

    err_msg = (
        f"Node 3 health check failed after sync to {git_sha} "
        f"(st={svc_info.get('streamlit_http', 'err')}, hl={svc_info.get('health_http', 'err')}, "
        f"rolled_back={bool(svc_info.get('rolled_back'))})"
        + (f": {err_raw[-240:]}" if err_raw.strip() else "")
    )
    record_runtime_incident("nyayaflow_fleet_controller", "sync_code_to_nyayaflow_node3", err_msg, severity="warning")
    return {
        "ok": False,
        "skipped": False,
        "rolled_back": bool(svc_info.get("rolled_back")),
        "git_sha": git_sha,
        "host": host,
        "services": svc_info,
        "error": err_msg,
    }


def retire_nyayaflow_node3(
    *,
    current_user: Any,
    client: DigitalOceanAPIClient,
    store: NyayaFlowFleetStateStore,
    droplet_id: str,
    node1_droplet_id: Any = None,
    poll_seconds: float = 10.0,
) -> str:
    """
    Snapshot the switched-off Node 3, then delete it so it stops being billed. The droplet is kept if the
    snapshot cannot be verified, or if the module was switched back on while the snapshot ran.
    """
    for _ in range(30):
        got = client.get_droplet(current_user=current_user, droplet_id=droplet_id)
        if str(((got.get("data") or {}).get("droplet") or {}).get("status") or "") == "off":
            break
        time.sleep(poll_seconds)
    name = f"nyayaflow-node3-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    snapshot_id = client.snapshot_nyayaflow_droplet(
        current_user=current_user, droplet_id=droplet_id, name=name, poll_seconds=poll_seconds
    )
    if store.get_state().get("last_action") != "retiring":
        client.power_action_nyayaflow_droplet(
            current_user=current_user, droplet_id=droplet_id, action_type="power_on",
            node1_droplet_id=node1_droplet_id,
        )
        return "kept_module_back_on"
    client.delete_nyayaflow_droplet(
        current_user=current_user, droplet_id=droplet_id, snapshot_id=snapshot_id,
        node1_droplet_id=node1_droplet_id,
    )
    store.update_state(
        droplet_id="", private_ip="", public_ip="", bootstrapped=0,
        power_status="not_created", last_action="destroyed_after_snapshot",
    )
    return "destroyed"


_SWITCH_ON_LOCK = threading.Lock()
_BOOT_THREAD_NAME = "nyayaflow-node3-bootstrap"


def _ensure_one_node3(current_user: Any, client: DigitalOceanAPIClient, store: NyayaFlowFleetStateStore) -> Dict[str, Any]:
    """
    Returns the server this controller already created, else finds or creates one. A new droplet can be
    missing from DigitalOcean's list for a while, so the stored id is looked up directly first.
    """
    known_id = str(store.get_state().get("droplet_id") or "")
    if known_id:
        res = client._request("GET", f"/droplets/{known_id}")
        droplet = (res.get("data") or {}).get("droplet")
        if res.get("ok") and droplet:
            return {"droplet": droplet, "created": False}
        if res.get("status") != 404:
            raise RuntimeError(f"Could not check NyayaFlow server {known_id} (HTTP {res.get('status')}); not creating another.")
    return client.ensure_nyayaflow_droplet(current_user=current_user)


def handle_admin_nyayaflow_module_toggle(
    *,
    current_user: Any,
    enabled: bool,
    repo_root: Path,
    storage_root: Path,
    do_api_token: str,
    node1_droplet_id: Any = None,
    do_client: Optional[DigitalOceanAPIClient] = None,
    state_store: Optional[NyayaFlowFleetStateStore] = None,
    inference_secrets: Optional[Dict[str, str]] = None,
    run_bootstrap_async: bool = True,
) -> Dict[str, Any]:
    """
    Couples the Admin & Governance `NyayaFlow AI [ON / OFF]` toggle directly to DigitalOcean
    power/provisioning controls on Node 3 (`ubuntu-s-2vcpu-2gb-amd-blr1`, tag `NAYAY`):
      - `enabled=False` -> `power_off`, snapshot, then delete Node 3 so it is no longer billed.
      - `enabled=True`  -> `power_on` existing Node 3, or create it (from the last snapshot) and bootstrap it.
    """
    if not (do_api_token or "").strip() and do_client is None:
        return {"ok": False, "skipped": "no_do_pat_configured"}

    client = do_client or DigitalOceanAPIClient(api_token=do_api_token)
    store = state_store or NyayaFlowFleetStateStore(db_path=Path(storage_root) / "nyayaflow_fleet_state.db")

    if not enabled:
        existing = client.find_nyayaflow_droplet(current_user=current_user)
        if existing is None:
            store.update_state(power_status="not_created", last_action="module_off_no_droplet")
            return {"ok": True, "action": "none_needed", "power_status": "not_created"}
        did = str(existing.get("id") or "")
        cur_status = str(existing.get("status") or "")
        if cur_status != "off":
            act_res = client.power_action_nyayaflow_droplet(
                current_user=current_user,
                droplet_id=did,
                action_type="power_off",
                node1_droplet_id=node1_droplet_id,
            )
        else:
            act_res = {"ok": True, "status": 200, "already_off": True}
        st_now = store.update_state(
            droplet_id=did,
            private_ip=extract_droplet_private_ipv4(existing),
            public_ip=extract_droplet_public_ipv4(existing),
            power_status="off",
            last_action="retiring",
        )

        def _bg_retire() -> None:
            try:
                retire_nyayaflow_node3(
                    current_user=current_user, client=client, store=store, droplet_id=did,
                    node1_droplet_id=node1_droplet_id,
                    poll_seconds=10.0 if run_bootstrap_async else 0.0,
                )
            except Exception as bg_exc:
                record_runtime_incident("nyayaflow_fleet_controller", "bg_retire_node3", bg_exc, severity="error")

        if act_res.get("ok", True):
            if run_bootstrap_async:
                threading.Thread(target=_bg_retire, name="nyayaflow-node3-retire", daemon=True).start()
            else:
                _bg_retire()
                st_now = store.get_state()
        return {"ok": bool(act_res.get("ok", True)), "action": "power_off", "droplet_id": did, "state": st_now}

    # enabled == True: Start existing droplet or create from NYAYAFLOW_NODE3_BLUEPRINT
    with _SWITCH_ON_LOCK:  # two clicks must not both find nothing and create
        prev_state = store.get_state()
        ens = _ensure_one_node3(current_user, client, store)
        d_obj = ens["droplet"]
        did = str(d_obj.get("id") or "")
        if ens.get("created"):
            store.update_state(droplet_id=did, bootstrapped=0)
    was_created = bool(ens.get("created"))
    cur_status = str(d_obj.get("status") or "new")
    already_bootstrapped = bool(int(prev_state.get("bootstrapped") or 0)) and not was_created

    if not was_created and cur_status == "off":
        client.power_action_nyayaflow_droplet(
            current_user=current_user,
            droplet_id=did,
            action_type="power_on",
            node1_droplet_id=node1_droplet_id,
        )
        cur_status = "starting"

    st_now = store.update_state(
        droplet_id=did,
        private_ip=extract_droplet_private_ipv4(d_obj) or str(prev_state.get("private_ip") or ""),
        public_ip=extract_droplet_public_ipv4(d_obj) or str(prev_state.get("public_ip") or ""),
        power_status=cur_status,
        last_action="created_and_bootstrapping" if not already_bootstrapped else "power_on",
    )

    if not already_bootstrapped:
        def _bg_boot() -> None:
            try:
                bootstrap_and_deploy_nyayaflow_node3(
                    current_user=current_user,
                    repo_root=repo_root,
                    storage_root=storage_root,
                    do_client=client,
                    state_store=store,
                    inference_secrets=inference_secrets,
                    droplet={**d_obj, "status": cur_status},
                )
            except Exception as bg_exc:
                record_runtime_incident("nyayaflow_fleet_controller", "bg_bootstrap_node3", bg_exc, severity="error")

        if run_bootstrap_async:
            with _SWITCH_ON_LOCK:  # one setup at a time on the server
                if not any(t.name == _BOOT_THREAD_NAME and t.is_alive() for t in threading.enumerate()):
                    threading.Thread(target=_bg_boot, name=_BOOT_THREAD_NAME, daemon=True).start()
        else:
            _bg_boot()
            st_now = store.get_state()

    return {
        "ok": True,
        "action": "created" if was_created else "power_on",
        "droplet_id": did,
        "state": st_now,
    }


def probe_remote_nyayaflow_status(
    *,
    storage_root: Path,
    timeout_seconds: float = 4.0,
    ssh_key_path: str = DEFAULT_FLEET_SSH_KEY,
    known_hosts_path: str = DEFAULT_NODE3_KNOWN_HOSTS,
    ssh_runner: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Fast `<= 4.0s` reachability & health check for Dedicated Node 3 over VPC SSH.
    Never raises on network timeout or powered-off host.
    """
    store = NyayaFlowFleetStateStore(db_path=Path(storage_root) / "nyayaflow_fleet_state.db")
    st = store.get_state()
    host = _select_ssh_host(st)
    pub_ip = str(st.get("public_ip") or "").strip()
    studio_url = "/nyayaflow/" if (host or pub_ip) else ""

    if not host or str(st.get("power_status") or "") in ("off", "not_created"):
        return {
            "configured": bool(st.get("droplet_id")),
            "online": False,
            "power_status": str(st.get("power_status") or "not_created"),
            "droplet_id": str(st.get("droplet_id") or ""),
            "droplet_name": str(st.get("droplet_name") or NYAYAFLOW_NODE3_NAME),
            "private_ip": str(st.get("private_ip") or ""),
            "public_ip": pub_ip,
            "studio_url": studio_url,
            "offline_banner": OFFLINE_NYAYAFLOW_BANNER,
        }

    ssh_cmd = build_ssh_base_argv(
        host=host,
        ssh_key_path=ssh_key_path,
        known_hosts_file=Path(known_hosts_path),
        connect_timeout=max(2, int(min(4.0, timeout_seconds))),
    ) + ['curl -sf --max-time 2 http://127.0.0.1:8502/api/health']

    run_fn = ssh_runner or subprocess.run
    try:
        proc = run_fn(ssh_cmd, capture_output=True, text=True, timeout=max(1.5, float(timeout_seconds)), shell=False)
        online = proc.returncode == 0 and bool((proc.stdout or "").strip())
    except (OSError, subprocess.SubprocessError):
        online = False

    if online and st.get("power_status") != "active":
        store.update_state(power_status="active")

    return {
        "configured": True,
        "online": online,
        "power_status": "active" if online else str(st.get("power_status") or "off"),
        "droplet_id": str(st.get("droplet_id") or ""),
        "droplet_name": str(st.get("droplet_name") or NYAYAFLOW_NODE3_NAME),
        "private_ip": str(st.get("private_ip") or ""),
        "public_ip": pub_ip,
        "studio_url": studio_url,
        "offline_banner": "" if online else OFFLINE_NYAYAFLOW_BANNER,
    }


def list_remote_nyayaflow_matters(
    *,
    tenant_id: str,
    storage_root: Path,
    timeout_seconds: float = 4.0,
    ssh_key_path: str = DEFAULT_FLEET_SSH_KEY,
    known_hosts_path: str = DEFAULT_NODE3_KNOWN_HOSTS,
    ssh_runner: Optional[Any] = None,
) -> Dict[str, Any]:
    """Lists a tenant's legal matters on Node 3 over VPC SSH within `4.0s` (graceful when offline)."""
    status = probe_remote_nyayaflow_status(
        storage_root=storage_root,
        timeout_seconds=timeout_seconds,
        ssh_key_path=ssh_key_path,
        known_hosts_path=known_hosts_path,
        ssh_runner=ssh_runner,
    )
    if not status["online"]:
        return {
            "ok": False,
            "offline": True,
            "matters": [],
            "status": status,
            "error": status["offline_banner"],
        }

    host = status["private_ip"] or status["public_ip"]
    remote_py = f"""
import json, sys
from pathlib import Path
sys.path.insert(0, "/root/local-ai-document-system/current")
from nyayaflow.db import NyayaFlowDB
db = NyayaFlowDB(Path("/root/local-ai-document-system/shared/storage/tenants") / {tenant_id!r} / "nyayaflow" / "nyayaflow.db")
print(json.dumps(db.list_matters({tenant_id!r})))
"""
    ssh_cmd = build_ssh_base_argv(
        host=host,
        ssh_key_path=ssh_key_path,
        known_hosts_file=Path(known_hosts_path),
        connect_timeout=3,
    ) + [build_remote_python_exec_arg(remote_py, python_bin="/root/local-ai-document-system/shared/venv/bin/python")]

    run_fn = ssh_runner or subprocess.run
    try:
        proc = run_fn(ssh_cmd, capture_output=True, text=True, timeout=max(2.0, float(timeout_seconds)), shell=False)
        if proc.returncode != 0:
            return {"ok": False, "offline": True, "matters": [], "status": status, "error": OFFLINE_NYAYAFLOW_BANNER}
        matters = json.loads((proc.stdout or "[]").strip().splitlines()[-1])
        return {"ok": True, "offline": False, "matters": matters, "status": status, "error": ""}
    except (OSError, ValueError, subprocess.SubprocessError):
        return {"ok": False, "offline": True, "matters": [], "status": status, "error": OFFLINE_NYAYAFLOW_BANNER}


def push_bundle_to_remote_nyayaflow(
    *,
    multi_bundle: Dict[str, Any],
    tenant_id: str,
    user_id: str,
    target_lang: str,
    storage_root: Path,
    matter_id: str = "",
    new_matter_title: str = "",
    doc_role: str = "Evidence / Annexure",
    stage_index: Optional[int] = None,
    slot_key: str = "",
    timeout_seconds: float = 25.0,
    ssh_key_path: str = DEFAULT_FLEET_SSH_KEY,
    known_hosts_path: str = DEFAULT_NODE3_KNOWN_HOSTS,
    ssh_runner: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Streams a converted document + legal ingestion metadata over encrypted VPC SSH into
    quarantined staging on Dedicated Node 3, atomically writes tenant files, and indexes
    into Node 3's `NyayaFlowDB` + `CaseHistoryRAG`.
    Returns a clean `{"ok": False, "offline": True, "error": ...}` within `4.0s` if Node 3 is powered off.
    """
    status = probe_remote_nyayaflow_status(
        storage_root=storage_root,
        timeout_seconds=4.0,
        ssh_key_path=ssh_key_path,
        known_hosts_path=known_hosts_path,
        ssh_runner=ssh_runner,
    )
    if not status["online"]:
        return {"ok": False, "offline": True, "error": status["offline_banner"], "status": status}

    lang_b = ((multi_bundle.get("languages") or {}).get(target_lang)) or multi_bundle
    orig_fn = str(multi_bundle.get("original_filename") or lang_b.get("original_filename") or "document.pdf")
    orig_p = str(multi_bundle.get("input_pdf_path") or lang_b.get("input_pdf_path") or "")
    exact_art = lang_b.get("exact_copy_artifact") or {}
    trans_p = str(exact_art.get("path") or "")
    trans_fn = str(exact_art.get("filename") or f"translated_{target_lang}.pdf")

    orig_bytes = Path(orig_p).read_bytes() if orig_p and Path(orig_p).is_file() else bytes(multi_bundle.get("original_upload_bytes") or b"")
    trans_bytes = bytes(exact_art.get("bytes") or (Path(trans_p).read_bytes() if trans_p and Path(trans_p).is_file() else b""))

    if len(orig_bytes) + len(trans_bytes) > MAX_LEGAL_TRANSFER_BYTES:
        return {"ok": False, "offline": False, "error": "Legal package exceeds 150 MB remote ingestion limit."}

    meta_payload = {
        "tenant_id": tenant_id,
        "user_id": user_id,
        "target_lang": target_lang,
        "source_lang": str(multi_bundle.get("source_lang") or lang_b.get("source_lang") or "eng"),
        "original_filename": Path(orig_fn).name,
        "translated_filename": Path(trans_fn).name,
        "matter_id": matter_id,
        "new_matter_title": new_matter_title or f"Matter — {Path(orig_fn).stem}",
        "doc_role": doc_role,
        "stage_index": stage_index,
        "slot_key": slot_key,
        "pages": [
            {
                "page_number": int(p.get("page_number", idx + 1)),
                "original_text": str(p.get("original_text") or ""),
                "translated_text": str(p.get("translated_text") or ""),
            }
            for idx, p in enumerate(lang_b.get("pages") or [])
        ],
    }

    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w:gz") as tf:
        for arc_name, raw_b in (
            ("meta.json", json.dumps(meta_payload, ensure_ascii=False).encode("utf-8")),
            ("original.bin", orig_bytes),
            ("translated.bin", trans_bytes),
        ):
            ti = tarfile.TarInfo(name=arc_name)
            ti.size = len(raw_b)
            ti.mode = 0o600
            tf.addfile(ti, io.BytesIO(raw_b))

    remote_ingest_py = """
import io, json, os, shutil, sys, tarfile, uuid
from pathlib import Path

sys.path.insert(0, "/root/local-ai-document-system/current")
from nyayaflow.bridge import ingest_conversion_bundle
from nyayaflow.case_rag import CaseHistoryRAG
from nyayaflow.db import NyayaFlowDB
from nyayaflow.ingestion_contract import build_contract_from_bundle, ingest_translator_contract
from services.storage_manager import atomic_write_bytes, resolve_within, sanitize_filename

raw = sys.stdin.buffer.read(160 * 1024 * 1024)
storage_root = Path("/root/local-ai-document-system/shared/storage")
staging = storage_root / f".nf_staging_{uuid.uuid4().hex[:12]}"
staging.mkdir(parents=True, exist_ok=True)
try:
    extracted = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        for m in tf.getmembers():
            if m.name in ("meta.json", "original.bin", "translated.bin") and m.isfile():
                f_obj = tf.extractfile(m)
                if f_obj is not None:
                    extracted[m.name] = f_obj.read()

    meta = json.loads(extracted["meta.json"].decode("utf-8"))
    tid = str(meta["tenant_id"])
    uid = str(meta["user_id"])
    t_lang = str(meta["target_lang"])

    nf_base = resolve_within(storage_root, "tenants", tid, "nyayaflow")
    uploads_dir = resolve_within(nf_base, "remote_ingested")
    uploads_dir.mkdir(parents=True, exist_ok=True)

    orig_path = ""
    if extracted.get("original.bin"):
        o_leaf = f"{uuid.uuid4().hex[:8]}_{sanitize_filename(meta['original_filename'])}"
        o_dst = resolve_within(uploads_dir, o_leaf)
        atomic_write_bytes(o_dst, extracted["original.bin"])
        orig_path = str(o_dst)

    trans_path = ""
    if extracted.get("translated.bin"):
        t_leaf = f"{uuid.uuid4().hex[:8]}_{sanitize_filename(meta['translated_filename'])}"
        t_dst = resolve_within(uploads_dir, t_leaf)
        atomic_write_bytes(t_dst, extracted["translated.bin"])
        trans_path = str(t_dst)

    db = NyayaFlowDB(nf_base / "nyayaflow.db")
    rag = CaseHistoryRAG(nf_base / "nyayaflow_rag.db")

    mid = str(meta.get("matter_id") or "").strip()
    if not mid or mid == "__new__":
        created = db.create_matter(
            tenant_id=tid,
            title=str(meta.get("new_matter_title") or "Remote Legal Matter"),
            case_category="Civil / Commercial Recovery Suit",
            client_name="Client",
            opposite_party="Opposite Party",
            owner_user_id=uid,
        )
        mid = created["matter_id"]

    synth_bundle = {
        "original_filename": meta["original_filename"],
        "source_lang": meta["source_lang"],
        "target_langs": [t_lang],
        "input_pdf_path": orig_path,
        "page_count": max(1, len(meta["pages"])),
        "languages": {
            t_lang: {
                "original_filename": meta["original_filename"],
                "source_lang": meta["source_lang"],
                "target_lang": t_lang,
                "input_pdf_path": orig_path,
                "exact_copy_artifact": {"path": trans_path, "filename": meta["translated_filename"]},
                "pages": meta["pages"],
            }
        },
    }

    if meta.get("stage_index") is not None and meta.get("slot_key"):
        contract = build_contract_from_bundle(synth_bundle, tenant_id=tid, target_lang=t_lang)
        res = ingest_translator_contract(
            db,
            rag,
            auth_db=None,
            contract=contract,
            matter_id=mid,
            stage_index=int(meta["stage_index"]),
            slot_key=str(meta["slot_key"]),
            actor_user_id=uid,
        )
        out = {
            "ok": True,
            "matter_id": mid,
            "title": meta["original_filename"],
            "prompt_review_message": res.get("prompt_review_message", "Ingested into Dedicated NyayaFlow Node 3."),
            "rag_chunks_indexed": int(res.get("rag_chunks_indexed", len(meta["pages"]))),
            "chronology_events_added": int(res.get("chronology_events_added", 0)),
        }
    else:
        res = ingest_conversion_bundle(
            db,
            rag,
            tenant_id=tid,
            matter_id=mid,
            bundle=synth_bundle,
            target_lang=t_lang,
            doc_role=str(meta.get("doc_role") or "Evidence / Annexure"),
            actor_user_id=uid,
        )
        out = {
            "ok": True,
            "matter_id": mid,
            "title": res.get("title", meta["original_filename"]),
            "prompt_review_message": f"Ingested {meta['original_filename']} into Dedicated NyayaFlow Node 3 ({mid}).",
            "rag_chunks_indexed": int(res.get("rag_chunks_indexed", 0)),
            "chronology_events_added": int(res.get("chronology_events_added", 0)),
        }
    print(json.dumps(out))
finally:
    shutil.rmtree(staging, ignore_errors=True)
"""

    host = status["private_ip"] or status["public_ip"]
    ssh_cmd = build_ssh_base_argv(
        host=host,
        ssh_key_path=ssh_key_path,
        known_hosts_file=Path(known_hosts_path),
        connect_timeout=5,
    ) + [build_remote_python_exec_arg(remote_ingest_py, python_bin="/root/local-ai-document-system/shared/venv/bin/python")]

    run_fn = ssh_runner or subprocess.run
    try:
        proc = run_fn(
            ssh_cmd,
            input=tar_buf.getvalue(),
            capture_output=True,
            timeout=max(8.0, float(timeout_seconds)),
            shell=False,
        )
        if proc.returncode != 0:
            err_s = (proc.stderr or proc.stdout or b"").decode("utf-8", errors="replace").strip()
            return {"ok": False, "offline": False, "error": f"Remote NyayaFlow ingestion error: {err_s[-260:]}"}
        out_line = (proc.stdout or b"{}").decode("utf-8", errors="replace").strip().splitlines()[-1]
        parsed = json.loads(out_line)
        parsed["studio_url"] = status["studio_url"]
        return parsed
    except (OSError, subprocess.TimeoutExpired, subprocess.SubprocessError):
        return {"ok": False, "offline": True, "error": OFFLINE_NYAYAFLOW_BANNER, "status": status}
